use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::{io, thread};

use vm_memory::{
    Address, GuestMemoryBackend, GuestMemoryError, GuestMemoryMmap, GuestMemoryRegion,
};

use crate::virtio::console::port_io::PortOutput;
use crate::virtio::{DescriptorChain, InterruptTransport, Queue};

enum WriteStep {
    Done(usize),
    WouldBlock(usize),
}

pub(crate) fn process_tx(
    mem: GuestMemoryMmap,
    mut queue: Queue,
    interrupt: InterruptTransport,
    output: Arc<Mutex<Box<dyn PortOutput + Send>>>,
    stop: Arc<AtomicBool>,
) {
    loop {
        let Some(head) = pop_head_blocking(&mut queue, &mem, &interrupt, &stop) else {
            return;
        };

        let head_index = head.index;
        let mut bytes_written = 0;

        let descs: Vec<_> = {
            #[cfg(target_os = "linux")]
            let _pass = crate::virtio::ram_gate::enter();
            head.into_iter()
                .readable()
                .map(|d| (d.addr, d.len as usize))
                .collect()
        };

        'descs: for (addr, desc_len) in descs {
            let mut offset = 0usize;
            while offset < desc_len {
                let step = {
                    #[cfg(target_os = "linux")]
                    let _pass = crate::virtio::ram_gate::enter();
                    write_desc_chunk(
                        &mem,
                        addr,
                        desc_len,
                        offset,
                        output.lock().unwrap().as_mut(),
                    )
                };
                match step {
                    Ok(WriteStep::Done(0)) => {
                        break 'descs;
                    }
                    Ok(WriteStep::Done(n)) => {
                        offset += n;
                        bytes_written += n;
                    }
                    Ok(WriteStep::WouldBlock(n)) => {
                        offset += n;
                        bytes_written += n;
                        log::trace!("Tx wait for output (would block)");
                        {
                            #[cfg(target_os = "linux")]
                            let _pass = crate::virtio::ram_gate::enter();
                            interrupt.signal_used_queue();
                        }
                        output.lock().unwrap().wait_until_writable();
                    }
                    Err(e) => {
                        log::error!("Failed to write output: {e}");
                        if matches!(e, GuestMemoryError::IOError(e) if e.kind() == io::ErrorKind::BrokenPipe)
                        {
                            // Errors could conceivably be spurious. Broken
                            // pipe is not and there is no point in attempting
                            // to write more.
                            return;
                        }
                        break;
                    }
                }
            }
        }

        #[cfg(target_os = "linux")]
        let _pass = crate::virtio::ram_gate::enter();
        if bytes_written == 0 {
            log::trace!("Tx Add used {bytes_written}");
            queue.undo_pop();
        } else {
            log::trace!("Tx add used {bytes_written}");
            if let Err(e) = queue.add_used(&mem, head_index, bytes_written as u32) {
                error!("failed to add used elements to the queue: {e:?}");
            }
        }
    }
}

fn pop_head_blocking<'mem>(
    queue: &mut Queue,
    mem: &'mem GuestMemoryMmap,
    interrupt: &InterruptTransport,
    stop: &AtomicBool,
) -> Option<DescriptorChain<'mem>> {
    loop {
        let popped = {
            #[cfg(target_os = "linux")]
            let _pass = crate::virtio::ram_gate::enter();
            match queue.pop(mem) {
                Some(descriptor) => Some(descriptor),
                None => {
                    interrupt.signal_used_queue();
                    None
                }
            }
        };
        if let Some(descriptor) = popped {
            break Some(descriptor);
        }
        if stop.load(Ordering::Acquire) {
            break None;
        }
        thread::park();
    }
}

fn write_desc_chunk(
    mem: &GuestMemoryMmap,
    addr: vm_memory::GuestAddress,
    desc_len: usize,
    offset: usize,
    output: &mut (dyn PortOutput + Send),
) -> Result<WriteStep, GuestMemoryError> {
    let remaining = desc_len.saturating_sub(offset);
    if remaining == 0 {
        return Ok(WriteStep::Done(0));
    }
    let start = addr
        .checked_add(offset as u64)
        .ok_or(GuestMemoryError::InvalidGuestAddress(addr))?;
    let mut would_block = false;
    // TODO: Switch to using `get_slices()` with the next vm-memory
    //       bump.
    #[allow(deprecated)]
    let written = mem.try_access(remaining, start, |_, len, addr, region| {
        let src = region.get_slice(addr, len).unwrap();
        log::trace!("Tx {src:?}, write_volatile {len} bytes");
        match output.write_volatile(&src) {
            Ok(n) => Ok(n),
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                would_block = true;
                Ok(0)
            }
            Err(e) => Err(GuestMemoryError::IOError(e)),
        }
    })?;
    if would_block {
        Ok(WriteStep::WouldBlock(written))
    } else {
        Ok(WriteStep::Done(written))
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::legacy::DummyIrqChip;
    use crate::virtio::queue::tests::VirtQueue;
    use crate::virtio::ram_gate;
    use std::sync::Condvar;
    use std::time::{Duration, Instant};
    use vm_memory::{Bytes, GuestAddress, VolatileSlice};

    struct BlockingOutput {
        state: Arc<(Mutex<BlockingState>, Condvar)>,
    }

    struct BlockingState {
        allow_write: bool,
        in_wait: bool,
        written: Vec<u8>,
    }

    impl PortOutput for BlockingOutput {
        fn write_volatile(&mut self, buf: &VolatileSlice) -> Result<usize, io::Error> {
            let (lock, _) = &*self.state;
            let mut st = lock.lock().unwrap();
            if !st.allow_write {
                return Err(io::Error::from(io::ErrorKind::WouldBlock));
            }
            let mut tmp = vec![0u8; buf.len()];
            buf.copy_to(&mut tmp);
            st.written.extend_from_slice(&tmp);
            Ok(tmp.len())
        }

        fn wait_until_writable(&self) {
            let (lock, cv) = &*self.state;
            let mut st = lock.lock().unwrap();
            st.in_wait = true;
            cv.notify_all();
            while !st.allow_write {
                st = cv.wait(st).unwrap();
            }
            st.in_wait = false;
        }
    }

    fn setup_tx_queue<'a>(mem: &'a GuestMemoryMmap, payload: &[u8]) -> (VirtQueue<'a>, Queue) {
        let vq = VirtQueue::new(GuestAddress(0), mem, 16);
        mem.write_slice(payload, GuestAddress(0x1000)).unwrap();
        vq.dtable[0].addr.set(0x1000);
        vq.dtable[0].len.set(payload.len() as u32);
        vq.dtable[0].flags.set(0);
        vq.avail.ring[0].set(0);
        vq.avail.idx.set(1);
        let q = vq.create_queue();
        (vq, q)
    }

    #[test]
    fn ram_gate_blocks_tx_while_closed_and_completes_once_on_open() {
        let _guard = ram_gate::test_lock();
        let owner = ram_gate::claim().expect("claim gate");
        assert!(owner.close(Instant::now() + Duration::from_secs(1)));

        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap();
        let (vq, q) = setup_tx_queue(&mem, b"hello-tx");
        let state = Arc::new((
            Mutex::new(BlockingState {
                allow_write: true,
                in_wait: false,
                written: Vec::new(),
            }),
            Condvar::new(),
        ));
        let output: Arc<Mutex<Box<dyn PortOutput + Send>>> =
            Arc::new(Mutex::new(Box::new(BlockingOutput {
                state: Arc::clone(&state),
            })));
        let interrupt = InterruptTransport::new(DummyIrqChip::new().into(), "tx".into()).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_c = Arc::clone(&stop);
        let mem_c = mem.clone();

        let h = thread::spawn(move || process_tx(mem_c, q, interrupt, output, stop_c));

        thread::sleep(Duration::from_millis(50));
        assert_eq!(vq.used.idx.get(), 0, "no guest access while gate is closed");
        assert!(state.0.lock().unwrap().written.is_empty());

        owner.open();
        let dl = Instant::now() + Duration::from_secs(2);
        while vq.used.idx.get() < 1 && Instant::now() < dl {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(vq.used.idx.get(), 1);
        assert_eq!(state.0.lock().unwrap().written, b"hello-tx");

        stop.store(true, Ordering::Release);
        h.thread().unpark();
        h.join().unwrap();
    }

    #[test]
    fn ram_gate_closes_while_tx_stalled_on_wouldblock_and_unblocks_only_after_open() {
        let _guard = ram_gate::test_lock();
        let owner = ram_gate::claim().expect("claim gate");

        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap();
        let (vq, q) = setup_tx_queue(&mem, b"stalled-tx");
        let state = Arc::new((
            Mutex::new(BlockingState {
                allow_write: false,
                in_wait: false,
                written: Vec::new(),
            }),
            Condvar::new(),
        ));
        let output: Arc<Mutex<Box<dyn PortOutput + Send>>> =
            Arc::new(Mutex::new(Box::new(BlockingOutput {
                state: Arc::clone(&state),
            })));
        let interrupt = InterruptTransport::new(DummyIrqChip::new().into(), "tx".into()).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_c = Arc::clone(&stop);
        let mem_c = mem.clone();

        let h = thread::spawn(move || process_tx(mem_c, q, interrupt, output, stop_c));

        // Wait until process_tx enters wait_until_writable() (holding no pass).
        {
            let (lock, cv) = &*state;
            let mut st = lock.lock().unwrap();
            let dl = Instant::now() + Duration::from_secs(2);
            while !st.in_wait {
                let rem = dl.saturating_duration_since(Instant::now());
                assert!(
                    !rem.is_zero(),
                    "tx thread did not reach wait_until_writable"
                );
                st = cv.wait_timeout(st, rem).unwrap().0;
            }
        }

        // Gate close MUST succeed because pass was dropped before wait_until_writable.
        assert!(
            owner.close(Instant::now() + Duration::from_secs(1)),
            "close must succeed while tx is stalled in wait_until_writable"
        );

        // Unblock output while gate is closed: tx must NOT touch guest memory yet.
        {
            let (lock, cv) = &*state;
            lock.lock().unwrap().allow_write = true;
            cv.notify_all();
        }
        thread::sleep(Duration::from_millis(50));
        assert_eq!(vq.used.idx.get(), 0, "no guest access while gate is closed");
        assert!(state.0.lock().unwrap().written.is_empty());

        // Open gate -> completes exactly once.
        owner.open();
        let dl = Instant::now() + Duration::from_secs(2);
        while vq.used.idx.get() < 1 && Instant::now() < dl {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(vq.used.idx.get(), 1);
        assert_eq!(state.0.lock().unwrap().written, b"stalled-tx");

        stop.store(true, Ordering::Release);
        h.thread().unpark();
        h.join().unwrap();
    }

    #[test]
    fn tx_write_error_continues_to_remaining_descriptors_in_chain() {
        const VIRTQ_DESC_F_NEXT: u16 = 1;

        struct FailSecondOutput {
            writes: Arc<Mutex<Vec<Vec<u8>>>>,
            call: usize,
        }
        impl PortOutput for FailSecondOutput {
            fn write_volatile(&mut self, buf: &VolatileSlice) -> Result<usize, io::Error> {
                self.call += 1;
                if self.call == 2 {
                    return Err(io::Error::other("injected write error"));
                }
                let mut tmp = vec![0u8; buf.len()];
                buf.copy_to(&mut tmp);
                self.writes.lock().unwrap().push(tmp);
                Ok(buf.len())
            }
            fn wait_until_writable(&self) {}
        }

        let _guard = ram_gate::test_lock();
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap();
        let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
        mem.write_slice(b"first", GuestAddress(0x1000)).unwrap();
        mem.write_slice(b"second", GuestAddress(0x1100)).unwrap();
        mem.write_slice(b"third", GuestAddress(0x1200)).unwrap();
        vq.dtable[0].addr.set(0x1000);
        vq.dtable[0].len.set(5);
        vq.dtable[0].flags.set(VIRTQ_DESC_F_NEXT);
        vq.dtable[0].next.set(1);
        vq.dtable[1].addr.set(0x1100);
        vq.dtable[1].len.set(6);
        vq.dtable[1].flags.set(VIRTQ_DESC_F_NEXT);
        vq.dtable[1].next.set(2);
        vq.dtable[2].addr.set(0x1200);
        vq.dtable[2].len.set(5);
        vq.dtable[2].flags.set(0);
        vq.avail.ring[0].set(0);
        vq.avail.idx.set(1);
        let q = vq.create_queue();

        let writes = Arc::new(Mutex::new(Vec::new()));
        let output: Arc<Mutex<Box<dyn PortOutput + Send>>> =
            Arc::new(Mutex::new(Box::new(FailSecondOutput {
                writes: Arc::clone(&writes),
                call: 0,
            })));
        let interrupt =
            InterruptTransport::new(DummyIrqChip::new().into(), "tx-err".into()).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_c = Arc::clone(&stop);
        let mem_c = mem.clone();

        let h = thread::spawn(move || process_tx(mem_c, q, interrupt, output, stop_c));

        let dl = Instant::now() + Duration::from_secs(2);
        while vq.used.idx.get() < 1 && Instant::now() < dl {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(vq.used.idx.get(), 1);
        assert_eq!(vq.used.ring[0].get().len, 10);
        assert_eq!(
            *writes.lock().unwrap(),
            vec![b"first".to_vec(), b"third".to_vec()],
            "non-BrokenPipe write error must match base behavior and continue to subsequent descriptors"
        );

        stop.store(true, Ordering::Release);
        h.thread().unpark();
        h.join().unwrap();
    }
}
