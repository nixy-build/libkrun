#[cfg(not(windows))]
use std::io;
#[cfg(windows)]
use std::io::ErrorKind;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

#[cfg(not(windows))]
use vm_memory::GuestMemoryRegion;
#[cfg(windows)]
use vm_memory::bitmap::Bitmap;
use vm_memory::{GuestMemoryBackend, GuestMemoryError, GuestMemoryMmap};

use crate::virtio::console::console_control::ConsoleControl;
use crate::virtio::console::port_io::PortInput;
use crate::virtio::{DescriptorChain, InterruptTransport, Queue};

#[allow(clippy::too_many_arguments)]
pub(crate) fn process_rx(
    mem: GuestMemoryMmap,
    mut queue: Queue,
    interrupt: InterruptTransport,
    input: Arc<Mutex<Box<dyn PortInput + Send>>>,
    control: Arc<ConsoleControl>,
    port_id: u32,
    stopfd: utils::eventfd::EventFd,
    stop: Arc<AtomicBool>,
) {
    let mem = &mem;
    let mut eof = false;

    let mut input = input.lock().unwrap();
    loop {
        let Some(head) = pop_head_blocking(&mut queue, mem, &interrupt, &stop) else {
            return;
        };

        let wait_readable = {
            #[cfg(target_os = "linux")]
            let _pass = crate::virtio::ram_gate::enter();

            let head_index = head.index;
            let mut bytes_read = 0;
            for chain in head.into_iter().writable() {
                match read_to_desc(chain, input.as_mut(), &mut eof) {
                    Ok(0) => {
                        break;
                    }
                    Ok(len) => {
                        bytes_read += len;
                    }
                    Err(e) => {
                        log::error!("Failed to read: {e:?}")
                    }
                }
            }

            if bytes_read != 0 {
                if let Err(e) = queue.add_used(mem, head_index, bytes_read as u32) {
                    error!("failed to add used elements to the queue: {e:?}");
                }
                #[cfg(target_os = "windows")]
                // On Windows, ReadFile blocks until data arrives rather than returning WouldBlock (0 bytes).
                // Because bytes_read is > 0, execution skips the `else if bytes_read == 0` block below
                // where `interrupt.signal_used_queue()` normally happens, so we must signal the guest here.
                interrupt.signal_used_queue();
            }

            // We signal_used_queue only when we get WouldBlock or EOF
            if eof {
                interrupt.signal_used_queue();
                log::trace!("signaling EOF on port {port_id}");
                control.port_open(port_id, false);
                return;
            } else if bytes_read == 0 {
                queue.undo_pop();
                interrupt.signal_used_queue();
                true
            } else {
                false
            }
        };
        if wait_readable {
            input.wait_until_readable(Some(&stopfd));
        }

        if stop.load(Ordering::Acquire) {
            return;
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

#[cfg(not(windows))]
fn read_to_desc(
    desc: DescriptorChain,
    input: &mut (dyn PortInput + Send),
    eof: &mut bool,
) -> Result<usize, GuestMemoryError> {
    // TODO: Switch to using `get_slices()` with the next vm-memory
    //       bump.
    #[allow(deprecated)]
    desc.mem
        .try_access(desc.len as usize, desc.addr, |_, len, addr, region| {
            let mut target = region.get_slice(addr, len).unwrap();
            match input.read_volatile(&mut target) {
                Ok(n) => {
                    if n == 0 {
                        *eof = true
                    }
                    Ok(n)
                }
                // We can't return an error otherwise we would not know how many bytes were processed before WouldBlock
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => Ok(0),
                Err(e) => Err(GuestMemoryError::IOError(e)),
            }
        })
}

#[cfg(windows)]
fn read_to_desc(
    desc: DescriptorChain,
    input: &mut (dyn PortInput + Send),
    eof: &mut bool,
) -> Result<usize, GuestMemoryError> {
    // Read into a temp host buffer first and then copy to guest memory.
    // If we read directly into guest memory, ReadFile would block while holding
    // a reference to it, which deadlocks WHP vCPUs trying to access that same memory.
    let mut host_buf = vec![0; desc.len as usize];
    let bytes_read = match input.read_bytes(&mut host_buf) {
        Ok(bytes_read) => bytes_read,
        Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(0),
        Err(e) => return Err(GuestMemoryError::IOError(e)),
    };
    if bytes_read == 0 {
        *eof = true;
        return Ok(0);
    }

    let mut copied = 0;
    for slice in desc.mem.get_slices(desc.addr, desc.len as usize) {
        let slice = slice?;
        let count = (bytes_read - copied).min(slice.len());
        let guard = slice.ptr_guard_mut();
        unsafe {
            std::ptr::copy_nonoverlapping(host_buf[copied..].as_ptr(), guard.as_ptr(), count);
        }
        slice.bitmap().mark_dirty(0, count);
        copied += count;
    }
    Ok(copied)
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::legacy::DummyIrqChip;
    use crate::virtio::queue::tests::VirtQueue;
    use crate::virtio::ram_gate;
    use std::collections::VecDeque;
    use std::sync::Condvar;
    use std::time::{Duration, Instant};
    use utils::eventfd::{EFD_NONBLOCK, EventFd};
    use vm_memory::{Bytes, GuestAddress, VolatileSlice};

    const VIRTQ_DESC_F_WRITE: u16 = 2;

    struct BlockingInput {
        state: Arc<(Mutex<RxState>, Condvar)>,
    }

    struct RxState {
        pending: VecDeque<u8>,
        in_wait: bool,
        eof: bool,
    }

    impl PortInput for BlockingInput {
        fn read_volatile(&mut self, buf: &mut VolatileSlice) -> Result<usize, io::Error> {
            let (lock, _) = &*self.state;
            let mut st = lock.lock().unwrap();
            if st.pending.is_empty() {
                if st.eof {
                    return Ok(0);
                }
                return Err(io::Error::from(io::ErrorKind::WouldBlock));
            }
            let n = st.pending.len().min(buf.len());
            let bytes: Vec<u8> = st.pending.drain(..n).collect();
            buf.copy_from(&bytes);
            Ok(n)
        }

        fn wait_until_readable(&self, _stopfd: Option<&EventFd>) {
            let (lock, cv) = &*self.state;
            let mut st = lock.lock().unwrap();
            st.in_wait = true;
            cv.notify_all();
            while st.pending.is_empty() && !st.eof {
                st = cv.wait(st).unwrap();
            }
            st.in_wait = false;
        }
    }

    fn setup_rx_queue(mem: &GuestMemoryMmap, cap: u32) -> (VirtQueue<'_>, Queue) {
        let vq = VirtQueue::new(GuestAddress(0), mem, 16);
        vq.dtable[0].addr.set(0x1000);
        vq.dtable[0].len.set(cap);
        vq.dtable[0].flags.set(VIRTQ_DESC_F_WRITE);
        vq.avail.ring[0].set(0);
        vq.avail.idx.set(1);
        let q = vq.create_queue();
        (vq, q)
    }

    #[test]
    fn ram_gate_blocks_rx_while_closed_and_completes_once_on_open() {
        let _guard = ram_gate::test_lock();
        let owner = ram_gate::claim().expect("claim gate");
        assert!(owner.close(Instant::now() + Duration::from_secs(1)));

        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap();
        let (vq, q) = setup_rx_queue(&mem, 64);
        let state = Arc::new((
            Mutex::new(RxState {
                pending: b"hello-rx".iter().copied().collect(),
                in_wait: false,
                eof: false,
            }),
            Condvar::new(),
        ));
        let input: Arc<Mutex<Box<dyn PortInput + Send>>> =
            Arc::new(Mutex::new(Box::new(BlockingInput {
                state: Arc::clone(&state),
            })));
        let interrupt = InterruptTransport::new(DummyIrqChip::new().into(), "rx".into()).unwrap();
        let control = ConsoleControl::new();
        let stopfd = EventFd::new(EFD_NONBLOCK).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_c = Arc::clone(&stop);
        let mem_c = mem.clone();

        let h = thread::spawn(move || {
            process_rx(mem_c, q, interrupt, input, control, 0, stopfd, stop_c)
        });

        thread::sleep(Duration::from_millis(50));
        assert_eq!(vq.used.idx.get(), 0, "no guest access while gate is closed");

        owner.open();
        let dl = Instant::now() + Duration::from_secs(2);
        while vq.used.idx.get() < 1 && Instant::now() < dl {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(vq.used.idx.get(), 1);
        let mut got = [0u8; 8];
        mem.read_slice(&mut got, GuestAddress(0x1000)).unwrap();
        assert_eq!(&got, b"hello-rx");

        stop.store(true, Ordering::Release);
        {
            let (lock, cv) = &*state;
            lock.lock().unwrap().eof = true;
            cv.notify_all();
        }
        h.thread().unpark();
        h.join().unwrap();
    }

    #[test]
    fn ram_gate_closes_while_rx_stalled_waiting_for_input_and_delivers_after_open() {
        let _guard = ram_gate::test_lock();
        let owner = ram_gate::claim().expect("claim gate");

        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap();
        let (vq, q) = setup_rx_queue(&mem, 64);
        let state = Arc::new((
            Mutex::new(RxState {
                pending: VecDeque::new(),
                in_wait: false,
                eof: false,
            }),
            Condvar::new(),
        ));
        let input: Arc<Mutex<Box<dyn PortInput + Send>>> =
            Arc::new(Mutex::new(Box::new(BlockingInput {
                state: Arc::clone(&state),
            })));
        let interrupt = InterruptTransport::new(DummyIrqChip::new().into(), "rx".into()).unwrap();
        let control = ConsoleControl::new();
        let stopfd = EventFd::new(EFD_NONBLOCK).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_c = Arc::clone(&stop);
        let mem_c = mem.clone();

        let h = thread::spawn(move || {
            process_rx(mem_c, q, interrupt, input, control, 0, stopfd, stop_c)
        });

        // Wait until process_rx drops its pass and blocks in wait_until_readable.
        {
            let (lock, cv) = &*state;
            let mut st = lock.lock().unwrap();
            let dl = Instant::now() + Duration::from_secs(2);
            while !st.in_wait {
                let rem = dl.saturating_duration_since(Instant::now());
                assert!(
                    !rem.is_zero(),
                    "rx thread did not enter wait_until_readable"
                );
                st = cv.wait_timeout(st, rem).unwrap().0;
            }
        }

        // Gate close MUST succeed because pass was dropped before wait_until_readable.
        assert!(owner.close(Instant::now() + Duration::from_secs(1)));

        // Deliver input while gate is closed: must NOT touch guest memory yet.
        {
            let (lock, cv) = &*state;
            lock.lock().unwrap().pending.extend(b"after-open");
            cv.notify_all();
        }
        thread::sleep(Duration::from_millis(50));
        assert_eq!(vq.used.idx.get(), 0, "no guest access while gate is closed");

        owner.open();
        let dl = Instant::now() + Duration::from_secs(2);
        while vq.used.idx.get() < 1 && Instant::now() < dl {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(vq.used.idx.get(), 1);
        let mut got = [0u8; 10];
        mem.read_slice(&mut got, GuestAddress(0x1000)).unwrap();
        assert_eq!(&got, b"after-open");

        stop.store(true, Ordering::Release);
        {
            let (lock, cv) = &*state;
            lock.lock().unwrap().eof = true;
            cv.notify_all();
        }
        h.thread().unpark();
        h.join().unwrap();
    }
}
