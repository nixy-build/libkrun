//! A balloon device whose free page reporting queue the tests fill the way a guest does.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use utils::epoll::{EpollEvent, EventSet};
use utils::eventfd::{EFD_NONBLOCK, EventFd};
use vm_memory::{GuestAddress, GuestMemoryMmap};

use super::defs::NUM_QUEUES;
use super::device::{Balloon, FRQ_INDEX};
use crate::virtio::device::{InterruptHandler, InterruptType};
use crate::virtio::queue::tests::VirtQueue;
use crate::virtio::queue::{VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE};
use crate::virtio::{DeviceQueue, InterruptTransport, Queue, VirtioDevice};

/// Records whether the device signaled its used queues.
#[derive(Default)]
struct UsedQueueSignal(AtomicBool);

impl InterruptHandler for UsedQueueSignal {
    fn try_signal(&self, interrupt: InterruptType) -> std::result::Result<(), crate::Error> {
        if let InterruptType::UsedQueue = interrupt {
            self.0.store(true, Ordering::SeqCst);
        }
        Ok(())
    }
}

pub(super) struct TestDevice<'a> {
    pub(super) balloon: Balloon,
    pub(super) frq: VirtQueue<'a>,
    used_queue_signal: Arc<UsedQueueSignal>,
}

impl<'a> TestDevice<'a> {
    /// Attaches and activates a balloon whose free page reporting queue is at the start of `mem`.
    pub(super) fn new(mem: &'a GuestMemoryMmap) -> Self {
        Self::with_balloon(mem, Balloon::new().unwrap())
    }

    pub(super) fn with_balloon(mem: &'a GuestMemoryMmap, mut balloon: Balloon) -> Self {
        let frq = VirtQueue::new(GuestAddress(0), mem, 16);
        let queues = (0..NUM_QUEUES)
            .map(|i| {
                let queue = if i == FRQ_INDEX {
                    frq.create_queue()
                } else {
                    Queue::new(16)
                };
                DeviceQueue::new(queue, Arc::new(EventFd::new(EFD_NONBLOCK).unwrap()))
            })
            .collect();
        let used_queue_signal = Arc::new(UsedQueueSignal::default());
        let interrupt = InterruptTransport::from_handler(used_queue_signal.clone());
        balloon.activate(mem.clone(), interrupt, queues).unwrap();

        Self {
            balloon,
            frq,
            used_queue_signal,
        }
    }

    /// Puts a report of free pages in the queue, as the guest does.
    pub(super) fn report(&self, ranges: &[(u64, u32)]) {
        for (i, &(addr, len)) in ranges.iter().enumerate() {
            let next = i + 1 < ranges.len();
            let flags = VIRTQ_DESC_F_WRITE | if next { VIRTQ_DESC_F_NEXT } else { 0 };
            self.frq.dtable[i].set(addr, len, flags, i as u16 + 1);
        }
        let idx = self.frq.avail.idx.get();
        self.frq.avail.ring[usize::from(idx) % self.frq.dtable.len()].set(0);
        self.frq.avail.idx.set(idx + 1);
    }

    /// Notifies the device about the reports in the queue, as the guest does.
    pub(super) fn notify(&mut self) {
        self.balloon.queues.as_ref().unwrap()[FRQ_INDEX]
            .event
            .write(1)
            .unwrap();
        self.balloon
            .handle_frq_event(&EpollEvent::new(EventSet::IN, 0));
    }

    pub(super) fn used(&self) -> u16 {
        self.frq.used.idx.get()
    }

    /// The number of reports that the guest made available and the device didn't take yet.
    pub(super) fn pending(&self, mem: &GuestMemoryMmap) -> u16 {
        self.balloon.queues.as_ref().unwrap()[FRQ_INDEX]
            .queue
            .len(mem)
    }

    pub(super) fn signaled(&self) -> bool {
        self.used_queue_signal.0.load(Ordering::SeqCst)
    }
}

#[cfg(target_os = "linux")]
pub(super) mod resize {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use utils::epoll::{EpollEvent, EventSet};
    use utils::eventfd::{EFD_NONBLOCK, EventFd};
    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

    use super::super::defs::NUM_QUEUES;
    use super::super::device::{Balloon, DFQ_INDEX, FRQ_INDEX, IFQ_INDEX};
    use crate::virtio::device::{InterruptHandler, InterruptType};
    use crate::virtio::queue::tests::VirtQueue;
    use crate::virtio::{DeviceQueue, InterruptTransport, Queue, VirtioDevice};

    #[derive(Default)]
    pub(crate) struct CountingInterrupt {
        pub(crate) used_signals: AtomicUsize,
        pub(crate) config_signals: AtomicUsize,
        pub(crate) fail_config: AtomicBool,
    }

    impl InterruptHandler for CountingInterrupt {
        fn try_signal(&self, interrupt: InterruptType) -> std::result::Result<(), crate::Error> {
            match interrupt {
                InterruptType::UsedQueue => {
                    self.used_signals.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }
                InterruptType::ConfigChange => {
                    if self.fail_config.load(Ordering::SeqCst) {
                        return Err(crate::Error::FailedSignalingUsedQueue(
                            std::io::Error::other("injected config interrupt failure"),
                        ));
                    }
                    self.config_signals.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }
            }
        }
    }

    pub(crate) struct ResizeTestDevice<'a> {
        pub(crate) balloon: Balloon,
        pub(crate) ifq: VirtQueue<'a>,
        pub(crate) dfq: VirtQueue<'a>,
        pub(crate) irq: Arc<CountingInterrupt>,
        pub(crate) next_desc_ifq: u16,
        pub(crate) next_desc_dfq: u16,
    }

    impl<'a> ResizeTestDevice<'a> {
        pub(crate) fn new(mem: &'a GuestMemoryMmap, resize: bool) -> Self {
            Self::with_queue_size(mem, resize, 16)
        }

        pub(crate) fn with_queue_size(
            mem: &'a GuestMemoryMmap,
            resize: bool,
            queue_size: u16,
        ) -> Self {
            let mut balloon = Balloon::new().unwrap();
            if resize {
                balloon.enable_resize();
            }
            let ifq = VirtQueue::new(GuestAddress(0x0000), mem, queue_size);
            let dfq = VirtQueue::new(GuestAddress(0x4000), mem, queue_size);
            let frq = VirtQueue::new(GuestAddress(0x8000), mem, queue_size);
            let queues = (0..NUM_QUEUES)
                .map(|i| {
                    let queue = match i {
                        IFQ_INDEX => ifq.create_queue(),
                        DFQ_INDEX => dfq.create_queue(),
                        FRQ_INDEX => frq.create_queue(),
                        _ => Queue::new(queue_size),
                    };
                    DeviceQueue::new(queue, Arc::new(EventFd::new(EFD_NONBLOCK).unwrap()))
                })
                .collect();
            let irq = Arc::new(CountingInterrupt::default());
            let interrupt = InterruptTransport::from_handler(irq.clone());
            balloon.activate(mem.clone(), interrupt, queues).unwrap();
            Self {
                balloon,
                ifq,
                dfq,
                irq,
                next_desc_ifq: 0,
                next_desc_dfq: 0,
            }
        }

        /// Writes `pfns` at `buf_addr` in guest RAM and enqueues a single-descriptor IFQ chain.
        pub(crate) fn push_ifq_pfns(&mut self, mem: &GuestMemoryMmap, buf_addr: u64, pfns: &[u32]) {
            let mut bytes = Vec::with_capacity(pfns.len() * 4);
            for pfn in pfns {
                bytes.extend_from_slice(&pfn.to_le_bytes());
            }
            mem.write_slice(&bytes, GuestAddress(buf_addr)).unwrap();
            self.push_ifq_chain(&[(buf_addr, bytes.len() as u32, 0)]);
        }

        /// Enqueues a chain of `(addr, len, extra_flags)` descriptors on IFQ.
        /// Automatically links descriptors with `VIRTQ_DESC_F_NEXT` except the last.
        pub(crate) fn push_ifq_chain(&mut self, descs: &[(u64, u32, u16)]) {
            let qlen = self.ifq.dtable.len() as u16;
            let head = self.next_desc_ifq;
            for (i, &(addr, len, extra_flags)) in descs.iter().enumerate() {
                let idx = (head + i as u16) % qlen;
                let next = (head + i as u16 + 1) % qlen;
                let has_next = i + 1 < descs.len();
                let flags = extra_flags
                    | if has_next {
                        crate::virtio::queue::VIRTQ_DESC_F_NEXT
                    } else {
                        0
                    };
                self.ifq.dtable[usize::from(idx)].set(addr, len, flags, next);
            }
            self.next_desc_ifq = (head + descs.len() as u16) % qlen;
            let avail_idx = self.ifq.avail.idx.get();
            self.ifq.avail.ring[usize::from(avail_idx) % usize::from(qlen)].set(head);
            self.ifq.avail.idx.set(avail_idx.wrapping_add(1));
        }

        pub(crate) fn push_dfq_chain(&mut self, descs: &[(u64, u32, u16)]) {
            let qlen = self.dfq.dtable.len() as u16;
            let head = self.next_desc_dfq;
            for (i, &(addr, len, extra_flags)) in descs.iter().enumerate() {
                let idx = (head + i as u16) % qlen;
                let next = (head + i as u16 + 1) % qlen;
                let has_next = i + 1 < descs.len();
                let flags = extra_flags
                    | if has_next {
                        crate::virtio::queue::VIRTQ_DESC_F_NEXT
                    } else {
                        0
                    };
                self.dfq.dtable[usize::from(idx)].set(addr, len, flags, next);
            }
            self.next_desc_dfq = (head + descs.len() as u16) % qlen;
            let avail_idx = self.dfq.avail.idx.get();
            self.dfq.avail.ring[usize::from(avail_idx) % usize::from(qlen)].set(head);
            self.dfq.avail.idx.set(avail_idx.wrapping_add(1));
        }

        pub(crate) fn kick_ifq(&mut self) {
            self.balloon.queues.as_ref().unwrap()[IFQ_INDEX]
                .event
                .write(1)
                .unwrap();
            self.balloon
                .handle_ifq_event(&EpollEvent::new(EventSet::IN, 0));
        }

        pub(crate) fn kick_dfq(&mut self) {
            self.balloon.queues.as_ref().unwrap()[DFQ_INDEX]
                .event
                .write(1)
                .unwrap();
            self.balloon
                .handle_dfq_event(&EpollEvent::new(EventSet::IN, 0));
        }

        pub(crate) fn used_signals(&self) -> usize {
            self.irq.used_signals.load(Ordering::SeqCst)
        }

        pub(crate) fn config_signals(&self) -> usize {
            self.irq.config_signals.load(Ordering::SeqCst)
        }
    }
}
