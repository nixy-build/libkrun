use std::cmp;
use std::io::Write;
use std::mem::size_of;

use utils::eventfd::EventFd;
#[cfg(target_os = "linux")]
use vm_memory::Bytes;
#[cfg(target_os = "linux")]
use vm_memory::GuestRegionMmap;
use vm_memory::{ByteValued, GuestAddress, GuestMemoryBackend, GuestMemoryMmap};

use super::super::{
    ActivateError, ActivateResult, BalloonError, DeviceQueue, DeviceState, QueueConfig,
    VirtioDevice,
};
#[cfg(target_os = "linux")]
use super::{BalloonState, MAX_DESCRIPTORS, MAX_PFNS, PFN_SHIFT, TargetChange, linux};
use super::{FreePageReclaim, defs, defs::uapi};
use crate::virtio::InterruptTransport;
#[cfg(target_os = "linux")]
use crate::virtio::queue::{DescriptorChain, VIRTQ_DESC_F_NEXT};
#[cfg(target_os = "linux")]
use crate::virtio::queue_checks::valid_queue;

#[cfg(target_os = "linux")]
const VIRTQ_DESC_F_INDIRECT: u16 = 0x4;

// Inflate queue.
pub(crate) const IFQ_INDEX: usize = 0;
// Deflate queue.
pub(crate) const DFQ_INDEX: usize = 1;
// Stats queue.
pub(crate) const STQ_INDEX: usize = 2;
// Page-hinting queue.
pub(crate) const PHQ_INDEX: usize = 3;
// Free page reporting queue.
pub(crate) const FRQ_INDEX: usize = 4;

// Supported features.
pub(crate) const AVAIL_FEATURES: u64 = (1 << uapi::VIRTIO_F_VERSION_1 as u64)
    | (1 << uapi::VIRTIO_BALLOON_F_STATS_VQ as u64)
    | (1 << uapi::VIRTIO_BALLOON_F_FREE_PAGE_HINT as u64)
    | (1 << uapi::VIRTIO_BALLOON_F_REPORTING as u64);

#[derive(Copy, Clone, Debug, Default)]
#[repr(C, packed)]
pub struct VirtioBalloonConfig {
    /* Number of pages host wants Guest to give up. */
    num_pages: u32,
    /* Number of pages we've actually got in balloon. */
    actual: u32,
    /* Free page report command id, readonly by guest */
    free_page_report_cmd_id: u32,
    /* Stores PAGE_POISON if page poisoning is in use */
    poison_val: u32,
}

// Safe because it only has data and has no implicit padding.
unsafe impl ByteValued for VirtioBalloonConfig {}

/// A range of a free page report that is within a single region of guest memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FreeRange {
    pub(super) guest_addr: GuestAddress,
    /// Where the VMM maps the range.
    pub(super) host_addr: *mut u8,
    pub(super) len: usize,
}

impl FreeRange {
    /// Returns the range of `len` bytes at `guest_addr`, if it's within a single region of
    /// `mem`.
    pub(super) fn new(mem: &GuestMemoryMmap, guest_addr: GuestAddress, len: usize) -> Option<Self> {
        let slice = mem.get_slice(guest_addr, len).ok()?;
        Some(Self {
            guest_addr,
            host_addr: slice.ptr_guard_mut().as_ptr(),
            len,
        })
    }

    pub(super) fn guest_end(&self) -> GuestAddress {
        GuestAddress(self.guest_addr.0 + self.len as u64)
    }
}

/// Merges the ranges of a report that are adjacent in the same region of guest memory, so that
/// each run of them is released with a single system call.
pub(super) fn coalesce(mem: &GuestMemoryMmap, mut ranges: Vec<FreeRange>) -> Vec<FreeRange> {
    // Linux fills a report from the free lists of its page allocator, which aren't sorted by
    // address.
    ranges.sort_unstable_by_key(|range| range.guest_addr);
    ranges.dedup_by(|next, prev| {
        if prev.guest_end() != next.guest_addr {
            return false;
        }
        // Two regions can be adjacent in guest memory without being adjacent in the VMM's.
        let Some(merged) = FreeRange::new(mem, prev.guest_addr, prev.len + next.len) else {
            return false;
        };
        *prev = merged;
        true
    });
    ranges
}

#[cfg(target_os = "linux")]
enum Chain {
    Pfns(Vec<u32>),
    Malformed,
}

#[cfg(target_os = "linux")]
fn read_chain(mem: &GuestMemoryMmap, head: DescriptorChain<'_>) -> Chain {
    const MAX_BYTES: usize = 4 * MAX_PFNS;
    let mut bytes = Vec::new();
    let mut cur = head;
    let mut descs = 0usize;
    loop {
        descs += 1;
        if descs > MAX_DESCRIPTORS {
            return Chain::Malformed;
        }
        if cur.is_write_only() || (cur.flags & VIRTQ_DESC_F_INDIRECT != 0) {
            return Chain::Malformed;
        }
        let len = cur.len as usize;
        let Some(new_total) = bytes.len().checked_add(len) else {
            return Chain::Malformed;
        };
        if new_total > MAX_BYTES {
            return Chain::Malformed;
        }
        if len > 0 {
            let start = bytes.len();
            bytes.resize(new_total, 0);
            if mem
                .read_slice(&mut bytes[start..new_total], cur.addr)
                .is_err()
            {
                return Chain::Malformed;
            }
        }
        if cur.flags & VIRTQ_DESC_F_NEXT != 0 {
            let Some(next) = cur.next_descriptor() else {
                return Chain::Malformed;
            };
            cur = next;
        } else {
            break;
        }
    }
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Chain::Malformed;
    }
    let pfns = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| u32::from_le_bytes(chunk))
        .collect();
    Chain::Pfns(pfns)
}

#[cfg(target_os = "linux")]
fn is_private_anonymous(region: &GuestRegionMmap) -> bool {
    let mmap = region.get_mmap();
    let flags = mmap.flags();
    mmap.owned()
        && mmap.file_offset().is_none()
        && (flags & libc::MAP_TYPE) == libc::MAP_PRIVATE
        && (flags & libc::MAP_ANONYMOUS) != 0
        && (flags & libc::MAP_HUGETLB) == 0
        && mmap.is_hugetlbfs() != Some(true)
}

#[cfg(target_os = "linux")]
fn releasable(mem: &GuestMemoryMmap, pfn: u32) -> Option<FreeRange> {
    let addr = GuestAddress(u64::from(pfn) << PFN_SHIFT);
    let range = FreeRange::new(mem, addr, 1 << PFN_SHIFT)?;
    let region = mem.find_region(addr)?;
    is_private_anonymous(region).then_some(range)
}

pub struct Balloon {
    pub(crate) queues: Option<Vec<DeviceQueue>>,
    pub(crate) avail_features: u64,
    pub(crate) acked_features: u64,
    pub(crate) activate_evt: EventFd,
    pub(crate) device_state: DeviceState,
    config: VirtioBalloonConfig,
    pub(super) reclaim: FreePageReclaim,
    #[cfg(target_os = "linux")]
    resize: bool,
    #[cfg(target_os = "linux")]
    advised_pages: u64,
    #[cfg(target_os = "linux")]
    rejected_pfns: u64,
    #[cfg(target_os = "linux")]
    rejected_chains: u64,
    #[cfg(target_os = "linux")]
    ifq_warned: bool,
    #[cfg(target_os = "linux")]
    dfq_warned: bool,
}

impl Balloon {
    pub fn new() -> super::Result<Balloon> {
        Ok(Balloon {
            queues: None,
            avail_features: AVAIL_FEATURES,
            acked_features: 0,
            activate_evt: EventFd::new(utils::eventfd::EFD_NONBLOCK)
                .map_err(BalloonError::EventFd)?,
            device_state: DeviceState::Inactive,
            config: VirtioBalloonConfig::default(),
            reclaim: Default::default(),
            #[cfg(target_os = "linux")]
            resize: false,
            #[cfg(target_os = "linux")]
            advised_pages: 0,
            #[cfg(target_os = "linux")]
            rejected_pfns: 0,
            #[cfg(target_os = "linux")]
            rejected_chains: 0,
            #[cfg(target_os = "linux")]
            ifq_warned: false,
            #[cfg(target_os = "linux")]
            dfq_warned: false,
        })
    }

    pub fn id(&self) -> &str {
        defs::BALLOON_DEV_ID
    }

    #[cfg(target_os = "linux")]
    pub fn enable_resize(&mut self) {
        self.resize = true;
        self.avail_features |= 1 << (uapi::VIRTIO_BALLOON_F_DEFLATE_ON_OOM as u64);
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn resize_enabled(&self) -> bool {
        self.resize
    }

    #[cfg(target_os = "linux")]
    pub fn state(&self) -> BalloonState {
        BalloonState {
            target_pages: u32::from_le(self.config.num_pages),
            actual_pages: u32::from_le(self.config.actual),
            advised_pages: self.advised_pages,
            rejected_pfns: self.rejected_pfns,
            rejected_chains: self.rejected_chains,
        }
    }

    #[cfg(target_os = "linux")]
    pub fn inflate_to(&mut self, pages: u32) -> TargetChange {
        let before = self.state();
        let prev = self.config.num_pages;
        self.config.num_pages = pages.to_le();
        let notified = match &self.device_state {
            DeviceState::Activated(_, interrupt) => {
                if interrupt.try_signal_config_change().is_ok() {
                    true
                } else {
                    self.config.num_pages = prev;
                    false
                }
            }
            DeviceState::Inactive => false,
        };
        TargetChange { before, notified }
    }

    #[cfg(target_os = "linux")]
    pub fn clear_target(&mut self) -> TargetChange {
        let before = self.state();
        self.config.num_pages = 0;
        let notified = match &self.device_state {
            DeviceState::Activated(_, interrupt) => interrupt.try_signal_config_change().is_ok(),
            DeviceState::Inactive => false,
        };
        TargetChange { before, notified }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn process_ifq(&mut self) -> bool {
        if !self.resize {
            return false;
        }
        let DeviceState::Activated(ref mem, _) = self.device_state else {
            return false;
        };
        let Some(queues) = self.queues.as_mut() else {
            return false;
        };
        let queue = &mut queues[IFQ_INDEX].queue;
        if !valid_queue(queue, mem, defs::QUEUE_SIZE) {
            if !self.ifq_warned {
                warn!("balloon: invalid inflate virtqueue");
                self.ifq_warned = true;
            }
            return false;
        }
        let count = queue.len(mem);
        if count > queue.actual_size() {
            if !self.ifq_warned {
                warn!("balloon: inflate avail count {count} exceeds queue size");
                self.ifq_warned = true;
            }
            return false;
        }
        let host_page = linux::host_page_size();
        let mut have_used = false;
        for _ in 0..count {
            let Some(head) = queue.pop(mem) else {
                if !self.ifq_warned {
                    warn!("balloon: invalid inflate descriptor head");
                    self.ifq_warned = true;
                }
                break;
            };
            let index = head.index;
            match read_chain(mem, head) {
                Chain::Malformed => {
                    self.rejected_chains += 1;
                }
                Chain::Pfns(pfns) => {
                    let mut ranges = Vec::with_capacity(pfns.len());
                    let mut bad_pfns = 0u64;
                    for pfn in pfns {
                        if let Some(range) = releasable(mem, pfn) {
                            ranges.push(range);
                        } else {
                            bad_pfns += 1;
                        }
                    }
                    if bad_pfns > 0 {
                        self.rejected_pfns += bad_pfns;
                    } else {
                        self.advised_pages +=
                            linux::release_pages(mem, ranges, host_page, linux::madvise_dontneed);
                    }
                }
            }
            if queue.add_used(mem, index, 0).is_err() {
                if !self.ifq_warned {
                    warn!("balloon: failed to add used element to inflate queue");
                    self.ifq_warned = true;
                }
                break;
            }
            have_used = true;
        }
        have_used
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn process_dfq(&mut self) -> bool {
        if !self.resize {
            return false;
        }
        let DeviceState::Activated(ref mem, _) = self.device_state else {
            return false;
        };
        let Some(queues) = self.queues.as_mut() else {
            return false;
        };
        let queue = &mut queues[DFQ_INDEX].queue;
        if !valid_queue(queue, mem, defs::QUEUE_SIZE) {
            if !self.dfq_warned {
                warn!("balloon: invalid deflate virtqueue");
                self.dfq_warned = true;
            }
            return false;
        }
        let count = queue.len(mem);
        if count > queue.actual_size() {
            if !self.dfq_warned {
                warn!("balloon: deflate avail count {count} exceeds queue size");
                self.dfq_warned = true;
            }
            return false;
        }
        let mut have_used = false;
        for _ in 0..count {
            let Some(head) = queue.pop(mem) else {
                if !self.dfq_warned {
                    warn!("balloon: invalid deflate descriptor head");
                    self.dfq_warned = true;
                }
                break;
            };
            let index = head.index;
            if queue.add_used(mem, index, 0).is_err() {
                if !self.dfq_warned {
                    warn!("balloon: failed to add used element to deflate queue");
                    self.dfq_warned = true;
                }
                break;
            }
            have_used = true;
        }
        have_used
    }

    pub fn process_frq(&mut self) -> bool {
        debug!("balloon: process_frq()");
        let mem = match self.device_state {
            DeviceState::Activated(ref mem, _) => mem,
            // This should never happen, it's been already validated in the event handler.
            DeviceState::Inactive => unreachable!(),
        };

        let queues = self
            .queues
            .as_mut()
            .expect("queues should exist when activated");

        // Reports stay in the queue while too many are still being reclaimed.
        if !self.reclaim.can_take_report() {
            return false;
        }

        let mut have_used = false;
        while let Some(head) = queues[FRQ_INDEX].queue.pop(mem) {
            let index = head.index;
            let mut ranges = Vec::new();
            for desc in head.into_iter() {
                // The range comes from the guest. Releasing one that runs past the end of
                // a guest memory region would discard whatever the VMM has mapped after it.
                let Some(range) = FreeRange::new(mem, desc.addr, desc.len as usize) else {
                    warn!(
                        "balloon: ignoring free page report outside guest memory: guest_addr={:?} len={}",
                        desc.addr, desc.len
                    );
                    continue;
                };
                debug!(
                    "balloon: should release guest_addr={:?} host_addr={:p} len={}",
                    range.guest_addr, range.host_addr, range.len
                );
                ranges.push(range);
            }

            if self.reclaim.release(mem, index, ranges) {
                if !self.reclaim.can_take_report() {
                    break;
                }
                continue;
            }

            have_used = true;
            if let Err(e) = queues[FRQ_INDEX].queue.add_used(mem, index, 0) {
                error!("failed to add used elements to the queue: {e:?}");
            }
        }

        have_used
    }
}

impl VirtioDevice for Balloon {
    fn avail_features(&self) -> u64 {
        self.avail_features
    }

    fn acked_features(&self) -> u64 {
        self.acked_features
    }

    fn set_acked_features(&mut self, acked_features: u64) {
        self.acked_features = acked_features
    }

    fn device_type(&self) -> u32 {
        uapi::VIRTIO_ID_BALLOON
    }

    fn device_name(&self) -> &str {
        "balloon"
    }

    fn queue_config(&self) -> &[QueueConfig] {
        &defs::QUEUE_CONFIG
    }

    fn config_len(&self) -> Option<u32> {
        Some(size_of::<VirtioBalloonConfig>() as u32)
    }

    fn read_config(&self, offset: u64, mut data: &mut [u8]) {
        let config_slice = self.config.as_slice();
        let config_len = config_slice.len() as u64;
        if offset >= config_len {
            error!("Failed to read config space");
            return;
        }
        if let Some(end) = offset.checked_add(data.len() as u64) {
            // This write can't fail, offset and end are checked against config_len.
            data.write_all(&config_slice[offset as usize..cmp::min(end, config_len) as usize])
                .unwrap();
        }
    }

    fn write_config(&mut self, offset: u64, data: &[u8]) {
        #[cfg(target_os = "linux")]
        if self.resize && offset == 4 && data.len() == 4 {
            let actual = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
            self.config.actual = actual.to_le();
            return;
        }
        warn!(
            "balloon: guest driver attempted to write device config (offset={:x}, len={:x})",
            offset,
            data.len()
        );
    }

    fn activate(
        &mut self,
        mem: GuestMemoryMmap,
        interrupt: InterruptTransport,
        queues: Vec<DeviceQueue>,
    ) -> ActivateResult {
        if queues.len() != defs::NUM_QUEUES {
            error!(
                "Cannot perform activate. Expected {} queue(s), got {}",
                defs::NUM_QUEUES,
                queues.len()
            );
            return Err(ActivateError::BadActivate);
        }

        if self.activate_evt.write(1).is_err() {
            error!("Cannot write to activate_evt",);
            return Err(ActivateError::BadActivate);
        }

        self.queues = Some(queues);
        self.device_state = DeviceState::Activated(mem, interrupt);

        Ok(())
    }

    fn is_activated(&self) -> bool {
        self.device_state.is_activated()
    }

    fn reset(&mut self) -> bool {
        #[cfg(target_os = "macos")]
        self.reclaim.reset();

        if let Some(queues) = self.queues.take() {
            for queue in queues {
                while queue.event.read().is_ok() {}
            }
        }
        while self.activate_evt.read().is_ok() {}
        self.acked_features = 0;
        #[cfg(target_os = "linux")]
        {
            self.config.actual = 0;
            self.ifq_warned = false;
            self.dfq_warned = false;
        }
        self.device_state = DeviceState::Inactive;
        true
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use polly::event_manager::EventManager;
    use utils::eventfd::EFD_NONBLOCK;
    use vm_memory::GuestAddress;

    use super::super::test_util::TestDevice;
    use super::*;
    use crate::virtio::Queue;
    use crate::virtio::device::{InterruptHandler, InterruptType};

    const MIB: u64 = 1 << 20;

    struct TestInterrupt;

    impl InterruptHandler for TestInterrupt {
        fn try_signal(&self, _interrupt: InterruptType) -> Result<(), crate::Error> {
            Ok(())
        }
    }

    fn queue_events() -> Vec<Arc<EventFd>> {
        (0..defs::NUM_QUEUES)
            .map(|_| Arc::new(EventFd::new(EFD_NONBLOCK).unwrap()))
            .collect()
    }

    fn activate(balloon: &mut Balloon, events: &[Arc<EventFd>]) {
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 1 << 20)]).unwrap();
        let queues = events
            .iter()
            .zip(&defs::QUEUE_CONFIG)
            .map(|(event, config)| DeviceQueue::new(Queue::new(config.size), event.clone()))
            .collect();
        let interrupt = InterruptTransport::from_handler(Arc::new(TestInterrupt));
        balloon.activate(mem, interrupt, queues).unwrap();
    }

    fn process_event(manager: &mut EventManager) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while manager.run_with_timeout(100).unwrap() == 0 {
            assert!(Instant::now() < deadline, "balloon event was not processed");
        }
    }

    #[test]
    fn test_reset_drains_queue_notifications_and_allows_reactivation() {
        let balloon = Arc::new(Mutex::new(Balloon::new().unwrap()));
        let mut manager = EventManager::new().unwrap();
        manager.add_subscriber(balloon.clone()).unwrap();
        let events = queue_events();
        activate(&mut balloon.lock().unwrap(), &events);
        process_event(&mut manager);

        for event in &events {
            event.write(1).unwrap();
            event.write(1).unwrap();
        }
        assert!(balloon.lock().unwrap().reset());
        assert!(!balloon.lock().unwrap().is_activated());
        assert!(balloon.lock().unwrap().queues.is_none());
        assert_eq!(manager.run_with_timeout(0).unwrap(), 0);

        activate(&mut balloon.lock().unwrap(), &events);
        assert_eq!(manager.run_with_timeout(0).unwrap(), 0);
        events[STQ_INDEX].write(1).unwrap();
        process_event(&mut manager);
        assert_eq!(manager.run_with_timeout(0).unwrap(), 0);
    }

    #[test]
    fn test_reset_before_activation_event_drains_notifications() {
        let balloon = Arc::new(Mutex::new(Balloon::new().unwrap()));
        let mut manager = EventManager::new().unwrap();
        manager.add_subscriber(balloon.clone()).unwrap();
        let events = queue_events();
        activate(&mut balloon.lock().unwrap(), &events);
        events[FRQ_INDEX].write(1).unwrap();
        assert!(balloon.lock().unwrap().reset());
        assert_eq!(manager.run_with_timeout(0).unwrap(), 0);
        assert!(balloon.lock().unwrap().reset());

        activate(&mut balloon.lock().unwrap(), &events);
        process_event(&mut manager);
        assert_eq!(manager.run_with_timeout(0).unwrap(), 0);
        events[STQ_INDEX].write(1).unwrap();
        process_event(&mut manager);
        assert_eq!(manager.run_with_timeout(0).unwrap(), 0);
    }

    #[test]
    fn test_reset_clears_negotiated_features() {
        let mut balloon = Balloon::new().unwrap();
        let version_1 = 1 << uapi::VIRTIO_F_VERSION_1;
        balloon.ack_features_by_page(0, 1 << uapi::VIRTIO_BALLOON_F_REPORTING);
        balloon.ack_features_by_page(1, 1);
        activate(&mut balloon, &queue_events());

        assert!(balloon.reset());
        assert_eq!(balloon.acked_features(), 0);
        balloon.ack_features_by_page(0, 0);
        balloon.ack_features_by_page(1, 1);
        assert_eq!(balloon.acked_features(), version_1);
    }

    #[test]
    fn test_report_is_used_and_signaled() {
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), (16 * MIB) as usize)]).unwrap();
        let mut dev = TestDevice::new(&mem);
        dev.report(&[(4 * MIB, 2 * MIB as u32)]);
        dev.notify();

        assert_eq!(dev.used(), 1);
        assert_eq!(dev.frq.used.ring[0].get().id, 0);
        assert!(dev.signaled());
        assert_eq!(dev.pending(&mem), 0);
    }

    #[test]
    fn test_report_outside_guest_memory_is_still_used() {
        // A hole of 3 MiB between two regions.
        let mem = GuestMemoryMmap::from_ranges(&[
            (GuestAddress(0), MIB as usize),
            (GuestAddress(4 * MIB), MIB as usize),
        ])
        .unwrap();
        let mut dev = TestDevice::new(&mem);
        dev.report(&[
            // Past the end of a region, in the hole, from a hole into a region, and way out.
            (MIB - 0x1000, 0x2000),
            (2 * MIB, 0x1000),
            (4 * MIB - 0x1000, 0x2000),
            (u64::MAX - 0x1000, 0x2000),
        ]);
        dev.notify();

        assert_eq!(dev.used(), 1);
        assert!(dev.signaled());
        assert_eq!(dev.pending(&mem), 0);
    }

    fn ranges(mem: &GuestMemoryMmap, ranges: &[(u64, usize)]) -> Vec<FreeRange> {
        ranges
            .iter()
            .map(|&(addr, len)| FreeRange::new(mem, GuestAddress(addr), len).unwrap())
            .collect()
    }

    fn assert_coalesced(reported: &[(u64, usize)], expected: &[(u64, usize)]) {
        // Two regions that are adjacent in guest memory.
        let mem = GuestMemoryMmap::from_ranges(&[
            (GuestAddress(0), MIB as usize),
            (GuestAddress(MIB), MIB as usize),
        ])
        .unwrap();
        assert_eq!(
            coalesce(&mem, ranges(&mem, reported)),
            ranges(&mem, expected)
        );
    }

    #[test]
    fn test_release_discards_each_run_of_adjacent_ranges_once() {
        // Two regions that are adjacent in guest memory.
        let mem = GuestMemoryMmap::from_ranges(&[
            (GuestAddress(0), MIB as usize),
            (GuestAddress(MIB), MIB as usize),
        ])
        .unwrap();
        let reported = ranges(
            &mem,
            &[
                (0x4000, 0x1000),
                (MIB, 0x1000),
                (0x1000, 0x1000),
                (0x8000, 0x1000),
                (0x2000, 0x2000),
                (MIB - 0x1000, 0x1000),
            ],
        );

        let mut balloon = Balloon::new().unwrap();
        let mut discarded = Vec::new();
        let in_flight = balloon
            .reclaim
            .release_with(&mem, 0, reported, |range| discarded.push(*range));

        assert!(!in_flight);
        assert_eq!(
            discarded,
            ranges(
                &mem,
                &[
                    (0x1000, 0x4000),
                    (0x8000, 0x1000),
                    (MIB - 0x1000, 0x1000),
                    (MIB, 0x1000)
                ]
            )
        );
    }

    #[test]
    fn test_coalesce_adjacent_ranges() {
        assert_coalesced(
            &[(0x1000, 0x1000), (0x2000, 0x2000), (0x4000, 0x1000)],
            &[(0x1000, 0x4000)],
        );
    }

    #[test]
    fn test_coalesce_unsorted_ranges() {
        assert_coalesced(
            &[(0x4000, 0x1000), (0x1000, 0x1000), (0x2000, 0x2000)],
            &[(0x1000, 0x4000)],
        );
    }

    #[test]
    fn test_coalesce_keeps_ranges_with_gaps_apart() {
        assert_coalesced(
            &[
                (0x1000, 0x1000),
                (0x3000, 0x1000),
                (0x5000, 0x1000),
                (0x6000, 0x1000),
            ],
            &[(0x1000, 0x1000), (0x3000, 0x1000), (0x5000, 0x2000)],
        );
    }

    #[test]
    fn test_coalesce_keeps_overlapping_ranges_apart() {
        // Adding up their lengths would release memory that the guest didn't report.
        assert_coalesced(
            &[(0x1000, 0x2000), (0x2000, 0x2000), (0x2000, 0x2000)],
            &[(0x1000, 0x2000), (0x2000, 0x2000), (0x2000, 0x2000)],
        );
    }

    #[test]
    fn test_coalesce_keeps_regions_apart() {
        assert_coalesced(
            &[
                (MIB - 0x2000, 0x1000),
                (MIB - 0x1000, 0x1000),
                (MIB, 0x1000),
                (MIB + 0x1000, 0x1000),
            ],
            &[(MIB - 0x2000, 0x2000), (MIB, 0x2000)],
        );
    }

    #[test]
    fn test_coalesce_empty_report() {
        assert_coalesced(&[], &[]);
    }

    #[test]
    fn test_coalesce_single_range() {
        assert_coalesced(&[(0x1000, 0x1000)], &[(0x1000, 0x1000)]);
    }

    #[cfg(target_os = "linux")]
    mod resize_tests {
        use std::io::Write;
        use std::sync::atomic::Ordering;
        use std::sync::{Arc, Mutex};

        use tempfile::NamedTempFile;
        use utils::epoll::{EpollEvent, EventSet};
        use vm_memory::{Bytes, FileOffset, GuestAddress, GuestRegionMmap, MmapRegion};

        use super::super::super::test_util::resize::ResizeTestDevice;
        use super::super::*;
        use crate::bus::BusDevice;
        use crate::legacy::DummyIrqChip;
        use crate::virtio::device_status::{ACKNOWLEDGE, DRIVER, DRIVER_OK, FEATURES_OK, INIT};
        use crate::virtio::mmio::MmioTransport;
        use crate::virtio::queue::{VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE};

        const FOUR_K: usize = 4096;
        const BUF_BASE: u64 = 0x10000;
        const DATA_BASE_PFN: u32 = 32; // 0x20000

        fn page_bytes(mem: &GuestMemoryMmap, pfn: u32) -> Vec<u8> {
            let mut buf = vec![0u8; FOUR_K];
            mem.read_slice(&mut buf, GuestAddress(u64::from(pfn) << PFN_SHIFT))
                .unwrap();
            buf
        }

        fn fill_pages(mem: &GuestMemoryMmap, pfns: std::ops::Range<u32>, byte: u8) {
            let fill = vec![byte; FOUR_K];
            for pfn in pfns {
                mem.write_slice(&fill, GuestAddress(u64::from(pfn) << PFN_SHIFT))
                    .unwrap();
            }
        }

        #[test]
        fn inflate_releases_only_listed_pages() {
            let host_page = linux::host_page_size();
            let pages_per_host = (host_page / FOUR_K) as u32;
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 2 * (1 << 20))]).unwrap();
            // Start on a host-page-aligned PFN well past queue/buffer memory.
            let base_pfn = DATA_BASE_PFN.next_multiple_of(pages_per_host);
            let total_pfns = pages_per_host * 8;
            fill_pages(&mem, base_pfn..base_pfn + total_pfns, 0xff);

            let mut dev = ResizeTestDevice::new(&mem, true);

            // Release two non-contiguous host-page blocks:
            // Block 1 via a single descriptor, Block 2 split across 4 descriptors (MAX_DESCRIPTORS).
            let mut block1: Vec<u32> =
                (base_pfn + pages_per_host..base_pfn + 2 * pages_per_host).collect();
            // Reverse order to exercise coalescing before release.
            block1.reverse();
            dev.push_ifq_pfns(&mem, BUF_BASE, &block1);

            let block2: Vec<u32> =
                (base_pfn + 4 * pages_per_host..base_pfn + 5 * pages_per_host).collect();
            let block2_bytes: Vec<u8> = block2.iter().flat_map(|p| p.to_le_bytes()).collect();
            let buf2 = BUF_BASE + 0x1000;
            mem.write_slice(&block2_bytes, GuestAddress(buf2)).unwrap();
            // Split block2 across 4 descriptors (even for a 4 KiB host page: 1 byte each).
            let total_len = block2_bytes.len();
            let part = total_len / 4;
            dev.push_ifq_chain(&[
                (buf2, part as u32, 0),
                (buf2 + part as u64, part as u32, 0),
                (buf2 + (2 * part) as u64, part as u32, 0),
                (buf2 + (3 * part) as u64, (total_len - 3 * part) as u32, 0),
            ]);

            dev.kick_ifq();

            assert_eq!(dev.ifq.used.idx.get(), 2);
            assert_eq!(dev.used_signals(), 1);
            let st = dev.balloon.state();
            assert_eq!(st.advised_pages, u64::from(2 * pages_per_host));
            assert_eq!(st.rejected_pfns, 0);
            assert_eq!(st.rejected_chains, 0);

            for pfn in base_pfn..base_pfn + total_pfns {
                let expected = if block1.contains(&pfn) || block2.contains(&pfn) {
                    0x00
                } else {
                    0xff
                };
                assert!(
                    page_bytes(&mem, pfn).iter().all(|&b| b == expected),
                    "pfn {pfn} expected {expected:#x}"
                );
            }
        }

        #[test]
        fn inflate_rejects_pfns_outside_ram() {
            // Region 0: [0, 1 MiB), hole [1 MiB, 4 MiB), Region 1: [4 MiB, 5 MiB)
            let mib = 1usize << 20;
            let mem = GuestMemoryMmap::from_ranges(&[
                (GuestAddress(0), mib),
                (GuestAddress(4 * mib as u64), mib),
            ])
            .unwrap();
            fill_pages(&mem, DATA_BASE_PFN..DATA_BASE_PFN + 4, 0xff);
            let mut dev = ResizeTestDevice::new(&mem, true);

            let region0_end_pfn = (mib / FOUR_K) as u32;
            let hole_pfn = ((2 * mib) / FOUR_K) as u32;
            let past_end_pfn = ((6 * mib) / FOUR_K) as u32;
            let bad = [region0_end_pfn, hole_pfn, past_end_pfn, u32::MAX];

            for (i, &pfn) in bad.iter().enumerate() {
                dev.push_ifq_pfns(&mem, BUF_BASE + (i as u64) * 64, &[pfn]);
            }
            dev.kick_ifq();

            assert_eq!(dev.ifq.used.idx.get(), bad.len() as u16);
            assert_eq!(dev.used_signals(), 1);
            let st = dev.balloon.state();
            assert_eq!(st.advised_pages, 0);
            assert_eq!(st.rejected_pfns, bad.len() as u64);
            assert_eq!(st.rejected_chains, 0);
        }

        #[test]
        fn inflate_rejects_non_anonymous_region() {
            let host_page = linux::host_page_size();
            let region_size = host_page.max(1 << 20);
            let pages_per_host = (host_page / FOUR_K) as u32;

            // Region 0: private anonymous RAM (queues + buffers + control pages).
            let anon = GuestRegionMmap::new(MmapRegion::new(region_size).unwrap(), GuestAddress(0))
                .unwrap();
            assert!(is_private_anonymous(&anon));

            // Region 1: file-backed MAP_SHARED region.
            let mut file = NamedTempFile::new().unwrap();
            file.write_all(&vec![0xaa; region_size]).unwrap();
            file.flush().unwrap();
            let file_mmap =
                MmapRegion::from_file(FileOffset::new(file.reopen().unwrap(), 0), region_size)
                    .unwrap();
            let file_addr = 2 * region_size as u64;
            let file_region = GuestRegionMmap::new(file_mmap, GuestAddress(file_addr)).unwrap();
            assert!(!is_private_anonymous(&file_region));

            // Region 2: shared anonymous (MAP_SHARED | MAP_ANONYMOUS).
            let shared_mmap = MmapRegion::build(
                None,
                region_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_ANONYMOUS,
            )
            .unwrap();
            let shared_addr = 4 * region_size as u64;
            let shared_region =
                GuestRegionMmap::new(shared_mmap, GuestAddress(shared_addr)).unwrap();
            assert!(!is_private_anonymous(&shared_region));

            // Region 3: hugetlbfs-marked private anonymous mapping (unit check on helper).
            let mut huge_mmap = MmapRegion::new(region_size).unwrap();
            huge_mmap.set_hugetlbfs(true);
            let huge_region =
                GuestRegionMmap::new(huge_mmap, GuestAddress(6 * region_size as u64)).unwrap();
            assert!(!is_private_anonymous(&huge_region));

            // Region 4: unowned raw mapping (unit check on helper).
            let backing = MmapRegion::<()>::new(region_size).unwrap();
            // SAFETY: backing lives through the end of this test and is page-aligned.
            let raw_mmap = unsafe {
                MmapRegion::build_raw(
                    backing.as_ptr(),
                    region_size,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                )
                .unwrap()
            };
            let raw_region =
                GuestRegionMmap::new(raw_mmap, GuestAddress(8 * region_size as u64)).unwrap();
            assert!(!is_private_anonymous(&raw_region));

            let mem =
                GuestMemoryMmap::from_regions(vec![anon, file_region, shared_region]).unwrap();
            mem.write_slice(&vec![0xbb; host_page], GuestAddress(shared_addr))
                .unwrap();

            let mut dev = ResizeTestDevice::new(&mem, true);
            let file_pfn = (file_addr >> PFN_SHIFT) as u32;
            let shared_pfn = (shared_addr >> PFN_SHIFT) as u32;
            let file_pfns: Vec<u32> = (file_pfn..file_pfn + pages_per_host).collect();
            let shared_pfns: Vec<u32> = (shared_pfn..shared_pfn + pages_per_host).collect();

            dev.push_ifq_pfns(&mem, BUF_BASE, &file_pfns);
            dev.push_ifq_pfns(&mem, BUF_BASE + 0x1000, &shared_pfns);
            dev.kick_ifq();

            assert_eq!(dev.ifq.used.idx.get(), 2);
            let st = dev.balloon.state();
            assert_eq!(st.advised_pages, 0);
            assert_eq!(st.rejected_pfns, u64::from(2 * pages_per_host));
            assert_eq!(st.rejected_chains, 0);
            assert!(page_bytes(&mem, file_pfn).iter().all(|&b| b == 0xaa));
            assert!(page_bytes(&mem, shared_pfn).iter().all(|&b| b == 0xbb));
            drop(backing);
        }

        #[test]
        fn ifq_bad_pfn_voids_chain() {
            let host_page = linux::host_page_size();
            let pages_per_host = (host_page / FOUR_K) as u32;
            let mib = 1usize << 20;
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), mib)]).unwrap();
            let base_pfn = DATA_BASE_PFN.next_multiple_of(pages_per_host);
            fill_pages(&mem, base_pfn..base_pfn + 2 * pages_per_host, 0xff);

            let mut dev = ResizeTestDevice::new(&mem, true);
            let mut pfns: Vec<u32> = (base_pfn..base_pfn + pages_per_host).collect();
            pfns.push((mib / FOUR_K) as u32); // bad #1: past end
            pfns.extend(base_pfn + pages_per_host..base_pfn + 2 * pages_per_host);
            pfns.push(u32::MAX); // bad #2: u32::MAX

            dev.push_ifq_pfns(&mem, BUF_BASE, &pfns);
            dev.kick_ifq();

            assert_eq!(dev.ifq.used.idx.get(), 1);
            assert_eq!(dev.used_signals(), 1);
            let st = dev.balloon.state();
            assert_eq!(st.advised_pages, 0);
            assert_eq!(st.rejected_pfns, 2);
            assert_eq!(st.rejected_chains, 0);
            for pfn in base_pfn..base_pfn + 2 * pages_per_host {
                assert!(
                    page_bytes(&mem, pfn).iter().all(|&b| b == 0xff),
                    "pfn {pfn} must not be released when chain contains a bad PFN"
                );
            }
        }

        #[test]
        fn ifq_malformed_chains() {
            let host_page = linux::host_page_size();
            let pages_per_host = (host_page / FOUR_K) as u32;
            let mib = 1usize << 20;
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), mib)]).unwrap();
            let base_pfn = DATA_BASE_PFN.next_multiple_of(pages_per_host);
            fill_pages(&mem, base_pfn..base_pfn + pages_per_host, 0xff);

            let valid_pfns: Vec<u32> = (base_pfn..base_pfn + pages_per_host).collect();
            let valid_bytes: Vec<u8> = valid_pfns.iter().flat_map(|p| p.to_le_bytes()).collect();
            mem.write_slice(&valid_bytes, GuestAddress(BUF_BASE))
                .unwrap();

            let mut dev = ResizeTestDevice::with_queue_size(&mem, true, 32);

            let mut expected_used = 0u16;
            let mut expected_rejected = 0u64;
            let mut expected_signals = 0usize;

            let mut verify_one = |dev: &mut ResizeTestDevice<'_>| {
                dev.kick_ifq();
                expected_used += 1;
                expected_rejected += 1;
                expected_signals += 1;
                assert_eq!(dev.ifq.used.idx.get(), expected_used);
                assert_eq!(dev.used_signals(), expected_signals);
                let st = dev.balloon.state();
                assert_eq!(st.advised_pages, 0);
                assert_eq!(st.rejected_pfns, 0);
                assert_eq!(st.rejected_chains, expected_rejected);
                for &pfn in &valid_pfns {
                    assert!(page_bytes(&mem, pfn).iter().all(|&b| b == 0xff));
                }
            };

            // 1. Writable descriptor.
            dev.push_ifq_chain(&[(BUF_BASE, valid_bytes.len() as u32, VIRTQ_DESC_F_WRITE)]);
            verify_one(&mut dev);

            // 2. Length 0.
            dev.push_ifq_chain(&[(BUF_BASE, 0, 0)]);
            verify_one(&mut dev);

            // 3. Length 6 (not a multiple of 4).
            dev.push_ifq_chain(&[(BUF_BASE, 6, 0)]);
            verify_one(&mut dev);

            // 4. Length 4 * MAX_PFNS + 4.
            dev.push_ifq_chain(&[(BUF_BASE, (4 * MAX_PFNS + 4) as u32, 0)]);
            verify_one(&mut dev);

            // 5. Buffer outside RAM.
            dev.push_ifq_chain(&[(mib as u64, 4, 0)]);
            verify_one(&mut dev);

            // 6. Bad second descriptor (valid first descriptor, out-of-RAM second descriptor).
            dev.push_ifq_chain(&[(BUF_BASE, valid_bytes.len() as u32, 0), (mib as u64, 4, 0)]);
            verify_one(&mut dev);

            // 7. Dangling NEXT (desc 0 -> desc 1, desc 1 has NEXT pointing out of range).
            let head = dev.next_desc_ifq;
            let second = (head + 1) % 32;
            dev.ifq.dtable[usize::from(head)].set(
                BUF_BASE,
                valid_bytes.len() as u32,
                VIRTQ_DESC_F_NEXT,
                second,
            );
            dev.ifq.dtable[usize::from(second)].set(BUF_BASE, 4, VIRTQ_DESC_F_NEXT, 999);
            dev.next_desc_ifq = (head + 2) % 32;
            let avail_idx = dev.ifq.avail.idx.get();
            dev.ifq.avail.ring[usize::from(avail_idx) % 32].set(head);
            dev.ifq.avail.idx.set(avail_idx.wrapping_add(1));
            verify_one(&mut dev);

            // 8. Indirect flag.
            dev.push_ifq_chain(&[(BUF_BASE, valid_bytes.len() as u32, VIRTQ_DESC_F_INDIRECT)]);
            verify_one(&mut dev);

            // 9. Five descriptors (> MAX_DESCRIPTORS = 4).
            dev.push_ifq_chain(&[
                (BUF_BASE, 4, 0),
                (BUF_BASE, 4, 0),
                (BUF_BASE, 4, 0),
                (BUF_BASE, 4, 0),
                (BUF_BASE, 4, 0),
            ]);
            verify_one(&mut dev);
        }

        #[test]
        fn ifq_snapshot_bounds_one_kick() {
            let host_page = linux::host_page_size();
            let pages_per_host = (host_page / FOUR_K) as u32;
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 2 * (1 << 20))]).unwrap();
            let base_pfn = DATA_BASE_PFN.next_multiple_of(pages_per_host);
            fill_pages(&mem, base_pfn..base_pfn + 3 * pages_per_host, 0xff);

            let mut dev = ResizeTestDevice::new(&mem, true);
            for i in 0..3u32 {
                let pfns: Vec<u32> =
                    (base_pfn + i * pages_per_host..base_pfn + (i + 1) * pages_per_host).collect();
                dev.push_ifq_pfns(&mem, BUF_BASE + u64::from(i) * 0x1000, &pfns);
            }
            // Expose only the first 2 chains for the first kick; leave chain 3 unpublished.
            dev.ifq.avail.idx.set(2);
            dev.kick_ifq();
            assert_eq!(dev.ifq.used.idx.get(), 2);
            assert_eq!(
                dev.balloon.state().advised_pages,
                u64::from(2 * pages_per_host)
            );
            assert!(
                page_bytes(&mem, base_pfn + 2 * pages_per_host)
                    .iter()
                    .all(|&b| b == 0xff)
            );

            // Second kick publishes and processes the 3rd chain.
            dev.ifq.avail.idx.set(3);
            dev.kick_ifq();
            assert_eq!(dev.ifq.used.idx.get(), 3);
            assert_eq!(
                dev.balloon.state().advised_pages,
                u64::from(3 * pages_per_host)
            );
        }

        #[test]
        fn ifq_count_above_queue_size_is_inert() {
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 1 << 20)]).unwrap();
            let mut dev = ResizeTestDevice::with_queue_size(&mem, true, 16);
            dev.ifq.avail.idx.set(17);
            dev.kick_ifq();
            assert_eq!(dev.ifq.used.idx.get(), 0);
            assert_eq!(dev.used_signals(), 0);
            assert!(dev.balloon.ifq_warned);
        }

        #[test]
        fn ifq_unpoppable_head_stops() {
            let host_page = linux::host_page_size();
            let pages_per_host = (host_page / FOUR_K) as u32;
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 2 * (1 << 20))]).unwrap();
            let base_pfn = DATA_BASE_PFN.next_multiple_of(pages_per_host);
            fill_pages(&mem, base_pfn..base_pfn + 2 * pages_per_host, 0xff);

            let mut dev = ResizeTestDevice::new(&mem, true);
            let pfn0: Vec<u32> = (base_pfn..base_pfn + pages_per_host).collect();
            let pfn1: Vec<u32> =
                (base_pfn + pages_per_host..base_pfn + 2 * pages_per_host).collect();
            // Chain 0: valid.
            dev.push_ifq_pfns(&mem, BUF_BASE, &pfn0);
            // Chain 1: unpoppable head (descriptor index >= queue size).
            let avail_idx = dev.ifq.avail.idx.get();
            dev.ifq.avail.ring[usize::from(avail_idx) % 16].set(999);
            dev.ifq.avail.idx.set(avail_idx.wrapping_add(1));
            // Chain 2: valid, must not be reached after chain 1 fails to pop.
            dev.push_ifq_pfns(&mem, BUF_BASE + 0x1000, &pfn1);

            dev.kick_ifq();
            assert_eq!(dev.ifq.used.idx.get(), 1);
            assert_eq!(dev.used_signals(), 1);
            assert_eq!(dev.balloon.state().advised_pages, u64::from(pages_per_host));
            assert!(
                page_bytes(&mem, base_pfn + pages_per_host)
                    .iter()
                    .all(|&b| b == 0xff)
            );
            assert!(dev.balloon.ifq_warned);
        }

        fn assert_bad_ring_is_inert_through_mmio(queue_index: u32) {
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 65536)]).unwrap();
            let last = 65536 - 16 * 128;
            // Unaligned and out-of-RAM descriptor table, avail ring, and used ring.
            let bad_configs = [
                (128, 1, last - 1, 0, 4096),  // unaligned desc_table
                (128, 1, last + 16, 0, 4096), // out-of-RAM desc_table
                (128, 1, last, 1, 4096),      // unaligned avail_ring
                (128, 1, last, 65536, 4096),  // out-of-RAM avail_ring
                (128, 1, last, 0, 4098),      // unaligned used_ring
                (128, 1, last, 0, 65536),     // out-of-RAM used_ring
            ];

            for (size, ready, desc, avail, used) in bad_configs {
                let mut b = Balloon::new().unwrap();
                b.enable_resize();
                let balloon = Arc::new(Mutex::new(b));
                let mut transport =
                    MmioTransport::new(mem.clone(), DummyIrqChip::new().into(), balloon.clone())
                        .unwrap();
                let mut write = |reg, value: u32| transport.write(0, reg, &value.to_le_bytes());
                write(0x70, INIT);
                write(0x70, ACKNOWLEDGE);
                write(0x70, ACKNOWLEDGE | DRIVER);
                write(0x70, ACKNOWLEDGE | DRIVER | FEATURES_OK);
                write(0x30, queue_index);
                write(0x38, size);
                write(0x80, desc);
                write(0x90, avail);
                write(0xa0, used);
                write(0x44, ready);
                write(0x70, ACKNOWLEDGE | DRIVER | FEATURES_OK | DRIVER_OK);
                assert!(balloon.lock().unwrap().is_activated());

                // Kick the configured queue through MMIO QueueNotify.
                write(0x50, queue_index);
                {
                    let mut dev = balloon.lock().unwrap();
                    if queue_index == IFQ_INDEX as u32 {
                        dev.handle_ifq_event(&EpollEvent::new(EventSet::IN, 0));
                        assert!(dev.ifq_warned);
                    } else {
                        dev.handle_dfq_event(&EpollEvent::new(EventSet::IN, 0));
                        assert!(dev.dfq_warned);
                    }
                    assert_eq!(dev.state().advised_pages, 0);
                }
                let mut irq_status = [0u8; 4];
                transport.read(0, 0x60, &mut irq_status);
                assert_eq!(u32::from_le_bytes(irq_status), 0);
                // If used ring was inside RAM (0x1000), nothing was written to used.idx.
                if used == 4096 {
                    assert_eq!(mem.read_obj::<u16>(GuestAddress(4098)).unwrap(), 0);
                }
            }

            // Positive control: a valid ring on the same queue through MmioTransport processes
            // a chain and raises VIRTIO_MMIO_INT_VRING.
            let mem_ok = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 1 << 20)]).unwrap();
            let vq = crate::virtio::queue::tests::VirtQueue::new(GuestAddress(0), &mem_ok, 16);
            let q = vq.create_queue();
            mem_ok
                .write_slice(&DATA_BASE_PFN.to_le_bytes(), GuestAddress(0x10000))
                .unwrap();
            vq.dtable[0].set(0x10000, 4, 0, 0);
            vq.avail.ring[0].set(0);
            vq.avail.idx.set(1);
            let mut b = Balloon::new().unwrap();
            b.enable_resize();
            let balloon = Arc::new(Mutex::new(b));
            let mut transport =
                MmioTransport::new(mem_ok.clone(), DummyIrqChip::new().into(), balloon.clone())
                    .unwrap();
            let mut write = |reg, value: u32| transport.write(0, reg, &value.to_le_bytes());
            write(0x70, INIT);
            write(0x70, ACKNOWLEDGE);
            write(0x70, ACKNOWLEDGE | DRIVER);
            write(0x70, ACKNOWLEDGE | DRIVER | FEATURES_OK);
            write(0x30, queue_index);
            write(0x38, 16);
            write(0x80, q.desc_table.0 as u32);
            write(0x90, q.avail_ring.0 as u32);
            write(0xa0, q.used_ring.0 as u32);
            write(0x44, 1);
            write(0x70, ACKNOWLEDGE | DRIVER | FEATURES_OK | DRIVER_OK);
            write(0x50, queue_index);
            {
                let mut dev = balloon.lock().unwrap();
                if queue_index == IFQ_INDEX as u32 {
                    dev.handle_ifq_event(&EpollEvent::new(EventSet::IN, 0));
                    assert!(!dev.ifq_warned);
                } else {
                    dev.handle_dfq_event(&EpollEvent::new(EventSet::IN, 0));
                    assert!(!dev.dfq_warned);
                }
            }
            assert_eq!(vq.used.idx.get(), 1);
            let mut irq_status = [0u8; 4];
            transport.read(0, 0x60, &mut irq_status);
            assert_eq!(
                u32::from_le_bytes(irq_status) & crate::virtio::VIRTIO_MMIO_INT_VRING,
                crate::virtio::VIRTIO_MMIO_INT_VRING
            );
        }

        #[test]
        fn ifq_bad_ring_is_inert() {
            assert_bad_ring_is_inert_through_mmio(IFQ_INDEX as u32);
        }

        #[test]
        fn dfq_bad_ring_is_inert() {
            assert_bad_ring_is_inert_through_mmio(DFQ_INDEX as u32);
        }

        #[test]
        fn dfq_snapshot_bounds_one_kick() {
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 1 << 20)]).unwrap();
            let mut dev = ResizeTestDevice::new(&mem, true);
            for _ in 0..3 {
                dev.push_dfq_chain(&[(BUF_BASE, 4, 0)]);
            }
            dev.dfq.avail.idx.set(2);
            dev.kick_dfq();
            assert_eq!(dev.dfq.used.idx.get(), 2);
            assert_eq!(dev.used_signals(), 1);

            dev.dfq.avail.idx.set(3);
            dev.kick_dfq();
            assert_eq!(dev.dfq.used.idx.get(), 3);
            assert_eq!(dev.used_signals(), 2);
        }

        #[test]
        fn dfq_count_above_queue_size_is_inert() {
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 1 << 20)]).unwrap();
            let mut dev = ResizeTestDevice::with_queue_size(&mem, true, 16);
            dev.dfq.avail.idx.set(17);
            dev.kick_dfq();
            assert_eq!(dev.dfq.used.idx.get(), 0);
            assert_eq!(dev.used_signals(), 0);
            assert!(dev.balloon.dfq_warned);
        }

        #[test]
        fn dfq_unpoppable_head_stops() {
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 1 << 20)]).unwrap();
            let mut dev = ResizeTestDevice::new(&mem, true);
            dev.push_dfq_chain(&[(BUF_BASE, 4, 0)]);
            let avail_idx = dev.dfq.avail.idx.get();
            dev.dfq.avail.ring[usize::from(avail_idx) % 16].set(999);
            dev.dfq.avail.idx.set(avail_idx.wrapping_add(1));
            dev.push_dfq_chain(&[(BUF_BASE, 4, 0)]);

            dev.kick_dfq();
            assert_eq!(dev.dfq.used.idx.get(), 1);
            assert_eq!(dev.used_signals(), 1);
            assert!(dev.balloon.dfq_warned);
        }

        #[test]
        fn deflate_is_acked_without_memory_access() {
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 1 << 20)]).unwrap();
            let mut dev = ResizeTestDevice::new(&mem, true);
            // Out-of-RAM address + writable + indirect flags: deflate must ignore payload.
            dev.push_dfq_chain(&[(u64::MAX, 4096, VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_INDIRECT)]);
            dev.kick_dfq();

            assert_eq!(dev.dfq.used.idx.get(), 1);
            assert_eq!(dev.dfq.used.ring[0].get().len, 0);
            assert_eq!(dev.used_signals(), 1);
            let st = dev.balloon.state();
            assert_eq!(st.advised_pages, 0);
            assert_eq!(st.rejected_pfns, 0);
            assert_eq!(st.rejected_chains, 0);
        }

        #[test]
        fn target_and_actual() {
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 1 << 20)]).unwrap();
            let mut balloon = Balloon::new().unwrap();
            balloon.enable_resize();

            // Target stored before activation is visible in read_config with notified: false.
            let pre = balloon.inflate_to(100);
            assert_eq!(pre.before.target_pages, 0);
            assert!(!pre.notified);
            let mut cfg = [0u8; 8];
            balloon.read_config(0, &mut cfg);
            assert_eq!(u32::from_le_bytes(cfg[0..4].try_into().unwrap()), 100);
            assert_eq!(u32::from_le_bytes(cfg[4..8].try_into().unwrap()), 0);

            // Activate and update target: raises one config interrupt and `before` excludes change.
            let mut dev = ResizeTestDevice::new(&mem, true);
            let c1 = dev.balloon.inflate_to(250);
            assert_eq!(c1.before.target_pages, 0);
            assert!(c1.notified);
            assert_eq!(dev.config_signals(), 1);
            assert_eq!(dev.balloon.state().target_pages, 250);
            dev.balloon.read_config(0, &mut cfg);
            assert_eq!(u32::from_le_bytes(cfg[0..4].try_into().unwrap()), 250);

            // write_config(4, 4 bytes) updates `actual`.
            dev.balloon.write_config(4, &123u32.to_le_bytes());
            assert_eq!(dev.balloon.state().actual_pages, 123);
            dev.balloon.read_config(0, &mut cfg);
            assert_eq!(u32::from_le_bytes(cfg[4..8].try_into().unwrap()), 123);

            // Other writes are dropped.
            dev.balloon.write_config(0, &999u32.to_le_bytes());
            dev.balloon.write_config(4, &[1, 2]);
            dev.balloon.write_config(4, &[1, 2, 3, 4, 5, 6, 7, 8]);
            dev.balloon.write_config(8, &555u32.to_le_bytes());
            assert_eq!(dev.balloon.state().target_pages, 250);
            assert_eq!(dev.balloon.state().actual_pages, 123);
        }

        #[test]
        fn failed_inflate_notification_restores_target() {
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 1 << 20)]).unwrap();
            let mut dev = ResizeTestDevice::new(&mem, true);
            assert!(dev.balloon.inflate_to(100).notified);
            assert_eq!(dev.balloon.state().target_pages, 100);

            dev.irq.fail_config.store(true, Ordering::SeqCst);
            let res = dev.balloon.inflate_to(500);
            assert_eq!(res.before.target_pages, 100);
            assert!(!res.notified);
            assert_eq!(dev.balloon.state().target_pages, 100);
            let mut buf = [0u8; 4];
            dev.balloon.read_config(0, &mut buf);
            assert_eq!(u32::from_le_bytes(buf), 100);
        }

        #[test]
        fn failed_clear_notification_keeps_zero() {
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 1 << 20)]).unwrap();
            let mut dev = ResizeTestDevice::new(&mem, true);
            assert!(dev.balloon.inflate_to(100).notified);

            dev.irq.fail_config.store(true, Ordering::SeqCst);
            let res = dev.balloon.clear_target();
            assert_eq!(res.before.target_pages, 100);
            assert!(!res.notified);
            assert_eq!(dev.balloon.state().target_pages, 0);
            let mut buf = [0u8; 4];
            dev.balloon.read_config(0, &mut buf);
            assert_eq!(u32::from_le_bytes(buf), 0);
        }

        #[test]
        fn resize_off_is_unchanged() {
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 1 << 20)]).unwrap();
            fill_pages(&mem, DATA_BASE_PFN..DATA_BASE_PFN + 16, 0xff);
            let mut dev = ResizeTestDevice::new(&mem, false);

            assert_eq!(dev.balloon.avail_features(), AVAIL_FEATURES);
            dev.balloon.write_config(4, &42u32.to_le_bytes());
            assert_eq!(dev.balloon.state().actual_pages, 0);

            dev.push_ifq_pfns(&mem, BUF_BASE, &[DATA_BASE_PFN]);
            dev.push_dfq_chain(&[(BUF_BASE, 4, 0)]);
            dev.kick_ifq();
            dev.kick_dfq();

            assert_eq!(dev.ifq.used.idx.get(), 0);
            assert_eq!(dev.dfq.used.idx.get(), 0);
            assert_eq!(dev.used_signals(), 0);
            assert_eq!(dev.balloon.state().advised_pages, 0);
            assert!(page_bytes(&mem, DATA_BASE_PFN).iter().all(|&b| b == 0xff));
        }

        #[test]
        fn deflate_on_oom_offered_only_with_resize() {
            let deflate_bit = 1u64 << uapi::VIRTIO_BALLOON_F_DEFLATE_ON_OOM;
            let must_tell_host_bit = 1u64 << 0;
            let reporting_bit = 1u64 << uapi::VIRTIO_BALLOON_F_REPORTING;

            let mut balloon = Balloon::new().unwrap();
            assert_eq!(balloon.avail_features() & deflate_bit, 0);
            assert_eq!(balloon.avail_features() & must_tell_host_bit, 0);
            assert_ne!(balloon.avail_features() & reporting_bit, 0);

            balloon.enable_resize();
            assert_ne!(balloon.avail_features() & deflate_bit, 0);
            assert_eq!(balloon.avail_features() & must_tell_host_bit, 0);
            assert_ne!(balloon.avail_features() & reporting_bit, 0);
        }

        #[test]
        fn reset_clears_actual_keeps_target() {
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 1 << 20)]).unwrap();
            let mut dev = ResizeTestDevice::new(&mem, true);
            assert!(dev.balloon.inflate_to(300).notified);
            dev.balloon.write_config(4, &200u32.to_le_bytes());
            assert_eq!(dev.balloon.state().target_pages, 300);
            assert_eq!(dev.balloon.state().actual_pages, 200);

            assert!(dev.balloon.reset());
            assert_eq!(dev.balloon.state().target_pages, 300);
            assert_eq!(dev.balloon.state().actual_pages, 0);
            let mut cfg = [0u8; 8];
            dev.balloon.read_config(0, &mut cfg);
            assert_eq!(u32::from_le_bytes(cfg[0..4].try_into().unwrap()), 300);
            assert_eq!(u32::from_le_bytes(cfg[4..8].try_into().unwrap()), 0);
        }
    }
}
