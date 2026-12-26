// SPDX-License-Identifier: Apache-2.0
//! Shared virtqueue ring and guest RAM boundary checks for Linux virtio devices.

use vm_memory::{Address, GuestAddress, GuestMemoryBackend, GuestMemoryMmap, GuestMemoryRegion};

use super::Queue;

// A range must fit in one real RAM region. Checking just the last
// address misses holes and permits partial writes on cross-region I/O.
pub(in crate::virtio) fn in_ram(mem: &GuestMemoryMmap, addr: GuestAddress, len: u64) -> bool {
    len > 0
        && mem.find_region(addr).is_some_and(|region| {
            addr.checked_add(len - 1)
                .is_some_and(|end| end <= region.last_addr())
        })
}

pub(in crate::virtio) fn valid_queue(queue: &Queue, mem: &GuestMemoryMmap, depth: u16) -> bool {
    let n = u64::from(queue.size);
    queue.ready
        && queue.size.is_power_of_two()
        && queue.size <= queue.max_size.min(depth)
        && queue.desc_table.0.is_multiple_of(16)
        && queue.avail_ring.0.is_multiple_of(2)
        && queue.used_ring.0.is_multiple_of(4)
        && in_ram(mem, queue.desc_table, 16 * n)
        && in_ram(mem, queue.avail_ring, 6 + 2 * n)
        && in_ram(mem, queue.used_ring, 6 + 8 * n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtio::queue::tests::VirtQueue;

    #[test]
    fn ring_spanning_a_hole_or_device_window_is_invalid() {
        let mem = GuestMemoryMmap::from_ranges(&[
            (GuestAddress(0), 65536),
            (GuestAddress(65536 + 4096), 4096),
        ])
        .unwrap();
        let table = VirtQueue::new(GuestAddress(0), &mem, 128);
        let mut queue = table.create_queue();
        assert!(valid_queue(&queue, &mem, 128));
        queue.used_ring = GuestAddress(65536 + 4096 - 512);
        assert!(!valid_queue(&queue, &mem, 128));
        queue.used_ring = GuestAddress(1 << 32);
        assert!(!valid_queue(&queue, &mem, 128));
        queue.used_ring = GuestAddress(u64::MAX - 3);
        assert!(!valid_queue(&queue, &mem, 128));
    }

    #[test]
    fn in_ram_and_valid_queue_inclusive_end_boundaries() {
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 65536)]).unwrap();
        assert!(!in_ram(&mem, GuestAddress(0), 0));
        assert!(in_ram(&mem, GuestAddress(0), 65536));
        assert!(in_ram(&mem, GuestAddress(65532), 4));
        assert!(!in_ram(&mem, GuestAddress(65533), 4));
        assert!(!in_ram(&mem, GuestAddress(65536), 1));
        assert!(!in_ram(&mem, GuestAddress(u64::MAX), 2));

        // Descriptor table flush with the end of RAM at depth 128 fits; one step past fails.
        let last = 65536 - 16 * 128;
        let table = VirtQueue::new(GuestAddress(0), &mem, 128);
        let mut queue = table.create_queue();
        queue.desc_table = GuestAddress(last);
        queue.avail_ring = GuestAddress(0);
        queue.used_ring = GuestAddress(4096);
        assert!(valid_queue(&queue, &mem, 128));

        queue.desc_table = GuestAddress(last + 16);
        assert!(!valid_queue(&queue, &mem, 128));

        // Queue size exceeding caller's depth limit is rejected even if <= max_size.
        let table256 = VirtQueue::new(GuestAddress(0), &mem, 256);
        let queue256 = table256.create_queue();
        assert!(!valid_queue(&queue256, &mem, 128));
        assert!(valid_queue(&queue256, &mem, 256));
    }
}
