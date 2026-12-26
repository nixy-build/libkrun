use vm_memory::GuestMemoryMmap;

use super::PFN_SHIFT;
use super::device::{FreeRange, coalesce};

pub(super) fn host_page_size() -> usize {
    // SAFETY: sysconf(_SC_PAGESIZE) has no preconditions.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(size)
        .ok()
        .filter(|&s| s > 0 && s.is_power_of_two())
        .unwrap_or(1 << PFN_SHIFT)
}

pub(super) fn madvise_dontneed(addr: *mut u8, len: usize) -> bool {
    // SAFETY: addr..addr+len is trimmed inward from a validated private
    // anonymous guest RAM region whose contents the guest has ballooned.
    unsafe { libc::madvise(addr.cast(), len, libc::MADV_DONTNEED) == 0 }
}

/// Coalesces `ranges`, shrinks each contiguous run inward to whole `host_page`
/// boundaries by host virtual address, and discards each run with `discard`.
/// Returns the number of 4 KiB pages successfully advised.
pub(super) fn release_pages(
    mem: &GuestMemoryMmap,
    ranges: Vec<FreeRange>,
    host_page: usize,
    mut discard: impl FnMut(*mut u8, usize) -> bool,
) -> u64 {
    if host_page == 0 || !host_page.is_power_of_two() {
        return 0;
    }
    let mask = host_page - 1;
    let mut advised_4k = 0u64;
    for range in coalesce(mem, ranges) {
        let start = range.host_addr as usize;
        let Some(end) = start.checked_add(range.len) else {
            continue;
        };
        let Some(aligned_start) = start.checked_add(mask).map(|v| v & !mask) else {
            continue;
        };
        let aligned_end = end & !mask;
        if aligned_end <= aligned_start {
            continue;
        }
        let len = aligned_end - aligned_start;
        let ptr = range.host_addr.wrapping_add(aligned_start - start);
        if discard(ptr, len) {
            advised_4k += (len >> PFN_SHIFT) as u64;
        }
    }
    advised_4k
}

/// Gives the pages of free page reports back to the host with madvise(MADV_DONTNEED).
#[derive(Default)]
pub(super) struct FreePageReclaim;

impl FreePageReclaim {
    /// Whether another report can be taken from the queue. Reports are released right away, so
    /// it always can.
    pub(super) fn can_take_report(&self) -> bool {
        true
    }

    /// Gives the pages of a report back to the host. That's done right away, so this returns
    /// false: the report can be used right away.
    pub(super) fn release(
        &mut self,
        mem: &GuestMemoryMmap,
        head: u16,
        ranges: Vec<FreeRange>,
    ) -> bool {
        self.release_with(mem, head, ranges, |range| {
            // SAFETY: the range is guest memory, whose contents the guest has given up.
            unsafe { libc::madvise(range.host_addr.cast(), range.len, libc::MADV_DONTNEED) };
        })
    }

    /// Like [`FreePageReclaim::release`], with `discard` giving back each run of adjacent ranges.
    /// The tests use it to count the calls.
    pub(super) fn release_with(
        &mut self,
        mem: &GuestMemoryMmap,
        _head: u16,
        ranges: Vec<FreeRange>,
        mut discard: impl FnMut(&FreeRange),
    ) -> bool {
        for range in coalesce(mem, ranges) {
            discard(&range);
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use vm_memory::{Bytes, GuestAddress, GuestMemoryBackend};

    use super::super::test_util::TestDevice;
    use super::*;

    /// A multiple of the page size of every host.
    const PAGE: usize = 64 << 10;
    const PAGES: usize = 16;

    #[test]
    fn test_released_ranges_read_as_zeroes() {
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), PAGES * PAGE)]).unwrap();
        mem.write_slice(&vec![0xff; PAGES * PAGE], GuestAddress(0))
            .unwrap();

        // (first page, pages)
        let released = [(1, 1), (2, 2), (8, 1), (15, 1)];
        let ranges = released
            .iter()
            .map(|&(page, pages)| {
                FreeRange::new(&mem, GuestAddress((page * PAGE) as u64), pages * PAGE).unwrap()
            })
            .collect();
        assert!(!FreePageReclaim.release(&mem, 0, ranges));

        let mut contents = vec![0; PAGES * PAGE];
        mem.read_slice(&mut contents, GuestAddress(0)).unwrap();
        for (page, contents) in contents.chunks(PAGE).enumerate() {
            let is_released = released
                .iter()
                .any(|&(first, pages)| (first..first + pages).contains(&page));
            let expected = if is_released { 0 } else { 0xff };
            assert!(contents.iter().all(|&b| b == expected), "page {page}");
        }
    }

    #[test]
    fn test_process_frq_releases_only_reported_ranges_within_guest_memory() {
        const MIB: usize = 1 << 20;
        // A hole of 3 MiB between two regions.
        let mem = GuestMemoryMmap::from_ranges(&[
            (GuestAddress(0), MIB),
            (GuestAddress(4 * MIB as u64), MIB),
        ])
        .unwrap();
        // The free page reporting queue is at the start of the first region.
        let (first, second) = (8 * PAGE, 4 * MIB);
        mem.write_slice(&vec![0xff; MIB - first], GuestAddress(first as u64))
            .unwrap();
        mem.write_slice(&vec![0xff; MIB], GuestAddress(second as u64))
            .unwrap();

        let mut dev = TestDevice::new(&mem);
        let released = [(9 * PAGE, PAGE), (11 * PAGE, 2 * PAGE)];
        let outside = [
            // Past the end of the first region, in the hole, and from the hole into the second
            // region. Releasing what is within a region would give pages back that the guest
            // didn't report.
            (MIB - PAGE, 2 * PAGE),
            (2 * MIB, PAGE),
            (second - PAGE, 2 * PAGE),
        ];
        let report: Vec<_> = released
            .iter()
            .chain(&outside)
            .map(|&(addr, len)| (addr as u64, len as u32))
            .collect();
        dev.report(&report);
        assert!(dev.balloon.process_frq());
        assert_eq!(dev.used(), 1);
        assert_eq!(dev.pending(&mem), 0);

        for (start, len) in [(first, MIB - first), (second, MIB)] {
            let mut contents = vec![0; len];
            mem.read_slice(&mut contents, GuestAddress(start as u64))
                .unwrap();
            for (page, contents) in contents.chunks(PAGE).enumerate() {
                let addr = start + page * PAGE;
                let is_released = released
                    .iter()
                    .any(|&(first, len)| (first..first + len).contains(&addr));
                let expected = if is_released { 0 } else { 0xff };
                assert!(contents.iter().all(|&b| b == expected), "page at {addr:#x}");
            }
        }
    }

    #[test]
    fn release_trims_to_whole_host_pages() {
        const HOST_64K: usize = 64 << 10;
        const FOUR_K: usize = 4 << 10;
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 8 * HOST_64K)]).unwrap();
        let base = mem
            .get_slice(GuestAddress(0), 8 * HOST_64K)
            .unwrap()
            .ptr_guard_mut()
            .as_ptr() as usize;
        // Find a guest offset within `mem` whose host address is 64 KiB aligned.
        let aligned_guest = ((HOST_64K - (base % HOST_64K)) % HOST_64K) as u64;
        assert_eq!((base + aligned_guest as usize) % HOST_64K, 0);

        let range = |offset: u64, len: usize| {
            FreeRange::new(&mem, GuestAddress(aligned_guest + offset), len).unwrap()
        };

        // 1.5 host pages (96 KiB) starting at a 64 KiB boundary releases exactly 1 host page (16 * 4 KiB).
        let mut calls = Vec::new();
        let advised = release_pages(
            &mem,
            vec![range(0, HOST_64K + HOST_64K / 2)],
            HOST_64K,
            |ptr, len| {
                calls.push((ptr as usize, len));
                true
            },
        );
        assert_eq!(advised, (HOST_64K / FOUR_K) as u64);
        assert_eq!(calls, vec![(base + aligned_guest as usize, HOST_64K)]);

        // 1.5 host pages starting halfway (+32 KiB) trims inward to the upper 64 KiB host page.
        calls.clear();
        let advised = release_pages(
            &mem,
            vec![range((HOST_64K / 2) as u64, HOST_64K + HOST_64K / 2)],
            HOST_64K,
            |ptr, len| {
                calls.push((ptr as usize, len));
                true
            },
        );
        assert_eq!(advised, (HOST_64K / FOUR_K) as u64);
        assert_eq!(
            calls,
            vec![(base + aligned_guest as usize + HOST_64K, HOST_64K)]
        );

        // 1.5 host pages starting at +16 KiB straddles one boundary without covering a full 64 KiB page.
        calls.clear();
        let advised = release_pages(
            &mem,
            vec![range((HOST_64K / 4) as u64, HOST_64K + HOST_64K / 2)],
            HOST_64K,
            |ptr, len| {
                calls.push((ptr as usize, len));
                true
            },
        );
        assert_eq!(advised, 0);
        assert!(calls.is_empty());

        // A single 4 KiB page releases nothing on a 64 KiB host.
        calls.clear();
        let advised = release_pages(&mem, vec![range(0, FOUR_K)], HOST_64K, |ptr, len| {
            calls.push((ptr as usize, len));
            true
        });
        assert_eq!(advised, 0);
        assert!(calls.is_empty());

        // Failed discard does not count toward advised pages.
        let advised = release_pages(&mem, vec![range(0, HOST_64K)], HOST_64K, |_, _| false);
        assert_eq!(advised, 0);
    }
}
