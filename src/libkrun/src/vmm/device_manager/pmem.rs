//! File mappings live outside GuestMemoryMmap: only KVM addresses them.
//! No virtqueue or host-side RAM operation may borrow the mapped bytes.
use std::fs::File;
use std::io;
use std::ops::Range;
use std::os::fd::AsRawFd;
use std::ptr::NonNull;
use std::sync::Arc;

pub const SUBSECTION: u64 = 1 << 21;
pub const SECTION: u64 = 1 << 27;

pub struct Mapping {
    addr: NonNull<libc::c_void>,
    len: usize,
}

// SAFETY: no Rust references to mapped data are created. The shared file
// is never writable through this mapping, and only its last owner unmaps it.
unsafe impl Send for Mapping {}
// SAFETY: sharing the address for read-only KVM slots creates no mutable alias.
unsafe impl Sync for Mapping {}

impl Mapping {
    pub fn new(file: File) -> io::Result<Self> {
        let fd = file.as_raw_fd();
        // SAFETY: F_GETFL takes no extra argument; file is alive here.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 {
            return Err(io::Error::last_os_error());
        }
        let meta = file.metadata()?;
        let length = meta.len();
        if !meta.is_file()
            || flags & (libc::O_PATH | libc::O_ACCMODE) != libc::O_RDONLY
            || length == 0
            || !length.is_multiple_of(SUBSECTION)
            || length > isize::MAX as u64
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "pmem needs a read-only regular file of positive size in 2 MiB units",
            ));
        }
        Self::map(file, length as usize)
    }

    fn map(file: File, len: usize) -> io::Result<Self> {
        let fd = file.as_raw_fd();
        // SAFETY: the kernel chooses a new range, with offset zero and only
        // read permission. The mapping references the inode independently.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let Some(addr) = NonNull::new(ptr) else {
            // SAFETY: mmap succeeded but a null HVA cannot become a slot.
            unsafe {
                libc::munmap(ptr, len);
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "null pmem address",
            ));
        };
        drop(file);
        Ok(Self { addr, len })
    }

    pub fn host_addr(&self) -> u64 {
        self.addr.as_ptr() as u64
    }

    pub fn len(&self) -> u64 {
        self.len as u64
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: this owns exactly the range returned by mmap. Slot owners
        // hold an Arc until their VM and vCPU descriptors are closed.
        unsafe {
            libc::munmap(self.addr.as_ptr(), self.len);
        }
    }
}

#[derive(Clone)]
pub struct Window {
    pub range: Range<u64>,
    pub mapping: Arc<Mapping>,
}

impl Window {
    pub fn new(cursor: u64, mapping: Arc<Mapping>, occupied_through: u64) -> Option<Self> {
        let start = cursor.checked_next_multiple_of(SECTION)?;
        let end = start.checked_add(mapping.len())?;
        // The x86 MMIO hole, legacy devices and firmware are below 4 GiB.
        // The high-water mark also covers RAM above the hole and prior SHM.
        if start < arch::x86_64::layout::FIRST_ADDR_PAST_32BITS
            || cursor <= occupied_through
            || end > (1 << 52)
        {
            return None;
        }
        Some(Self {
            range: start..end,
            mapping,
        })
    }
}

#[cfg(test)]
pub(crate) fn fixture() -> Arc<Mapping> {
    use std::os::unix::fs::FileExt;
    use vmm_sys_util::tempfile::TempFile;
    let scratch = TempFile::new().unwrap();
    let writer = File::options().write(true).open(scratch.as_path()).unwrap();
    writer.set_len(SUBSECTION).unwrap();
    writer.write_all_at(b"media", 0).unwrap();
    drop(writer);
    Arc::new(Mapping::new(File::open(scratch.as_path()).unwrap()).unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ReadOnlyPmemDevice;
    use std::fs::OpenOptions;
    use std::os::unix::fs::OpenOptionsExt;
    use vmm_sys_util::tempfile::TempFile;

    #[test]
    fn checks_fd_kind_access_and_size() {
        let file = TempFile::new().unwrap();
        let path = file.as_path();
        let rw = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        let build = ReadOnlyPmemDevice::from_file;
        for bad in [0, 1, SUBSECTION - 1, SUBSECTION + 1] {
            rw.set_len(bad).unwrap();
            assert!(build(File::open(path).unwrap()).is_err());
        }
        rw.set_len(SUBSECTION).unwrap();
        assert!(build(rw).is_err());
        assert!(build(File::open("/tmp").unwrap()).is_err());
        assert!(build(File::open("/dev/null").unwrap()).is_err());
        assert!(
            build(
                OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_PATH)
                    .open(path)
                    .unwrap()
            )
            .is_err()
        );
        // The syscall must fail for a range larger than the address space.
        assert!(Mapping::map(File::open(path).unwrap(), usize::MAX).is_err());
        assert!(build(File::open(path).unwrap()).is_ok());
    }

    #[test]
    fn mapping_survives_fd_and_path_but_not_last_owner() {
        let mapping = fixture();
        let addr = mapping.host_addr();
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let prefix = format!("{addr:x}-{:x} r--s 00000000 ", addr + SUBSECTION);
        assert!(maps.lines().any(|line| line.starts_with(&prefix)));
        // SAFETY: the test owns the mapping of the initialized 5-byte prefix.
        let bytes = unsafe { std::slice::from_raw_parts(addr as *const u8, 5) };
        assert_eq!(bytes, b"media");
        let weak = Arc::downgrade(&mapping);
        drop(mapping);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn gap_is_reserved_and_outside_both_memory_maps() {
        use super::super::shm::ShmManager;
        use arch::ArchMemoryInfo;
        use vm_memory::{GuestAddress, GuestMemoryBackend, GuestMemoryMmap};
        let mut info = ArchMemoryInfo {
            shm_start_addr: 1 << 32,
            page_size: 4096,
            ..Default::default()
        };
        let mut manager = ShmManager::new(&info);
        let ram = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap();
        manager.reserve_pmem(2, fixture(), &mut info).unwrap();
        manager.reserve_pmem(5, fixture(), &mut info).unwrap();
        assert_eq!(
            manager.pmem(2).unwrap().range,
            (1 << 32)..(1 << 32) + SUBSECTION
        );
        let second = (1 << 32) + SECTION;
        assert_eq!(manager.pmem(5).unwrap().range, second..second + SUBSECTION);
        assert!(manager.pmem(3).is_none());
        assert_eq!(info.guest_last_addr, second + SUBSECTION - 1);
        assert!(manager.regions().next().is_none());
        assert_eq!(manager.hypervisor_memory(&ram).unwrap().num_regions(), 1);
        assert!(manager.reserve_pmem(2, fixture(), &mut info).is_err());
        assert_eq!(info.guest_last_addr, second + SUBSECTION - 1);
    }

    #[test]
    fn overlaps_low_reserved_hole_and_overflow_are_rejected() {
        let map = fixture();
        for (cursor, last) in [
            (0, 0),
            (1 << 31, 0),
            (1 << 32, 1 << 32),
            (1 << 32, (1 << 32) + 1),
            (u64::MAX, 0),
            (1 << 52, 0),
        ] {
            assert!(Window::new(cursor, map.clone(), last).is_none());
        }
    }
}
