//! Suspend-in-place for Linux x86_64 KVM VMs (`nixy-build/libkrun#5`).

use std::fmt::{Display, Formatter};
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::time::{Duration, Instant};

use vm_memory::{GuestMemoryBackend, GuestMemoryMmap, GuestMemoryRegion};

const CHUNK_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const SYNC_INTERVAL_BYTES: u64 = 256 * 1024 * 1024;
const PAGE_BYTES: usize = 4096;
const GATE_CLOSE_TIMEOUT: Duration = Duration::from_secs(2);

/// Result of a completed suspend-in-place operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuspendReport {
    pub ram_bytes: u64,
    pub written_bytes: u64,
    pub remerged: bool,
    pub micros: u64,
}

/// Failure of [`VmmHandle::suspend_to`](crate::VmmHandle::suspend_to) or
/// [`VmmHandle::wake`](crate::VmmHandle::wake).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SuspendError {
    /// Wrong power state for the requested transition.
    NotRunning,
    /// Image descriptor failed the contract check; nothing changed.
    Image(&'static str),
    /// A device thread held a RAM gate pass past the close deadline; VM runs again.
    Busy,
    /// Write or sync failed; VM runs again.
    Io { step: &'static str, errno: i32 },
    /// Caller's budget expired before commit; VM runs again.
    Deadline,
    /// Terminal failure: the worker process is about to exit.
    Stuck(String),
}

impl Display for SuspendError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotRunning => write!(f, "VM is not in the required power state"),
            Self::Image(why) => write!(f, "invalid suspend image: {why}"),
            Self::Busy => write!(f, "device thread held RAM gate past deadline"),
            Self::Io { step, errno } => write!(f, "suspend {step} failed: errno {errno}"),
            Self::Deadline => write!(f, "suspend budget expired"),
            Self::Stuck(why) => write!(f, "terminal suspend failure: {why}"),
        }
    }
}

impl std::error::Error for SuspendError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Power {
    Running,
    LegacyPaused,
    Suspended,
    Failed,
}

impl Power {
    pub(crate) fn can_legacy_pause(self) -> bool {
        self == Self::Running
    }

    pub(crate) fn can_legacy_resume(self) -> bool {
        self == Self::LegacyPaused
    }

    pub(crate) fn can_suspend(self) -> bool {
        self == Self::Running
    }

    /// Wake outcome: `Ok(false)` is a no-op (`Running`), `Ok(true)` wakes from `Suspended`,
    /// and `Err(SuspendError::NotRunning)` refuses `LegacyPaused` and `Failed`.
    pub(crate) fn wake_plan(self) -> Result<bool, SuspendError> {
        match self {
            Self::Running => Ok(false),
            Self::Suspended => Ok(true),
            Self::LegacyPaused | Self::Failed => Err(SuspendError::NotRunning),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RamBacking {
    AsBuilt,
    Image,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct RegionSpan {
    pub addr: *mut u8,
    pub len: usize,
    pub file_offset: u64,
}

pub(crate) trait MemOps {
    fn mprotect(&mut self, addr: *mut u8, len: usize, prot: libc::c_int) -> Result<(), i32>;
    fn pwrite(
        &mut self,
        fd: libc::c_int,
        buf: *const u8,
        len: usize,
        offset: u64,
    ) -> Result<usize, i32>;
    fn fdatasync(&mut self, fd: libc::c_int) -> Result<(), i32>;
    fn mmap_fixed(
        &mut self,
        addr: *mut u8,
        len: usize,
        fd: libc::c_int,
        offset: u64,
    ) -> Result<(), i32>;
    fn madvise_mergeable(&mut self, addr: *mut u8, len: usize) -> Result<(), i32>;
}

#[derive(Default)]
pub(crate) struct OsMemOps;

impl MemOps for OsMemOps {
    fn mprotect(&mut self, addr: *mut u8, len: usize, prot: libc::c_int) -> Result<(), i32> {
        let rc = unsafe { libc::mprotect(addr.cast(), len, prot) };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO))
        }
    }

    fn pwrite(
        &mut self,
        fd: libc::c_int,
        buf: *const u8,
        len: usize,
        offset: u64,
    ) -> Result<usize, i32> {
        let rc = unsafe { libc::pwrite64(fd, buf.cast(), len, offset as libc::off64_t) };
        if rc >= 0 {
            Ok(rc as usize)
        } else {
            Err(io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO))
        }
    }

    fn fdatasync(&mut self, fd: libc::c_int) -> Result<(), i32> {
        loop {
            let rc = unsafe { libc::fdatasync(fd) };
            if rc == 0 {
                return Ok(());
            }
            let errno = io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO);
            if errno == libc::EINTR {
                continue;
            }
            return Err(errno);
        }
    }

    fn mmap_fixed(
        &mut self,
        addr: *mut u8,
        len: usize,
        fd: libc::c_int,
        offset: u64,
    ) -> Result<(), i32> {
        let ptr = unsafe {
            libc::mmap(
                addr.cast(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_FIXED | libc::MAP_NORESERVE,
                fd,
                offset as libc::off_t,
            )
        };
        if ptr == libc::MAP_FAILED {
            Err(io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO))
        } else if ptr != addr.cast() {
            Err(libc::EINVAL)
        } else {
            Ok(())
        }
    }

    fn madvise_mergeable(&mut self, addr: *mut u8, len: usize) -> Result<(), i32> {
        let rc = unsafe { libc::madvise(addr.cast(), len, libc::MADV_MERGEABLE) };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO))
        }
    }
}

pub(crate) fn host_page_size() -> usize {
    let sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if sz > 0 { sz as usize } else { PAGE_BYTES }
}

/// Checks build-time RAM eligibility for suspend-in-place (whether or not KSM is on).
pub(crate) fn validate_ram_regions(ram: &GuestMemoryMmap) -> Result<(), String> {
    let page = host_page_size();
    let mut count = 0usize;
    for region in ram.iter() {
        count += 1;
        let flags = region.flags();
        if !region.owned()
            || region.file_offset().is_some()
            || flags & libc::MAP_TYPE != libc::MAP_PRIVATE
            || flags & libc::MAP_ANONYMOUS == 0
            || flags & libc::MAP_HUGETLB != 0
            || region.is_hugetlbfs() == Some(true)
        {
            return Err("suspendable VM requires owned private anonymous guest RAM".into());
        }
        let addr = region.as_ptr() as usize;
        let len = region.size();
        if len == 0 || !addr.is_multiple_of(page) || !len.is_multiple_of(page) {
            return Err("suspendable VM requires page-aligned non-empty guest RAM regions".into());
        }
    }
    if count == 0 {
        return Err("suspendable VM requires at least one guest RAM region".into());
    }
    Ok(())
}

/// Validates the caller-provided suspend image descriptor before mutating VM state.
pub(crate) fn validate_image(
    file: &File,
    expected_size: u64,
    current_image_id: Option<(u64, u64)>,
) -> Result<(u64, u64), SuspendError> {
    let fd = file.as_raw_fd();
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } != 0 {
        return Err(SuspendError::Image("fstat failed"));
    }
    if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
        return Err(SuspendError::Image("not a regular file"));
    }
    if st.st_nlink != 0 {
        return Err(SuspendError::Image("file is still linked"));
    }
    if st.st_size < 0 || (st.st_size as u64) != expected_size {
        return Err(SuspendError::Image("file size does not match RAM size"));
    }
    if st.st_blocks != 0 {
        return Err(SuspendError::Image("file already has allocated blocks"));
    }
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(SuspendError::Image("fcntl(F_GETFL) failed"));
    }
    if (flags & libc::O_ACCMODE) != libc::O_RDWR {
        return Err(SuspendError::Image("file is not open read-write"));
    }
    if (flags & libc::O_APPEND) != 0 {
        return Err(SuspendError::Image("file has O_APPEND set"));
    }
    let id = (st.st_dev, st.st_ino);
    if current_image_id == Some(id) {
        return Err(SuspendError::Image(
            "image inode matches currently mapped image",
        ));
    }
    Ok(id)
}

#[inline]
fn page_is_zero(page: &[u8]) -> bool {
    let (prefix, words, suffix) = unsafe { page.align_to::<u128>() };
    prefix.iter().all(|&b| b == 0)
        && words.iter().all(|&w| w == 0)
        && suffix.iter().all(|&b| b == 0)
}

fn pwrite_all(
    ops: &mut impl MemOps,
    fd: libc::c_int,
    mut ptr: *const u8,
    mut len: usize,
    mut offset: u64,
) -> Result<(), i32> {
    while len > 0 {
        match ops.pwrite(fd, ptr, len, offset) {
            Ok(0) => return Err(libc::EIO),
            Ok(n) => {
                ptr = unsafe { ptr.add(n) };
                len -= n;
                offset += n as u64;
            }
            Err(libc::EINTR) => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Core suspend-in-place state machine over `regions`, parameterized on `MemOps`
/// and vCPU pause/resume callbacks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn suspend_regions<Ops: MemOps>(
    ops: &mut Ops,
    regions: &[RegionSpan],
    backing: &mut [RamBacking],
    image_id: &mut Option<(u64, u64)>,
    power: &mut Power,
    owner: &devices::virtio::ram_gate::Owner,
    mergeable_ram: bool,
    image: File,
    budget: Duration,
    pause_vcpus: impl FnOnce() -> Result<(), String>,
    resume_vcpus: impl FnOnce() -> Result<(), String>,
) -> Result<SuspendReport, SuspendError> {
    suspend_regions_with_limits(
        ops,
        regions,
        backing,
        image_id,
        power,
        owner,
        mergeable_ram,
        image,
        budget,
        CHUNK_BYTES,
        SYNC_INTERVAL_BYTES,
        GATE_CLOSE_TIMEOUT,
        pause_vcpus,
        resume_vcpus,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn suspend_regions_with_limits<Ops: MemOps>(
    ops: &mut Ops,
    regions: &[RegionSpan],
    backing: &mut [RamBacking],
    image_id: &mut Option<(u64, u64)>,
    power: &mut Power,
    owner: &devices::virtio::ram_gate::Owner,
    mergeable_ram: bool,
    image: File,
    budget: Duration,
    chunk_bytes: usize,
    sync_interval_bytes: u64,
    gate_close_timeout: Duration,
    pause_vcpus: impl FnOnce() -> Result<(), String>,
    resume_vcpus: impl FnOnce() -> Result<(), String>,
) -> Result<SuspendReport, SuspendError> {
    let started = Instant::now();
    // `checked_add` avoids panicking on extreme budgets such as `Duration::MAX`;
    // `None` is treated as an unbounded deadline.
    let deadline = started.checked_add(budget);

    if !power.can_suspend() {
        return Err(SuspendError::NotRunning);
    }
    let page = host_page_size();
    let chunk_bytes = chunk_bytes.max(page);
    if regions.is_empty() || regions.len() != backing.len() {
        return Err(SuspendError::Stuck("region metadata mismatch".into()));
    }
    let mut ram_bytes: u64 = 0;
    for (r, b) in regions.iter().zip(backing.iter()) {
        if !matches!(b, RamBacking::AsBuilt | RamBacking::Image) {
            return Err(SuspendError::Stuck("invalid region backing".into()));
        }
        let addr = r.addr as usize;
        if r.len == 0
            || !addr.is_multiple_of(page)
            || !r.len.is_multiple_of(page)
            || r.file_offset != ram_bytes
        {
            return Err(SuspendError::Stuck("unaligned region span".into()));
        }
        ram_bytes = ram_bytes
            .checked_add(r.len as u64)
            .ok_or_else(|| SuspendError::Stuck("RAM size overflow".into()))?;
    }
    let new_id = validate_image(&image, ram_bytes, *image_id)?;

    // Step 2: pause vCPUs. Failure is terminal.
    if let Err(e) = pause_vcpus() {
        *power = Power::Failed;
        return Err(SuspendError::Stuck(format!("vcpu pause failed: {e}")));
    }

    // Step 3: close RAM gate.
    let mut resume_vcpus = Some(resume_vcpus);
    if !owner.close(Instant::now() + gate_close_timeout) {
        if let Err(e) = resume_vcpus.take().expect("resume_vcpus unused")() {
            *power = Power::Failed;
            return Err(SuspendError::Stuck(format!(
                "vcpu resume after gate timeout failed: {e}"
            )));
        }
        return Err(SuspendError::Busy);
    }

    // Rollback helper for steps 4–5 (before commit).
    let mut rollback =
        |ops: &mut Ops, protected: usize, err: SuspendError, power: &mut Power| -> SuspendError {
            let mut restore_err: Option<String> = None;
            for r in &regions[..protected] {
                if let Err(errno) = ops.mprotect(r.addr, r.len, libc::PROT_READ | libc::PROT_WRITE)
                {
                    restore_err = Some(format!("mprotect RW restore errno {errno}"));
                    break;
                }
            }
            if let Some(why) = restore_err {
                *power = Power::Failed;
                return SuspendError::Stuck(why);
            }
            owner.open();
            if let Err(e) = resume_vcpus.take().expect("resume_vcpus unused")() {
                *power = Power::Failed;
                return SuspendError::Stuck(format!("vcpu resume after rollback failed: {e}"));
            }
            err
        };

    // Step 4: mprotect(PROT_READ) on every region.
    let mut protected = 0usize;
    for r in regions {
        if let Err(errno) = ops.mprotect(r.addr, r.len, libc::PROT_READ) {
            return Err(rollback(
                ops,
                protected,
                SuspendError::Io {
                    step: "mprotect",
                    errno,
                },
                power,
            ));
        }
        protected += 1;
    }

    // Step 5: copy nonzero 4 KiB pages in chunks of at most `chunk_bytes` scanned,
    // calling an intermediate `fdatasync` + budget check whenever `>= sync_interval_bytes`
    // have been written since the last sync, followed by a final `fdatasync` + budget check.
    let fd = image.as_raw_fd();
    let mut written_bytes: u64 = 0;
    let mut written_since_sync: u64 = 0;
    for r in regions {
        let mut off = 0usize;
        while off < r.len {
            let chunk_end = (off + chunk_bytes).min(r.len);
            let mut pos = off;
            let mut run_start: Option<usize> = None;
            while pos < chunk_end {
                let page_slice = unsafe { std::slice::from_raw_parts(r.addr.add(pos), PAGE_BYTES) };
                if page_is_zero(page_slice) {
                    if let Some(rs) = run_start.take() {
                        let run_len = pos - rs;
                        if let Err(errno) = pwrite_all(
                            ops,
                            fd,
                            unsafe { r.addr.add(rs) },
                            run_len,
                            r.file_offset + rs as u64,
                        ) {
                            return Err(rollback(
                                ops,
                                protected,
                                SuspendError::Io {
                                    step: "pwrite",
                                    errno,
                                },
                                power,
                            ));
                        }
                        written_bytes += run_len as u64;
                        written_since_sync += run_len as u64;
                    }
                } else if run_start.is_none() {
                    run_start = Some(pos);
                }
                pos += PAGE_BYTES;
            }
            if let Some(rs) = run_start.take() {
                let run_len = chunk_end - rs;
                if let Err(errno) = pwrite_all(
                    ops,
                    fd,
                    unsafe { r.addr.add(rs) },
                    run_len,
                    r.file_offset + rs as u64,
                ) {
                    return Err(rollback(
                        ops,
                        protected,
                        SuspendError::Io {
                            step: "pwrite",
                            errno,
                        },
                        power,
                    ));
                }
                written_bytes += run_len as u64;
                written_since_sync += run_len as u64;
            }
            off = chunk_end;
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Err(rollback(ops, protected, SuspendError::Deadline, power));
            }
            if sync_interval_bytes > 0 && written_since_sync >= sync_interval_bytes {
                if let Err(errno) = ops.fdatasync(fd) {
                    return Err(rollback(
                        ops,
                        protected,
                        SuspendError::Io {
                            step: "fdatasync",
                            errno,
                        },
                        power,
                    ));
                }
                written_since_sync = 0;
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    return Err(rollback(ops, protected, SuspendError::Deadline, power));
                }
            }
        }
    }

    if let Err(errno) = ops.fdatasync(fd) {
        return Err(rollback(
            ops,
            protected,
            SuspendError::Io {
                step: "fdatasync",
                errno,
            },
            power,
        ));
    }
    if deadline.is_some_and(|d| Instant::now() >= d) {
        return Err(rollback(ops, protected, SuspendError::Deadline, power));
    }

    // Step 6: commit (MAP_PRIVATE | MAP_FIXED | MAP_NORESERVE). Any failure is terminal.
    for r in regions {
        if let Err(errno) = ops.mmap_fixed(r.addr, r.len, fd, r.file_offset) {
            *power = Power::Failed;
            return Err(SuspendError::Stuck(format!(
                "mmap_fixed failed at offset {}: errno {errno}",
                r.file_offset
            )));
        }
    }

    for b in backing.iter_mut() {
        *b = RamBacking::Image;
    }
    *image_id = Some(new_id);

    let remerged = if mergeable_ram {
        let mut ok = true;
        for r in regions {
            if ops.madvise_mergeable(r.addr, r.len).is_err() {
                ok = false;
            }
        }
        ok
    } else {
        false
    };

    // Drop the File: the mappings hold the inode, and the previous image is freed now.
    drop(image);
    owner.open();
    *power = Power::Suspended;

    Ok(SuspendReport {
        ram_bytes,
        written_bytes,
        remerged,
        micros: started.elapsed().as_micros() as u64,
    })
}

#[cfg(test)]
pub(crate) fn gate_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::fs::OpenOptions;
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::os::fd::{FromRawFd, IntoRawFd};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use vm_memory::mmap::{MmapRegion, MmapRegionBuilder};
    use vm_memory::{GuestAddress, GuestRegionMmap};

    struct AnonRegion {
        ptr: *mut u8,
        len: usize,
    }

    impl AnonRegion {
        fn new(len: usize) -> Self {
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            assert_ne!(ptr, libc::MAP_FAILED, "mmap anon region failed");
            Self {
                ptr: ptr.cast(),
                len,
            }
        }

        fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }

        fn as_mut_slice(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    impl Drop for AnonRegion {
        fn drop(&mut self) {
            unsafe {
                libc::munmap(self.ptr.cast(), self.len);
            }
        }
    }

    fn make_unlinked_image(size: u64) -> File {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("libkrun-suspend-test-{pid}-{seq}"));
        let cpath = CString::new(path.to_str().unwrap()).unwrap();
        let fd = unsafe {
            libc::open(
                cpath.as_ptr(),
                libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_RDWR | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        assert!(
            fd >= 0,
            "open temp image failed: {}",
            io::Error::last_os_error()
        );
        assert_eq!(
            unsafe { libc::unlink(cpath.as_ptr()) },
            0,
            "unlink temp image failed"
        );
        assert_eq!(
            unsafe { libc::ftruncate64(fd, size as libc::off64_t) },
            0,
            "ftruncate temp image failed"
        );
        unsafe { File::from_raw_fd(fd) }
    }

    fn fstat_blocks(file: &File) -> i64 {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::fstat(file.as_raw_fd(), &mut st) }, 0);
        st.st_blocks
    }

    fn vma_private_dirty_kib(addr: *mut u8) -> u64 {
        let target = addr as usize;
        let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
        let mut in_vma = false;
        for line in smaps.lines() {
            if let Some((range, _)) = line.split_once(' ')
                && let Some((lo, hi)) = range.split_once('-')
                && let (Ok(lo), Ok(hi)) =
                    (usize::from_str_radix(lo, 16), usize::from_str_radix(hi, 16))
            {
                in_vma = target >= lo && target < hi;
                continue;
            }
            if in_vma && let Some(rest) = line.strip_prefix("Private_Dirty:") {
                return rest.trim().trim_end_matches(" kB").parse().unwrap();
            }
        }
        panic!("VMA for {addr:?} not found in /proc/self/smaps");
    }

    #[derive(Default)]
    struct FakeMemOps {
        inner: OsMemOps,
        fail_mprotect_call: Option<usize>,
        fail_mprotect_errno: i32,
        mprotect_calls: usize,
        mprotect_history: Vec<(usize, libc::c_int)>,
        short_write_cap: Option<usize>,
        inject_eintr_once: bool,
        fail_pwrite_call: Option<usize>,
        fail_pwrite_errno: i32,
        pwrite_calls: usize,
        pwrite_sleep: Option<Duration>,
        fail_fdatasync_call: Option<usize>,
        fail_fdatasync_errno: i32,
        fdatasync_calls: usize,
        fdatasync_written_at_call: Vec<usize>,
        total_written: usize,
        fdatasync_sleep_on_call: Option<(usize, Duration)>,
        fail_mmap_call: Option<usize>,
        fail_mmap_errno: i32,
        mmap_calls: usize,
        madvise_calls: usize,
        fail_madvise: bool,
        mprotect_calls_at_first_pwrite: Option<usize>,
    }

    impl MemOps for FakeMemOps {
        fn mprotect(&mut self, addr: *mut u8, len: usize, prot: libc::c_int) -> Result<(), i32> {
            self.mprotect_calls += 1;
            self.mprotect_history.push((len, prot));
            if self.fail_mprotect_call == Some(self.mprotect_calls) {
                return Err(self.fail_mprotect_errno);
            }
            self.inner.mprotect(addr, len, prot)
        }

        fn pwrite(
            &mut self,
            fd: libc::c_int,
            buf: *const u8,
            len: usize,
            offset: u64,
        ) -> Result<usize, i32> {
            self.pwrite_calls += 1;
            if self.mprotect_calls_at_first_pwrite.is_none() {
                self.mprotect_calls_at_first_pwrite = Some(self.mprotect_calls);
            }
            if self.inject_eintr_once {
                self.inject_eintr_once = false;
                return Err(libc::EINTR);
            }
            if let Some(d) = self.pwrite_sleep {
                thread::sleep(d);
            }
            if self.fail_pwrite_call == Some(self.pwrite_calls) {
                return Err(self.fail_pwrite_errno);
            }
            let capped = self.short_write_cap.map_or(len, |c| len.min(c));
            let n = self.inner.pwrite(fd, buf, capped, offset)?;
            self.total_written += n;
            Ok(n)
        }

        fn fdatasync(&mut self, fd: libc::c_int) -> Result<(), i32> {
            self.fdatasync_calls += 1;
            self.fdatasync_written_at_call.push(self.total_written);
            if let Some((call, d)) = self.fdatasync_sleep_on_call
                && call == self.fdatasync_calls
            {
                thread::sleep(d);
            }
            if self.fail_fdatasync_call == Some(self.fdatasync_calls) {
                return Err(self.fail_fdatasync_errno);
            }
            self.inner.fdatasync(fd)
        }

        fn mmap_fixed(
            &mut self,
            addr: *mut u8,
            len: usize,
            fd: libc::c_int,
            offset: u64,
        ) -> Result<(), i32> {
            self.mmap_calls += 1;
            if self.fail_mmap_call == Some(self.mmap_calls) {
                return Err(self.fail_mmap_errno);
            }
            self.inner.mmap_fixed(addr, len, fd, offset)
        }

        fn madvise_mergeable(&mut self, addr: *mut u8, len: usize) -> Result<(), i32> {
            self.madvise_calls += 1;
            if self.fail_madvise {
                return Err(libc::EINVAL);
            }
            self.inner.madvise_mergeable(addr, len)
        }
    }

    // -------------------------------------------------------------------------
    // Image contract tests (§6)
    // -------------------------------------------------------------------------

    #[test]
    fn image_contract_rejects_invalid_descriptors() {
        let size = 4 * PAGE_BYTES as u64;

        // 1. Linked file (st_nlink != 0).
        let linked_path =
            std::env::temp_dir().join(format!("libkrun-linked-{}", std::process::id()));
        let _ = std::fs::remove_file(&linked_path);
        {
            let f = OpenOptions::new()
                .create_new(true)
                .read(true)
                .write(true)
                .open(&linked_path)
                .unwrap();
            f.set_len(size).unwrap();
            assert!(matches!(
                validate_image(&f, size, None),
                Err(SuspendError::Image("file is still linked"))
            ));
        }
        let _ = std::fs::remove_file(&linked_path);

        // 2. Wrong size.
        let wrong_size = make_unlinked_image(size + PAGE_BYTES as u64);
        assert!(matches!(
            validate_image(&wrong_size, size, None),
            Err(SuspendError::Image("file size does not match RAM size"))
        ));

        // 3. O_APPEND mode.
        let append_path =
            std::env::temp_dir().join(format!("libkrun-append-{}", std::process::id()));
        let _ = std::fs::remove_file(&append_path);
        let append_f = OpenOptions::new()
            .create_new(true)
            .read(true)
            .append(true)
            .open(&append_path)
            .unwrap();
        std::fs::remove_file(&append_path).unwrap();
        append_f.set_len(size).unwrap();
        assert!(matches!(
            validate_image(&append_f, size, None),
            Err(SuspendError::Image("file has O_APPEND set"))
        ));

        // 4. Prefilled file (st_blocks > 0).
        let mut prefilled = make_unlinked_image(size);
        prefilled.write_all(&[0xABu8; PAGE_BYTES]).unwrap();
        prefilled.sync_data().unwrap();
        assert!(matches!(
            validate_image(&prefilled, size, None),
            Err(SuspendError::Image("file already has allocated blocks"))
        ));

        // 5. Same inode offered again via dup after a first image with data.
        let mut first_data = make_unlinked_image(size);
        let first_data_id = validate_image(&first_data, size, None).unwrap();
        first_data.write_all(&[0xCDu8; PAGE_BYTES]).unwrap();
        first_data.sync_data().unwrap();
        let dup_data = first_data.try_clone().unwrap();
        assert!(matches!(
            validate_image(&dup_data, size, Some(first_data_id)),
            Err(SuspendError::Image(_))
        ));

        // 6. Same inode offered again via dup after a first image that is all holes
        // (st_blocks == 0, so only (st_dev, st_ino) catches reuse).
        let first_holes = make_unlinked_image(size);
        let first_holes_id = validate_image(&first_holes, size, None).unwrap();
        assert_eq!(fstat_blocks(&first_holes), 0);
        let dup_holes = first_holes.try_clone().unwrap();
        assert!(matches!(
            validate_image(&dup_holes, size, Some(first_holes_id)),
            Err(SuspendError::Image(
                "image inode matches currently mapped image"
            ))
        ));

        // 7. Read-only descriptor (O_RDONLY, not O_RDWR).
        let ro_path = std::env::temp_dir().join(format!("libkrun-ro-{}", std::process::id()));
        let _ = std::fs::remove_file(&ro_path);
        {
            let rw = OpenOptions::new()
                .create_new(true)
                .read(true)
                .write(true)
                .open(&ro_path)
                .unwrap();
            rw.set_len(size).unwrap();
            let ro = File::open(&ro_path).unwrap();
            std::fs::remove_file(&ro_path).unwrap();
            drop(rw);
            assert!(matches!(
                validate_image(&ro, size, None),
                Err(SuspendError::Image("file is not open read-write"))
            ));
        }

        // 8. Non-regular file (pipe fd).
        let mut pipe_fds = [0i32; 2];
        assert_eq!(
            unsafe { libc::pipe2(pipe_fds.as_mut_ptr(), libc::O_CLOEXEC) },
            0
        );
        let pipe_r = unsafe { File::from_raw_fd(pipe_fds[0]) };
        let pipe_w = unsafe { File::from_raw_fd(pipe_fds[1]) };
        assert!(matches!(
            validate_image(&pipe_r, size, None),
            Err(SuspendError::Image("not a regular file"))
        ));
        drop((pipe_r, pipe_w));
    }

    // -------------------------------------------------------------------------
    // Plain memory, zero holes, two regions, second suspend (§6)
    // -------------------------------------------------------------------------

    #[test]
    fn suspend_ram_plain_memory_preserves_contents_and_leaves_zero_holes() {
        let _guard = gate_test_lock();
        let owner = devices::virtio::ram_gate::claim().expect("claim gate");
        let len = 32 * PAGE_BYTES; // 128 KiB
        let mut region = AnonRegion::new(len);
        // Write nonzero patterns to pages 1, 5, 30; leave all other pages zero.
        for (p, byte) in [(1usize, 0x11u8), (5, 0x22), (30, 0x33)] {
            region.as_mut_slice()[p * PAGE_BYTES..(p + 1) * PAGE_BYTES].fill(byte);
        }
        let expected = region.as_slice().to_vec();

        let img = make_unlinked_image(len as u64);
        let dup = img.try_clone().unwrap();
        let span = [RegionSpan {
            addr: region.ptr,
            len,
            file_offset: 0,
        }];
        let mut backing = [RamBacking::AsBuilt];
        let mut image_id = None;
        let mut power = Power::Running;
        let mut ops = OsMemOps;

        let report = suspend_regions(
            &mut ops,
            &span,
            &mut backing,
            &mut image_id,
            &mut power,
            &owner,
            false,
            img,
            Duration::from_secs(5),
            || Ok(()),
            || Ok(()),
        )
        .expect("suspend succeeds");

        assert_eq!(power, Power::Suspended);
        assert_eq!(backing, [RamBacking::Image]);
        assert!(image_id.is_some());
        assert_eq!(report.ram_bytes, len as u64);
        assert_eq!(report.written_bytes, 3 * PAGE_BYTES as u64);
        // Zero pages must leave holes: allocated blocks strictly less than full size.
        let alloc_bytes = (fstat_blocks(&dup) as u64) * 512;
        assert!(
            alloc_bytes < len as u64,
            "expected holes in suspend image: alloc_bytes={alloc_bytes} vs len={len}"
        );
        // Contents readable after remap match byte-for-byte.
        assert_eq!(region.as_slice(), expected.as_slice());
        // Writing after wake CoWs cleanly.
        region.as_mut_slice()[0] = 0xEE;
        assert_eq!(region.as_slice()[0], 0xEE);
    }

    #[test]
    fn suspend_ram_two_regions_offsets_and_second_suspend() {
        let _guard = gate_test_lock();
        let owner = devices::virtio::ram_gate::claim().expect("claim gate");
        let len0 = 8 * PAGE_BYTES;
        let len1 = 12 * PAGE_BYTES;
        let total = (len0 + len1) as u64;
        let mut r0 = AnonRegion::new(len0);
        let mut r1 = AnonRegion::new(len1);
        r0.as_mut_slice()[2 * PAGE_BYTES..3 * PAGE_BYTES].fill(0xA5);
        r1.as_mut_slice()[7 * PAGE_BYTES..8 * PAGE_BYTES].fill(0x5A);
        let exp0 = r0.as_slice().to_vec();
        let exp1 = r1.as_slice().to_vec();

        let spans = [
            RegionSpan {
                addr: r0.ptr,
                len: len0,
                file_offset: 0,
            },
            RegionSpan {
                addr: r1.ptr,
                len: len1,
                file_offset: len0 as u64,
            },
        ];
        let mut backing = [RamBacking::AsBuilt, RamBacking::AsBuilt];
        let mut image_id = None;
        let mut power = Power::Running;
        let mut ops = OsMemOps;

        // First suspend.
        let img1 = make_unlinked_image(total);
        let mut dup1 = img1.try_clone().unwrap();
        let rep1 = suspend_regions(
            &mut ops,
            &spans,
            &mut backing,
            &mut image_id,
            &mut power,
            &owner,
            false,
            img1,
            Duration::from_secs(5),
            || Ok(()),
            || Ok(()),
        )
        .expect("first suspend");
        assert_eq!(rep1.written_bytes, 2 * PAGE_BYTES as u64);
        assert_eq!(r0.as_slice(), exp0.as_slice());
        assert_eq!(r1.as_slice(), exp1.as_slice());

        // Verify exact file offsets in img1.
        let mut buf = vec![0u8; PAGE_BYTES];
        dup1.seek(SeekFrom::Start((2 * PAGE_BYTES) as u64)).unwrap();
        dup1.read_exact(&mut buf).unwrap();
        assert!(buf.iter().all(|&b| b == 0xA5));
        dup1.seek(SeekFrom::Start((len0 + 7 * PAGE_BYTES) as u64))
            .unwrap();
        dup1.read_exact(&mut buf).unwrap();
        assert!(buf.iter().all(|&b| b == 0x5A));
        let first_id = image_id.unwrap();

        // Wake, mutate both regions, then suspend a second time with a new image.
        power = Power::Running;
        r0.as_mut_slice()[0..PAGE_BYTES].fill(0x77);
        r1.as_mut_slice()[PAGE_BYTES..2 * PAGE_BYTES].fill(0x88);
        let exp0_b = r0.as_slice().to_vec();
        let exp1_b = r1.as_slice().to_vec();

        let img2 = make_unlinked_image(total);
        let rep2 = suspend_regions(
            &mut ops,
            &spans,
            &mut backing,
            &mut image_id,
            &mut power,
            &owner,
            false,
            img2,
            Duration::from_secs(5),
            || Ok(()),
            || Ok(()),
        )
        .expect("second suspend");
        assert_ne!(image_id.unwrap(), first_id);
        assert_eq!(rep2.written_bytes, 4 * PAGE_BYTES as u64);
        assert_eq!(r0.as_slice(), exp0_b.as_slice());
        assert_eq!(r1.as_slice(), exp1_b.as_slice());
    }

    // -------------------------------------------------------------------------
    // Injected failure & periodic fdatasync tests (§6 + #2533)
    // -------------------------------------------------------------------------

    #[test]
    fn short_write_and_eintr_retry_and_succeed() {
        let _guard = gate_test_lock();
        let owner = devices::virtio::ram_gate::claim().expect("claim gate");
        let len = 4 * PAGE_BYTES;
        let mut region = AnonRegion::new(len);
        region.as_mut_slice().fill(0x42);
        let expected = region.as_slice().to_vec();

        let mut ops = FakeMemOps {
            short_write_cap: Some(1000),
            inject_eintr_once: true,
            ..Default::default()
        };
        let span = [RegionSpan {
            addr: region.ptr,
            len,
            file_offset: 0,
        }];
        let mut backing = [RamBacking::AsBuilt];
        let mut image_id = None;
        let mut power = Power::Running;

        let rep = suspend_regions(
            &mut ops,
            &span,
            &mut backing,
            &mut image_id,
            &mut power,
            &owner,
            false,
            make_unlinked_image(len as u64),
            Duration::from_secs(5),
            || Ok(()),
            || Ok(()),
        )
        .expect("short writes + EINTR must retry and succeed");
        assert_eq!(rep.written_bytes, len as u64);
        assert!(ops.pwrite_calls > 10);
        assert_eq!(region.as_slice(), expected.as_slice());
    }

    #[test]
    fn periodic_fdatasync_count_for_known_nonzero_size() {
        let _guard = gate_test_lock();
        let owner = devices::virtio::ram_gate::claim().expect("claim gate");
        // 5 chunks of 16 KiB = 80 KiB all nonzero; sync interval = 32 KiB.
        // Chunks: 16 KiB (cum 16), 32 KiB (sync #1, reset), 16 KiB (cum 16),
        // 32 KiB (sync #2, reset), 16 KiB (cum 16) -> final sync #3.
        let chunk = 4 * PAGE_BYTES; // 16 KiB
        let sync_interval = (8 * PAGE_BYTES) as u64; // 32 KiB
        let len = 5 * chunk; // 80 KiB
        let mut region = AnonRegion::new(len);
        region.as_mut_slice().fill(0x55);

        let mut ops = FakeMemOps::default();
        let span = [RegionSpan {
            addr: region.ptr,
            len,
            file_offset: 0,
        }];
        let mut backing = [RamBacking::AsBuilt];
        let mut image_id = None;
        let mut power = Power::Running;

        let rep = suspend_regions_with_limits(
            &mut ops,
            &span,
            &mut backing,
            &mut image_id,
            &mut power,
            &owner,
            false,
            make_unlinked_image(len as u64),
            Duration::from_secs(5),
            chunk,
            sync_interval,
            GATE_CLOSE_TIMEOUT,
            || Ok(()),
            || Ok(()),
        )
        .expect("periodic fdatasync suspend succeeds");

        assert_eq!(rep.written_bytes, len as u64);
        assert_eq!(ops.fdatasync_calls, 3);
        assert_eq!(
            ops.fdatasync_written_at_call,
            vec![2 * chunk, 4 * chunk, 5 * chunk]
        );
    }

    #[test]
    fn intermediate_fdatasync_failure_rolls_back_cleanly() {
        let _guard = gate_test_lock();
        let owner = devices::virtio::ram_gate::claim().expect("claim gate");
        let chunk = 4 * PAGE_BYTES;
        let sync_interval = (4 * PAGE_BYTES) as u64;
        let len = 3 * chunk;
        let mut region = AnonRegion::new(len);
        region.as_mut_slice().fill(0x3C);

        let mut ops = FakeMemOps {
            fail_fdatasync_call: Some(1), // intermediate sync on chunk 1
            fail_fdatasync_errno: libc::EIO,
            ..Default::default()
        };
        let span = [RegionSpan {
            addr: region.ptr,
            len,
            file_offset: 0,
        }];
        let mut backing = [RamBacking::AsBuilt];
        let mut image_id = None;
        let mut power = Power::Running;
        let resumed = Arc::new(AtomicBool::new(false));
        let resumed_c = Arc::clone(&resumed);

        let err = suspend_regions_with_limits(
            &mut ops,
            &span,
            &mut backing,
            &mut image_id,
            &mut power,
            &owner,
            false,
            make_unlinked_image(len as u64),
            Duration::from_secs(5),
            chunk,
            sync_interval,
            GATE_CLOSE_TIMEOUT,
            || Ok(()),
            move || {
                resumed_c.store(true, Ordering::SeqCst);
                Ok(())
            },
        )
        .unwrap_err();

        assert_eq!(
            err,
            SuspendError::Io {
                step: "fdatasync",
                errno: libc::EIO
            }
        );
        assert_eq!(power, Power::Running);
        assert_eq!(backing, [RamBacking::AsBuilt]);
        assert!(resumed.load(Ordering::SeqCst));
        assert_eq!(ops.fdatasync_calls, 1);
        assert_eq!(ops.mmap_calls, 0);
        // Gate is open and memory is writable again.
        let _p = devices::virtio::ram_gate::enter();
        region.as_mut_slice()[0] = 0x99;
        assert_eq!(region.as_slice()[0], 0x99);
    }

    #[test]
    fn budget_overrun_right_after_intermediate_fdatasync_rolls_back() {
        let _guard = gate_test_lock();
        let owner = devices::virtio::ram_gate::claim().expect("claim gate");
        let chunk = 4 * PAGE_BYTES;
        let sync_interval = (4 * PAGE_BYTES) as u64;
        let len = 3 * chunk;
        let mut region = AnonRegion::new(len);
        region.as_mut_slice().fill(0x66);

        let mut ops = FakeMemOps {
            fdatasync_sleep_on_call: Some((1, Duration::from_millis(350))),
            ..Default::default()
        };
        let span = [RegionSpan {
            addr: region.ptr,
            len,
            file_offset: 0,
        }];
        let mut backing = [RamBacking::AsBuilt];
        let mut image_id = None;
        let mut power = Power::Running;
        let resumed = Arc::new(AtomicBool::new(false));
        let resumed_c = Arc::clone(&resumed);

        let err = suspend_regions_with_limits(
            &mut ops,
            &span,
            &mut backing,
            &mut image_id,
            &mut power,
            &owner,
            false,
            make_unlinked_image(len as u64),
            Duration::from_millis(200),
            chunk,
            sync_interval,
            GATE_CLOSE_TIMEOUT,
            || Ok(()),
            move || {
                resumed_c.store(true, Ordering::SeqCst);
                Ok(())
            },
        )
        .unwrap_err();

        assert_eq!(err, SuspendError::Deadline);
        assert_eq!(power, Power::Running);
        assert!(resumed.load(Ordering::SeqCst));
        // Stopped right after intermediate sync #1 without writing chunks 2..3 or calling final sync.
        assert_eq!(ops.fdatasync_calls, 1);
        assert_eq!(ops.total_written, chunk);
        assert_eq!(ops.mmap_calls, 0);
        region.as_mut_slice()[0] = 0x12;
    }

    #[test]
    fn enospc_and_final_sync_and_budget_failures_roll_back_cleanly() {
        let _guard = gate_test_lock();
        let owner = devices::virtio::ram_gate::claim().expect("claim gate");
        let len = 4 * PAGE_BYTES;
        let mut region = AnonRegion::new(len);
        region.as_mut_slice().fill(0x7E);

        let mut run_case = |ops: &mut FakeMemOps, budget: Duration| {
            let span = [RegionSpan {
                addr: region.ptr,
                len,
                file_offset: 0,
            }];
            let mut backing = [RamBacking::AsBuilt];
            let mut image_id = None;
            let mut power = Power::Running;
            let resumed = Arc::new(AtomicBool::new(false));
            let resumed_c = Arc::clone(&resumed);
            let err = suspend_regions(
                ops,
                &span,
                &mut backing,
                &mut image_id,
                &mut power,
                &owner,
                false,
                make_unlinked_image(len as u64),
                budget,
                || Ok(()),
                move || {
                    resumed_c.store(true, Ordering::SeqCst);
                    Ok(())
                },
            )
            .unwrap_err();
            assert_eq!(power, Power::Running);
            assert_eq!(backing, [RamBacking::AsBuilt]);
            assert!(resumed.load(Ordering::SeqCst));
            // Verify RW restored and gate reopened.
            let _p = devices::virtio::ram_gate::enter();
            region.as_mut_slice()[0] ^= 0xFF;
            region.as_mut_slice()[0] ^= 0xFF;
            err
        };

        // ENOSPC on pwrite.
        let mut ops = FakeMemOps {
            fail_pwrite_call: Some(1),
            fail_pwrite_errno: libc::ENOSPC,
            ..Default::default()
        };
        assert_eq!(
            run_case(&mut ops, Duration::from_secs(5)),
            SuspendError::Io {
                step: "pwrite",
                errno: libc::ENOSPC
            }
        );

        // Final fdatasync failure.
        let mut ops = FakeMemOps {
            fail_fdatasync_call: Some(1),
            fail_fdatasync_errno: libc::EIO,
            ..Default::default()
        };
        assert_eq!(
            run_case(&mut ops, Duration::from_secs(5)),
            SuspendError::Io {
                step: "fdatasync",
                errno: libc::EIO
            }
        );

        // Budget exceeded during copy.
        let mut ops = FakeMemOps {
            pwrite_sleep: Some(Duration::from_millis(50)),
            ..Default::default()
        };
        assert_eq!(
            run_case(&mut ops, Duration::from_millis(20)),
            SuspendError::Deadline
        );

        // Budget exceeded during final sync.
        let mut ops = FakeMemOps {
            fdatasync_sleep_on_call: Some((1, Duration::from_millis(50))),
            ..Default::default()
        };
        assert_eq!(
            run_case(&mut ops, Duration::from_millis(20)),
            SuspendError::Deadline
        );
    }

    #[test]
    fn mprotect_failures_and_resume_failure_after_rollback() {
        let _guard = gate_test_lock();
        let owner = devices::virtio::ram_gate::claim().expect("claim gate");
        let len = 4 * PAGE_BYTES;
        let mut r0 = AnonRegion::new(len);
        let mut r1 = AnonRegion::new(len);
        r0.as_mut_slice().fill(1);
        r1.as_mut_slice().fill(2);
        let spans = [
            RegionSpan {
                addr: r0.ptr,
                len,
                file_offset: 0,
            },
            RegionSpan {
                addr: r1.ptr,
                len,
                file_offset: len as u64,
            },
        ];

        // 1. mprotect(PROT_READ) fails on 2nd region -> restores RW on 1st region cleanly.
        let mut ops = FakeMemOps {
            fail_mprotect_call: Some(2),
            fail_mprotect_errno: libc::ENOMEM,
            ..Default::default()
        };
        let mut backing = [RamBacking::AsBuilt, RamBacking::AsBuilt];
        let mut image_id = None;
        let mut power = Power::Running;
        let err = suspend_regions(
            &mut ops,
            &spans,
            &mut backing,
            &mut image_id,
            &mut power,
            &owner,
            false,
            make_unlinked_image((2 * len) as u64),
            Duration::from_secs(5),
            || Ok(()),
            || Ok(()),
        )
        .unwrap_err();
        assert_eq!(
            err,
            SuspendError::Io {
                step: "mprotect",
                errno: libc::ENOMEM
            }
        );
        assert_eq!(power, Power::Running);
        // 3rd call must be RW restore on region 0.
        assert_eq!(
            ops.mprotect_history[2],
            (len, libc::PROT_READ | libc::PROT_WRITE)
        );
        r0.as_mut_slice()[0] = 9;
        r1.as_mut_slice()[0] = 8;

        // 2. mprotect fails on restore -> terminal Stuck, gate stays closed!
        let mut ops = FakeMemOps {
            fail_pwrite_call: Some(1),
            fail_pwrite_errno: libc::ENOSPC,
            fail_mprotect_call: Some(3), // 1=r0 RO, 2=r1 RO, 3=r0 RW restore
            fail_mprotect_errno: libc::ENOMEM,
            ..Default::default()
        };
        let mut power = Power::Running;
        let err = suspend_regions(
            &mut ops,
            &spans,
            &mut backing,
            &mut image_id,
            &mut power,
            &owner,
            false,
            make_unlinked_image((2 * len) as u64),
            Duration::from_secs(5),
            || Ok(()),
            || Ok(()),
        )
        .unwrap_err();
        assert!(matches!(err, SuspendError::Stuck(_)));
        assert_eq!(power, Power::Failed);
        // Verify gate stayed closed, then reopen for test cleanup.
        let entered = Arc::new(AtomicBool::new(false));
        let entered_c = Arc::clone(&entered);
        let waiter = thread::spawn(move || {
            let _p = devices::virtio::ram_gate::enter();
            entered_c.store(true, Ordering::SeqCst);
        });
        thread::sleep(Duration::from_millis(30));
        assert!(
            !entered.load(Ordering::SeqCst),
            "gate must stay closed on Stuck"
        );
        owner.open();
        waiter.join().unwrap();
        // Restore RW manually so Drop/next subtest stays clean.
        unsafe {
            libc::mprotect(r0.ptr.cast(), len, libc::PROT_READ | libc::PROT_WRITE);
            libc::mprotect(r1.ptr.cast(), len, libc::PROT_READ | libc::PROT_WRITE);
        }

        // 3. resume_vcpus fails after clean rollback -> terminal Stuck.
        let mut ops = FakeMemOps {
            fail_pwrite_call: Some(1),
            fail_pwrite_errno: libc::ENOSPC,
            ..Default::default()
        };
        let mut power = Power::Running;
        let err = suspend_regions(
            &mut ops,
            &spans,
            &mut backing,
            &mut image_id,
            &mut power,
            &owner,
            false,
            make_unlinked_image((2 * len) as u64),
            Duration::from_secs(5),
            || Ok(()),
            || Err("injected resume failure".into()),
        )
        .unwrap_err();
        assert!(matches!(err, SuspendError::Stuck(_)));
        assert_eq!(power, Power::Failed);
    }

    #[test]
    fn mmap_failure_on_first_and_second_region_is_terminal_and_keeps_gate_closed() {
        let _guard = gate_test_lock();
        let len = 4 * PAGE_BYTES;
        for fail_call in [1usize, 2usize] {
            let owner = devices::virtio::ram_gate::claim().expect("claim gate");
            let mut r0 = AnonRegion::new(len);
            let mut r1 = AnonRegion::new(len);
            r0.as_mut_slice().fill(0xAA);
            r1.as_mut_slice().fill(0xBB);
            let spans = [
                RegionSpan {
                    addr: r0.ptr,
                    len,
                    file_offset: 0,
                },
                RegionSpan {
                    addr: r1.ptr,
                    len,
                    file_offset: len as u64,
                },
            ];
            let mut ops = FakeMemOps {
                fail_mmap_call: Some(fail_call),
                fail_mmap_errno: libc::ENOMEM,
                ..Default::default()
            };
            let mut backing = [RamBacking::AsBuilt, RamBacking::AsBuilt];
            let mut image_id = None;
            let mut power = Power::Running;

            let err = suspend_regions(
                &mut ops,
                &spans,
                &mut backing,
                &mut image_id,
                &mut power,
                &owner,
                false,
                make_unlinked_image((2 * len) as u64),
                Duration::from_secs(5),
                || Ok(()),
                || Ok(()),
            )
            .unwrap_err();
            assert!(
                matches!(err, SuspendError::Stuck(_)),
                "fail_call={fail_call}"
            );
            assert_eq!(power, Power::Failed);

            // Gate must remain closed on terminal commit failure.
            let entered = Arc::new(AtomicBool::new(false));
            let entered_c = Arc::clone(&entered);
            let waiter = thread::spawn(move || {
                let _p = devices::virtio::ram_gate::enter();
                entered_c.store(true, Ordering::SeqCst);
            });
            thread::sleep(Duration::from_millis(30));
            assert!(
                !entered.load(Ordering::SeqCst),
                "gate must stay closed after mmap failure on region {fail_call}"
            );
            // Dropping owner reopens gate for test cleanup.
            drop(owner);
            waiter.join().unwrap();
        }
    }

    // -------------------------------------------------------------------------
    // Power state matrix (§6)
    // -------------------------------------------------------------------------

    #[test]
    fn power_state_refuses_every_disallowed_transition() {
        // Running: Pause ok, Resume refused, Suspend ok, Wake no-op Ok(false).
        assert!(Power::Running.can_legacy_pause());
        assert!(!Power::Running.can_legacy_resume());
        assert!(Power::Running.can_suspend());
        assert_eq!(Power::Running.wake_plan(), Ok(false));

        // LegacyPaused: Pause refused, Resume ok, Suspend refused, Wake refused.
        assert!(!Power::LegacyPaused.can_legacy_pause());
        assert!(Power::LegacyPaused.can_legacy_resume());
        assert!(!Power::LegacyPaused.can_suspend());
        assert_eq!(
            Power::LegacyPaused.wake_plan(),
            Err(SuspendError::NotRunning)
        );

        // Suspended: Pause refused, Resume refused, Suspend refused, Wake ok Ok(true).
        assert!(!Power::Suspended.can_legacy_pause());
        assert!(!Power::Suspended.can_legacy_resume());
        assert!(!Power::Suspended.can_suspend());
        assert_eq!(Power::Suspended.wake_plan(), Ok(true));

        // Failed: all four refused.
        assert!(!Power::Failed.can_legacy_pause());
        assert!(!Power::Failed.can_legacy_resume());
        assert!(!Power::Failed.can_suspend());
        assert_eq!(Power::Failed.wake_plan(), Err(SuspendError::NotRunning));
    }

    // -------------------------------------------------------------------------
    // Duration::MAX, PROT_READ during copy, gate Busy, pause failure, remerged
    // -------------------------------------------------------------------------

    #[test]
    fn suspend_ram_duration_max_does_not_panic() {
        let _guard = gate_test_lock();
        let owner = devices::virtio::ram_gate::claim().expect("claim gate");
        let len = 4 * PAGE_BYTES;
        let mut region = AnonRegion::new(len);
        region.as_mut_slice().fill(0x5A);
        let span = [RegionSpan {
            addr: region.ptr,
            len,
            file_offset: 0,
        }];
        let mut backing = [RamBacking::AsBuilt];
        let mut image_id = None;
        let mut power = Power::Running;
        let mut ops = FakeMemOps::default();

        let report = suspend_regions(
            &mut ops,
            &span,
            &mut backing,
            &mut image_id,
            &mut power,
            &owner,
            false,
            make_unlinked_image(len as u64),
            Duration::MAX,
            || Ok(()),
            || Ok(()),
        )
        .expect("Duration::MAX budget must not panic");
        assert_eq!(report.written_bytes, len as u64);
        assert_eq!(power, Power::Suspended);
        // Gate must be reopened after success.
        let _pass = devices::virtio::ram_gate::enter();
    }

    #[test]
    fn suspend_regions_prot_read_gate_busy_pause_fail_and_remerged_matrix() {
        let _guard = gate_test_lock();
        let owner = devices::virtio::ram_gate::claim().expect("claim gate");
        let len = 4 * PAGE_BYTES;

        // 1. PROT_READ applied before first pwrite, gate reopened on success,
        //    and remerged matrix across mergeable_ram=false / true(ok) / true(err).
        for (mergeable, fail_madvise, expect_remerged, expect_madvise_calls) in [
            (false, false, false, 0usize),
            (true, false, true, 1usize),
            (true, true, false, 1usize),
        ] {
            let mut region = AnonRegion::new(len);
            region.as_mut_slice().fill(0x41);
            let span = [RegionSpan {
                addr: region.ptr,
                len,
                file_offset: 0,
            }];
            let mut backing = [RamBacking::AsBuilt];
            let mut image_id = None;
            let mut power = Power::Running;
            let mut ops = FakeMemOps {
                fail_madvise,
                ..Default::default()
            };
            let rep = suspend_regions(
                &mut ops,
                &span,
                &mut backing,
                &mut image_id,
                &mut power,
                &owner,
                mergeable,
                make_unlinked_image(len as u64),
                Duration::from_secs(5),
                || Ok(()),
                || Ok(()),
            )
            .expect("suspend succeeds");
            assert_eq!(ops.mprotect_history, vec![(len, libc::PROT_READ)]);
            assert_eq!(ops.mprotect_calls_at_first_pwrite, Some(1));
            assert_eq!(rep.remerged, expect_remerged);
            assert_eq!(ops.madvise_calls, expect_madvise_calls);
            assert_eq!(power, Power::Suspended);
            // Gate must be open after successful suspend.
            let _pass = devices::virtio::ram_gate::enter();
        }

        // 2. Active pass held past gate_close_timeout -> Busy, vCPUs resumed, power Running.
        let mut region = AnonRegion::new(len);
        region.as_mut_slice().fill(0x42);
        let span = [RegionSpan {
            addr: region.ptr,
            len,
            file_offset: 0,
        }];
        let mut backing = [RamBacking::AsBuilt];
        let mut image_id = None;
        let mut power = Power::Running;
        let mut ops = FakeMemOps::default();
        let resumed = Arc::new(AtomicBool::new(false));
        let resumed_c = Arc::clone(&resumed);
        let held_pass = devices::virtio::ram_gate::enter();
        let err = suspend_regions_with_limits(
            &mut ops,
            &span,
            &mut backing,
            &mut image_id,
            &mut power,
            &owner,
            false,
            make_unlinked_image(len as u64),
            Duration::from_secs(5),
            CHUNK_BYTES,
            SYNC_INTERVAL_BYTES,
            Duration::from_millis(30),
            || Ok(()),
            move || {
                resumed_c.store(true, Ordering::SeqCst);
                Ok(())
            },
        )
        .unwrap_err();
        drop(held_pass);
        assert_eq!(err, SuspendError::Busy);
        assert_eq!(power, Power::Running);
        assert!(resumed.load(Ordering::SeqCst));
        assert_eq!(ops.mprotect_calls, 0);
        // Gate must be open after Busy timeout.
        let _pass = devices::virtio::ram_gate::enter();

        // 3. Failed pause_vcpus -> terminal Stuck, power Failed.
        let mut power = Power::Running;
        let mut ops = FakeMemOps::default();
        let err = suspend_regions(
            &mut ops,
            &span,
            &mut backing,
            &mut image_id,
            &mut power,
            &owner,
            false,
            make_unlinked_image(len as u64),
            Duration::from_secs(5),
            || Err("injected pause failure".into()),
            || Ok(()),
        )
        .unwrap_err();
        assert!(matches!(err, SuspendError::Stuck(_)));
        assert_eq!(power, Power::Failed);
        assert_eq!(ops.mprotect_calls, 0);
    }

    // -------------------------------------------------------------------------
    // Subprocess negative control (§6): ungated write during suspend_regions
    // copy faults with SIGSEGV, and syscall into the region returns EFAULT.
    // -------------------------------------------------------------------------

    #[test]
    fn subprocess_negative_control_write_faults_and_syscall_returns_efault() {
        struct ProbeDuringCopyOps {
            inner: OsMemOps,
            probed: bool,
        }

        impl MemOps for ProbeDuringCopyOps {
            fn mprotect(
                &mut self,
                addr: *mut u8,
                len: usize,
                prot: libc::c_int,
            ) -> Result<(), i32> {
                self.inner.mprotect(addr, len, prot)
            }

            fn pwrite(
                &mut self,
                fd: libc::c_int,
                buf: *const u8,
                len: usize,
                offset: u64,
            ) -> Result<usize, i32> {
                if !self.probed {
                    self.probed = true;
                    // 1. Subprocess writing directly into the region while suspend_regions
                    //    is actively copying it must die with SIGSEGV.
                    let target = buf as *mut u8;
                    let pid = unsafe { libc::fork() };
                    assert!(pid >= 0, "fork failed");
                    if pid == 0 {
                        unsafe {
                            std::ptr::write_volatile(target, 0x42);
                            libc::_exit(0);
                        }
                    }
                    let mut status: libc::c_int = 0;
                    assert_eq!(unsafe { libc::waitpid(pid, &mut status, 0) }, pid);
                    assert!(
                        libc::WIFSIGNALED(status) && libc::WTERMSIG(status) == libc::SIGSEGV,
                        "expected SIGSEGV from write during copy, got status={status:#x}"
                    );

                    // 2. Syscall (read) writing into the protected region returns -1 / EFAULT.
                    let mut fds = [0i32; 2];
                    assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
                    let byte = [0xABu8];
                    assert_eq!(unsafe { libc::write(fds[1], byte.as_ptr().cast(), 1) }, 1);
                    let rc = unsafe { libc::read(fds[0], target.cast(), 1) };
                    let err = io::Error::last_os_error().raw_os_error();
                    unsafe {
                        libc::close(fds[0]);
                        libc::close(fds[1]);
                    }
                    assert_eq!(rc, -1);
                    assert_eq!(err, Some(libc::EFAULT));
                }
                self.inner.pwrite(fd, buf, len, offset)
            }

            fn fdatasync(&mut self, fd: libc::c_int) -> Result<(), i32> {
                self.inner.fdatasync(fd)
            }

            fn mmap_fixed(
                &mut self,
                addr: *mut u8,
                len: usize,
                fd: libc::c_int,
                offset: u64,
            ) -> Result<(), i32> {
                self.inner.mmap_fixed(addr, len, fd, offset)
            }

            fn madvise_mergeable(&mut self, addr: *mut u8, len: usize) -> Result<(), i32> {
                self.inner.madvise_mergeable(addr, len)
            }
        }

        let _guard = gate_test_lock();
        let owner = devices::virtio::ram_gate::claim().expect("claim gate");
        let len = 4 * PAGE_BYTES;
        let mut region = AnonRegion::new(len);
        region.as_mut_slice().fill(0x55);
        let span = [RegionSpan {
            addr: region.ptr,
            len,
            file_offset: 0,
        }];
        let mut backing = [RamBacking::AsBuilt];
        let mut image_id = None;
        let mut power = Power::Running;
        let mut ops = ProbeDuringCopyOps {
            inner: OsMemOps,
            probed: false,
        };

        suspend_regions(
            &mut ops,
            &span,
            &mut backing,
            &mut image_id,
            &mut power,
            &owner,
            false,
            make_unlinked_image(len as u64),
            Duration::from_secs(5),
            || Ok(()),
            || Ok(()),
        )
        .expect("suspend succeeds after negative-control probes");
        assert!(ops.probed, "pwrite negative-control probe must have run");
    }

    // -------------------------------------------------------------------------
    // After TWO suspend cycles: real Balloon device free page reporting (FRQ)
    // and active inflate pulse (IFQ) release memory through is_private_anonymous,
    // untouched pages keep contents, and pmem window is unchanged (§6).
    // -------------------------------------------------------------------------

    #[test]
    fn after_two_suspend_cycles_balloon_and_reporting_release_memory_and_pmem_unchanged() {
        use devices::legacy::DummyIrqChip;
        use devices::virtio::balloon::Balloon;
        use devices::virtio::{DeviceQueue, InterruptTransport, Queue, VirtioDevice};
        use polly::event_manager::EventManager;
        use std::sync::Mutex;
        use utils::eventfd::{EFD_NONBLOCK, EventFd};
        use vm_memory::Bytes;

        fn make_queue(desc: u64, avail: u64, used: u64) -> Queue {
            let mut q = Queue::new(256);
            q.size = 256;
            q.desc_table = GuestAddress(desc);
            q.avail_ring = GuestAddress(avail);
            q.used_ring = GuestAddress(used);
            q.ready = true;
            q
        }

        fn push_desc(
            mem: &GuestMemoryMmap,
            desc_base: u64,
            avail_base: u64,
            slot: u16,
            addr: u64,
            len: u32,
            flags: u16,
        ) {
            let d = desc_base + u64::from(slot) * 16;
            mem.write_obj(addr, GuestAddress(d)).unwrap();
            mem.write_obj(len, GuestAddress(d + 8)).unwrap();
            mem.write_obj(flags, GuestAddress(d + 12)).unwrap();
            mem.write_obj(0u16, GuestAddress(d + 14)).unwrap();
            mem.write_obj(slot, GuestAddress(avail_base + 4 + u64::from(slot) * 2))
                .unwrap();
            mem.write_obj(slot + 1, GuestAddress(avail_base + 2))
                .unwrap();
        }

        fn drain_events(mgr: &mut EventManager) {
            let dl = Instant::now() + Duration::from_secs(5);
            while mgr.run_with_timeout(50).unwrap() == 0 {
                assert!(Instant::now() < dl, "balloon event was not processed");
            }
            while mgr.run_with_timeout(0).unwrap() > 0 {}
        }

        let _guard = gate_test_lock();
        let owner = devices::virtio::ram_gate::claim().expect("claim gate");
        let page = host_page_size();
        // 2 MiB guest RAM:
        //   pages   0..64  (0x00000..0x40000): virtqueues + IFQ PFN buffer
        //   pages  64..128 (0x40000..0x80000): released via real FRQ (free page reporting)
        //   pages 128..192 (0x80000..0xC0000): released via real IFQ (#4 active balloon)
        //   pages 192..256 (0xC0000..0x100000): CoW-dirtied after cycle 2, untouched by balloon
        //   pages 256..320 (0x100000..0x140000): clean after cycle 2, untouched by balloon
        let ram_len = 512 * page;

        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), ram_len)]).unwrap();
        let region = mem.iter().next().unwrap();
        let ram_ptr = region.as_ptr();

        // Separate read-only file-backed pmem window.
        let mut pmem_file = make_unlinked_image((16 * page) as u64);
        let pmem_expected: Vec<u8> = (0..16 * page)
            .map(|i| (i.wrapping_mul(31) & 0xff) as u8)
            .collect();
        pmem_file.write_all(&pmem_expected).unwrap();
        pmem_file.sync_data().unwrap();
        let pmem_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                16 * page,
                libc::PROT_READ,
                libc::MAP_SHARED,
                pmem_file.as_raw_fd(),
                0,
            )
        };
        assert_ne!(pmem_ptr, libc::MAP_FAILED);
        let pmem_slice = unsafe { std::slice::from_raw_parts(pmem_ptr.cast::<u8>(), 16 * page) };

        // Activate a real Balloon device with #4 resize enabled BEFORE suspend cycles,
        // holding a clone of the GuestMemoryMmap across both remaps.
        let mut balloon_dev = Balloon::new().unwrap();
        balloon_dev.enable_resize();
        let balloon = Arc::new(Mutex::new(balloon_dev));
        let mut event_mgr = EventManager::new().unwrap();
        event_mgr.add_subscriber(balloon.clone()).unwrap();
        let events: Vec<Arc<EventFd>> = (0..5)
            .map(|_| Arc::new(EventFd::new(EFD_NONBLOCK).unwrap()))
            .collect();
        // Queue ring addresses in pages 0..32:
        const IFQ_DESC: u64 = 0x1000;
        const IFQ_AVAIL: u64 = 0x2000;
        const IFQ_USED: u64 = 0x3000;
        const FRQ_DESC: u64 = 0x5000;
        const FRQ_AVAIL: u64 = 0x6000;
        const FRQ_USED: u64 = 0x7000;
        const PFN_BUF: u64 = 0x10000;
        let queues = vec![
            DeviceQueue::new(make_queue(IFQ_DESC, IFQ_AVAIL, IFQ_USED), events[0].clone()),
            DeviceQueue::new(Queue::new(256), events[1].clone()),
            DeviceQueue::new(Queue::new(256), events[2].clone()),
            DeviceQueue::new(Queue::new(256), events[3].clone()),
            DeviceQueue::new(make_queue(FRQ_DESC, FRQ_AVAIL, FRQ_USED), events[4].clone()),
        ];
        let interrupt =
            InterruptTransport::new(DummyIrqChip::new().into(), "balloon-suspend".into()).unwrap();
        balloon
            .lock()
            .unwrap()
            .activate(mem.clone(), interrupt, queues)
            .unwrap();
        drain_events(&mut event_mgr);

        // Populate data pages 64..512 with distinct per-page patterns.
        let ram_mut = unsafe { std::slice::from_raw_parts_mut(ram_ptr, ram_len) };
        for p in 64..512 {
            ram_mut[p * page..(p + 1) * page].fill(((p % 251) + 1) as u8);
        }

        let span = [RegionSpan {
            addr: ram_ptr,
            len: ram_len,
            file_offset: 0,
        }];
        let mut backing = [RamBacking::AsBuilt];
        let mut image_id = None;
        let mut power = Power::Running;
        let mut ops = OsMemOps;

        // Suspend cycle 1 -> wake -> mutate pages 64..256 -> Suspend cycle 2 -> wake.
        let mut last_img_dup = None;
        for cycle in 1..=2 {
            let img = make_unlinked_image(ram_len as u64);
            let dup = img.try_clone().unwrap();
            suspend_regions(
                &mut ops,
                &span,
                &mut backing,
                &mut image_id,
                &mut power,
                &owner,
                false,
                img,
                Duration::from_secs(5),
                || Ok(()),
                || Ok(()),
            )
            .expect("suspend cycle succeeds");
            assert_eq!(power, Power::Suspended);
            assert_eq!(
                unsafe { libc::posix_fadvise(dup.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) },
                0
            );
            last_img_dup = Some(dup);
            power = Power::Running;
            if cycle == 1 {
                let slice = unsafe { std::slice::from_raw_parts_mut(ram_ptr, ram_len) };
                for p in 64..256 {
                    slice[p * page..(p + 1) * page].fill(((p % 239) + 10) as u8);
                }
            }
        }
        drop(last_img_dup);

        // Dirty pages 64..256 after cycle 2 so they are resident private CoW pages.
        let slice = unsafe { std::slice::from_raw_parts_mut(ram_ptr, ram_len) };
        for p in 64..256 {
            slice[p * page..(p + 1) * page].fill(((p % 233) + 20) as u8);
        }
        let untouched_expected = slice[256 * page..320 * page].to_vec();

        // Confirm validate_ram_regions still accepts the remapped GuestMemoryMmap.
        assert!(validate_ram_regions(&mem).is_ok());

        // Pre-write both FRQ and IFQ descriptors (and touch used ring pages) before
        // snapshotting `before_dirty`, so virtqueue ring CoW faults do not offset the
        // 128-page drop measurement.
        const VIRTQ_DESC_F_WRITE: u16 = 2;
        push_desc(
            &mem,
            FRQ_DESC,
            FRQ_AVAIL,
            0,
            (64 * page) as u64,
            (64 * page) as u32,
            VIRTQ_DESC_F_WRITE,
        );
        mem.write_obj(0u16, GuestAddress(FRQ_USED + 2)).unwrap();

        let pfns_per_host_page = page / PAGE_BYTES;
        let ifq_pfns: Vec<u32> = ((128 * pfns_per_host_page)..(192 * pfns_per_host_page))
            .map(|p| p as u32)
            .collect();
        let ifq_bytes: Vec<u8> = ifq_pfns.iter().flat_map(|p| p.to_le_bytes()).collect();
        mem.write_slice(&ifq_bytes, GuestAddress(PFN_BUF)).unwrap();
        push_desc(
            &mem,
            IFQ_DESC,
            IFQ_AVAIL,
            0,
            PFN_BUF,
            ifq_bytes.len() as u32,
            0,
        );
        mem.write_obj(0u16, GuestAddress(IFQ_USED + 2)).unwrap();

        let before_dirty = vma_private_dirty_kib(ram_ptr);
        assert!(
            before_dirty >= 192 * (page as u64 / 1024),
            "expected >= 192 private dirty pages before release, got {before_dirty} KiB"
        );

        // 1. Free page reporting via real Balloon FRQ (pages 64..128).
        events[4].write(1).unwrap();
        drain_events(&mut event_mgr);
        assert_eq!(mem.read_obj::<u16>(GuestAddress(FRQ_USED + 2)).unwrap(), 1);

        // 2. Active balloon inflate pulse via real Balloon IFQ (pages 128..192).
        events[0].write(1).unwrap();
        drain_events(&mut event_mgr);
        assert_eq!(mem.read_obj::<u16>(GuestAddress(IFQ_USED + 2)).unwrap(), 1);

        let st = balloon.lock().unwrap().state();
        assert_eq!(st.advised_pages, ifq_pfns.len() as u64);
        assert_eq!(st.rejected_pfns, 0);
        assert_eq!(st.rejected_chains, 0);

        let after_dirty = vma_private_dirty_kib(ram_ptr);
        assert!(
            before_dirty - after_dirty >= 128 * (page as u64 / 1024),
            "real Balloon FRQ + IFQ after two suspend cycles must release >= 128 private pages: before={before_dirty} KiB after={after_dirty} KiB"
        );
        // Released CoW pages revert to cycle-2 image content.
        for p in 64..192 {
            let img2_byte = ((p % 239) + 10) as u8;
            assert!(
                slice[p * page..(p + 1) * page]
                    .iter()
                    .all(|&b| b == img2_byte),
                "released page {p} must revert to cycle-2 image byte"
            );
        }

        // Untouched pages (192..256 CoW'd and 256..320 clean) keep exact contents.
        for p in 192..256 {
            let expected_byte = ((p % 233) + 20) as u8;
            assert!(
                slice[p * page..(p + 1) * page]
                    .iter()
                    .all(|&b| b == expected_byte)
            );
        }
        assert_eq!(
            &slice[256 * page..320 * page],
            untouched_expected.as_slice()
        );

        // Pmem window is completely untouched.
        assert_eq!(pmem_slice, pmem_expected.as_slice());
        unsafe {
            libc::munmap(pmem_ptr, 16 * page);
        }
    }

    // -------------------------------------------------------------------------
    // validate_ram_regions refusals (§6)
    // -------------------------------------------------------------------------

    #[test]
    fn validate_ram_regions_refuses_non_private_or_file_backed_or_unowned() {
        let len = 4 * PAGE_BYTES;

        // 1. Shared anonymous (MAP_SHARED).
        let shared = MmapRegion::build(
            None,
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_ANONYMOUS,
        )
        .unwrap();
        let mem = GuestMemoryMmap::from_regions(vec![
            GuestRegionMmap::new(shared, GuestAddress(0)).unwrap(),
        ])
        .unwrap();
        assert!(validate_ram_regions(&mem).is_err());

        // 2. File-backed region.
        let file = make_unlinked_image(len as u64);
        let file_mmap = unsafe {
            MmapRegionBuilder::new(len).with_raw_mmap_pointer(libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            ) as *mut u8)
        }
        .with_mmap_prot(libc::PROT_READ | libc::PROT_WRITE)
        .with_mmap_flags(libc::MAP_PRIVATE)
        .build()
        .unwrap();
        let mem = GuestMemoryMmap::from_regions(vec![
            GuestRegionMmap::new(file_mmap, GuestAddress(0)).unwrap(),
        ])
        .unwrap();
        assert!(validate_ram_regions(&mem).is_err());
        let _ = file.into_raw_fd(); // closed on process exit; mapping owns no fd

        // 3. Unowned raw region (owned() == false).
        let backing = AnonRegion::new(len);
        let unowned = unsafe {
            MmapRegion::build_raw(
                backing.ptr,
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            )
            .unwrap()
        };
        let mem = GuestMemoryMmap::from_regions(vec![
            GuestRegionMmap::new(unowned, GuestAddress(0)).unwrap(),
        ])
        .unwrap();
        assert!(validate_ram_regions(&mem).is_err());
    }
}
