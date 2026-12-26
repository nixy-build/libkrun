mod device;
mod event_handler;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(test)]
mod test_util;
#[cfg(target_os = "windows")]
mod windows;

#[cfg(target_os = "linux")]
use self::linux::FreePageReclaim;
#[cfg(target_os = "macos")]
use self::macos::FreePageReclaim;
#[cfg(target_os = "windows")]
use self::windows::FreePageReclaim;

pub use self::defs::uapi::VIRTIO_ID_BALLOON as TYPE_BALLOON;
pub use self::device::Balloon;

mod defs {
    use super::super::QueueConfig;

    pub const BALLOON_DEV_ID: &str = "virtio_balloon";
    pub const NUM_QUEUES: usize = 5;
    pub const QUEUE_SIZE: u16 = 256;
    pub static QUEUE_CONFIG: [QueueConfig; NUM_QUEUES] = [QueueConfig::new(QUEUE_SIZE); NUM_QUEUES];

    pub mod uapi {
        pub const VIRTIO_F_VERSION_1: u32 = 32;
        pub const VIRTIO_ID_BALLOON: u32 = 5;
        pub const VIRTIO_BALLOON_F_STATS_VQ: u32 = 1;
        #[cfg(target_os = "linux")]
        pub const VIRTIO_BALLOON_F_DEFLATE_ON_OOM: u32 = 2;
        pub const VIRTIO_BALLOON_F_FREE_PAGE_HINT: u32 = 3;
        pub const VIRTIO_BALLOON_F_REPORTING: u32 = 5;
    }
}

/// How the balloon gives the pages of free page reports back to the host.
#[cfg_attr(feature = "ffi", ffier::export)]
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FreePageReportingMode {
    /// madvise() the reported pages on Linux and macOS, and DiscardVirtualMemory() them on
    /// Windows. On macOS, this doesn't release the pages that the guest has written to.
    #[default]
    Default = 0,
    /// On macOS, have the VMM replace the reported pages with fresh memory, which releases them
    /// even if the guest has written to them, at the cost of a few system calls per report. For
    /// this, the VMM maps guest RAM in blocks of 2 MiB, and replaces whole blocks only.
    /// Other platforms don't implement this, and use [`FreePageReportingMode::Default`].
    Replace = 1,
}

#[cfg(target_os = "linux")]
pub(crate) const PFN_SHIFT: u32 = 12;
#[cfg(target_os = "linux")]
pub(crate) const MAX_PFNS: usize = 256;
#[cfg(target_os = "linux")]
pub(crate) const MAX_DESCRIPTORS: usize = 4;

/// Snapshot of host-driven balloon state and counters.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BalloonState {
    /// Host target in 4 KiB pages.
    pub target_pages: u32,
    /// Last value the guest wrote to `config.actual`.
    pub actual_pages: u32,
    /// 4 KiB pages passed to `madvise(MADV_DONTNEED)` since start; already absent pages count too.
    pub advised_pages: u64,
    /// PFNs rejected during inflate validation.
    pub rejected_pfns: u64,
    /// Inflate descriptor chains rejected as malformed.
    pub rejected_chains: u64,
}

/// Result of updating the host balloon target.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetChange {
    /// State snapshot taken under the device lock before storing the new target.
    pub before: BalloonState,
    /// Whether the config-change interrupt was successfully signaled.
    pub notified: bool,
}

#[derive(Debug)]
pub enum BalloonError {
    /// Failed to create event fd.
    EventFd(std::io::Error),
    /// Failed to start the thread that reclaims reported pages.
    #[cfg(target_os = "macos")]
    ReclaimThread(std::io::Error),
}

type Result<T> = std::result::Result<T, BalloonError>;
