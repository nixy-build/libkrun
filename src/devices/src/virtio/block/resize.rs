// SPDX-License-Identifier: Apache-2.0

//! Growing the raw image of a running block device (opt-in).
//!
//! The owner of the image extends the file. The device then takes the new length over; it
//! never changes the length itself.

use std::fs::{File, OpenOptions};
use std::io;
#[cfg(target_os = "macos")]
use std::os::fd::AsRawFd;
#[cfg(not(target_os = "macos"))]
use std::os::unix::fs::OpenOptionsExt;
use std::sync::{Mutex, PoisonError};

use imago::{
    DynStorage, FormatAccess, Storage, StorageOpenOptions, file::File as ImagoFile, raw::Raw,
};

use super::SECTOR_SIZE;
use super::device::{Block, DiskImage};
use crate::virtio::VirtioDevice;

pub struct BlockResizer {
    image: DiskImage,
    /// The open file description behind `image`. Its duplicates keep the open flags (direct
    /// I/O, access mode) and the record of write errors that a later sync still has to report.
    handle: File,
    options: StorageOpenOptions,
    /// One grow at a time.
    serial: Mutex<()>,
}

impl BlockResizer {
    /// Opens the image exactly as imago opens it for these options.
    pub(super) fn open(options: &StorageOpenOptions) -> io::Result<File> {
        let path = options
            .get_filename()
            .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
        let mut open = OpenOptions::new();
        open.read(true).write(options.get_writable());
        #[cfg(not(target_os = "macos"))]
        if options.get_direct() {
            open.custom_flags(libc::O_DIRECT);
        }
        let file = open.open(path)?;
        #[cfg(target_os = "macos")]
        if options.get_direct() {
            // SAFETY: fcntl on an owned descriptor with an integer argument.
            if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } < 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(file)
    }

    pub(super) fn new(image: DiskImage, handle: File, options: StorageOpenOptions) -> Self {
        Self {
            image,
            handle,
            options,
            serial: Mutex::new(()),
        }
    }

    /// Takes over the length of the image file, which must be exactly `expected` bytes, and
    /// announces it to the driver. For the size the device already has it only announces again.
    /// Returns the size of the device.
    ///
    /// Blocks until the requests in flight are done; later ones wait meanwhile. `device` must
    /// be the device this belongs to and must not be locked by the caller. After an error from
    /// the announcement the device has its new size and the call can be repeated.
    pub fn grow(&self, device: &Mutex<Block>, expected: u64) -> io::Result<u64> {
        let _one = self.serial.lock().unwrap_or_else(PoisonError::into_inner);
        if !expected.is_multiple_of(SECTOR_SIZE) {
            return Err(invalid(format!(
                "{expected} is not a multiple of {SECTOR_SIZE} bytes"
            )));
        }
        if !device.lock().unwrap().is_activated() {
            return Err(io::ErrorKind::NotConnected.into());
        }
        let mut image = self.image.write().unwrap();
        let current = image.size();
        if expected < current {
            return Err(invalid(format!(
                "the device has {current} bytes and cannot shrink to {expected}"
            )));
        }
        let length = self.handle.metadata()?.len();
        if length != expected {
            return Err(invalid(format!(
                "the image has {length} bytes, not {expected}"
            )));
        }
        let old = if expected == current {
            None
        } else {
            let file = ImagoFile::from_open_file(self.handle.try_clone()?, self.options.clone())?;
            // Read again by imago: what the bounds check of every request uses from here on.
            let length = file.size()?;
            if length != expected {
                return Err(invalid(format!(
                    "the image changed to {length} bytes, not {expected}"
                )));
            }
            let raw = Raw::<Box<dyn DynStorage>>::open_image(Box::new(file), true)?;
            Some(std::mem::replace(&mut *image, FormatAccess::new(raw)))
        };
        // The device lock is taken only after this one is gone: configuration reads do not
        // wait for requests, and the driver cannot see a size that the image does not have.
        drop(image);
        drop(old);
        device.lock().unwrap().announce_size(expected)?;
        Ok(expected)
    }
}

fn invalid(why: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why)
}

#[cfg(test)]
mod tests;
