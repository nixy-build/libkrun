use crate::eventfd::{EFD_NONBLOCK, EFD_SEMAPHORE, EventFd};
use std::collections::VecDeque;
use std::io;
use std::io::ErrorKind;
use std::sync::{Arc, Mutex};

#[cfg(target_os = "windows")]
use crate::windows::{AsRawFd, RawFd};
#[cfg(unix)]
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, RawFd};

/// A multiple producer single consumer channel that can be listened to by a file descriptor
pub fn pollable_channel<T: Send>()
-> io::Result<(PollableChannelSender<T>, PollableChannelReciever<T>)> {
    let eventfd = EventFd::new(EFD_NONBLOCK | EFD_SEMAPHORE)?;

    let inner = Arc::new(Inner {
        eventfd,
        queue: Mutex::new(VecDeque::new()),
    });
    let tx = PollableChannelSender {
        inner: inner.clone(),
    };
    let rx = PollableChannelReciever { inner };
    Ok((tx, rx))
}

struct Inner<T: Send> {
    eventfd: EventFd,
    queue: Mutex<VecDeque<T>>,
}

pub struct PollableChannelSender<T: Send> {
    inner: Arc<Inner<T>>,
}

impl<T: Send> Clone for PollableChannelSender<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T: Send> PollableChannelSender<T> {
    pub fn send(&self, msg: T) -> io::Result<()> {
        let mut data_lock = self.inner.queue.lock().unwrap();
        data_lock.push_back(msg);
        if let Err(e) = self.inner.eventfd.write(1) {
            data_lock.pop_back();
            return Err(e);
        }
        Ok(())
    }

    pub fn send_many<I: IntoIterator<Item = T>>(&self, msg_iterator: I) -> io::Result<()> {
        let msg_iterator = msg_iterator.into_iter();
        let mut data_lock = self.inner.queue.lock().unwrap();
        let old_len = data_lock.len();
        data_lock.extend(msg_iterator);
        let num_added_items = data_lock.len() - old_len;
        if let Err(e) = self.inner.eventfd.write(num_added_items as u64) {
            data_lock.truncate(old_len);
            return Err(e);
        }
        Ok(())
    }
}

pub struct PollableChannelReciever<T: Send> {
    inner: Arc<Inner<T>>,
}

impl<T: Send> Clone for PollableChannelReciever<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T: Send> PollableChannelReciever<T> {
    pub fn try_recv(&self) -> io::Result<Option<T>> {
        let mut data_lock = self.inner.queue.lock().unwrap();
        match self.inner.eventfd.read() {
            Ok(_) => (),
            Err(e) if e.kind() == ErrorKind::WouldBlock => (),
            Err(e) => return Err(e),
        }

        Ok(data_lock.pop_front())
    }

    pub fn len(&self) -> usize {
        self.inner.queue.lock().unwrap().len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.queue.lock().unwrap().is_empty()
    }
}

impl<T: Send> AsRawFd for PollableChannelReciever<T> {
    fn as_raw_fd(&self) -> RawFd {
        self.inner.eventfd.as_raw_fd()
    }
}

#[cfg(unix)]
impl<T: Send> AsFd for PollableChannelReciever<T> {
    fn as_fd(&self) -> BorrowedFd<'_> {
        // SAFETY: The lifetime of the fd is the same as the lifetime of self.inner.eventfd which
        //         is the same as the lifetime of self.
        unsafe { BorrowedFd::borrow_raw(self.inner.eventfd.as_raw_fd()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NonClone(usize);

    #[test]
    fn clone_sender_without_t_clone() {
        let (tx, rx) = pollable_channel::<NonClone>().unwrap();
        let tx2 = tx.clone();
        tx.send(NonClone(1)).unwrap();
        tx2.send(NonClone(2)).unwrap();
        assert_eq!(rx.try_recv().unwrap().unwrap().0, 1);
        assert_eq!(rx.try_recv().unwrap().unwrap().0, 2);
        assert!(rx.try_recv().unwrap().is_none());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn send_pops_message_on_eventfd_write_error() {
        let (tx, rx) = pollable_channel::<NonClone>().unwrap();
        // Saturate the eventfd counter to u64::MAX - 1 so a non-blocking write(1) fails with EAGAIN.
        tx.inner.eventfd.write(u64::MAX - 1).unwrap();
        let err = tx.send(NonClone(42)).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::WouldBlock);
        assert!(
            rx.is_empty(),
            "failed eventfd write must pop the queued item"
        );
    }
}
