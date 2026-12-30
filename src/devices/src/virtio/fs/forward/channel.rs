//! The socket side of the device: request IDs, limits and validation of replies. Nothing here
//! touches guest memory, and nothing here waits.

use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::ptr;

use vm_memory::GuestAddress;

use super::wire::{HEADER_LEN, Header, MAX_PACKET, valid_reply};

/// Requests that may wait for a reply at the same time.
pub(super) const REPLY_SLOTS: usize = 64;
/// Another request is admitted while the packets of unanswered ones add up to less than this.
pub(super) const ADMISSION_THRESHOLD: usize = 192 << 10;
pub(super) const MIN_SEND_BUFFER: libc::c_int = 212_992;

/// Where a reply goes. The guest memory is not borrowed, so it is checked again on completion.
#[derive(Debug)]
pub(super) struct Target {
    pub queue: usize,
    pub head: u16,
    pub unique: u64,
    pub buffers: Vec<(GuestAddress, u32)>,
}

struct Pending {
    header: Header,
    unique: u64,
    charged: usize,
    /// `None` once the queue was reset. The request keeps its slot and its charge until the peer
    /// answers, because it still occupies the peer.
    target: Option<Target>,
}

pub(super) enum Sent {
    Accepted(Header),
    /// The socket takes the packet once the peer has read others.
    Full,
    /// The host is short of memory. Nothing announces the end of that.
    NoMemory,
    Failed,
}

pub(super) enum Received {
    /// The message is in the packet buffer behind the header.
    Reply {
        target: Target,
        len: usize,
    },
    /// A reply for a queue that was reset since.
    Late,
    Nothing,
    Failed,
}

pub(super) struct Channel {
    /// `None` once the channel failed. The peer sees the end of the connection.
    socket: Option<OwnedFd>,
    generation: u64,
    last_id: u64,
    pending: Vec<Pending>,
    charged: usize,
    #[cfg(test)]
    pub send_fault: std::sync::Arc<super::tests::SendFault>,
}

impl Channel {
    /// Checks the socket without changing it, because a confined caller may not set options.
    pub fn new(socket: OwnedFd, generation: u64) -> io::Result<Self> {
        let refuse = |why| Err(io::Error::new(io::ErrorKind::InvalidInput, why));
        if socket_option(&socket, libc::SO_DOMAIN)? != libc::AF_UNIX
            || socket_option(&socket, libc::SO_TYPE)? != libc::SOCK_SEQPACKET
        {
            return refuse("not a Unix SOCK_SEQPACKET socket");
        }
        if !is_connected(&socket) {
            return refuse("the socket is not connected");
        }
        if socket_option(&socket, libc::SO_SNDBUF)? < MIN_SEND_BUFFER {
            return refuse("the send buffer is smaller than 212992 bytes");
        }
        Ok(Self {
            socket: Some(socket),
            generation,
            last_id: 0,
            pending: Vec::with_capacity(REPLY_SLOTS),
            charged: 0,
            #[cfg(test)]
            send_fault: Default::default(),
        })
    }

    pub fn socket(&self) -> Option<RawFd> {
        self.socket.as_ref().map(AsRawFd::as_raw_fd)
    }

    pub fn has_failed(&self) -> bool {
        self.socket.is_none()
    }

    pub fn awaits_reply(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Whether one more request that has a reply may be sent.
    pub fn has_credit(&self) -> bool {
        self.pending.len() < REPLY_SLOTS && self.charged < ADMISSION_THRESHOLD
    }

    /// Sends the message that `packet` holds behind the room for the header.
    pub fn send(&mut self, packet: &mut [u8], queue: usize, reply_cap: u32) -> Sent {
        let Some(socket) = self.socket() else {
            return Sent::Failed;
        };
        // The last ID is never used, so that no ID can repeat.
        let Some(request_id) = self.last_id.checked_add(1).filter(|id| *id != u64::MAX) else {
            self.fail("ran out of request IDs");
            return Sent::Failed;
        };
        let header = Header {
            generation: self.generation,
            request_id,
            queue: queue as u16,
            reply_cap,
        };
        packet[..HEADER_LEN].copy_from_slice(&header.encode());
        // SAFETY: `packet` is valid for reads of its length.
        let sent = retry(|| unsafe {
            #[cfg(test)]
            if self.send_fault.strikes() {
                return -1;
            }
            libc::sendto(
                socket,
                packet.as_ptr().cast(),
                packet.len(),
                libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL,
                ptr::null(),
                0,
            )
        });
        match sent {
            Ok(len) if len == packet.len() => {}
            Ok(_) => {
                self.fail("a packet was sent in part");
                return Sent::Failed;
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Sent::Full,
            Err(e) if matches!(e.raw_os_error(), Some(libc::ENOBUFS | libc::ENOMEM)) => {
                return Sent::NoMemory;
            }
            Err(e) => {
                self.fail(&format!("cannot send: {e}"));
                return Sent::Failed;
            }
        }
        self.last_id = request_id;
        Sent::Accepted(header)
    }

    /// Reserves a slot for the reply to the packet of `charged` bytes that was sent last.
    pub fn await_reply(&mut self, header: Header, charged: usize, target: Target) {
        self.charged += charged;
        self.pending.push(Pending {
            header,
            unique: target.unique,
            charged,
            target: Some(target),
        });
    }

    pub fn receive(&mut self, packet: &mut [u8; MAX_PACKET]) -> Received {
        let Some(socket) = self.socket() else {
            return Received::Nothing;
        };
        // SAFETY: `packet` is valid for writes of its length, and no address is asked for.
        let received = retry(|| unsafe {
            libc::recvfrom(
                socket,
                packet.as_mut_ptr().cast(),
                packet.len(),
                libc::MSG_DONTWAIT | libc::MSG_TRUNC,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        });
        let len = match received {
            Ok(0) => return self.reject("the peer closed the connection"),
            Ok(len) if len > MAX_PACKET => return self.reject("a reply is too long"),
            Ok(len) => len,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Received::Nothing,
            Err(e) => return self.reject(&format!("cannot receive: {e}")),
        };
        let Some((header, message)) = Header::decode(&packet[..len]) else {
            return self.reject("a reply has no valid header");
        };
        let Some(slot) = self.pending.iter().position(|p| p.header == header) else {
            return self.reject("a reply matches no request");
        };
        if !valid_reply(message, self.pending[slot].unique, header.reply_cap) {
            return self.reject("a reply is malformed");
        }
        let pending = self.pending.swap_remove(slot);
        self.charged -= pending.charged;
        match pending.target {
            Some(target) => Received::Reply {
                target,
                len: message.len(),
            },
            None => Received::Late,
        }
    }

    fn reject(&mut self, why: &str) -> Received {
        self.fail(why);
        Received::Failed
    }

    fn fail(&mut self, why: &str) {
        error!("virtio-fs channel: {why}");
        self.socket = None;
    }

    /// Hands over the requests that a failed channel will never answer.
    pub fn take_unanswered(&mut self) -> Vec<Target> {
        self.charged = 0;
        self.pending.drain(..).filter_map(|p| p.target).collect()
    }

    /// Keeps late replies away from a queue that is about to be reset.
    pub fn forget_targets(&mut self) {
        for pending in &mut self.pending {
            pending.target = None;
        }
    }

    #[cfg(test)]
    pub fn set_last_id(&mut self, id: u64) {
        self.last_id = id;
    }

    #[cfg(test)]
    pub fn charged(&self) -> usize {
        self.charged
    }
}

fn retry(mut call: impl FnMut() -> isize) -> io::Result<usize> {
    loop {
        let result = call();
        if result >= 0 {
            return Ok(result as usize);
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

pub(super) fn socket_option(socket: &OwnedFd, option: libc::c_int) -> io::Result<libc::c_int> {
    let mut value: libc::c_int = 0;
    let mut len = size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: `value` and `len` are valid for writes of the sizes they state.
    let result = unsafe {
        libc::getsockopt(
            socket.as_raw_fd(),
            libc::SOL_SOCKET,
            option,
            (&raw mut value).cast(),
            &mut len,
        )
    };
    if result < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(value)
}

fn is_connected(socket: &OwnedFd) -> bool {
    // SAFETY: an all-zero `sockaddr_un` is a valid value.
    let mut address: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    let mut len = size_of::<libc::sockaddr_un>() as libc::socklen_t;
    // SAFETY: `address` and `len` are valid for writes of the sizes they state.
    unsafe { libc::getpeername(socket.as_raw_fd(), (&raw mut address).cast(), &mut len) == 0 }
}
