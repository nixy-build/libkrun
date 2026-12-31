//! The queue side of the device. Every access to guest memory happens under a `ram_gate` pass that
//! is given back before the worker sleeps, so a suspend waits for a copy at most, never for the peer.

use std::io::Write;
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};

use utils::epoll::{ControlOperation, Epoll, EpollEvent, EventSet};
use utils::eventfd::EventFd;
use virtio_bindings::virtio_ring::{VRING_DESC_F_NEXT, VRING_DESC_F_WRITE};
use vm_memory::{ByteValued, Bytes, GuestAddress, GuestMemoryMmap};

use super::super::defs::REQ_INDEX;
use super::super::fuse::OutHeader;
use super::channel::{Channel, REPLY_SLOTS, Received, Sent, Target};
use super::wire::{
    HEADER_LEN, MAX_MESSAGE, MAX_PACKET, OUT_HEADER_LEN, Request, parse_request, request_unique,
};
use crate::virtio::descriptor_utils::Writer;
use crate::virtio::queue_checks::in_ram;
use crate::virtio::ram_gate::{self, Pass};
use crate::virtio::{DescriptorChain, InterruptTransport, Queue};

/// Chains taken from one queue before the other queue, the replies and a stop get their turn.
const BATCH: usize = 32;

/// How long to wait before sending again when the host had no memory for a packet.
const MEMORY_RETRY_MS: i32 = 10;

const STOP: u64 = u64::MAX;
const SOCKET: u64 = u64::MAX - 1;

pub(super) struct Stop {
    pub requested: AtomicBool,
    pub event: EventFd,
}

pub(super) struct RequestQueue {
    queue: Queue,
    kick: Arc<EventFd>,
    /// A chain is left that has to wait for the socket or for a reply slot.
    waiting: bool,
    /// The driver broke the ring. Nothing can be taken from it until a reset.
    broken: bool,
}

impl RequestQueue {
    pub fn new(queue: Queue, kick: Arc<EventFd>) -> Self {
        Self {
            queue,
            kick,
            waiting: false,
            broken: false,
        }
    }
}

pub(super) struct Worker {
    queues: Vec<RequestQueue>,
    interrupt: InterruptTransport,
    mem: Arc<GuestMemoryMmap>,
    channel: Channel,
    stop: Arc<Stop>,
    epoll: Epoll,
    /// Whether epoll also reports when the socket takes packets again.
    watches_writable: bool,
    socket_full: bool,
    /// The host had no memory for a packet since the worker last slept.
    no_memory: bool,
    socket_readable: bool,
    outgoing: Box<[u8; MAX_PACKET]>,
    incoming: Box<[u8; MAX_PACKET]>,
}

enum Step {
    Taken,
    /// The queue is empty or has to wait.
    Idle,
}

struct Chain {
    /// The length of the request, of which at most `MAX_MESSAGE` bytes were copied.
    readable: usize,
    writable: Vec<(GuestAddress, u32)>,
    writable_len: usize,
}

impl Worker {
    pub fn new(
        queues: Vec<RequestQueue>,
        interrupt: InterruptTransport,
        mem: GuestMemoryMmap,
        channel: Channel,
        stop: Arc<Stop>,
    ) -> Self {
        let epoll = Epoll::new().unwrap();
        let watch = |fd, token| {
            epoll
                .ctl(
                    ControlOperation::Add,
                    fd,
                    &EpollEvent::new(EventSet::IN, token),
                )
                .unwrap();
        };
        for (index, queue) in queues.iter().enumerate() {
            watch(queue.kick.as_raw_fd(), index as u64);
        }
        watch(stop.event.as_raw_fd(), STOP);
        if let Some(socket) = channel.socket() {
            watch(socket, SOCKET);
        }
        Self {
            queues,
            interrupt,
            mem: Arc::new(mem),
            channel,
            stop,
            epoll,
            watches_writable: false,
            socket_full: false,
            no_memory: false,
            socket_readable: false,
            outgoing: Box::new([0; MAX_PACKET]),
            incoming: Box::new([0; MAX_PACKET]),
        }
    }

    pub fn run(self) -> JoinHandle<Channel> {
        thread::Builder::new()
            .name("fs worker".into())
            .spawn(|| self.work())
            .unwrap()
    }

    /// Serves the queues until a stop. The channel outlives them, because the peer may still answer
    /// requests of these queues later.
    fn work(mut self) -> Channel {
        while !self.stop.requested.load(Ordering::Acquire) {
            let received = self.receive_replies();
            let taken = self.take_requests();
            if !received && !taken && self.enable_kicks() {
                self.sleep();
            }
        }
        self.channel.forget_targets();
        self.channel
    }

    fn receive_replies(&mut self) -> bool {
        let mut progress = false;
        for _ in 0..REPLY_SLOTS {
            if !self.socket_readable && !self.channel.awaits_reply() {
                break;
            }
            match self.channel.receive(&mut self.incoming) {
                Received::Nothing => {
                    self.socket_readable = false;
                    break;
                }
                Received::Reply { target, len } => {
                    let pass = ram_gate::enter();
                    self.write_reply(&pass, target, HEADER_LEN + len);
                }
                Received::Late => {}
                Received::Failed => {
                    let pass = ram_gate::enter();
                    self.answer_unanswered(&pass);
                }
            }
            progress = true;
            self.socket_full = false;
        }
        progress
    }

    fn take_requests(&mut self) -> bool {
        let pass = ram_gate::enter();
        let mut progress = false;
        for index in 0..self.queues.len() {
            self.queues[index].waiting = false;
            for _ in 0..BATCH {
                match self.take_request(&pass, index) {
                    Step::Taken => progress = true,
                    Step::Idle => break,
                }
            }
        }
        progress
    }

    fn take_request(&mut self, pass: &Pass, index: usize) -> Step {
        if self.queues[index].broken {
            return Step::Idle;
        }
        // Forgets need no credit, so only the request queue can be held back before looking.
        if !self.channel.has_failed()
            && (self.socket_full
                || self.no_memory
                || (index == REQ_INDEX && !self.channel.has_credit()))
        {
            self.queues[index].waiting = true;
            return Step::Idle;
        }

        let mem = Arc::clone(&self.mem);
        let queue = &mut self.queues[index].queue;
        let available = queue.len(&mem);
        if available == 0 {
            return Step::Idle;
        }
        let head = if available <= queue.actual_size() {
            queue.pop(&mem)
        } else {
            None
        };
        let Some(head) = head else {
            // Such a queue never becomes empty, so serving it further would keep the worker busy.
            error!("virtio-fs: the driver broke queue {index}");
            self.queues[index].broken = true;
            return Step::Idle;
        };
        let head_index = head.index;

        let Some(chain) = self.copy_request(pass, &mem, head) else {
            self.complete(pass, index, head_index, 0);
            return Step::Taken;
        };
        let packet = HEADER_LEN + chain.readable.min(MAX_MESSAGE);
        let message = &self.outgoing[HEADER_LEN..packet];
        let unique = request_unique(message);
        let request = (chain.readable <= MAX_MESSAGE)
            .then(|| parse_request(message))
            .flatten();
        let target = |unique, buffers| Target {
            queue: index,
            head: head_index,
            unique,
            buffers,
        };
        match request {
            Some(Request::Forget) if chain.writable_len == 0 => {
                match self.channel.send(&mut self.outgoing[..packet], index, 0) {
                    Sent::Full => {
                        self.socket_full = true;
                        return self.put_back(index);
                    }
                    Sent::NoMemory => {
                        self.no_memory = true;
                        return self.put_back(index);
                    }
                    Sent::Failed => self.answer_unanswered(pass),
                    Sent::Accepted(_) => {}
                }
                self.complete(pass, index, head_index, 0);
            }
            Some(Request::Normal { unique }) if chain.writable_len >= OUT_HEADER_LEN => {
                let target = target(unique, chain.writable);
                if self.channel.has_failed() {
                    self.write_error(pass, target);
                    return Step::Taken;
                }
                if !self.channel.has_credit() {
                    return self.put_back(index);
                }
                let reply_cap = chain.writable_len.min(MAX_MESSAGE) as u32;
                match self
                    .channel
                    .send(&mut self.outgoing[..packet], index, reply_cap)
                {
                    Sent::Full => {
                        self.socket_full = true;
                        return self.put_back(index);
                    }
                    Sent::NoMemory => {
                        self.no_memory = true;
                        return self.put_back(index);
                    }
                    Sent::Failed => {
                        self.write_error(pass, target);
                        self.answer_unanswered(pass);
                    }
                    Sent::Accepted(header) => self.channel.await_reply(header, packet, target),
                }
            }
            _ => {
                debug!("virtio-fs: refused a malformed request");
                match unique {
                    Some(unique) if chain.writable_len >= OUT_HEADER_LEN => {
                        self.write_error(pass, target(unique, chain.writable));
                    }
                    _ => self.complete(pass, index, head_index, 0),
                }
            }
        }
        Step::Taken
    }

    /// Leaves the chain that was just taken in the queue for a later attempt.
    fn put_back(&mut self, index: usize) -> Step {
        self.queues[index].queue.undo_pop();
        self.queues[index].waiting = true;
        Step::Idle
    }

    /// Copies the readable part of a chain behind the room for the header. The driver can change
    /// guest memory at any time, so only this copy is validated and sent. `None` if the chain itself
    /// is invalid.
    fn copy_request(
        &mut self,
        _pass: &Pass,
        mem: &GuestMemoryMmap,
        head: DescriptorChain,
    ) -> Option<Chain> {
        const KNOWN_FLAGS: u16 = (VRING_DESC_F_NEXT | VRING_DESC_F_WRITE) as u16;
        let mut chain = Chain {
            readable: 0,
            writable: Vec::new(),
            writable_len: 0,
        };
        let mut next = Some(head);
        while let Some(descriptor) = next {
            let len = descriptor.len as usize;
            if descriptor.flags & !KNOWN_FLAGS != 0
                || (len != 0 && !in_ram(mem, descriptor.addr, len as u64))
            {
                return None;
            }
            if descriptor.is_write_only() {
                if len != 0 {
                    chain.writable_len = chain.writable_len.checked_add(len)?;
                    chain.writable.push((descriptor.addr, descriptor.len));
                }
            } else if !chain.writable.is_empty() {
                return None;
            } else if len != 0 {
                let start = chain.readable.min(MAX_MESSAGE);
                chain.readable = chain.readable.checked_add(len)?;
                let end = chain.readable.min(MAX_MESSAGE);
                let room = &mut self.outgoing[HEADER_LEN + start..HEADER_LEN + end];
                mem.read_slice(room, descriptor.addr).ok()?;
            }
            next = descriptor.next_descriptor();
            if next.is_none() && descriptor.flags & VRING_DESC_F_NEXT as u16 != 0 {
                return None;
            }
        }
        Some(chain)
    }

    fn write_reply(&mut self, pass: &Pass, target: Target, packet: usize) {
        let message = &self.incoming[HEADER_LEN..packet];
        let written = write_message(&self.mem, &target.buffers, message);
        self.complete(pass, target.queue, target.head, written);
    }

    fn write_error(&mut self, pass: &Pass, target: Target) {
        let header = OutHeader {
            len: OUT_HEADER_LEN as u32,
            error: -libc::EIO,
            unique: target.unique,
        };
        let written = write_message(&self.mem, &target.buffers, header.as_slice());
        self.complete(pass, target.queue, target.head, written);
    }

    /// The outcome of these requests is unknown, so they fail and are never sent again.
    fn answer_unanswered(&mut self, pass: &Pass) {
        for target in self.channel.take_unanswered() {
            self.write_error(pass, target);
        }
    }

    fn complete(&mut self, _pass: &Pass, index: usize, head: u16, len: usize) {
        let queue = &mut self.queues[index].queue;
        if let Err(e) = queue.add_used(&self.mem, head, len as u32) {
            error!("failed to add used elements to the queue: {e:?}");
        }
        if queue.needs_notification(&self.mem).unwrap_or(true) {
            self.interrupt.signal_used_queue();
        }
    }

    /// Returns whether the worker may sleep. A queue that waits is looked at again after the next
    /// event of the socket or the retry time, so a kick could not help it.
    fn enable_kicks(&mut self) -> bool {
        let _pass = ram_gate::enter();
        let mut may_sleep = true;
        for queue in &mut self.queues {
            if !queue.waiting && !queue.broken {
                may_sleep &= !queue.queue.enable_notification(&self.mem).unwrap_or(false);
            }
        }
        may_sleep
    }

    fn sleep(&mut self) {
        if let Some(socket) = self.channel.socket()
            && self.watches_writable != self.socket_full
        {
            self.watches_writable = self.socket_full;
            let mut events = EventSet::IN;
            events.set(EventSet::OUT, self.socket_full);
            self.epoll
                .ctl(
                    ControlOperation::Modify,
                    socket,
                    &EpollEvent::new(events, SOCKET),
                )
                .unwrap();
        }
        let timeout = if self.no_memory { MEMORY_RETRY_MS } else { -1 };
        let mut events: [EpollEvent; 4] = Default::default();
        let ready = match self.epoll.wait(events.len(), timeout, &mut events) {
            Ok(ready) => ready,
            Err(e) => {
                debug!("virtio-fs: failed to wait for events: {e}");
                return;
            }
        };
        self.no_memory = false;
        for event in &events[..ready] {
            match event.data() {
                STOP => {}
                SOCKET => {
                    let set = event.event_set();
                    if set.contains(EventSet::OUT) {
                        self.socket_full = false;
                    }
                    if set.intersects(EventSet::IN | EventSet::HANG_UP | EventSet::ERROR) {
                        self.socket_readable = true;
                    }
                }
                index => {
                    let _ = self.queues[index as usize].kick.read();
                }
            }
        }
    }
}

/// Returns the length for the used ring, which is 0 if the buffers no longer lie in guest memory.
fn write_message(mem: &GuestMemoryMmap, buffers: &[(GuestAddress, u32)], message: &[u8]) -> usize {
    let written = Writer::from_guest_buffers(mem, buffers.iter().copied())
        .map_err(|e| format!("{e:?}"))
        .and_then(|mut writer| writer.write_all(message).map_err(|e| e.to_string()));
    match written {
        Ok(()) => message.len(),
        Err(e) => {
            error!("virtio-fs: cannot write a reply: {e}");
            0
        }
    }
}
