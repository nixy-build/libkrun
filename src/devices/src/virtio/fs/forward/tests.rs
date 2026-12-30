use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::thread::JoinHandleExt;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use vm_memory::{ByteValued, Bytes, GuestAddress, GuestMemoryMmap};

use super::super::fuse::{BatchForgetIn, ForgetIn, ForgetOne, InHeader, Opcode, OutHeader};
use super::channel::{
    ADMISSION_THRESHOLD, Channel, MIN_SEND_BUFFER, REPLY_SLOTS, Sent, Target, socket_option,
};
use super::wire::{
    HEADER_LEN, Header, MAX_MESSAGE, MAX_PACKET, OUT_HEADER_LEN, Request, parse_request,
    valid_reply,
};
use super::{CONFIG_LEN, ForwardedFs, TAG_LEN};
use crate::BusDevice;
use crate::legacy::DummyIrqChip;
use crate::virtio::fs::defs::QUEUE_SIZE;
use crate::virtio::queue::Descriptor;
use crate::virtio::{MmioTransport, VirtioDevice, device_status, ram_gate};

const GENERATION: u64 = 0x0123_4567_89ab_cdef;
const HIPRIO: usize = 0;
const REQUESTS: usize = 1;
const NEXT: u16 = 1;
const WRITE: u16 = 2;
const RAM: usize = 64 << 20;
const PATIENCE: Duration = Duration::from_secs(10);
/// Long enough for a worker that should not act to show that it does.
const QUIET: Duration = Duration::from_millis(100);

fn socketpair(kind: libc::c_int) -> (OwnedFd, OwnedFd) {
    let mut fds = [0; 2];
    // SAFETY: both descriptors are new and get exactly one owner.
    unsafe {
        assert_eq!(
            libc::socketpair(libc::AF_UNIX, kind, 0, fds.as_mut_ptr()),
            0
        );
        (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1]))
    }
}

fn set_option<T>(socket: &OwnedFd, option: libc::c_int, value: T) {
    // SAFETY: `value` is valid for reads of its size.
    let result = unsafe {
        libc::setsockopt(
            socket.as_raw_fd(),
            libc::SOL_SOCKET,
            option,
            (&raw const value).cast(),
            size_of::<T>() as libc::socklen_t,
        )
    };
    assert_eq!(result, 0, "{}", io::Error::last_os_error());
}

fn connected() -> (OwnedFd, Peer) {
    connected_with(MIN_SEND_BUFFER)
}

/// The kernel doubles `send_buffer` and reports that.
fn connected_with(send_buffer: libc::c_int) -> (OwnedFd, Peer) {
    let (ours, theirs) = socketpair(libc::SOCK_SEQPACKET);
    for socket in [&ours, &theirs] {
        set_option(socket, libc::SO_SNDBUF, send_buffer);
        assert_eq!(
            socket_option(socket, libc::SO_SNDBUF).unwrap(),
            2 * send_buffer
        );
    }
    (ours, Peer(theirs))
}

/// Makes `sendto` fail with `errno` until that is 0 again.
#[derive(Default)]
pub(super) struct SendFault {
    errno: AtomicI32,
    count: AtomicU32,
}

impl SendFault {
    pub fn strikes(&self) -> bool {
        let errno = self.errno.load(Ordering::SeqCst);
        if errno == 0 {
            return false;
        }
        self.count.fetch_add(1, Ordering::SeqCst);
        // SAFETY: the pointer is valid for this thread.
        unsafe { *libc::__errno_location() = errno };
        true
    }
}

/// The process at the other end, as the test directs it.
struct Peer(OwnedFd);

struct Packet {
    header: Header,
    message: Vec<u8>,
}

impl Packet {
    fn opcode(&self) -> u32 {
        u32::from_le_bytes(self.message[4..8].try_into().unwrap())
    }

    fn unique(&self) -> u64 {
        u64::from_le_bytes(self.message[8..16].try_into().unwrap())
    }
}

impl Peer {
    /// `None` after `timeout`, and an empty packet once the device closed its end.
    fn receive_raw(&self, timeout: Duration) -> Option<Vec<u8>> {
        set_option(
            &self.0,
            libc::SO_RCVTIMEO,
            libc::timeval {
                tv_sec: timeout.as_secs() as libc::time_t,
                tv_usec: libc::suseconds_t::from(timeout.subsec_micros()),
            },
        );
        let mut packet = vec![0; MAX_PACKET + 1];
        // SAFETY: `packet` is valid for writes of its length.
        let len = unsafe {
            libc::recv(
                self.0.as_raw_fd(),
                packet.as_mut_ptr().cast(),
                packet.len(),
                0,
            )
        };
        if len < 0 {
            let error = io::Error::last_os_error();
            assert_eq!(error.kind(), io::ErrorKind::WouldBlock, "{error}");
            return None;
        }
        packet.truncate(len as usize);
        Some(packet)
    }

    fn receive(&self) -> Packet {
        let raw = self
            .receive_raw(PATIENCE)
            .expect("a packet from the device");
        let (header, message) = Header::decode(&raw).expect("a valid header");
        assert_eq!(header.generation, GENERATION);
        Packet {
            header,
            message: message.to_vec(),
        }
    }

    fn assert_nothing_arrives(&self) {
        assert!(
            self.receive_raw(QUIET).is_none(),
            "the device sent a packet"
        );
    }

    fn assert_closed(&self) {
        while !self
            .receive_raw(PATIENCE)
            .expect("the end of the connection")
            .is_empty()
        {}
    }

    fn send_raw(&self, packet: &[u8]) {
        // SAFETY: `packet` is valid for reads of its length.
        let len = unsafe {
            libc::send(
                self.0.as_raw_fd(),
                packet.as_ptr().cast(),
                packet.len(),
                libc::MSG_NOSIGNAL,
            )
        };
        assert_eq!(len, packet.len() as isize, "{}", io::Error::last_os_error());
    }

    fn answer(&self, request: &Packet, payload: &[u8]) {
        self.send_raw(&reply(request, payload));
    }
}

fn message(error: i32, unique: u64, payload: &[u8]) -> Vec<u8> {
    let header = OutHeader {
        len: (OUT_HEADER_LEN + payload.len()) as u32,
        error,
        unique,
    };
    [header.as_slice(), payload].concat()
}

fn reply(request: &Packet, payload: &[u8]) -> Vec<u8> {
    [
        request.header.encode().as_slice(),
        &message(0, request.unique(), payload),
    ]
    .concat()
}

fn request(opcode: Opcode, unique: u64, payload: &[u8]) -> Vec<u8> {
    let header = InHeader {
        len: (size_of::<InHeader>() + payload.len()) as u32,
        opcode: opcode as u32,
        unique,
        nodeid: 1,
        ..Default::default()
    };
    [header.as_slice(), payload].concat()
}

fn forget(unique: u64) -> Vec<u8> {
    request(Opcode::Forget, unique, ForgetIn { nlookup: 1 }.as_slice())
}

fn batch_forget(unique: u64, count: u32, records: usize) -> Vec<u8> {
    let mut payload = BatchForgetIn { count, dummy: 0 }.as_slice().to_vec();
    for nodeid in 0..records as u64 {
        payload.extend_from_slice(ForgetOne { nodeid, nlookup: 1 }.as_slice());
    }
    request(Opcode::BatchForget, unique, &payload)
}

/// The driver's side of the device. Holds the gate's test lock, because the worker has to get
/// through the process-wide gate.
struct Guest {
    mem: GuestMemoryMmap,
    fs: Arc<Mutex<ForwardedFs>>,
    transport: MmioTransport,
    published: [u16; 2],
    descriptors: u16,
    buffers: u64,
    _gate: MutexGuard<'static, ()>,
}

struct Chain {
    queue: usize,
    head: u16,
    output: GuestAddress,
}

impl Guest {
    fn new() -> (Self, Peer) {
        let (socket, peer) = connected();
        let fs = ForwardedFs::new("live", socket, GENERATION).unwrap();
        (Self::with(fs), peer)
    }

    fn with(fs: ForwardedFs) -> Self {
        let gate = ram_gate::test_lock();
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), RAM)]).unwrap();
        let fs = Arc::new(Mutex::new(fs));
        let transport =
            MmioTransport::new(mem.clone(), DummyIrqChip::new().into(), fs.clone()).unwrap();
        let mut guest = Self {
            mem,
            fs,
            transport,
            published: [0; 2],
            descriptors: 0,
            buffers: 0,
            _gate: gate,
        };
        guest.start();
        guest
    }

    fn write_register(&mut self, offset: u64, value: u32) {
        self.transport.write(0, offset, &value.to_le_bytes());
    }

    fn table(queue: usize) -> u64 {
        queue as u64 * 0x10000
    }

    fn avail(queue: usize) -> u64 {
        Self::table(queue) + 0x4000
    }

    fn used(queue: usize) -> u64 {
        Self::table(queue) + 0x5000
    }

    fn start(&mut self) {
        self.start_with([HIPRIO, REQUESTS].map(Self::used), [1; 2]);
    }

    fn start_with(&mut self, used_rings: [u64; 2], ready: [u32; 2]) {
        self.published = [0; 2];
        let mut status = device_status::ACKNOWLEDGE;
        self.write_register(0x70, status);
        status |= device_status::DRIVER;
        self.write_register(0x70, status);
        self.write_register(0x24, 1);
        self.write_register(0x20, 1);
        status |= device_status::FEATURES_OK;
        self.write_register(0x70, status);
        for queue in [HIPRIO, REQUESTS] {
            self.mem
                .write_slice(&[0; 0x10000], GuestAddress(Self::table(queue)))
                .unwrap();
            self.write_register(0x30, queue as u32);
            self.write_register(0x38, u32::from(QUEUE_SIZE));
            for (register, address) in [
                (0x80, Self::table(queue)),
                (0x90, Self::avail(queue)),
                (0xa0, used_rings[queue]),
            ] {
                self.write_register(register, address as u32);
                self.write_register(register + 4, (address >> 32) as u32);
            }
            self.write_register(0x44, ready[queue]);
        }
        status |= device_status::DRIVER_OK;
        self.write_register(0x70, status);
        assert!(self.fs.lock().unwrap().is_activated());
    }

    fn reset(&mut self) {
        self.write_register(0x70, 0);
        assert!(!self.fs.lock().unwrap().is_activated());
    }

    fn buffer(&mut self, len: usize) -> GuestAddress {
        const FIRST: u64 = 0x100000;
        let len = (len as u64).next_multiple_of(16);
        if FIRST + self.buffers + len > RAM as u64 {
            self.buffers = 0;
        }
        self.buffers += len;
        GuestAddress(FIRST + self.buffers - len)
    }

    /// Publishes a chain of descriptors given as address, length and flags without `NEXT`.
    fn publish(&mut self, queue: usize, chain: &[(u64, u32, u16)]) -> u16 {
        let at = |i: usize| (self.descriptors + i as u16) % QUEUE_SIZE;
        let head = at(0);
        for (i, (addr, len, flags)) in chain.iter().enumerate() {
            let last = i + 1 == chain.len();
            let descriptor = Descriptor {
                addr: *addr,
                len: *len,
                flags: if last { *flags } else { flags | NEXT },
                next: if last { 0 } else { at(i + 1) },
            };
            self.set_descriptor(queue, at(i), descriptor);
        }
        self.descriptors = at(chain.len());
        self.publish_head(queue, head);
        head
    }

    fn set_descriptor(&self, queue: usize, index: u16, descriptor: Descriptor) {
        let addr = Self::table(queue) + 16 * u64::from(index);
        self.mem.write_obj(descriptor, GuestAddress(addr)).unwrap();
    }

    fn publish_head(&mut self, queue: usize, head: u16) {
        let slot = u64::from(self.published[queue] % QUEUE_SIZE);
        self.mem
            .write_obj(head, GuestAddress(Self::avail(queue) + 4 + 2 * slot))
            .unwrap();
        self.set_available(queue, self.published[queue].wrapping_add(1));
    }

    fn set_available(&mut self, queue: usize, index: u16) {
        self.published[queue] = index;
        self.mem
            .store(
                index,
                GuestAddress(Self::avail(queue) + 2),
                Ordering::Release,
            )
            .unwrap();
    }

    fn kick(&mut self, queue: usize) {
        self.write_register(0x50, queue as u32);
    }

    fn submit(&mut self, queue: usize, request: &[u8], room: usize) -> Chain {
        let input = self.buffer(request.len());
        let output = self.buffer(room);
        self.mem.write_slice(request, input).unwrap();
        self.mem.write_slice(&vec![0xee; room], output).unwrap();
        let mut chain = vec![(input.0, request.len() as u32, 0)];
        if room > 0 {
            chain.push((output.0, room as u32, WRITE));
        }
        let head = self.publish(queue, &chain);
        self.kick(queue);
        Chain {
            queue,
            head,
            output,
        }
    }

    fn lookup(&mut self, unique: u64) -> Chain {
        self.submit(REQUESTS, &request(Opcode::Lookup, unique, b"name\0"), 256)
    }

    fn used_index(&self, queue: usize) -> u16 {
        self.mem
            .load(GuestAddress(Self::used(queue) + 2), Ordering::Acquire)
            .unwrap()
    }

    fn wait_used(&self, queue: usize, count: u16) {
        let deadline = Instant::now() + PATIENCE;
        while self.used_index(queue) != count {
            assert!(
                Instant::now() < deadline,
                "queue {queue} has {} used chains and not {count}",
                self.used_index(queue)
            );
            thread::sleep(Duration::from_micros(200));
        }
    }

    /// The lengths with which the device returned the chain.
    fn used_lengths(&self, chain: &Chain) -> Vec<u32> {
        let count = self.used_index(chain.queue);
        assert!(count <= QUEUE_SIZE);
        (0..u64::from(count))
            .map(|i| {
                let addr = GuestAddress(Self::used(chain.queue) + 4 + 8 * i);
                self.mem.read_obj::<[u32; 2]>(addr).unwrap()
            })
            .filter_map(|[id, len]| (id == u32::from(chain.head)).then_some(len))
            .collect()
    }

    fn output(&self, chain: &Chain, len: usize) -> Vec<u8> {
        let mut output = vec![0; len];
        self.mem.read_slice(&mut output, chain.output).unwrap();
        output
    }

    fn assert_answered(&self, chain: &Chain, expected: &[u8]) {
        assert_eq!(self.used_lengths(chain), [expected.len() as u32]);
        assert!(
            self.output(chain, expected.len()) == expected,
            "wrong reply"
        );
    }

    fn assert_failed(&self, chain: &Chain, unique: u64) {
        self.assert_answered(chain, &message(-libc::EIO, unique, &[]));
    }

    fn worker_cpu(&self) -> Duration {
        let fs = self.fs.lock().unwrap();
        let worker = fs.running.as_ref().unwrap().worker.as_pthread_t();
        // SAFETY: the worker is not joined while the device is locked, and both calls only write to
        // the locals.
        unsafe {
            let (mut clock, mut time) = (0, std::mem::zeroed::<libc::timespec>());
            assert_eq!(libc::pthread_getcpuclockid(worker, &mut clock), 0);
            assert_eq!(libc::clock_gettime(clock, &mut time), 0);
            Duration::new(time.tv_sec as u64, time.tv_nsec as u32)
        }
    }

    fn assert_worker_sleeps(&self) {
        thread::sleep(QUIET);
        let before = self.worker_cpu();
        thread::sleep(5 * QUIET);
        let spent = self.worker_cpu() - before;
        assert!(
            spent < Duration::from_millis(10),
            "the worker spins: {spent:?}"
        );
    }

    /// Sends forgets that nobody reads until the socket takes no more. Returns how many got through.
    fn fill_socket(&mut self) -> u16 {
        loop {
            self.submit(HIPRIO, &forget(u64::from(self.published[HIPRIO])), 0);
            let published = self.published[HIPRIO];
            assert!(published < QUEUE_SIZE, "the socket never fills");
            let deadline = Instant::now() + 2 * QUIET;
            while self.used_index(HIPRIO) != published {
                if Instant::now() > deadline {
                    return self.used_index(HIPRIO);
                }
                thread::yield_now();
            }
        }
    }
}

impl Drop for Guest {
    fn drop(&mut self) {
        self.write_register(0x70, 0);
    }
}

#[test]
fn header_has_the_documented_layout() {
    let header = Header {
        generation: 0x0807_0605_0403_0201,
        request_id: 0x100f_0e0d_0c0b_0a09,
        queue: 0x1211,
        reply_cap: 0x1817_1615,
    };
    let bytes = header.encode();
    let mut expected: Vec<u8> = (1..=24).collect();
    expected[18..20].copy_from_slice(&[1, 0]);
    assert_eq!(bytes.as_slice(), expected);
    assert_eq!(MAX_PACKET, 135_192);

    assert_eq!(Header::decode(&bytes), Some((header, &[][..])));
    assert_eq!(Header::decode(&bytes[..23]), None);
    for version in [0, 2, 0x100] {
        let mut other = bytes;
        other[18..20].copy_from_slice(&u16::to_le_bytes(version));
        assert_eq!(Header::decode(&other), None);
    }
}

#[test]
fn requests_are_classified_by_opcode_and_exact_length() {
    let lookup = request(Opcode::Lookup, 7, b"name\0");
    assert_eq!(parse_request(&lookup), Some(Request::Normal { unique: 7 }));
    assert_eq!(parse_request(&lookup[..lookup.len() - 1]), None);
    assert_eq!(parse_request(&[lookup.as_slice(), &[0]].concat()), None);
    assert_eq!(parse_request(&lookup[..39]), None);
    assert_eq!(parse_request(&[]), None);

    assert_eq!(parse_request(&forget(1)), Some(Request::Forget));
    assert_eq!(parse_request(&request(Opcode::Forget, 1, &[0; 16])), None);
    for (count, records, valid) in [
        (0, 0, true),
        (3, 3, true),
        (4, 3, false),
        (2, 3, false),
        (u32::MAX, 3, false),
    ] {
        let batch = batch_forget(1, count, records);
        assert_eq!(parse_request(&batch).is_some(), valid, "{count} {records}");
    }
    assert_eq!(
        parse_request(&request(Opcode::BatchForget, 1, &[0; 4])),
        None
    );
    assert_eq!(parse_request(&request(Opcode::Interrupt, 1, &[0; 8])), None);
    assert_eq!(parse_request(&request(Opcode::NotifyReply, 1, &[])), None);
}

#[test]
fn replies_must_match_request_capacity_and_length() {
    let good = message(0, 7, &[1; 8]);
    assert!(valid_reply(&good, 7, 24));
    assert!(!valid_reply(&good, 7, 23), "larger than the room");
    assert!(!valid_reply(&good, 8, 24), "another request's ID");
    assert!(!valid_reply(&good[..23], 7, 24), "truncated");
    assert!(!valid_reply(&good[..15], 7, 24), "no header");
    assert!(valid_reply(&message(-libc::ENOENT, 7, &[]), 7, 24));
    assert!(!valid_reply(&message(-libc::ENOENT, 7, &[1]), 7, 24));
    for error in [1, -4096, i32::MIN] {
        assert!(!valid_reply(&message(error, 7, &[]), 7, 24), "{error}");
    }
}

#[test]
fn constructor_refuses_unfit_sockets_and_tags() {
    let refused = |socket: OwnedFd| {
        ForwardedFs::new("live", socket, GENERATION)
            .err()
            .expect("the socket is refused")
    };
    refused(std::fs::File::open("/dev/null").unwrap().into());
    for kind in [libc::SOCK_STREAM, libc::SOCK_DGRAM] {
        let (socket, _peer) = socketpair(kind);
        set_option(&socket, libc::SO_SNDBUF, MIN_SEND_BUFFER);
        assert_eq!(refused(socket).kind(), io::ErrorKind::InvalidInput);
    }
    // SAFETY: the descriptor is new and gets exactly one owner.
    let unconnected =
        unsafe { OwnedFd::from_raw_fd(libc::socket(libc::AF_UNIX, libc::SOCK_SEQPACKET, 0)) };
    set_option(&unconnected, libc::SO_SNDBUF, MIN_SEND_BUFFER);
    assert!(refused(unconnected).to_string().contains("not connected"));

    let (socket, peer) = socketpair(libc::SOCK_SEQPACKET);
    // The kernel doubles the value.
    set_option(&socket, libc::SO_SNDBUF, MIN_SEND_BUFFER / 2 - 1);
    assert!(refused(socket).to_string().contains("send buffer"));
    Peer(peer).assert_closed();

    for tag in ["", "a\0b", &"x".repeat(TAG_LEN + 1)] {
        let (socket, peer) = connected();
        assert!(ForwardedFs::new(tag, socket, GENERATION).is_err());
        peer.assert_closed();
    }
}

#[test]
fn device_offers_two_queues_and_no_experimental_feature() {
    let (socket, _peer) = connected();
    let tag = "x".repeat(TAG_LEN);
    let fs = ForwardedFs::new(&tag, socket, GENERATION).unwrap();
    assert_eq!(fs.queue_config().len(), 2);
    assert_eq!(fs.avail_features(), 1 << 32 | 1 << 29);
    assert!(fs.sync_queue(2).is_none());
    assert!(fs.shm_region().is_none());
    let mut config = [0xff; CONFIG_LEN + 4];
    fs.read_config(0, &mut config);
    assert_eq!(&config[..TAG_LEN], tag.as_bytes());
    assert_eq!(config[TAG_LEN..], [1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff]);
    let mut beyond = [0xff; 4];
    fs.read_config(u64::MAX, &mut beyond);
    fs.read_config(CONFIG_LEN as u64, &mut beyond);
    assert_eq!(beyond, [0xff; 4]);
}

#[test]
fn largest_packets_pass_in_both_directions() {
    let (socket, peer) = connected_with(MIN_SEND_BUFFER / 2);
    let mut guest = Guest::with(ForwardedFs::new("live", socket, GENERATION).unwrap());
    let payload: Vec<u8> = (0..MAX_MESSAGE - size_of::<InHeader>())
        .map(|i| (i % 251) as u8)
        .collect();
    let write = request(Opcode::Write, 1, &payload);
    assert_eq!(write.len(), MAX_MESSAGE);

    // The driver passes such a request in many pieces.
    let input = guest.buffer(write.len());
    let output = guest.buffer(MAX_MESSAGE + 100);
    guest.mem.write_slice(&write, input).unwrap();
    let mut pieces = vec![(input.0, 40, 0), (0, 0, 0)];
    for start in (40..write.len()).step_by(4096) {
        let len = (write.len() - start).min(4096);
        pieces.push((input.0 + start as u64, len as u32, 0));
    }
    for start in (0..MAX_MESSAGE + 100).step_by(5000) {
        let len = (MAX_MESSAGE + 100 - start).min(5000);
        pieces.push((output.0 + start as u64, len as u32, WRITE));
    }
    pieces.push((u64::MAX, 0, WRITE));
    let head = guest.publish(REQUESTS, &pieces);
    guest.kick(REQUESTS);

    let packet = peer.receive();
    assert!(packet.message == write, "the request changed on its way");
    assert_eq!(packet.header.queue, 1);
    assert_eq!(packet.header.reply_cap as usize, MAX_MESSAGE);
    let data: Vec<u8> = (0..MAX_MESSAGE - OUT_HEADER_LEN)
        .map(|i| (i % 241) as u8)
        .collect();
    peer.answer(&packet, &data);
    guest.wait_used(REQUESTS, 1);
    let chain = Chain {
        queue: REQUESTS,
        head,
        output,
    };
    guest.assert_answered(&chain, &message(0, 1, &data));
}

#[test]
fn malformed_requests_never_reach_the_peer() {
    let (mut guest, peer) = Guest::new();
    let mut used = [0; 2];

    let mut cut = request(Opcode::Lookup, 11, b"name\0");
    cut.pop();
    let refused = [
        (cut, 11),
        (request(Opcode::Write, 12, &vec![0; MAX_MESSAGE]), 12),
        (request(Opcode::Interrupt, 13, &[0; 8]), 13),
        (forget(14), 14),
        (batch_forget(15, 2, 1), 15),
    ];
    for (request, unique) in refused {
        let chain = guest.submit(REQUESTS, &request, 256);
        used[REQUESTS] += 1;
        guest.wait_used(REQUESTS, used[REQUESTS]);
        guest.assert_failed(&chain, unique);
    }
    // Without room for an answer there is only the length 0.
    for (request, room) in [
        (request(Opcode::Lookup, 1, b"name\0"), 0),
        (request(Opcode::Lookup, 1, b"name\0"), OUT_HEADER_LEN - 1),
        (batch_forget(1, 2, 1), 0),
        (vec![0; 39], 256),
    ] {
        let chain = guest.submit(HIPRIO, &request, room);
        used[HIPRIO] += 1;
        guest.wait_used(HIPRIO, used[HIPRIO]);
        assert_eq!(guest.used_lengths(&chain), [0]);
    }

    let lookup = request(Opcode::Lookup, 1, b"name\0");
    let len = lookup.len() as u32;
    let input = guest.buffer(lookup.len());
    guest.mem.write_slice(&lookup, input).unwrap();
    let output = guest.buffer(256).0;
    for chain in [
        vec![(output, 256, WRITE), (input.0, len, 0)],
        vec![(input.0, len, 0), (RAM as u64 - 8, 256, WRITE)],
        vec![(input.0, len, 0), (u64::MAX - 8, 256, WRITE)],
        vec![(RAM as u64, len, 0), (output, 256, WRITE)],
        vec![(input.0, len, 4), (output, 256, WRITE)],
    ] {
        guest.publish(REQUESTS, &chain);
        used[REQUESTS] += 1;
    }
    // A chain that never ends, and one whose second descriptor leaves the table.
    let link = |next| Descriptor {
        addr: input.0,
        len: 1,
        flags: NEXT,
        next,
    };
    guest.set_descriptor(REQUESTS, 900, link(900));
    guest.set_descriptor(REQUESTS, 901, link(902));
    guest.set_descriptor(REQUESTS, 902, link(QUEUE_SIZE));
    for head in [900, 901] {
        guest.publish_head(REQUESTS, head);
        used[REQUESTS] += 1;
    }
    guest.kick(REQUESTS);
    guest.wait_used(REQUESTS, used[REQUESTS]);

    peer.assert_nothing_arrives();
    let chain = guest.lookup(99);
    let packet = peer.receive();
    assert_eq!((packet.unique(), packet.header.request_id), (99, 1));
    peer.answer(&packet, b"found");
    guest.wait_used(REQUESTS, used[REQUESTS] + 1);
    guest.assert_answered(&chain, &message(0, 99, b"found"));
}

#[test]
fn invalid_queues_are_ignored_until_a_reset() {
    let rings = [HIPRIO, REQUESTS].map(Guest::used);
    let (mut guest, peer) = Guest::new();
    for round in 0..2 {
        for queue in [HIPRIO, REQUESTS] {
            for (used_ring, ready) in [
                (rings[queue] + 2, 1),
                (RAM as u64, 1),
                (1 << 40, 1),
                (rings[queue], 0),
            ] {
                println!("queue {queue}, used ring {used_ring:#x}, ready {ready}");
                let mut used_rings = rings;
                used_rings[queue] = used_ring;
                let mut readies = [1; 2];
                readies[queue] = ready;
                guest.reset();
                guest.start_with(used_rings, readies);
                guest.lookup(1);
                guest.submit(HIPRIO, &forget(2), 0);
                peer.assert_nothing_arrives();
                assert_eq!([HIPRIO, REQUESTS].map(|q| guest.used_index(q)), [0; 2]);
            }
        }
        guest.reset();
        guest.start();
        let chain = guest.lookup(3);
        let packet = peer.receive();
        assert_eq!(packet.header.request_id, round + 1);
        peer.answer(&packet, b"found");
        guest.wait_used(REQUESTS, 1);
        guest.assert_answered(&chain, &message(0, 3, b"found"));
    }
}

#[test]
fn a_device_that_lost_its_channel_does_nothing() {
    let (socket, peer) = connected();
    let mut fs = ForwardedFs::new("live", socket, GENERATION).unwrap();
    fs.channel = None;
    let mut guest = Guest::with(fs);
    for _ in 0..2 {
        guest.lookup(1);
        thread::sleep(QUIET);
        assert_eq!(guest.used_index(REQUESTS), 0);
        guest.reset();
        guest.start();
    }
    peer.assert_closed();
}

#[test]
fn a_broken_ring_stops_only_its_queue_until_a_reset() {
    for beyond_table in [false, true] {
        let (mut guest, peer) = Guest::new();
        if beyond_table {
            guest.publish_head(HIPRIO, QUEUE_SIZE);
        } else {
            guest.set_available(HIPRIO, QUEUE_SIZE + 1);
        }
        guest.kick(HIPRIO);
        guest.assert_worker_sleeps();
        assert_eq!(guest.used_index(HIPRIO), 0);

        guest.lookup(1);
        peer.answer(&peer.receive(), &[]);
        guest.wait_used(REQUESTS, 1);

        guest.reset();
        guest.start();
        guest.submit(HIPRIO, &forget(2), 0);
        assert_eq!(peer.receive().unique(), 2);
    }
}

#[test]
fn any_protocol_violation_of_the_peer_is_final() {
    type Forgery = fn(&Packet) -> Vec<u8>;
    type Case<'a> = (&'a str, &'a dyn Fn(&Packet) -> Vec<u8>);
    let forged_header = |change: fn(&mut Header)| {
        move |request: &Packet| {
            let mut header = request.header;
            change(&mut header);
            [
                header.encode().as_slice(),
                &message(0, request.unique(), &[]),
            ]
            .concat()
        }
    };
    let generation = forged_header(|h| h.generation += 1);
    let stale_id = forged_header(|h| h.request_id -= 1);
    let future_id = forged_header(|h| h.request_id += 1);
    let queue = forged_header(|h| h.queue = 0);
    let capacity = forged_header(|h| h.reply_cap += 1);
    let version: Forgery = |r| {
        let mut packet = reply(r, &[]);
        packet[18] = 2;
        packet
    };
    let unique: Forgery = |r| {
        [
            r.header.encode().as_slice(),
            &message(0, r.unique() + 1, &[]),
        ]
        .concat()
    };
    let length: Forgery = |r| {
        let mut packet = reply(r, &[]);
        packet.push(0);
        packet
    };
    let beyond_capacity: Forgery = |r| {
        reply(
            r,
            &vec![0; r.header.reply_cap as usize - OUT_HEADER_LEN + 1],
        )
    };
    let positive_error: Forgery =
        |r| [r.header.encode().as_slice(), &message(5, r.unique(), &[])].concat();
    let no_message: Forgery = |r| r.header.encode().to_vec();
    let short: Forgery = |r| r.header.encode()[..HEADER_LEN - 1].to_vec();
    let empty: Forgery = |_| Vec::new();
    let oversize: Forgery = |r| {
        let mut packet = reply(r, &[]);
        packet.resize(MAX_PACKET + 1, 0);
        packet
    };
    let forgeries: [Case; 14] = [
        ("generation", &generation),
        ("stale ID", &stale_id),
        ("future ID", &future_id),
        ("queue", &queue),
        ("capacity", &capacity),
        ("version", &version),
        ("unique", &unique),
        ("length", &length),
        ("beyond capacity", &beyond_capacity),
        ("positive error", &positive_error),
        ("no message", &no_message),
        ("short", &short),
        ("empty", &empty),
        ("oversize", &oversize),
    ];
    for (name, forge) in forgeries {
        println!("{name}");
        let (mut guest, peer) = Guest::new();
        let waiting = [guest.lookup(21), guest.lookup(22)];
        let packet = peer.receive();
        peer.send_raw(&forge(&packet));
        guest.wait_used(REQUESTS, 2);
        guest.assert_failed(&waiting[0], 21);
        guest.assert_failed(&waiting[1], 22);
        peer.assert_closed();

        let later = guest.lookup(23);
        guest.wait_used(REQUESTS, 3);
        guest.assert_failed(&later, 23);
        let later = guest.submit(HIPRIO, &forget(24), 0);
        guest.wait_used(HIPRIO, 1);
        assert_eq!(guest.used_lengths(&later), [0]);
        guest.assert_worker_sleeps();

        guest.reset();
        guest.start();
        let restarted = guest.lookup(25);
        guest.wait_used(REQUESTS, 1);
        guest.assert_failed(&restarted, 25);
    }
}

#[test]
fn a_repeated_or_unasked_reply_is_final() {
    for asked in [true, false] {
        let (mut guest, peer) = Guest::new();
        let chain = guest.lookup(1);
        let packet = peer.receive();
        peer.answer(&packet, b"once");
        guest.wait_used(REQUESTS, 1);
        if asked {
            peer.answer(&packet, b"twice");
        } else {
            guest.submit(HIPRIO, &forget(2), 0);
            peer.answer(&peer.receive(), &[]);
        }
        peer.assert_closed();
        guest.assert_answered(&chain, &message(0, 1, b"once"));
        let later = guest.lookup(3);
        guest.wait_used(REQUESTS, 2);
        guest.assert_failed(&later, 3);
    }
}

#[test]
fn losing_the_peer_fails_every_waiting_request_once() {
    let (mut guest, peer) = Guest::new();
    let chains: Vec<_> = (0..100).map(|unique| guest.lookup(unique)).collect();
    for _ in 0..10 {
        peer.receive();
    }
    drop(peer);
    guest.wait_used(REQUESTS, 100);
    for (unique, chain) in chains.iter().enumerate() {
        guest.assert_failed(chain, unique as u64);
    }
    guest.assert_worker_sleeps();
    assert_eq!(guest.used_index(REQUESTS), 100);
}

#[test]
fn forgets_complete_without_a_reply() {
    let (mut guest, peer) = Guest::new();
    let chains = [
        guest.submit(HIPRIO, &forget(1), 0),
        guest.submit(HIPRIO, &batch_forget(2, 3, 3), 0),
        guest.submit(REQUESTS, &forget(3), 0),
    ];
    guest.wait_used(HIPRIO, 2);
    guest.wait_used(REQUESTS, 1);
    for chain in &chains {
        assert_eq!(guest.used_lengths(chain), [0]);
    }
    let packets: Vec<_> = (0..3).map(|_| peer.receive()).collect();
    for (packet, id) in packets.iter().zip(1..) {
        assert_eq!((packet.header.request_id, packet.header.reply_cap), (id, 0));
    }
    guest.lookup(4);
    assert_eq!(peer.receive().header.request_id, 4);
}

#[test]
fn replies_complete_in_any_order() {
    let (mut guest, peer) = Guest::new();
    let chains: Vec<_> = (0..20).map(|unique| guest.lookup(unique)).collect();
    let packets: Vec<_> = (0..20).map(|_| peer.receive()).collect();
    for (done, packet) in packets.iter().rev().enumerate() {
        peer.answer(packet, &packet.unique().to_le_bytes());
        guest.wait_used(REQUESTS, done as u16 + 1);
    }
    for (unique, chain) in chains.iter().enumerate() {
        let unique = unique as u64;
        guest.assert_answered(chain, &message(0, unique, &unique.to_le_bytes()));
    }
}

#[test]
fn forgets_pass_while_every_reply_slot_is_taken() {
    let (mut guest, peer) = Guest::new();
    let total = REPLY_SLOTS + 6;
    for unique in 0..total {
        guest.lookup(unique as u64);
    }
    let mut waiting: Vec<_> = (0..REPLY_SLOTS).map(|_| peer.receive()).collect();
    peer.assert_nothing_arrives();
    guest.submit(HIPRIO, &forget(1000), 0);
    guest.wait_used(HIPRIO, 1);
    assert_eq!(peer.receive().unique(), 1000);
    // A request on the high priority queue has to wait like any other.
    guest.submit(HIPRIO, &request(Opcode::Lookup, 1001, b"name\0"), 256);
    peer.assert_nothing_arrives();
    guest.assert_worker_sleeps();
    assert_eq!(guest.used_index(REQUESTS), 0);

    for _ in 0..total + 1 - REPLY_SLOTS {
        peer.answer(&waiting.remove(0), &[]);
        waiting.push(peer.receive());
    }
    for packet in &waiting {
        peer.answer(packet, &[]);
    }
    guest.wait_used(REQUESTS, total as u16);
    guest.wait_used(HIPRIO, 2);
}

#[test]
fn two_large_writes_overlap_and_a_third_waits() {
    let (mut guest, peer) = Guest::new();
    let write = request(Opcode::Write, 1, &vec![7; (128 << 10) + 40]);
    for _ in 0..3 {
        guest.submit(REQUESTS, &write, 24);
    }
    let first = peer.receive();
    let second = peer.receive();
    peer.assert_nothing_arrives();
    peer.answer(&second, &[0; 8]);
    let third = peer.receive();
    assert!(third.message == write);
    peer.answer(&first, &[0; 8]);
    peer.answer(&third, &[0; 8]);
    guest.wait_used(REQUESTS, 3);
}

#[test]
fn unanswered_bytes_and_requests_stay_below_their_limits() {
    let target = |head| Target {
        queue: REQUESTS,
        head,
        unique: 1,
        buffers: Vec::new(),
    };
    for (len, admitted, charged) in [
        (MAX_PACKET, 2, 270_384),
        (ADMISSION_THRESHOLD / 4 + 1, 4, 196_612),
        (HEADER_LEN + 45, REPLY_SLOTS, 4_416),
    ] {
        let (socket, _peer) = connected();
        let mut channel = Channel::new(socket, GENERATION).unwrap();
        let mut packet = vec![0; len];
        let mut sent = 0;
        while channel.has_credit() {
            let Sent::Accepted(header) = channel.send(&mut packet, REQUESTS, 16) else {
                panic!("the socket is full after {sent} packets");
            };
            channel.await_reply(header, len, target(sent));
            sent += 1;
        }
        assert_eq!((usize::from(sent), channel.charged()), (admitted, charged));
    }

    let (socket, _peer) = connected();
    let mut channel = Channel::new(socket, GENERATION).unwrap();
    for len in [ADMISSION_THRESHOLD - 1 - MAX_PACKET, MAX_PACKET, MAX_PACKET] {
        assert!(channel.has_credit());
        let header = Header {
            generation: GENERATION,
            request_id: 1,
            queue: 1,
            reply_cap: 16,
        };
        channel.await_reply(header, len, target(0));
    }
    assert!(!channel.has_credit());
    assert_eq!(channel.charged(), 331_799);
}

#[test]
fn a_socket_full_of_forgets_drains_without_replies() {
    let (mut guest, peer) = Guest::new();
    let used = guest.fill_socket();
    let published = guest.published[HIPRIO];
    assert_eq!(used + 1, published);
    guest.assert_worker_sleeps();
    assert_eq!(guest.used_index(HIPRIO), used);

    for id in 0..u64::from(published) {
        let packet = peer.receive();
        assert_eq!(packet.opcode(), Opcode::Forget as u32);
        assert_eq!((packet.header.request_id, packet.unique()), (id + 1, id));
    }
    guest.wait_used(HIPRIO, published);
    peer.assert_nothing_arrives();
    guest.assert_worker_sleeps();

    let chain = guest.lookup(5000);
    peer.answer(&peer.receive(), b"found");
    guest.wait_used(REQUESTS, 1);
    guest.assert_answered(&chain, &message(0, 5000, b"found"));
    assert_eq!(guest.used_index(HIPRIO), published);
}

#[test]
fn packets_wait_while_the_host_has_no_memory() {
    for errno in [libc::ENOBUFS, libc::ENOMEM] {
        let (socket, peer) = connected();
        let fs = ForwardedFs::new("live", socket, GENERATION).unwrap();
        let fault = Arc::clone(&fs.channel.as_ref().unwrap().send_fault);
        let mut guest = Guest::with(fs);
        let earlier = guest.lookup(1);
        let packet = peer.receive();

        fault.errno.store(errno, Ordering::SeqCst);
        let start = Instant::now();
        let refused = guest.lookup(2);
        guest.submit(HIPRIO, &forget(3), 0);
        peer.answer(&packet, b"earlier");
        guest.wait_used(REQUESTS, 1);
        guest.assert_answered(&earlier, &message(0, 1, b"earlier"));
        peer.assert_nothing_arrives();
        guest.assert_worker_sleeps();
        assert_eq!(guest.used_index(HIPRIO), 0);
        let attempts = u128::from(fault.count.load(Ordering::SeqCst));
        let most = start.elapsed().as_millis() / 10 + 10;
        assert!((2..=most).contains(&attempts), "{attempts} attempts");

        // Nothing but time tells the worker that there is memory again.
        fault.errno.store(0, Ordering::SeqCst);
        let mut packets = [peer.receive(), peer.receive()];
        assert_eq!(packets.each_ref().map(|p| p.header.request_id), [2, 3]);
        packets.sort_by_key(Packet::unique);
        assert_eq!(packets.each_ref().map(Packet::unique), [2, 3]);
        peer.answer(&packets[0], b"found");
        guest.wait_used(REQUESTS, 2);
        guest.wait_used(HIPRIO, 1);
        guest.assert_answered(&refused, &message(0, 2, b"found"));
        peer.assert_nothing_arrives();

        fault.errno.store(errno, Ordering::SeqCst);
        guest.lookup(4);
        guest.reset();
        fault.errno.store(0, Ordering::SeqCst);
        guest.start();
        guest.lookup(5);
        assert_eq!(peer.receive().unique(), 5);
    }
}

#[test]
fn a_silent_peer_does_not_delay_a_reset() {
    for full in [true, false] {
        let (mut guest, _peer) = Guest::new();
        if full {
            guest.fill_socket();
        }
        for unique in 0..100 {
            guest.lookup(unique);
        }
        thread::sleep(QUIET);
        let start = Instant::now();
        guest.reset();
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(guest.used_index(REQUESTS), 0);
    }
}

#[test]
fn a_late_reply_never_reaches_a_reset_queue() {
    let (mut guest, peer) = Guest::new();
    let before = [guest.lookup(1), guest.lookup(2)];
    let late = [peer.receive(), peer.receive()];
    guest.reset();
    guest.start();
    peer.answer(&late[0], b"late");
    let chain = guest.lookup(3);
    let packet = peer.receive();
    assert_eq!(packet.header.request_id, 3);
    peer.answer(&late[1], b"late");
    peer.answer(&packet, b"new");
    guest.wait_used(REQUESTS, 1);
    guest.assert_answered(&chain, &message(0, 3, b"new"));
    for chain in &before {
        assert_eq!(guest.output(chain, 256), [0xee; 256]);
    }
}

#[test]
fn requests_from_before_a_reset_keep_their_slots() {
    let (mut guest, peer) = Guest::new();
    for unique in 0..REPLY_SLOTS {
        guest.lookup(unique as u64);
    }
    let late: Vec<_> = (0..REPLY_SLOTS).map(|_| peer.receive()).collect();
    guest.reset();
    guest.start();
    guest.lookup(1000);
    peer.assert_nothing_arrives();
    guest.assert_worker_sleeps();
    peer.answer(&late[0], &[]);
    assert_eq!(peer.receive().unique(), 1000);
    assert_eq!(guest.used_index(REQUESTS), 0);
}

#[test]
fn a_pause_keeps_replies_back_and_publishes_them_once() {
    let (mut guest, peer) = Guest::new();
    let owner = ram_gate::claim().unwrap();
    let mut used = 0;
    for round in 0..3u64 {
        let chains: Vec<_> = (0..10).map(|i| guest.lookup(round * 100 + i)).collect();
        let packets: Vec<_> = (0..10).map(|_| peer.receive()).collect();
        // Ten unanswered requests do not hold up the pause.
        assert!(owner.close(Instant::now() + Duration::from_secs(1)));
        for packet in packets.iter().rev() {
            peer.answer(packet, b"during the pause");
        }
        let meanwhile = guest.lookup(round * 100 + 50);
        peer.assert_nothing_arrives();
        guest.assert_worker_sleeps();
        assert_eq!(guest.used_index(REQUESTS), used);
        for chain in &chains {
            assert_eq!(guest.output(chain, 256), [0xee; 256]);
        }

        owner.open();
        used += 10;
        peer.answer(&peer.receive(), b"after it");
        guest.wait_used(REQUESTS, used + 1);
        used += 1;
        for (i, chain) in chains.iter().enumerate() {
            let unique = round * 100 + i as u64;
            guest.assert_answered(chain, &message(0, unique, b"during the pause"));
        }
        guest.assert_answered(&meanwhile, &message(0, round * 100 + 50, b"after it"));
    }
    thread::sleep(QUIET);
    assert_eq!(guest.used_index(REQUESTS), used);
}

#[test]
fn losing_the_peer_during_a_pause_shows_after_it() {
    let (mut guest, peer) = Guest::new();
    let owner = ram_gate::claim().unwrap();
    let chain = guest.lookup(1);
    peer.receive();
    assert!(owner.close(Instant::now() + Duration::from_secs(1)));
    drop(peer);
    thread::sleep(QUIET);
    assert_eq!(guest.used_index(REQUESTS), 0);
    owner.open();
    guest.wait_used(REQUESTS, 1);
    guest.assert_failed(&chain, 1);
}

#[test]
fn request_ids_end_instead_of_wrapping() {
    let (socket, peer) = connected();
    let mut fs = ForwardedFs::new("live", socket, GENERATION).unwrap();
    fs.channel.as_mut().unwrap().set_last_id(u64::MAX - 2);
    let mut guest = Guest::with(fs);
    let first = guest.lookup(1);
    let packet = peer.receive();
    assert_eq!(packet.header.request_id, u64::MAX - 1);
    peer.answer(&packet, &[]);
    guest.wait_used(REQUESTS, 1);
    guest.assert_answered(&first, &message(0, 1, &[]));
    let second = guest.lookup(2);
    guest.wait_used(REQUESTS, 2);
    guest.assert_failed(&second, 2);
    peer.assert_closed();
}

#[test]
fn a_slow_operation_does_not_hold_up_others() {
    let (mut guest, peer) = Guest::new();
    let slow = guest.submit(REQUESTS, &request(Opcode::Fsync, 1, &[0; 16]), 16);
    let fsync = peer.receive();
    for unique in 2..500 {
        guest.lookup(unique);
        peer.answer(&peer.receive(), &[]);
    }
    guest.wait_used(REQUESTS, 498);
    peer.answer(&fsync, &[]);
    guest.wait_used(REQUESTS, 499);
    guest.assert_answered(&slow, &message(0, 1, &[]));
}

#[test]
#[ignore = "takes 31 seconds"]
fn an_operation_of_31_seconds_still_completes() {
    let (mut guest, peer) = Guest::new();
    let chain = guest.submit(REQUESTS, &request(Opcode::Fsync, 1, &[0; 16]), 16);
    let fsync = peer.receive();
    thread::sleep(Duration::from_secs(31));
    assert_eq!(guest.used_index(REQUESTS), 0);
    peer.answer(&fsync, &[]);
    guest.wait_used(REQUESTS, 1);
    guest.assert_answered(&chain, &message(0, 1, &[]));
}
