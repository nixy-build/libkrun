use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use tempfile::NamedTempFile;
use virtio_bindings::virtio_blk::*;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use crate::bus::BusDevice;
use crate::legacy::DummyIrqChip;
use crate::virtio::block::device::{Block, CacheType};
use crate::virtio::block::{DiskFormat, SyncMode};
use crate::virtio::mmio::MmioTransport;
use crate::virtio::queue::tests::VirtQueue;
use crate::virtio::{DeviceQueue, InterruptTransport, VirtioDevice, device_status};
use utils::eventfd::{EFD_NONBLOCK, EventFd};

const MIB: u64 = 1 << 20;
const SLOTS: u16 = 5;
const DATA: usize = 4096;

fn image(bytes: u64) -> NamedTempFile {
    let file = NamedTempFile::new().unwrap();
    file.as_file().set_len(bytes).unwrap();
    file
}

/// An empty qcow2 image of 1 MiB: header, L1 table, refcount table, refcount block.
fn empty_qcow2() -> NamedTempFile {
    const CLUSTER: u64 = 1 << 16;
    let file = image(4 * CLUSTER);
    let put = |at, bytes: &[u8]| file.as_file().write_all_at(bytes, at).unwrap();
    put(0, b"QFI\xfb");
    put(4, &2u32.to_be_bytes());
    put(20, &16u32.to_be_bytes());
    put(24, &MIB.to_be_bytes());
    put(36, &1u32.to_be_bytes());
    put(40, &CLUSTER.to_be_bytes());
    put(48, &(2 * CLUSTER).to_be_bytes());
    put(56, &1u32.to_be_bytes());
    put(2 * CLUSTER, &(3 * CLUSTER).to_be_bytes());
    for cluster in 0..4 {
        put(3 * CLUSTER + 2 * cluster, &1u16.to_be_bytes());
    }
    file
}

fn block(path: &Path, format: DiskFormat, ro: bool, direct: bool, resizable: bool) -> Block {
    Block::new(
        "vol".into(),
        None,
        CacheType::Writeback,
        path.into(),
        format,
        ro,
        direct,
        SyncMode::Full,
        true,
        None,
        resizable,
    )
    .unwrap()
}

fn memory() -> GuestMemoryMmap {
    GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x20000)]).unwrap()
}

/// Other tests look for their own block worker thread, or close the gate that every worker
/// passes, so no two of them run at once.
fn lone_worker() -> impl Sized {
    #[cfg(target_os = "linux")]
    crate::virtio::ram_gate::test_lock()
}

/// An activated device and the driver's side of its queue.
struct Driver<'a, L> {
    mem: &'a GuestMemoryMmap,
    queue: VirtQueue<'a>,
    event: Arc<EventFd>,
    device: Arc<Mutex<Block>>,
    seen: u16,
    _lone: L,
}

fn driver(mem: &GuestMemoryMmap, block: Block) -> Driver<'_, impl Sized> {
    Driver::new(mem, block, lone_worker())
}

impl<'a, L> Driver<'a, L> {
    fn new(mem: &'a GuestMemoryMmap, mut block: Block, lone: L) -> Self {
        let queue = VirtQueue::new(GuestAddress(0), mem, 16);
        let event = Arc::new(EventFd::new(EFD_NONBLOCK).unwrap());
        let irq = InterruptTransport::new(DummyIrqChip::new().into(), "grow".into()).unwrap();
        block
            .activate(
                mem.clone(),
                irq,
                vec![DeviceQueue::new(queue.create_queue(), event.clone())],
            )
            .unwrap();
        Self {
            mem,
            queue,
            event,
            device: Arc::new(Mutex::new(block)),
            seen: 0,
            _lone: lone,
        }
    }

    fn data(slot: u16) -> GuestAddress {
        GuestAddress(0x8000 + 0x2000 * u64::from(slot))
    }

    /// Queues a request of one block without waiting for it.
    fn submit(&mut self, slot: u16, kind: u32, offset: u64) {
        let data = Self::data(slot);
        let header = GuestAddress(data.0 + 0x1000);
        let status = GuestAddress(header.0 + 0x100);
        let write_obj = |v: u32, at: u64| self.mem.write_obj(v, GuestAddress(at)).unwrap();
        write_obj(kind, header.0);
        write_obj(0, header.0 + 4);
        let range = kind == VIRTIO_BLK_T_DISCARD || kind == VIRTIO_BLK_T_WRITE_ZEROES;
        let sector = if range { 0 } else { offset / 512 };
        self.mem
            .write_obj(sector, GuestAddress(header.0 + 8))
            .unwrap();
        let mut len = DATA as u32;
        if range {
            self.mem.write_obj(offset / 512, data).unwrap();
            write_obj(DATA as u32 / 512, data.0 + 8);
            write_obj(0, data.0 + 12);
            len = 16;
        }
        self.mem.write_obj(0xffu8, status).unwrap();
        let d = 3 * slot;
        let (next, write) = (1, 2);
        let into = if kind == VIRTIO_BLK_T_IN { write } else { 0 };
        let table = &self.queue.dtable;
        table[usize::from(d)].set(header.0, 16, next, d + 1);
        table[usize::from(d) + 1].set(data.0, len, next | into, d + 2);
        table[usize::from(d) + 2].set(status.0, 1, write, 0);
        let idx = self.queue.avail.idx.get();
        self.queue.avail.ring[usize::from(idx % 16)].set(d);
        self.queue.avail.idx.set(idx.wrapping_add(1));
        self.event.write(1).unwrap();
    }

    /// Waits for `count` more completions.
    fn complete(&mut self, count: u16) {
        self.seen = self.seen.wrapping_add(count);
        let end = Instant::now() + Duration::from_secs(20);
        while self.queue.used.idx.get() != self.seen {
            assert!(Instant::now() < end, "requests did not complete");
            thread::yield_now();
        }
    }

    fn status(&self, slot: u16) -> u32 {
        let at = GuestAddress(Self::data(slot).0 + 0x1100);
        u32::from(self.mem.read_obj::<u8>(at).unwrap())
    }

    fn request(&mut self, kind: u32, offset: u64) -> u32 {
        self.submit(0, kind, offset);
        self.complete(1);
        self.status(0)
    }

    fn fill(&self, slot: u16, byte: u8) {
        self.mem
            .write_slice(&[byte; DATA], Self::data(slot))
            .unwrap();
    }

    fn holds(&self, slot: u16, byte: u8) -> bool {
        let mut data = [0; DATA];
        self.mem.read_slice(&mut data, Self::data(slot)).unwrap();
        data == [byte; DATA]
    }

    fn grow(&self, bytes: u64) -> io::Result<u64> {
        let resizer = self.device.lock().unwrap().resizer().unwrap();
        resizer.grow(&self.device, bytes)
    }

    fn capacity(&self) -> u64 {
        capacity(&self.device)
    }
}

impl<L> Drop for Driver<'_, L> {
    fn drop(&mut self) {
        self.device.lock().unwrap().reset();
    }
}

fn capacity(device: &Mutex<Block>) -> u64 {
    let mut sectors = [0; 8];
    device.lock().unwrap().read_config(0, &mut sectors);
    u64::from_le_bytes(sectors) * 512
}

#[test]
fn a_grown_device_ends_exactly_at_its_new_size() {
    for direct in [false, true] {
        // Not on a tmpfs, which may refuse direct I/O.
        let file = NamedTempFile::new_in(env!("CARGO_MANIFEST_DIR"))
            .or_else(|_| NamedTempFile::new())
            .unwrap();
        file.as_file().set_len(MIB).unwrap();
        let mem = memory();
        let mut driver = driver(
            &mem,
            block(file.path(), DiskFormat::Raw, false, direct, true),
        );
        driver.fill(0, 0x5a);
        assert_eq!(driver.request(VIRTIO_BLK_T_OUT, 0), VIRTIO_BLK_S_OK);
        assert_eq!(driver.request(VIRTIO_BLK_T_OUT, MIB), VIRTIO_BLK_S_IOERR);

        // A longer file alone changes nothing.
        file.as_file().set_len(3 * MIB).unwrap();
        assert_eq!(driver.request(VIRTIO_BLK_T_OUT, MIB), VIRTIO_BLK_S_IOERR);
        assert_eq!(driver.capacity(), MIB);

        assert_eq!(driver.grow(3 * MIB).unwrap(), 3 * MIB);
        assert_eq!(driver.capacity(), 3 * MIB);
        let last = 3 * MIB - DATA as u64;
        for kind in [
            VIRTIO_BLK_T_OUT,
            VIRTIO_BLK_T_IN,
            VIRTIO_BLK_T_WRITE_ZEROES,
            VIRTIO_BLK_T_DISCARD,
        ] {
            driver.fill(0, 0x5a);
            assert_eq!(driver.request(kind, last), VIRTIO_BLK_S_OK, "{kind}");
            for past in [last + 512, 3 * MIB] {
                // imago reads zeroes past the end instead of failing.
                let want = if kind == VIRTIO_BLK_T_IN {
                    VIRTIO_BLK_S_OK
                } else {
                    VIRTIO_BLK_S_IOERR
                };
                assert_eq!(driver.request(kind, past), want, "{kind}");
            }
        }
        driver.fill(0, 0);
        assert_eq!(driver.request(VIRTIO_BLK_T_IN, 0), VIRTIO_BLK_S_OK);
        assert!(driver.holds(0, 0x5a));
        assert_eq!(driver.request(VIRTIO_BLK_T_FLUSH, 0), VIRTIO_BLK_S_OK);
        assert_eq!(file.as_file().metadata().unwrap().len(), 3 * MIB);
    }
}

#[test]
fn a_refused_grow_changes_nothing() {
    let file = image(2 * MIB);
    let mem = memory();
    let mut driver = driver(
        &mem,
        block(file.path(), DiskFormat::Raw, false, false, true),
    );
    macro_rules! refused {
        ($bytes:expr) => {
            let e = driver.grow($bytes).unwrap_err();
            assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "{e}");
            assert_eq!(driver.capacity(), 2 * MIB);
        };
    }
    refused!(MIB);
    refused!(2 * MIB + 1);
    // The file has another length than expected: shorter, longer, for the present size too.
    refused!(3 * MIB);
    file.as_file().set_len(4 * MIB).unwrap();
    refused!(3 * MIB);
    refused!(2 * MIB);
    assert_eq!(
        driver.request(VIRTIO_BLK_T_OUT, 2 * MIB),
        VIRTIO_BLK_S_IOERR
    );
    assert_eq!(driver.grow(4 * MIB).unwrap(), 4 * MIB);
    assert_eq!(driver.request(VIRTIO_BLK_T_OUT, 2 * MIB), VIRTIO_BLK_S_OK);
}

#[test]
fn only_a_writable_raw_image_that_asked_for_it_can_grow() {
    let file = image(MIB);
    let new = |ro, resizable| block(file.path(), DiskFormat::Raw, ro, false, resizable);
    assert!(new(false, false).resizer().is_none());
    assert!(new(true, true).resizer().is_none());
    let qcow2 = empty_qcow2();
    let other = block(qcow2.path(), DiskFormat::Qcow2, false, false, true);
    assert_eq!(capacity(&Mutex::new(other)), MIB);
    let other = block(qcow2.path(), DiskFormat::Qcow2, false, false, true);
    assert!(other.resizer().is_none());

    // No driver uses it yet: nobody could be told.
    let device = Mutex::new(new(false, true));
    let resizer = device.lock().unwrap().resizer().unwrap();
    file.as_file().set_len(2 * MIB).unwrap();
    let e = resizer.grow(&device, 2 * MIB).unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::NotConnected);
    assert_eq!(capacity(&device), MIB);
}

#[test]
fn a_flush_in_flight_delays_a_grow_but_not_configuration_reads() {
    let file = image(MIB);
    let mem = memory();
    let driver = driver(
        &mem,
        block(file.path(), DiskFormat::Raw, false, false, true),
    );
    file.as_file().set_len(2 * MIB).unwrap();
    let resizer = driver.device.lock().unwrap().resizer().unwrap();
    // As a flush does until its fsync is done.
    let request = resizer.image.write().unwrap();
    let (done, wait) = mpsc::channel();
    let device = driver.device.clone();
    let growing = resizer.clone();
    let thread = thread::spawn(move || {
        done.send(growing.grow(&device, 2 * MIB).unwrap()).unwrap();
    });
    assert!(wait.recv_timeout(Duration::from_millis(100)).is_err());
    assert_eq!(driver.capacity(), MIB);
    drop(request);
    assert_eq!(wait.recv_timeout(Duration::from_secs(20)).unwrap(), 2 * MIB);
    thread.join().unwrap();
    assert_eq!(driver.capacity(), 2 * MIB);
}

#[test]
fn grows_from_several_threads_run_one_after_another() {
    let file = image(MIB);
    let mem = memory();
    let driver = driver(
        &mem,
        block(file.path(), DiskFormat::Raw, false, false, true),
    );
    file.as_file().set_len(2 * MIB).unwrap();
    let resizer = driver.device.lock().unwrap().resizer().unwrap();
    thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| assert_eq!(resizer.grow(&driver.device, 2 * MIB).unwrap(), 2 * MIB));
        }
    });
    assert_eq!(driver.capacity(), 2 * MIB);
}

#[test]
fn a_reset_during_a_grow_leaves_the_new_size_for_the_next_driver() {
    let file = image(MIB);
    let mem = memory();
    let driver = driver(
        &mem,
        block(file.path(), DiskFormat::Raw, false, false, true),
    );
    file.as_file().set_len(2 * MIB).unwrap();
    let resizer = driver.device.lock().unwrap().resizer().unwrap();
    let wait_until = |what: &dyn Fn() -> bool| {
        let end = Instant::now() + Duration::from_secs(20);
        while !what() && Instant::now() < end {
            thread::yield_now();
        }
    };
    let request = resizer.image.read().unwrap();
    thread::scope(|s| {
        let growing = s.spawn(|| resizer.grow(&driver.device, 2 * MIB));
        // No new reader gets in once the grow waits for the image.
        wait_until(&|| resizer.image.try_read().is_err());
        // The reset keeps the device lock until its worker has flushed the image, which waits
        // for the grow. The grow must not wait for the device lock meanwhile.
        let resetting = s.spawn(|| driver.device.lock().unwrap().reset());
        wait_until(&|| driver.device.try_lock().is_err());
        drop(request);
        assert!(resetting.join().unwrap());
        let e = growing.join().unwrap().unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::NotConnected);
    });
    assert_eq!(driver.capacity(), 2 * MIB);
}

#[test]
fn requests_of_every_kind_survive_grows_in_flight() {
    let file = image(8 * MIB);
    let mem = memory();
    let mut driver = driver(
        &mem,
        block(file.path(), DiskFormat::Raw, false, false, true),
    );
    let resizer = driver.device.lock().unwrap().resizer().unwrap();
    let device = driver.device.clone();
    let stop = Arc::new(AtomicBool::new(false));
    let grower = {
        let (file, stop) = (file.reopen().unwrap(), stop.clone());
        thread::spawn(move || {
            for mib in 9..=200 {
                file.set_len(mib * MIB).unwrap();
                assert_eq!(resizer.grow(&device, mib * MIB).unwrap(), mib * MIB);
                // Once more, which only tells the driver again.
                assert_eq!(resizer.grow(&device, mib * MIB).unwrap(), mib * MIB);
            }
            stop.store(true, Ordering::SeqCst);
        })
    };
    let kinds = [
        VIRTIO_BLK_T_OUT,
        VIRTIO_BLK_T_IN,
        VIRTIO_BLK_T_DISCARD,
        VIRTIO_BLK_T_WRITE_ZEROES,
        VIRTIO_BLK_T_FLUSH,
    ];
    let mut round = 0u64;
    while !stop.load(Ordering::SeqCst) || round < 8 {
        // The newest megabyte the driver knows of, and one block per kind in it.
        let base = driver.capacity() - MIB + (round % 32) * 5 * DATA as u64;
        for (slot, kind) in kinds.into_iter().enumerate() {
            driver.fill(slot as u16, round as u8 | 1);
            driver.submit(slot as u16, kind, base + slot as u64 * DATA as u64);
        }
        driver.complete(SLOTS);
        for slot in 0..SLOTS {
            assert_eq!(driver.status(slot), VIRTIO_BLK_S_OK, "round {round} {slot}");
        }
        // What was written before the next grow is there after it.
        assert_eq!(driver.request(VIRTIO_BLK_T_IN, base), VIRTIO_BLK_S_OK);
        assert!(driver.holds(0, round as u8 | 1), "round {round}");
        round += 1;
    }
    grower.join().unwrap();
    assert_eq!(driver.capacity(), 200 * MIB);
    assert_eq!(file.as_file().metadata().unwrap().len(), 200 * MIB);
}

#[test]
fn a_capacity_read_in_two_halves_shows_a_grow_in_between() {
    // One block below and above 2^32 sectors: every bit of the low half changes.
    let _lone = lone_worker();
    let edge = 512u64 << 32;
    let (old, new) = (edge - DATA as u64, edge + DATA as u64);
    let file = image(old);
    let device = Arc::new(Mutex::new(block(
        file.path(),
        DiskFormat::Raw,
        false,
        false,
        true,
    )));
    let mut bus = MmioTransport::new(memory(), DummyIrqChip::new().into(), device.clone()).unwrap();
    let mut status = 0;
    for bit in [
        device_status::ACKNOWLEDGE,
        device_status::DRIVER,
        device_status::FEATURES_OK,
        device_status::DRIVER_OK,
    ] {
        status |= bit;
        bus.write(0, 0x70, &status.to_le_bytes());
    }
    assert!(device.lock().unwrap().is_activated());
    let mut read = |offset| {
        let mut data = [0; 4];
        bus.read(0, offset, &mut data);
        u32::from_le_bytes(data)
    };
    let sectors = |low, high| (u64::from(high) << 32 | u64::from(low)) * 512;

    let before = read(0xfc);
    let low = read(0x100);
    file.as_file().set_len(new).unwrap();
    let resizer = device.lock().unwrap().resizer().unwrap();
    resizer.grow(&device, new).unwrap();
    let torn = sectors(low, read(0x104));
    assert!(torn != old && torn != new, "{torn:#x}");
    assert_ne!(read(0xfc), before);

    let before = read(0xfc);
    assert_eq!(sectors(read(0x100), read(0x104)), new);
    assert_eq!(read(0xfc), before);
    // The same size again is announced too.
    resizer.grow(&device, new).unwrap();
    assert_ne!(read(0xfc), before);
    device.lock().unwrap().reset();
}
