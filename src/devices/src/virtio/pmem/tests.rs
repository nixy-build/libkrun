use super::*;
use crate::virtio::device::{InterruptHandler, InterruptType};
use crate::virtio::queue::tests::VirtQueue;
use std::sync::{Arc, Mutex};

#[test]
fn partial_config_is_immutable_and_little_endian() {
    let mut dev = Pmem::new(0x180000000, 0x6200000).unwrap();
    assert_eq!(dev.device_type(), 27);
    assert_eq!(dev.avail_features(), 1 << 32);
    assert_eq!(dev.queue_config()[0].size, 128);
    assert_eq!(dev.config_len(), Some(16));
    dev.set_acked_features(u64::MAX);
    assert_eq!(dev.acked_features(), 1 << 32);
    dev.write_config(0, &[255; 16]);
    let mut data = [99; 6];
    dev.read_config(6, &mut data);
    assert_eq!(data, [0, 0, 0, 0, 32, 6]);
    dev.read_config(15, &mut data);
    assert_eq!(data, [0; 6]);
    dev.read_config(u64::MAX, &mut data);
    assert_eq!(data, [0; 6]);
    let mut config = [0; 16];
    dev.read_config(0, &mut config);
    assert_eq!(
        u64::from_le_bytes(config[..8].try_into().unwrap()),
        0x180000000
    );
}

struct Irq;
impl InterruptHandler for Irq {
    fn try_signal(&self, _kind: InterruptType) -> Result<(), crate::Error> {
        Ok(())
    }
}

fn ram() -> GuestMemoryMmap {
    GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 65536)]).unwrap()
}

fn setup(mem: &GuestMemoryMmap, q: &VirtQueue<'_>, evt: Arc<EventFd>) -> Pmem {
    let mut dev = Pmem::new(1 << 32, 1 << 21).unwrap();
    dev.activate(
        mem.clone(),
        InterruptTransport::from_handler(Arc::new(Irq)),
        vec![DeviceQueue::new(q.create_queue(), evt)],
    )
    .unwrap();
    dev
}

#[test]
fn flush_unsupported_and_reset_through_event_loop() {
    let mem = ram();
    let q = VirtQueue::new(GuestAddress(0), &mem, 128);
    let mut manager = EventManager::new().unwrap();
    let pm = Arc::new(Mutex::new(Pmem::new(1 << 32, 1 << 21).unwrap()));
    manager.add_subscriber(pm.clone()).unwrap();
    for op in [0u32, 42] {
        let kick = Arc::new(EventFd::new(EFD_NONBLOCK).unwrap());
        pm.lock()
            .unwrap()
            .activate(
                mem.clone(),
                InterruptTransport::from_handler(Arc::new(Irq)),
                vec![DeviceQueue::new(q.create_queue(), kick.clone())],
            )
            .unwrap();
        q.dtable[0].set(0x3000, 4, VIRTQ_DESC_F_NEXT, 1);
        q.dtable[1].set(0x4000, 4, VIRTQ_DESC_F_WRITE, 0);
        mem.write_obj(op.to_le(), GuestAddress(0x3000)).unwrap();
        mem.write_obj(u32::MAX, GuestAddress(0x4000)).unwrap();
        q.avail.ring[0].set(0);
        q.avail.idx.set(1);
        kick.write(1).unwrap();
        for _ in 0..4 {
            manager.run_with_timeout(50).unwrap();
            if q.used.idx.get() == 1 {
                break;
            }
        }
        assert_eq!(q.used.idx.get(), 1);
        assert_eq!(q.used.ring[0].get().len, 4);
        assert_eq!(
            mem.read_obj::<u32>(GuestAddress(0x4000)).unwrap(),
            u32::from(op != 0)
        );
        assert!(pm.lock().unwrap().reset());
        q.used.idx.set(0);
    }
}

#[test]
fn bad_chains_cannot_write_even_a_partial_status() {
    let mem = ram();
    let q = VirtQueue::new(GuestAddress(0), &mem, 128);
    let kick = Arc::new(EventFd::new(EFD_NONBLOCK).unwrap());
    let mut d = setup(&mem, &q, kick.clone());
    let r = 0x3000;
    let w = 0x4000;
    let next = VIRTQ_DESC_F_NEXT;
    let write = VIRTQ_DESC_F_WRITE;
    let invalid = [
        (r, 3, next, 1, w, 4, write),
        (r, 4, 0, 1, w, 4, write),
        (r, 4, next | write, 1, w, 4, write),
        (r, 4, next | 4, 1, w, 4, write),
        (r, 4, next, 1, w, 8, write),
        (r, 4, next, 1, w, 4, 0),
        (r, 4, next, 1, w, 4, write | next),
        (r, 4, next, 1, r + 1, 4, write),
        (65534, 4, next, 1, w, 4, write),
        (r, 4, next, 1, 65534, 4, write),
        (r, 4, next, 1, 1 << 32, 4, write),
        (1 << 32, 4, next, 1, w, 4, write),
        (r, 4, next, 1, u64::MAX, 4, write),
    ];
    mem.write_slice(&[7; 8], GuestAddress(w)).unwrap();
    mem.write_slice(&[9; 2], GuestAddress(65534)).unwrap();
    for (i, (a, l, flags, index, b, m, out)) in invalid.into_iter().enumerate() {
        q.dtable[0].set(a, l, flags, index);
        q.dtable[1].set(b, m, out, 0);
        q.avail.ring[i].set(0);
        q.avail.idx.set(i as u16 + 1);
        kick.write(1).unwrap();
        d.kick();
        assert_eq!(q.used.idx.get(), i as u16 + 1);
        assert_eq!(q.used.ring[i].get().len, 0);
        assert_eq!(
            mem.read_obj::<u64>(GuestAddress(w)).unwrap(),
            u64::from_le_bytes([7; 8])
        );
        assert_eq!(mem.read_obj::<u16>(GuestAddress(65534)).unwrap(), 0x909);
    }
    q.dtable[0].set(r, 4, next, 128);
    q.avail.idx.set(invalid.len() as u16 + 1);
    kick.write(1).unwrap();
    d.kick();
    assert_eq!(q.used.idx.get(), invalid.len() as u16);
    q.avail.idx.set(300);
    kick.write(1).unwrap();
    d.kick();
    assert_eq!(q.used.idx.get(), invalid.len() as u16);
    assert!(d.warned);
}

#[test]
fn ring_spanning_a_hole_or_device_window_is_invalid() {
    let mem = GuestMemoryMmap::from_ranges(&[
        (GuestAddress(0), 65536),
        (GuestAddress(65536 + 4096), 4096),
    ])
    .unwrap();
    let table = VirtQueue::new(GuestAddress(0), &mem, 128);
    let mut queue = table.create_queue();
    assert!(valid_queue(&queue, &mem));
    queue.used_ring = GuestAddress(65536 + 4096 - 512);
    assert!(!valid_queue(&queue, &mem));
    queue.used_ring = GuestAddress(1 << 32);
    assert!(!valid_queue(&queue, &mem));
    queue.used_ring = GuestAddress(u64::MAX - 3);
    assert!(!valid_queue(&queue, &mem));
}

#[test]
fn mmio_bad_rings_stay_inert_and_reset_allows_an_exact_fit() {
    use crate::bus::BusDevice;
    use crate::legacy::DummyIrqChip;
    use crate::virtio::device_status::{ACKNOWLEDGE, DRIVER, DRIVER_OK, FEATURES_OK, INIT};
    use crate::virtio::mmio::MmioTransport;

    let mem = ram();
    let pmem = Arc::new(Mutex::new(Pmem::new(1 << 32, 1 << 21).unwrap()));
    let mut transport = MmioTransport::new(mem, DummyIrqChip::new().into(), pmem.clone()).unwrap();
    let mut configure = |size, ready, desc, avail, used| {
        let mut write = |reg, value: u32| transport.write(0, reg, &value.to_le_bytes());
        write(0x70, INIT);
        write(0x70, ACKNOWLEDGE);
        write(0x70, ACKNOWLEDGE | DRIVER);
        write(0x70, ACKNOWLEDGE | DRIVER | FEATURES_OK);
        write(0x38, size);
        write(0x80, desc);
        write(0x90, avail);
        write(0xa0, used);
        write(0x44, ready);
        write(0x70, ACKNOWLEDGE | DRIVER | FEATURES_OK | DRIVER_OK);
        write(0x50, 0);
    };
    // Place the descriptor table flush with the end of the last RAM page.
    let last = 65536 - 16 * 128;
    for (size, ready, desc, avail, used) in [
        (0, 1, last, 0, 4096),
        (3, 1, last, 0, 4096),
        (256, 1, 0, 8192, 16384),
        (128, 0, last, 0, 4096),
        (128, 1, last + 16, 0, 4096),
        (128, 1, last - 1, 0, 4096),
        (128, 1, last, 1, 4096),
        (128, 1, last, 0, 4098),
        (128, 1, last, 0, 65536),
    ] {
        configure(size, ready, desc, avail, used);
        let device = pmem.lock().unwrap();
        assert!(device.is_activated() && device.warned && device.request.is_none());
    }

    configure(128, 1, last, 0, 4096);
    let device = pmem.lock().unwrap();
    assert!(device.is_activated() && device.request.is_some());
}
