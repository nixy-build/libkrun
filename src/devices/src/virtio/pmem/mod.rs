// SPDX-License-Identifier: Apache-2.0
//! Virtio-pmem exposes only the GPA and length. KVM owns access to the medium;
//! the queue handler can address ordinary guest RAM only.

use std::io;
use std::os::fd::AsRawFd;
use std::sync::Arc;

use polly::event_manager::{EventManager, Subscriber};
use utils::epoll::{EpollEvent, EventSet};
use utils::eventfd::{EFD_NONBLOCK, EventFd};
use virtio_bindings::virtio_config::VIRTIO_F_VERSION_1;
use vm_memory::{
    Address, Bytes, GuestAddress, GuestMemoryBackend, GuestMemoryMmap, GuestMemoryRegion,
};

use super::queue::{VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE};
use super::{
    ActivateError, ActivateResult, DescriptorChain, DeviceQueue, DeviceState, InterruptTransport,
    Queue, QueueConfig, VirtioDevice,
};

const DEPTH: u16 = 128;
const QUEUES: [QueueConfig; 1] = [QueueConfig::new(DEPTH)];
const FLUSH: u32 = 0;
const EIO: u32 = 1;

pub struct Pmem {
    config: [u8; 16],
    acked: u64,
    activate_evt: EventFd,
    state: DeviceState,
    request: Option<DeviceQueue>,
    registered: Option<Arc<EventFd>>,
    warned: bool,
}

impl Pmem {
    pub fn new(start: u64, size: u64) -> io::Result<Self> {
        let mut config = [0; 16];
        config[..8].copy_from_slice(&start.to_le_bytes());
        config[8..].copy_from_slice(&size.to_le_bytes());
        Ok(Self {
            config,
            acked: 0,
            activate_evt: EventFd::new(EFD_NONBLOCK)?,
            state: DeviceState::Inactive,
            request: None,
            registered: None,
            warned: false,
        })
    }

    fn warn_once(&mut self) {
        if !self.warned {
            warn!("virtio-pmem: invalid queue or request");
            self.warned = true;
        }
    }

    fn kick(&mut self) {
        let (DeviceState::Activated(mem, _), Some(request)) = (&self.state, &mut self.request)
        else {
            return;
        };
        if request.event.read().is_err() {
            return;
        }
        let queue = &mut request.queue;
        // Snapshot the work, so a producer cannot monopolize the event loop.
        let count = queue.len(mem);
        if count > queue.actual_size() {
            self.warn_once();
            return;
        }
        let mut invalid = false;
        let mut used = false;
        for _ in 0..count {
            let Some(head) = queue.pop(mem) else {
                invalid = true;
                break;
            };
            let written = if respond(mem, &head) {
                4
            } else {
                invalid = true;
                0
            };
            if queue.add_used(mem, head.index, written).is_err() {
                invalid = true;
                break;
            }
            used = true;
        }
        if used {
            self.state.signal_used_queue();
        }
        if invalid {
            self.warn_once();
        }
    }
}

// A range must fit in one real RAM region. Checking just the last
// address misses holes and permits partial writes on cross-region I/O.
fn in_ram(mem: &GuestMemoryMmap, addr: GuestAddress, len: u64) -> bool {
    mem.find_region(addr).is_some_and(|region| {
        addr.checked_add(len - 1)
            .is_some_and(|end| end <= region.last_addr())
    })
}

fn valid_queue(queue: &Queue, mem: &GuestMemoryMmap) -> bool {
    let n = u64::from(queue.size);
    queue.ready
        && queue.size.is_power_of_two()
        && queue.size <= queue.max_size.min(DEPTH)
        && queue.desc_table.0.is_multiple_of(16)
        && queue.avail_ring.0.is_multiple_of(2)
        && queue.used_ring.0.is_multiple_of(4)
        && in_ram(mem, queue.desc_table, 16 * n)
        && in_ram(mem, queue.avail_ring, 6 + 2 * n)
        && in_ram(mem, queue.used_ring, 6 + 8 * n)
}

fn respond(mem: &GuestMemoryMmap, req: &DescriptorChain<'_>) -> bool {
    if req.flags != VIRTQ_DESC_F_NEXT || req.len != 4 || !in_ram(mem, req.addr, 4) {
        return false;
    }
    let Some(status) = req.next_descriptor() else {
        return false;
    };
    if status.flags != VIRTQ_DESC_F_WRITE
        || status.len != 4
        || !in_ram(mem, status.addr, 4)
        || status.addr.0.abs_diff(req.addr.0) < 4
    {
        return false;
    }
    let Ok(op) = mem.read_obj::<u32>(req.addr) else {
        return false;
    };
    // Immutable media have no dirty data to flush.
    let result = if u32::from_le(op) == FLUSH { 0 } else { EIO };
    mem.write_obj(result.to_le(), status.addr).is_ok()
}

impl VirtioDevice for Pmem {
    fn avail_features(&self) -> u64 {
        1u64 << VIRTIO_F_VERSION_1
    }
    fn acked_features(&self) -> u64 {
        self.acked
    }
    fn set_acked_features(&mut self, features: u64) {
        self.acked = features & self.avail_features();
    }
    fn device_type(&self) -> u32 {
        27
    }
    fn device_name(&self) -> &str {
        "pmem"
    }
    fn queue_config(&self) -> &[QueueConfig] {
        &QUEUES
    }
    fn config_len(&self) -> Option<u32> {
        Some(16)
    }
    fn read_config(&self, offset: u64, data: &mut [u8]) {
        data.fill(0);
        if let Ok(start) = usize::try_from(offset)
            && let Some(rest) = self.config.get(start..)
        {
            let n = data.len().min(rest.len());
            data[..n].copy_from_slice(&rest[..n]);
        }
    }
    fn write_config(&mut self, _offset: u64, _data: &[u8]) {}
    fn activate(
        &mut self,
        mem: GuestMemoryMmap,
        irq: InterruptTransport,
        mut queues: Vec<DeviceQueue>,
    ) -> ActivateResult {
        if queues.len() != 1 || self.is_activated() {
            return Err(ActivateError::BadActivate);
        }
        self.activate_evt
            .write(1)
            .map_err(|_| ActivateError::BadActivate)?;
        // The transport consumes the queues and expects activation to succeed.
        // Keep malformed guest rings inert until the next transport reset.
        if valid_queue(&queues[0].queue, &mem) {
            self.request = queues.pop();
        } else {
            self.warn_once();
        }
        self.state = DeviceState::Activated(mem, irq);
        Ok(())
    }
    fn is_activated(&self) -> bool {
        self.state.is_activated()
    }
    fn reset(&mut self) -> bool {
        if let Some(q) = self.request.take() {
            let _ = q.event.read();
        }
        self.state = DeviceState::Inactive;
        self.acked = 0;
        self.activate_evt.write(1).is_ok()
    }
}

impl Subscriber for Pmem {
    fn interest_list(&self) -> Vec<EpollEvent> {
        vec![EpollEvent::new(
            EventSet::IN,
            self.activate_evt.as_raw_fd() as u64,
        )]
    }

    fn process(&mut self, event: &EpollEvent, manager: &mut EventManager) {
        let activation = self.activate_evt.as_raw_fd();
        if event.fd() == activation {
            if self.activate_evt.read().is_err() {
                return;
            }
            // Keep the old fd alive until unregister, including a rapid reset
            // followed by reactivation with a replacement transport queue.
            if let Some(prev) = self.registered.take() {
                let _ = manager.unregister(prev.as_raw_fd());
            }
            if let Some(q) = &self.request {
                let fd = q.event.as_raw_fd();
                let interest = EpollEvent::new(EventSet::IN, fd as u64);
                if manager
                    .subscriber(activation)
                    .and_then(|s| manager.register(fd, interest, s))
                    .is_ok()
                {
                    self.registered = Some(q.event.clone());
                } else {
                    self.warn_once();
                }
            }
        } else if self
            .request
            .as_ref()
            .is_some_and(|q| q.event.as_raw_fd() == event.fd())
        {
            self.kick();
        }
    }
}

#[cfg(test)]
mod tests;
