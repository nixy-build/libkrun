//! A virtio-fs device that does no filesystem work itself. It copies each FUSE request into a packet
//! on a connected `SOCK_SEQPACKET` socket and each reply back into guest memory. The peer owns INIT
//! negotiation, identities and every filesystem operation. It gets no guest memory, address or
//! descriptor, and its replies are as untrusted as the guest's requests.
//!
//! Any protocol violation or loss of the peer is final: the device closes the socket, fails the
//! waiting requests with `EIO` and does the same to all later ones.

mod channel;
#[cfg(test)]
mod tests;
mod wire;
mod worker;

use std::cmp;
use std::io::{self, ErrorKind};
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use utils::eventfd::{EFD_NONBLOCK, EventFd};
use virtio_bindings::{virtio_config::VIRTIO_F_VERSION_1, virtio_ring::VIRTIO_RING_F_EVENT_IDX};
use vm_memory::GuestMemoryMmap;

use self::channel::Channel;
use self::worker::{RequestQueue, Stop, Worker};
use super::defs::{QUEUE_SIZE, REQ_INDEX, uapi};
use crate::virtio::queue_checks::valid_queue;
use crate::virtio::{
    ActivateError, ActivateResult, DeviceQueue, DeviceState, InterruptTransport, QueueConfig,
    VirtioDevice,
};

const TAG_LEN: usize = 36;
const CONFIG_LEN: usize = TAG_LEN + size_of::<u32>();

struct Running {
    worker: JoinHandle<Channel>,
    stop: Arc<Stop>,
}

pub struct ForwardedFs {
    acked_features: u64,
    config: [u8; CONFIG_LEN],
    queue_configs: Vec<QueueConfig>,
    device_state: DeviceState,
    /// `None` while the worker has it.
    channel: Option<Channel>,
    running: Option<Running>,
}

impl ForwardedFs {
    /// Takes ownership of `socket`, a connected `AF_UNIX`, `SOCK_SEQPACKET` socket whose send buffer
    /// was already made large enough. Every packet carries `generation`.
    pub fn new(tag: &str, socket: OwnedFd, generation: u64) -> io::Result<Self> {
        if tag.is_empty() || tag.len() > TAG_LEN || tag.contains('\0') {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "the tag must have 1 to 36 bytes and no NUL",
            ));
        }
        let mut config = [0; CONFIG_LEN];
        config[..tag.len()].copy_from_slice(tag.as_bytes());
        config[TAG_LEN..].copy_from_slice(&(REQ_INDEX as u32).to_le_bytes());
        Ok(Self {
            acked_features: 0,
            config,
            queue_configs: vec![QueueConfig::new(QUEUE_SIZE); REQ_INDEX + 1],
            device_state: DeviceState::Inactive,
            channel: Some(Channel::new(socket, generation)?),
            running: None,
        })
    }
}

impl VirtioDevice for ForwardedFs {
    fn avail_features(&self) -> u64 {
        (1 << VIRTIO_F_VERSION_1) | (1 << VIRTIO_RING_F_EVENT_IDX)
    }

    fn acked_features(&self) -> u64 {
        self.acked_features
    }

    fn set_acked_features(&mut self, acked_features: u64) {
        self.acked_features = acked_features;
    }

    fn device_type(&self) -> u32 {
        uapi::VIRTIO_ID_FS
    }

    fn device_name(&self) -> &str {
        "fs"
    }

    fn queue_config(&self) -> &[QueueConfig] {
        &self.queue_configs
    }

    fn config_len(&self) -> Option<u32> {
        Some(CONFIG_LEN as u32)
    }

    fn read_config(&self, offset: u64, data: &mut [u8]) {
        let Some(config) = usize::try_from(offset)
            .ok()
            .and_then(|offset| self.config.get(offset..))
        else {
            error!("Failed to read config space");
            return;
        };
        let len = cmp::min(config.len(), data.len());
        data[..len].copy_from_slice(&config[..len]);
    }

    fn write_config(&mut self, offset: u64, data: &[u8]) {
        warn!(
            "fs: guest driver attempted to write device config (offset={offset:x}, len={:x})",
            data.len()
        );
    }

    fn activate(
        &mut self,
        mem: GuestMemoryMmap,
        interrupt: InterruptTransport,
        queues: Vec<DeviceQueue>,
    ) -> ActivateResult {
        let stop = Arc::new(Stop {
            requested: AtomicBool::new(false),
            event: EventFd::new(EFD_NONBLOCK).map_err(ActivateError::EpollCtl)?,
        });
        // The transport panics on an error, and the guest chooses the queues. So a device that
        // cannot serve them does nothing until the next reset.
        if !queues
            .iter()
            .all(|q| valid_queue(&q.queue, &mem, QUEUE_SIZE))
        {
            error!("virtio-fs: the driver set up an invalid queue");
        } else if let Some(channel) = self.channel.take() {
            let queues = queues
                .into_iter()
                .map(|q| RequestQueue::new(q.queue, q.event))
                .collect();
            let worker = Worker::new(
                queues,
                interrupt.clone(),
                mem.clone(),
                channel,
                Arc::clone(&stop),
            );
            self.running = Some(Running {
                worker: worker.run(),
                stop,
            });
        } else {
            error!("virtio-fs: the channel was lost with an earlier worker");
        }
        self.device_state = DeviceState::Activated(mem, interrupt);
        Ok(())
    }

    fn is_activated(&self) -> bool {
        self.device_state.is_activated()
    }

    fn reset(&mut self) -> bool {
        if let Some(Running { worker, stop }) = self.running.take() {
            stop.requested.store(true, Ordering::Release);
            let _ = stop.event.write(1);
            match worker.join() {
                Ok(channel) => self.channel = Some(channel),
                Err(e) => error!("error waiting for worker thread: {e:?}"),
            }
        }
        self.acked_features = 0;
        self.device_state = DeviceState::Inactive;
        true
    }
}
