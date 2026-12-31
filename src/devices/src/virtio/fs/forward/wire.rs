//! Wire v1: one little-endian header and one FUSE message in each packet.

use super::super::fuse::{BatchForgetIn, ForgetIn, ForgetOne, InHeader, Opcode, OutHeader};

const VERSION: u16 = 1;
pub(super) const HEADER_LEN: usize = 24;
/// The largest negotiated read or write and room for its FUSE headers.
pub(super) const MAX_MESSAGE: usize = (128 << 10) + 4096;
pub(super) const MAX_PACKET: usize = HEADER_LEN + MAX_MESSAGE;
pub(super) const OUT_HEADER_LEN: usize = size_of::<OutHeader>();
const IN_HEADER_LEN: usize = size_of::<InHeader>();
/// The kernel's own bound on the error number of a reply.
const MAX_ERRNO: i32 = 4095;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Header {
    pub generation: u64,
    pub request_id: u64,
    pub queue: u16,
    pub reply_cap: u32,
}

impl Header {
    pub fn encode(&self) -> [u8; HEADER_LEN] {
        let mut out = [0; HEADER_LEN];
        out[0..8].copy_from_slice(&self.generation.to_le_bytes());
        out[8..16].copy_from_slice(&self.request_id.to_le_bytes());
        out[16..18].copy_from_slice(&self.queue.to_le_bytes());
        out[18..20].copy_from_slice(&VERSION.to_le_bytes());
        out[20..24].copy_from_slice(&self.reply_cap.to_le_bytes());
        out
    }

    /// Splits a packet into its header and message. `None` if it is too short or not version 1.
    pub fn decode(packet: &[u8]) -> Option<(Self, &[u8])> {
        let (header, message) = packet.split_at_checked(HEADER_LEN)?;
        if u16_at(header, 18) != VERSION {
            return None;
        }
        let header = Self {
            generation: u64_at(header, 0),
            request_id: u64_at(header, 8),
            queue: u16_at(header, 16),
            reply_cap: u32_at(header, 20),
        };
        Some((header, message))
    }
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap())
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Request {
    Normal {
        unique: u64,
    },
    /// FORGET and BATCH_FORGET, which have no reply.
    Forget,
}

/// The ID that an answer to the request must carry, however malformed the rest is.
pub(super) fn request_unique(message: &[u8]) -> Option<u64> {
    (message.len() >= IN_HEADER_LEN).then(|| u64_at(message, 8))
}

/// Classifies a request by its opcode. `None` if it is malformed or has no place on a request queue.
pub(super) fn parse_request(message: &[u8]) -> Option<Request> {
    if message.len() < IN_HEADER_LEN || u32_at(message, 0) as usize != message.len() {
        return None;
    }
    const FORGET: u32 = Opcode::Forget as u32;
    const BATCH_FORGET: u32 = Opcode::BatchForget as u32;
    const INTERRUPT: u32 = Opcode::Interrupt as u32;
    const NOTIFY_REPLY: u32 = Opcode::NotifyReply as u32;
    match u32_at(message, 4) {
        FORGET => {
            (message.len() == IN_HEADER_LEN + size_of::<ForgetIn>()).then_some(Request::Forget)
        }
        BATCH_FORGET => {
            const RECORDS: usize = IN_HEADER_LEN + size_of::<BatchForgetIn>();
            let records = message.len().checked_sub(RECORDS)?;
            let count = u32_at(message, IN_HEADER_LEN) as usize;
            (count.checked_mul(size_of::<ForgetOne>()) == Some(records)).then_some(Request::Forget)
        }
        // The virtio-fs driver never sends these, and waiting for an answer would leak a reply slot.
        INTERRUPT | NOTIFY_REPLY => None,
        _ => Some(Request::Normal {
            unique: u64_at(message, 8),
        }),
    }
}

pub(super) fn valid_reply(message: &[u8], unique: u64, reply_cap: u32) -> bool {
    if message.len() < OUT_HEADER_LEN || message.len() > reply_cap as usize {
        return false;
    }
    let error = u32_at(message, 4) as i32;
    u32_at(message, 0) as usize == message.len()
        && u64_at(message, 8) == unique
        && (error == 0 || ((-MAX_ERRNO..0).contains(&error) && message.len() == OUT_HEADER_LEN))
}
