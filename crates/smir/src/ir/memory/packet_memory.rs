//! Backend contract for publishing an already validated packet write set.

use super::{FlatMemory, MemoryError, SmirMemory};
use crate::ir::types::GuestAddr;

#[derive(Clone, Debug)]
pub struct PacketWrite {
    pub addr: GuestAddr,
    pub data: Vec<u8>,
}

#[derive(Debug)]
pub enum PacketCommitError {
    Unsupported,
    Memory(MemoryError),
}

impl From<MemoryError> for PacketCommitError {
    fn from(error: MemoryError) -> Self {
        Self::Memory(error)
    }
}

impl FlatMemory {
    pub(super) fn publish_packet(
        &mut self,
        writes: &[PacketWrite],
    ) -> Result<(), PacketCommitError> {
        // Validate every destination before the first publication. The backing
        // Vec and its base are stable throughout this exclusive borrow.
        for write in writes {
            let start = self.offset(write.addr)?;
            self.end(start, write.addr, write.data.len())?;
        }
        for write in writes {
            // These bounds were validated against the same immutable allocation.
            self.write(write.addr, &write.data)
                .expect("validated flat packet write");
        }
        Ok(())
    }
}

/// A live, copyable witness to a single LL. Its address can be reserved
/// again after invalidation, so comparing bytes or addresses is insufficient.
#[derive(Clone, Debug)]
pub struct PacketReservation(std::sync::Arc<ReservationRange>);

#[derive(Debug)]
struct ReservationRange {
    addr: GuestAddr,
    size: usize,
}

/// Outstanding LL operations for one exclusively borrowed packet backend.
/// A packet snapshot retains the old witness during speculative execution.
/// Dropped contexts leave only weak entries, pruned on the next LL or write.
#[derive(Default)]
pub struct PacketReservations {
    active: Vec<std::sync::Weak<ReservationRange>>,
}

impl PacketReservations {
    pub fn reserve(&mut self, addr: GuestAddr, size: usize) -> PacketReservation {
        self.active.retain(|entry| entry.strong_count() != 0);
        let reservation = std::sync::Arc::new(ReservationRange { addr, size });
        self.active.push(std::sync::Arc::downgrade(&reservation));
        PacketReservation(reservation)
    }

    /// Whether a live reservation has to observe writes.
    pub fn is_active(&self) -> bool {
        self.active.iter().any(|entry| entry.strong_count() != 0)
    }

    pub fn holds(&self, witness: &PacketReservation, addr: GuestAddr, size: usize) -> bool {
        witness.0.addr == addr
            && witness.0.size == size
            && self
                .active
                .iter()
                .any(|entry| std::ptr::eq(entry.as_ptr(), std::sync::Arc::as_ptr(&witness.0)))
    }

    /// Call for every committed write, including initialization and identical
    /// data. Half-open intervals are widened to allow an end at 2^64.
    pub fn invalidate(&mut self, addr: GuestAddr, size: usize) {
        if size == 0 {
            return;
        }
        let start = u128::from(addr);
        let end = start + size as u128;
        self.active.retain(|entry| {
            entry.upgrade().is_some_and(|range| {
                let other = u128::from(range.addr);
                end <= other || other + range.size as u128 <= start
            })
        });
    }
}
