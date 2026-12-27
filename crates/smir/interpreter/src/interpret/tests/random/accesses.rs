//! Memory that records the accesses of a program.
//!
//! A read is observable: it can fault, reach a device or see the store of
//! another CPU. The contents of the memory after a run do not show whether the
//! optimizer kept every read, so the random programs also compare the accesses
//! themselves, with their order and sizes.

use rax_smir::ir::memory::{
    FlatMemory, MemoryError, PacketCommitError, PacketReservations, PacketWrite, SmirMemory,
};
use rax_smir::ir::types::{AtomicOp, FenceKind, GuestAddr, MemWidth, MemoryOrder};

/// One access that an operation asked for, completed or not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Access {
    Read(GuestAddr, usize),
    Write(GuestAddr, usize),
    /// An atomic access, which reads or writes or does both.
    Atomic(GuestAddr, MemWidth),
    ClearExclusive,
    Fence(FenceKind),
}

/// The first access in which a run of the optimized function differs from one
/// of the original.
pub(super) fn different_accesses(expected: &[Access], actual: &[Access]) -> Option<String> {
    let count = expected.len().max(actual.len());
    let position = (0..count).find(|&index| expected.get(index) != actual.get(index))?;
    Some(format!(
        "access {position} is {:x?} instead of {:x?}",
        actual.get(position),
        expected.get(position)
    ))
}

/// Flat memory that keeps a list of the accesses to it.
pub(super) struct RecordedMemory {
    pub(super) memory: FlatMemory,
    pub(super) accesses: Vec<Access>,
}

impl RecordedMemory {
    pub(super) fn new(memory: FlatMemory) -> Self {
        Self {
            memory,
            accesses: Vec::new(),
        }
    }
}

impl SmirMemory for RecordedMemory {
    fn hexagon_descriptor(
        &self,
        address: u32,
        bytes: &mut [u8],
    ) -> Option<Result<(), MemoryError>> {
        self.memory.hexagon_descriptor(address, bytes)
    }

    fn hexagon_instruction_bytes(
        &self,
        address: u64,
        bytes: &mut [u8],
    ) -> Option<Result<(), MemoryError>> {
        self.memory.hexagon_instruction_bytes(address, bytes)
    }

    fn packet_reservations(&mut self) -> Option<&mut PacketReservations> {
        self.memory.packet_reservations()
    }

    fn probe_write(&self, addr: GuestAddr, size: usize) -> Result<(), MemoryError> {
        self.memory.probe_write(addr, size)
    }

    fn write_packet(&mut self, writes: &[PacketWrite]) -> Result<(), PacketCommitError> {
        let accesses = writes
            .iter()
            .map(|write| Access::Write(write.addr, write.data.len()));
        self.accesses.extend(accesses);
        self.memory.write_packet(writes)
    }

    fn read(&mut self, addr: GuestAddr, buf: &mut [u8]) -> Result<(), MemoryError> {
        self.accesses.push(Access::Read(addr, buf.len()));
        self.memory.read(addr, buf)
    }

    fn write(&mut self, addr: GuestAddr, data: &[u8]) -> Result<(), MemoryError> {
        self.accesses.push(Access::Write(addr, data.len()));
        self.memory.write(addr, data)
    }

    fn atomic_load(
        &mut self,
        addr: GuestAddr,
        size: MemWidth,
        order: MemoryOrder,
    ) -> Result<u64, MemoryError> {
        self.accesses.push(Access::Atomic(addr, size));
        self.memory.atomic_load(addr, size, order)
    }

    fn atomic_store(
        &mut self,
        addr: GuestAddr,
        value: u64,
        size: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), MemoryError> {
        self.accesses.push(Access::Atomic(addr, size));
        self.memory.atomic_store(addr, value, size, order)
    }

    fn compare_and_swap(
        &mut self,
        addr: GuestAddr,
        expected: u64,
        new: u64,
        size: MemWidth,
        success_order: MemoryOrder,
        failure_order: MemoryOrder,
    ) -> Result<(u64, bool), MemoryError> {
        self.accesses.push(Access::Atomic(addr, size));
        self.memory
            .compare_and_swap(addr, expected, new, size, success_order, failure_order)
    }

    fn atomic_rmw(
        &mut self,
        addr: GuestAddr,
        op: AtomicOp,
        operand: u64,
        size: MemWidth,
        order: MemoryOrder,
    ) -> Result<u64, MemoryError> {
        self.accesses.push(Access::Atomic(addr, size));
        self.memory.atomic_rmw(addr, op, operand, size, order)
    }

    fn load_exclusive(&mut self, addr: GuestAddr, size: MemWidth) -> Result<u64, MemoryError> {
        self.accesses.push(Access::Atomic(addr, size));
        self.memory.load_exclusive(addr, size)
    }

    fn store_exclusive(
        &mut self,
        addr: GuestAddr,
        value: u64,
        size: MemWidth,
    ) -> Result<bool, MemoryError> {
        self.accesses.push(Access::Atomic(addr, size));
        self.memory.store_exclusive(addr, value, size)
    }

    fn clear_exclusive(&mut self) {
        self.accesses.push(Access::ClearExclusive);
        self.memory.clear_exclusive();
    }

    fn fence(&mut self, kind: FenceKind) {
        self.accesses.push(Access::Fence(kind));
        self.memory.fence(kind);
    }

    fn probe(&self, addr: GuestAddr, size: usize, write: bool) -> Result<(), MemoryError> {
        self.memory.probe(addr, size, write)
    }
}
