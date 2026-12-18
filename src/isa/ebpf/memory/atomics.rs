//! Direct CPU atomic transactions on private SMIR memory.

use super::{AtomicKind, EbpfMemFault, EbpfMemWidth};
use crate::smir::ir::memory::SmirMemory;
use crate::smir::ir::types::{AtomicOp, Endian, MemWidth, MemoryOrder};

pub(super) fn private_memory(
    memory: &mut dyn SmirMemory,
    addr: u64,
    width: EbpfMemWidth,
    endian: Endian,
    kind: AtomicKind,
    operand: u64,
    expected: u64,
) -> Result<u64, EbpfMemFault> {
    let fault = || EbpfMemFault {
        addr,
        size: width.bytes(),
        write: true,
    };
    let size = match width {
        EbpfMemWidth::B4 => MemWidth::B4,
        EbpfMemWidth::B8 => MemWidth::B8,
        _ => return Err(fault()),
    };
    let order = MemoryOrder::SeqCst;
    if kind == AtomicKind::Cmpxchg {
        return memory
            .compare_and_swap_endian(addr, expected, operand, size, order, order, endian)
            .map(|(old, _)| old)
            .map_err(|_| fault());
    }
    let op = match kind {
        AtomicKind::Add { .. } => AtomicOp::Add,
        AtomicKind::Or { .. } => AtomicOp::Or,
        AtomicKind::And { .. } => AtomicOp::And,
        AtomicKind::Xor { .. } => AtomicOp::Xor,
        AtomicKind::Xchg => AtomicOp::Swap,
        AtomicKind::Cmpxchg => return Err(fault()),
    };
    memory
        .atomic_rmw_endian(addr, op, operand, size, order, endian)
        .map_err(|_| fault())
}
