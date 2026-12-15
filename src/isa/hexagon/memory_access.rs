//! Memory operand contracts shared by the CPU and lifter.

use super::decode::{AddrMode, DecodedInsn, MemWidth, PredCond};
use crate::error::MemoryAccessKind;

#[derive(Clone, Copy)]
pub(crate) struct ScalarMemoryAccess {
    pub address: AddrMode,
    pub width: MemWidth,
    pub access: MemoryAccessKind,
    pub predicate: Option<PredCond>,
}

pub(crate) fn width_bytes(width: MemWidth) -> u32 {
    match width {
        MemWidth::Byte => 1,
        MemWidth::Half => 2,
        MemWidth::Word => 4,
        MemWidth::Double => 8,
    }
}

/// Explicit address updates are writes even when their increment is zero.
pub(crate) fn address_result(addr: AddrMode) -> Option<u8> {
    match addr {
        AddrMode::PostIncImm { base, .. }
        | AddrMode::PostIncReg { base, .. }
        | AddrMode::PostIncBrev { base, .. }
        | AddrMode::PostIncCircImm { base, .. }
        | AddrMode::PostIncCircReg { base, .. }
        | AddrMode::AbsSet { areg: base, .. } => Some(base),
        _ => None,
    }
}

/// V69 §§3.3.5, 6.1.5 and Table 8-15. An enabled instruction can
/// itself perform two writes to one register. A union of destination
/// bits would lose this conflict before the packet-level check.
pub(crate) fn duplicate_write(insn: &DecodedInsn) -> Option<u8> {
    use DecodedInsn::*;
    let (dst, pair, addr) = match *insn {
        Load {
            dst, width, addr, ..
        } => (dst, width == MemWidth::Double, addr),
        LoadAlign { dst_pair, addr, .. } => (dst_pair, true, addr),
        LoadUnpack {
            dst, count, addr, ..
        } => (dst, count == 4, addr),
        _ => return super::decode::frames::duplicate_frame_write(insn),
    };
    let base = address_result(addr)?;
    (if pair {
        dst / 2 == base / 2
    } else {
        dst == base
    })
    .then_some(base)
}

pub(crate) fn scalar_memory_access(insn: &DecodedInsn) -> Option<ScalarMemoryAccess> {
    use MemoryAccessKind::{Read, Write};
    let (address, width, access, predicate) = match insn {
        DecodedInsn::Load {
            addr, width, pred, ..
        }
        | DecodedInsn::LoadAlign {
            addr, width, pred, ..
        } => (*addr, *width, Read, *pred),
        DecodedInsn::LoadUnpack {
            addr, count, pred, ..
        } => {
            let width = match count {
                2 => MemWidth::Half,
                4 => MemWidth::Word,
                _ => return None,
            };
            (*addr, width, Read, *pred)
        }
        DecodedInsn::Store {
            addr, width, pred, ..
        }
        | DecodedInsn::StoreImm {
            addr, width, pred, ..
        }
        | DecodedInsn::StoreNew {
            addr, width, pred, ..
        } => (*addr, *width, Write, *pred),
        DecodedInsn::LoadLocked { base, width, .. } => (
            AddrMode::Offset {
                base: *base,
                offset: 0,
            },
            *width,
            Read,
            None,
        ),
        DecodedInsn::StoreCond {
            base,
            width,
            success_pred: None,
            ..
        } => (
            AddrMode::Offset {
                base: *base,
                offset: 0,
            },
            *width,
            Write,
            None,
        ),
        DecodedInsn::MemOp {
            base,
            offset,
            width,
            ..
        } => (
            AddrMode::Offset {
                base: *base,
                offset: *offset,
            },
            *width,
            Write,
            None,
        ),
        DecodedInsn::AllocFrame { base, .. } => (
            AddrMode::Offset {
                base: *base,
                offset: -8,
            },
            MemWidth::Double,
            Write,
            None,
        ),
        DecodedInsn::DeallocFrame { base, .. } => (
            AddrMode::Offset {
                base: *base,
                offset: 0,
            },
            MemWidth::Double,
            Read,
            None,
        ),
        DecodedInsn::DeallocReturn { base, pred, .. } => (
            AddrMode::Offset {
                base: *base,
                offset: 0,
            },
            MemWidth::Double,
            Read,
            *pred,
        ),
        _ => return None,
    };
    Some(ScalarMemoryAccess {
        address,
        width,
        access,
        predicate,
    })
}

/// After the full-line permission check, coalesce only enabled bytes.
/// Disabled bytes cause no read, write or reservation invalidation.
pub(crate) fn vector_store_runs(mask: u128) -> impl Iterator<Item = std::ops::Range<usize>> {
    let mut remaining = mask;
    std::iter::from_fn(move || {
        if remaining == 0 {
            return None;
        }
        let start = remaining.trailing_zeros();
        let end = start + (remaining >> start).trailing_ones();
        remaining &= u128::MAX.checked_shl(end).unwrap_or(0);
        Some(start as usize..end as usize)
    })
}
