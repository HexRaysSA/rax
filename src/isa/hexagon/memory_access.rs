//! Memory operand contracts shared by the CPU and lifter.

use super::decode::{AddrMode, DecodedInsn, MemWidth, PredCond};
use crate::devices::comet_timer::CometTimer;
use crate::error::MemoryAccessKind;

pub(super) const SERIAL_MMIO_BASE: u64 = 0xf000_0000;
pub(super) const DEBUG_MMIO_BASE: u64 = crate::devices::map::HEXAGON_DEBUG_MMIO_BASE;

/// ICINVA checks execute permission without loading the target bytes.
/// V69 PRM pp.129,326,358. HVM calls the user access denial 0x14.
pub(crate) fn icinva_fault(cause: u8) -> Option<u8> {
    match cause {
        0x60 | 0x61 => Some(0x62),
        0x11 | 0x12 | 0x14 => None,
        _ => Some(cause),
    }
}

/// Both external ports reserve eight bytes in the CPU address map.
/// Limit a RAM operation starting just below a port to its leading bytes.
pub(super) fn external_limit(at: u64) -> Option<usize> {
    for base in [SERIAL_MMIO_BASE, DEBUG_MMIO_BASE] {
        if at < base {
            return Some((base - at) as usize);
        }
        if at < base + 8 {
            return None;
        }
    }
    Some(usize::MAX)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Target {
    /// ICINVA translates the operand without a bus transaction.
    InstructionProbe,
    Ordinary,
    ScalarWord,
    /// Reservation-bearing LL or SC, after the reservation precheck.
    Exclusive,
    Vector,
    /// Scatter/gather region or the paired gather destination.
    Indexed,
}

impl Target {
    pub(crate) fn vector(self) -> bool {
        matches!(self, Self::Vector | Self::Indexed)
    }

    /// Hardware has a 36-bit bus. Its device aliases are independent
    /// of the virtual Comet timer aperture.
    pub(crate) fn hardware_extent(self, physical: u64, length: usize, cache: u8) -> Option<usize> {
        if !self.vector() {
            return Some(length);
        }
        if cache == 4 {
            return None;
        }
        Some(length.min(external_limit(physical)?))
    }

    /// Apply V69 HVX §3.4 after checking the translation's permissions.
    /// HVM Table 9-5 assigns Device Access to C=4 and uncached RAM to
    /// C=6. Physical ports remain devices through any virtual alias.
    /// For flat execution there is no HVM cache field or Comet timer.
    pub(crate) fn extent(self, logical: u32, length: usize, cache: Option<u8>) -> Option<usize> {
        let length = if cache.is_some() {
            CometTimer::limit(logical, length)
        } else {
            length
        };
        if !self.vector() {
            return Some(length);
        }
        if cache == Some(4) || (cache.is_some() && CometTimer::contains(logical)) {
            return None;
        }
        Some(length.min(external_limit(logical.into())?))
    }
}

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
