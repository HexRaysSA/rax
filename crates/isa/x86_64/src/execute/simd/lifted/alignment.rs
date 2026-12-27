//! Memory operands whose alignment the processor checks.
//!
//! #AC depends on the size of the complete operand, but an operand with an
//! opmask is lifted to one access for each element. This module puts the
//! accesses together again. It runs only while alignment checks are enabled.

use crate::cpu::InsnContext;
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{Address, DispSize};

/// The operand that contains an access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Operand {
    /// Bytes of the operand.
    pub(super) bytes: usize,
    /// Distance of the access from the start of the operand.
    pub(super) offset: i64,
}

impl Operand {
    /// A vector, whose alignment the processor does not check.
    pub(super) const VECTOR: Self = Self {
        bytes: 16,
        offset: 0,
    };
}

/// Whether the instruction in `ctx` expands a vector from memory or compresses
/// one to it. Its elements have computed addresses, but are one operand, like
/// the elements that an opmask selects.
pub(super) fn is_compressed_vector(ctx: &InsnContext) -> bool {
    let opcode = ctx.bytes[ctx.cursor - 1];
    matches!(opcode, 0x62 | 0x63 | 0x88..=0x8B) && ctx.evex.is_some_and(|evex| evex.mm == 2)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    Load,
    Store,
}

/// Address and size of an access.
fn access(kind: &OpKind) -> Option<(&Address, usize, Direction)> {
    let (address, bytes, direction) = match kind {
        OpKind::Load { addr, width, .. } | OpKind::PredLoad { addr, width, .. } => {
            (addr, width.bytes(), Direction::Load)
        }
        OpKind::Store { addr, width, .. } | OpKind::PredStore { addr, width, .. } => {
            (addr, width.bytes(), Direction::Store)
        }
        OpKind::VLoad { addr, width, .. } | OpKind::PredVLoad { addr, width, .. } => {
            (addr, width.bytes(), Direction::Load)
        }
        OpKind::VStore { addr, width, .. } => (addr, width.bytes(), Direction::Store),
        _ => return None,
    };
    Some((address, bytes as usize, direction))
}

/// Remove the displacement from `address` and return it.
fn take_displacement(address: &mut Address) -> i64 {
    match address {
        Address::X86Addr16(inner) | Address::X86Addr32(inner) => take_displacement(inner),
        Address::BaseOffset {
            offset, disp_size, ..
        }
        | Address::PcRel {
            offset, disp_size, ..
        } => {
            *disp_size = DispSize::Auto;
            std::mem::take(offset)
        }
        Address::BaseIndexScale {
            disp, disp_size, ..
        } => {
            *disp_size = DispSize::Auto;
            i64::from(std::mem::take(disp))
        }
        Address::SegmentRel { disp, .. } => std::mem::take(disp),
        Address::Absolute(address) => std::mem::take(address) as i64,
        Address::Direct(base) => {
            *address = Address::base_off(*base, 0);
            0
        }
        Address::GpRel { .. } => 0,
    }
}

fn split(address: &Address) -> (Address, i64) {
    let mut base = address.clone();
    let displacement = take_displacement(&mut base);
    (base, displacement)
}

/// The operand of the instruction `ops` that the operation `kind` accesses.
/// Accesses of one operand differ only in their displacement. Those of gathers
/// and scatters have different index registers, so each element is an operand.
pub(super) fn operand(ops: &[SmirOp], kind: &OpKind) -> Option<Operand> {
    let (address, _, direction) = access(kind)?;
    let (base, displacement) = split(address);
    let mut start = displacement;
    let mut end = displacement;
    for (address, width, other_direction) in ops.iter().filter_map(|op| access(&op.kind)) {
        let (other_base, other_displacement) = split(address);
        if other_direction == direction && other_base == base {
            // Every lane of a broadcast reads the same element.
            start = start.min(other_displacement);
            end = end.max(other_displacement + width as i64);
        }
    }
    Some(Operand {
        bytes: (end - start) as usize,
        offset: displacement - start,
    })
}

#[cfg(test)]
mod tests {
    use super::{Operand, operand};
    use rax_smir::ir::ops::{OpKind, SmirOp};
    use rax_smir::ir::types::{Address, MemWidth, OpId, SignExtend, VReg, VirtualId};

    fn virtual_register(index: u32) -> VReg {
        VReg::Virtual(VirtualId(index))
    }

    fn load(address: Address) -> SmirOp {
        let kind = OpKind::Load {
            dst: virtual_register(9),
            addr: address,
            width: MemWidth::B4,
            sign: SignExtend::Zero,
        };
        SmirOp::new(OpId(0), 0x1000, kind)
    }

    #[test]
    fn lanes_with_one_base_are_one_operand() {
        let base = virtual_register(1);
        let ops = [
            load(Address::Direct(base)),
            load(Address::base_off(base, 4)),
        ];
        let operands = [0, 1].map(|index| operand(&ops, &ops[index].kind));
        let expected = [0, 4].map(|offset| Some(Operand { bytes: 8, offset }));
        assert_eq!(operands, expected);
    }

    #[test]
    fn a_broadcast_is_one_element() {
        let base = virtual_register(1);
        let ops = [(); 4].map(|()| load(Address::base_off(base, 8)));
        let expected = Operand {
            bytes: 4,
            offset: 0,
        };
        assert_eq!(operand(&ops, &ops[3].kind), Some(expected));
    }

    #[test]
    fn elements_with_their_own_index_are_operands() {
        let base = virtual_register(1);
        let ops = [2, 3].map(|index| {
            let index = virtual_register(index);
            load(Address::sib(Some(base), index, 4, 0x10))
        });
        for op in &ops {
            let expected = Operand {
                bytes: 4,
                offset: 0,
            };
            assert_eq!(operand(&ops, &op.kind), Some(expected));
        }
    }
}
