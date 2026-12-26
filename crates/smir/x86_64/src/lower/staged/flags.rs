//! Flag representations of a staged block.
//!
//! The frame keeps the status flags as `LAHF` and `SETO AL` leave them in AX:
//! SF, ZF, AF, PF and CF in bits 15, 14, 12, 10 and 8, and OF in bit 0.
//! `ReadFlags` and `WriteFlags` use the RFLAGS format instead. An RFLAGS value
//! also contains DF and AC, which a staged block never changes and whose host
//! or state-file copies it does not read. [`check_flag_images`] therefore
//! accepts a block only if it writes back the DF and AC bits that it read and
//! uses them for nothing else.

use super::frame::unsupported;
use crate::LowerError;
use rax_smir::ir::flags::FlagSet;
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{OpWidth, SignExtend, SrcOperand, VReg, VirtualId};
use std::collections::HashMap;

/// DF and AC in RFLAGS.
const CONTROL_FLAGS: u64 = 1 << 10 | 1 << 18;

/// Convert EAX from the frame layout to RFLAGS format. DF and AC read as zero.
/// Changes ECX and the host flags.
pub(super) const LAYOUT_TO_IMAGE: [u8; 14] = [
    0x0F, 0xB6, 0xCC, // movzx ecx, ah
    0x83, 0xE0, 0x01, // and eax, 1
    0xC1, 0xE0, 0x0B, // shl eax, 11
    0x09, 0xC8, // or eax, ecx
    0x83, 0xC8, 0x02, // or eax, 2 (the fixed one bit)
];

/// Convert EAX from RFLAGS format to the frame layout. Changes ECX and the
/// host flags.
pub(super) const IMAGE_TO_LAYOUT: [u8; 18] = [
    0x89, 0xC1, // mov ecx, eax
    0xC1, 0xE0, 0x08, // shl eax, 8
    0x25, 0x00, 0xD5, 0x00, 0x00, // and eax, 0xD500
    0xC1, 0xE9, 0x0B, // shr ecx, 11
    0x83, 0xE1, 0x01, // and ecx, 1
    0x09, 0xC8, // or eax, ecx
];

/// Bits of `flags` in the frame layout.
pub(super) fn layout_mask(flags: FlagSet) -> u32 {
    [
        (FlagSet::OF, 1 << 0),
        (FlagSet::CF, 1 << 8),
        (FlagSet::PF, 1 << 10),
        (FlagSet::AF, 1 << 12),
        (FlagSet::ZF, 1 << 14),
        (FlagSet::SF, 1 << 15),
    ]
    .into_iter()
    .filter(|&(flag, _)| flags.contains(flag))
    .map(|(_, bit)| bit)
    .sum()
}

/// What is known about a virtual register.
#[derive(Clone, Copy, Default)]
struct Known {
    /// Bits that are certainly zero.
    zero: u64,
    /// The value is an RFLAGS image whose control flags equal the current ones.
    image: bool,
    /// Bits that a right shift of an image moved DF and AC to.
    shifted: u64,
}

impl Known {
    /// A value without DF and AC.
    fn plain(zero: u64) -> Self {
        Self {
            zero,
            ..Self::default()
        }
    }

    /// The value contains DF or AC, which native code does not read.
    fn has_control_flags(self) -> bool {
        self.image || self.shifted != 0
    }
}

#[derive(Default)]
struct FlagImages {
    values: HashMap<VirtualId, Known>,
}

impl FlagImages {
    fn register(&self, register: VReg) -> Known {
        match register {
            VReg::Virtual(id) => self.values.get(&id).copied().unwrap_or_default(),
            VReg::Imm(value) => Known::plain(!value as u64),
            VReg::Arch(_) => Known::default(),
        }
    }

    fn operand(&self, operand: &SrcOperand) -> Known {
        match operand {
            SrcOperand::Reg(register) => self.register(*register),
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => Known::plain(!*value as u64),
            SrcOperand::Shifted { .. } | SrcOperand::Extended { .. } => Known::default(),
        }
    }

    fn define(&mut self, dst: VReg, width: OpWidth, value: Known) -> Result<(), LowerError> {
        if let VReg::Virtual(id) = dst {
            let zero = value.zero | !width.mask();
            self.values.insert(id, Known { zero, ..value });
            Ok(())
        } else if value.has_control_flags() {
            Err(unsupported("flag image in a guest register"))
        } else {
            Ok(())
        }
    }

    /// Bitwise AND. A constant may keep both control flags or clear both.
    fn and(&self, left: Known, right: Known, constant: Option<u64>) -> Result<Known, LowerError> {
        let zero = left.zero | right.zero;
        let image = match (left.image || right.image, constant) {
            (false, _) => false,
            (true, Some(value)) if value & CONTROL_FLAGS == CONTROL_FLAGS => true,
            (true, _) if zero & CONTROL_FLAGS == CONTROL_FLAGS => false,
            (true, _) => return Err(unsupported("masked flag image")),
        };
        Ok(Known {
            zero,
            image,
            shifted: (left.shifted | right.shifted) & !zero,
        })
    }

    /// Logical right shift by a constant.
    fn shift_right(&self, value: Known, count: u32) -> Known {
        let control = if value.image { CONTROL_FLAGS } else { 0 };
        Known {
            zero: value.zero >> count | !(u64::MAX >> count),
            image: false,
            shifted: (control | value.shifted) >> count,
        }
    }

    /// Bitwise OR or XOR. The other operand must leave the control flags alone.
    fn combine(&self, left: Known, right: Known) -> Result<Known, LowerError> {
        let zero = left.zero & right.zero;
        let image = match (left.image, right.image) {
            _ if left.shifted | right.shifted != 0 => {
                return Err(unsupported("combined flag image"));
            }
            (false, false) => false,
            (true, false) if right.zero & CONTROL_FLAGS == CONTROL_FLAGS => true,
            (false, true) if left.zero & CONTROL_FLAGS == CONTROL_FLAGS => true,
            _ => return Err(unsupported("combined flag image")),
        };
        Ok(Known {
            image,
            ..Known::plain(zero)
        })
    }

    fn operation(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        match &op.kind {
            OpKind::ReadFlags { dst } => self.define(
                *dst,
                OpWidth::W64,
                Known {
                    image: true,
                    ..Known::default()
                },
            ),
            OpKind::WriteFlags { src } if self.register(*src).image => Ok(()),
            OpKind::WriteFlags { .. } => Err(unsupported("unrelated flag image")),
            OpKind::Mov {
                dst,
                src,
                width: width @ (OpWidth::W32 | OpWidth::W64),
            } => self.define(*dst, *width, self.operand(src)),
            OpKind::Select {
                dst,
                cond,
                src_true,
                src_false,
                width: width @ (OpWidth::W32 | OpWidth::W64),
            } if !self.register(*cond).has_control_flags() => {
                let (left, right) = (self.register(*src_true), self.register(*src_false));
                if left.image != right.image || left.shifted | right.shifted != 0 {
                    return Err(unsupported("partly selected flag image"));
                }
                let value = Known {
                    image: left.image,
                    ..Known::plain(left.zero & right.zero)
                };
                self.define(*dst, *width, value)
            }
            OpKind::Shr {
                dst,
                src,
                amount: SrcOperand::Imm(count),
                width: OpWidth::W64,
                flags,
            } if !flags.updates_any() => {
                let value = self.shift_right(self.register(*src), *count as u32 & 63);
                self.define(*dst, OpWidth::W64, value)
            }
            OpKind::And {
                dst,
                src1,
                src2,
                width: width @ (OpWidth::W32 | OpWidth::W64),
                flags,
            } if !flags.updates_any() => {
                let constant = match src2 {
                    SrcOperand::Imm(value) | SrcOperand::Imm64(value) => Some(*value as u64),
                    _ => None,
                };
                let value = self.and(self.register(*src1), self.operand(src2), constant)?;
                self.define(*dst, *width, value)
            }
            OpKind::Or {
                dst,
                src1,
                src2,
                width: width @ (OpWidth::W32 | OpWidth::W64),
                flags,
            }
            | OpKind::Xor {
                dst,
                src1,
                src2,
                width: width @ (OpWidth::W32 | OpWidth::W64),
                flags,
            } if !flags.updates_any() => {
                let value = self.combine(self.register(*src1), self.operand(src2))?;
                self.define(*dst, *width, value)
            }
            kind => {
                let uses_image = kind
                    .source_vregs()
                    .into_iter()
                    .any(|register| self.register(register).has_control_flags());
                if uses_image {
                    return Err(unsupported("flag image as an operand"));
                }
                let value = Known::plain(self.zero_bits(kind));
                for dst in kind.dests() {
                    self.define(dst, OpWidth::W64, value)?;
                }
                Ok(())
            }
        }
    }

    /// Bits that are zero in the only result of `kind`.
    fn zero_bits(&self, kind: &OpKind) -> u64 {
        match kind {
            OpKind::SetCC { .. } | OpKind::TestCondition { .. } => !1,
            OpKind::Shl {
                src,
                amount: SrcOperand::Imm(count),
                width: OpWidth::W64,
                ..
            } => {
                let count = *count as u32 & 63;
                self.register(*src).zero << count | ((1 << count) - 1)
            }
            OpKind::Shr {
                src,
                amount: SrcOperand::Imm(count),
                width: OpWidth::W64,
                ..
            } => {
                self.shift_right(self.register(*src), *count as u32 & 63)
                    .zero
            }
            OpKind::ZeroExtend {
                src, from_width, ..
            } => self.register(*src).zero | !from_width.mask(),
            OpKind::Load {
                width,
                sign: SignExtend::Zero,
                ..
            } => width.to_op_width().map_or(0, |width| !width.mask()),
            _ => 0,
        }
    }
}

/// Reject a block that depends on DF or AC bits of an RFLAGS value.
pub(super) fn check_flag_images(ops: &[SmirOp]) -> Result<(), LowerError> {
    let mut images = FlagImages::default();
    ops.iter().try_for_each(|op| images.operation(op))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::ir::flags::FlagUpdate;
    use rax_smir::ir::types::{ArchReg, OpId, X86Reg};

    /// Status flags in RFLAGS.
    const STATUS: i64 = 0x8D5;

    fn accepts(kinds: Vec<OpKind>) -> bool {
        let ops: Vec<_> = kinds
            .into_iter()
            .map(|kind| SmirOp::new(OpId(0), 0x1000, kind))
            .collect();
        check_flag_images(&ops).is_ok()
    }

    fn virtual_register(number: u32) -> VReg {
        VReg::Virtual(VirtualId(number))
    }

    fn and(dst: u32, src: u32, mask: i64) -> OpKind {
        OpKind::And {
            dst: virtual_register(dst),
            src1: virtual_register(src),
            src2: SrcOperand::Imm64(mask),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        }
    }

    fn or(dst: u32, left: u32, right: SrcOperand) -> OpKind {
        OpKind::Or {
            dst: virtual_register(dst),
            src1: virtual_register(left),
            src2: right,
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        }
    }

    fn read_flags() -> OpKind {
        OpKind::ReadFlags {
            dst: virtual_register(0),
        }
    }

    fn write_flags(src: u32) -> OpKind {
        OpKind::WriteFlags {
            src: virtual_register(src),
        }
    }

    fn move_to_rax(src: u32) -> OpKind {
        OpKind::Mov {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
            src: SrcOperand::Reg(virtual_register(src)),
            width: OpWidth::W64,
        }
    }

    #[test]
    fn status_flags_can_be_replaced_in_an_image() {
        // The new flags keep DF and AC of the old image.
        assert!(accepts(vec![
            read_flags(),
            and(1, 0, !STATUS),
            and(2, 3, STATUS),
            or(4, 1, SrcOperand::Reg(virtual_register(2))),
            write_flags(4),
        ]));
        // The new value could contain DF.
        assert!(!accepts(vec![
            read_flags(),
            and(1, 0, !STATUS),
            or(4, 1, SrcOperand::Reg(virtual_register(3))),
            write_flags(4),
        ]));
    }

    #[test]
    fn control_flags_reach_neither_registers_nor_rflags() {
        assert!(accepts(vec![
            read_flags(),
            and(1, 0, STATUS),
            move_to_rax(1)
        ]));
        assert!(!accepts(vec![read_flags(), move_to_rax(0)]));
        // DF stays, AC does not.
        assert!(!accepts(vec![read_flags(), and(1, 0, STATUS | 1 << 10)]));
        // AF moves to bit 0, DF to bit 6 and AC to bit 14.
        let shift = OpKind::Shr {
            dst: virtual_register(1),
            src: virtual_register(0),
            amount: SrcOperand::Imm(4),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        };
        let shifted = |mask| vec![read_flags(), shift.clone(), and(2, 1, mask), move_to_rax(2)];
        assert!(accepts(shifted(0xF)));
        assert!(!accepts(shifted(1 << 6)));
        assert!(!accepts(shifted(1 << 14)));
        assert!(!accepts(vec![
            read_flags(),
            shift.clone(),
            or(2, 1, SrcOperand::Imm64(1)),
        ]));
        // A value without an image would clear DF and AC.
        assert!(!accepts(vec![
            read_flags(),
            and(1, 0, STATUS),
            write_flags(1),
        ]));
        assert!(!accepts(vec![
            read_flags(),
            or(1, 0, SrcOperand::Imm64(1 << 10)),
        ]));
    }
}
