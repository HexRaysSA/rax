//! Constructors for the operations that the local rules emit. None of them
//! updates flags.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::OpKind;
use crate::ir::types::{OpWidth, SrcOperand, VReg};

use super::facts::Scope;
use super::guest::{Guest, signed_at};
use super::known_bits::low_mask;

/// The result of a rule: its name and the operations that replace the current
/// one. The last operations define the original destinations.
pub(super) struct Rewrite {
    pub(super) rule: &'static str,
    pub(super) ops: Vec<OpKind>,
}

impl Rewrite {
    pub(super) fn one(rule: &'static str, op: OpKind) -> Option<Self> {
        Some(Self {
            rule,
            ops: vec![op],
        })
    }

    pub(super) fn sequence(rule: &'static str, ops: Vec<OpKind>) -> Option<Self> {
        Some(Self { rule, ops })
    }
}

/// Two-operand operations of the same form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Binary {
    Add,
    Sub,
    And,
    Or,
    Xor,
    AndNot,
}

/// Shifts of the same form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Shift {
    Left,
    Right,
    SignedRight,
}

pub(super) fn binary(
    operation: Binary,
    dst: VReg,
    src1: VReg,
    src2: SrcOperand,
    width: OpWidth,
) -> OpKind {
    let flags = FlagUpdate::None;
    match operation {
        Binary::Add => OpKind::Add {
            dst,
            src1,
            src2,
            width,
            flags,
        },
        Binary::Sub => OpKind::Sub {
            dst,
            src1,
            src2,
            width,
            flags,
        },
        Binary::And => OpKind::And {
            dst,
            src1,
            src2,
            width,
            flags,
        },
        Binary::Or => OpKind::Or {
            dst,
            src1,
            src2,
            width,
            flags,
        },
        Binary::Xor => OpKind::Xor {
            dst,
            src1,
            src2,
            width,
            flags,
        },
        Binary::AndNot => OpKind::AndNot {
            dst,
            src1,
            src2,
            width,
            flags,
        },
    }
}

/// The operands of a two-operand operation, whatever flags it updates.
pub(super) fn as_binary(kind: &OpKind) -> Option<(Binary, VReg, &SrcOperand, OpWidth)> {
    let (operation, src1, src2, width) = match kind {
        OpKind::Add {
            src1, src2, width, ..
        } => (Binary::Add, src1, src2, width),
        OpKind::Sub {
            src1, src2, width, ..
        } => (Binary::Sub, src1, src2, width),
        OpKind::And {
            src1, src2, width, ..
        } => (Binary::And, src1, src2, width),
        OpKind::Or {
            src1, src2, width, ..
        } => (Binary::Or, src1, src2, width),
        OpKind::Xor {
            src1, src2, width, ..
        } => (Binary::Xor, src1, src2, width),
        OpKind::AndNot {
            src1, src2, width, ..
        } => (Binary::AndNot, src1, src2, width),
        _ => return None,
    };
    Some((operation, *src1, src2, *width))
}

pub(super) fn shift(operation: Shift, dst: VReg, src: VReg, count: u32, width: OpWidth) -> OpKind {
    let amount = SrcOperand::Imm(i64::from(count));
    let flags = FlagUpdate::None;
    match operation {
        Shift::Left => OpKind::Shl {
            dst,
            src,
            amount,
            width,
            flags,
        },
        Shift::Right => OpKind::Shr {
            dst,
            src,
            amount,
            width,
            flags,
        },
        Shift::SignedRight => OpKind::Sar {
            dst,
            src,
            amount,
            width,
            flags,
        },
    }
}

/// The operands of a shift, whatever flags it updates.
pub(super) fn as_shift(kind: &OpKind) -> Option<(Shift, VReg, &SrcOperand, OpWidth)> {
    let (operation, src, amount, width) = match kind {
        OpKind::Shl {
            src, amount, width, ..
        } => (Shift::Left, src, amount, width),
        OpKind::Shr {
            src, amount, width, ..
        } => (Shift::Right, src, amount, width),
        OpKind::Sar {
            src, amount, width, ..
        } => (Shift::SignedRight, src, amount, width),
        _ => return None,
    };
    Some((operation, *src, amount, *width))
}

/// `dst = src`, truncated and zero-extended at `width`.
///
/// A 32-bit copy of a zero-extended register is written as a 64-bit copy,
/// which copy propagation can forward to uses of every width.
pub(super) fn copy(scope: &Scope<'_>, dst: VReg, src: VReg, width: OpWidth) -> OpKind {
    if let VReg::Imm(value) = src {
        return constant(dst, value as u64, width);
    }
    let width = if width == OpWidth::W32 && scope.known(src).is_zero_extended(32) {
        OpWidth::W64
    } else {
        width
    };
    OpKind::Mov {
        dst,
        src: SrcOperand::Reg(src),
        width,
    }
}

/// `dst = -src` at `width`.
pub(super) fn negated(dst: VReg, src: VReg, width: OpWidth) -> OpKind {
    OpKind::Neg {
        dst,
        src,
        width,
        flags: FlagUpdate::None,
    }
}

/// `dst = value` at `width`.
pub(super) fn constant(dst: VReg, value: u64, width: OpWidth) -> OpKind {
    OpKind::Mov {
        dst,
        src: SrcOperand::Imm((value & width.mask()) as i64),
        width,
    }
}

/// `dst = src + value`, or `None` when the sum needs a separate constant.
pub(super) fn add_constant(
    scope: &Scope<'_>,
    dst: VReg,
    src: VReg,
    value: u64,
    width: OpWidth,
) -> Option<OpKind> {
    let value = signed_at(value, width);
    if value == 0 {
        return Some(copy(scope, dst, src, width));
    }
    if !scope.guest.is_cheap_addend(value) {
        return None;
    }
    if value < 0 && scope.guest != Guest::X86 {
        let operand = SrcOperand::Imm(value.wrapping_neg());
        return Some(binary(Binary::Sub, dst, src, operand, width));
    }
    Some(binary(Binary::Add, dst, src, SrcOperand::Imm(value), width))
}

/// `dst = src <operation> mask`, or `None` when it needs a separate constant.
pub(super) fn logic_constant(
    scope: &Scope<'_>,
    operation: Binary,
    dst: VReg,
    src: VReg,
    mask: u64,
    width: OpWidth,
) -> Option<OpKind> {
    let full = width.mask();
    let mask = mask & full;
    match (operation, mask) {
        (Binary::And, 0) => return Some(constant(dst, 0, width)),
        (Binary::Or | Binary::Xor, 0) => return Some(copy(scope, dst, src, width)),
        (Binary::And, _) if mask == full => return Some(copy(scope, dst, src, width)),
        (Binary::Or, _) if mask == full => return Some(constant(dst, full, width)),
        (Binary::Xor, _) if mask == full && scope.guest != Guest::X86 => {
            return Some(OpKind::Not { dst, src, width });
        }
        _ => {}
    }
    if !scope.guest.is_cheap_logic_mask(mask, width) {
        return None;
    }
    // x86 encodes a sign-extended 32-bit immediate at both widths.
    let mask = if scope.guest == Guest::X86 {
        signed_at(mask, width)
    } else {
        mask as i64
    };
    Some(binary(operation, dst, src, SrcOperand::Imm(mask), width))
}

/// `dst` = the field of `bits` bits at `lsb` of `src`, extended to `width`.
/// `None` when the guest's lowerers have no single operation for it.
pub(super) fn extract(
    scope: &Scope<'_>,
    dst: VReg,
    src: VReg,
    lsb: u32,
    bits: u32,
    signed: bool,
    width: OpWidth,
) -> Option<OpKind> {
    if bits == 0 || lsb + bits > width.bits() || !matches!(width, OpWidth::W32 | OpWidth::W64) {
        return None;
    }
    if bits == width.bits() {
        return Some(copy(scope, dst, src, width));
    }
    if lsb != 0 && lsb + bits == width.bits() {
        let operation = if signed {
            Shift::SignedRight
        } else {
            Shift::Right
        };
        return Some(shift(operation, dst, src, lsb, width));
    }
    let from_width = match bits {
        8 => Some(OpWidth::W8),
        16 => Some(OpWidth::W16),
        32 => Some(OpWidth::W32),
        _ => None,
    };
    if lsb == 0
        && let Some(from_width) = from_width
    {
        if scope.guest == Guest::X86 {
            // The upper half of a 32-bit copy is zero. Byte and word sources
            // depend on the encoding of the register.
            return match (from_width, signed) {
                (OpWidth::W32, false) => Some(copy(scope, dst, src, OpWidth::W32)),
                (OpWidth::W32, true) => Some(OpKind::SignExtend {
                    dst,
                    src,
                    from_width,
                    to_width: width,
                }),
                _ => None,
            };
        }
        return Some(if signed {
            OpKind::SignExtend {
                dst,
                src,
                from_width,
                to_width: width,
            }
        } else {
            OpKind::ZeroExtend {
                dst,
                src,
                from_width,
                to_width: width,
            }
        });
    }
    if scope.guest.has_bitfields() {
        return Some(OpKind::Bfx {
            dst,
            src,
            lsb: lsb as u8,
            width_bits: bits as u8,
            sign_extend: signed,
            op_width: width,
        });
    }
    if lsb == 0 && !signed {
        return logic_constant(scope, Binary::And, dst, src, low_mask(bits), width);
    }
    None
}
