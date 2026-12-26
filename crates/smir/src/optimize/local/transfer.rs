//! Known bits and result widths of scalar operations.

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{
    ArchReg, ExtendOp, MemWidth, OpWidth, ShiftOp, SignExtend, SrcOperand, VReg,
};

use super::facts::Facts;
use super::guest::{Guest, has_plain_operands};
use super::known_bits::{KnownBits, low_mask};

/// Destination and width of an operation with one integer result.
///
/// The low `width` bits of the destination equal the operation's result. The
/// other bits are zero, except after an 8- or 16-bit write of an x86 register,
/// which keeps them.
pub(in crate::optimize) fn scalar_result(kind: &OpKind) -> Option<(VReg, OpWidth)> {
    match kind {
        OpKind::Add { dst, width, .. }
        | OpKind::Sub { dst, width, .. }
        | OpKind::Adc { dst, width, .. }
        | OpKind::Sbb { dst, width, .. }
        | OpKind::Neg { dst, width, .. }
        | OpKind::Inc { dst, width, .. }
        | OpKind::Dec { dst, width, .. }
        | OpKind::And { dst, width, .. }
        | OpKind::Or { dst, width, .. }
        | OpKind::Xor { dst, width, .. }
        | OpKind::AndNot { dst, width, .. }
        | OpKind::Not { dst, width, .. }
        | OpKind::Shl { dst, width, .. }
        | OpKind::Shr { dst, width, .. }
        | OpKind::Sar { dst, width, .. }
        | OpKind::Rol { dst, width, .. }
        | OpKind::Ror { dst, width, .. }
        | OpKind::MulAdd { dst, width, .. }
        | OpKind::MulSub { dst, width, .. }
        | OpKind::Mov { dst, width, .. }
        | OpKind::Select { dst, width, .. }
        | OpKind::Clz { dst, width, .. }
        | OpKind::Ctz { dst, width, .. }
        | OpKind::Popcnt { dst, width, .. }
        | OpKind::X86Count { dst, width, .. }
        | OpKind::Bswap { dst, width, .. }
        | OpKind::Rbit { dst, width, .. }
        | OpKind::X86Lea { dst, width, .. }
        | OpKind::SetCC { dst, width, .. } => Some((*dst, *width)),
        // An 8-bit multiply writes a 16-bit product.
        OpKind::MulU {
            dst_lo,
            dst_hi: None,
            width,
            ..
        }
        | OpKind::MulS {
            dst_lo,
            dst_hi: None,
            width,
            ..
        } if *width != OpWidth::W8 => Some((*dst_lo, *width)),
        OpKind::Bfx { dst, op_width, .. } | OpKind::Bfi { dst, op_width, .. } => {
            Some((*dst, *op_width))
        }
        OpKind::ZeroExtend { dst, to_width, .. } | OpKind::SignExtend { dst, to_width, .. } => {
            Some((*dst, *to_width))
        }
        OpKind::Truncate { dst, .. } | OpKind::Lea { dst, .. } => Some((*dst, OpWidth::W64)),
        OpKind::TestCondition { dst, .. } => Some((*dst, OpWidth::W64)),
        _ => None,
    }
}

/// Known bits of the 64-bit value of `operand` when an operation of `width`
/// reads it. Only the low `width` bits of the result are meaningful.
fn known_operand(facts: &Facts, operand: &SrcOperand, width: OpWidth) -> KnownBits {
    match operand {
        SrcOperand::Reg(register) => facts.known(*register),
        SrcOperand::Imm(value) | SrcOperand::Imm64(value) => KnownBits::constant(*value as u64),
        SrcOperand::Shifted { reg, shift, amount } => {
            if !matches!(width, OpWidth::W32 | OpWidth::W64) {
                return KnownBits::UNKNOWN;
            }
            let bits = width.bits();
            let amount = u32::from(*amount);
            let value = facts.known(*reg);
            match shift {
                ShiftOp::Lsl => value.shl(amount),
                ShiftOp::Lsr => value.zero_extended(bits).shr(amount),
                ShiftOp::Asr => value.sign_extended(bits).sar(amount),
                ShiftOp::Ror => value.rotate_right(amount, bits),
                ShiftOp::Rrx => KnownBits::UNKNOWN,
            }
        }
        SrcOperand::Extended { reg, extend, shift } => {
            let value = facts.known(*reg);
            let extended = match extend {
                ExtendOp::Uxtb => value.zero_extended(8),
                ExtendOp::Uxth => value.zero_extended(16),
                ExtendOp::Uxtw => value.zero_extended(32),
                ExtendOp::Sxtb => value.sign_extended(8),
                ExtendOp::Sxth => value.sign_extended(16),
                ExtendOp::Sxtw => value.sign_extended(32),
                ExtendOp::Uxtx | ExtendOp::Sxtx => value,
            };
            extended.shl(u32::from(*shift))
        }
    }
}

/// Bits of a count that an operation of `bits` can return.
fn known_count(bits: u32) -> KnownBits {
    KnownBits::below(u32::BITS - bits.leading_zeros())
}

fn known_shift(
    facts: &Facts,
    guest: Guest,
    src: VReg,
    amount: &SrcOperand,
    width: OpWidth,
    constant: fn(KnownBits, u32) -> KnownBits,
) -> Option<KnownBits> {
    let amount = known_operand(facts, amount, OpWidth::W64).value(u64::MAX)?;
    let count = guest.shift_count(amount, width)?;
    Some(constant(facts.known(src), count))
}

/// Known bits of the low result bits of `kind`, before the write truncates or
/// merges them. `None` means that nothing is known.
pub(super) fn known_result(kind: &OpKind, facts: &Facts, guest: Guest) -> Option<KnownBits> {
    let known = |register: &VReg| facts.known(*register);
    let result = match kind {
        OpKind::Mov { src, width, .. } => known_operand(facts, src, *width),
        OpKind::Add {
            src1, src2, width, ..
        } => known(src1).add(known_operand(facts, src2, *width)),
        OpKind::Sub {
            src1, src2, width, ..
        } => known(src1).sub(known_operand(facts, src2, *width)),
        OpKind::And {
            src1, src2, width, ..
        } => known(src1).and(known_operand(facts, src2, *width)),
        OpKind::Or {
            src1, src2, width, ..
        } => known(src1).or(known_operand(facts, src2, *width)),
        OpKind::Xor {
            src1, src2, width, ..
        } => known(src1).xor(known_operand(facts, src2, *width)),
        OpKind::AndNot {
            src1, src2, width, ..
        } => known(src1).and(known_operand(facts, src2, *width).not()),
        OpKind::Not { src, .. } => known(src).not(),
        OpKind::Neg { src, .. } => KnownBits::constant(0).sub(known(src)),
        OpKind::Inc { src, .. } => known(src).add(KnownBits::constant(1)),
        OpKind::Dec { src, .. } => known(src).sub(KnownBits::constant(1)),
        OpKind::MulU {
            src1, src2, width, ..
        }
        | OpKind::MulS {
            src1, src2, width, ..
        } => known(src1).mul(known_operand(facts, src2, *width)),
        OpKind::MulAdd {
            acc, src1, src2, ..
        } => known(acc).add(known(src1).mul(known(src2))),
        OpKind::MulSub {
            acc, src1, src2, ..
        } => known(acc).sub(known(src1).mul(known(src2))),
        OpKind::Shl {
            src, amount, width, ..
        } => known_shift(facts, guest, *src, amount, *width, KnownBits::shl)?,
        OpKind::Shr {
            src, amount, width, ..
        } => {
            let bits = width.bits();
            let value = known(src).zero_extended(bits);
            match known_operand(facts, amount, OpWidth::W64).value(u64::MAX) {
                Some(amount) => value.shr(guest.shift_count(amount, *width)?),
                // A right shift of any count keeps the leading zeros.
                None => KnownBits::below(64 - value.zeros.leading_ones()),
            }
        }
        OpKind::Sar {
            src, amount, width, ..
        } => {
            let bits = width.bits();
            let value = known(src).sign_extended(bits);
            match known_operand(facts, amount, OpWidth::W64).value(u64::MAX) {
                Some(amount) => value.sar(guest.shift_count(amount, *width)?),
                None => KnownBits {
                    sign_bits: value.sign_bits,
                    ..KnownBits::UNKNOWN
                },
            }
        }
        OpKind::Rol {
            src, amount, width, ..
        }
        | OpKind::Ror {
            src, amount, width, ..
        } => {
            let bits = width.bits();
            let amount = known_operand(facts, amount, OpWidth::W64).value(u64::MAX)?;
            let count = (amount % u64::from(bits)) as u32;
            let right = if matches!(kind, OpKind::Rol { .. }) {
                (bits - count) % bits
            } else {
                count
            };
            known(src).rotate_right(right, bits)
        }
        OpKind::Bswap { src, width, .. } => {
            let value = known(src);
            match width {
                OpWidth::W32 => KnownBits::from_masks(
                    u64::from((value.zeros as u32).swap_bytes()),
                    u64::from((value.ones as u32).swap_bytes()),
                ),
                OpWidth::W64 => {
                    KnownBits::from_masks(value.zeros.swap_bytes(), value.ones.swap_bytes())
                }
                _ => return None,
            }
        }
        OpKind::Rbit { src, width, .. } => {
            let value = known(src);
            match width {
                OpWidth::W32 => KnownBits::from_masks(
                    u64::from((value.zeros as u32).reverse_bits()),
                    u64::from((value.ones as u32).reverse_bits()),
                ),
                OpWidth::W64 => {
                    KnownBits::from_masks(value.zeros.reverse_bits(), value.ones.reverse_bits())
                }
                _ => return None,
            }
        }
        OpKind::Clz { width, .. }
        | OpKind::Ctz { width, .. }
        | OpKind::Popcnt { width, .. }
        | OpKind::X86Count { width, .. } => known_count(width.bits()),
        OpKind::SetCC { .. } | OpKind::TestCondition { .. } => KnownBits::below(1),
        OpKind::ZeroExtend {
            src, from_width, ..
        } => known(src).zero_extended(from_width.bits()),
        OpKind::SignExtend {
            src, from_width, ..
        } => known(src).sign_extended(from_width.bits().min(64)),
        OpKind::Truncate { src, to_width, .. } => known(src).zero_extended(to_width.bits()),
        OpKind::Bfx {
            src,
            lsb,
            width_bits,
            sign_extend,
            ..
        } => {
            let bits = u32::from(*width_bits);
            if bits == 0 || bits + u32::from(*lsb) > 64 {
                return None;
            }
            let field = known(src).shr(u32::from(*lsb));
            if *sign_extend {
                field.sign_extended(bits)
            } else {
                field.zero_extended(bits)
            }
        }
        OpKind::Bfi {
            dst_in,
            src,
            lsb,
            width_bits,
            ..
        } => {
            let (lsb, bits) = (u32::from(*lsb), u32::from(*width_bits));
            if bits == 0 || bits + lsb > 64 {
                return None;
            }
            let mask = low_mask(bits) << lsb;
            let (background, field) = (known(dst_in), known(src).shl(lsb));
            KnownBits::from_masks(
                (background.zeros & !mask) | (field.zeros & mask),
                (background.ones & !mask) | (field.ones & mask),
            )
        }
        OpKind::Select {
            src_true,
            src_false,
            ..
        } => known(src_true).join(known(src_false)),
        _ => return None,
    };
    Some(result)
}

/// Known bits of the register that `op` writes, after the write.
pub(super) fn known_after(op: &SmirOp, facts: &Facts, guest: Guest) -> Option<(VReg, KnownBits)> {
    if let OpKind::Load {
        dst, width, sign, ..
    } = &op.kind
    {
        return known_load(*dst, *width, *sign, guest);
    }
    let (dst, width) = scalar_result(&op.kind)?;
    let low = if has_plain_operands(op) {
        known_result(&op.kind, facts, guest)
    } else {
        None
    };
    let known = match width {
        OpWidth::W64 => low?,
        OpWidth::W32 => low.unwrap_or(KnownBits::UNKNOWN).zero_extended(32),
        OpWidth::W8 | OpWidth::W16 => {
            let bits = width.bits();
            let low = low.unwrap_or(KnownBits::UNKNOWN);
            if matches!(dst, VReg::Arch(ArchReg::X86(_))) {
                facts.known(dst).with_low(low, bits)
            } else if matches!(op.kind, OpKind::SetCC { .. }) && guest != Guest::X86 {
                low
            } else {
                // The interpreter clears the upper bits of the register. Host
                // code may leave them undefined, because no lifter reads them.
                low.low_only(bits)
            }
        }
        OpWidth::W128 => return None,
    };
    Some((dst, known))
}

fn known_load(
    dst: VReg,
    width: MemWidth,
    sign: SignExtend,
    guest: Guest,
) -> Option<(VReg, KnownBits)> {
    let bits = width.bytes() * 8;
    if bits >= 64 || (guest == Guest::X86 && bits < 32) {
        return None;
    }
    let known = match sign {
        SignExtend::Zero => KnownBits::below(bits),
        SignExtend::Sign => KnownBits::UNKNOWN.sign_extended(bits),
    };
    Some((dst, known))
}
