//! Products of two extended 32-bit registers.
//!
//! The AArch64 lifter extends both factors of `SMADDL`, `SMSUBL`, `UMADDL` and
//! `UMSUBL` into temporaries, and the optimizer merges the product with the sum
//! behind it.

use super::super::*;

/// `SMADDL Xd, Wn, Wm, Xa`.
const SMADDL: u32 = 0x9b20_0000;
/// Selects the unsigned form.
const UNSIGNED: u32 = 1 << 23;
/// Selects the form that subtracts the product from `Xa`.
const SUBTRACTS: u32 = 1 << 15;
/// `XZR` as the accumulator.
const ZERO: u8 = 31;

/// The temporary that receives a 32-bit register as a 64-bit value, the
/// register, and whether the extension is signed.
fn extended_word(kind: &OpKind) -> Option<(VReg, VReg, bool)> {
    match *kind {
        OpKind::ZeroExtend {
            dst: dst @ VReg::Virtual(_),
            src,
            from_width: OpWidth::W32,
            to_width: OpWidth::W64,
        } => Some((dst, src, false)),
        OpKind::SignExtend {
            dst: dst @ VReg::Virtual(_),
            src,
            from_width: OpWidth::W32,
            to_width: OpWidth::W64,
        } => Some((dst, src, true)),
        _ => None,
    }
}

/// A 64-bit product, which may be added to or subtracted from a register.
struct Product {
    dst: VReg,
    accumulator: Option<VReg>,
    factors: [VReg; 2],
    subtracts: bool,
}

/// The low half of a product does not depend on the sign of the factors.
fn product(kind: &OpKind) -> Option<Product> {
    match *kind {
        OpKind::MulU {
            dst_lo: dst,
            dst_hi: None,
            src1,
            src2: SrcOperand::Reg(src2),
            width: OpWidth::W64,
            flags,
        }
        | OpKind::MulS {
            dst_lo: dst,
            dst_hi: None,
            src1,
            src2: SrcOperand::Reg(src2),
            width: OpWidth::W64,
            flags,
        } if !flags.updates_any() => Some(Product {
            dst,
            accumulator: None,
            factors: [src1, src2],
            subtracts: false,
        }),
        OpKind::MulAdd {
            dst,
            acc,
            src1,
            src2,
            width: OpWidth::W64,
        } => Some(Product {
            dst,
            accumulator: Some(acc),
            factors: [src1, src2],
            subtracts: false,
        }),
        OpKind::MulSub {
            dst,
            acc,
            src1,
            src2,
            width: OpWidth::W64,
        } => Some(Product {
            dst,
            accumulator: Some(acc),
            factors: [src1, src2],
            subtracts: true,
        }),
        _ => None,
    }
}

impl Aarch64Lowerer {
    /// Emit two extensions and the product that reads them as one instruction.
    pub(in crate::lower::aarch64) fn try_lower_fused_long_multiply(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        let [first, second, last, ..] = ops else {
            return Ok(None);
        };
        if first.guest_pc != last.guest_pc || second.guest_pc != last.guest_pc {
            return Ok(None);
        }
        let (Some(left), Some(right), Some(product)) = (
            extended_word(&first.kind),
            extended_word(&second.kind),
            product(&last.kind),
        ) else {
            return Ok(None);
        };
        let (left_value, left_word, is_signed) = left;
        let (right_value, right_word, is_right_signed) = right;
        // The second extension must not read the first one.
        if is_signed != is_right_signed
            || left_value == right_value
            || right_word == left_value
            || ![[left_value, right_value], [right_value, left_value]].contains(&product.factors)
        {
            return Ok(None);
        }

        let accumulator = match product.accumulator {
            Some(register) => Self::gpr_arm_or_x86(register),
            None => Ok(ZERO),
        };
        let (Ok(rd), Ok(rn), Ok(rm), Ok(ra)) = (
            Self::dst_gpr_arm_or_x86(product.dst),
            Self::gpr_arm_or_x86(left_word),
            Self::gpr_arm_or_x86(right_word),
            accumulator,
        ) else {
            return Ok(None);
        };
        let mut instruction =
            SMADDL | u32::from(rm) << 16 | u32::from(ra) << 10 | u32::from(rn) << 5 | u32::from(rd);
        if !is_signed {
            instruction |= UNSIGNED;
        }
        if product.subtracts {
            instruction |= SUBTRACTS;
        }
        self.emit(instruction);
        Ok(Some(3))
    }
}

#[cfg(all(test, feature = "guest-arm"))]
mod tests {
    use super::*;
    use crate::ir::FunctionBuilder;
    use crate::ir::types::{FunctionId, SourceArch};
    use crate::lift::arm::aarch64::Aarch64Lifter;
    use crate::lift::{LiftContext, SmirLifter};
    use crate::optimize::{OptLevel, optimize_function};

    /// The code of `instruction` after optimization, if it is one product.
    fn fused(instruction: u32) -> Option<Vec<u8>> {
        let mut context = LiftContext::new(SourceArch::Aarch64);
        let lifted = Aarch64Lifter::new()
            .lift_insn(0x1000, &instruction.to_le_bytes(), &mut context)
            .expect("the instruction lifts");
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        for op in lifted.ops {
            builder.push_op(op.guest_pc, op.kind);
        }
        builder.set_terminator(Terminator::Return { values: Vec::new() });
        let mut function = builder.finish();
        optimize_function(&mut function, OptLevel::O2);
        let ops = &function.blocks[0].ops;
        let mut lowerer = Aarch64Lowerer::new();
        let consumed = lowerer
            .try_lower_fused_long_multiply(ops)
            .expect("the attempt has no error")?;
        assert_eq!(consumed, ops.len(), "{ops:?}");
        Some(lowerer.code.as_slice().to_vec())
    }

    /// Every form becomes itself, also with equal registers and the zero
    /// register as accumulator.
    #[test]
    fn long_products_keep_their_encoding() {
        for form in [0, UNSIGNED, SUBTRACTS, UNSIGNED | SUBTRACTS] {
            for (rd, rn, rm, ra) in [
                (0, 1, 2, 3),
                (1, 1, 1, 1),
                (4, 5, 5, 4),
                (27, 29, 17, 16),
                (9, 10, 11, 31),
                (2, 2, 3, 31),
                (3, 2, 3, 31),
            ] {
                // The product with a zero accumulator has no sum, and its
                // negation is not a multiply-accumulate operation.
                if ra == 31 && form & SUBTRACTS != 0 {
                    continue;
                }
                let instruction = SMADDL | form | rm << 16 | ra << 10 | rn << 5 | rd;
                assert_eq!(
                    fused(instruction).as_deref(),
                    Some(&instruction.to_le_bytes()[..]),
                    "{instruction:#010x}"
                );
            }
        }
    }

    /// Registers without a host register of their own are left to the caller,
    /// and so are products of 64-bit registers.
    #[test]
    fn other_products_are_left_alone() {
        for instruction in [
            0x9ba2_7c1e_u32, // UMULL X30, W0, W2
            0x9ba2_7fc1,     // UMULL X1, W30, W2
            0x9ba3_7841,     // UMADDL X1, W2, W3, X30
            0x9b03_7c41,     // MUL X1, X2, X3
        ] {
            assert_eq!(fused(instruction), None, "{instruction:#010x}");
        }
    }
}
