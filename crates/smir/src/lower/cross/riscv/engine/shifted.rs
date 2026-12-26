//! Integer operations with a shifted second operand.
//!
//! No RISC-V instruction has one. The optimizer makes them from a shift and its
//! only reader.

use super::Engine;
use super::masm::{Alu, Masm, Shift};
use crate::ir::types::{OpWidth, ShiftOp, SrcOperand, VReg};
use crate::lower::LowerError;

impl<M: Masm> Engine<'_, M> {
    /// Lower `dst = src1 op (register shifted by a constant)`. The shift works
    /// at the width of the operation. Returns false for any other operand.
    pub(super) fn lower_shifted_binary(
        &mut self,
        op: Alu,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
    ) -> Result<bool, LowerError> {
        let SrcOperand::Shifted { reg, shift, amount } = *src2 else {
            return Ok(false);
        };
        let shift = match shift {
            ShiftOp::Lsl => Shift::Shl,
            ShiftOp::Lsr => Shift::Shr,
            ShiftOp::Asr => Shift::Sar,
            ShiftOp::Ror | ShiftOp::Rrx => return Ok(false),
        };
        let amount = u32::from(amount);
        let is_register_width = matches!(width, OpWidth::W32 | OpWidth::W64);
        if !is_register_width || !(1..width.bits()).contains(&amount) {
            return Ok(false);
        }
        let a = self.value(src1, M::T0)?;
        let b = self.value(reg, M::T1)?;
        let target = self.target(dst, M::T0);
        self.m
            .alu_shifted(op, width == OpWidth::W64, target, a, b, shift, amount);
        self.define(dst, target)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use crate::ir::flags::FlagUpdate;
    use crate::ir::ops::OpKind;
    use crate::ir::types::{
        ArchReg, Condition, FunctionId, OpWidth, RiscVReg, ShiftOp, SrcOperand, VReg,
    };
    use crate::ir::{FunctionBuilder, SmirFunction, Terminator, TrapKind};
    use crate::lower::cross::riscv::aarch64::RiscVAarch64Lowerer;
    use crate::lower::cross::riscv::x86_64::RiscVX86_64Lowerer;
    use crate::lower::{LowerError, SmirLowerer};

    fn x(n: u8) -> VReg {
        VReg::Arch(ArchReg::RiscV(RiscVReg::X(n)))
    }

    fn function(kinds: impl IntoIterator<Item = OpKind>) -> SmirFunction {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        for kind in kinds {
            builder.push_op(0x1000, kind);
        }
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Breakpoint,
        });
        builder.finish()
    }

    fn lower(
        mut lowerer: impl SmirLowerer,
        function: &SmirFunction,
    ) -> Result<Vec<u8>, LowerError> {
        lowerer.lower_function(function)?;
        lowerer.finalize()
    }

    #[test]
    fn an_aarch64_host_shifts_the_operand_in_the_same_instruction() {
        let (dst, src1, flags) = (x(12), x(10), FlagUpdate::None);
        let shifted = |shift, amount| SrcOperand::Shifted {
            reg: x(11),
            shift,
            amount,
        };
        // The words are what llvm-mc encodes for zero register numbers.
        let cases = [
            // ADD Xd, Xn, Xm, LSL #4
            (
                0x8b00_1000,
                OpKind::Add {
                    dst,
                    src1,
                    src2: shifted(ShiftOp::Lsl, 4),
                    width: OpWidth::W64,
                    flags,
                },
            ),
            // SUB Wd, Wn, Wm, ASR #7
            (
                0x4b80_1c00,
                OpKind::Sub {
                    dst,
                    src1,
                    src2: shifted(ShiftOp::Asr, 7),
                    width: OpWidth::W32,
                    flags,
                },
            ),
            // ORR Xd, Xn, Xm, LSR #9
            (
                0xaa40_2400,
                OpKind::Or {
                    dst,
                    src1,
                    src2: shifted(ShiftOp::Lsr, 9),
                    width: OpWidth::W64,
                    flags,
                },
            ),
        ];
        for (expected, kind) in cases {
            let description = format!("{kind:?}");
            let function = function([kind]);
            let code = lower(RiscVAarch64Lowerer::new(), &function).unwrap();
            let words = code.as_chunks().0.iter().copied().map(u32::from_le_bytes);
            // Every field except the registers.
            let found = words.filter(|word| word & 0xffe0_fc00 == expected);
            assert_eq!(found.count(), 1, "{description}");
            assert!(lower(RiscVX86_64Lowerer::new(), &function).is_ok());
        }
    }

    #[test]
    fn a_condition_without_a_comparison_in_its_block_is_rejected() {
        let set = |cond| OpKind::SetCC {
            dst: x(12),
            cond,
            width: OpWidth::W64,
        };
        let compare = OpKind::Cmp {
            src1: x(10),
            src2: SrcOperand::Reg(x(11)),
            width: OpWidth::W64,
        };
        for (kinds, accepted) in [
            (vec![set(Condition::Ult)], false),
            (vec![set(Condition::Eq), compare.clone()], false),
            (vec![set(Condition::Always)], true),
            (vec![compare, set(Condition::Ult)], true),
        ] {
            let function = function(kinds);
            let arm = lower(RiscVAarch64Lowerer::new(), &function);
            let x86 = lower(RiscVX86_64Lowerer::new(), &function);
            assert_eq!((arm.is_ok(), x86.is_ok()), (accepted, accepted));
        }
    }
}
