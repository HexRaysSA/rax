//! Multiplication and division.

use crate::ir::flags::FlagUpdate;
use crate::ir::types::{DispSize, OpWidth, SrcOperand, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::integer::immediate;
use super::{ACC, Aarch64X86_64Lowerer, HI, RHS};

impl Aarch64X86_64Lowerer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_mul(
        &mut self,
        dst_lo: VReg,
        dst_hi: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
        signed: bool,
    ) -> Result<(), LowerError> {
        if flags.updates_any() {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 multiplication with flags".into(),
            });
        }
        Self::ensure_word(width, "multiplication")?;
        let Some(dst_hi) = dst_hi.filter(|dst| !self.is_unread(*dst)) else {
            return self.lower_mul_low(dst_lo, src1, src2, width);
        };
        let factor = self.read_src(src2, RHS, width)?;
        self.load_vreg_to(src1, ACC, width)?;
        {
            let mut e = self.asm();
            if signed {
                e.emit_imul(factor, width);
            } else {
                e.emit_mul(factor, width);
            }
        }
        self.write_gpr(dst_lo, ACC)?;
        self.write_gpr(dst_hi, HI)
    }

    /// The low half of a product does not depend on the signs.
    fn lower_mul_low(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let first = self.read_gpr(src1, ACC)?;
        if let Some(factor) = immediate(src2, width).and_then(|value| i32::try_from(value).ok()) {
            let work = self.dst_gpr(dst, ACC);
            self.asm().emit_imul_rri(work, first, factor, width);
            return self.write_gpr(dst, work);
        }
        let second = self.read_src(src2, RHS, width)?;
        let work = self.dst_gpr(dst, ACC);
        if work == second {
            self.asm().emit_imul_rr(work, first, width);
        } else {
            self.emit_copy(work, first, width);
            self.asm().emit_imul_rr(work, second, width);
        }
        self.write_gpr(dst, work)
    }

    /// Compute `dst = acc + src1 * src2`, or the difference.
    pub(super) fn lower_mul_acc(
        &mut self,
        dst: VReg,
        acc: VReg,
        src1: VReg,
        src2: VReg,
        width: OpWidth,
        subtract: bool,
    ) -> Result<(), LowerError> {
        Self::ensure_word(width, "multiplication with accumulator")?;
        let zero = immediate(&SrcOperand::Reg(acc), width) == Some(0);
        if zero && !subtract {
            return self.lower_mul_low(dst, src1, &SrcOperand::Reg(src2), width);
        }
        self.load_vreg_to(src1, ACC, width)?;
        let second = self.read_gpr(src2, RHS)?;
        self.asm().emit_imul_rr(ACC, second, width);
        let work = self.dst_gpr(dst, RHS);
        if zero {
            self.asm().emit_neg(ACC, width);
            return self.write_gpr(dst, ACC);
        }
        let acc = self.read_gpr(acc, RHS)?;
        if subtract {
            self.emit_copy(work, acc, width);
            self.asm().emit_sub_rr(work, ACC, width);
        } else {
            self.asm()
                .emit_lea_sib_disp_width(work, Some(acc), ACC, 1, 0, DispSize::Auto, width);
        }
        self.write_gpr(dst, work)
    }

    /// Division by zero gives zero, and the most negative value divided by -1
    /// gives itself. The host would raise an exception for both.
    pub(super) fn lower_div(
        &mut self,
        quotient: VReg,
        remainder: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        signed: bool,
    ) -> Result<(), LowerError> {
        Self::ensure_word(width, "division")?;
        self.load_vreg_to(src1, ACC, width)?;
        let divisor = self.read_src(src2, RHS, width)?;
        let special = if signed {
            // Divisors -1 and 0 become 0 and 1.
            let mut e = self.asm();
            e.emit_lea_disp_width(HI, divisor, 1, DispSize::Auto, width);
            e.emit_cmp_ri(HI, 1, width);
            self.emit_jcc_placeholder(X86Cond::Be)
        } else {
            self.asm().emit_test_rr(divisor, divisor, width);
            self.emit_jcc_placeholder(X86Cond::E)
        };
        {
            let mut e = self.asm();
            match (signed, width) {
                (true, OpWidth::W32) => e.emit_cdq(),
                (true, _) => e.emit_cqo(),
                (false, _) => e.emit_zero_rdx(),
            }
            if signed {
                e.emit_idiv(divisor, width);
            } else {
                e.emit_div(divisor, width);
            }
        }
        self.write_gpr(quotient, ACC)?;
        if let Some(remainder) = remainder {
            self.write_gpr(remainder, HI)?;
        }
        self.emit_cold_path(vec![special], move |s| {
            s.emit_special_quotient(divisor, width);
            s.write_gpr(quotient, ACC)?;
            if let Some(remainder) = remainder {
                s.write_gpr(remainder, HI)?;
            }
            Ok(())
        });
        Ok(())
    }

    /// Divide `ACC` by `divisor`, which is 0 or -1. The remainder is zero.
    fn emit_special_quotient(&mut self, divisor: PhysReg, width: OpWidth) {
        let mut e = self.asm();
        e.emit_mov_ri(HI, 0, OpWidth::W32);
        e.emit_neg(ACC, width);
        e.emit_test_rr(divisor, divisor, width);
        e.emit_cmovcc(X86Cond::E, ACC, HI, width);
    }
}
