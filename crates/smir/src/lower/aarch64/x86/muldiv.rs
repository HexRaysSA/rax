//! Multiplication and division.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{ArchReg, OpWidth, SrcOperand, VReg, X86Reg};
use crate::lower::LowerError;

use super::asm::{Logic, Shift, ZR, dp1, dp2};
use super::state::{ALL, CF, OF};
use super::{RegionEmitter, S0, S1, scalar_bits, unsupported};

const RAX: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rax));
const RDX: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rdx));

impl RegionEmitter<'_> {
    pub(super) fn emit_muldiv(&mut self, op: &SmirOp) -> Result<bool, LowerError> {
        match &op.kind {
            OpKind::MulU {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } => self.emit_mul(false, (*dst_lo, *dst_hi), (*src1, src2), *width, flags)?,
            OpKind::MulS {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } => self.emit_mul(true, (*dst_lo, *dst_hi), (*src1, src2), *width, flags)?,
            OpKind::DivU {
                quot,
                rem,
                src1,
                src2,
                width,
                ..
            } => self.emit_div(false, (*quot, *rem), (*src1, src2), *width)?,
            OpKind::DivS {
                quot,
                rem,
                src1,
                src2,
                width,
                ..
            } => self.emit_div(true, (*quot, *rem), (*src1, src2), *width)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// CF and OF report a significant upper half. The other flags are
    /// undefined and keep their values.
    fn emit_mul(
        &mut self,
        signed: bool,
        (dst_lo, dst_hi): (VReg, Option<VReg>),
        (src1, src2): (VReg, &SrcOperand),
        width: OpWidth,
        update: &FlagUpdate,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        let needed = self.needed_flags(update, ALL & !(CF | OF))?;
        let a = self.read(src1, S0)?;
        let b = self.operand(src2, bits, S1)?;
        let b = self.operand_register(b, S1);
        if bits == 64 {
            return self.emit_mul64(signed, (dst_lo, dst_hi), (a, b), needed);
        }

        // The 64-bit product of 32-bit operands is exact for every width.
        let (mut a, mut b) = (a, b);
        if bits < 32 {
            if signed {
                self.asm.sbfx(false, S0, a, 0, bits);
                self.asm.sbfx(false, S1, b, 0, bits);
            } else {
                self.asm.ubfx(false, S0, a, 0, bits);
                self.asm.ubfx(false, S1, b, 0, bits);
            }
            (a, b) = (S0, S1);
        }
        self.asm.mul_long(signed, S0, a, b);
        if needed != 0 {
            if signed {
                self.asm.sbfx(true, S1, S0, 0, bits);
                self.asm.eor(true, S1, S1, S0);
            } else {
                self.asm.lsr_imm(true, S1, S0, bits);
            }
            self.set_carry_and_overflow_if_nonzero(S1);
        }
        if bits == 8 {
            // The product of bytes is a word in AX.
            self.write_narrow(dst_lo, S0, 0, 16)?;
            return Ok(());
        }
        self.write_value(dst_lo, S0, bits)?;
        if let Some(dst_hi) = dst_hi {
            if bits == 32 {
                let out = self.write(dst_hi)?;
                self.asm.lsr_imm(true, out, S0, 32);
            } else {
                self.write_narrow(dst_hi, S0, bits, bits)?;
            }
        }
        Ok(())
    }

    fn emit_mul64(
        &mut self,
        signed: bool,
        (dst_lo, dst_hi): (VReg, Option<VReg>),
        (a, b): (u8, u8),
        needed: u8,
    ) -> Result<(), LowerError> {
        if needed == 0 && dst_hi.is_none() {
            let out = self.write(dst_lo)?;
            self.asm.madd(true, out, a, b, ZR);
            return Ok(());
        }
        let high = self.alloc_temp()?;
        self.asm.mul_high(signed, high, a, b);
        self.asm.madd(true, S0, a, b, ZR);
        if needed != 0 {
            if signed {
                self.asm
                    .logic(true, Logic::Eor, false, S1, high, S0, Shift::Asr, 63);
                self.set_carry_and_overflow_if_nonzero(S1);
            } else {
                self.set_carry_and_overflow_if_nonzero(high);
            }
        }
        let out = self.write(dst_lo)?;
        self.asm.mov(true, out, S0);
        // MULX returns the upper half if both destinations are the same.
        if let Some(dst_hi) = dst_hi {
            let out = self.write(dst_hi)?;
            self.asm.mov(true, out, high);
        }
        self.free_temp(high);
        Ok(())
    }

    /// Set CF and OF if `reg` is not zero. Writes `S1`.
    fn set_carry_and_overflow_if_nonzero(&mut self, reg: u8) {
        // The leading zeros of zero are 64, all other counts are smaller.
        self.asm.dp1(true, dp1::CLZ, S1, reg);
        let encoded = self.asm.try_logic_imm(true, Logic::Eor, S1, S1, 64);
        debug_assert!(encoded);
        self.set_cf(S1, 6);
        self.set_of(S1, 6);
    }

    /// Divide the double-width accumulator. A quotient that does not fit, a
    /// zero divisor and dividends of more than 64 bits go to the interpreter,
    /// which raises the divide error if there is one.
    fn emit_div(
        &mut self,
        signed: bool,
        (quotient, remainder): (VReg, Option<VReg>),
        (src1, src2): (VReg, &SrcOperand),
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        if src1 != RAX || quotient != RAX || remainder != (bits > 8).then_some(RDX) {
            return Err(unsupported("division outside of the accumulator"));
        }
        let src2 = self.operand(src2, bits, S0)?;
        let src2 = self.operand_register(src2, S0);
        let low = self.read(RAX, S0)?;
        let high = self.read(RDX, S0)?;
        let dividend = self.alloc_temp()?;
        let divisor = self.alloc_temp()?;
        let decline = self.cold_callout(None);

        if signed {
            self.asm.sext(divisor, src2, bits);
        } else {
            self.asm.zext(divisor, src2, bits);
        }
        self.asm.cbz(true, divisor, decline);
        match bits {
            8 if signed => self.asm.sext(dividend, low, 16),
            8 => self.asm.zext(dividend, low, 16),
            16 | 32 => {
                self.asm.zext(dividend, low, bits);
                self.asm.bfi(true, dividend, high, bits, bits);
                if signed && bits == 16 {
                    self.asm.sext(dividend, dividend, 32);
                }
            }
            _ => {
                // The upper half must repeat the sign of the lower half.
                if signed {
                    self.asm
                        .logic(true, Logic::Eor, false, S1, high, low, Shift::Asr, 63);
                    self.asm.cbnz(true, S1, decline);
                    // The minimum divided by -1 overflows.
                    let encoded = self.asm.try_addsub_imm(true, false, false, S1, divisor, 1);
                    debug_assert!(encoded);
                    self.asm.cbz(true, S1, decline);
                } else {
                    self.asm.cbnz(true, high, decline);
                }
                self.asm.mov(true, dividend, low);
            }
        }
        let opcode = if signed { dp2::SDIV } else { dp2::UDIV };
        self.asm.dp2(true, opcode, S0, dividend, divisor);
        if bits < 64 {
            if signed {
                self.asm.sbfx(true, S1, S0, 0, bits);
                self.asm.eor(true, S1, S1, S0);
            } else {
                self.asm.lsr_imm(true, S1, S0, bits);
            }
            self.asm.cbnz(true, S1, decline);
        }
        self.asm.msub(true, S1, S0, divisor, dividend);
        if bits == 8 {
            self.asm.bfi(true, S0, S1, 8, 8);
            self.write_narrow(RAX, S0, 0, 16)?;
        } else {
            self.write_value(RAX, S0, bits)?;
            self.write_value(RDX, S1, bits)?;
        }
        self.free_temp(divisor);
        self.free_temp(dividend);
        Ok(())
    }
}
