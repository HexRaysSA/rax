//! Shifts, rotates and double shifts.
//!
//! The count is masked to five bits, or six for 64-bit operands. A masked count
//! of zero leaves every flag alone, so a variable count that has to define
//! flags branches around their computation. Both paths then have to reach the
//! end in the same static state.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp, X86OpHint};
use crate::ir::types::{OpWidth, SrcOperand, VReg};
use crate::lower::LowerError;

use super::alu::Operand;
use super::asm::{Label, Logic, Shift, ZR, dp2};
use super::liveness::immediate_count;
use super::state::{AF, ALL, Auxiliary, CF, OF, PF, Parity};
use super::{AF_HOME, PF_HOME, RegionEmitter, S0, S1, S2, scalar_bits, unsupported};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Shl,
    Shr,
    Sar,
}

/// Fields that all shift operations share.
struct ShiftOperands<'a> {
    dst: VReg,
    /// Register that a double shift moves. Other shifts have one source.
    base: VReg,
    src: VReg,
    amount: &'a SrcOperand,
    width: OpWidth,
    bits: u32,
    update: &'a FlagUpdate,
}

impl RegionEmitter<'_> {
    pub(super) fn emit_shift(&mut self, op: &SmirOp) -> Result<bool, LowerError> {
        let (dst, src, amount, width, update) = match &op.kind {
            OpKind::Shl {
                dst,
                src,
                amount,
                width,
                flags,
            }
            | OpKind::Shr {
                dst,
                src,
                amount,
                width,
                flags,
            }
            | OpKind::Sar {
                dst,
                src,
                amount,
                width,
                flags,
            }
            | OpKind::Rol {
                dst,
                src,
                amount,
                width,
                flags,
            }
            | OpKind::Ror {
                dst,
                src,
                amount,
                width,
                flags,
            }
            | OpKind::Rcl {
                dst,
                src,
                amount,
                width,
                flags,
            }
            | OpKind::Rcr {
                dst,
                src,
                amount,
                width,
                flags,
            }
            | OpKind::Shld {
                dst,
                src,
                amount,
                width,
                flags,
            }
            | OpKind::Shrd {
                dst,
                src,
                amount,
                width,
                flags,
            } => (*dst, *src, amount, *width, flags),
            OpKind::X86NddDoubleShift {
                dst,
                fill,
                amount,
                width,
                flags,
                ..
            } => (*dst, *fill, amount, *width, flags),
            _ => return Ok(false),
        };
        let shift = ShiftOperands {
            dst,
            base: match &op.kind {
                OpKind::X86NddDoubleShift { base, .. } => *base,
                _ => dst,
            },
            src,
            amount,
            width,
            bits: scalar_bits(width)?,
            update,
        };
        let clears_auxiliary = matches!(op.x86_hint, Some(X86OpHint::ShiftGroup6));
        match &op.kind {
            OpKind::Shl { .. } => self.emit_plain_shift(Kind::Shl, &shift, clears_auxiliary)?,
            OpKind::Shr { .. } => self.emit_plain_shift(Kind::Shr, &shift, false)?,
            OpKind::Sar { .. } => self.emit_plain_shift(Kind::Sar, &shift, false)?,
            OpKind::Rol { .. } => self.emit_rotate(true, &shift)?,
            OpKind::Ror { .. } => self.emit_rotate(false, &shift)?,
            OpKind::Rcl { .. } => self.emit_rotate_carry(true, &shift)?,
            OpKind::Rcr { .. } => self.emit_rotate_carry(false, &shift)?,
            OpKind::Shld { .. } | OpKind::X86NddDoubleShift { left: true, .. } => {
                self.emit_double_shift(true, &shift)?;
            }
            _ => self.emit_double_shift(false, &shift)?,
        }
        Ok(true)
    }

    /// Register with a variable count, not yet masked.
    fn count_register(&mut self, shift: &ShiftOperands<'_>) -> Result<u8, LowerError> {
        match self.operand(shift.amount, 64, S0)? {
            Operand::Reg(reg) => Ok(reg),
            Operand::Imm(_) => Err(unsupported("shift count operand")),
        }
    }

    /// Copy a variable count to a temporary and mask it.
    fn masked_count(&mut self, shift: &ShiftOperands<'_>) -> Result<u8, LowerError> {
        let count = self.count_register(shift)?;
        let masked = self.alloc_temp()?;
        let mask = if shift.width == OpWidth::W64 { 63 } else { 31 };
        let encoded = self
            .asm
            .try_logic_imm(true, Logic::And, masked, count, mask);
        debug_assert!(encoded);
        Ok(masked)
    }

    /// Reduce `reg` by one.
    fn decrement(&mut self, reg: u8) {
        let encoded = self.asm.try_addsub_imm(true, true, false, reg, reg, 1);
        debug_assert!(encoded);
    }

    /// Bind the end of code that a zero count skips.
    fn end_flag_update(&mut self, skip: Label, needed: u8) {
        self.asm.bind(skip);
        self.insn.parity_defined |= needed & PF != 0;
    }

    // ---------------------------------------------------------------------
    // SHL, SHR, SAR
    // ---------------------------------------------------------------------

    fn emit_plain_shift(
        &mut self,
        kind: Kind,
        shift: &ShiftOperands<'_>,
        clears_auxiliary: bool,
    ) -> Result<(), LowerError> {
        // AF is undefined; it keeps its value except behind the `/6` alias.
        let kept = if clears_auxiliary { 0 } else { AF };
        let needed = self.needed_flags(shift.update, kept)?;
        match immediate_count(shift.amount, shift.width) {
            Some(0) => {
                let src = self.read(shift.src, S0)?;
                self.write_value(shift.dst, src, shift.bits)?;
                Ok(())
            }
            Some(count) => self.emit_shift_by(kind, shift, count, needed),
            None if needed == 0 => self.emit_shift_by_register(kind, shift),
            None => self.emit_shift_with_flags(kind, shift, needed),
        }
    }

    /// `out = src` shifted by an immediate. Bits above the operand size are
    /// unspecified.
    fn emit_shifted(&mut self, kind: Kind, out: u8, src: u8, count: u32, bits: u32) {
        let x = bits == 64;
        match kind {
            Kind::Shl => self.asm.lsl_imm(x, out, src, count),
            Kind::Shr if count >= bits => self.asm.movi(out, 0),
            Kind::Shr => self.asm.ubfx(x, out, src, count, bits - count),
            Kind::Sar => {
                let count = count.min(bits - 1);
                self.asm.sbfx(x, out, src, count, bits - count);
            }
        }
    }

    fn emit_shift_by(
        &mut self,
        kind: Kind,
        shift: &ShiftOperands<'_>,
        count: u32,
        needed: u8,
    ) -> Result<(), LowerError> {
        let bits = shift.bits;
        let src = self.read(shift.src, S0)?;
        if needed == 0 {
            if bits >= 32 {
                let out = self.write(shift.dst)?;
                self.emit_shifted(kind, out, src, count, bits);
            } else {
                self.emit_shifted(kind, S1, src, count, bits);
                self.write_narrow(shift.dst, S1, 0, bits)?;
            }
            return Ok(());
        }
        self.emit_shifted(kind, S1, src, count, bits);
        self.set_nz(S1, bits);
        if needed & CF != 0 {
            let last_out = match kind {
                Kind::Shl => bits.checked_sub(count),
                Kind::Shr => (count <= bits).then(|| count - 1),
                Kind::Sar => Some(count.min(bits) - 1),
            };
            if let Some(bit) = last_out {
                self.set_cf(src, bit);
            }
        }
        if needed & OF != 0 && count == 1 {
            match kind {
                Kind::Shl => {
                    // The sign changes if the two top bits differ.
                    self.asm
                        .logic(true, Logic::Eor, false, S0, src, src, Shift::Lsl, 1);
                    self.set_of(S0, bits - 1);
                }
                Kind::Shr => self.set_of(src, bits - 1),
                Kind::Sar => {}
            }
        }
        let out = self.write_value(shift.dst, S1, bits)?;
        if needed & PF != 0 {
            self.define_parity(Parity::Reg(out));
        }
        if needed & AF != 0 {
            self.define_auxiliary(Auxiliary::Known(false));
        }
        Ok(())
    }

    fn emit_shift_by_register(
        &mut self,
        kind: Kind,
        shift: &ShiftOperands<'_>,
    ) -> Result<(), LowerError> {
        let bits = shift.bits;
        let x = bits == 64;
        let count = self.count_register(shift)?;
        let mut src = self.read(shift.src, S0)?;
        let opcode = match kind {
            Kind::Shl => dp2::LSLV,
            Kind::Shr => dp2::LSRV,
            Kind::Sar => dp2::ASRV,
        };
        if bits >= 32 {
            // The host masks the count in the same way.
            let out = self.write(shift.dst)?;
            self.asm.dp2(x, opcode, out, src, count);
            return Ok(());
        }
        match kind {
            Kind::Shl => {}
            Kind::Shr => {
                self.asm.ubfx(false, S0, src, 0, bits);
                src = S0;
            }
            Kind::Sar => {
                self.asm.sbfx(false, S0, src, 0, bits);
                src = S0;
            }
        }
        self.asm.dp2(false, opcode, S0, src, count);
        self.write_narrow(shift.dst, S0, 0, bits)?;
        Ok(())
    }

    fn emit_shift_with_flags(
        &mut self,
        kind: Kind,
        shift: &ShiftOperands<'_>,
        needed: u8,
    ) -> Result<(), LowerError> {
        let bits = shift.bits;
        let count = self.masked_count(shift)?;
        let src = self.read(shift.src, S0)?;
        let value = self.alloc_temp()?;
        let opcode = match kind {
            Kind::Shl => dp2::LSLV,
            Kind::Shr => dp2::LSRV,
            Kind::Sar => dp2::ASRV,
        };
        if kind == Kind::Sar {
            self.asm.sext(value, src, bits);
        } else {
            self.asm.zext(value, src, bits);
        }
        self.settle_parity();
        self.settle_auxiliary();
        self.want_carry(false);

        // Counts of up to 31 leave the last bit that an operand of up to 32
        // bits loses in the 64-bit result.
        self.asm.dp2(true, opcode, S1, value, count);
        self.write_value(shift.dst, S1, bits)?;

        let skip = self.asm.label();
        self.asm.cbz(false, count, skip);
        self.set_nz(S1, bits);
        if needed & PF != 0 {
            self.asm.mov(false, PF_HOME, S1);
        }
        if needed & AF != 0 {
            self.asm.mov(false, AF_HOME, ZR);
            self.insn.auxiliary_defined = true;
        }
        let mut reduced = false;
        if needed & CF != 0 {
            match kind {
                Kind::Shl if bits < 64 => self.set_cf(S1, bits),
                Kind::Shl => {
                    self.asm.sub(true, S0, ZR, count);
                    self.asm.dp2(true, dp2::LSRV, S0, value, S0);
                    self.set_cf(S0, 0);
                }
                Kind::Shr | Kind::Sar => {
                    self.decrement(count);
                    reduced = true;
                    self.asm.dp2(true, opcode, S0, value, count);
                    self.set_cf(S0, 0);
                }
            }
        }
        if needed & OF != 0 && kind != Kind::Sar {
            if !reduced {
                self.decrement(count);
            }
            if kind == Kind::Shl {
                self.asm
                    .logic(true, Logic::Eor, false, S0, value, value, Shift::Lsl, 1);
                self.asm.ubfx(true, S0, S0, bits - 1, 1);
            } else {
                self.asm.ubfx(true, S0, value, bits - 1, 1);
            }
            // Counts above one shift the bit out and leave OF clear.
            self.asm.dp2(true, dp2::LSRV, S0, S0, count);
            self.set_of(S0, 0);
        }
        self.end_flag_update(skip, needed);
        self.free_temp(value);
        self.free_temp(count);
        Ok(())
    }

    // ---------------------------------------------------------------------
    // ROL, ROR
    // ---------------------------------------------------------------------

    fn emit_rotate(&mut self, left: bool, shift: &ShiftOperands<'_>) -> Result<(), LowerError> {
        let bits = shift.bits;
        let x = bits == 64;
        let needed = self.needed_flags(shift.update, ALL & !(CF | OF))?;
        let Some(count) = immediate_count(shift.amount, shift.width) else {
            return self.emit_rotate_by_register(left, shift, needed);
        };
        let src = self.read(shift.src, S0)?;
        let right = if left {
            (bits - count % bits) % bits
        } else {
            count % bits
        };
        let out = if bits >= 32 {
            let out = self.write(shift.dst)?;
            if right == 0 {
                self.asm.zext(out, src, bits);
            } else {
                self.asm.extr(x, out, src, src, right);
            }
            out
        } else {
            self.asm.ubfx(false, S0, src, 0, bits);
            // The copy above the operand provides the bits that rotate in.
            self.asm
                .logic(false, Logic::Orr, false, S0, S0, S0, Shift::Lsl, bits);
            self.write_narrow(shift.dst, S0, right, bits)?
        };
        if count != 0 && needed != 0 {
            self.emit_rotate_flags(
                left,
                out,
                bits,
                needed & CF != 0,
                needed & OF != 0 && count == 1,
            );
        }
        Ok(())
    }

    /// CF is the bit that rotated last, and OF whether the sign changed.
    fn emit_rotate_flags(&mut self, left: bool, out: u8, bits: u32, carry: bool, overflow: bool) {
        if carry {
            self.set_cf(out, if left { 0 } else { bits - 1 });
        }
        if overflow {
            if left {
                self.asm
                    .logic(true, Logic::Eor, false, S0, out, out, Shift::Lsr, bits - 1);
                self.set_of(S0, 0);
            } else {
                self.asm
                    .logic(true, Logic::Eor, false, S0, out, out, Shift::Lsl, 1);
                self.set_of(S0, bits - 1);
            }
        }
    }

    fn emit_rotate_by_register(
        &mut self,
        left: bool,
        shift: &ShiftOperands<'_>,
        needed: u8,
    ) -> Result<(), LowerError> {
        let bits = shift.bits;
        let x = bits == 64;
        let count = if needed == 0 {
            self.count_register(shift)?
        } else {
            self.masked_count(shift)?
        };
        let src = self.read(shift.src, S0)?;
        let mut amount = count;
        if left {
            self.asm.sub(true, S1, ZR, count);
            amount = S1;
        }
        let out = if bits >= 32 {
            let out = self.write(shift.dst)?;
            self.asm.dp2(x, dp2::RORV, out, src, amount);
            out
        } else {
            // Fill 32 bits with copies of the operand.
            self.asm.ubfx(false, S0, src, 0, bits);
            let mut filled = bits;
            while filled < 32 {
                self.asm
                    .logic(false, Logic::Orr, false, S0, S0, S0, Shift::Lsl, filled);
                filled *= 2;
            }
            self.asm.dp2(false, dp2::RORV, S0, S0, amount);
            self.write_narrow(shift.dst, S0, 0, bits)?
        };
        if needed != 0 {
            self.want_carry(false);
            let skip = self.asm.label();
            self.asm.cbz(false, count, skip);
            self.emit_rotate_flags(left, out, bits, needed & CF != 0, false);
            if needed & OF != 0 {
                self.decrement(count);
                self.asm.cbnz(false, count, skip);
                self.emit_rotate_flags(left, out, bits, false, true);
            }
            self.end_flag_update(skip, 0);
            self.free_temp(count);
        }
        Ok(())
    }

    // ---------------------------------------------------------------------
    // RCL, RCR
    // ---------------------------------------------------------------------

    fn emit_rotate_carry(
        &mut self,
        left: bool,
        shift: &ShiftOperands<'_>,
    ) -> Result<(), LowerError> {
        let bits = shift.bits;
        let needed = self.needed_flags(shift.update, ALL & !(CF | OF))?;
        let Some(count) = immediate_count(shift.amount, shift.width) else {
            return self.emit_rotate_carry_by_register(left, shift, needed);
        };
        let src = self.read(shift.src, S0)?;
        let effective = count % (bits + 1);
        if effective == 0 {
            self.write_value(shift.dst, src, bits)?;
            return Ok(());
        }
        let result = self.alloc_temp()?;
        if bits < 64 {
            self.emit_with_carry(S0, src, bits);
            // Rotating right by n rotates bits + 1 - n to the left.
            let amount = if left {
                effective
            } else {
                bits + 1 - effective
            };
            self.asm.lsl_imm(true, result, S0, amount);
            self.asm.logic(
                true,
                Logic::Orr,
                false,
                result,
                result,
                S0,
                Shift::Lsr,
                bits + 1 - amount,
            );
            if needed & CF != 0 {
                self.set_cf(result, bits);
            }
        } else {
            self.emit_carry_value(S1);
            let (carry_position, last_out) = if left {
                self.asm.lsl_imm(true, result, src, effective);
                (effective - 1, 64 - effective)
            } else {
                self.asm.lsr_imm(true, result, src, effective);
                (64 - effective, effective - 1)
            };
            self.asm.logic(
                true,
                Logic::Orr,
                false,
                result,
                result,
                S1,
                Shift::Lsl,
                carry_position,
            );
            if effective > 1 {
                let shift = if left { Shift::Lsr } else { Shift::Lsl };
                self.asm.logic(
                    true,
                    Logic::Orr,
                    false,
                    result,
                    result,
                    src,
                    shift,
                    65 - effective,
                );
            }
            if needed & CF != 0 {
                self.set_cf(src, last_out);
            }
        }
        if needed & OF != 0 && count == 1 {
            self.emit_rotate_carry_overflow(left, result, src, bits);
        }
        self.write_value(shift.dst, result, bits)?;
        Ok(())
    }

    /// OF of a rotation by one: the two top bits of the source differ for RCL,
    /// those of the result for RCR.
    fn emit_rotate_carry_overflow(&mut self, left: bool, result: u8, src: u8, bits: u32) {
        // RCL moves bit `bits - 1` to CF and bit `bits - 2` to the sign.
        let reg = if left && bits == 64 { src } else { result };
        if left && bits < 64 {
            // CF is bit `bits` of the wide result.
            self.asm
                .logic(true, Logic::Eor, false, S0, reg, reg, Shift::Lsl, 1);
            self.set_of(S0, bits);
        } else {
            self.asm
                .logic(true, Logic::Eor, false, S0, reg, reg, Shift::Lsl, 1);
            self.set_of(S0, bits - 1);
        }
    }

    /// `rd = CF : src` with CF at bit `bits`. Writes `S1`.
    fn emit_with_carry(&mut self, rd: u8, src: u8, bits: u32) {
        self.asm.zext(rd, src, bits);
        self.emit_carry_value(S1);
        self.asm.bfi(true, rd, S1, bits, 1);
    }

    fn emit_rotate_carry_by_register(
        &mut self,
        left: bool,
        shift: &ShiftOperands<'_>,
        needed: u8,
    ) -> Result<(), LowerError> {
        let bits = shift.bits;
        if bits == 64 {
            return self.emit_wide_rotate_carry(left, shift, needed);
        }
        let count = self.masked_count(shift)?;
        let src = self.read(shift.src, S0)?;
        let result = self.alloc_temp()?;
        self.emit_with_carry(S0, src, bits);
        if bits < 32 {
            // The rotation repeats after `bits + 1` steps.
            self.asm.movi(S1, u64::from(bits + 1));
            self.asm.dp2(false, dp2::UDIV, result, count, S1);
            self.asm.msub(false, result, result, S1, count);
        } else {
            self.asm.mov(false, result, count);
        }
        // A rotation by 0 or by `bits + 1` reproduces the operand and CF.
        self.asm.movi(S1, u64::from(bits + 1));
        self.asm.sub(false, S1, S1, result);
        let (lsl, lsr) = if left { (result, S1) } else { (S1, result) };
        self.asm.dp2(true, dp2::LSLV, lsl, S0, lsl);
        self.asm.dp2(true, dp2::LSRV, lsr, S0, lsr);
        self.asm.orr(true, result, lsl, lsr);
        self.want_carry(false);
        if needed & CF != 0 {
            self.set_cf(result, bits);
        }
        self.write_value(shift.dst, result, bits)?;
        if needed & OF != 0 {
            let skip = self.asm.label();
            self.decrement(count);
            self.asm.cbnz(false, count, skip);
            self.emit_rotate_carry_overflow(left, result, src, bits);
            self.end_flag_update(skip, 0);
        }
        self.free_temp(result);
        self.free_temp(count);
        Ok(())
    }

    /// Rotation of the 65 bits `CF : src` by a register.
    fn emit_wide_rotate_carry(
        &mut self,
        left: bool,
        shift: &ShiftOperands<'_>,
        needed: u8,
    ) -> Result<(), LowerError> {
        let count = self.masked_count(shift)?;
        let src = self.read(shift.src, S0)?;
        let result = self.alloc_temp()?;
        self.asm.mov(true, result, src);
        self.want_carry(false);
        let skip = self.asm.label();
        self.asm.cbz(true, count, skip);

        self.emit_carry_value(S1);
        // Host shifts mask their counts, so the negated count is 64 - count.
        self.asm.sub(true, S2, ZR, count);
        if left {
            self.asm.dp2(true, dp2::LSLV, result, src, count);
            self.asm.lsr_imm(true, S0, src, 1);
            self.asm.dp2(true, dp2::LSRV, S0, S0, S2);
        } else {
            self.asm.dp2(true, dp2::LSRV, result, src, count);
            self.asm.lsl_imm(true, S0, src, 1);
            self.asm.dp2(true, dp2::LSLV, S0, S0, S2);
        }
        self.asm.orr(true, result, result, S0);
        // CF moves to bit `count - 1` or `64 - count`, and the bit of the source
        // at the other one of these positions replaces it.
        self.asm.mov(true, S0, count);
        self.decrement(S0);
        let (inserted, extracted) = if left { (S0, S2) } else { (S2, S0) };
        self.asm.dp2(true, dp2::LSLV, S1, S1, inserted);
        self.asm.orr(true, result, result, S1);
        if needed & CF != 0 {
            self.asm.dp2(true, dp2::LSRV, S0, src, extracted);
            self.set_cf(S0, 0);
        }
        if needed & OF != 0 {
            self.decrement(count);
            self.asm.cbnz(true, count, skip);
            self.emit_rotate_carry_overflow(left, result, src, 64);
        }
        self.end_flag_update(skip, 0);
        self.write_value(shift.dst, result, 64)?;
        self.free_temp(result);
        self.free_temp(count);
        Ok(())
    }

    // ---------------------------------------------------------------------
    // SHLD, SHRD
    // ---------------------------------------------------------------------

    fn emit_double_shift(
        &mut self,
        left: bool,
        shift: &ShiftOperands<'_>,
    ) -> Result<(), LowerError> {
        let bits = shift.bits;
        let x = bits == 64;
        let needed = self.needed_flags(shift.update, AF)?;
        let dst = self.read(shift.base, S0)?;
        let src = self.read(shift.src, S0)?;
        let Some(count) = immediate_count(shift.amount, shift.width) else {
            return self.emit_double_shift_by_register(left, shift, (dst, src), needed);
        };
        if count == 0 || count > bits {
            // The interpreter leaves the operand and the flags alone.
            self.write_value(shift.dst, dst, bits)?;
            return Ok(());
        }
        if count == bits {
            self.asm.zext(S1, src, bits);
        } else if bits >= 32 {
            let (high, low, lsb) = if left {
                (dst, src, bits - count)
            } else {
                (src, dst, count)
            };
            self.asm.extr(x, S1, high, low, lsb);
        } else {
            let (high, low, lsb) = if left {
                (dst, src, bits - count)
            } else {
                (src, dst, count)
            };
            self.asm.ubfx(false, S1, low, 0, bits);
            self.asm.bfi(false, S1, high, bits, bits);
            self.asm.lsr_imm(false, S1, S1, lsb);
        }
        if needed != 0 {
            self.set_nz(S1, bits);
            if needed & CF != 0 {
                self.set_cf(dst, if left { bits - count } else { count - 1 });
            }
            if needed & OF != 0 && count == 1 {
                self.asm.eor(true, S0, S1, dst);
                self.set_of(S0, bits - 1);
            }
        }
        let out = self.write_value(shift.dst, S1, bits)?;
        if needed & PF != 0 {
            self.define_parity(Parity::Reg(out));
        }
        Ok(())
    }

    /// SHLD and SHRD of 16-bit operands by a register. Counts above 16 leave the
    /// operand and the flags alone, as a count of zero does.
    fn emit_narrow_double_shift(
        &mut self,
        left: bool,
        shift: &ShiftOperands<'_>,
        (dst, src): (u8, u8),
        needed: u8,
    ) -> Result<(), LowerError> {
        let count = self.masked_count(shift)?;
        // All ones for a count of up to 16, and zero for a larger one.
        let encoded = self.asm.try_addsub_imm(true, false, false, S1, count, 15);
        debug_assert!(encoded);
        self.asm.lsr_imm(true, S1, S1, 5);
        self.decrement(S1);
        self.asm.and(true, count, count, S1);

        let pair = self.alloc_temp()?;
        let (high, low) = if left { (dst, src) } else { (src, dst) };
        self.asm.ubfx(true, pair, low, 0, 16);
        self.asm.bfi(true, pair, high, 16, 16);
        if left {
            self.asm.dp2(true, dp2::LSLV, S1, pair, count);
            self.asm.lsr_imm(true, S1, S1, 16);
        } else {
            self.asm.dp2(true, dp2::LSRV, S1, pair, count);
        }
        if needed != 0 {
            self.settle_parity();
            self.settle_auxiliary();
            self.want_carry(false);
        }
        self.write_value(shift.dst, S1, 16)?;
        if needed != 0 {
            let skip = self.asm.label();
            self.asm.cbz(true, count, skip);
            self.set_nz(S1, 16);
            if needed & PF != 0 {
                self.asm.mov(false, PF_HOME, S1);
            }
            if needed & OF != 0 {
                let old = if left { 16 } else { 0 };
                self.asm
                    .logic(true, Logic::Eor, false, S1, S1, pair, Shift::Lsr, old);
                self.asm.ubfx(true, S1, S1, 15, 1);
            }
            self.decrement(count);
            if needed & CF != 0 {
                if left {
                    // Bit `32 - count` of the pair, with a 5-bit complement.
                    self.asm.mvn(false, S0, count);
                    self.asm.dp2(false, dp2::LSRV, S0, pair, S0);
                } else {
                    self.asm.dp2(true, dp2::LSRV, S0, pair, count);
                }
                self.set_cf(S0, 0);
            }
            if needed & OF != 0 {
                self.asm.dp2(true, dp2::LSRV, S1, S1, count);
                self.set_of(S1, 0);
            }
            self.end_flag_update(skip, needed);
        }
        self.free_temp(pair);
        self.free_temp(count);
        Ok(())
    }

    fn emit_double_shift_by_register(
        &mut self,
        left: bool,
        shift: &ShiftOperands<'_>,
        (dst, src): (u8, u8),
        needed: u8,
    ) -> Result<(), LowerError> {
        let bits = shift.bits;
        let x = bits == 64;
        if bits < 32 {
            return self.emit_narrow_double_shift(left, shift, (dst, src), needed);
        }
        let count = self.masked_count(shift)?;
        let old = self.alloc_temp()?;
        self.asm.zext(old, dst, bits);
        // Shift the fill by one and by `bits - 1 - count`, which is the
        // complement of the count. A count of zero shifts out all of it.
        self.asm.mvn(false, S1, count);
        let (value_shift, fill_shift) = if left {
            self.asm.lsr_imm(x, S0, src, 1);
            (dp2::LSLV, dp2::LSRV)
        } else {
            self.asm.lsl_imm(x, S0, src, 1);
            (dp2::LSRV, dp2::LSLV)
        };
        self.asm.dp2(x, fill_shift, S0, S0, S1);
        self.asm.dp2(x, value_shift, S1, old, count);
        self.asm.orr(x, S1, S1, S0);
        if needed != 0 {
            self.settle_parity();
            self.settle_auxiliary();
            self.want_carry(false);
        }
        self.write_value(shift.dst, S1, bits)?;
        if needed != 0 {
            let skip = self.asm.label();
            self.asm.cbz(false, count, skip);
            self.set_nz(S1, bits);
            if needed & PF != 0 {
                self.asm.mov(false, PF_HOME, S1);
            }
            if needed & OF != 0 {
                self.asm.eor(true, S1, S1, old);
                self.asm.ubfx(true, S1, S1, bits - 1, 1);
            }
            self.decrement(count);
            if needed & CF != 0 {
                if left {
                    // Bit `bits - count` is bit 0 after a shift by the
                    // complement of `count - 1`, one less than a full turn.
                    self.asm.mvn(false, S0, count);
                    self.asm.dp2(x, dp2::LSRV, S0, old, S0);
                } else {
                    self.asm.dp2(x, dp2::LSRV, S0, old, count);
                }
                self.set_cf(S0, 0);
            }
            if needed & OF != 0 {
                self.asm.dp2(true, dp2::LSRV, S1, S1, count);
                self.set_of(S1, 0);
            }
            self.end_flag_update(skip, needed);
        }
        self.free_temp(old);
        self.free_temp(count);
        Ok(())
    }
}
