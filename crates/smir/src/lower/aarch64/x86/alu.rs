//! Integer arithmetic, logic and register moves.
//!
//! The host sets N, Z, C and V only for 32- and 64-bit operands. An 8- or
//! 16-bit addition or subtraction runs once in the low bits for its value, and
//! once in the top bits of a 32-bit register for its flags.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp, X86OpHint};
use crate::ir::types::{OpWidth, SrcOperand, VReg};
use crate::lower::LowerError;

use super::asm::{Logic, Shift, ZR, cond, dp1};
use super::state::{AF, Auxiliary, CF, Low, MAPPED_GPRS, NZCV, PF, Parity, guest_gpr};
use super::{AF_HOME, RegionEmitter, S0, S1, S2, scalar_bits, unsupported};

/// Second operand of a scalar operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Operand {
    Reg(u8),
    /// An immediate, truncated to the operand size.
    Imm(u64),
}

impl Operand {
    fn low(self) -> Low {
        match self {
            Operand::Reg(reg) => Low::Reg(reg),
            Operand::Imm(imm) => Low::Imm(imm as u8 & 0x1f),
        }
    }
}

/// Whether two operations are a conditional move that clears the upper half
/// of its 64-bit register in either case.
pub(super) fn is_cmov32(first: &SmirOp, second: &SmirOp) -> bool {
    let OpKind::CMove {
        dst: moved,
        width: OpWidth::W32,
        ..
    } = &first.kind
    else {
        return false;
    };
    matches!(
        &second.kind,
        OpKind::ZeroExtend {
            dst,
            src,
            from_width: OpWidth::W32,
            to_width: OpWidth::W64,
        } if dst == moved && src == moved
    )
}

fn truncate(value: u64, bits: u32) -> u64 {
    if bits == 64 {
        value
    } else {
        value & ((1 << bits) - 1)
    }
}

impl RegionEmitter<'_> {
    // ---------------------------------------------------------------------
    // Operands and flag needs
    // ---------------------------------------------------------------------

    pub(super) fn operand(
        &mut self,
        operand: &SrcOperand,
        bits: u32,
        scratch: u8,
    ) -> Result<Operand, LowerError> {
        match operand {
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => {
                Ok(Operand::Imm(truncate(*value as u64, bits)))
            }
            SrcOperand::Reg(VReg::Imm(value)) => Ok(Operand::Imm(truncate(*value as u64, bits))),
            SrcOperand::Reg(reg) => Ok(Operand::Reg(self.read(*reg, scratch)?)),
            operand => Err(unsupported(format!("scalar operand {operand:?}"))),
        }
    }

    /// Register that holds an operand. Zero stays in the zero register.
    pub(super) fn operand_register(&mut self, operand: Operand, scratch: u8) -> u8 {
        match operand {
            Operand::Reg(reg) => reg,
            Operand::Imm(0) => ZR,
            Operand::Imm(value) => {
                self.asm.movi(scratch, value);
                scratch
            }
        }
    }

    /// Like [`Self::read`], but never names the zero register, which the
    /// immediate forms of ADD and SUB interpret as the stack pointer.
    fn read_nonzero(&mut self, reg: VReg, scratch: u8) -> Result<u8, LowerError> {
        if let VReg::Imm(value) = reg {
            self.asm.movi(scratch, value as u64);
            return Ok(scratch);
        }
        self.read(reg, scratch)
    }

    /// Flags of `update` that something reads. Fails if the operation writes
    /// flags and a live one is neither in `update` nor in `kept`, the flags
    /// that the emitted code leaves alone.
    pub(super) fn needed_flags(&self, update: &FlagUpdate, kept: u8) -> Result<u8, LowerError> {
        let set = update.as_set().0;
        let needed = set & !kept & self.insn.live_after;
        if needed != 0 && self.insn.live_after & !set & !kept != 0 {
            return Err(unsupported("partial flag update"));
        }
        Ok(needed)
    }

    // ---------------------------------------------------------------------
    // Auxiliary carry
    // ---------------------------------------------------------------------

    /// Prepare AF for `out = a + b` or `out = a - b` before `out` changes.
    /// Returns how AF follows from the registers afterwards, or `None` if
    /// [`Self::finish_auxiliary`] has to complete it.
    #[allow(clippy::too_many_arguments)]
    fn prepare_auxiliary(
        &mut self,
        needed: u8,
        subtract: bool,
        carry: bool,
        a: Low,
        b: Low,
        out: u8,
    ) -> Option<Auxiliary> {
        if needed & AF == 0 {
            return Some(Auxiliary::Home);
        }
        let result = Low::Reg(out);
        let replaces = (a == result, b == result);
        let known = match replaces {
            (false, false) => Some(Auxiliary::Xor { a, b, r: out }),
            _ if carry => None,
            (true, true) if subtract => Some(Auxiliary::Known(false)),
            // The equal operands cancel each other.
            (true, true) => Some(Auxiliary::Xor {
                a: Low::Imm(0),
                b: Low::Imm(0),
                r: out,
            }),
            (true, false) if subtract => Some(Auxiliary::Sub { r: out, b }),
            (true, false) => Some(Auxiliary::Add { r: out, b }),
            (false, true) if subtract => None,
            (false, true) => Some(Auxiliary::Add { r: out, b: a }),
        };
        if known.is_none() {
            self.asm_eor_low(AF_HOME, a, b);
        }
        known
    }

    /// `rd = a ^ b`, of which only bit 4 matters.
    fn asm_eor_low(&mut self, rd: u8, a: Low, b: Low) {
        let (reg, other) = match (a, b) {
            (Low::Reg(reg), other) | (other, Low::Reg(reg)) => (reg, other),
            (Low::Imm(a), Low::Imm(b)) => {
                self.asm.movi(rd, u64::from(a ^ b));
                return;
            }
        };
        match other {
            Low::Reg(other) => self.asm.eor(false, rd, reg, other),
            Low::Imm(imm) if imm & 0x10 != 0 => {
                let encoded = self.asm.try_logic_imm(false, Logic::Eor, rd, reg, 0x10);
                debug_assert!(encoded);
            }
            Low::Imm(_) => self.asm.mov(false, rd, reg),
        }
    }

    fn finish_auxiliary(&mut self, prepared: Option<Auxiliary>, out: u8) {
        let auxiliary = prepared.unwrap_or_else(|| {
            self.asm.eor(false, AF_HOME, AF_HOME, out);
            Auxiliary::Home
        });
        self.define_auxiliary(auxiliary);
    }

    /// Register that receives a result which only the flags need.
    fn flag_result(&mut self) -> Result<u8, LowerError> {
        if self.wants(PF | AF) {
            self.alloc_temp()
        } else {
            Ok(ZR)
        }
    }

    // ---------------------------------------------------------------------
    // Addition and subtraction
    // ---------------------------------------------------------------------

    fn emit_add_sub(
        &mut self,
        subtract: bool,
        dst: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        update: &FlagUpdate,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        let a = self.read_nonzero(src1, S0)?;
        let b = self.operand(src2, bits, S1)?;
        self.emit_sum_of(subtract, dst, a, b, bits, update)
    }

    /// Add or subtract host registers. `a` must not be the zero register.
    pub(super) fn emit_sum_of(
        &mut self,
        subtract: bool,
        dst: Option<VReg>,
        a: u8,
        b: Operand,
        bits: u32,
        update: &FlagUpdate,
    ) -> Result<(), LowerError> {
        let needed = self.needed_flags(update, 0)?;
        if bits < 32 {
            return self.emit_narrow_add_sub(subtract, dst, a, b, bits, needed);
        }
        let x = bits == 64;
        if needed == 0 {
            if let Some(dst) = dst {
                let out = self.write(dst)?;
                self.emit_sum(x, subtract, false, out, a, b);
            }
            return Ok(());
        }
        let out = match dst {
            Some(dst) => self.write(dst)?,
            None => self.flag_result()?,
        };
        let auxiliary = self.prepare_auxiliary(needed, subtract, false, Low::Reg(a), b.low(), out);
        self.emit_sum(x, subtract, true, out, a, b);
        self.define_carry(subtract);
        self.define_parity(Parity::Reg(out));
        self.finish_auxiliary(auxiliary, out);
        Ok(())
    }

    /// `out = a + b` or `out = a - b`, setting NZCV when `s` is set. `S1` is
    /// free unless it holds `b`.
    fn emit_sum(&mut self, x: bool, subtract: bool, s: bool, out: u8, a: u8, b: Operand) {
        let imm = match b {
            Operand::Reg(b) => {
                self.asm.addsub(x, subtract, s, out, a, b, 0);
                return;
            }
            Operand::Imm(imm) => imm,
        };
        if self.asm.try_addsub_imm(x, subtract, s, out, a, imm) {
            return;
        }
        // Subtracting -k and adding k produce the same value and flags unless
        // k is zero, which has an encoding above.
        let negated = if x {
            imm.wrapping_neg()
        } else {
            u64::from((imm as u32).wrapping_neg())
        };
        if self.asm.try_addsub_imm(x, !subtract, s, out, a, negated) {
            return;
        }
        self.asm.movi(S1, imm);
        self.asm.addsub(x, subtract, s, out, a, S1, 0);
    }

    fn emit_narrow_add_sub(
        &mut self,
        subtract: bool,
        dst: Option<VReg>,
        a: u8,
        b: Operand,
        bits: u32,
        needed: u8,
    ) -> Result<(), LowerError> {
        if dst.is_none() && b == Operand::Imm(0) && a != S0 {
            // A comparison with zero has no carry and leaves the value as its result, so
            // it has the flags of TEST. S0 could change before something reads PF.
            if needed & NZCV != 0 {
                self.set_nz(a, bits);
            }
            self.define_logic_parity(needed, a);
            return Ok(());
        }
        if needed & NZCV != 0 {
            self.emit_narrow_flags(subtract, a, b, bits);
            self.define_carry(subtract);
        }
        let Some(dst) = dst else {
            if self.wants(PF | AF) {
                let out = self.alloc_temp()?;
                let b_low = b.low();
                self.emit_sum(false, subtract, false, out, a, b);
                self.define_parity(Parity::Reg(out));
                self.define_auxiliary(Auxiliary::Xor {
                    a: Low::Reg(a),
                    b: b_low,
                    r: out,
                });
            }
            return Ok(());
        };
        if needed == 0 {
            self.emit_sum(false, subtract, false, S0, a, b);
            self.write_narrow(dst, S0, 0, bits)?;
            return Ok(());
        }
        let out = self.narrow_destination(dst)?;
        let auxiliary = self.prepare_auxiliary(needed, subtract, false, Low::Reg(a), b.low(), out);
        self.emit_sum(false, subtract, false, S0, a, b);
        let out = self.write_narrow(dst, S0, 0, bits)?;
        self.define_parity(Parity::Reg(out));
        self.finish_auxiliary(auxiliary, out);
        Ok(())
    }

    /// Register that [`Self::write_narrow`] is going to write for `dst`.
    fn narrow_destination(&mut self, dst: VReg) -> Result<u8, LowerError> {
        match guest_gpr(dst) {
            Some(guest) if guest >= MAPPED_GPRS || !self.writes_deferred() => self.guest_reg(guest),
            Some(_) => Err(unsupported("flags of a deferred narrow result")),
            None => self.write(dst),
        }
    }

    /// Set NZCV as an 8- or 16-bit addition or subtraction does. Keeps `S1`
    /// unless `b` is an immediate.
    fn emit_narrow_flags(&mut self, subtract: bool, a: u8, b: Operand, bits: u32) {
        let shift = 32 - bits;
        let (b, b_shift) = match b {
            Operand::Reg(b) => (b, shift),
            Operand::Imm(0) => (ZR, 0),
            Operand::Imm(imm) => {
                self.asm.movi(S1, imm << shift);
                (S1, 0)
            }
        };
        self.asm.lsl_imm(false, S2, a, shift);
        self.asm.addsub(false, subtract, true, ZR, S2, b, b_shift);
    }

    /// `out = a + b + CF` or `out = a - b - CF`.
    fn emit_add_sub_carry(
        &mut self,
        subtract: bool,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        update: &FlagUpdate,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        let needed = self.needed_flags(update, 0)?;
        let a = self.read(src1, S0)?;
        let operand = self.operand(src2, bits, S1)?;
        if bits < 32 {
            return self.emit_narrow_carry(subtract, dst, a, operand, bits, needed);
        }
        let x = bits == 64;
        let b = self.operand_register(operand, S1);
        // The host subtracts NOT C, x86 subtracts CF.
        self.want_carry(subtract);
        let out = self.write(dst)?;
        let b_low = operand.low();
        let auxiliary = self.prepare_auxiliary(needed, subtract, true, Low::Reg(a), b_low, out);
        self.asm.addsub_carry(x, subtract, needed != 0, out, a, b);
        if needed != 0 {
            self.define_carry(subtract);
            self.define_parity(Parity::Reg(out));
            self.finish_auxiliary(auxiliary, out);
        }
        Ok(())
    }

    fn emit_narrow_carry(
        &mut self,
        subtract: bool,
        dst: VReg,
        a: u8,
        b: Operand,
        bits: u32,
        needed: u8,
    ) -> Result<(), LowerError> {
        let sum = self.alloc_temp()?;
        if needed & AF != 0 {
            self.asm_eor_low(AF_HOME, Low::Reg(a), b.low());
        }
        self.asm.ubfx(false, S0, a, 0, bits);
        match b {
            Operand::Reg(b) => self.asm.ubfx(false, S1, b, 0, bits),
            Operand::Imm(imm) => self.asm.movi(S1, imm),
        }
        self.emit_carry_value(S2);
        self.asm.addsub(false, subtract, false, sum, S0, S1, 0);
        self.asm.addsub(false, subtract, false, sum, sum, S2, 0);
        if needed & NZCV != 0 {
            // Signed overflow: the result differs in sign from both operands of
            // an addition, or from a minuend that the subtrahend differs from.
            if subtract {
                self.asm.eor(false, S1, S1, S0);
            } else {
                self.asm.eor(false, S1, S1, sum);
            }
            self.asm.eor(false, S0, S0, sum);
            self.asm.and(false, S0, S0, S1);
            self.set_nz(sum, bits);
            self.set_cf(sum, bits);
            self.set_of(S0, bits - 1);
        }
        self.write_narrow(dst, sum, 0, bits)?;
        if needed != 0 {
            self.define_parity(Parity::Reg(sum));
            let auxiliary = (needed & AF == 0).then_some(Auxiliary::Home);
            self.finish_auxiliary(auxiliary, sum);
        }
        Ok(())
    }

    /// Write CF to `rd` as 0 or 1.
    pub(super) fn emit_carry_value(&mut self, rd: u8) {
        let condition = if self.state.carry_inverted {
            cond::CC
        } else {
            cond::CS
        };
        self.asm.cset(rd, condition);
    }

    /// INC and DEC, which leave CF alone.
    fn emit_step(
        &mut self,
        decrement: bool,
        dst: VReg,
        src: VReg,
        width: OpWidth,
        update: &FlagUpdate,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        let a = self.read_nonzero(src, S0)?;
        let one = Operand::Imm(1);
        let set = update.as_set().0 & !CF;
        let needed = set & self.insn.live_after;
        if needed != 0 && self.insn.live_after & !set & !CF != 0 {
            return Err(unsupported("partial flag update"));
        }
        let sets_nzcv = needed & NZCV != 0;
        let keeps_carry = sets_nzcv && self.wants(CF);
        if keeps_carry {
            self.save_carry(S1);
        }
        if bits >= 32 {
            let x = bits == 64;
            let out = self.write(dst)?;
            let (a_low, b_low) = (Low::Reg(a), one.low());
            let auxiliary = self.prepare_auxiliary(needed, decrement, false, a_low, b_low, out);
            self.emit_sum(x, decrement, sets_nzcv, out, a, one);
            if keeps_carry {
                self.restore_carry(S1);
            }
            if needed != 0 {
                self.define_parity(Parity::Reg(out));
                self.finish_auxiliary(auxiliary, out);
            }
            return Ok(());
        }
        if sets_nzcv {
            let shift = 32 - bits;
            self.asm.lsl_imm(false, S2, a, shift);
            // `a` may be in S0, which the sum below still reads.
            let step = self.alloc_temp()?;
            self.asm.movi(step, 1 << shift);
            self.asm.addsub(false, decrement, true, ZR, S2, step, 0);
            self.free_temp(step);
            if keeps_carry {
                self.restore_carry(S1);
            }
        }
        if needed == 0 {
            self.emit_sum(false, decrement, false, S0, a, one);
            self.write_narrow(dst, S0, 0, bits)?;
            return Ok(());
        }
        let out = self.narrow_destination(dst)?;
        let (a_low, b_low) = (Low::Reg(a), one.low());
        let auxiliary = self.prepare_auxiliary(needed, decrement, false, a_low, b_low, out);
        self.emit_sum(false, decrement, false, S0, a, one);
        let out = self.write_narrow(dst, S0, 0, bits)?;
        self.define_parity(Parity::Reg(out));
        self.finish_auxiliary(auxiliary, out);
        Ok(())
    }

    fn emit_neg(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
        update: &FlagUpdate,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        let needed = self.needed_flags(update, 0)?;
        let a = self.read(src, S0)?;
        let out = if bits >= 32 {
            let out = self.write(dst)?;
            self.asm
                .addsub(bits == 64, true, needed != 0, out, ZR, a, 0);
            out
        } else {
            if needed != 0 {
                self.asm.addsub(false, true, true, ZR, ZR, a, 32 - bits);
            }
            self.asm.sub(false, S0, ZR, a);
            self.write_narrow(dst, S0, 0, bits)?
        };
        if needed != 0 {
            self.define_carry(true);
            self.define_parity(Parity::Reg(out));
            self.define_auxiliary(Auxiliary::Neg { r: out });
        }
        Ok(())
    }

    // ---------------------------------------------------------------------
    // Logic
    // ---------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn emit_logic(
        &mut self,
        op: Logic,
        invert: bool,
        dst: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        update: &FlagUpdate,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        let x = bits == 64;
        // ANDN leaves PF and AF alone.
        let kept = if invert { PF | AF } else { 0 };
        let needed = self.needed_flags(update, kept)?;
        let a = self.read(src1, S0)?;
        let mut b = self.operand(src2, bits, S1)?;
        if invert && let Operand::Imm(imm) = b {
            b = Operand::Imm(truncate(!imm, bits));
        }
        let invert = invert && matches!(b, Operand::Reg(_));

        let same = b == Operand::Reg(a) && !invert;
        let zeroes = op == Logic::Eor && same;
        // `a & a` and `a | a` are `a`.
        let keeps = same && !zeroes;

        let out = if zeroes {
            if let Some(dst) = dst {
                if bits < 32 {
                    self.write_narrow(dst, ZR, 0, bits)?;
                } else {
                    let out = self.write(dst)?;
                    self.asm.movi(out, 0);
                }
            }
            ZR
        } else if keeps && dst.is_none() {
            a
        } else {
            // With a small enough mask an AND also clears the bits above the
            // operand, so that the host sets N and Z.
            let masked =
                matches!(b, Operand::Imm(imm) if op == Logic::And && imm >> (bits - 1) == 0);
            if needed & NZCV != 0 && op == Logic::And && (bits >= 32 || masked) {
                let out = match dst {
                    Some(dst) if bits >= 32 => self.write(dst)?,
                    Some(_) => S0,
                    None if self.wants(PF) => self.alloc_temp()?,
                    None => ZR,
                };
                self.emit_logic_operand(x, Logic::Ands, invert, out, a, b);
                self.define_carry(false);
                let out = match dst {
                    Some(dst) if bits < 32 => self.write_narrow(dst, S0, 0, bits)?,
                    _ => out,
                };
                self.define_logic_parity(needed, out);
                return Ok(());
            }
            match dst {
                Some(dst) if bits >= 32 => {
                    let out = self.write(dst)?;
                    self.emit_logic_operand(x, op, invert, out, a, b);
                    out
                }
                Some(dst) => {
                    self.emit_logic_operand(false, op, invert, S0, a, b);
                    self.write_narrow(dst, S0, 0, bits)?
                }
                None if needed == 0 => return Ok(()),
                None => {
                    let out = if self.wants(PF) {
                        self.alloc_temp()?
                    } else {
                        S0
                    };
                    self.emit_logic_operand(x, op, invert, out, a, b);
                    out
                }
            }
        };
        if needed & NZCV != 0 {
            self.set_nz(out, bits);
        }
        if zeroes && needed & PF != 0 {
            self.define_parity(Parity::Known(true));
            self.define_auxiliary(Auxiliary::Known(false));
        } else {
            self.define_logic_parity(needed, out);
        }
        Ok(())
    }

    fn define_logic_parity(&mut self, needed: u8, out: u8) {
        if needed & PF != 0 {
            self.define_parity(Parity::Reg(out));
        }
        if needed & AF != 0 {
            self.define_auxiliary(Auxiliary::Known(false));
        }
    }

    fn emit_logic_operand(&mut self, x: bool, op: Logic, invert: bool, out: u8, a: u8, b: Operand) {
        match b {
            Operand::Reg(b) => self.asm.logic(x, op, invert, out, a, b, Shift::Lsl, 0),
            Operand::Imm(imm) => {
                // Register 31 names the stack pointer in the immediate forms
                // that set no flags, but `out` is then a real register.
                self.asm.logic_imm(x, op, out, a, imm, S1);
            }
        }
    }

    // ---------------------------------------------------------------------
    // Moves and extensions
    // ---------------------------------------------------------------------

    fn emit_mov(&mut self, dst: VReg, src: &SrcOperand, width: OpWidth) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        match self.operand(src, bits, S0)? {
            Operand::Imm(imm) if bits < 32 && guest_gpr(dst).is_some() => {
                let reg = self.operand_register(Operand::Imm(imm), S0);
                self.write_narrow(dst, reg, 0, bits)?;
            }
            Operand::Imm(imm) => {
                let out = self.write(dst)?;
                self.asm.movi(out, imm);
            }
            Operand::Reg(reg) => {
                self.write_value(dst, reg, bits)?;
            }
        }
        Ok(())
    }

    /// Extend `src` from `from` bits and write `to` bits.
    fn emit_extend(
        &mut self,
        signed: bool,
        high_byte: bool,
        (dst, src): (VReg, VReg),
        (from, to): (OpWidth, OpWidth),
    ) -> Result<(), LowerError> {
        let (from, to) = (scalar_bits(from)?, scalar_bits(to)?);
        let reg = self.read(src, S0)?;
        let lsb = if high_byte { 8 } else { 0 };
        let out = if to < 32 { S0 } else { self.write(dst)? };
        if from >= to {
            self.asm.zext(out, reg, to);
        } else if signed {
            self.asm.sbfx(to == 64, out, reg, lsb, from);
        } else {
            self.asm.ubfx(true, out, reg, lsb, from);
        }
        if to < 32 {
            self.write_narrow(dst, S0, 0, to)?;
        }
        Ok(())
    }

    fn emit_bswap(&mut self, dst: VReg, src: VReg, width: OpWidth) -> Result<(), LowerError> {
        let reg = self.read(src, S0)?;
        match scalar_bits(width)? {
            64 => {
                let out = self.write(dst)?;
                self.asm.dp1(true, dp1::REV_X, out, reg);
            }
            32 => {
                let out = self.write(dst)?;
                self.asm.dp1(false, dp1::REV_W, out, reg);
            }
            16 => {
                self.asm.dp1(false, dp1::REV16, S0, reg);
                self.write_narrow(dst, S0, 0, 16)?;
            }
            bits => return Err(unsupported(format!("{bits}-bit byte swap"))),
        }
        Ok(())
    }

    // ---------------------------------------------------------------------
    // Dispatch
    // ---------------------------------------------------------------------

    pub(super) fn emit_alu(&mut self, ops: &[SmirOp]) -> Result<bool, LowerError> {
        let op = &ops[0];
        if self.emit_condition(&op.kind, ops.len() == 2)? {
            return Ok(true);
        }
        match &op.kind {
            OpKind::Nop => {}
            OpKind::Add {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.emit_add_sub(false, Some(*dst), *src1, src2, *width, flags)?,
            OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.emit_add_sub(true, Some(*dst), *src1, src2, *width, flags)?,
            OpKind::Cmp { src1, src2, width } => {
                self.emit_add_sub(true, None, *src1, src2, *width, &FlagUpdate::All)?;
            }
            OpKind::Adc {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.emit_add_sub_carry(false, *dst, *src1, src2, *width, flags)?,
            OpKind::Sbb {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.emit_add_sub_carry(true, *dst, *src1, src2, *width, flags)?,
            OpKind::Inc {
                dst,
                src,
                width,
                flags,
            } => self.emit_step(false, *dst, *src, *width, flags)?,
            OpKind::Dec {
                dst,
                src,
                width,
                flags,
            } => self.emit_step(true, *dst, *src, *width, flags)?,
            OpKind::Neg {
                dst,
                src,
                width,
                flags,
            } => self.emit_neg(*dst, *src, *width, flags)?,
            OpKind::And {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.emit_logic(Logic::And, false, Some(*dst), *src1, src2, *width, flags)?,
            OpKind::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.emit_logic(Logic::Orr, false, Some(*dst), *src1, src2, *width, flags)?,
            OpKind::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.emit_logic(Logic::Eor, false, Some(*dst), *src1, src2, *width, flags)?,
            OpKind::AndNot {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.emit_logic(Logic::And, true, Some(*dst), *src1, src2, *width, flags)?,
            OpKind::Test { src1, src2, width } => {
                let update = FlagUpdate::All;
                self.emit_logic(Logic::And, false, None, *src1, src2, *width, &update)?;
            }
            OpKind::Not { dst, src, width } => {
                let bits = scalar_bits(*width)?;
                let reg = self.read(*src, S0)?;
                if bits < 32 {
                    self.asm.mvn(false, S0, reg);
                    self.write_narrow(*dst, S0, 0, bits)?;
                } else {
                    let out = self.write(*dst)?;
                    self.asm.mvn(bits == 64, out, reg);
                }
            }
            OpKind::Mov { dst, src, width } => self.emit_mov(*dst, src, *width)?,
            OpKind::ZeroExtend {
                dst,
                src,
                from_width,
                to_width,
            } => {
                let high = matches!(op.x86_hint, Some(X86OpHint::LegacyHighByteReg));
                self.emit_extend(false, high, (*dst, *src), (*from_width, *to_width))?;
            }
            OpKind::SignExtend {
                dst,
                src,
                from_width,
                to_width,
            } => {
                let high = matches!(op.x86_hint, Some(X86OpHint::LegacyHighByteReg));
                self.emit_extend(true, high, (*dst, *src), (*from_width, *to_width))?;
            }
            OpKind::Truncate {
                dst, src, to_width, ..
            } => {
                let bits = scalar_bits(*to_width)?;
                let reg = self.read(*src, S0)?;
                self.write_value(*dst, reg, bits)?;
            }
            OpKind::Cwd { dst, src, width } => {
                let bits = scalar_bits(*width)?;
                let reg = self.read(*src, S0)?;
                self.asm.sbfx(true, S0, reg, bits - 1, 1);
                self.write_value(*dst, S0, bits)?;
            }
            OpKind::Bfi {
                dst,
                dst_in,
                src,
                lsb,
                width_bits,
                op_width: OpWidth::W64,
            } if dst == dst_in && guest_gpr(*dst).is_some() => {
                let reg = self.read(*src, S0)?;
                let out = self.write_partial(*dst)?;
                self.asm
                    .bfi(true, out, reg, u32::from(*lsb), u32::from(*width_bits));
            }
            OpKind::Bswap { dst, src, width } => self.emit_bswap(*dst, *src, *width)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}
