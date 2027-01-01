//! Bit tests, scans, counts and the BMI, TBM and ADX groups.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp, X86AdxKind, X86BlsKind, X86CountKind, X86TbmKind};
use crate::ir::types::{OpWidth, SrcOperand, VReg};
use crate::lower::LowerError;

use super::alu::Operand;
use super::asm::{Asm, Logic, Shift, ZR, cond, dp1, dp2, nzcv_bit};
use super::state::{AF, ALL, Auxiliary, CF, NZCV, OF, PF, Parity, SF, ZF};
use super::{RegionEmitter, S0, S1, S2, scalar_bits, unsupported};

/// What a bit test does to the selected bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BitUpdate {
    Set,
    Reset,
    Complement,
}

impl RegionEmitter<'_> {
    pub(super) fn emit_bits(&mut self, op: &SmirOp) -> Result<bool, LowerError> {
        match &op.kind {
            OpKind::Bt { src, index, width } => {
                self.emit_bit_test(None, *src, index, *width)?;
            }
            OpKind::Bts {
                dst,
                src,
                index,
                width,
            } => self.emit_bit_test(Some((*dst, BitUpdate::Set)), *src, index, *width)?,
            OpKind::Btr {
                dst,
                src,
                index,
                width,
            } => self.emit_bit_test(Some((*dst, BitUpdate::Reset)), *src, index, *width)?,
            OpKind::Btc {
                dst,
                src,
                index,
                width,
            } => self.emit_bit_test(Some((*dst, BitUpdate::Complement)), *src, index, *width)?,
            OpKind::Bsf {
                dst,
                src,
                width,
                flags,
            } => self.emit_bit_scan(false, *dst, *src, *width, flags)?,
            OpKind::Bsr {
                dst,
                src,
                width,
                flags,
            } => self.emit_bit_scan(true, *dst, *src, *width, flags)?,
            OpKind::X86Count {
                dst,
                src,
                width,
                kind,
                flags,
            } => self.emit_count(*kind, *dst, *src, *width, flags)?,
            OpKind::X86Bls {
                dst,
                src,
                width,
                kind,
                flags,
            } => self.emit_lowest_bit(*kind, *dst, *src, *width, flags)?,
            OpKind::X86Tbm {
                dst,
                src,
                width,
                kind,
                flags,
            } => self.emit_trailing_bits(*kind, *dst, *src, *width, flags)?,
            OpKind::Bzhi {
                dst,
                src,
                index,
                width,
                flags,
            } => self.emit_bzhi(*dst, *src, *index, *width, flags)?,
            OpKind::Bextr {
                dst,
                src,
                control,
                width,
                flags,
            } => self.emit_bextr(*dst, *src, *control, *width, flags)?,
            OpKind::Pdep {
                dst,
                src,
                mask,
                width,
            } => self.emit_deposit_bits(*dst, *src, *mask, *width)?,
            OpKind::Pext {
                dst,
                src,
                mask,
                width,
            } => self.emit_extract_bits(*dst, *src, *mask, *width)?,
            OpKind::X86Adx {
                dst,
                src1,
                src2,
                width,
                kind,
                flags,
            } => self.emit_adx(*kind, *dst, (*src1, *src2), *width, flags)?,
            OpKind::Crc32C {
                dst,
                crc,
                data,
                data_width,
            } => {
                if !self.asm.has_crc32() {
                    return Err(unsupported("CRC32 on a host without FEAT_CRC32"));
                }
                let size = scalar_bits(*data_width)?.trailing_zeros() - 3;
                let crc = self.read(*crc, S0)?;
                let data = self.read(*data, S1)?;
                let out = self.write(*dst)?;
                self.asm.dp2(size == 3, dp2::CRC32CB + size, out, crc, data);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    // ---------------------------------------------------------------------
    // Bit tests and scans
    // ---------------------------------------------------------------------

    fn emit_bit_test(
        &mut self,
        update: Option<(VReg, BitUpdate)>,
        src: VReg,
        index: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        let x = bits == 64;
        let value = self.read(src, S0)?;
        let carry = self.wants(CF);
        match self.operand(index, 64, S1)? {
            Operand::Imm(index) => {
                let bit = index as u32 & (bits - 1);
                if carry {
                    self.set_cf(value, bit);
                }
                let Some((dst, update)) = update else {
                    return Ok(());
                };
                let mask = 1u64 << bit;
                let (op, imm) = match update {
                    BitUpdate::Set => (Logic::Orr, mask),
                    BitUpdate::Reset => (Logic::And, !mask),
                    BitUpdate::Complement => (Logic::Eor, mask),
                };
                let out = if bits < 32 { S0 } else { self.write(dst)? };
                self.asm.logic_imm(x, op, out, value, imm, S2);
                if bits < 32 {
                    self.write_narrow(dst, S0, 0, bits)?;
                }
            }
            Operand::Reg(index) => {
                let mut index = index;
                if bits < 32 {
                    let mask = u64::from(bits - 1);
                    let encoded = self.asm.try_logic_imm(false, Logic::And, S1, index, mask);
                    debug_assert!(encoded);
                    index = S1;
                }
                if carry {
                    let source = self.alloc_temp()?;
                    self.asm.dp2(x, dp2::LSRV, source, value, index);
                    self.set_cf(source, 0);
                    self.free_temp(source);
                }
                let Some((dst, update)) = update else {
                    return Ok(());
                };
                self.asm.movi(S2, 1);
                self.asm.dp2(x, dp2::LSLV, S1, S2, index);
                let (op, invert) = match update {
                    BitUpdate::Set => (Logic::Orr, false),
                    BitUpdate::Reset => (Logic::And, true),
                    BitUpdate::Complement => (Logic::Eor, false),
                };
                let out = if bits < 32 { S0 } else { self.write(dst)? };
                self.asm.logic(x, op, invert, out, value, S1, Shift::Lsl, 0);
                if bits < 32 {
                    self.write_narrow(dst, S0, 0, bits)?;
                }
            }
        }
        Ok(())
    }

    /// BSF and BSR. A zero source sets ZF and leaves the destination alone.
    fn emit_bit_scan(
        &mut self,
        reverse: bool,
        dst: VReg,
        src: VReg,
        width: OpWidth,
        update: &FlagUpdate,
    ) -> Result<(), LowerError> {
        if update.as_set().0 != ZF {
            return Err(unsupported("bit scan with other flags than ZF"));
        }
        let bits = scalar_bits(width)?;
        let x = bits == 64;
        let mut value = self.read(src, S0)?;
        if bits < 32 {
            self.asm.ubfx(false, S0, value, 0, bits);
            value = S0;
        }
        let old = self.read(dst, S0)?;
        if reverse {
            self.asm.dp1(x, dp1::CLZ, S0, value);
        } else {
            self.asm.dp1(x, dp1::RBIT, S0, value);
            self.asm.dp1(x, dp1::CLZ, S0, S0);
        }
        let size: u32 = if x { 64 } else { 32 };
        self.set_zf(S0, size.trailing_zeros());
        if reverse {
            // The index is 31 or 63 minus the count.
            let encoded = self
                .asm
                .try_logic_imm(x, Logic::Eor, S0, S0, u64::from(size - 1));
            debug_assert!(encoded);
        }
        if bits < 32 {
            self.asm.csel(true, S0, old, S0, cond::EQ);
            self.write_narrow(dst, S0, 0, bits)?;
        } else {
            let out = self.write(dst)?;
            self.asm.csel(true, out, old, S0, cond::EQ);
        }
        Ok(())
    }

    fn emit_count(
        &mut self,
        kind: X86CountKind,
        dst: VReg,
        src: VReg,
        width: OpWidth,
        update: &FlagUpdate,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        let x = bits == 64;
        let value = self.read(src, S0)?;
        if kind == X86CountKind::Popcnt {
            let needed = self.needed_flags(update, 0)?;
            self.asm.zext(S0, value, bits);
            // V16 to V31 hold no guest state between operations.
            self.asm.popcount(S0, S0);
            if needed != 0 {
                self.set_nz(S0, 32);
                self.define_parity(Parity::Known(false));
                self.define_auxiliary(Auxiliary::Known(false));
            }
            self.write_value(dst, S0, bits)?;
            return Ok(());
        }
        let needed = self.needed_flags(update, ALL & !(CF | ZF))?;
        let leading = kind == X86CountKind::Lzcnt;
        if needed & ZF != 0 {
            // The count is zero if the first bit is set.
            self.set_zf(value, if leading { bits - 1 } else { 0 });
        }
        if leading {
            let mut value = value;
            if bits < 32 {
                // Set the bits below the operand to stop the count there.
                self.asm.lsl_imm(false, S0, value, 32 - bits);
                let below = (1u64 << (32 - bits)) - 1;
                let encoded =
                    self.asm
                        .try_logic_imm(false, Logic::Orr, S0, S0, below ^ (below >> 1));
                debug_assert!(encoded);
                value = S0;
            }
            self.asm.dp1(x, dp1::CLZ, S0, value);
        } else {
            let mut value = value;
            if bits < 32 {
                let encoded = self
                    .asm
                    .try_logic_imm(false, Logic::Orr, S0, value, 1 << bits);
                debug_assert!(encoded);
                value = S0;
            }
            self.asm.dp1(x, dp1::RBIT, S0, value);
            self.asm.dp1(x, dp1::CLZ, S0, S0);
        }
        if needed & CF != 0 {
            self.set_cf(S0, bits.trailing_zeros());
        }
        self.write_value(dst, S0, bits)?;
        Ok(())
    }

    // ---------------------------------------------------------------------
    // BMI, TBM and ADX
    // ---------------------------------------------------------------------

    /// BLSR, BLSMSK and BLSI.
    fn emit_lowest_bit(
        &mut self,
        kind: X86BlsKind,
        dst: VReg,
        src: VReg,
        width: OpWidth,
        update: &FlagUpdate,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        if bits < 32 {
            return Err(unsupported("narrow BMI operation"));
        }
        let x = bits == 64;
        let needed = self.needed_flags(update, PF | AF)?;
        let value = self.read_general(src, S0)?;
        if kind == X86BlsKind::Blsi {
            self.asm.sub(x, S1, ZR, value);
            self.asm.and(x, S1, S1, value);
        } else {
            let encoded = self.asm.try_addsub_imm(x, true, false, S1, value, 1);
            debug_assert!(encoded);
            if kind == X86BlsKind::Blsr {
                self.asm.and(x, S1, S1, value);
            } else {
                self.asm.eor(x, S1, S1, value);
            }
        }
        if needed != 0 {
            self.set_nz(S1, bits);
        }
        if needed & CF != 0 {
            if kind == X86BlsKind::Blsi {
                self.asm.cset(S0, cond::NE);
                self.set_cf(S0, 0);
            } else {
                // The leading zeros of a zero operand are its size.
                self.asm.dp1(x, dp1::CLZ, S0, value);
                self.set_cf(S0, bits.trailing_zeros());
            }
        }
        let out = self.write(dst)?;
        self.asm.mov(x, out, S1);
        Ok(())
    }

    /// The TBM group, which combines the source with its successor or its
    /// predecessor. CF is the carry or the borrow of that step.
    fn emit_trailing_bits(
        &mut self,
        kind: X86TbmKind,
        dst: VReg,
        src: VReg,
        width: OpWidth,
        update: &FlagUpdate,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        if bits < 32 {
            return Err(unsupported("narrow TBM operation"));
        }
        let x = bits == 64;
        let needed = self.needed_flags(update, PF | AF)?;
        let value = self.read_general(src, S0)?;
        let decrement = matches!(
            kind,
            X86TbmKind::Blsfill | X86TbmKind::Blsic | X86TbmKind::Tzmsk
        );
        let encoded = self.asm.try_addsub_imm(x, decrement, false, S1, value, 1);
        debug_assert!(encoded);
        // The operation, the operand that it inverts and the other one.
        let (op, inverted, other) = match kind {
            X86TbmKind::Blcfill => (Logic::And, None, S1),
            X86TbmKind::Blcs | X86TbmKind::Blsfill => (Logic::Orr, None, S1),
            X86TbmKind::Blcmsk => (Logic::Eor, None, S1),
            X86TbmKind::Blci => (Logic::Orr, Some(S1), value),
            X86TbmKind::Blcic | X86TbmKind::Tzmsk => (Logic::And, Some(value), S1),
            X86TbmKind::Blsic | X86TbmKind::T1mskc => (Logic::Orr, Some(value), S1),
        };
        let second = inverted.unwrap_or(value);
        self.asm
            .logic(x, op, inverted.is_some(), S1, other, second, Shift::Lsl, 0);
        if needed != 0 {
            self.set_nz(S1, bits);
        }
        if needed & CF != 0 {
            // The leading zeros of a zero operand are its size.
            if decrement {
                self.asm.dp1(x, dp1::CLZ, S0, value);
            } else {
                self.asm.mvn(x, S0, value);
                self.asm.dp1(x, dp1::CLZ, S0, S0);
            }
            self.set_cf(S0, bits.trailing_zeros());
        }
        let out = self.write(dst)?;
        self.asm.mov(x, out, S1);
        Ok(())
    }

    fn emit_bzhi(
        &mut self,
        dst: VReg,
        src: VReg,
        index: VReg,
        width: OpWidth,
        update: &FlagUpdate,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        if bits < 32 || self.insn.live_after & NZCV & !update.as_set().0 != 0 {
            return Err(unsupported("BZHI that has to preserve flags"));
        }
        let x = bits == 64;
        let needed = self.needed_flags(update, PF | AF)?;
        let value = self.read(src, S0)?;
        let index = self.read(index, S1)?;
        self.asm.ubfx(true, S1, index, 0, 8);
        self.asm.movi(S0, u64::MAX);
        self.asm.dp2(true, dp2::LSLV, S0, S0, S1);
        self.asm
            .logic(true, Logic::And, true, S0, value, S0, Shift::Lsl, 0);
        // An index of at least the operand size selects the whole operand.
        let encoded = self
            .asm
            .try_addsub_imm(true, true, true, ZR, S1, u64::from(bits));
        debug_assert!(encoded);
        self.asm.csel(x, S0, value, S0, cond::CS);
        self.asm.cset(S1, cond::CS);
        self.define_carry(false);
        if needed != 0 {
            self.set_nz(S0, bits);
            self.set_cf(S1, 0);
        }
        let out = self.write(dst)?;
        self.asm.mov(x, out, S0);
        Ok(())
    }

    /// BEXTR: a field of bits 15:8 of the control bits from the bit that bits 7:0
    /// name. The field ends with the operand (Intel SDM Vol. 2A).
    fn emit_bextr(
        &mut self,
        dst: VReg,
        src: VReg,
        control: VReg,
        width: OpWidth,
        update: &FlagUpdate,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        let needed = self.needed_flags(update, SF | PF | AF)?;
        let value = self.read(src, S0)?;
        let control = self.read(control, S1)?;
        self.asm.zext(S0, value, bits);
        // The host shifts by the low 6 bits of a count. The status flags have to
        // stay, so that branches handle the other ones.
        self.asm.dp2(true, dp2::LSRV, S0, S0, control);
        let shifted = self.asm.label();
        self.asm.ubfx(true, S2, control, 6, 2);
        self.asm.cbz(true, S2, shifted);
        self.asm.movi(S0, 0);
        self.asm.bind(shifted);
        let extracted = self.asm.label();
        self.asm.ubfx(true, S2, control, 8 + 6, 2);
        self.asm.cbnz(true, S2, extracted);
        self.asm.ubfx(true, S2, control, 8, 8);
        self.asm.movi(S1, u64::MAX);
        self.asm.dp2(true, dp2::LSLV, S1, S1, S2);
        self.asm
            .logic(true, Logic::And, true, S0, S0, S1, Shift::Lsl, 0);
        self.asm.bind(extracted);
        if needed != 0 {
            self.asm.dp1(true, dp1::CLZ, S1, S0);
            self.set_zf(S1, 6);
            self.set_cf(ZR, 0);
            self.set_of(ZR, 0);
        }
        self.write_value(dst, S0, bits)?;
        Ok(())
    }

    /// PDEP: the low bits of the source go to the set bits of the mask. One pass
    /// of the loop handles one set bit.
    fn emit_deposit_bits(
        &mut self,
        dst: VReg,
        src: VReg,
        mask: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        let (rest, left) = (self.alloc_temp()?, self.alloc_temp()?);
        let source = self.read(src, S0)?;
        self.asm.zext(rest, source, bits);
        let mask = self.read(mask, S0)?;
        self.asm.zext(left, mask, bits);
        self.asm.movi(S0, 0);
        let (next, done) = (self.asm.label(), self.asm.label());
        self.asm.bind(next);
        // Nothing follows the last set bit of the source.
        self.asm.cbz(true, rest, done);
        self.asm.cbz(true, left, done);
        self.asm.sub(true, S1, ZR, left);
        self.asm.and(true, S1, S1, left);
        self.asm.eor(true, left, left, S1);
        self.asm.sbfx(true, S2, rest, 0, 1);
        self.asm.and(true, S1, S1, S2);
        self.asm.orr(true, S0, S0, S1);
        self.asm.lsr_imm(true, rest, rest, 1);
        self.asm.b(next);
        self.asm.bind(done);
        self.write_value(dst, S0, bits)?;
        self.free_temp(left);
        self.free_temp(rest);
        Ok(())
    }

    /// PEXT: the source bits at the set bits of the mask go to the low bits of
    /// the result. One pass of the loop handles one set bit.
    fn emit_extract_bits(
        &mut self,
        dst: VReg,
        src: VReg,
        mask: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        let value = self.read_general(src, S0)?;
        let mask = self.read(mask, S0)?;
        let left = self.alloc_temp()?;
        self.asm.zext(left, mask, bits);
        // The bits enter S0 at the top. A set bit in front of them marks where
        // they begin, unless there are 64, which are the whole source.
        self.asm.movi(S0, 1 << 63);
        let (next, last, done) = (self.asm.label(), self.asm.label(), self.asm.label());
        if bits == 64 {
            let partial = self.asm.label();
            self.asm.mvn(true, S1, left);
            self.asm.cbnz(true, S1, partial);
            self.asm.mov(true, S0, value);
            self.asm.b(done);
            self.asm.bind(partial);
        }
        self.asm.bind(next);
        self.asm.cbz(true, left, last);
        self.asm.dp1(true, dp1::RBIT, S1, left);
        self.asm.dp1(true, dp1::CLZ, S1, S1);
        self.asm.dp2(true, dp2::LSRV, S2, value, S1);
        self.asm.extr(true, S0, S2, S0, 1);
        let encoded = self.asm.try_addsub_imm(true, true, false, S1, left, 1);
        debug_assert!(encoded);
        self.asm.and(true, left, left, S1);
        self.asm.b(next);
        self.asm.bind(last);
        self.asm.dp1(true, dp1::RBIT, S1, S0);
        self.asm.dp1(true, dp1::CLZ, S1, S1);
        self.asm.dp2(true, dp2::LSRV, S0, S0, S1);
        self.asm.lsr_imm(true, S0, S0, 1);
        self.asm.bind(done);
        self.write_value(dst, S0, bits)?;
        self.free_temp(left);
        Ok(())
    }

    /// ADCX and ADOX. Each uses one flag as carry and keeps the others.
    fn emit_adx(
        &mut self,
        kind: X86AdxKind,
        dst: VReg,
        (src1, src2): (VReg, VReg),
        width: OpWidth,
        update: &FlagUpdate,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        if bits < 32 {
            return Err(unsupported("narrow ADX operation"));
        }
        let x = bits == 64;
        let flag = match kind {
            X86AdxKind::Adcx => CF,
            X86AdxKind::Adox => OF,
        };
        if update.as_set().0 != flag {
            return Err(unsupported("ADX with an unusual flag update"));
        }
        let needed = self.needed_flags(update, ALL & !flag)?;
        let a = self.read(src1, S0)?;
        let b = self.read(src2, S1)?;
        if kind == X86AdxKind::Adcx {
            self.want_carry(false);
        }
        let saved = self.alloc_temp()?;
        self.asm.mrs_nzcv(saved);
        if kind == X86AdxKind::Adox {
            self.asm.cset(S2, cond::VS);
            // Subtracting one from the flag sets C unless it borrows.
            let encoded = self.asm.try_addsub_imm(true, true, true, ZR, S2, 1);
            debug_assert!(encoded);
        }
        let out = self.write(dst)?;
        self.asm.addsub_carry(x, false, needed != 0, out, a, b);
        if needed != 0 {
            self.asm.cset(S0, cond::CS);
        }
        self.asm.msr_nzcv(saved);
        self.free_temp(saved);
        if needed != 0 {
            let bit = if kind == X86AdxKind::Adcx {
                nzcv_bit::C
            } else {
                nzcv_bit::V
            };
            self.asm.set_flag(bit, S0, 0, S2);
        }
        Ok(())
    }

    /// Like [`Self::read`], but never names the zero register.
    fn read_general(&mut self, reg: VReg, scratch: u8) -> Result<u8, LowerError> {
        if matches!(reg, VReg::Imm(_)) {
            return Err(unsupported("bit operation on an immediate"));
        }
        self.read(reg, scratch)
    }
}
