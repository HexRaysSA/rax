//! Bit counts, bit and byte reversal, bit fields, selections of bits and CRC32C.

use crate::ir::ops::X86SsePrefix;
use crate::ir::types::{OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::asm::{X0, X1};
use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0, HI, RHS};

/// Reversed polynomial of CRC-32C.
const CRC32C_POLYNOMIAL: i64 = 0x82f6_3b78;

fn low_bits(count: u8) -> u64 {
    if count >= 64 {
        u64::MAX
    } else {
        (1 << count) - 1
    }
}

impl Aarch64X86_64Lowerer {
    pub(super) fn lower_clz(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::ensure_word(width, "Clz")?;
        let source = self.read_gpr(src, ACC)?;
        let work = self.dst_gpr(dst, ACC);
        if self.host.lzcnt {
            self.asm().emit_lzcnt(work, source, width);
        } else {
            // BSR sets ZF for zero, whose highest set bit counts as bit -1.
            let mut e = self.asm();
            e.emit_mov_ri(HI, -1, width);
            e.emit_bsr(ACC, source, width);
            e.emit_cmovcc(X86Cond::E, ACC, HI, width);
            e.emit_neg(ACC, width);
            e.emit_add_ri(ACC, i64::from(width.bits() - 1), width);
            return self.write_gpr(dst, ACC);
        }
        self.write_gpr(dst, work)
    }

    pub(super) fn lower_ctz(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::ensure_word(width, "Ctz")?;
        let source = self.read_gpr(src, ACC)?;
        if self.host.bmi1 {
            let work = self.dst_gpr(dst, ACC);
            self.asm().emit_tzcnt(work, source, width);
            return self.write_gpr(dst, work);
        }
        let mut e = self.asm();
        e.emit_mov_ri(HI, i64::from(width.bits()), OpWidth::W32);
        e.emit_bsf(ACC, source, width);
        e.emit_cmovcc(X86Cond::E, ACC, HI, width);
        self.write_gpr(dst, ACC)
    }

    pub(super) fn lower_popcnt(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::ensure_word(width, "Popcnt")?;
        if self.host.popcnt {
            let source = self.read_gpr(src, ACC)?;
            let work = self.dst_gpr(dst, ACC);
            self.asm().emit_popcnt(work, source, width);
            return self.write_gpr(dst, work);
        }
        self.load_vreg_to(src, ACC, width)?;
        self.emit_normalize_gpr_width(ACC, width)?;
        // Count in fields of 2, 4 and 8 bits, then add the bytes.
        self.emit_mov_imm(RHS, 0x5555_5555_5555_5555, OpWidth::W64);
        {
            let mut e = self.asm();
            e.emit_mov_rr(B0, ACC, OpWidth::W64);
            e.emit_shr_ri(B0, 1, OpWidth::W64);
            e.emit_and_rr(B0, RHS, OpWidth::W64);
            e.emit_sub_rr(ACC, B0, OpWidth::W64);
        }
        self.emit_mov_imm(RHS, 0x3333_3333_3333_3333, OpWidth::W64);
        {
            let mut e = self.asm();
            e.emit_mov_rr(B0, ACC, OpWidth::W64);
            e.emit_shr_ri(B0, 2, OpWidth::W64);
            e.emit_and_rr(ACC, RHS, OpWidth::W64);
            e.emit_and_rr(B0, RHS, OpWidth::W64);
            e.emit_add_rr(ACC, B0, OpWidth::W64);
        }
        self.emit_mov_imm(RHS, 0x0f0f_0f0f_0f0f_0f0f, OpWidth::W64);
        {
            let mut e = self.asm();
            e.emit_mov_rr(B0, ACC, OpWidth::W64);
            e.emit_shr_ri(B0, 4, OpWidth::W64);
            e.emit_add_rr(ACC, B0, OpWidth::W64);
            e.emit_and_rr(ACC, RHS, OpWidth::W64);
        }
        self.emit_mov_imm(RHS, 0x0101_0101_0101_0101, OpWidth::W64);
        let mut e = self.asm();
        e.emit_imul_rr(ACC, RHS, OpWidth::W64);
        e.emit_shr_ri(ACC, 56, OpWidth::W64);
        self.write_gpr(dst, ACC)
    }

    pub(super) fn lower_bswap(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::ensure_word(width, "Bswap")?;
        let source = self.read_gpr(src, ACC)?;
        let work = self.dst_gpr(dst, ACC);
        self.emit_copy(work, source, width);
        self.asm().emit_bswap(work, width);
        self.write_gpr(dst, work)
    }

    pub(super) fn lower_rbit(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::ensure_word(width, "Rbit")?;
        self.load_vreg_to(src, ACC, width)?;
        for (shift, mask) in [
            (1, 0x5555_5555_5555_5555_u64),
            (2, 0x3333_3333_3333_3333),
            (4, 0x0f0f_0f0f_0f0f_0f0f),
        ] {
            self.emit_mov_imm(RHS, (mask & width.mask()) as i64, OpWidth::W64);
            let mut e = self.asm();
            e.emit_mov_rr(B0, ACC, width);
            e.emit_shr_ri(B0, shift, width);
            e.emit_and_rr(B0, RHS, width);
            e.emit_and_rr(ACC, RHS, width);
            e.emit_shl_ri(ACC, shift, width);
            e.emit_or_rr(ACC, B0, width);
        }
        self.asm().emit_bswap(ACC, width);
        self.write_gpr(dst, ACC)
    }

    fn validate_field(op: &str, lsb: u8, bits: u8, width: OpWidth) -> Result<(), LowerError> {
        Self::ensure_word(width, op)?;
        if bits == 0 || u32::from(lsb) + u32::from(bits) > width.bits() {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 {op} field lsb {lsb} width {bits} op_width {width:?}"),
            });
        }
        Ok(())
    }

    /// Set `dst` to the low `bits` bits of `src`. The two may be equal.
    fn emit_low_field(&mut self, dst: PhysReg, src: PhysReg, bits: u8, width: OpWidth) {
        let mut e = self.asm();
        match bits {
            8 => e.emit_movzx(dst, src, OpWidth::W8, OpWidth::W32),
            16 => e.emit_movzx(dst, src, OpWidth::W16, OpWidth::W32),
            32 => e.emit_mov_rr(dst, src, OpWidth::W32),
            0..32 => {
                if dst != src {
                    e.emit_mov_rr(dst, src, OpWidth::W32);
                }
                e.emit_and_ri(dst, low_bits(bits) as i64, OpWidth::W32);
            }
            _ => {
                let unused = 64 - bits;
                if dst != src {
                    e.emit_mov_rr(dst, src, width);
                }
                e.emit_shl_ri(dst, unused, OpWidth::W64);
                e.emit_shr_ri(dst, unused, OpWidth::W64);
            }
        }
    }

    pub(super) fn lower_bfx(
        &mut self,
        dst: VReg,
        src: VReg,
        lsb: u8,
        bits: u8,
        signed: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::validate_field("Bfx", lsb, bits, width)?;
        let source = self.read_gpr(src, ACC)?;
        let unused = width.bits() as u8 - lsb - bits;
        if lsb == 0 && unused == 0 {
            return self.store_reg_to(dst, source, width);
        }
        let work = self.dst_gpr(dst, ACC);
        let from = match bits {
            8 => Some(OpWidth::W8),
            16 => Some(OpWidth::W16),
            32 => Some(OpWidth::W32),
            _ => None,
        };
        if let (0, true, Some(from)) = (lsb, signed, from) {
            self.asm().emit_movsx(work, source, from, width);
        } else if signed {
            self.emit_copy(work, source, width);
            let mut e = self.asm();
            if unused != 0 {
                e.emit_shl_ri(work, unused, width);
            }
            e.emit_sar_ri(work, lsb + unused, width);
        } else if unused == 0 {
            self.emit_copy(work, source, width);
            self.asm().emit_shr_ri(work, lsb, width);
        } else if lsb == 0 {
            self.emit_low_field(work, source, bits, width);
        } else if bits <= 32 {
            self.emit_copy(work, source, width);
            self.asm().emit_shr_ri(work, lsb, width);
            self.emit_low_field(work, work, bits, width);
        } else {
            self.emit_copy(work, source, width);
            let mut e = self.asm();
            e.emit_shl_ri(work, unused, width);
            e.emit_shr_ri(work, lsb + unused, width);
        }
        self.write_gpr(dst, work)
    }

    pub(super) fn lower_bfi(
        &mut self,
        dst: VReg,
        dst_in: VReg,
        src: VReg,
        lsb: u8,
        bits: u8,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::validate_field("Bfi", lsb, bits, width)?;
        let source = self.read_gpr(src, RHS)?;
        let op_bits = width.bits() as u8;
        if bits == op_bits {
            return self.store_reg_to(dst, source, width);
        }
        if lsb + bits == op_bits {
            self.emit_copy(RHS, source, width);
        } else {
            self.emit_low_field(RHS, source, bits, width);
        }
        if lsb != 0 {
            self.asm().emit_shl_ri(RHS, lsb, width);
        }
        let old = self.read_gpr(dst_in, ACC)?;
        let work = self.dst_gpr(dst, ACC);
        self.emit_copy(work, old, width);
        let keep = !(low_bits(bits) << lsb);
        let keep = match width {
            OpWidth::W32 => i64::from(keep as i32),
            _ => keep as i64,
        };
        if i32::try_from(keep).is_ok() {
            self.asm().emit_and_ri(work, keep, width);
        } else {
            self.emit_mov_imm(HI, keep, OpWidth::W64);
            self.asm().emit_and_rr(work, HI, width);
        }
        self.asm().emit_or_rr(work, RHS, width);
        self.write_gpr(dst, work)
    }

    /// `PEXT`, or `PDEP` if `deposits`, of each doubleword of `source` with that of
    /// `mask`. The host has BMI2.
    pub(super) fn emit_select_bits(
        &mut self,
        dst: VReg,
        source: VReg,
        mask: VReg,
        deposits: bool,
    ) -> Result<(), LowerError> {
        const PEXT_PDEP: u8 = 0xf5;

        let source = self.read_vector(source, X0)?;
        let mask = self.read_vector(mask, X1)?;
        let prefix = if deposits {
            X86SsePrefix::Repne
        } else {
            X86SsePrefix::Rep
        };
        for (lane, result) in [HI, ACC].into_iter().enumerate() {
            self.emit_extract_element(ACC, source, 8, lane as u8);
            self.emit_extract_element(RHS, mask, 8, lane as u8);
            self.asm()
                .emit_vex_bmi_rr_pp(PEXT_PDEP, prefix, result, RHS, ACC, OpWidth::W64);
        }
        self.gpr_to_vector(X0, HI);
        self.emit_insert_element(X0, ACC, 8, 1);
        self.write_vector(dst, X0)
    }

    pub(super) fn lower_crc32c(
        &mut self,
        dst: VReg,
        crc: VReg,
        data: VReg,
        data_width: OpWidth,
    ) -> Result<(), LowerError> {
        if data_width == OpWidth::W128 {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 Crc32C width W128".into(),
            });
        }
        self.load_vreg_to(crc, ACC, OpWidth::W32)?;
        if self.host.sse42 {
            let data = self.read_gpr(data, RHS)?;
            let mut e = self.asm();
            e.emit_mov_rr(ACC, ACC, OpWidth::W32);
            e.emit_crc32_rr(ACC, data, data_width);
            return self.write_gpr(dst, ACC);
        }
        self.load_vreg_to(data, RHS, OpWidth::W64)?;
        self.emit_mov_imm(HI, i64::from(data_width.bits()), OpWidth::W32);
        self.emit_mov_imm(ADDR, CRC32C_POLYNOMIAL, OpWidth::W32);
        self.asm().emit_mov_rr(ACC, ACC, OpWidth::W32);
        let next_bit = self.code.position();
        {
            let mut e = self.asm();
            // B0 is the polynomial if the lowest bits differ, otherwise zero.
            e.emit_mov_rr(B0, ACC, OpWidth::W32);
            e.emit_xor_rr(B0, RHS, OpWidth::W32);
            e.emit_and_ri(B0, 1, OpWidth::W32);
            e.emit_neg(B0, OpWidth::W32);
            e.emit_and_rr(B0, ADDR, OpWidth::W32);
            e.emit_shr_ri(ACC, 1, OpWidth::W32);
            e.emit_xor_rr(ACC, B0, OpWidth::W32);
            e.emit_shr_ri(RHS, 1, OpWidth::W64);
            e.emit_sub_ri(HI, 1, OpWidth::W32);
        }
        let again = self.emit_jcc_placeholder(X86Cond::Ne);
        self.patch_rel32(again, next_bit)?;
        self.write_gpr(dst, ACC)
    }
}
