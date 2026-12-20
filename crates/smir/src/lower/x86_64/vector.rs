//! MMX, SSE, VEX and EVEX instruction encodings.

use super::X86Emitter;
use crate::ir::ops::{X86SsePrefix, X86VecMap};
use crate::ir::types::{DispSize, FpRoundMode, OpWidth, VecWidth};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

impl<'a> X86Emitter<'a> {
    pub fn emit_sse_mov_rr(&mut self, prefix: Option<u8>, opcode: u8, reg: PhysReg, rm: PhysReg) {
        if let Some(prefix) = prefix {
            self.code.emit_u8(prefix);
        }
        self.emit_rex_for_xmm(reg, rm);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(reg, rm);
    }

    pub fn emit_mmx_rr(&mut self, opcode: u8, reg: PhysReg, rm: PhysReg) {
        debug_assert!(reg.is_mmx() && rm.is_mmx());
        self.code.emit_u8(0x0F);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(reg, rm);
    }

    pub fn emit_mmx_0f38_rr(&mut self, opcode: u8, reg: PhysReg, rm: PhysReg) {
        debug_assert!(reg.is_mmx() && rm.is_mmx());
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x38);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(reg, rm);
    }

    pub fn emit_mmx_0f3a_rr_imm(&mut self, opcode: u8, reg: PhysReg, rm: PhysReg, imm: u8) {
        debug_assert!(reg.is_mmx() && rm.is_mmx());
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x3A);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(reg, rm);
        self.code.emit_u8(imm);
    }

    pub fn emit_mmx_rr_imm(&mut self, opcode: u8, reg: PhysReg, rm: PhysReg, imm: u8) {
        debug_assert!(reg.is_mmx() && rm.is_mmx());
        self.code.emit_u8(0x0F);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(reg, rm);
        self.code.emit_u8(imm);
    }

    /// Emit prefix-free MMX PINSRW/PEXTRW register forms. PINSRW encodes the
    /// MM register in ModR/M.reg and extends the GPR source with REX.B;
    /// PEXTRW reverses the register classes and extends its GPR destination
    /// with REX.R. REX never extends the three-bit MM register file.
    pub fn emit_mmx_word_lane_rr_imm(&mut self, opcode: u8, mm: PhysReg, gpr: PhysReg, imm: u8) {
        debug_assert!(
            matches!(opcode, 0xC4 | 0xC5) && mm.is_mmx() && !gpr.is_mmx() && !gpr.is_vec()
        );
        let (reg, rm) = if opcode == 0xC4 { (mm, gpr) } else { (gpr, mm) };
        if gpr.is_extended() {
            self.emit_rex(false, reg, None, rm);
        }
        self.code.emit_u8(0x0F);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(reg, rm);
        self.code.emit_u8(imm);
    }

    pub fn emit_mmx_shift_imm(&mut self, opcode: u8, digit: u8, rm: PhysReg, imm: u8) {
        debug_assert!(rm.is_mmx() && digit < 8);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, digit, rm);
        self.code.emit_u8(imm);
    }

    pub fn emit_sse_fp_to_int_rr(
        &mut self,
        prefix: u8,
        opcode: u8,
        dst: PhysReg,
        src: PhysReg,
        width: OpWidth,
    ) {
        self.code.emit_u8(prefix);
        self.emit_rex(width == OpWidth::W64, dst, None, src);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(dst, src);
    }

    pub fn emit_sse_mov_rm_disp(
        &mut self,
        prefix: Option<u8>,
        opcode: u8,
        reg: PhysReg,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
    ) {
        if let Some(prefix) = prefix {
            self.code.emit_u8(prefix);
        }
        self.emit_rex_for_xmm_mem(reg, base, None);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(opcode);
        self.emit_modrm_mem_disp(reg, base, disp, disp_size);
    }

    pub fn emit_sse_mov_rm_sib_disp(
        &mut self,
        prefix: Option<u8>,
        opcode: u8,
        reg: PhysReg,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
    ) {
        let base_reg = base.unwrap_or(PhysReg::Rbp);
        if let Some(prefix) = prefix {
            self.code.emit_u8(prefix);
        }
        self.emit_rex_for_xmm_mem(reg, base_reg, Some(index));
        self.code.emit_u8(0x0F);
        self.code.emit_u8(opcode);
        self.emit_modrm_sib_disp(reg, base, index, scale, disp, disp_size);
    }

    pub fn emit_sse_mov_rm_abs(&mut self, prefix: Option<u8>, opcode: u8, reg: PhysReg, addr: u64) {
        if let Some(prefix) = prefix {
            self.code.emit_u8(prefix);
        }
        self.emit_rex_for_xmm(reg, PhysReg::Rax);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(opcode);
        self.emit_modrm_abs(reg, addr);
    }

    pub fn emit_sse_mov_rm_pcrel(
        &mut self,
        prefix: Option<u8>,
        opcode: u8,
        reg: PhysReg,
        disp: i32,
    ) -> usize {
        if let Some(prefix) = prefix {
            self.code.emit_u8(prefix);
        }
        self.emit_rex_for_xmm(reg, PhysReg::Rbp);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(opcode);
        self.emit_modrm_pcrel(reg, disp)
    }

    pub fn emit_sse_op38_rr(&mut self, prefix: Option<u8>, opcode: u8, reg: PhysReg, rm: PhysReg) {
        if let Some(prefix) = prefix {
            self.code.emit_u8(prefix);
        }
        self.emit_rex_for_xmm(reg, rm);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x38);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(reg, rm);
    }

    /// Emit a legacy 0F-map MOVMSK/PMOVMSKB register form. The ModR/M.reg
    /// operand is a GPR while ModR/M.rm is XMM, but both extension bits use the
    /// ordinary REX layout. `w` preserves the decoded legacy destination width.
    pub fn emit_sse_mov_mask_rr(
        &mut self,
        prefix: Option<u8>,
        opcode: u8,
        reg: PhysReg,
        rm: PhysReg,
        w: bool,
    ) {
        if let Some(prefix) = prefix {
            self.code.emit_u8(prefix);
        }
        if w || reg.is_extended() || rm.is_extended() {
            self.emit_rex(w, reg, None, rm);
        }
        self.code.emit_u8(0x0F);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(reg, rm);
    }

    /// Emit a legacy MOVD/MOVQ register transfer. ModR/M.reg always names the
    /// XMM operand and ModR/M.rm always names the GPR operand, independently
    /// of the transfer direction selected by opcode 6E or 7E.
    pub fn emit_sse_movd_q_rr(&mut self, opcode: u8, xmm: PhysReg, gpr: PhysReg, width: OpWidth) {
        self.code.emit_u8(0x66);
        let w = width == OpWidth::W64;
        if w || xmm.is_extended() || gpr.is_extended() {
            self.emit_rex(w, xmm, None, gpr);
        }
        self.code.emit_u8(0x0F);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(xmm, gpr);
    }

    /// Emit a prefix-free legacy MMX MOVD/MOVQ register transfer. ModR/M.reg
    /// names the three-bit MM register and ModR/M.rm names the GPR; REX.R is
    /// therefore never used, while REX.B and REX.W select the GPR and width.
    pub fn emit_mmx_movd_q_rr(&mut self, opcode: u8, mm: PhysReg, gpr: PhysReg, width: OpWidth) {
        let w = width == OpWidth::W64;
        if w || gpr.is_extended() {
            self.emit_rex(w, mm, None, gpr);
        }
        self.code.emit_u8(0x0F);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(mm, gpr);
    }

    pub fn emit_sse_op3a_rr_imm(
        &mut self,
        prefix: Option<u8>,
        opcode: u8,
        reg: PhysReg,
        rm: PhysReg,
        imm: u8,
    ) {
        if let Some(prefix) = prefix {
            self.code.emit_u8(prefix);
        }
        self.emit_rex_for_xmm(reg, rm);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x3A);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(reg, rm);
        self.code.emit_u8(imm);
    }

    pub fn emit_sse_op38_rm_disp(
        &mut self,
        prefix: Option<u8>,
        opcode: u8,
        reg: PhysReg,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
    ) {
        if let Some(prefix) = prefix {
            self.code.emit_u8(prefix);
        }
        self.emit_rex_for_xmm_mem(reg, base, None);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x38);
        self.code.emit_u8(opcode);
        self.emit_modrm_mem_disp(reg, base, disp, disp_size);
    }

    pub fn emit_sse_op38_rm_sib_disp(
        &mut self,
        prefix: Option<u8>,
        opcode: u8,
        reg: PhysReg,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
    ) {
        let base_reg = base.unwrap_or(PhysReg::Rbp);
        if let Some(prefix) = prefix {
            self.code.emit_u8(prefix);
        }
        self.emit_rex_for_xmm_mem(reg, base_reg, Some(index));
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x38);
        self.code.emit_u8(opcode);
        self.emit_modrm_sib_disp(reg, base, index, scale, disp, disp_size);
    }

    pub fn emit_sse_op38_rm_abs(
        &mut self,
        prefix: Option<u8>,
        opcode: u8,
        reg: PhysReg,
        addr: u64,
    ) {
        if let Some(prefix) = prefix {
            self.code.emit_u8(prefix);
        }
        self.emit_rex_for_xmm(reg, PhysReg::Rax);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x38);
        self.code.emit_u8(opcode);
        self.emit_modrm_abs(reg, addr);
    }

    pub fn emit_sse_op38_rm_pcrel(
        &mut self,
        prefix: Option<u8>,
        opcode: u8,
        reg: PhysReg,
        disp: i32,
    ) -> usize {
        if let Some(prefix) = prefix {
            self.code.emit_u8(prefix);
        }
        self.emit_rex_for_xmm(reg, PhysReg::Rbp);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x38);
        self.code.emit_u8(opcode);
        self.emit_modrm_pcrel(reg, disp)
    }

    pub fn vex_pp_bits(pp: X86SsePrefix) -> u8 {
        match pp {
            X86SsePrefix::None => 0,
            X86SsePrefix::OpSize => 1,
            X86SsePrefix::Rep => 2,
            X86SsePrefix::Repne => 3,
        }
    }

    pub fn vex_map_bits(map: X86VecMap) -> u8 {
        match map {
            X86VecMap::Map0F => 0x01,
            X86VecMap::Map0F38 => 0x02,
            X86VecMap::Map0F3A => 0x03,
            X86VecMap::Map5 => 0x05,
            X86VecMap::Map6 => 0x06,
        }
    }

    pub fn emit_vex_prefix(
        &mut self,
        map: X86VecMap,
        pp: X86SsePrefix,
        width: VecWidth,
        w: bool,
        r: u8,
        x: u8,
        b: u8,
        vvvv: u8,
    ) {
        let l_bit = match width {
            VecWidth::V256 => 1,
            _ => 0,
        };
        let pp_bits = Self::vex_pp_bits(pp);
        let vvvv_inv = (!vvvv) & 0x0F;
        let r_inv = if r != 0 { 0 } else { 1 };
        let x_inv = if x != 0 { 0 } else { 1 };
        let b_inv = if b != 0 { 0 } else { 1 };

        if map == X86VecMap::Map0F && !w && x == 0 && b == 0 {
            self.code.emit_u8(0xC5);
            let byte2 = (r_inv << 7) | (vvvv_inv << 3) | (l_bit << 2) | pp_bits;
            self.code.emit_u8(byte2);
        } else {
            self.code.emit_u8(0xC4);
            let map_bits = Self::vex_map_bits(map) & 0x1F;
            let byte2 = (r_inv << 7) | (x_inv << 6) | (b_inv << 5) | map_bits;
            let byte3 = ((w as u8) << 7) | (vvvv_inv << 3) | (l_bit << 2) | pp_bits;
            self.code.emit_u8(byte2);
            self.code.emit_u8(byte3);
        }
    }

    pub fn emit_evex_prefix(
        &mut self,
        map: X86VecMap,
        pp: X86SsePrefix,
        width: VecWidth,
        w: bool,
        r: u8,
        x: u8,
        b: u8,
        r2: u8,
        x2: u8,
        b2: u8,
        vvvv: u8,
    ) {
        let pp_bits = Self::vex_pp_bits(pp);
        let vvvv_low = vvvv & 0x0F;
        let vvvv_high = (vvvv >> 4) & 0x01;
        let vvvv_inv = (!vvvv_low) & 0x0F;
        let vprime_inv = if vvvv_high != 0 { 0 } else { 1 };
        let r_inv = if r != 0 { 0 } else { 1 };
        // EVEX.P0 bit 6 extends an address index, or the ModR/M.rm vector
        // register in register-direct encodings. Callers provide those as `x`
        // and `b2`, respectively.
        let x_or_b2_inv = if x != 0 || b2 != 0 { 0 } else { 1 };
        let b_inv = if b != 0 { 0 } else { 1 };
        let r2_inv = if r2 != 0 { 0 } else { 1 };
        let _ = x2;

        let l_bits = match width {
            VecWidth::V128 => 0,
            VecWidth::V256 => 1,
            VecWidth::V512 => 2,
            VecWidth::V64 => 0,
        };

        self.code.emit_u8(0x62);
        let map_bits = Self::vex_map_bits(map) & 0x0F;
        let byte2 = (r_inv << 7) | (x_or_b2_inv << 6) | (b_inv << 5) | (r2_inv << 4) | map_bits;
        let byte3 = ((w as u8) << 7) | (vvvv_inv << 3) | 0x04 | pp_bits;
        let byte4 = (l_bits << 5) | (vprime_inv << 3);
        self.code.emit_u8(byte2);
        self.code.emit_u8(byte3);
        self.code.emit_u8(byte4);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit_evex_masked_rr(
        &mut self,
        map: X86VecMap,
        pp: X86SsePrefix,
        width: VecWidth,
        w: bool,
        opcode: u8,
        reg: PhysReg,
        rm: PhysReg,
        aaa: u8,
        zeroing: bool,
        broadcast_or_round: bool,
        round: FpRoundMode,
    ) {
        let r = reg.vec_ext();
        let r2 = reg.vec_ext2();
        let b = rm.vec_ext();
        let b2 = rm.vec_ext2();
        let r_inv = u8::from(r == 0);
        let r2_inv = u8::from(r2 == 0);
        let b_inv = u8::from(b == 0);
        let b2_inv = u8::from(b2 == 0);
        let map_bits = Self::vex_map_bits(map) & 0x0F;
        let pp_bits = Self::vex_pp_bits(pp);
        let byte2 = (r_inv << 7) | (b2_inv << 6) | (b_inv << 5) | (r2_inv << 4) | map_bits;
        let byte3 = ((w as u8) << 7) | (0x0F << 3) | 0x04 | pp_bits;
        let ll_or_rc = if broadcast_or_round && round != FpRoundMode::Dynamic {
            match round {
                FpRoundMode::RoundNearest => 0,
                FpRoundMode::RoundDown => 1,
                FpRoundMode::RoundUp => 2,
                FpRoundMode::RoundTowardZero => 3,
                _ => 0,
            }
        } else {
            match width {
                VecWidth::V128 | VecWidth::V64 => 0,
                VecWidth::V256 => 1,
                VecWidth::V512 => 2,
            }
        };
        let byte4 = ((zeroing as u8) << 7)
            | (ll_or_rc << 5)
            | ((broadcast_or_round as u8) << 4)
            | (1 << 3)
            | (aaa & 7);
        self.code.emit_u8(0x62);
        self.code.emit_u8(byte2);
        self.code.emit_u8(byte3);
        self.code.emit_u8(byte4);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(reg, rm);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit_evex_unary_fp_rr(
        &mut self,
        map: X86VecMap,
        pp: X86SsePrefix,
        width: VecWidth,
        w: bool,
        opcode: u8,
        dst: PhysReg,
        merge: Option<PhysReg>,
        src: PhysReg,
        aaa: u8,
        zeroing: bool,
        suppress_exceptions: bool,
        imm: Option<u8>,
    ) {
        let r_inv = u8::from(dst.vec_ext() == 0);
        let r2_inv = u8::from(dst.vec_ext2() == 0);
        let b_inv = u8::from(src.vec_ext() == 0);
        let b2_inv = u8::from(src.vec_ext2() == 0);
        let vvvv = merge.map_or(0, |reg| reg.encoding() & 0x1F);
        let vvvv_inv = (!vvvv) & 0x0F;
        let vprime_inv = u8::from(vvvv & 0x10 == 0);
        let byte2 = (r_inv << 7)
            | (b2_inv << 6)
            | (b_inv << 5)
            | (r2_inv << 4)
            | (Self::vex_map_bits(map) & 0x0F);
        let byte3 = ((w as u8) << 7) | (vvvv_inv << 3) | 0x04 | Self::vex_pp_bits(pp);
        // VGETEXP/VGETMANT/VRNDSCALE use SAE without embedded rounding. With
        // EVEX.b set, EVEX.L'L is ignored and the canonical encoding is 00b.
        let ll = if suppress_exceptions {
            0
        } else {
            match width {
                VecWidth::V128 | VecWidth::V64 => 0,
                VecWidth::V256 => 1,
                VecWidth::V512 => 2,
            }
        };
        let byte4 = ((zeroing as u8) << 7)
            | (ll << 5)
            | ((suppress_exceptions as u8) << 4)
            | (vprime_inv << 3)
            | (aaa & 7);
        self.code.emit_u8(0x62);
        self.code.emit_u8(byte2);
        self.code.emit_u8(byte3);
        self.code.emit_u8(byte4);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(dst, src);
        if let Some(imm) = imm {
            self.code.emit_u8(imm);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit_evex_fp_rrr(
        &mut self,
        map: X86VecMap,
        pp: X86SsePrefix,
        width: VecWidth,
        w: bool,
        opcode: u8,
        dst: PhysReg,
        src1: PhysReg,
        src2: PhysReg,
        aaa: u8,
        zeroing: bool,
        round: FpRoundMode,
        suppress_exceptions: bool,
    ) -> Result<(), LowerError> {
        let r_inv = u8::from(dst.vec_ext() == 0);
        let r2_inv = u8::from(dst.vec_ext2() == 0);
        let b_inv = u8::from(src2.vec_ext() == 0);
        let b2_inv = u8::from(src2.vec_ext2() == 0);
        let vvvv = src1.encoding() & 0x1F;
        let vvvv_inv = (!vvvv) & 0x0F;
        let vprime_inv = u8::from(vvvv & 0x10 == 0);
        let byte2 = (r_inv << 7)
            | (b2_inv << 6)
            | (b_inv << 5)
            | (r2_inv << 4)
            | (Self::vex_map_bits(map) & 0x0F);
        let byte3 = ((w as u8) << 7) | (vvvv_inv << 3) | 0x04 | Self::vex_pp_bits(pp);
        let ll_or_rc = if suppress_exceptions {
            match round {
                FpRoundMode::RoundNearest => 0,
                FpRoundMode::RoundDown => 1,
                FpRoundMode::RoundUp => 2,
                FpRoundMode::RoundTowardZero => 3,
                other => {
                    return Err(LowerError::InvalidOperand {
                        op: "EVEX FP".to_string(),
                        operand: format!(
                            "unsupported embedded rounding mode {other:?} with suppress_exceptions"
                        ),
                    });
                }
            }
        } else {
            match width {
                VecWidth::V128 | VecWidth::V64 => 0,
                VecWidth::V256 => 1,
                VecWidth::V512 => 2,
            }
        };
        let byte4 = ((zeroing as u8) << 7)
            | (ll_or_rc << 5)
            | ((suppress_exceptions as u8) << 4)
            | (vprime_inv << 3)
            | (aaa & 7);
        self.code.emit_u8(0x62);
        self.code.emit_u8(byte2);
        self.code.emit_u8(byte3);
        self.code.emit_u8(byte4);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(dst, src2);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit_evex_fp_rrr_imm_sae(
        &mut self,
        map: X86VecMap,
        pp: X86SsePrefix,
        width: VecWidth,
        w: bool,
        opcode: u8,
        dst: PhysReg,
        src1: PhysReg,
        src2: PhysReg,
        aaa: u8,
        zeroing: bool,
        suppress_exceptions: bool,
        imm: u8,
    ) -> Result<(), LowerError> {
        // VRANGE and VFIXUPIMM use EVEX.b as SAE without embedded rounding
        // control; the architectural encoding requires L'L=00 with SAE.
        self.emit_evex_fp_rrr(
            map,
            pp,
            width,
            w,
            opcode,
            dst,
            src1,
            src2,
            aaa,
            zeroing,
            FpRoundMode::RoundNearest,
            suppress_exceptions,
        )?;
        self.code.emit_u8(imm);
        Ok(())
    }

    pub fn emit_vex_rrr(
        &mut self,
        map: X86VecMap,
        pp: X86SsePrefix,
        width: VecWidth,
        w: bool,
        opcode: u8,
        dst: PhysReg,
        src1: PhysReg,
        src2: PhysReg,
    ) {
        let r = dst.vec_ext();
        let b = src2.vec_ext();
        let vvvv = src1.encoding() & 0x1F;
        self.emit_vex_prefix(map, pp, width, w, r, 0, b, vvvv);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(dst, src2);
    }

    pub fn emit_evex_rrr(
        &mut self,
        map: X86VecMap,
        pp: X86SsePrefix,
        width: VecWidth,
        w: bool,
        opcode: u8,
        dst: PhysReg,
        src1: PhysReg,
        src2: PhysReg,
    ) {
        let r = dst.vec_ext();
        let r2 = dst.vec_ext2();
        let b = src2.vec_ext();
        let b2 = src2.vec_ext2();
        let vvvv = src1.encoding() & 0x1F;
        self.emit_evex_prefix(map, pp, width, w, r, 0, b, r2, 0, b2, vvvv);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(dst, src2);
    }
}
