use super::*;

impl RiscVX86_64Lowerer {
    pub(super) fn lower_binop(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
        op: BinOp,
    ) -> Result<(), LowerError> {
        Self::require_no_flags(flags, "integer binop")?;
        Self::require_scalar_width(width, "integer binop")?;
        self.load_vreg_to(src1, ACC, width)?;
        self.load_src_to(src2, RHS, width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            match op {
                BinOp::Add => e.emit_add_rr(ACC, RHS, width),
                BinOp::Sub => e.emit_sub_rr(ACC, RHS, width),
                BinOp::And => e.emit_and_rr(ACC, RHS, width),
                BinOp::Or => e.emit_or_rr(ACC, RHS, width),
                BinOp::Xor => e.emit_xor_rr(ACC, RHS, width),
            }
        }
        self.store_reg_to(dst, ACC, width)
    }

    fn emit_shift(
        &mut self,
        reg: PhysReg,
        amount: &SrcOperand,
        width: OpWidth,
        kind: ShiftOp,
        left_rotate: bool,
    ) -> Result<(), LowerError> {
        match amount {
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => {
                let amount = *value as u8;
                if amount == 0 {
                    return Ok(());
                }
                let mut e = X86Emitter::new(&mut self.code);
                match (kind, left_rotate) {
                    (ShiftOp::Lsl, false) => e.emit_shl_ri(reg, amount, width),
                    (ShiftOp::Lsr, false) => e.emit_shr_ri(reg, amount, width),
                    (ShiftOp::Asr, false) => e.emit_sar_ri(reg, amount, width),
                    (ShiftOp::Ror, false) => e.emit_ror_ri(reg, amount, width),
                    (ShiftOp::Ror, true) => e.emit_rol_ri(reg, amount, width),
                    _ => {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("RISC-V shift {kind:?}"),
                        });
                    }
                }
            }
            SrcOperand::Reg(amount) => {
                self.load_vreg_to(*amount, RHS, width)?;
                let mut e = X86Emitter::new(&mut self.code);
                match (kind, left_rotate) {
                    (ShiftOp::Lsl, false) => e.emit_shl_cl(reg, width),
                    (ShiftOp::Lsr, false) => e.emit_shr_cl(reg, width),
                    (ShiftOp::Asr, false) => e.emit_sar_cl(reg, width),
                    (ShiftOp::Ror, false) => e.emit_ror_cl(reg, width),
                    (ShiftOp::Ror, true) => e.emit_rol_cl(reg, width),
                    _ => {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("RISC-V shift {kind:?}"),
                        });
                    }
                }
            }
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("RISC-V shift amount {other:?}"),
                });
            }
        }
        Ok(())
    }

    pub(super) fn lower_shift(
        &mut self,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
        kind: ShiftOp,
        left_rotate: bool,
    ) -> Result<(), LowerError> {
        Self::require_no_flags(flags, "shift")?;
        Self::require_scalar_width(width, "shift")?;
        self.load_vreg_to(src, ACC, width)?;
        self.emit_shift(ACC, amount, width, kind, left_rotate)?;
        self.store_reg_to(dst, ACC, width)
    }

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
        Self::require_no_flags(flags, if signed { "MulS" } else { "MulU" })?;
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V multiply width {width:?}"),
            });
        }
        self.load_vreg_to(src1, ACC, width)?;
        self.load_src_to(src2, RHS, width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            if signed {
                e.emit_imul(RHS, width);
            } else {
                e.emit_mul(RHS, width);
            }
        }
        self.store_reg_to(dst_lo, ACC, width)?;
        if let Some(dst_hi) = dst_hi {
            self.store_reg_to(dst_hi, HI, width)?;
        }
        Ok(())
    }

    pub(super) fn lower_div(
        &mut self,
        quot: VReg,
        rem: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
        signed: bool,
    ) -> Result<(), LowerError> {
        Self::require_no_flags(flags, if signed { "DivS" } else { "DivU" })?;
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V divide width {width:?}"),
            });
        }

        // SMIR division is made total here.  The RISC-V lifter already guards
        // zero and MIN/-1 with Select, but keeping the lowerer total prevents a
        // malformed/manual SMIR block from raising host #DE.
        self.load_src_to(src2, RHS, width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(RHS, RHS, width);
        }
        let nonzero = self.emit_jcc_placeholder(X86Cond::Ne);
        self.emit_mov_imm(ACC, 0, width);
        self.emit_mov_imm(HI, 0, width);
        let done = self.emit_jmp_placeholder();

        self.patch_rel32_to_current(nonzero)?;
        self.load_vreg_to(src1, ACC, width)?;
        if signed {
            let min = if width == OpWidth::W32 {
                i64::from(i32::MIN)
            } else {
                i64::MIN
            };
            self.emit_mov_imm(TMP0, min, width);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_cmp_rr(ACC, TMP0, width);
            }
            let normal = self.emit_jcc_placeholder(X86Cond::Ne);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_cmp_ri(RHS, -1, width);
            }
            let normal_from_rhs = self.emit_jcc_placeholder(X86Cond::Ne);
            self.emit_mov_imm(HI, 0, width);
            let overflow_done = self.emit_jmp_placeholder();
            self.patch_rel32_to_current(normal)?;
            self.patch_rel32_to_current(normal_from_rhs)?;
            {
                let mut e = X86Emitter::new(&mut self.code);
                if width == OpWidth::W32 {
                    e.emit_cdq();
                } else {
                    e.emit_cqo();
                }
                e.emit_idiv(RHS, width);
            }
            self.patch_rel32_to_current(overflow_done)?;
        } else {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_zero_rdx();
            e.emit_div(RHS, width);
        }
        self.patch_rel32_to_current(done)?;
        self.store_reg_to(quot, ACC, width)?;
        if let Some(rem) = rem {
            self.store_reg_to(rem, HI, width)?;
        }
        Ok(())
    }

    pub(super) fn lower_clz(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V CLZ width {width:?}"),
            });
        }
        self.load_vreg_to(src, ACC, width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(ACC, ACC, width);
        }
        let nonzero = self.emit_jcc_placeholder(X86Cond::Ne);
        self.emit_mov_imm(ACC, i64::from(width.bits()), width);
        let done = self.emit_jmp_placeholder();
        self.patch_rel32_to_current(nonzero)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_bsr(ACC, ACC, width);
        }
        self.emit_mov_imm(TMP0, i64::from(width.bits() - 1), width);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sub_rr(TMP0, ACC, width);
            e.emit_mov_rr(ACC, TMP0, width);
        }
        self.patch_rel32_to_current(done)?;
        self.store_reg_to(dst, ACC, width)
    }

    pub(super) fn lower_ctz(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V CTZ width {width:?}"),
            });
        }
        self.load_vreg_to(src, ACC, width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(ACC, ACC, width);
        }
        let nonzero = self.emit_jcc_placeholder(X86Cond::Ne);
        self.emit_mov_imm(ACC, i64::from(width.bits()), width);
        let done = self.emit_jmp_placeholder();
        self.patch_rel32_to_current(nonzero)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_bsf(ACC, ACC, width);
        }
        self.patch_rel32_to_current(done)?;
        self.store_reg_to(dst, ACC, width)
    }

    pub(super) fn lower_popcnt(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V POPCNT width {width:?}"),
            });
        }

        // SWAR population count keeps the baseline x86-64 contract and avoids
        // executing POPCNT on hosts that do not advertise the extension.
        self.load_vreg_to(src, ACC, width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);

            // x -= (x >> 1) & 0x5555...
            e.emit_mov_rr(TMP0, ACC, width);
            e.emit_shr_ri(TMP0, 1, width);
        }
        self.emit_mov_imm(TMP1, 0x5555_5555_5555_5555, width);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_and_rr(TMP0, TMP1, width);
            e.emit_sub_rr(ACC, TMP0, width);

            // x = (x & 0x3333...) + ((x >> 2) & 0x3333...)
            e.emit_mov_rr(TMP0, ACC, width);
            e.emit_shr_ri(TMP0, 2, width);
        }
        self.emit_mov_imm(TMP1, 0x3333_3333_3333_3333, width);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_and_rr(ACC, TMP1, width);
            e.emit_and_rr(TMP0, TMP1, width);
            e.emit_add_rr(ACC, TMP0, width);

            // x = (x + (x >> 4)) & 0x0f0f...
            e.emit_mov_rr(TMP0, ACC, width);
            e.emit_shr_ri(TMP0, 4, width);
            e.emit_add_rr(ACC, TMP0, width);
        }
        self.emit_mov_imm(TMP1, 0x0f0f_0f0f_0f0f_0f0f, width);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_and_rr(ACC, TMP1, width);

            for shift in [8, 16] {
                e.emit_mov_rr(TMP0, ACC, width);
                e.emit_shr_ri(TMP0, shift, width);
                e.emit_add_rr(ACC, TMP0, width);
            }
            if width == OpWidth::W64 {
                e.emit_mov_rr(TMP0, ACC, width);
                e.emit_shr_ri(TMP0, 32, width);
                e.emit_add_rr(ACC, TMP0, width);
            }
            e.emit_and_ri(ACC, if width == OpWidth::W32 { 0x3f } else { 0x7f }, width);
        }
        self.store_reg_to(dst, ACC, width)
    }

    pub(super) fn lower_rbit(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V RBIT width {width:?}"),
            });
        }
        self.load_vreg_to(src, ACC, width)?;
        let masks: &[(u8, u64)] = if width == OpWidth::W32 {
            &[(1, 0x5555_5555), (2, 0x3333_3333), (4, 0x0f0f_0f0f)]
        } else {
            &[
                (1, 0x5555_5555_5555_5555),
                (2, 0x3333_3333_3333_3333),
                (4, 0x0f0f_0f0f_0f0f_0f0f),
            ]
        };
        for &(shift, mask) in masks {
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rr(TMP0, ACC, width);
                e.emit_shr_ri(TMP0, shift, width);
            }
            self.emit_mov_imm(TMP1, mask as i64, width);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_and_rr(TMP0, TMP1, width);
                e.emit_and_rr(ACC, TMP1, width);
                e.emit_shl_ri(ACC, shift, width);
                e.emit_or_rr(ACC, TMP0, width);
            }
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_bswap(ACC, width);
        }
        self.store_reg_to(dst, ACC, width)
    }
}
