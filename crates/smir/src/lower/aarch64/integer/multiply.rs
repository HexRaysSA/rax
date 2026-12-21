use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn lower_mul(
        &mut self,
        dst_lo: VReg,
        dst_hi: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        set_flags: bool,
        signed: bool,
    ) -> Result<(), LowerError> {
        if dst_hi.is_none() && width == OpWidth::W16 {
            if let Some((dst, result)) =
                Self::x86_partial_write_scratch(dst_lo, width, &[src1], &[src2])?
            {
                let scratches = [result];
                self.emit_scratch_save(&scratches);
                self.lower_mul(
                    Self::arm_x_reg(result),
                    None,
                    src1,
                    src2,
                    width,
                    set_flags,
                    signed,
                )?;
                self.emit_bitfield(dst, result, 0b01, 0, 15, OpWidth::W64)?;
                self.emit_scratch_restore(&scratches);
                return Ok(());
            }
        }

        if set_flags {
            if matches!(width, OpWidth::W8 | OpWidth::W16) && dst_hi.is_none() {
                return self.lower_subword_mul_with_flags(dst_lo, src1, src2, width, signed);
            }
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 native flag-setting multiply".into(),
            });
        }
        if let Some(dst_hi) = dst_hi {
            if matches!(width, OpWidth::W16 | OpWidth::W32) {
                return self.lower_mul_full_sub64(dst_lo, dst_hi, src1, src2, width, signed);
            }
        }
        if dst_hi.is_none() {
            if let (VReg::Imm(imm), SrcOperand::Reg(reg)) = (src1, src2) {
                if !matches!(*reg, VReg::Imm(_)) {
                    let src2 = SrcOperand::Imm64(imm);
                    return self.lower_mul(dst_lo, None, *reg, &src2, width, false, signed);
                }
            }
        }
        if dst_hi.is_none() {
            if let (VReg::Imm(lhs), Some(rhs)) = (src1, Self::src_imm(src2)) {
                let emit_width = match width {
                    OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
                    OpWidth::W64 => OpWidth::W64,
                    other => {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("AArch64 native multiply width {other:?}"),
                        });
                    }
                };
                let product = ((lhs as u64) & width.mask())
                    .wrapping_mul((rhs as u64) & width.mask())
                    & width.mask();
                let dst = Self::dst_gpr(dst_lo)?;
                if self.try_emit_movn_single(dst, product, emit_width)? {
                    return Ok(());
                }
                return self.emit_mov_imm(dst, product as i64, emit_width);
            }
        }
        if dst_hi.is_none() && matches!(src2, SrcOperand::Reg(VReg::Imm(0))) {
            let emit_width = match width {
                OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
                OpWidth::W64 => OpWidth::W64,
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 native multiply width {other:?}"),
                    });
                }
            };
            return self.emit_mov_imm(Self::dst_gpr_arm_or_x86(dst_lo)?, 0, emit_width);
        }
        if dst_hi.is_none() && Self::src_imm(src2).map(|imm| (imm as u64) & width.mask()) == Some(0)
        {
            let emit_width = match width {
                OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
                OpWidth::W64 => OpWidth::W64,
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 native multiply width {other:?}"),
                    });
                }
            };
            return self.emit_mov_imm(Self::dst_gpr_arm_or_x86(dst_lo)?, 0, emit_width);
        }
        if let Some(dst_hi) = dst_hi {
            let src1_zero = matches!(src1, VReg::Imm(imm) if ((imm as u64) & width.mask()) == 0);
            let src2_zero = Self::src_imm(src2)
                .map(|imm| ((imm as u64) & width.mask()) == 0)
                .unwrap_or_else(|| Self::src_operand_is_zero(src2));
            if src1_zero || src2_zero {
                if width != OpWidth::W64 {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 native high-half multiply width {width:?}"),
                    });
                }
                if !matches!(dst_lo, VReg::Virtual(_)) {
                    self.emit_mov_imm(Self::dst_gpr_arm_or_x86(dst_lo)?, 0, OpWidth::W64)?;
                }
                return self.emit_mov_imm(Self::dst_gpr_arm_or_x86(dst_hi)?, 0, OpWidth::W64);
            }
        }
        if let Some(dst_hi) = dst_hi {
            if let (VReg::Imm(lhs), Some(rhs)) = (src1, Self::src_imm(src2)) {
                if width != OpWidth::W64 {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 native high-half multiply width {width:?}"),
                    });
                }
                let (lo, hi) = if signed {
                    let product = (lhs as i64 as i128) * (rhs as i64 as i128);
                    (product as u64, (product >> 64) as u64)
                } else {
                    let product = (lhs as u64 as u128) * (rhs as u64 as u128);
                    (product as u64, (product >> 64) as u64)
                };
                if !matches!(dst_lo, VReg::Virtual(_)) {
                    self.emit_mov_imm_best(
                        Self::dst_gpr_arm_or_x86(dst_lo)?,
                        lo as i64,
                        OpWidth::W64,
                    )?;
                }
                return self.emit_mov_imm_best(
                    Self::dst_gpr_arm_or_x86(dst_hi)?,
                    hi as i64,
                    OpWidth::W64,
                );
            }
        }
        if dst_hi.is_none() && Self::src_imm(src2).map(|imm| (imm as u64) & width.mask()) == Some(1)
        {
            let dst = Self::dst_gpr_arm_or_x86(dst_lo)?;
            let rn = Self::gpr_arm_or_x86(src1)?;
            if width == OpWidth::W64 && dst == rn {
                return Ok(());
            }
            return match width {
                OpWidth::W8 | OpWidth::W16 => {
                    self.emit_mov_reg(dst, rn, OpWidth::W32)?;
                    self.emit_bitfield(dst, dst, 0b10, 0, width.bits() - 1, OpWidth::W32)
                }
                OpWidth::W32 | OpWidth::W64 => self.emit_mov_reg(dst, rn, width),
                other => Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native multiply width {other:?}"),
                }),
            };
        }
        if dst_hi.is_none()
            && Self::src_imm(src2).map(|imm| (imm as u64) & width.mask()) == Some(width.mask())
        {
            return self.lower_neg(dst_lo, src1, false, width);
        }
        if dst_hi.is_none() {
            if let Some(imm) = Self::src_imm(src2) {
                let multiplier = (imm as u64) & width.mask();
                if multiplier.is_power_of_two() && multiplier > 1 {
                    match width {
                        OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64 => {
                            return self.lower_shift_imm(
                                Self::dst_gpr_arm_or_x86(dst_lo)?,
                                Self::gpr_arm_or_x86(src1)?,
                                i64::from(multiplier.trailing_zeros()),
                                ShiftOp::Lsl,
                                width,
                            );
                        }
                        other => {
                            return Err(LowerError::UnsupportedOp {
                                op: format!("AArch64 native multiply width {other:?}"),
                            });
                        }
                    }
                }
                return self.lower_mul_imm(dst_lo, src1, imm, width);
            }
        }
        if let Some(dst_hi) = dst_hi {
            if let Some(imm) = Self::src_imm(src2) {
                return self.lower_mul_full_imm(dst_lo, dst_hi, src1, imm, width, signed);
            }
        }
        let SrcOperand::Reg(src2) = src2 else {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native multiply source {src2:?}"),
            });
        };
        let rn = Self::gpr_arm_or_x86(src1)?;
        let rm = Self::gpr_arm_or_x86(*src2)?;

        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            if dst_hi.is_some() {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native high-half multiply width {width:?}"),
                });
            }
            let dst_lo = Self::dst_gpr_arm_or_x86(dst_lo)?;
            self.emit_dp3(dst_lo, rn, rm, 31, 0b000, 0, OpWidth::W32)?;
            return self.emit_bitfield(dst_lo, dst_lo, 0b10, 0, width.bits() - 1, OpWidth::W32);
        }

        if let Some(dst_hi) = dst_hi {
            if width != OpWidth::W64 {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native high-half multiply width {width:?}"),
                });
            }
            let dst_hi = Self::dst_gpr_arm_or_x86(dst_hi)?;
            let op31 = if signed { 0b010 } else { 0b110 };
            if matches!(dst_lo, VReg::Virtual(_)) {
                return self.emit_dp3(dst_hi, rn, rm, 31, op31, 0, width);
            }

            let dst_lo = Self::dst_gpr_arm_or_x86(dst_lo)?;
            let lo_aliases_source = dst_lo == rn || dst_lo == rm;
            let hi_aliases_source = dst_hi == rn || dst_hi == rm;
            if dst_lo == dst_hi {
                // SMIR writes the low destination first and the high destination
                // second. MULX permits both architectural destinations to name
                // the same register, so only the final high half is observable.
                return self.emit_dp3(dst_hi, rn, rm, 31, op31, 0, width);
            }
            if lo_aliases_source && hi_aliases_source {
                let scratches = Self::scratch_regs(&[dst_lo, dst_hi, rn, rm], 1)?;
                let scratch = scratches[0];
                let copy_source = if dst_hi == rn {
                    rn
                } else if dst_hi == rm {
                    rm
                } else {
                    return Err(LowerError::UnsupportedOp {
                        op: "AArch64 native full-width multiply alias topology".into(),
                    });
                };
                let rn = if copy_source == rn { scratch } else { rn };
                let rm = if copy_source == rm { scratch } else { rm };

                self.emit_scratch_save(&scratches);
                self.emit_mov_reg(scratch, copy_source, width)?;
                self.emit_dp3(dst_hi, rn, rm, 31, op31, 0, width)?;
                self.emit_dp3(dst_lo, rn, rm, 31, 0b000, 0, width)?;
                self.emit_scratch_restore(&scratches);
                return Ok(());
            }
            if lo_aliases_source {
                self.emit_dp3(dst_hi, rn, rm, 31, op31, 0, width)?;
                return self.emit_dp3(dst_lo, rn, rm, 31, 0b000, 0, width);
            }
            self.emit_dp3(dst_lo, rn, rm, 31, 0b000, 0, width)?;
            return self.emit_dp3(dst_hi, rn, rm, 31, op31, 0, width);
        }

        self.emit_dp3(
            Self::dst_gpr_arm_or_x86(dst_lo)?,
            rn,
            rm,
            31,
            0b000,
            0,
            width,
        )
    }

    pub(in crate::lower::aarch64) fn lower_mul_full_sub64(
        &mut self,
        dst_lo: VReg,
        dst_hi: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        signed: bool,
    ) -> Result<(), LowerError> {
        if !matches!(width, OpWidth::W16 | OpWidth::W32) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native sub-64 full multiply width {width:?}"),
            });
        }

        let dst_lo = Self::dst_gpr_arm_or_x86(dst_lo)?;
        let dst_hi = Self::dst_gpr_arm_or_x86(dst_hi)?;
        let src1_reg = match src1 {
            VReg::Imm(_) => None,
            reg => Some(Self::gpr_arm_or_x86(reg)?),
        };
        let (src2_reg, src2_imm) = match src2 {
            SrcOperand::Reg(VReg::Imm(imm)) => (None, Some(*imm)),
            SrcOperand::Reg(reg) => (Some(Self::gpr_arm_or_x86(*reg)?), None),
            SrcOperand::Imm(imm) | SrcOperand::Imm64(imm) => (None, Some(*imm)),
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native sub-64 full multiply source {other:?}"),
                });
            }
        };

        let mut avoid = vec![dst_lo, dst_hi];
        if let Some(reg) = src1_reg {
            avoid.push(reg);
        }
        if let Some(reg) = src2_reg {
            avoid.push(reg);
        }
        let scratches = Self::scratch_regs(&avoid, 4)?;
        let lhs = scratches[0];
        let rhs = scratches[1];
        let product = scratches[2];
        let high = scratches[3];

        self.emit_scratch_save(&scratches);
        match (src1, src1_reg) {
            (VReg::Imm(imm), None) => {
                self.emit_mov_imm(lhs, ((imm as u64) & width.mask()) as i64, OpWidth::W32)?;
            }
            (_, Some(reg)) => self.emit_mov_reg(lhs, reg, OpWidth::W32)?,
            _ => unreachable!("sub-64 full multiply lhs already classified"),
        }
        match (src2_reg, src2_imm) {
            (Some(reg), None) => self.emit_mov_reg(rhs, reg, OpWidth::W32)?,
            (None, Some(imm)) => {
                self.emit_mov_imm(rhs, ((imm as u64) & width.mask()) as i64, OpWidth::W32)?;
            }
            _ => unreachable!("sub-64 full multiply rhs already classified"),
        }

        if width == OpWidth::W16 {
            let opc = if signed { 0b00 } else { 0b10 };
            self.emit_bitfield(lhs, lhs, opc, 0, 15, OpWidth::W32)?;
            self.emit_bitfield(rhs, rhs, opc, 0, 15, OpWidth::W32)?;
        }

        // SMADDL/UMADDL with XZR as the accumulator are the signed/unsigned
        // widening multiplies. They retain the complete W32 product so both
        // architectural halves can be committed after every source is consumed.
        let op31 = if signed { 0b001 } else { 0b101 };
        self.emit_dp3(product, lhs, rhs, 31, op31, 0, OpWidth::W64)?;
        if width == OpWidth::W16 {
            self.emit_bitfield(high, product, 0b10, 16, 31, OpWidth::W32)?;
            if dst_lo != dst_hi {
                self.emit_bitfield(dst_lo, product, 0b01, 0, 15, OpWidth::W64)?;
            }
            self.emit_bitfield(dst_hi, high, 0b01, 0, 15, OpWidth::W64)?;
        } else {
            self.emit_bitfield(high, product, 0b10, 32, 63, OpWidth::W64)?;
            if dst_lo != dst_hi {
                self.emit_mov_reg(dst_lo, product, OpWidth::W32)?;
            }
            self.emit_mov_reg(dst_hi, high, OpWidth::W32)?;
        }
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_mul_imm(
        &mut self,
        dst_lo: VReg,
        src1: VReg,
        imm: i64,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let emit_width = match width {
            OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
            OpWidth::W64 => OpWidth::W64,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native multiply width {other:?}"),
                });
            }
        };
        let dst_lo = Self::dst_gpr_arm_or_x86(dst_lo)?;
        let rn = Self::gpr_arm_or_x86(src1)?;
        let scratches = Self::scratch_regs(&[dst_lo, rn], 1)?;
        let rm = scratches[0];

        self.emit_scratch_save(&scratches);
        self.emit_mov_imm(rm, ((imm as u64) & width.mask()) as i64, emit_width)?;
        self.emit_dp3(dst_lo, rn, rm, 31, 0b000, 0, emit_width)?;
        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            self.emit_bitfield(dst_lo, dst_lo, 0b10, 0, width.bits() - 1, OpWidth::W32)?;
        }
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_mul_full_imm(
        &mut self,
        dst_lo: VReg,
        dst_hi: VReg,
        src1: VReg,
        imm: i64,
        width: OpWidth,
        signed: bool,
    ) -> Result<(), LowerError> {
        if width != OpWidth::W64 {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native high-half multiply width {width:?}"),
            });
        }

        let dst_hi = Self::dst_gpr_arm_or_x86(dst_hi)?;
        let rn = Self::gpr_arm_or_x86(src1)?;
        let dst_lo = if matches!(dst_lo, VReg::Virtual(_)) {
            None
        } else {
            Some(Self::dst_gpr_arm_or_x86(dst_lo)?)
        };
        // SMIR commits the high output after the low output. When both name the
        // same architectural register (valid for MULX), the low half is dead.
        let dst_lo = dst_lo.filter(|dst_lo| *dst_lo != dst_hi);

        let mut avoid = vec![dst_hi, rn];
        if let Some(dst_lo) = dst_lo {
            avoid.push(dst_lo);
        }
        let scratches = Self::scratch_regs(&avoid, 1)?;
        let rm = scratches[0];
        let op31 = if signed { 0b010 } else { 0b110 };

        self.emit_scratch_save(&scratches);
        self.emit_mov_imm(rm, imm, width)?;
        match dst_lo {
            Some(dst_lo) if dst_lo == rn => {
                self.emit_dp3(dst_hi, rn, rm, 31, op31, 0, width)?;
                self.emit_dp3(dst_lo, rn, rm, 31, 0b000, 0, width)?;
            }
            Some(dst_lo) => {
                self.emit_dp3(dst_lo, rn, rm, 31, 0b000, 0, width)?;
                self.emit_dp3(dst_hi, rn, rm, 31, op31, 0, width)?;
            }
            None => {
                self.emit_dp3(dst_hi, rn, rm, 31, op31, 0, width)?;
            }
        }
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_subword_mul_with_flags(
        &mut self,
        dst_lo: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        signed: bool,
    ) -> Result<(), LowerError> {
        let dst = Self::dst_gpr_arm_or_x86(dst_lo)?;
        let rn = Self::gpr_arm_or_x86(src1)?;
        let rm = match src2 {
            SrcOperand::Reg(reg) => Some(Self::gpr_arm_or_x86(*reg)?),
            SrcOperand::Imm(_) | SrcOperand::Imm64(_) => None,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native subword multiply source {other:?}"),
                });
            }
        };
        let mut avoid = vec![dst, rn];
        if let Some(rm) = rm {
            avoid.push(rm);
        }
        let scratches = Self::scratch_regs(&avoid, 5)?;
        let flags = scratches[0];
        let lhs = scratches[1];
        let rhs = scratches[2];
        let product = scratches[3];
        let temp = scratches[4];
        let top_bit = width.bits() - 1;

        self.emit_scratch_save(&scratches);
        if signed {
            self.emit_bitfield(lhs, rn, 0b00, 0, top_bit, OpWidth::W32)?;
            match (src2, rm) {
                (SrcOperand::Reg(_), Some(rm)) => {
                    self.emit_bitfield(rhs, rm, 0b00, 0, top_bit, OpWidth::W32)?;
                }
                (SrcOperand::Imm(imm) | SrcOperand::Imm64(imm), None) => {
                    let mask = width.mask() as i64;
                    let sign = 1_i64 << top_bit;
                    let imm = (*imm & mask) ^ sign;
                    self.emit_mov_imm(rhs, imm - sign, OpWidth::W32)?;
                }
                _ => unreachable!("subword multiply source already classified"),
            }
        } else {
            self.emit_bitfield(lhs, rn, 0b10, 0, top_bit, OpWidth::W32)?;
            match (src2, rm) {
                (SrcOperand::Reg(_), Some(rm)) => {
                    self.emit_bitfield(rhs, rm, 0b10, 0, top_bit, OpWidth::W32)?;
                }
                (SrcOperand::Imm(imm) | SrcOperand::Imm64(imm), None) => {
                    self.emit_mov_imm(rhs, *imm & width.mask() as i64, OpWidth::W32)?;
                }
                _ => unreachable!("subword multiply source already classified"),
            }
        }
        self.emit_dp3(product, lhs, rhs, 31, 0b000, 0, OpWidth::W32)?;
        self.emit_bitfield(temp, product, 0b10, 0, top_bit, OpWidth::W32)?;
        self.emit_mov_reg(dst, temp, OpWidth::W32)?;

        self.emit_init_shift_nz_flags(flags, rhs, temp, width)?;
        if signed {
            self.emit_bitfield(lhs, temp, 0b00, 0, top_bit, OpWidth::W32)?;
            self.emit_addsub_reg(31, product, lhs, true, true, OpWidth::W32)?;
            let no_overflow = self.code.position();
            self.emit(0x5400_0000 | Self::arm_cond_code(Condition::Eq)?);
            self.emit_or_nzcv_const(flags, rhs, NZCV_C | NZCV_V)?;
            self.patch_cond_branch_to_current(no_overflow, Self::arm_cond_code(Condition::Eq)?)?;
        } else {
            self.emit_addsub_imm(
                31,
                product,
                (width.mask() + 1) as i64,
                true,
                true,
                OpWidth::W32,
            )?;
            let no_overflow = self.code.position();
            self.emit(0x5400_0000 | Self::arm_cond_code(Condition::Ult)?);
            self.emit_or_nzcv_const(flags, rhs, NZCV_C | NZCV_V)?;
            self.patch_cond_branch_to_current(no_overflow, Self::arm_cond_code(Condition::Ult)?)?;
        }
        self.emit_sysreg(flags, ArmReg::Nzcv, false)?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_mul_acc(
        &mut self,
        dst: VReg,
        acc: VReg,
        src1: VReg,
        src2: VReg,
        width: OpWidth,
        subtract: bool,
    ) -> Result<(), LowerError> {
        let as_src_operand = |reg| match reg {
            VReg::Imm(imm) => SrcOperand::Imm64(imm),
            reg => SrcOperand::Reg(reg),
        };
        let masked_imm = |reg| match reg {
            VReg::Imm(imm) => Some((imm as u64) & width.mask()),
            _ => None,
        };
        let is_masked_zero = |reg| masked_imm(reg) == Some(0);
        if is_masked_zero(src1) || is_masked_zero(src2) {
            return self.lower_addsub(dst, acc, &SrcOperand::Imm64(0), false, false, width);
        }
        if masked_imm(src1) == Some(1) {
            return self.lower_addsub(dst, acc, &as_src_operand(src2), subtract, false, width);
        }
        if masked_imm(src2) == Some(1) {
            return self.lower_addsub(dst, acc, &as_src_operand(src1), subtract, false, width);
        }
        if masked_imm(src1) == Some(width.mask()) {
            return self.lower_addsub(dst, acc, &as_src_operand(src2), !subtract, false, width);
        }
        if masked_imm(src2) == Some(width.mask()) {
            return self.lower_addsub(dst, acc, &as_src_operand(src1), !subtract, false, width);
        }
        if let (VReg::Imm(lhs), VReg::Imm(rhs)) = (src1, src2) {
            if matches!(
                width,
                OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64
            ) {
                let product = ((lhs as u64) & width.mask())
                    .wrapping_mul((rhs as u64) & width.mask())
                    & width.mask();
                let product = product as i64;
                let encodable = match width {
                    OpWidth::W8 | OpWidth::W16 => true,
                    OpWidth::W32 | OpWidth::W64 => {
                        acc == VReg::Imm(0)
                            || Self::canonical_addsub_imm(product, subtract, width).is_some()
                    }
                    _ => false,
                };
                if encodable {
                    return self.lower_addsub(
                        dst,
                        acc,
                        &SrcOperand::Imm64(product),
                        subtract,
                        false,
                        width,
                    );
                }
            }
        }
        let shifted_factor = |factor, other| {
            let VReg::Imm(imm) = factor else {
                return None;
            };
            if matches!(other, VReg::Imm(_)) {
                return None;
            }
            let multiplier = (imm as u64) & width.mask();
            if multiplier.is_power_of_two() && multiplier > 1 {
                Some((other, multiplier.trailing_zeros()))
            } else {
                None
            }
        };
        if let Some((reg, amount)) =
            shifted_factor(src1, src2).or_else(|| shifted_factor(src2, src1))
        {
            let dst = Self::dst_gpr_arm_or_x86(dst)?;
            let rn = Self::gpr_arm_or_x86(acc)?;
            let rm = Self::gpr_arm_or_x86(reg)?;
            let emit_width = match width {
                OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
                OpWidth::W64 => OpWidth::W64,
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 native multiply-accumulate width {other:?}"),
                    });
                }
            };
            self.emit_addsub_shifted(dst, rn, rm, subtract, false, 0, amount, emit_width)?;
            if matches!(width, OpWidth::W8 | OpWidth::W16) {
                return self.emit_bitfield(dst, dst, 0b10, 0, width.bits() - 1, OpWidth::W32);
            }
            return Ok(());
        }

        let dst = Self::dst_gpr_arm_or_x86(dst)?;
        let rn = Self::gpr_arm_or_x86(src1)?;
        let rm = Self::gpr_arm_or_x86(src2)?;
        let ra = Self::gpr_arm_or_x86(acc)?;
        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            self.emit_dp3(dst, rn, rm, ra, 0b000, subtract as u32, OpWidth::W32)?;
            return self.emit_bitfield(dst, dst, 0b10, 0, width.bits() - 1, OpWidth::W32);
        }
        self.emit_dp3(dst, rn, rm, ra, 0b000, subtract as u32, width)
    }

    pub(in crate::lower::aarch64) fn lower_mul_flag_contract(
        &mut self,
        dst_lo: VReg,
        dst_hi: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
        signed: bool,
    ) -> Result<(), LowerError> {
        let partial_nz = FlagSet::SF.union(FlagSet::ZF);
        if flags == FlagUpdate::Specific(partial_nz) {
            if dst_hi.is_some() {
                return Err(LowerError::InvalidOperand {
                    op: "AArch64 selective-NZ multiply".into(),
                    operand: "high-half destination".into(),
                });
            }
            let result = Self::dst_gpr_arm_or_x86(dst_lo)?;
            return self.lower_with_selected_nzcv(partial_nz, |lowerer| {
                lowerer.lower_mul(dst_lo, None, src1, src2, width, false, signed)?;
                lowerer.emit_logic_reg_n(31, result, result, 0b11, false, width)
            });
        }
        self.lower_mul(
            dst_lo,
            dst_hi,
            src1,
            src2,
            width,
            flags.updates_any(),
            signed,
        )
    }
}
