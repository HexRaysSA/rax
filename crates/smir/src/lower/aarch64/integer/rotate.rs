use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn emit_keep_nz_flags(
        &mut self,
        dst: u8,
        src: u8,
    ) -> Result<(), LowerError> {
        let (imm_n, immr, imms) = Self::logical_bitmask_imm(NZCV_N | NZCV_Z, OpWidth::W32)?;
        self.emit_logic_imm(dst, src, 0b00, imm_n, immr, imms, OpWidth::W32)
    }

    pub(in crate::lower::aarch64) fn emit_normalize_rcl_rcr_count(
        &mut self,
        count: u8,
        amount: u8,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        self.emit_mov_reg(count, amount, OpWidth::W64)?;
        let mask = if width == OpWidth::W64 { 0x3f } else { 0x1f };
        let (imm_n, immr, imms) = Self::logical_bitmask_imm(mask, OpWidth::W64)?;
        self.emit_logic_imm(count, count, 0b00, imm_n, immr, imms, OpWidth::W64)?;

        let period = match width {
            OpWidth::W8 => 9,
            OpWidth::W16 => 17,
            OpWidth::W32 | OpWidth::W64 => return Ok(()),
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native RCL/RCR count width {other:?}"),
                });
            }
        };

        let loop_start = self.code.position();
        self.emit_addsub_imm(31, count, period, true, true, OpWidth::W64)?;
        let done = self.code.position();
        self.emit(0x5400_0000 | Self::arm_cond_code(Condition::Ult)?);
        self.emit_addsub_imm(count, count, period, true, false, OpWidth::W64)?;
        self.emit_branch_to_offset(loop_start)?;
        self.patch_cond_branch_to_current(done, Self::arm_cond_code(Condition::Ult)?)
    }

    pub(in crate::lower::aarch64) fn lower_rol(
        &mut self,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        set_flags: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if let Some((dst_reg, result)) =
            Self::x86_partial_write_scratch(dst, width, &[src], &[amount])?
        {
            let scratches = [result];
            self.emit_scratch_save(&scratches);
            self.lower_rol(Self::arm_x_reg(result), src, amount, set_flags, width)?;
            self.emit_bitfield(dst_reg, result, 0b01, 0, width.bits() - 1, OpWidth::W64)?;
            self.emit_scratch_restore(&scratches);
            return Ok(());
        }

        if set_flags {
            let dst = Self::dst_gpr_arm_or_x86(dst)?;
            let src = Self::gpr_arm_or_x86(src)?;
            return self.lower_rotate_with_flags(dst, src, amount, width, false);
        }

        if let VReg::Imm(value) = src {
            let emit_width = match width {
                OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
                OpWidth::W64 => OpWidth::W64,
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 native immediate-source Rol width {other:?}"),
                    });
                }
            };
            let mask = width.mask();
            let value = value as u64 & mask;
            if value == 0 || value == mask {
                return self.emit_mov_imm_best(Self::dst_gpr(dst)?, value as i64, emit_width);
            }
        }

        if let (VReg::Imm(value), Some(amount)) = (src, Self::src_imm(amount)) {
            let emit_width = match width {
                OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
                OpWidth::W64 => OpWidth::W64,
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 native immediate-source Rol width {other:?}"),
                    });
                }
            };
            let mask = width.mask();
            let value = (value as u64) & mask;
            let bits = width.bits() as u64;
            let cmask = if bits == 64 { 0x3f } else { 0x1f };
            let amount = ((amount as u64) & cmask) % bits;
            let result = if amount == 0 {
                value
            } else {
                ((value << amount) | (value >> (bits - amount))) & mask
            };
            let dst = Self::dst_gpr(dst)?;
            if self.try_emit_movn_single(dst, result, emit_width)? {
                return Ok(());
            }
            return self.emit_mov_imm(dst, result as i64, emit_width);
        }

        let dst = Self::dst_gpr_arm_or_x86(dst)?;
        let src = Self::gpr_arm_or_x86(src)?;
        let bits = width.bits();
        if matches!(amount, SrcOperand::Reg(VReg::Imm(0))) {
            return self.lower_shift_imm(dst, src, 0, ShiftOp::Ror, width);
        }

        match amount {
            SrcOperand::Imm(imm) | SrcOperand::Imm64(imm) => {
                let amount = (*imm as u64 & u64::from(bits - 1)) as u32;
                let ror = if amount == 0 { 0 } else { bits - amount };
                self.lower_shift_imm(dst, src, i64::from(ror), ShiftOp::Ror, width)
            }
            SrcOperand::Reg(reg) => {
                let amount = Self::gpr_arm_or_x86(*reg)?;
                let count_width = if matches!(width, OpWidth::W8 | OpWidth::W16) {
                    OpWidth::W32
                } else {
                    width
                };

                if dst == src {
                    let scratches = Self::scratch_regs(&[dst, src, amount], 1)?;
                    let count = scratches[0];
                    self.emit_scratch_save(&scratches);
                    self.emit_addsub_reg(count, 31, amount, true, false, count_width)?;
                    if matches!(width, OpWidth::W8 | OpWidth::W16) {
                        self.lower_subword_shift_reg(dst, src, count, ShiftOp::Ror, width)?;
                    } else {
                        self.emit_dp2(dst, src, count, 0b1011, width)?;
                    }
                    self.emit_scratch_restore(&scratches);
                    Ok(())
                } else {
                    self.emit_addsub_reg(dst, 31, amount, true, false, count_width)?;
                    if matches!(width, OpWidth::W8 | OpWidth::W16) {
                        self.lower_subword_shift_reg(dst, src, dst, ShiftOp::Ror, width)
                    } else {
                        self.emit_dp2(dst, src, dst, 0b1011, width)
                    }
                }
            }
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native Rol amount {other:?}"),
            }),
        }
    }
}
