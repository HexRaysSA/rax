use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn lower_subword_logic(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        opc: u32,
        n: bool,
        set_flags: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let dst = Self::dst_gpr_arm_or_x86(dst)?;
        let rn = Self::gpr_arm_or_x86(src1)?;
        let top_bit = width.bits() - 1;
        let mut subword_sign_known_clear = false;

        match src2 {
            SrcOperand::Reg(reg) => {
                self.emit_logic_reg_n(dst, rn, Self::gpr_arm_or_x86(*reg)?, opc, n, OpWidth::W32)?;
            }
            SrcOperand::Imm(imm) | SrcOperand::Imm64(imm) => {
                if n && opc != 0b00 {
                    return Err(LowerError::UnsupportedOp {
                        op: "AArch64 native inverted subword logical immediate".into(),
                    });
                }

                let mut imm = (*imm as u64) & width.mask();
                let opc = if n {
                    imm = (!imm) & width.mask();
                    0b00
                } else {
                    opc
                };
                if set_flags && opc == 0b00 && (imm & width.sign_bit()) == 0 {
                    subword_sign_known_clear = true;
                }

                if opc == 0b00 && imm == width.mask() {
                    self.emit_bitfield(dst, rn, 0b10, 0, top_bit, OpWidth::W32)?;
                    if set_flags {
                        return self.lower_bzhi_result_flags(
                            dst,
                            width,
                            OpWidth::W32,
                            false,
                            subword_sign_known_clear,
                        );
                    }
                    return Ok(());
                }

                if imm == 0 {
                    match opc {
                        0b00 => self.emit_mov_imm(dst, 0, OpWidth::W32)?,
                        0b01 | 0b10 => {
                            self.emit_bitfield(dst, rn, 0b10, 0, top_bit, OpWidth::W32)?;
                        }
                        _ => {
                            return Err(LowerError::UnsupportedOp {
                                op: "AArch64 native zero subword logical immediate".into(),
                            });
                        }
                    }
                    if set_flags {
                        return self.lower_bzhi_result_flags(
                            dst,
                            width,
                            OpWidth::W32,
                            false,
                            subword_sign_known_clear,
                        );
                    }
                    return Ok(());
                } else {
                    match Self::logical_bitmask_imm(imm as i64, OpWidth::W32) {
                        Ok((imm_n, immr, imms)) => {
                            self.emit_logic_imm(dst, rn, opc, imm_n, immr, imms, OpWidth::W32)?;
                        }
                        Err(LowerError::UnsupportedOp { .. }) => {
                            if self
                                .lower_materialized_subword_logic_imm(dst, rn, opc, imm, width)
                                .is_err()
                            {
                                self.emit_logic_imm_scratch(
                                    dst,
                                    rn,
                                    opc,
                                    imm as i64,
                                    OpWidth::W32,
                                )?;
                            }
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native subword logical source {other:?}"),
                });
            }
        }

        self.emit_bitfield(dst, dst, 0b10, 0, top_bit, OpWidth::W32)?;
        if set_flags {
            self.lower_bzhi_result_flags(
                dst,
                width,
                OpWidth::W32,
                false,
                subword_sign_known_clear,
            )?;
        }
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_materialized_subword_logic_imm(
        &mut self,
        dst: u8,
        rn: u8,
        opc: u32,
        imm: u64,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if dst == rn {
            let all_ones = width.mask();
            if opc == 0b00 {
                let mut remaining = (!imm) & all_ones;
                if remaining == 0 {
                    return Ok(());
                }
                if remaining.count_ones() <= 3 {
                    while remaining != 0 {
                        let bit = remaining.trailing_zeros();
                        let chunk = !(1_i64 << bit);
                        let (imm_n, immr, imms) = Self::logical_bitmask_imm(chunk, OpWidth::W32)?;
                        self.emit_logic_imm(dst, dst, opc, imm_n, immr, imms, OpWidth::W32)?;
                        remaining &= remaining - 1;
                    }
                    return Ok(());
                }
            }
            if matches!(opc, 0b01 | 0b10) && imm.count_ones() <= 3 {
                let mut remaining = imm;
                while remaining != 0 {
                    let bit = remaining.trailing_zeros();
                    let chunk = 1_i64 << bit;
                    let (imm_n, immr, imms) = Self::logical_bitmask_imm(chunk, OpWidth::W32)?;
                    self.emit_logic_imm(dst, dst, opc, imm_n, immr, imms, OpWidth::W32)?;
                    remaining &= remaining - 1;
                }
                return Ok(());
            }
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 native materialized subword logical immediate needs dst != src1"
                    .into(),
            });
        }
        self.emit_mov_imm_best(dst, imm as i64, OpWidth::W32)?;
        self.emit_logic_reg_n(dst, rn, dst, opc, false, OpWidth::W32)
    }

    pub(in crate::lower::aarch64) fn lower_subword_logic_with_flags(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        opc: u32,
        n: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let dst = Self::dst_or_zero_for_flags_arm_or_x86(dst, true)?;
        let rn = Self::gpr_arm_or_x86(src1)?;
        let rm = match src2 {
            SrcOperand::Reg(reg) => Some(Self::gpr_arm_or_x86(*reg)?),
            SrcOperand::Imm(_) | SrcOperand::Imm64(_) => None,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native subword logical source {other:?}"),
                });
            }
        };
        let mut avoid = vec![rn];
        if dst != 31 {
            avoid.push(dst);
        }
        if let Some(rm) = rm {
            avoid.push(rm);
        }
        let scratches = Self::scratch_regs(&avoid, 3)?;
        let result = scratches[0];
        let flags = scratches[1];
        let temp = scratches[2];
        let top_bit = width.bits() - 1;

        self.emit_scratch_save(&scratches);
        match (src2, rm) {
            (SrcOperand::Reg(_), Some(rm)) => {
                self.emit_logic_reg_n(result, rn, rm, opc, n, OpWidth::W32)?;
            }
            (SrcOperand::Imm(imm) | SrcOperand::Imm64(imm), None) => {
                let mut imm = (*imm as u64) & width.mask();
                if n {
                    imm = (!imm) & width.mask();
                }
                self.emit_mov_imm(temp, imm as i64, OpWidth::W32)?;
                self.emit_logic_shifted(result, rn, temp, opc, false, 0, 0, OpWidth::W32)?;
            }
            _ => unreachable!("subword logical source already classified"),
        }
        self.emit_bitfield(result, result, 0b10, 0, top_bit, OpWidth::W32)?;
        if dst != 31 {
            self.emit_mov_reg(dst, result, OpWidth::W32)?;
        }
        self.emit_init_shift_nz_flags(flags, temp, result, width)?;
        self.emit_sysreg(flags, ArmReg::Nzcv, false)?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }
}
