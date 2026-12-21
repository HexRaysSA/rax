use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn double_shift_count_mask(
        width: OpWidth,
    ) -> Result<u64, LowerError> {
        match width {
            OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => Ok(0x1f),
            OpWidth::W64 => Ok(0x3f),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native flag-setting double shift width {other:?}"),
            }),
        }
    }

    pub(in crate::lower::aarch64) fn emit_double_shift_carry_imm(
        &mut self,
        flags: u8,
        temp: u8,
        original: u8,
        count: u32,
        left: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let bit = if left {
            width.bits() - count
        } else {
            count - 1
        };
        let no_carry = self.code.position();
        self.emit_test_branch(original, bit, false, 0)?;
        self.emit_or_nzcv_const(flags, temp, NZCV_C)?;
        self.patch_test_branch_to_current(no_carry, original, bit, false)
    }

    pub(in crate::lower::aarch64) fn emit_double_shift_carry_reg(
        &mut self,
        flags: u8,
        temp: u8,
        original: u8,
        count: u8,
        left: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if left {
            self.emit_mov_imm(temp, i64::from(width.bits()), OpWidth::W64)?;
            self.emit_addsub_reg(temp, temp, count, true, false, OpWidth::W64)?;
        } else {
            self.emit_addsub_imm(temp, count, 1, true, false, OpWidth::W64)?;
        }
        self.emit_dp2(temp, original, temp, 0b1001, OpWidth::W64)?;
        self.emit_bitfield(temp, temp, 0b10, 0, 0, OpWidth::W32)?;
        self.emit_logic_shifted(flags, flags, temp, 0b01, false, 0, 29, OpWidth::W32)
    }

    pub(in crate::lower::aarch64) fn emit_double_shift_overflow_from_result(
        &mut self,
        flags: u8,
        temp: u8,
        result: u8,
        original: u8,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let emit_width = Self::shift_emit_width(width)?;
        let top_bit = width.bits() - 1;
        self.emit_logic_shifted(temp, result, original, 0b10, false, 0, 0, emit_width)?;
        let no_overflow = self.code.position();
        self.emit_test_branch(temp, top_bit, false, 0)?;
        self.emit_or_nzcv_const(flags, temp, NZCV_V)?;
        self.patch_test_branch_to_current(no_overflow, temp, top_bit, false)
    }

    pub(in crate::lower::aarch64) fn emit_finalize_double_shift_flags(
        &mut self,
        result: u8,
        original: u8,
        count_reg: Option<u8>,
        imm_count: Option<u32>,
        width: OpWidth,
        left: bool,
        flags: u8,
        temp: u8,
    ) -> Result<(), LowerError> {
        self.emit_init_shift_nz_flags(flags, temp, result, width)?;
        if let Some(count) = imm_count {
            self.emit_double_shift_carry_imm(flags, temp, original, count, left, width)?;
            if count == 1 {
                self.emit_double_shift_overflow_from_result(flags, temp, result, original, width)?;
            }
        } else {
            let count = count_reg.expect("register-count double shift flags need a count register");
            self.emit_double_shift_carry_reg(flags, temp, original, count, left, width)?;

            self.emit_addsub_imm(31, count, 1, true, true, OpWidth::W64)?;
            let not_one = self.code.position();
            self.emit(0x5400_0000 | Self::arm_cond_code(Condition::Ne)?);
            self.emit_double_shift_overflow_from_result(flags, temp, result, original, width)?;
            self.patch_cond_branch_to_current(not_one, Self::arm_cond_code(Condition::Ne)?)?;
        }
        self.emit_sysreg(flags, ArmReg::Nzcv, false)
    }

    pub(in crate::lower::aarch64) fn lower_double_shift_imm_with_flags(
        &mut self,
        dst: u8,
        src: u8,
        amount: i64,
        left: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::shift_emit_width(width)?;
        let mask = Self::double_shift_count_mask(width)?;
        let count = (amount as u64 & mask) as u32;
        let bits = width.bits();
        let top_bit = bits - 1;
        if count == 0 {
            if matches!(width, OpWidth::W8 | OpWidth::W16) {
                return self.emit_bitfield(dst, dst, 0b10, 0, top_bit, OpWidth::W32);
            }
            return self.emit_mov_reg(dst, dst, width);
        }
        if matches!(width, OpWidth::W8 | OpWidth::W16) && count > bits {
            return Err(LowerError::UnsupportedOp {
                op: format!(
                    "AArch64 native flag-setting {width:?} {} count greater than width",
                    if left { "Shld" } else { "Shrd" }
                ),
            });
        }

        let scratches = Self::scratch_regs(&[dst, src], 6)?;
        let original = scratches[0];
        let source = scratches[1];
        let left_part = scratches[2];
        let right_part = scratches[3];
        let flags = scratches[4];
        let temp = scratches[5];
        let emit_width = Self::shift_emit_width(width)?;

        self.emit_scratch_save(&scratches);
        self.emit_prepare_shift_flag_source(original, dst, width)?;
        self.emit_prepare_shift_flag_source(source, src, width)?;
        if left {
            self.lower_shift_imm(left_part, original, i64::from(count), ShiftOp::Lsl, width)?;
            self.lower_shift_imm(
                right_part,
                source,
                i64::from(bits - count),
                ShiftOp::Lsr,
                width,
            )?;
        } else {
            self.lower_shift_imm(left_part, original, i64::from(count), ShiftOp::Lsr, width)?;
            self.lower_shift_imm(
                right_part,
                source,
                i64::from(bits - count),
                ShiftOp::Lsl,
                width,
            )?;
        }
        self.emit_logic_shifted(dst, left_part, right_part, 0b01, false, 0, 0, emit_width)?;
        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            self.emit_bitfield(dst, dst, 0b10, 0, top_bit, OpWidth::W32)?;
        }
        self.emit_finalize_double_shift_flags(
            dst,
            original,
            None,
            Some(count),
            width,
            left,
            flags,
            temp,
        )?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_double_shift_reg_with_flags(
        &mut self,
        dst: u8,
        src: u8,
        amount: u8,
        left: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let mask = match width {
            OpWidth::W32 => 0x1f,
            OpWidth::W64 => 0x3f,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!(
                        "AArch64 native flag-setting register-count double shift width {other:?}"
                    ),
                });
            }
        };

        let scratches = Self::scratch_regs(&[dst, src, amount], 5)?;
        let original = scratches[0];
        let count = scratches[1];
        let shift_count = scratches[2];
        let left_part = scratches[3];
        let right_part = scratches[4];
        self.emit_scratch_save(&scratches);
        self.emit_prepare_shift_flag_source(original, dst, width)?;
        self.emit_mov_reg(count, amount, OpWidth::W64)?;
        let (imm_n, immr, imms) = Self::logical_bitmask_imm(mask, OpWidth::W64)?;
        self.emit_logic_imm(count, count, 0b00, imm_n, immr, imms, OpWidth::W64)?;

        let zero_count = self.code.position();
        self.emit(0xb400_0000 | u32::from(count));
        if left {
            self.emit_dp2(left_part, original, count, 0b1000, width)?;
            self.emit_addsub_reg(shift_count, 31, count, true, false, OpWidth::W64)?;
            self.emit_dp2(right_part, src, shift_count, 0b1001, width)?;
        } else {
            self.emit_dp2(left_part, original, count, 0b1001, width)?;
            self.emit_addsub_reg(shift_count, 31, count, true, false, OpWidth::W64)?;
            self.emit_dp2(right_part, src, shift_count, 0b1000, width)?;
        }
        self.emit_logic_shifted(dst, left_part, right_part, 0b01, false, 0, 0, width)?;
        self.emit_finalize_double_shift_flags(
            dst,
            original,
            Some(count),
            None,
            width,
            left,
            left_part,
            right_part,
        )?;
        self.emit_scratch_restore(&scratches);
        let done = self.code.position();
        self.emit(0x1400_0000);

        self.patch_compare_branch_to_current(zero_count, count, false)?;
        self.emit_mov_reg(dst, original, width)?;
        self.emit_scratch_restore(&scratches);
        self.patch_branch_to_current(done)
    }

    pub(in crate::lower::aarch64) fn lower_double_shift_reg(
        &mut self,
        dst: VReg,
        src: VReg,
        amount: u8,
        left: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            return self.lower_subword_double_shift_reg(
                Self::dst_gpr_arm_or_x86(dst)?,
                Self::gpr_arm_or_x86(src)?,
                amount,
                left,
                width,
            );
        }

        let mask = match width {
            OpWidth::W32 => 0x1f,
            OpWidth::W64 => 0x3f,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native register-count double shift width {other:?}"),
                });
            }
        };

        let dst_reg = Self::dst_gpr_arm_or_x86(dst)?;
        let src_reg = Self::gpr_arm_or_x86(src)?;
        let scratches = Self::scratch_regs(&[dst_reg, src_reg, amount], 3)?;
        let count = scratches[0];
        let left_part = scratches[1];
        let right_part = scratches[2];

        self.emit_scratch_save(&scratches);
        self.emit_mov_reg(left_part, dst_reg, width)?;
        let (imm_n, immr, imms) = Self::logical_bitmask_imm(mask, width)?;
        self.emit_logic_imm(count, amount, 0b00, imm_n, immr, imms, width)?;
        self.emit_mov_reg(dst_reg, left_part, width)?;
        let zero_count = self.code.position();
        self.emit(0xb400_0000 | u32::from(count));

        if left {
            self.emit_dp2(left_part, left_part, count, 0b1000, width)?;
            self.emit_addsub_reg(count, 31, count, true, false, width)?;
            self.emit_dp2(right_part, src_reg, count, 0b1001, width)?;
        } else {
            self.emit_dp2(left_part, left_part, count, 0b1001, width)?;
            self.emit_addsub_reg(count, 31, count, true, false, width)?;
            self.emit_dp2(right_part, src_reg, count, 0b1000, width)?;
        }
        self.emit_logic_shifted(dst_reg, left_part, right_part, 0b01, false, 0, 0, width)?;
        self.patch_compare_branch_to_current(zero_count, count, false)?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_subword_double_shift_reg(
        &mut self,
        dst: u8,
        src: u8,
        amount: u8,
        left: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let bits = width.bits();
        let top_bit = bits - 1;
        let scratches = Self::scratch_regs(&[dst, src, amount], 4)?;
        let original = scratches[0];
        let source = scratches[1];
        let count = scratches[2];
        let temp = scratches[3];

        self.emit_scratch_save(&scratches);
        self.emit_bitfield(original, dst, 0b10, 0, top_bit, OpWidth::W32)?;
        self.emit_bitfield(source, src, 0b10, 0, top_bit, OpWidth::W32)?;
        let (imm_n, immr, imms) = Self::logical_bitmask_imm(0x1f, OpWidth::W64)?;
        self.emit_logic_imm(count, amount, 0b00, imm_n, immr, imms, OpWidth::W64)?;

        let zero_count = self.code.position();
        self.emit(0xb400_0000 | u32::from(count));
        let width_or_larger_bits: &[u32] = match width {
            OpWidth::W8 => &[3, 4],
            OpWidth::W16 => &[4],
            _ => unreachable!("subword double shift width already checked"),
        };
        let mut width_or_larger = Vec::with_capacity(width_or_larger_bits.len());
        for &bit in width_or_larger_bits {
            let offset = self.code.position();
            self.emit_test_branch(count, bit, true, 0)?;
            width_or_larger.push((offset, bit));
        }

        if left {
            self.emit_dp2(dst, original, count, 0b1000, OpWidth::W32)?;
            self.emit_mov_imm(temp, i64::from(bits), OpWidth::W64)?;
            self.emit_addsub_reg(temp, temp, count, true, false, OpWidth::W64)?;
            self.emit_dp2(temp, source, temp, 0b1001, OpWidth::W32)?;
        } else {
            self.emit_dp2(dst, original, count, 0b1001, OpWidth::W32)?;
            self.emit_mov_imm(temp, i64::from(bits), OpWidth::W64)?;
            self.emit_addsub_reg(temp, temp, count, true, false, OpWidth::W64)?;
            self.emit_dp2(temp, source, temp, 0b1000, OpWidth::W32)?;
        }
        self.emit_logic_shifted(dst, dst, temp, 0b01, false, 0, 0, OpWidth::W32)?;
        self.emit_bitfield(dst, dst, 0b10, 0, top_bit, OpWidth::W32)?;
        let done_main = self.code.position();
        self.emit(0x1400_0000);

        for (offset, bit) in width_or_larger {
            self.patch_test_branch_to_current(offset, count, bit, true)?;
        }
        self.emit_addsub_imm(temp, count, i64::from(bits), true, false, OpWidth::W64)?;
        let exact_width = self.code.position();
        self.emit(0xb400_0000 | u32::from(temp));
        self.emit_mov_reg(dst, original, OpWidth::W32)?;
        let done_undefined = self.code.position();
        self.emit(0x1400_0000);

        self.patch_compare_branch_to_current(exact_width, temp, false)?;
        self.emit_mov_reg(dst, source, OpWidth::W32)?;
        let done_source = self.code.position();
        self.emit(0x1400_0000);

        self.patch_compare_branch_to_current(zero_count, count, false)?;
        self.emit_mov_reg(dst, original, OpWidth::W32)?;

        self.patch_branch_to_current(done_main)?;
        self.patch_branch_to_current(done_undefined)?;
        self.patch_branch_to_current(done_source)?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_double_shift(
        &mut self,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        left: bool,
        set_flags: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if width == OpWidth::W16 {
            if let Some((dst_reg, result)) =
                Self::x86_partial_write_scratch(dst, width, &[src], &[amount])?
            {
                let scratches = [result];
                self.emit_scratch_save(&scratches);
                self.emit_bitfield(result, dst_reg, 0b10, 0, 15, OpWidth::W32)?;
                self.lower_double_shift(
                    Self::arm_x_reg(result),
                    src,
                    amount,
                    left,
                    set_flags,
                    width,
                )?;
                self.emit_bitfield(dst_reg, result, 0b01, 0, 15, OpWidth::W64)?;
                self.emit_scratch_restore(&scratches);
                return Ok(());
            }
        }

        if set_flags {
            let dst_reg = Self::dst_gpr_arm_or_x86(dst)?;
            let src_reg = Self::gpr_arm_or_x86(src)?;
            return match amount {
                SrcOperand::Reg(amount) => self.lower_double_shift_reg_with_flags(
                    dst_reg,
                    src_reg,
                    Self::gpr_arm_or_x86(*amount)?,
                    left,
                    width,
                ),
                SrcOperand::Imm(amount) | SrcOperand::Imm64(amount) => {
                    self.lower_double_shift_imm_with_flags(dst_reg, src_reg, *amount, left, width)
                }
                other => Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native double shift amount {other:?}"),
                }),
            };
        }
        if let SrcOperand::Reg(amount) = amount {
            return self.lower_double_shift_reg(
                dst,
                src,
                Self::gpr_arm_or_x86(*amount)?,
                left,
                width,
            );
        }
        let Some(amount) = Self::src_imm(amount) else {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 native register-count double shift".into(),
            });
        };

        let bits = width.bits();
        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            let amount = (amount as u64 & 0x1f) as u32;
            let top_bit = bits - 1;
            let dst_reg = Self::dst_gpr_arm_or_x86(dst)?;
            let rn = Self::gpr_arm_or_x86(dst)?;
            if amount == 0 {
                return self.emit_bitfield(dst_reg, rn, 0b10, 0, top_bit, OpWidth::W32);
            }
            if let VReg::Imm(value) = src {
                let value = (value as u64) & width.mask();
                if amount > bits {
                    return self.emit_bitfield(dst_reg, rn, 0b10, 0, top_bit, OpWidth::W32);
                }
                if amount == bits {
                    return self.emit_mov_imm(dst_reg, value as i64, OpWidth::W32);
                }
                let injected = if left {
                    value >> (bits - amount)
                } else {
                    (value << (bits - amount)) & width.mask()
                };
                let shift = if left { ShiftOp::Lsl } else { ShiftOp::Lsr };
                if injected == 0 {
                    let shift_src = if left {
                        rn
                    } else {
                        self.emit_bitfield(dst_reg, rn, 0b10, 0, top_bit, OpWidth::W32)?;
                        dst_reg
                    };
                    self.lower_shift_imm(
                        dst_reg,
                        shift_src,
                        i64::from(amount),
                        shift,
                        OpWidth::W32,
                    )?;
                    return self.emit_bitfield(dst_reg, dst_reg, 0b10, 0, top_bit, OpWidth::W32);
                }
                if let Ok((n, immr, imms)) =
                    Self::logical_bitmask_imm(injected as i64, OpWidth::W32)
                {
                    let shift_src = if left {
                        rn
                    } else {
                        self.emit_bitfield(dst_reg, rn, 0b10, 0, top_bit, OpWidth::W32)?;
                        dst_reg
                    };
                    self.lower_shift_imm(
                        dst_reg,
                        shift_src,
                        i64::from(amount),
                        shift,
                        OpWidth::W32,
                    )?;
                    self.emit_logic_imm(dst_reg, dst_reg, 0b01, n, immr, imms, OpWidth::W32)?;
                    return self.emit_bitfield(dst_reg, dst_reg, 0b10, 0, top_bit, OpWidth::W32);
                }
            }
            let src = Self::gpr_arm_or_x86(src)?;
            if amount > bits {
                return self.emit_bitfield(dst_reg, rn, 0b10, 0, top_bit, OpWidth::W32);
            }
            if amount == bits {
                return self.emit_bitfield(dst_reg, src, 0b10, 0, top_bit, OpWidth::W32);
            }
            let scratches = if dst_reg == src {
                Self::scratch_regs(&[dst_reg, src], 1)?
            } else {
                Vec::new()
            };
            let insert_src = scratches.first().copied().unwrap_or(src);
            self.emit_scratch_save(&scratches);
            if dst_reg == src {
                self.emit_mov_reg(insert_src, src, OpWidth::W32)?;
            }
            if left {
                self.lower_shift_imm(dst_reg, rn, i64::from(amount), ShiftOp::Lsl, OpWidth::W32)?;
                self.emit_bitfield(
                    dst_reg,
                    insert_src,
                    0b01,
                    bits - amount,
                    top_bit,
                    OpWidth::W32,
                )?;
            } else {
                self.lower_shift_imm(dst_reg, rn, i64::from(amount), ShiftOp::Lsr, OpWidth::W32)?;
                if dst_reg == src {
                    self.emit_logic_shifted(
                        dst_reg,
                        dst_reg,
                        insert_src,
                        0b01,
                        false,
                        0b00,
                        bits - amount,
                        OpWidth::W32,
                    )?;
                } else {
                    let lsb = bits - amount;
                    let immr = if lsb == 0 {
                        0
                    } else {
                        OpWidth::W32.bits() - lsb
                    };
                    self.emit_bitfield(dst_reg, insert_src, 0b01, immr, amount - 1, OpWidth::W32)?;
                }
            }
            self.emit_bitfield(dst_reg, dst_reg, 0b10, 0, top_bit, OpWidth::W32)?;
            self.emit_scratch_restore(&scratches);
            return Ok(());
        }

        let mask = match width {
            OpWidth::W32 => 0x1f,
            OpWidth::W64 => 0x3f,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native double shift width {other:?}"),
                });
            }
        };
        let amount = (amount as u64 & mask) as u32;
        let dst_reg = Self::dst_gpr_arm_or_x86(dst)?;
        let rn = Self::gpr_arm_or_x86(dst)?;
        if amount == 0 {
            if width == OpWidth::W64 {
                return Ok(());
            }
            return self.emit_mov_reg(dst_reg, rn, width);
        }

        if let VReg::Imm(value) = src {
            let value = (value as u64) & width.mask();
            let injected = if left {
                value >> (bits - amount)
            } else {
                (value << (bits - amount)) & width.mask()
            };
            let shift = if left { ShiftOp::Lsl } else { ShiftOp::Lsr };
            if injected == 0 {
                return self.lower_shift_imm(dst_reg, rn, i64::from(amount), shift, width);
            }
            if let Ok((n, immr, imms)) = Self::logical_bitmask_imm(injected as i64, width) {
                self.lower_shift_imm(dst_reg, rn, i64::from(amount), shift, width)?;
                return self.emit_logic_imm(dst_reg, dst_reg, 0b01, n, immr, imms, width);
            }
        }

        let src = Self::gpr_arm_or_x86(src)?;
        let (rn, rm, lsb) = if left {
            (rn, src, bits - amount)
        } else {
            (src, rn, amount)
        };
        self.emit_extract(dst_reg, rn, rm, lsb, width)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::lower::aarch64) fn lower_x86_ndd_double_shift(
        &mut self,
        dst: VReg,
        base: VReg,
        fill: VReg,
        amount: &SrcOperand,
        width: OpWidth,
        left: bool,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        if !matches!(width, OpWidth::W16 | OpWidth::W32 | OpWidth::W64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native APX NDD double shift width {width:?}"),
            });
        }
        if width == OpWidth::W16 && flags.updates_any() && matches!(amount, SrcOperand::Reg(_)) {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 native flag-setting W16 APX NDD double shift with register count"
                    .into(),
            });
        }

        let dst_reg = Self::dst_gpr_arm_or_x86(dst)?;
        let base_reg = Self::gpr_arm_or_x86(base)?;
        let fill_reg = Self::gpr_arm_or_x86(fill)?;
        let amount_reg = match amount {
            SrcOperand::Imm(_) => None,
            SrcOperand::Reg(amount) => {
                let amount = Self::gpr_arm_or_x86(*amount)?;
                if amount != 1 {
                    return Err(LowerError::UnsupportedOp {
                        op: "AArch64 native APX NDD double shift register count must be CL".into(),
                    });
                }
                Some(amount)
            }
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native APX NDD double shift amount {other:?}"),
                });
            }
        };
        let mut avoid = vec![dst_reg, base_reg, fill_reg];
        if let Some(amount) = amount_reg {
            avoid.push(amount);
        }
        let result = Self::scratch_regs(&avoid, 1)?[0];
        let scratches = [result];

        self.emit_scratch_save(&scratches);
        if width == OpWidth::W16 {
            self.emit_bitfield(result, base_reg, 0b10, 0, 15, OpWidth::W32)?;
        } else {
            self.emit_mov_reg(result, base_reg, width)?;
        }
        self.lower_double_shift(
            Self::arm_x_reg(result),
            fill,
            amount,
            left,
            flags.updates_any(),
            width,
        )?;
        if width == OpWidth::W16 {
            self.emit_bitfield(dst_reg, result, 0b01, 0, 15, OpWidth::W64)?;
        } else {
            self.emit_mov_reg(dst_reg, result, width)?;
        }
        self.emit_scratch_restore(&scratches);
        Ok(())
    }
}
