use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn bit_test_emit_width(
        width: OpWidth,
    ) -> Result<OpWidth, LowerError> {
        match width {
            OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => Ok(OpWidth::W32),
            OpWidth::W64 => Ok(OpWidth::W64),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native bit test width {other:?}"),
            }),
        }
    }

    pub(in crate::lower::aarch64) fn lower_constant_test_result(
        &mut self,
        result: u64,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let emit_width = if width == OpWidth::W64 {
            OpWidth::W64
        } else {
            OpWidth::W32
        };
        if result == 0 {
            return self.emit_logic_reg_n(31, 31, 31, 0b11, false, emit_width);
        }
        if (result & width.sign_bit()) != 0 {
            // Logical result is negative: N=1, Z=C=V=0. Route through the
            // constant-NZCV helper (ccmp fallback) instead of `cmp sp, #1`,
            // whose Rn = 31 is SP and would take the flags from SP - 1.
            return self.lower_constant_cmp_nzcv(0b1000, emit_width);
        }
        self.emit_sysreg(31, ArmReg::Nzcv, false)
    }

    pub(in crate::lower::aarch64) fn lower_ctz(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if width == OpWidth::W16 {
            if let Some((dst, result)) = Self::x86_partial_write_scratch(dst, width, &[src], &[])? {
                let scratches = [result];
                self.emit_scratch_save(&scratches);
                self.lower_ctz(Self::arm_x_reg(result), src, width)?;
                self.emit_bitfield(dst, result, 0b01, 0, 15, OpWidth::W64)?;
                self.emit_scratch_restore(&scratches);
                return Ok(());
            }
        }

        if let VReg::Imm(value) = src {
            let emit_width = match width {
                OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
                OpWidth::W64 => OpWidth::W64,
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 native Ctz width {other:?}"),
                    });
                }
            };
            let value = (value as u64) & width.mask();
            let result = if value == 0 {
                width.bits()
            } else {
                value.trailing_zeros()
            };
            return self.emit_mov_imm(
                Self::dst_gpr_arm_or_x86(dst)?,
                i64::from(result),
                emit_width,
            );
        }

        let dst = Self::dst_gpr_arm_or_x86(dst)?;
        let src = Self::gpr_arm_or_x86(src)?;
        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            let sentinel = if width == OpWidth::W8 {
                0x100
            } else {
                0x1_0000
            };
            let (imm_n, immr, imms) = Self::logical_bitmask_imm(sentinel, OpWidth::W32)?;
            self.emit_bitfield(dst, src, 0b10, 0, width.bits() - 1, OpWidth::W32)?;
            self.emit_logic_imm(dst, dst, 0b01, imm_n, immr, imms, OpWidth::W32)?;
            self.emit_dp1(dst, dst, 0b000000, OpWidth::W32)?;
            return self.emit_dp1(dst, dst, 0b000100, OpWidth::W32);
        }
        self.emit_dp1(dst, src, 0b000000, width)?;
        self.emit_dp1(dst, dst, 0b000100, width)
    }

    pub(in crate::lower::aarch64) fn lower_popcnt(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if width == OpWidth::W16 {
            if let Some((dst, result)) = Self::x86_partial_write_scratch(dst, width, &[src], &[])? {
                let scratches = [result];
                self.emit_scratch_save(&scratches);
                self.lower_popcnt(Self::arm_x_reg(result), src, width)?;
                self.emit_bitfield(dst, result, 0b01, 0, 15, OpWidth::W64)?;
                self.emit_scratch_restore(&scratches);
                return Ok(());
            }
        }

        let dst = Self::dst_gpr_arm_or_x86(dst)?;
        let src = Self::gpr_arm_or_x86(src)?;
        let emit_width = match width {
            OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
            OpWidth::W64 => OpWidth::W64,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native Popcnt width {other:?}"),
                });
            }
        };
        let (m1, m2, m4, final_mask) = match width {
            OpWidth::W8 => (0x5555_5555, 0x3333_3333, 0x0f0f_0f0f, 0x0f),
            OpWidth::W16 => (0x5555_5555, 0x3333_3333, 0x0f0f_0f0f, 0x1f),
            OpWidth::W32 => (0x5555_5555, 0x3333_3333, 0x0f0f_0f0f, 0x3f),
            OpWidth::W64 => (
                0x5555_5555_5555_5555,
                0x3333_3333_3333_3333,
                0x0f0f_0f0f_0f0f_0f0f,
                0x7f,
            ),
            _ => unreachable!(),
        };
        let scratches = Self::scratch_regs(&[dst, src], 1)?;
        let temp = scratches[0];

        self.emit_scratch_save(&scratches);
        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            self.emit_bitfield(dst, src, 0b10, 0, width.bits() - 1, OpWidth::W32)?;
        } else {
            self.emit_mov_reg(dst, src, emit_width)?;
        }

        self.emit_bitfield(temp, dst, 0b10, 1, emit_width.bits() - 1, emit_width)?;
        let (imm_n, immr, imms) = Self::logical_bitmask_imm(m1, emit_width)?;
        self.emit_logic_imm(temp, temp, 0b00, imm_n, immr, imms, emit_width)?;
        self.emit_addsub_reg(dst, dst, temp, true, false, emit_width)?;

        let (imm_n, immr, imms) = Self::logical_bitmask_imm(m2, emit_width)?;
        self.emit_logic_imm(temp, dst, 0b00, imm_n, immr, imms, emit_width)?;
        self.emit_bitfield(dst, dst, 0b10, 2, emit_width.bits() - 1, emit_width)?;
        self.emit_logic_imm(dst, dst, 0b00, imm_n, immr, imms, emit_width)?;
        self.emit_addsub_reg(dst, temp, dst, false, false, emit_width)?;

        self.emit_bitfield(temp, dst, 0b10, 4, emit_width.bits() - 1, emit_width)?;
        self.emit_addsub_reg(dst, dst, temp, false, false, emit_width)?;
        let (imm_n, immr, imms) = Self::logical_bitmask_imm(m4, emit_width)?;
        self.emit_logic_imm(dst, dst, 0b00, imm_n, immr, imms, emit_width)?;

        for shift in [8, 16, 32] {
            if shift < width.bits() {
                self.emit_bitfield(temp, dst, 0b10, shift, emit_width.bits() - 1, emit_width)?;
                self.emit_addsub_reg(dst, dst, temp, false, false, emit_width)?;
            }
        }
        let (imm_n, immr, imms) = Self::logical_bitmask_imm(final_mask, emit_width)?;
        self.emit_logic_imm(dst, dst, 0b00, imm_n, immr, imms, emit_width)?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_crc32c(
        &mut self,
        dst: VReg,
        crc: VReg,
        data: VReg,
        data_width: OpWidth,
    ) -> Result<(), LowerError> {
        if !self.crc_available {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 native CRC32C requires FEAT_CRC32".into(),
            });
        }

        // CRC32C{B,H,W,X} reads the low 32 bits of Wn as the accumulator,
        // consumes the selected low part of Rm, and writes Wd. The Wd write
        // provides the architectural zero-extension required by x86 CRC32,
        // including its r64 source form. These encodings are naturally safe
        // for every dst/crc/data alias because all sources are read before Wd
        // is committed.
        let base = match data_width {
            OpWidth::W8 => 0x1ac0_5000,  // CRC32CB Wd, Wn, Wm
            OpWidth::W16 => 0x1ac0_5400, // CRC32CH Wd, Wn, Wm
            OpWidth::W32 => 0x1ac0_5800, // CRC32CW Wd, Wn, Wm
            OpWidth::W64 => 0x9ac0_5c00, // CRC32CX Wd, Wn, Xm
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native CRC32C data width {other:?}"),
                });
            }
        };
        let rd = Self::dst_gpr_arm_or_x86(dst)?;
        let rn = Self::gpr_arm_or_x86(crc)?;
        let rm = Self::gpr_arm_or_x86(data)?;
        self.emit(base | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rd));
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_bsf(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        if width == OpWidth::W16 {
            if let Some((dst, result)) = Self::x86_partial_write_scratch(dst, width, &[src], &[])? {
                let scratches = [result];
                self.emit_scratch_save(&scratches);
                self.lower_bsf(Self::arm_x_reg(result), src, width, flags)?;
                self.emit_bitfield(dst, result, 0b01, 0, 15, OpWidth::W64)?;
                self.emit_scratch_restore(&scratches);
                return Ok(());
            }
        }

        if let VReg::Imm(value) = src {
            let emit_width = match width {
                OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
                OpWidth::W64 => OpWidth::W64,
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 native Bsf width {other:?}"),
                    });
                }
            };
            let value = (value as u64) & width.mask();
            let result = if value == 0 {
                0
            } else {
                value.trailing_zeros()
            };
            let dst = Self::dst_gpr_arm_or_x86(dst)?;
            self.lower_bit_scan_flags(dst, src, width, emit_width, flags)?;
            return self.emit_mov_imm(dst, i64::from(result), emit_width);
        }

        let (mask_bits, mask_width) = match width {
            OpWidth::W8 => (3, OpWidth::W32),
            OpWidth::W16 => (4, OpWidth::W32),
            OpWidth::W32 => (5, OpWidth::W32),
            OpWidth::W64 => (6, OpWidth::W64),
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native Bsf width {other:?}"),
                });
            }
        };
        let dst_reg = Self::dst_gpr_arm_or_x86(dst)?;
        let src_reg = Self::gpr_arm_or_x86(src)?;
        let saved_src = if flags.updates_any() && dst_reg == src_reg {
            Self::scratch_regs(&[dst_reg, src_reg], 1)?
        } else {
            Vec::new()
        };
        self.emit_scratch_save(&saved_src);
        if let Some(&saved_src) = saved_src.first() {
            let emit_width = if width == OpWidth::W64 {
                OpWidth::W64
            } else {
                OpWidth::W32
            };
            self.emit_mov_reg(saved_src, src_reg, emit_width)?;
        }

        self.lower_ctz(dst, src, width)?;
        self.lower_bfx(dst, dst, 0, mask_bits, false, mask_width)?;
        let flag_src = saved_src
            .first()
            .copied()
            .map(Self::arm_x_reg)
            .unwrap_or(src);
        self.lower_bit_scan_flags(dst_reg, flag_src, width, mask_width, flags)?;
        self.emit_scratch_restore(&saved_src);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_bsr(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        if width == OpWidth::W16 {
            if let Some((dst, result)) = Self::x86_partial_write_scratch(dst, width, &[src], &[])? {
                let scratches = [result];
                self.emit_scratch_save(&scratches);
                self.lower_bsr(Self::arm_x_reg(result), src, width, flags)?;
                self.emit_bitfield(dst, result, 0b01, 0, 15, OpWidth::W64)?;
                self.emit_scratch_restore(&scratches);
                return Ok(());
            }
        }

        if let VReg::Imm(value) = src {
            let emit_width = match width {
                OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
                OpWidth::W64 => OpWidth::W64,
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 native Bsr width {other:?}"),
                    });
                }
            };
            let value = (value as u64) & width.mask();
            let result = if value == 0 {
                0
            } else {
                u64::BITS - 1 - value.leading_zeros()
            };
            let dst = Self::dst_gpr_arm_or_x86(dst)?;
            self.lower_bit_scan_flags(dst, src, width, emit_width, flags)?;
            return self.emit_mov_imm(dst, i64::from(result), emit_width);
        }

        if !matches!(
            width,
            OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64
        ) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native Bsr width {width:?}"),
            });
        }

        let dst_reg = Self::dst_gpr_arm_or_x86(dst)?;
        let src_reg = Self::gpr_arm_or_x86(src)?;
        let saved_src = if flags.updates_any() && dst_reg == src_reg {
            Self::scratch_regs(&[dst_reg, src_reg], 1)?
        } else {
            Vec::new()
        };
        self.emit_scratch_save(&saved_src);
        if let Some(&saved_src) = saved_src.first() {
            let emit_width = if width == OpWidth::W64 {
                OpWidth::W64
            } else {
                OpWidth::W32
            };
            self.emit_mov_reg(saved_src, src_reg, emit_width)?;
        }

        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            let top_bit = width.bits() - 1;
            self.emit_bitfield(dst_reg, src_reg, 0b10, 0, top_bit, OpWidth::W32)?;
            self.emit_orr_imm_one(dst_reg, dst_reg, OpWidth::W32)?;
            self.emit_dp1(dst_reg, dst_reg, 0b000100, OpWidth::W32)?;
            self.emit_logic_imm(dst_reg, dst_reg, 0b10, 0, 0, 4, OpWidth::W32)?;
            let flag_src = saved_src
                .first()
                .copied()
                .map(Self::arm_x_reg)
                .unwrap_or(src);
            self.lower_bit_scan_flags(dst_reg, flag_src, width, OpWidth::W32, flags)?;
            self.emit_scratch_restore(&saved_src);
            return Ok(());
        }

        let mask_imms = match width {
            OpWidth::W32 => 4,
            OpWidth::W64 => 5,
            _ => unreachable!(),
        };
        self.emit_orr_imm_one(dst_reg, src_reg, width)?;
        self.emit_dp1(dst_reg, dst_reg, 0b000100, width)?;
        let n = Self::sf(width)?;
        self.emit_logic_imm(dst_reg, dst_reg, 0b10, n, 0, mask_imms, width)?;
        let flag_src = saved_src
            .first()
            .copied()
            .map(Self::arm_x_reg)
            .unwrap_or(src);
        self.lower_bit_scan_flags(dst_reg, flag_src, width, width, flags)?;
        self.emit_scratch_restore(&saved_src);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_bmi_result_flags(
        &mut self,
        dst: u8,
        width: OpWidth,
        carry: bool,
    ) -> Result<(), LowerError> {
        match width {
            OpWidth::W8 | OpWidth::W16 => {
                self.emit_logic_flags_from_source(dst, width)?;
                if carry {
                    let scratches = Self::scratch_regs(&[dst], 2)?;
                    let flags = scratches[0];
                    let temp = scratches[1];
                    self.emit_scratch_save(&scratches);
                    self.emit_sysreg(flags, ArmReg::Nzcv, true)?;
                    self.emit_or_nzcv_const(flags, temp, NZCV_C)?;
                    self.emit_sysreg(flags, ArmReg::Nzcv, false)?;
                    self.emit_scratch_restore(&scratches);
                }
                return Ok(());
            }
            OpWidth::W32 | OpWidth::W64 => {
                self.emit_logic_reg_n(31, dst, dst, 0b11, false, width)?;
            }
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native BMI result flag width {other:?}"),
                });
            }
        }
        if carry {
            self.lower_cfinv()?;
        }
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_bzhi_result_flags(
        &mut self,
        dst: u8,
        result_width: OpWidth,
        emit_width: OpWidth,
        carry: bool,
        subword_sign_known_clear: bool,
    ) -> Result<(), LowerError> {
        match result_width {
            OpWidth::W8 | OpWidth::W16 if subword_sign_known_clear => {
                self.lower_bmi_result_flags(dst, emit_width, carry)
            }
            OpWidth::W8 | OpWidth::W16 => {
                let shift = OpWidth::W32.bits() - result_width.bits();
                self.lower_shift_imm(dst, dst, i64::from(shift), ShiftOp::Lsl, OpWidth::W32)?;
                self.emit_logic_reg_n(31, dst, dst, 0b11, false, OpWidth::W32)?;
                if carry {
                    let scratches = Self::scratch_regs(&[dst], 2)?;
                    let flags = scratches[0];
                    let temp = scratches[1];
                    self.emit_scratch_save(&scratches);
                    self.emit_sysreg(flags, ArmReg::Nzcv, true)?;
                    self.emit_or_nzcv_const(flags, temp, NZCV_C)?;
                    self.emit_sysreg(flags, ArmReg::Nzcv, false)?;
                    self.emit_scratch_restore(&scratches);
                }
                self.lower_shift_imm(dst, dst, i64::from(shift), ShiftOp::Lsr, OpWidth::W32)
            }
            OpWidth::W32 | OpWidth::W64 => self.lower_bmi_result_flags(dst, emit_width, carry),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native Bzhi flag width {other:?}"),
            }),
        }
    }

    pub(in crate::lower::aarch64) fn lower_bzhi(
        &mut self,
        dst: VReg,
        src: VReg,
        index: VReg,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        let set_flags = flags.updates_any();
        let bits = match width {
            OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64 => width.bits(),
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native Bzhi width {other:?}"),
                });
            }
        };

        if !set_flags {
            if let VReg::Imm(value) = src {
                if (value as u64 & width.mask()) == 0 {
                    let emit_width = if width == OpWidth::W64 {
                        OpWidth::W64
                    } else {
                        OpWidth::W32
                    };
                    return self.emit_mov_imm(Self::dst_gpr_arm_or_x86(dst)?, 0, emit_width);
                }
            }
        }

        if let VReg::Imm(value) = index {
            let index = ((value as u64) & 0xff) as u32;
            let dst_reg = Self::dst_gpr_arm_or_x86(dst)?;
            let emit_width = if width == OpWidth::W64 {
                OpWidth::W64
            } else {
                OpWidth::W32
            };
            if let VReg::Imm(src_value) = src {
                let src = (src_value as u64) & width.mask();
                let result = if index >= bits {
                    src
                } else {
                    src & ((1_u64 << index) - 1)
                } & width.mask();
                if !self.try_emit_movn_single(dst_reg, result, emit_width)? {
                    self.emit_mov_imm(dst_reg, result as i64, emit_width)?;
                }
                if set_flags {
                    self.lower_bzhi_result_flags(
                        dst_reg,
                        width,
                        emit_width,
                        index >= bits,
                        index < bits,
                    )?;
                }
                return Ok(());
            }

            if index == 0 {
                self.emit_mov_imm(dst_reg, 0, emit_width)?;
                if set_flags {
                    self.lower_bzhi_result_flags(dst_reg, width, emit_width, false, true)?;
                }
                return Ok(());
            }
            if index >= bits {
                match width {
                    OpWidth::W8 | OpWidth::W16 => {
                        self.lower_bfx(dst, src, 0, bits as u8, false, OpWidth::W32)
                    }
                    OpWidth::W32 | OpWidth::W64 => {
                        self.emit_mov_reg(dst_reg, Self::gpr_arm_or_x86(src)?, emit_width)
                    }
                    _ => unreachable!(),
                }?;
                if set_flags {
                    self.lower_bzhi_result_flags(dst_reg, width, emit_width, true, false)?;
                }
                return Ok(());
            }

            let mask = (1_u64 << index) - 1;
            let mask = match width {
                OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => SrcOperand::Imm(mask as u32 as i64),
                OpWidth::W64 => SrcOperand::Imm64(mask as i64),
                _ => unreachable!(),
            };
            self.lower_logic(dst, src, &mask, 0b00, false, false, width)?;
            if set_flags {
                self.lower_bzhi_result_flags(dst_reg, width, emit_width, false, true)?;
            }
            return Ok(());
        }

        let (emit_width, guard_bits): (OpWidth, &[u32]) = match width {
            OpWidth::W8 => (OpWidth::W32, &[3, 4, 5, 6, 7]),
            OpWidth::W16 => (OpWidth::W32, &[4, 5, 6, 7]),
            OpWidth::W32 => (OpWidth::W32, &[5, 6, 7]),
            OpWidth::W64 => (OpWidth::W64, &[6, 7]),
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native register-index Bzhi width {other:?}"),
                });
            }
        };

        let dst = Self::dst_gpr_arm_or_x86(dst)?;
        let src = Self::gpr_arm_or_x86(src)?;
        let index = Self::gpr_arm_or_x86(index)?;
        let scratches = if dst == src || dst == index {
            Self::scratch_regs(&[dst, src, index], 1)?
        } else {
            Vec::new()
        };
        let mask_reg = scratches.first().copied().unwrap_or(dst);
        self.emit_scratch_save(&scratches);

        let mut guards = Vec::with_capacity(guard_bits.len());
        for &bit in guard_bits {
            let offset = self.code.position();
            self.emit_test_branch(index, bit, true, 0)?;
            guards.push((offset, bit));
        }

        self.emit_movn_zero(mask_reg, emit_width)?;
        self.emit_dp2(mask_reg, mask_reg, index, 0b1000, emit_width)?;
        self.emit_logic_reg_n(dst, src, mask_reg, 0b00, true, emit_width)?;
        if set_flags {
            self.lower_bzhi_result_flags(dst, width, width, false, false)?;
        }
        let end_branch = self.code.position();
        self.emit(0x1400_0000);
        for (offset, bit) in guards {
            self.patch_test_branch_to_current(offset, index, bit, true)?;
        }
        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            self.emit_bitfield(dst, src, 0b10, 0, bits - 1, OpWidth::W32)?;
        } else {
            self.emit_mov_reg(dst, src, width)?;
        }
        if set_flags {
            self.lower_bzhi_result_flags(dst, width, width, true, false)?;
        }
        self.patch_branch_to_current(end_branch)?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_bswap(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if let VReg::Imm(value) = src {
            let (result, emit_width) = match width {
                OpWidth::W8 => (value as u64, OpWidth::W64),
                OpWidth::W16 => ((value as u16).swap_bytes() as u64, OpWidth::W32),
                OpWidth::W32 => ((value as u32).swap_bytes() as u64, OpWidth::W32),
                OpWidth::W64 => ((value as u64).swap_bytes(), OpWidth::W64),
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 native Bswap width {other:?}"),
                    });
                }
            };
            let dst = Self::dst_gpr(dst)?;
            if self.try_emit_movn_single(dst, result, emit_width)? {
                return Ok(());
            }
            return self.emit_mov_imm(dst, result as i64, emit_width);
        }

        let opcode = match width {
            OpWidth::W8 => {
                return self.emit_mov_reg(
                    Self::dst_gpr_arm_or_x86(dst)?,
                    Self::gpr_arm_or_x86(src)?,
                    OpWidth::W64,
                );
            }
            OpWidth::W16 => {
                let dst = Self::dst_gpr_arm_or_x86(dst)?;
                self.emit_dp1(dst, Self::gpr_arm_or_x86(src)?, 0b000001, OpWidth::W32)?;
                return self.emit_bitfield(dst, dst, 0b10, 0, 15, OpWidth::W32);
            }
            OpWidth::W32 => 0b000010,
            OpWidth::W64 => 0b000011,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native Bswap width {other:?}"),
                });
            }
        };
        self.emit_dp1(
            Self::dst_gpr_arm_or_x86(dst)?,
            Self::gpr_arm_or_x86(src)?,
            opcode,
            width,
        )
    }

    pub(in crate::lower::aarch64) fn lower_bfx(
        &mut self,
        dst: VReg,
        src: VReg,
        lsb: u8,
        width_bits: u8,
        sign_extend: bool,
        op_width: OpWidth,
    ) -> Result<(), LowerError> {
        let op_bits = Self::bitfield_args("Bfx", lsb, width_bits, op_width)?;
        if let VReg::Imm(value) = src {
            let width_bits = u32::from(width_bits);
            let mask = if width_bits == 64 {
                u64::MAX
            } else {
                (1_u64 << width_bits) - 1
            };
            let extracted = ((value as u64) >> lsb) & mask;
            let result = if sign_extend {
                let sign_bit = 1_u64 << (width_bits - 1);
                if (extracted & sign_bit) != 0 {
                    extracted | !mask
                } else {
                    extracted
                }
            } else {
                extracted
            } & op_width.mask();
            let dst = Self::dst_gpr(dst)?;
            if self.try_emit_movn_single(dst, result, op_width)? {
                return Ok(());
            }
            return self.emit_mov_imm(dst, result as i64, op_width);
        }

        if lsb == 0 && u32::from(width_bits) == op_bits {
            let dst = Self::dst_gpr(dst)?;
            let src = Self::gpr(src)?;
            if op_width == OpWidth::W64 && dst == src {
                return Ok(());
            }
            return self.emit_mov_reg(dst, src, op_width);
        }

        let opc = if sign_extend { 0b00 } else { 0b10 };
        self.emit_bitfield(
            Self::dst_gpr_arm_or_x86(dst)?,
            Self::gpr_arm_or_x86(src)?,
            opc,
            u32::from(lsb),
            u32::from(lsb + width_bits - 1),
            op_width,
        )
    }

    pub(in crate::lower::aarch64) fn lower_bfi(
        &mut self,
        dst: VReg,
        dst_in: VReg,
        src: VReg,
        lsb: u8,
        width_bits: u8,
        op_width: OpWidth,
    ) -> Result<(), LowerError> {
        let op_bits = Self::bitfield_args("Bfi", lsb, width_bits, op_width)?;
        let dst = Self::dst_gpr_arm_or_x86(dst)?;
        let dst_in = Self::gpr_arm_or_x86(dst_in)?;
        if let VReg::Imm(value) = src {
            let low_mask = if width_bits == 64 {
                u64::MAX
            } else {
                (1_u64 << u32::from(width_bits)) - 1
            };
            let inserted = (value as u64) & low_mask;
            if u32::from(width_bits) == op_bits && lsb == 0 {
                if inserted == op_width.mask() {
                    return self.emit_movn_zero(dst, op_width);
                }
                return self.emit_mov_imm_best(dst, inserted as i64, op_width);
            }
            if inserted == 0 && u32::from(width_bits) < op_bits {
                let field_mask = low_mask << lsb;
                let clear_mask = (!field_mask) & op_width.mask();
                if let Ok((n, immr, imms)) = Self::logical_bitmask_imm(clear_mask as i64, op_width)
                {
                    return self.emit_logic_imm(dst, dst_in, 0b00, n, immr, imms, op_width);
                }
            }
            if inserted == low_mask && u32::from(width_bits) < op_bits {
                let field_mask = low_mask << lsb;
                let (n, immr, imms) = Self::logical_bitmask_imm(field_mask as i64, op_width)?;
                return self.emit_logic_imm(dst, dst_in, 0b01, n, immr, imms, op_width);
            }
            if inserted != 0 && u32::from(width_bits) < op_bits {
                let field_mask = low_mask << lsb;
                let inserted_mask = inserted << lsb;
                let clear_mask = (!field_mask) & op_width.mask();
                if let (
                    Ok((clear_n, clear_immr, clear_imms)),
                    Ok((insert_n, insert_immr, insert_imms)),
                ) = (
                    Self::logical_bitmask_imm(clear_mask as i64, op_width),
                    Self::logical_bitmask_imm(inserted_mask as i64, op_width),
                ) {
                    self.emit_logic_imm(
                        dst, dst_in, 0b00, clear_n, clear_immr, clear_imms, op_width,
                    )?;
                    return self.emit_logic_imm(
                        dst,
                        dst,
                        0b01,
                        insert_n,
                        insert_immr,
                        insert_imms,
                        op_width,
                    );
                }
            }
        }
        let src = Self::gpr_arm_or_x86(src)?;

        if u32::from(width_bits) == op_bits && lsb == 0 {
            if op_width == OpWidth::W64 && dst == src {
                return Ok(());
            }
            return self.emit_mov_reg(dst, src, op_width);
        }
        if dst != dst_in {
            if dst == src {
                let scratches = Self::scratch_regs(&[dst, dst_in, src], 1)?;
                let work = scratches[0];
                self.emit_scratch_save(&scratches);
                self.emit_mov_reg(work, src, op_width)?;
                self.emit_mov_reg(dst, dst_in, op_width)?;
                self.emit_bitfield_merge_from_work(dst, work, 0, lsb, width_bits, op_width)?;
                self.emit_scratch_restore(&scratches);
                return Ok(());
            }
            self.emit_mov_reg(dst, dst_in, op_width)?;
        }

        let immr = if lsb == 0 {
            0
        } else {
            op_bits - u32::from(lsb)
        };
        self.emit_bitfield(dst, src, 0b01, immr, u32::from(width_bits - 1), op_width)
    }

    pub(in crate::lower::aarch64) fn rev16_masks(width: OpWidth) -> Option<(i64, i64)> {
        match width {
            OpWidth::W32 => Some((0x00ff_00ff, 0xff00_ff00)),
            OpWidth::W64 => Some((
                0x00ff_00ff_00ff_00ff_u64 as i64,
                0xff00_ff00_ff00_ff00_u64 as i64,
            )),
            _ => None,
        }
    }

    pub(in crate::lower::aarch64) fn is_low_contiguous_mask(mask: u64, width: OpWidth) -> bool {
        mask != 0 && mask != width.mask() && (mask & (mask + 1)) == 0
    }

    pub(in crate::lower::aarch64) fn contiguous_mask_field(mask: u64) -> Option<(u8, u8)> {
        let lsb = mask.trailing_zeros();
        let shifted = mask >> lsb;
        if shifted != 0 && (shifted & (shifted + 1)) == 0 {
            Some((lsb as u8, shifted.count_ones() as u8))
        } else {
            None
        }
    }
}
