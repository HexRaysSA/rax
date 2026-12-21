use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn lower_inc_dec(
        &mut self,
        dst: VReg,
        src: VReg,
        decrement: bool,
        set_flags: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if let Some((dst_reg, result)) = Self::x86_partial_write_scratch(dst, width, &[src], &[])? {
            let scratches = [result];
            self.emit_scratch_save(&scratches);
            self.lower_inc_dec(Self::arm_x_reg(result), src, decrement, set_flags, width)?;
            self.emit_bitfield(dst_reg, result, 0b01, 0, width.bits() - 1, OpWidth::W64)?;
            self.emit_scratch_restore(&scratches);
            return Ok(());
        }

        if !set_flags {
            if let VReg::Imm(value) = src {
                let emit_width = match width {
                    OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
                    OpWidth::W64 => OpWidth::W64,
                    other => {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("AArch64 native Inc/Dec width {other:?}"),
                        });
                    }
                };
                let value = (value as u64) & width.mask();
                let result = if decrement {
                    value.wrapping_sub(1)
                } else {
                    value.wrapping_add(1)
                } & width.mask();
                let dst = Self::dst_gpr_arm_or_x86(dst)?;
                if self.try_emit_movn_single(dst, result, emit_width)? {
                    return Ok(());
                }
                return self.emit_mov_imm(dst, result as i64, emit_width);
            }
        }

        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            if set_flags {
                return self.lower_subword_inc_dec_with_flags(dst, src, decrement, width);
            }

            let dst = Self::dst_gpr_arm_or_x86(dst)?;
            self.emit_addsub_imm(
                dst,
                Self::gpr_arm_or_x86(src)?,
                1,
                decrement,
                false,
                OpWidth::W32,
            )?;
            let imms = if width == OpWidth::W8 { 7 } else { 15 };
            return self.emit_bitfield(dst, dst, 0b10, 0, imms, OpWidth::W32);
        }

        if set_flags {
            let dst = Self::dst_or_zero_for_flags_arm_or_x86(dst, true)?;
            let src = Self::gpr_arm_or_x86(src)?;
            let scratches = Self::scratch_regs(&[dst, src], 2)?;
            let saved_flags = scratches[0];
            let flags = scratches[1];
            self.emit_scratch_save(&scratches);
            self.emit_sysreg(saved_flags, ArmReg::Nzcv, true)?;
            self.emit_addsub_imm(dst, src, 1, decrement, true, width)?;
            self.emit_preserve_saved_c_flag(saved_flags, flags)?;
            self.emit_scratch_restore(&scratches);
            return Ok(());
        }

        self.lower_addsub(dst, src, &SrcOperand::Imm(1), decrement, false, width)
    }

    pub(in crate::lower::aarch64) fn lower_cwd(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if let VReg::Imm(value) = src {
            let emit_width = match width {
                OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
                OpWidth::W64 => OpWidth::W64,
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 native Cwd width {other:?}"),
                    });
                }
            };
            let value = (value as u64) & width.mask();
            let result = if (value & width.sign_bit()) != 0 {
                width.mask()
            } else {
                0
            };
            let dst = Self::dst_gpr(dst)?;
            if matches!(width, OpWidth::W32 | OpWidth::W64) && result == width.mask() {
                return self.emit_movn_zero(dst, emit_width);
            }
            return self.emit_mov_imm(dst, result as i64, emit_width);
        }

        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            let sign_bit = width.bits() - 1;
            let dst_reg = Self::dst_gpr_arm_or_x86(dst)?;
            let src_reg = Self::gpr_arm_or_x86(src)?;
            // For an x86 destination, a W8/W16 write is PARTIAL: only the low 8/16
            // bits receive the sign mask; the rest of the register is preserved
            // (matching the interpreter's `write_x86_partial`). Build the sign mask
            // in a scratch register and merge it with BFI rather than overwriting
            // the whole destination (which cleared the preserved upper bits). (#31)
            if matches!(dst, VReg::Arch(ArchReg::X86(_))) {
                let scratch = Self::scratch_regs(&[dst_reg, src_reg], 1)?[0];
                self.emit_scratch_save(&[scratch]);
                // scratch = sign-extend(src[sign_bit]) -> 0 or all-ones; its low
                // `width` bits are the x86 sign mask (0x00.. or 0xff/0xffff).
                self.emit_bitfield(scratch, src_reg, 0b00, sign_bit, sign_bit, OpWidth::W32)?;
                // BFI Xdst, Xscratch, #0, #width: merge low bits, preserve the rest.
                self.emit_bitfield(dst_reg, scratch, 0b01, 0, sign_bit, OpWidth::W64)?;
                self.emit_scratch_restore(&[scratch]);
                return Ok(());
            }
            // Non-x86 destination: full zero-extended write of the sign mask.
            self.emit_bitfield(dst_reg, src_reg, 0b00, sign_bit, sign_bit, OpWidth::W32)?;
            return self.emit_bitfield(dst_reg, dst_reg, 0b10, 0, sign_bit, OpWidth::W32);
        }
        let bits = width.bits();
        self.lower_shift_imm(
            Self::dst_gpr_arm_or_x86(dst)?,
            Self::gpr_arm_or_x86(src)?,
            i64::from(bits - 1),
            ShiftOp::Asr,
            width,
        )
    }

    pub(in crate::lower::aarch64) fn lower_not(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if matches!(dst, VReg::Arch(ArchReg::X86(_))) && matches!(width, OpWidth::W8 | OpWidth::W16)
        {
            let dst_reg = Self::dst_gpr_arm_or_x86(dst)?;
            let mut avoid = vec![dst_reg];
            if !matches!(src, VReg::Imm(_)) {
                avoid.push(Self::gpr_arm_or_x86(src)?);
            }
            let scratches = Self::scratch_regs(&avoid, 1)?;
            self.emit_scratch_save(&scratches);
            self.lower_not(
                VReg::Arch(ArchReg::Arm(ArmReg::X(scratches[0]))),
                src,
                width,
            )?;
            self.emit_bitfield(
                dst_reg,
                scratches[0],
                0b01,
                0,
                width.bits() - 1,
                OpWidth::W64,
            )?;
            self.emit_scratch_restore(&scratches);
            return Ok(());
        }

        let dst = Self::dst_gpr_arm_or_x86(dst)?;
        if let VReg::Imm(value) = src {
            let emit_width = match width {
                OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
                OpWidth::W64 => OpWidth::W64,
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 native Not width {other:?}"),
                    });
                }
            };
            let value = (!(value as u64)) & width.mask();
            if self.try_emit_movn_single(dst, value, emit_width)? {
                return Ok(());
            }
            return self.emit_mov_imm(dst, value as i64, emit_width);
        }

        let src = Self::gpr_arm_or_x86(src)?;
        match width {
            OpWidth::W8 | OpWidth::W16 => {
                self.emit_logic_reg_n(dst, 31, src, 0b01, true, OpWidth::W32)?;
                let imms = if width == OpWidth::W8 { 7 } else { 15 };
                self.emit_bitfield(dst, dst, 0b10, 0, imms, OpWidth::W32)
            }
            OpWidth::W32 | OpWidth::W64 => self.emit_logic_reg_n(dst, 31, src, 0b01, true, width),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native Not width {other:?}"),
            }),
        }
    }
}
