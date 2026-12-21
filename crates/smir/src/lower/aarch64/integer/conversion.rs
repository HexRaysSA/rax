use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn lower_extend(
        &mut self,
        dst: VReg,
        src: VReg,
        from_width: OpWidth,
        to_width: OpWidth,
        sign_extend: bool,
    ) -> Result<(), LowerError> {
        let from_bits = from_width.bits();
        let to_bits = to_width.bits();
        if from_bits > to_bits
            || !matches!(
                to_width,
                OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64
            )
        {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native extend from {from_width:?} to {to_width:?}"),
            });
        }

        // An x86 byte/word destination is a partial register write: the
        // extended value replaces only the low 8/16 bits and the rest of the
        // architectural GPR survives. Compute the narrow result in a scratch
        // register before merging it so destructive forms such as CBW
        // (dst == src) still read the original source byte.
        if matches!(dst, VReg::Arch(ArchReg::X86(_)))
            && matches!(to_width, OpWidth::W8 | OpWidth::W16)
        {
            let dst_reg = Self::dst_gpr_arm_or_x86(dst)?;
            let mut avoid = vec![dst_reg];
            if !matches!(src, VReg::Imm(_)) {
                avoid.push(Self::gpr_arm_or_x86(src)?);
            }
            let scratches = Self::scratch_regs(&avoid, 1)?;
            self.emit_scratch_save(&scratches);
            self.lower_extend(
                VReg::Arch(ArchReg::Arm(ArmReg::X(scratches[0]))),
                src,
                from_width,
                to_width,
                sign_extend,
            )?;
            self.emit_bitfield(dst_reg, scratches[0], 0b01, 0, to_bits - 1, OpWidth::W64)?;
            self.emit_scratch_restore(&scratches);
            return Ok(());
        }

        if let VReg::Imm(value) = src {
            let emit_width = if to_width == OpWidth::W64 {
                OpWidth::W64
            } else {
                OpWidth::W32
            };
            let mut result = (value as u64) & from_width.mask();
            if sign_extend && (result & from_width.sign_bit()) != 0 {
                result |= !from_width.mask();
            }
            result &= to_width.mask();
            let dst = Self::dst_gpr_arm_or_x86(dst)?;
            if self.try_emit_movn_single(dst, result, emit_width)? {
                return Ok(());
            }
            return self.emit_mov_imm(dst, result as i64, emit_width);
        }

        let dst = Self::dst_gpr_arm_or_x86(dst)?;
        let src = Self::gpr_arm_or_x86(src)?;
        if from_bits == to_bits {
            if matches!(to_width, OpWidth::W8 | OpWidth::W16) {
                return self.emit_bitfield(dst, src, 0b10, 0, from_bits - 1, OpWidth::W32);
            }
            if to_width == OpWidth::W64 && dst == src {
                return Ok(());
            }
            return self.emit_mov_reg(dst, src, to_width);
        }
        let emit_width = if to_width == OpWidth::W64 {
            OpWidth::W64
        } else {
            OpWidth::W32
        };
        self.emit_bitfield(
            dst,
            src,
            if sign_extend { 0b00 } else { 0b10 },
            0,
            from_bits - 1,
            emit_width,
        )?;
        if sign_extend && matches!(to_width, OpWidth::W8 | OpWidth::W16) {
            self.emit_bitfield(dst, dst, 0b10, 0, to_bits - 1, OpWidth::W32)?;
        }
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_truncate(
        &mut self,
        dst: VReg,
        src: VReg,
        to_width: OpWidth,
    ) -> Result<(), LowerError> {
        if !matches!(
            to_width,
            OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64
        ) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native Truncate width {to_width:?}"),
            });
        }

        if let VReg::Imm(value) = src {
            let emit_width = if to_width == OpWidth::W64 {
                OpWidth::W64
            } else {
                OpWidth::W32
            };
            let result = (value as u64) & to_width.mask();
            let dst = Self::dst_gpr(dst)?;
            if self.try_emit_movn_single(dst, result, emit_width)? {
                return Ok(());
            }
            return self.emit_mov_imm(dst, result as i64, emit_width);
        }

        match to_width {
            OpWidth::W8 | OpWidth::W16 => {
                self.lower_bfx(dst, src, 0, to_width.bits() as u8, false, OpWidth::W64)
            }
            OpWidth::W32 | OpWidth::W64 => {
                let dst = Self::dst_gpr_arm_or_x86(dst)?;
                let src = Self::gpr_arm_or_x86(src)?;
                if to_width == OpWidth::W64 && dst == src {
                    return Ok(());
                }
                self.emit_mov_reg(dst, src, to_width)
            }
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native Truncate width {other:?}"),
            }),
        }
    }
}
