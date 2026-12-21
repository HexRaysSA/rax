use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn lower_cmove(
        &mut self,
        dst: VReg,
        src: VReg,
        cond: Condition,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if !matches!(
            width,
            OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64
        ) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native CMove width {width:?}"),
            });
        }

        if let VReg::Imm(value) = src {
            return self.lower_cmove_imm(dst, value, cond, width);
        }

        // W8/W16 conditional moves write only a sub-register. A false condition must
        // leave the ENTIRE destination unchanged (SMIR CMove does nothing on the
        // false path). Lower as a branch over a partial write so nothing is written
        // when the condition fails: for an x86 destination the true path MERGES the
        // low bits (upper bits preserved, matching `write_x86_partial`); for a
        // non-x86 destination it zero-extends the low bits. The previous
        // CSEL-then-UXTB always wrote (and truncated) the destination — corrupting it
        // on the false path. (#15)
        if matches!(width, OpWidth::W8 | OpWidth::W16) && cond != Condition::Always {
            let is_x86_dst = matches!(dst, VReg::Arch(ArchReg::X86(_)));
            let dst_reg = Self::dst_gpr_arm_or_x86(dst)?;
            let src_reg = Self::gpr_arm_or_x86(src)?;
            let imms = if width == OpWidth::W8 { 7 } else { 15 };
            let skips = self.emit_skip_if_cond_false(cond)?;
            if is_x86_dst {
                // BFI Xdst, Xsrc, #0, #n: insert the low n bits, preserve the rest.
                self.emit_bitfield(dst_reg, src_reg, 0b01, 0, imms, OpWidth::W64)?;
            } else {
                // UBFX Wdst, Wsrc, #0, #n: zero-extend the low n bits.
                self.emit_bitfield(dst_reg, src_reg, 0b10, 0, imms, OpWidth::W32)?;
            }
            for (off, inv) in skips {
                self.patch_cond_branch_to_current(off, inv)?;
            }
            return Ok(());
        }

        if src == dst {
            let dst = Self::dst_gpr_arm_or_x86(dst)?;
            return self.finish_cmove_width(dst, width);
        }

        if cond == Condition::Always {
            return self.lower_select_mov(dst, &Self::vreg_src(src), width);
        }

        let dst = Self::dst_gpr_arm_or_x86(dst)?;
        let src = Self::gpr_arm_or_x86(src)?;
        if let Some(code) = self.guest_cond_code_opt(cond)? {
            return self.emit_cond_select(dst, src, dst, code, 0, 0, width);
        }
        let skips = self.emit_skip_if_cond_false(cond)?;
        self.emit_mov_reg(dst, src, width)?;
        for (off, inv) in skips {
            self.patch_cond_branch_to_current(off, inv)?;
        }
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_select(
        &mut self,
        dst: VReg,
        cond: VReg,
        src_true: VReg,
        src_false: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if src_true == src_false {
            return self.lower_select_mov(dst, &Self::vreg_src(src_true), width);
        }

        match cond {
            VReg::Imm(value) => {
                let src = match if value != 0 { src_true } else { src_false } {
                    VReg::Imm(value) => SrcOperand::Imm(value),
                    reg => SrcOperand::Reg(reg),
                };
                self.lower_select_mov(dst, &src, width)
            }
            other => {
                let cond = Self::gpr_arm_or_x86(other)?;
                let true_src = Self::vreg_src(src_true);
                let false_src = Self::vreg_src(src_false);

                if width == OpWidth::W64 && src_true == dst {
                    let skip_false = self.code.position();
                    self.emit(0xb500_0000 | (cond as u32));
                    self.lower_select_mov(dst, &false_src, width)?;
                    return self.patch_compare_branch_to_current(skip_false, cond, true);
                }

                if width == OpWidth::W64 && src_false == dst {
                    let skip_true = self.code.position();
                    self.emit(0xb400_0000 | (cond as u32));
                    self.lower_select_mov(dst, &true_src, width)?;
                    return self.patch_compare_branch_to_current(skip_true, cond, false);
                }

                let false_branch = self.code.position();
                self.emit(0xb400_0000 | (cond as u32));
                self.lower_select_mov(dst, &true_src, width)?;

                let end_branch = self.code.position();
                self.emit(0x1400_0000);
                self.patch_compare_branch_to_current(false_branch, cond, false)?;

                self.lower_select_mov(dst, &false_src, width)?;
                self.patch_branch_to_current(end_branch)
            }
        }
    }
}
