use super::super::*;

impl Aarch64Lowerer {
    /// Lower SBB while reconciling the source architecture's carry convention.
    ///
    /// AArch64 SBC consumes and produces C as "no borrow". x86 SBB instead
    /// consumes and produces CF as "borrow", while the x86/AArch64 trampoline
    /// deliberately stores canonical x86 CF directly in NZCV.C. Surround an
    /// x86-register SBB with CFINV so the shared SBC lowering sees its native
    /// convention and the surrounding region continues to see canonical x86
    /// CF. With `FlagUpdate::None`, the second inversion also restores the
    /// input CF exactly; N/Z/V are untouched by both inversions.
    pub(in crate::lower::aarch64) fn lower_sbb(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        set_flags: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if !matches!(dst, VReg::Arch(ArchReg::X86(_))) {
            return self.lower_addsub_carry(dst, src1, src2, true, set_flags, width);
        }

        self.lower_cfinv()?;
        self.lower_addsub_carry(dst, src1, src2, true, set_flags, width)?;
        self.lower_cfinv()
    }

    pub(in crate::lower::aarch64) fn emit_preserve_saved_c_flag(
        &mut self,
        saved_flags: u8,
        flags: u8,
    ) -> Result<(), LowerError> {
        let (imm_n, immr, imms) = Self::logical_bitmask_imm(!(NZCV_C as u32) as i64, OpWidth::W32)?;
        self.emit_sysreg(flags, ArmReg::Nzcv, true)?;
        self.emit_logic_imm(flags, flags, 0b00, imm_n, immr, imms, OpWidth::W32)?;

        let (imm_n, immr, imms) = Self::logical_bitmask_imm(NZCV_C, OpWidth::W32)?;
        self.emit_logic_imm(
            saved_flags,
            saved_flags,
            0b00,
            imm_n,
            immr,
            imms,
            OpWidth::W32,
        )?;
        self.emit_logic_shifted(flags, flags, saved_flags, 0b01, false, 0, 0, OpWidth::W32)?;
        self.emit_sysreg(flags, ArmReg::Nzcv, false)
    }

    pub(in crate::lower::aarch64) fn lower_set_cf(
        &mut self,
        value: bool,
    ) -> Result<(), LowerError> {
        let scratches = Self::scratch_regs(&[], 1)?;
        let flags = scratches[0];
        let mask = if value {
            NZCV_C
        } else {
            !(NZCV_C as u32) as i64
        };
        let opc = if value { 0b01 } else { 0b00 };
        let (imm_n, immr, imms) = Self::logical_bitmask_imm(mask, OpWidth::W32)?;

        self.emit_scratch_save(&scratches);
        self.emit_sysreg(flags, ArmReg::Nzcv, true)?;
        self.emit_logic_imm(flags, flags, opc, imm_n, immr, imms, OpWidth::W32)?;
        self.emit_sysreg(flags, ArmReg::Nzcv, false)?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_cmc_cf(&mut self) -> Result<(), LowerError> {
        let scratches = Self::scratch_regs(&[], 1)?;
        let flags = scratches[0];

        self.emit_scratch_save(&scratches);
        self.emit_sysreg(flags, ArmReg::Nzcv, true)?;
        self.emit_logic_imm_mask(flags, flags, 0b10, NZCV_C, OpWidth::W32)?;
        self.emit_sysreg(flags, ArmReg::Nzcv, false)?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_cfinv(&mut self) -> Result<(), LowerError> {
        if self.flagm_available {
            self.emit_flagm(0b000);
            Ok(())
        } else {
            self.lower_cmc_cf()
        }
    }

    pub(in crate::lower::aarch64) fn lower_axflag_fallback(&mut self) -> Result<(), LowerError> {
        let scratches = Self::scratch_regs(&[], 3)?;
        let flags = scratches[0];
        let result = scratches[1];
        let temp = scratches[2];

        self.emit_scratch_save(&scratches);
        self.emit_sysreg(flags, ArmReg::Nzcv, true)?;

        self.emit_logic_shifted(temp, 31, flags, 0b01, false, 0, 1, OpWidth::W32)?;
        self.emit_logic_imm_mask(result, flags, 0b00, NZCV_C, OpWidth::W32)?;
        self.emit_logic_shifted(result, result, temp, 0b00, true, 0, 0, OpWidth::W32)?;

        self.emit_logic_shifted(temp, flags, flags, 0b01, false, 0, 2, OpWidth::W32)?;
        self.emit_logic_imm_mask(temp, temp, 0b00, NZCV_Z, OpWidth::W32)?;
        self.emit_logic_shifted(result, result, temp, 0b01, false, 0, 0, OpWidth::W32)?;

        self.emit_sysreg(result, ArmReg::Nzcv, false)?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_axflag(&mut self) -> Result<(), LowerError> {
        if self.flagm2_available {
            self.emit_flagm(0b010);
            Ok(())
        } else {
            self.lower_axflag_fallback()
        }
    }

    pub(in crate::lower::aarch64) fn lower_xaflag_fallback(&mut self) -> Result<(), LowerError> {
        let scratches = Self::scratch_regs(&[], 4)?;
        let flags = scratches[0];
        let result = scratches[1];
        let temp = scratches[2];
        let temp2 = scratches[3];

        self.emit_scratch_save(&scratches);
        self.emit_sysreg(flags, ArmReg::Nzcv, true)?;

        self.emit_logic_shifted(result, 31, flags, 0b01, false, 1, 2, OpWidth::W32)?;
        self.emit_logic_shifted(temp, 31, flags, 0b01, false, 1, 1, OpWidth::W32)?;
        self.emit_logic_shifted(result, result, temp, 0b00, true, 0, 0, OpWidth::W32)?;
        self.emit_logic_imm_mask(result, result, 0b00, NZCV_V, OpWidth::W32)?;

        self.emit_logic_shifted(temp, flags, flags, 0b01, false, 1, 1, OpWidth::W32)?;
        self.emit_logic_imm_mask(temp, temp, 0b00, NZCV_C, OpWidth::W32)?;
        self.emit_logic_shifted(result, result, temp, 0b01, false, 0, 0, OpWidth::W32)?;

        self.emit_logic_shifted(temp, 31, flags, 0b01, false, 0, 1, OpWidth::W32)?;
        self.emit_logic_shifted(temp, temp, flags, 0b00, false, 0, 0, OpWidth::W32)?;
        self.emit_logic_imm_mask(temp, temp, 0b00, NZCV_Z, OpWidth::W32)?;
        self.emit_logic_shifted(result, result, temp, 0b01, false, 0, 0, OpWidth::W32)?;

        self.emit_logic_shifted(temp, 31, flags, 0b01, false, 0, 1, OpWidth::W32)?;
        self.emit_logic_shifted(temp2, 31, flags, 0b01, false, 0, 2, OpWidth::W32)?;
        self.emit_logic_shifted(temp, temp, temp2, 0b01, false, 0, 0, OpWidth::W32)?;
        self.emit_logic_imm_mask(temp, temp, 0b00, NZCV_N, OpWidth::W32)?;
        self.emit_logic_imm_mask(temp, temp, 0b10, NZCV_N, OpWidth::W32)?;
        self.emit_logic_shifted(result, result, temp, 0b01, false, 0, 0, OpWidth::W32)?;

        self.emit_sysreg(result, ArmReg::Nzcv, false)?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_xaflag(&mut self) -> Result<(), LowerError> {
        if self.flagm2_available {
            self.emit_flagm(0b001);
            Ok(())
        } else {
            self.lower_xaflag_fallback()
        }
    }

    pub(in crate::lower::aarch64) fn matches_axflag_ops(ops: &[SmirOp]) -> bool {
        if ops.len() < 8 {
            return false;
        }
        let nzcv = VReg::Arch(ArchReg::Arm(ArmReg::Nzcv));
        let Some(v_to_z) = Self::op_dst(&ops[0].kind) else {
            return false;
        };
        let Some(z_or_v) = Self::op_dst(&ops[1].kind) else {
            return false;
        };
        let Some(z_bit) = Self::op_dst(&ops[2].kind) else {
            return false;
        };
        let Some(v_to_c) = Self::op_dst(&ops[3].kind) else {
            return false;
        };
        let Some(c_raw) = Self::op_dst(&ops[4].kind) else {
            return false;
        };
        let Some(c_bit) = Self::op_dst(&ops[5].kind) else {
            return false;
        };
        let Some(result) = Self::op_dst(&ops[6].kind) else {
            return false;
        };

        Self::flagm_shl(&ops[0].kind, v_to_z, nzcv, 2)
            && Self::flagm_or_reg(&ops[1].kind, z_or_v, nzcv, v_to_z)
            && Self::flagm_and_imm(&ops[2].kind, z_bit, z_or_v, NZCV_Z)
            && Self::flagm_shl(&ops[3].kind, v_to_c, nzcv, 1)
            && Self::flagm_and_imm(&ops[4].kind, c_raw, nzcv, NZCV_C)
            && Self::flagm_andnot_reg(&ops[5].kind, c_bit, c_raw, v_to_c)
            && Self::flagm_or_reg(&ops[6].kind, result, z_bit, c_bit)
            && Self::flagm_mov_to_nzcv(&ops[7].kind, result)
    }

    pub(in crate::lower::aarch64) fn matches_xaflag_ops(ops: &[SmirOp]) -> bool {
        if ops.len() < 16 {
            return false;
        }
        let nzcv = VReg::Arch(ArchReg::Arm(ArmReg::Nzcv));
        let Some(shl1) = Self::op_dst(&ops[0].kind) else {
            return false;
        };
        let Some(shl2) = Self::op_dst(&ops[1].kind) else {
            return false;
        };
        let Some(has_c_or_z_as_n) = Self::op_dst(&ops[2].kind) else {
            return false;
        };
        let Some(n_bit) = Self::op_dst(&ops[3].kind) else {
            return false;
        };
        let Some(z_raw) = Self::op_dst(&ops[4].kind) else {
            return false;
        };
        let Some(z_bit) = Self::op_dst(&ops[5].kind) else {
            return false;
        };
        let Some(shr1) = Self::op_dst(&ops[6].kind) else {
            return false;
        };
        let Some(c_or_z) = Self::op_dst(&ops[7].kind) else {
            return false;
        };
        let Some(c_bit) = Self::op_dst(&ops[8].kind) else {
            return false;
        };
        let Some(shr2) = Self::op_dst(&ops[9].kind) else {
            return false;
        };
        let Some(v_unmasked) = Self::op_dst(&ops[10].kind) else {
            return false;
        };
        let Some(v_bit) = Self::op_dst(&ops[11].kind) else {
            return false;
        };
        let Some(nz) = Self::op_dst(&ops[12].kind) else {
            return false;
        };
        let Some(cv) = Self::op_dst(&ops[13].kind) else {
            return false;
        };
        let Some(result) = Self::op_dst(&ops[14].kind) else {
            return false;
        };

        Self::flagm_shl(&ops[0].kind, shl1, nzcv, 1)
            && Self::flagm_shl(&ops[1].kind, shl2, nzcv, 2)
            && Self::flagm_or_reg(&ops[2].kind, has_c_or_z_as_n, shl1, shl2)
            && Self::flagm_andnot_reg(&ops[3].kind, n_bit, VReg::Imm(NZCV_N), has_c_or_z_as_n)
            && Self::flagm_and_imm(&ops[4].kind, z_raw, nzcv, NZCV_Z)
            && Self::flagm_and_reg(&ops[5].kind, z_bit, z_raw, shl1)
            && Self::flagm_shr(&ops[6].kind, shr1, nzcv, 1)
            && Self::flagm_or_reg(&ops[7].kind, c_or_z, nzcv, shr1)
            && Self::flagm_and_imm(&ops[8].kind, c_bit, c_or_z, NZCV_C)
            && Self::flagm_shr(&ops[9].kind, shr2, nzcv, 2)
            && Self::flagm_andnot_reg(&ops[10].kind, v_unmasked, shr2, shr1)
            && Self::flagm_and_imm(&ops[11].kind, v_bit, v_unmasked, NZCV_V)
            && Self::flagm_or_reg(&ops[12].kind, nz, n_bit, z_bit)
            && Self::flagm_or_reg(&ops[13].kind, cv, c_bit, v_bit)
            && Self::flagm_or_reg(&ops[14].kind, result, nz, cv)
            && Self::flagm_mov_to_nzcv(&ops[15].kind, result)
    }
}
