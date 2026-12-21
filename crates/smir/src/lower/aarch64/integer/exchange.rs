use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn lower_xchg(
        &mut self,
        reg1: VReg,
        reg2: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let x86_partial = matches!(reg1, VReg::Arch(ArchReg::X86(_)))
            && matches!(reg2, VReg::Arch(ArchReg::X86(_)))
            && matches!(width, OpWidth::W8 | OpWidth::W16);
        let reg1 = Self::dst_gpr_arm_or_x86(reg1)?;
        let reg2 = Self::dst_gpr_arm_or_x86(reg2)?;
        if x86_partial {
            if reg1 == reg2 {
                return Ok(());
            }
            let scratches = Self::scratch_regs(&[reg1, reg2], 1)?;
            let top_bit = width.bits() - 1;
            self.emit_scratch_save(&scratches);
            self.emit_bitfield(scratches[0], reg1, 0b10, 0, top_bit, OpWidth::W32)?;
            self.emit_bitfield(reg1, reg2, 0b01, 0, top_bit, OpWidth::W64)?;
            self.emit_bitfield(reg2, scratches[0], 0b01, 0, top_bit, OpWidth::W64)?;
            self.emit_scratch_restore(&scratches);
            return Ok(());
        }
        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            let top_bit = width.bits() - 1;
            if reg1 == reg2 {
                return self.emit_bitfield(reg1, reg1, 0b10, 0, top_bit, OpWidth::W32);
            }

            self.emit_logic_reg_n(reg1, reg1, reg2, 0b10, false, OpWidth::W32)?;
            self.emit_logic_reg_n(reg2, reg1, reg2, 0b10, false, OpWidth::W32)?;
            self.emit_logic_reg_n(reg1, reg1, reg2, 0b10, false, OpWidth::W32)?;
            self.emit_bitfield(reg1, reg1, 0b10, 0, top_bit, OpWidth::W32)?;
            return self.emit_bitfield(reg2, reg2, 0b10, 0, top_bit, OpWidth::W32);
        }
        if reg1 == reg2 {
            if width == OpWidth::W64 {
                return Ok(());
            }
            return self.emit_mov_reg(reg1, reg1, width);
        }

        self.emit_logic_reg_n(reg1, reg1, reg2, 0b10, false, width)?;
        self.emit_logic_reg_n(reg2, reg1, reg2, 0b10, false, width)?;
        self.emit_logic_reg_n(reg1, reg1, reg2, 0b10, false, width)
    }
}
