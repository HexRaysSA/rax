use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn lower_rep_stos(
        &mut self,
        dst: VReg,
        src: VReg,
        count: VReg,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let dst = Self::dst_gpr_arm_or_x86(dst)?;
        let src = Self::gpr_arm_or_x86(src)?;
        let count = Self::dst_gpr_arm_or_x86(count)?;
        let size = Self::mem_size(width)?;
        let stride = width.bytes() as i64;
        let scratches = Self::scratch_regs(&[dst, src, count], 2)?;
        let addr = scratches[0];
        let remaining = scratches[1];

        self.emit_scratch_save(&scratches);
        self.emit_mov_reg(addr, dst, OpWidth::W64)?;
        self.emit_mov_reg(remaining, count, OpWidth::W64)?;

        let loop_start = self.code.position();
        let done = self.code.position();
        self.emit(0xb400_0000 | u32::from(remaining));
        self.emit_ldst_unsigned(src, addr, size, 0b00, 0);
        self.emit_addsub_imm(addr, addr, stride, false, false, OpWidth::W64)?;
        self.emit_addsub_imm(remaining, remaining, 1, true, false, OpWidth::W64)?;
        self.emit_branch_to_offset(loop_start)?;

        self.patch_compare_branch_to_current(done, remaining, false)?;
        self.emit_mov_reg(dst, addr, OpWidth::W64)?;
        self.emit_mov_reg(count, remaining, OpWidth::W64)?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn io_width(width: MemWidth) -> Result<(), LowerError> {
        match width {
            MemWidth::B1 | MemWidth::B2 | MemWidth::B4 => Ok(()),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native I/O width {other:?}"),
            }),
        }
    }

    pub(in crate::lower::aarch64) fn lower_io_in(
        &mut self,
        dst: VReg,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        Self::io_width(width)?;
        let dst = Self::dst_gpr_arm_or_x86(dst)?;
        self.emit_mov_imm(dst, 0, OpWidth::W64)
    }

    pub(in crate::lower::aarch64) fn lower_io_out(
        &mut self,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        Self::io_width(width)
    }
}
