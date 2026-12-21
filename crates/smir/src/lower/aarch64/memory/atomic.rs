use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn lower_prefetch(
        &mut self,
        addr: &Address,
        write: bool,
        guest_pc: u64,
    ) -> Result<(), LowerError> {
        let prfop = if write { 0b10000 } else { 0b00000 };
        if let Address::PcRel { offset, base, .. } = addr {
            let base = base.unwrap_or(guest_pc) as i64;
            let target = base.wrapping_add(*offset);
            let insn_pc = guest_pc as i64;
            let imm19 = Self::literal_scaled_imm19("AArch64 PRFM literal", target, insn_pc)?;
            self.emit_prfm_literal(prfop, imm19);
            return Ok(());
        }

        self.lower_mem_access(prfop, addr, 3, 0b10)
    }

    pub(in crate::lower::aarch64) fn exclusive_base_gpr(addr: &Address) -> Result<u8, LowerError> {
        match addr {
            Address::Direct(base) => Self::base_gpr(*base),
            Address::BaseOffset { base, offset, .. } if *offset == 0 => Self::base_gpr(*base),
            Address::BaseOffset { offset, .. } => Err(LowerError::InvalidOperand {
                op: "AArch64 native exclusive memory offset".into(),
                operand: format!("{offset:#x}"),
            }),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native exclusive memory address {other:?}"),
            }),
        }
    }

    pub(in crate::lower::aarch64) fn lower_ldclr(
        &mut self,
        dst: VReg,
        addr: &Address,
        src: VReg,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let rt = Self::dst_gpr_arm_or_x86(dst)?;
        let rs = Self::gpr_arm_or_x86(src)?;
        let size = Self::mem_size(width)?;
        let (acquire, release) = Self::atomic_order_bits(order);
        let (scratches, rn) = self.lower_atomic_addr_to_base(&[rt, rs], addr)?;
        if self.lse_available {
            self.emit_atomic_rmw(rt, rn, rs, size, acquire, release, 0, 0b001);
        } else {
            self.lower_ldclr_exclusive_loop(rt, rn, rs, width, size, acquire, release)?;
        }
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn cas_compare_width(
        width: MemWidth,
    ) -> Result<OpWidth, LowerError> {
        match width {
            MemWidth::B1 | MemWidth::B2 | MemWidth::B4 => Ok(OpWidth::W32),
            MemWidth::B8 => Ok(OpWidth::W64),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native CAS width {other:?}"),
            }),
        }
    }
}
