use super::*;

impl RiscVAarch64Lowerer {
    fn int_crypto_op_code(op: RvOp) -> Result<i64, LowerError> {
        let code = match op {
            RvOp::Clmul => RiscVIntCryptoOpCode::Clmul,
            RvOp::Clmulh => RiscVIntCryptoOpCode::Clmulh,
            RvOp::Clmulr => RiscVIntCryptoOpCode::Clmulr,
            RvOp::Xperm4 => RiscVIntCryptoOpCode::Xperm4,
            RvOp::Xperm8 => RiscVIntCryptoOpCode::Xperm8,
            RvOp::Sha512Sig0l => RiscVIntCryptoOpCode::Sha512Sig0l,
            RvOp::Sha512Sig0h => RiscVIntCryptoOpCode::Sha512Sig0h,
            RvOp::Sha512Sig1l => RiscVIntCryptoOpCode::Sha512Sig1l,
            RvOp::Sha512Sig1h => RiscVIntCryptoOpCode::Sha512Sig1h,
            RvOp::Sha512Sum0r => RiscVIntCryptoOpCode::Sha512Sum0r,
            RvOp::Sha512Sum1r => RiscVIntCryptoOpCode::Sha512Sum1r,
            RvOp::Sm4ed => RiscVIntCryptoOpCode::Sm4ed,
            RvOp::Sm4ks => RiscVIntCryptoOpCode::Sm4ks,
            RvOp::Aes32esi => RiscVIntCryptoOpCode::Aes32esi,
            RvOp::Aes32esmi => RiscVIntCryptoOpCode::Aes32esmi,
            RvOp::Aes32dsi => RiscVIntCryptoOpCode::Aes32dsi,
            RvOp::Aes32dsmi => RiscVIntCryptoOpCode::Aes32dsmi,
            RvOp::Aes64es => RiscVIntCryptoOpCode::Aes64es,
            RvOp::Aes64esm => RiscVIntCryptoOpCode::Aes64esm,
            RvOp::Aes64ds => RiscVIntCryptoOpCode::Aes64ds,
            RvOp::Aes64dsm => RiscVIntCryptoOpCode::Aes64dsm,
            RvOp::Aes64im => RiscVIntCryptoOpCode::Aes64im,
            RvOp::Aes64ks1i => RiscVIntCryptoOpCode::Aes64ks1i,
            RvOp::Aes64ks2 => RiscVIntCryptoOpCode::Aes64ks2,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("RISC-V AArch64 integer-crypto operation {other:?}"),
                });
            }
        };
        Ok(code as i64)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_int_crypto(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        op: RvOp,
        imm: u8,
        xlen: u8,
    ) -> Result<(), LowerError> {
        if !matches!(xlen, 32 | 64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V AArch64 integer-crypto XLEN {xlen}"),
            });
        }
        self.load_vreg_to(src1, 1, OpWidth::W64)?;
        self.load_vreg_to(src2, 2, OpWidth::W64)?;
        self.emit_mov_imm(0, Self::int_crypto_op_code(op)?, OpWidth::W64)?;
        self.emit_mov_imm(3, i64::from(imm), OpWidth::W64)?;
        self.emit_mov_imm(4, i64::from(xlen), OpWidth::W64)?;
        self.emit_ldst_unsigned(TARGET, STATE, true, Regs::INT_CRYPTO_FN_OFFSET as u32);
        self.emit_blr(TARGET);
        self.store_reg_to(dst, 0, OpWidth::W64)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_rv_fp(
        &mut self,
        dst: VReg,
        fcsr_dst: VReg,
        src1: VReg,
        src2: VReg,
        src3: VReg,
        fcsr_src: VReg,
        op: RvOp,
        rm_field: u8,
        xlen: u8,
        pc: u64,
    ) -> Result<(), LowerError> {
        if !matches!(xlen, 32 | 64) || rm_field > 7 {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V AArch64 scalar-FP parameters XLEN={xlen}, rm={rm_field}"),
            });
        }
        if xlen == 32 && rax_model_riscv::float::fp_requires_rv64(op) {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V AArch64 RV64-only scalar-FP operation {op:?}"),
            });
        }
        let op_code = RiscVFpOpCode::from_op(op).ok_or_else(|| LowerError::UnsupportedOp {
            op: format!("RISC-V AArch64 scalar-FP operation {op:?}"),
        })? as i64;

        self.load_vreg_to(src1, 3, OpWidth::W64)?;
        self.load_vreg_to(src2, 4, OpWidth::W64)?;
        self.load_vreg_to(src3, 5, OpWidth::W64)?;
        self.load_vreg_to(fcsr_src, 2, OpWidth::W64)?;
        self.emit_mov_imm(0, op_code, OpWidth::W64)?;
        self.emit_mov_imm(1, i64::from(rm_field), OpWidth::W64)?;
        self.emit_ldst_unsigned(TARGET, STATE, true, Regs::FP_FN_OFFSET as u32);
        self.emit_blr(TARGET);

        self.emit_mov_imm(TMP0, RISCV_FP_RESULT_INVALID as i64, OpWidth::W64)?;
        self.emit_addsub_reg(31, 1, TMP0, true, true, OpWidth::W64)?;
        let valid = self.emit_cond_branch_placeholder(Self::condition_code(Condition::Ne)?);
        self.emit_arch_exit(pc, EXIT_TRAP)?;
        self.patch_cond_branch_to_current(valid, Self::condition_code(Condition::Ne)?)?;
        if xlen == 32 && rax_model_riscv::float::fp_writes_int_dst(op) {
            self.emit_mov_reg(0, 0, OpWidth::W32)?;
        }
        self.store_reg_to(dst, 0, OpWidth::W64)?;
        self.store_reg_to(fcsr_dst, 1, OpWidth::W64)
    }

    pub(super) fn lower_rv_vector(
        &mut self,
        insn: u32,
        xlen: u8,
        state: &crate::ir::ops::RvVectorState,
        pc: u64,
    ) -> Result<(), LowerError> {
        if !matches!(xlen, 32 | 64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V AArch64 Vector XLEN {xlen}"),
            });
        }

        // Publish the exact SSA snapshot observed by the opaque helper.
        for (index, src) in state.x_srcs.iter().copied().enumerate() {
            self.load_vreg_to(src, ACC, OpWidth::W64)?;
            self.emit_ldst_unsigned(ACC, STATE, false, Regs::X_OFFSET as u32 + index as u32 * 8);
        }
        for (index, src) in state.f_srcs.iter().copied().enumerate() {
            self.load_vreg_to(src, ACC, OpWidth::W64)?;
            self.emit_ldst_unsigned(ACC, STATE, false, Regs::F_OFFSET as u32 + index as u32 * 8);
        }
        for (src, offset) in [
            (state.fcsr_src, Regs::FCSR_OFFSET as u32),
            (state.vl_src, Regs::VL_OFFSET as u32),
            (state.vtype_src, Regs::VTYPE_OFFSET as u32),
            (state.vstart_src, Regs::VSTART_OFFSET as u32),
            (state.vcsr_src, Regs::VCSR_OFFSET as u32),
        ] {
            self.load_vreg_to(src, ACC, OpWidth::W64)?;
            self.emit_ldst_unsigned(ACC, STATE, false, offset);
        }

        self.emit_mov_reg(0, STATE, OpWidth::W64)?;
        self.emit_mov_imm(1, i64::from(insn), OpWidth::W64)?;
        self.emit_mov_imm(2, i64::from(xlen), OpWidth::W64)?;
        self.emit_ldst_unsigned(TARGET, STATE, true, Regs::VECTOR_FN_OFFSET as u32);
        self.emit_blr(TARGET);
        self.emit_trap_unless_one(0, pc)?;

        // Import results only after exact success, preserving transactional
        // failure semantics for both architectural and virtual destinations.
        for (index, dst) in state.x_dsts.iter().copied().enumerate().skip(1) {
            self.emit_ldst_unsigned(ACC, STATE, true, Regs::X_OFFSET as u32 + index as u32 * 8);
            self.store_reg_to(dst, ACC, OpWidth::W64)?;
        }
        for (index, dst) in state.f_dsts.iter().copied().enumerate() {
            self.emit_ldst_unsigned(ACC, STATE, true, Regs::F_OFFSET as u32 + index as u32 * 8);
            self.store_reg_to(dst, ACC, OpWidth::W64)?;
        }
        for (dst, offset) in [
            (state.fcsr_dst, Regs::FCSR_OFFSET as u32),
            (state.vl_dst, Regs::VL_OFFSET as u32),
            (state.vtype_dst, Regs::VTYPE_OFFSET as u32),
            (state.vstart_dst, Regs::VSTART_OFFSET as u32),
            (state.vcsr_dst, Regs::VCSR_OFFSET as u32),
        ] {
            self.emit_ldst_unsigned(ACC, STATE, true, offset);
            self.store_reg_to(dst, ACC, OpWidth::W64)?;
        }
        Ok(())
    }
}
