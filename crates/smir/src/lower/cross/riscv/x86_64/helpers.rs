use super::*;

impl RiscVX86_64Lowerer {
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
                    op: format!("RISC-V integer-crypto helper operation {other:?}"),
                });
            }
        };
        Ok(code as i64)
    }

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
                op: format!("RISC-V integer-crypto XLEN {xlen}"),
            });
        }
        let op_code = Self::int_crypto_op_code(op)?;
        self.load_vreg_to(src1, ADDR, OpWidth::W64)?;
        self.load_vreg_to(src2, HI, OpWidth::W64)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_ri(RHS, i64::from(imm), OpWidth::W64);
            e.emit_mov_ri(TMP0, i64::from(xlen), OpWidth::W64);
            e.emit_mov_rm(TARGET, STATE, Regs::INT_CRYPTO_FN_OFFSET, OpWidth::W64);
            // Preserve the state pointer and retain 16-byte stack alignment at
            // the SysV call boundary.  RDI is then free for helper argument 0.
            e.emit_push(STATE);
            e.emit_sub_ri(PhysReg::Rsp, 8, OpWidth::W64);
            e.emit_mov_ri(STATE, op_code, OpWidth::W64);
            e.emit_call_reg(TARGET);
            e.emit_add_ri(PhysReg::Rsp, 8, OpWidth::W64);
            e.emit_pop(STATE);
        }
        self.store_reg_to(dst, ACC, OpWidth::W64)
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
        guest_pc: u64,
    ) -> Result<(), LowerError> {
        if !matches!(xlen, 32 | 64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V scalar-FP XLEN {xlen}"),
            });
        }
        if rm_field > 7 {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V scalar-FP rounding field {rm_field}"),
            });
        }
        if xlen == 32 && rax_model_riscv::float::fp_requires_rv64(op) {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V scalar-FP RV64-only operation {op:?} with XLEN 32"),
            });
        }
        let op_code = RiscVFpOpCode::from_op(op).ok_or_else(|| LowerError::UnsupportedOp {
            op: format!("RISC-V scalar-FP helper operation {op:?}"),
        })? as i64;

        // SysV argument order: op, rm, fcsr, a, b, c. RDI remains the state
        // pointer until every state-backed source and the helper address load.
        self.load_vreg_to(src1, RHS, OpWidth::W64)?;
        self.load_vreg_to(src2, TMP0, OpWidth::W64)?;
        self.load_vreg_to(src3, TMP1, OpWidth::W64)?;
        self.load_vreg_to(fcsr_src, HI, OpWidth::W64)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_ri(ADDR, i64::from(rm_field), OpWidth::W64);
            e.emit_mov_rm(TARGET, STATE, Regs::FP_FN_OFFSET, OpWidth::W64);
            e.emit_push(STATE);
            e.emit_sub_ri(PhysReg::Rsp, 8, OpWidth::W64);
            e.emit_mov_ri(STATE, op_code, OpWidth::W64);
            e.emit_call_reg(TARGET);
            e.emit_add_ri(PhysReg::Rsp, 8, OpWidth::W64);
            e.emit_pop(STATE);
            // The two-register result is RAX=value, RDX=fcsr/status. An
            // invalid status must trap before either destination is written.
            e.emit_cmp_ri(HI, RISCV_FP_RESULT_INVALID as i64, OpWidth::W64);
        }
        let valid = self.emit_jcc_placeholder(X86Cond::Ne);
        self.emit_arch_exit(guest_pc, EXIT_TRAP);
        self.patch_rel32_to_current(valid)?;
        if xlen == 32 && rax_model_riscv::float::fp_writes_int_dst(op) {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rr(ACC, ACC, OpWidth::W32);
        }
        self.store_reg_to(dst, ACC, OpWidth::W64)?;
        self.store_reg_to(fcsr_dst, HI, OpWidth::W64)
    }

    pub(super) fn lower_rv_vector(
        &mut self,
        insn: u32,
        xlen: u8,
        state: &crate::ir::ops::RvVectorState,
        guest_pc: u64,
    ) -> Result<(), LowerError> {
        if !matches!(xlen, 32 | 64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V Vector XLEN {xlen}"),
            });
        }

        // Materialize the complete scalar/CSR SSA snapshot before the opaque
        // helper observes it. This is required when optimization has kept a
        // newer value in a virtual register rather than its architectural slot.
        for (index, src) in state.x_srcs.iter().copied().enumerate() {
            self.load_vreg_to(src, ACC, OpWidth::W64)?;
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr(
                STATE,
                Regs::X_OFFSET + i32::try_from(index).expect("32 registers") * 8,
                ACC,
                OpWidth::W64,
            );
        }
        for (index, src) in state.f_srcs.iter().copied().enumerate() {
            self.load_vreg_to(src, ACC, OpWidth::W64)?;
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr(
                STATE,
                Regs::F_OFFSET + i32::try_from(index).expect("32 registers") * 8,
                ACC,
                OpWidth::W64,
            );
        }
        for (src, offset) in [
            (state.fcsr_src, Regs::FCSR_OFFSET),
            (state.vl_src, Regs::VL_OFFSET),
            (state.vtype_src, Regs::VTYPE_OFFSET),
            (state.vstart_src, Regs::VSTART_OFFSET),
            (state.vcsr_src, Regs::VCSR_OFFSET),
        ] {
            self.load_vreg_to(src, ACC, OpWidth::W64)?;
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr(STATE, offset, ACC, OpWidth::W64);
        }

        // SysV arguments are (state, insn, xlen). RDI already contains state.
        // Preserve it across the Rust helper and retain 16-byte call alignment.
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(TARGET, STATE, Regs::VECTOR_FN_OFFSET, OpWidth::W64);
            e.emit_mov_ri_imm64(ADDR, i64::from(insn));
            e.emit_mov_ri(HI, i64::from(xlen), OpWidth::W64);
            e.emit_push(STATE);
            e.emit_sub_ri(PhysReg::Rsp, 8, OpWidth::W64);
            e.emit_call_reg(TARGET);
            e.emit_add_ri(PhysReg::Rsp, 8, OpWidth::W64);
            e.emit_pop(STATE);
        }
        self.emit_trap_unless_one(ACC, guest_pc)?;

        // The helper owns the external vector-file mutation. Re-import every
        // scalar/CSR result into its recorded SSA destination only after exact
        // success, so malformed/fault statuses cannot partially commit results.
        for (index, dst) in state.x_dsts.iter().copied().enumerate().skip(1) {
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(
                    ACC,
                    STATE,
                    Regs::X_OFFSET + i32::try_from(index).expect("32 registers") * 8,
                    OpWidth::W64,
                );
            }
            self.store_reg_to(dst, ACC, OpWidth::W64)?;
        }
        for (index, dst) in state.f_dsts.iter().copied().enumerate() {
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(
                    ACC,
                    STATE,
                    Regs::F_OFFSET + i32::try_from(index).expect("32 registers") * 8,
                    OpWidth::W64,
                );
            }
            self.store_reg_to(dst, ACC, OpWidth::W64)?;
        }
        for (dst, offset) in [
            (state.fcsr_dst, Regs::FCSR_OFFSET),
            (state.vl_dst, Regs::VL_OFFSET),
            (state.vtype_dst, Regs::VTYPE_OFFSET),
            (state.vstart_dst, Regs::VSTART_OFFSET),
            (state.vcsr_dst, Regs::VCSR_OFFSET),
        ] {
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(ACC, STATE, offset, OpWidth::W64);
            }
            self.store_reg_to(dst, ACC, OpWidth::W64)?;
        }
        Ok(())
    }
}
