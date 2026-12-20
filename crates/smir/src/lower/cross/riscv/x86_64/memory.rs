use super::*;

impl RiscVX86_64Lowerer {
    pub(super) fn scalar_mem_width(width: MemWidth) -> Result<(OpWidth, i64), LowerError> {
        match width {
            MemWidth::B1 => Ok((OpWidth::W8, 1)),
            MemWidth::B2 => Ok((OpWidth::W16, 2)),
            MemWidth::B4 => Ok((OpWidth::W32, 4)),
            MemWidth::B8 => Ok((OpWidth::W64, 8)),
            _ => Err(LowerError::UnsupportedOp {
                op: format!("RISC-V scalar memory width {width:?}"),
            }),
        }
    }

    fn add_i64_to_reg(&mut self, reg: PhysReg, value: i64) {
        if value == 0 {
            return;
        }
        if i32::try_from(value).is_ok() {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_add_ri(reg, value, OpWidth::W64);
        } else {
            self.emit_mov_imm(TMP2, value, OpWidth::W64);
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_add_rr(reg, TMP2, OpWidth::W64);
        }
    }

    pub(super) fn load_addr_to(&mut self, addr: &Address, dst: PhysReg) -> Result<(), LowerError> {
        match addr {
            Address::Direct(base) => self.load_vreg_to(*base, dst, OpWidth::W64)?,
            Address::BaseOffset { base, offset, .. } => {
                self.load_vreg_to(*base, dst, OpWidth::W64)?;
                self.add_i64_to_reg(dst, *offset);
            }
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => {
                if let Some(base) = base {
                    self.load_vreg_to(*base, dst, OpWidth::W64)?;
                } else {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_xor_rr(dst, dst, OpWidth::W32);
                }
                self.load_vreg_to(*index, TMP2, OpWidth::W64)?;
                match scale {
                    1 => {}
                    2 | 4 | 8 => {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_shl_ri(TMP2, scale.trailing_zeros() as u8, OpWidth::W64);
                    }
                    _ => {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("RISC-V memory scale {scale}"),
                        });
                    }
                }
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_add_rr(dst, TMP2, OpWidth::W64);
                }
                self.add_i64_to_reg(dst, i64::from(*disp));
            }
            Address::Absolute(value) => self.emit_mov_imm(dst, *value as i64, OpWidth::W64),
            Address::PcRel { offset, base, .. } => {
                let value = base.unwrap_or(0).wrapping_add(*offset as u64);
                self.emit_mov_imm(dst, value as i64, OpWidth::W64);
            }
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("RISC-V memory address {other:?}"),
                });
            }
        }
        Ok(())
    }

    pub(super) fn emit_mem_helper_call(&mut self, target: PhysReg) {
        let mut e = X86Emitter::new(&mut self.code);
        // After the frame prologue RSP is 16-byte aligned.  Preserve the
        // caller-saved state pointer and add one padding word before CALL.
        e.emit_push(STATE);
        e.emit_sub_ri(PhysReg::Rsp, 8, OpWidth::W64);
        e.emit_mov_rm(STATE, STATE, Regs::CTX_OFFSET, OpWidth::W64);
        e.emit_call_reg(target);
        e.emit_add_ri(PhysReg::Rsp, 8, OpWidth::W64);
        e.emit_pop(STATE);
    }

    pub(super) fn emit_trap_unless_one(
        &mut self,
        status: PhysReg,
        guest_pc: u64,
    ) -> Result<(), LowerError> {
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_cmp_ri(status, 1, OpWidth::W64);
        }
        let success = self.emit_jcc_placeholder(X86Cond::E);
        self.emit_arch_exit(guest_pc, EXIT_TRAP);
        self.patch_rel32_to_current(success)
    }

    pub(super) fn lower_load(
        &mut self,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
        sign: SignExtend,
        guest_pc: u64,
    ) -> Result<(), LowerError> {
        let (_, size) = Self::scalar_mem_width(width)?;
        self.load_addr_to(addr, ADDR)?;
        let mut done_jmp = None;
        if self.fast_tlb {
            let mut slow = Vec::with_capacity(3);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(TMP0, STATE, Regs::READ_TLB_PTR_OFFSET, OpWidth::W64);
                e.emit_test_rr(TMP0, TMP0, OpWidth::W64);
            }
            slow.push(self.emit_jcc_placeholder(X86Cond::E));
            if size > 1 {
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_rr(RHS, ADDR, OpWidth::W32);
                    e.emit_and_ri(RHS, 0xfff, OpWidth::W32);
                    e.emit_cmp_ri(RHS, 4096 - size, OpWidth::W32);
                }
                slow.push(self.emit_jcc_placeholder(X86Cond::A));
            }
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rr(TMP1, ADDR, OpWidth::W64);
                e.emit_and_ri(TMP1, -4096, OpWidth::W64);
                e.emit_mov_rr(TMP2, ADDR, OpWidth::W64);
                e.emit_shr_ri(TMP2, 12, OpWidth::W64);
                e.emit_and_ri(TMP2, 1023, OpWidth::W32);
                e.emit_shl_ri(TMP2, 4, OpWidth::W32);
                e.emit_add_rr(TMP0, TMP2, OpWidth::W64);
                e.emit_mov_rm(ACC, TMP0, 0, OpWidth::W64);
                e.emit_cmp_rr(ACC, TMP1, OpWidth::W64);
            }
            slow.push(self.emit_jcc_placeholder(X86Cond::Ne));
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(TMP0, TMP0, 8, OpWidth::W64);
                e.emit_add_rr(TMP0, ADDR, OpWidth::W64);
                match (width, sign) {
                    (MemWidth::B1, SignExtend::Zero) => {
                        e.emit_mov_rm(ACC, TMP0, 0, OpWidth::W8);
                        e.emit_movzx(ACC, ACC, OpWidth::W8, OpWidth::W64);
                    }
                    (MemWidth::B1, SignExtend::Sign) => {
                        e.emit_mov_rm(ACC, TMP0, 0, OpWidth::W8);
                        e.emit_movsx(ACC, ACC, OpWidth::W8, OpWidth::W64);
                    }
                    (MemWidth::B2, SignExtend::Zero) => {
                        e.emit_mov_rm(ACC, TMP0, 0, OpWidth::W16);
                        e.emit_movzx(ACC, ACC, OpWidth::W16, OpWidth::W64);
                    }
                    (MemWidth::B2, SignExtend::Sign) => {
                        e.emit_mov_rm(ACC, TMP0, 0, OpWidth::W16);
                        e.emit_movsx(ACC, ACC, OpWidth::W16, OpWidth::W64);
                    }
                    (MemWidth::B4, SignExtend::Zero) => {
                        e.emit_mov_rm(ACC, TMP0, 0, OpWidth::W32);
                    }
                    (MemWidth::B4, SignExtend::Sign) => {
                        e.emit_mov_rm(ACC, TMP0, 0, OpWidth::W32);
                        e.emit_movsx(ACC, ACC, OpWidth::W32, OpWidth::W64);
                    }
                    (MemWidth::B8, _) => {
                        e.emit_mov_rm(ACC, TMP0, 0, OpWidth::W64);
                    }
                    _ => unreachable!("guarded by scalar_mem_width"),
                }
            }
            done_jmp = Some(self.emit_jmp_placeholder());
            for patch in slow {
                self.patch_rel32_to_current(patch)?;
            }
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(TARGET, STATE, Regs::LOAD_FN_OFFSET, OpWidth::W64);
            e.emit_mov_ri(HI, size, OpWidth::W64);
            e.emit_mov_ri(
                RHS,
                i64::from(matches!(sign, SignExtend::Sign)),
                OpWidth::W64,
            );
        }
        self.emit_mem_helper_call(TARGET);
        // The two-u64 SysV result is RAX=value, RDX=success. A fault exits
        // before the load destination is committed.
        self.emit_trap_unless_one(HI, guest_pc)?;
        if let Some(done) = done_jmp {
            self.patch_rel32_to_current(done)?;
        }
        self.store_reg_to(dst, ACC, OpWidth::W64)
    }

    fn lower_cbo_zero(&mut self, addr: &Address, guest_pc: u64) -> Result<(), LowerError> {
        self.load_addr_to(addr, ADDR)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(TARGET, STATE, Regs::CBO_ZERO_FN_OFFSET, OpWidth::W64);
            e.emit_test_rr(TARGET, TARGET, OpWidth::W64);
        }
        let have_fn = self.emit_jcc_placeholder(X86Cond::Ne);
        self.emit_arch_exit(guest_pc, EXIT_TRAP);
        self.patch_rel32_to_current(have_fn)?;
        self.emit_mem_helper_call(TARGET);
        self.emit_trap_unless_one(ACC, guest_pc)
    }

    pub(super) fn lower_store(
        &mut self,
        src: VReg,
        addr: &Address,
        width: MemWidth,
        guest_pc: u64,
    ) -> Result<(), LowerError> {
        if width == MemWidth::B64 {
            if src != VReg::Imm(0) {
                return Err(LowerError::UnsupportedOp {
                    op: "RISC-V 64-byte store requires zero source (cbo.zero)".into(),
                });
            }
            return self.lower_cbo_zero(addr, guest_pc);
        }
        let (op_width, size) = Self::scalar_mem_width(width)?;
        self.load_addr_to(addr, ADDR)?;
        self.load_vreg_to(src, HI, op_width)?;
        let mut done_jmp = None;
        if self.fast_tlb {
            let mut slow = Vec::with_capacity(3);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(TMP0, STATE, Regs::WRITE_TLB_PTR_OFFSET, OpWidth::W64);
                e.emit_test_rr(TMP0, TMP0, OpWidth::W64);
            }
            slow.push(self.emit_jcc_placeholder(X86Cond::E));
            if size > 1 {
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_rr(RHS, ADDR, OpWidth::W32);
                    e.emit_and_ri(RHS, 0xfff, OpWidth::W32);
                    e.emit_cmp_ri(RHS, 4096 - size, OpWidth::W32);
                }
                slow.push(self.emit_jcc_placeholder(X86Cond::A));
            }
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rr(TMP1, ADDR, OpWidth::W64);
                e.emit_and_ri(TMP1, -4096, OpWidth::W64);
                e.emit_mov_rr(TMP2, ADDR, OpWidth::W64);
                e.emit_shr_ri(TMP2, 12, OpWidth::W64);
                e.emit_and_ri(TMP2, 1023, OpWidth::W32);
                e.emit_shl_ri(TMP2, 4, OpWidth::W32);
                e.emit_add_rr(TMP0, TMP2, OpWidth::W64);
                e.emit_mov_rm(ACC, TMP0, 0, OpWidth::W64);
                e.emit_cmp_rr(ACC, TMP1, OpWidth::W64);
            }
            slow.push(self.emit_jcc_placeholder(X86Cond::Ne));
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(TMP0, TMP0, 8, OpWidth::W64);
                e.emit_add_rr(TMP0, ADDR, OpWidth::W64);
                e.emit_mov_mr(TMP0, 0, HI, op_width);
            }
            done_jmp = Some(self.emit_jmp_placeholder());
            for patch in slow {
                self.patch_rel32_to_current(patch)?;
            }
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(TARGET, STATE, Regs::STORE_FN_OFFSET, OpWidth::W64);
            e.emit_mov_ri(RHS, size, OpWidth::W64);
        }
        self.emit_mem_helper_call(TARGET);
        self.emit_trap_unless_one(ACC, guest_pc)?;
        if let Some(done) = done_jmp {
            self.patch_rel32_to_current(done)?;
        }
        Ok(())
    }
}
