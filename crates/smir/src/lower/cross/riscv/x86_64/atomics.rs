use super::*;

impl RiscVX86_64Lowerer {
    fn atomic_op_code(op: AtomicOp) -> i64 {
        match op {
            AtomicOp::Add => RiscVAtomicOpCode::Add as i64,
            AtomicOp::Sub => RiscVAtomicOpCode::Sub as i64,
            AtomicOp::Neg => RiscVAtomicOpCode::Neg as i64,
            AtomicOp::And => RiscVAtomicOpCode::And as i64,
            AtomicOp::Or => RiscVAtomicOpCode::Or as i64,
            AtomicOp::Xor => RiscVAtomicOpCode::Xor as i64,
            AtomicOp::Nand => RiscVAtomicOpCode::Nand as i64,
            AtomicOp::Max => RiscVAtomicOpCode::Max as i64,
            AtomicOp::Min => RiscVAtomicOpCode::Min as i64,
            AtomicOp::Umax => RiscVAtomicOpCode::Umax as i64,
            AtomicOp::Umin => RiscVAtomicOpCode::Umin as i64,
            AtomicOp::Swap => RiscVAtomicOpCode::Swap as i64,
        }
    }

    fn memory_order_code(order: MemoryOrder) -> i64 {
        match order {
            MemoryOrder::Relaxed => RiscVMemoryOrderCode::Relaxed as i64,
            MemoryOrder::Acquire => RiscVMemoryOrderCode::Acquire as i64,
            MemoryOrder::Release => RiscVMemoryOrderCode::Release as i64,
            MemoryOrder::AcqRel => RiscVMemoryOrderCode::AcqRel as i64,
            MemoryOrder::SeqCst => RiscVMemoryOrderCode::SeqCst as i64,
        }
    }

    pub(super) fn lower_atomic_rmw(
        &mut self,
        dst: VReg,
        addr: &Address,
        src: VReg,
        op: AtomicOp,
        width: MemWidth,
        order: MemoryOrder,
        guest_pc: u64,
    ) -> Result<(), LowerError> {
        let (op_width, size) = Self::scalar_mem_width(width)?;
        self.load_addr_to(addr, ADDR)?;
        self.load_vreg_to(src, HI, op_width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_ri(RHS, size, OpWidth::W64);
            e.emit_mov_ri(TMP0, Self::atomic_op_code(op), OpWidth::W64);
            e.emit_mov_ri(TMP1, Self::memory_order_code(order), OpWidth::W64);
            e.emit_mov_rm(TARGET, STATE, Regs::ATOMIC_RMW_FN_OFFSET, OpWidth::W64);
        }
        self.emit_mem_helper_call(TARGET);
        self.emit_trap_unless_one(HI, guest_pc)?;
        self.store_reg_to(dst, ACC, OpWidth::W64)
    }

    pub(super) fn lower_cas(
        &mut self,
        dst: VReg,
        success: VReg,
        addr: &Address,
        expected: VReg,
        new_val: VReg,
        width: MemWidth,
        order: MemoryOrder,
        guest_pc: u64,
    ) -> Result<(), LowerError> {
        let (op_width, size) = Self::scalar_mem_width(width)?;
        self.load_addr_to(addr, ADDR)?;
        self.load_vreg_to(expected, HI, op_width)?;
        self.load_vreg_to(new_val, RHS, op_width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_ri(TMP0, size, OpWidth::W64);
            e.emit_mov_ri(TMP1, Self::memory_order_code(order), OpWidth::W64);
            e.emit_mov_rm(TARGET, STATE, Regs::CAS_FN_OFFSET, OpWidth::W64);
        }
        self.emit_mem_helper_call(TARGET);
        // RDX is 0=fault, 1=compare failed, 2=swapped. Subtracting one maps
        // the two completed outcomes to the SMIR Boolean; the unsigned range
        // check also rejects zero and non-canonical helper statuses.
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sub_ri(HI, 1, OpWidth::W64);
            e.emit_cmp_ri(HI, 1, OpWidth::W64);
        }
        let valid = self.emit_jcc_placeholder(X86Cond::Be);
        self.emit_arch_exit(guest_pc, EXIT_TRAP);
        self.patch_rel32_to_current(valid)?;
        self.store_reg_to(dst, ACC, OpWidth::W64)?;
        self.store_reg_to(success, HI, OpWidth::W64)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_cas_pair(
        &mut self,
        dst_lo: VReg,
        dst_hi: VReg,
        success: VReg,
        addr: &Address,
        expected_lo: VReg,
        expected_hi: VReg,
        new_lo: VReg,
        new_hi: VReg,
        order: MemoryOrder,
        failure_order: MemoryOrder,
        guest_pc: u64,
    ) -> Result<(), LowerError> {
        let required_failure_order = match order {
            MemoryOrder::Relaxed | MemoryOrder::Release => MemoryOrder::Relaxed,
            MemoryOrder::Acquire | MemoryOrder::AcqRel | MemoryOrder::SeqCst => {
                MemoryOrder::Acquire
            }
        };
        if failure_order != required_failure_order {
            return Err(LowerError::UnsupportedOp {
                op: format!(
                    "RISC-V pair CAS failure order {failure_order:?} for success order {order:?}"
                ),
            });
        }
        self.load_addr_to(addr, ADDR)?;
        self.load_vreg_to(expected_lo, HI, OpWidth::W64)?;
        self.load_vreg_to(expected_hi, RHS, OpWidth::W64)?;
        self.load_vreg_to(new_lo, TMP0, OpWidth::W64)?;
        self.load_vreg_to(new_hi, TMP1, OpWidth::W64)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(TARGET, STATE, Regs::CAS_PAIR_FN_OFFSET, OpWidth::W64);

            // The first six SysV arguments are already in RDI..R9 except for
            // ctx. Arguments seven through nine are success order, failure
            // order, and the high-result pointer. The 40-byte allocation plus
            // the saved STATE word keeps RSP 16-byte aligned at CALL and
            // reserves an independent result slot at [rsp+24].
            e.emit_push(STATE);
            e.emit_sub_ri(PhysReg::Rsp, 40, OpWidth::W64);
            e.emit_mov_ri(TMP2, Self::memory_order_code(order), OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rsp, 0, TMP2, OpWidth::W64);
            e.emit_mov_ri(TMP2, Self::memory_order_code(failure_order), OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rsp, 8, TMP2, OpWidth::W64);
            e.emit_xor_rr(TMP2, TMP2, OpWidth::W32);
            e.emit_mov_mr(PhysReg::Rsp, 24, TMP2, OpWidth::W64);
            e.emit_lea(TMP2, PhysReg::Rsp, 24);
            e.emit_mov_mr(PhysReg::Rsp, 16, TMP2, OpWidth::W64);
            e.emit_mov_rm(STATE, STATE, Regs::CTX_OFFSET, OpWidth::W64);
            e.emit_call_reg(TARGET);

            // RDX is 0=fault, 1=compare failed, 2=swapped. Convert completed
            // outcomes to a Boolean and reject every other helper status before
            // making either architectural destination visible.
            e.emit_mov_rm(RHS, PhysReg::Rsp, 24, OpWidth::W64);
            e.emit_add_ri(PhysReg::Rsp, 40, OpWidth::W64);
            e.emit_pop(STATE);
            e.emit_sub_ri(HI, 1, OpWidth::W64);
            e.emit_cmp_ri(HI, 1, OpWidth::W64);
        }
        let valid = self.emit_jcc_placeholder(X86Cond::Be);
        self.emit_arch_exit(guest_pc, EXIT_TRAP);
        self.patch_rel32_to_current(valid)?;
        self.store_reg_to(dst_lo, ACC, OpWidth::W64)?;
        self.store_reg_to(dst_hi, RHS, OpWidth::W64)?;
        self.store_reg_to(success, HI, OpWidth::W64)
    }

    pub(super) fn lower_load_exclusive(
        &mut self,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
        guest_pc: u64,
    ) -> Result<(), LowerError> {
        let (_, size) = Self::scalar_mem_width(width)?;
        self.load_addr_to(addr, ADDR)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_ri(HI, size, OpWidth::W64);
            e.emit_mov_rm(TARGET, STATE, Regs::LOAD_EXCLUSIVE_FN_OFFSET, OpWidth::W64);
        }
        self.emit_mem_helper_call(TARGET);
        self.emit_trap_unless_one(HI, guest_pc)?;
        self.store_reg_to(dst, ACC, OpWidth::W64)
    }

    pub(super) fn lower_store_exclusive(
        &mut self,
        status: VReg,
        src: VReg,
        addr: &Address,
        width: MemWidth,
        guest_pc: u64,
    ) -> Result<(), LowerError> {
        let (op_width, size) = Self::scalar_mem_width(width)?;
        self.load_addr_to(addr, ADDR)?;
        self.load_vreg_to(src, HI, op_width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_ri(RHS, size, OpWidth::W64);
            e.emit_mov_rm(TARGET, STATE, Regs::STORE_EXCLUSIVE_FN_OFFSET, OpWidth::W64);
        }
        self.emit_mem_helper_call(TARGET);
        self.emit_trap_unless_one(HI, guest_pc)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
            e.emit_setcc(X86Cond::E, ACC);
            e.emit_movzx(ACC, ACC, OpWidth::W8, OpWidth::W64);
        }
        self.store_reg_to(status, ACC, OpWidth::W64)
    }

    pub(super) fn lower_clear_exclusive(&mut self) {
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(TARGET, STATE, Regs::CLEAR_EXCLUSIVE_FN_OFFSET, OpWidth::W64);
        }
        self.emit_mem_helper_call(TARGET);
    }
}
