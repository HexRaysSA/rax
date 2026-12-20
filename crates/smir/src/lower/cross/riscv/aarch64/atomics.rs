use super::*;

impl RiscVAarch64Lowerer {
    fn scalar_atomic_width(width: MemWidth) -> Result<(OpWidth, u32), LowerError> {
        match width {
            MemWidth::B1 => Ok((OpWidth::W8, 1)),
            MemWidth::B2 => Ok((OpWidth::W16, 2)),
            MemWidth::B4 => Ok((OpWidth::W32, 4)),
            MemWidth::B8 => Ok((OpWidth::W64, 8)),
            _ => Err(LowerError::UnsupportedOp {
                op: format!("RISC-V AArch64 atomic width {width:?}"),
            }),
        }
    }

    fn atomic_op_code(op: AtomicOp) -> i64 {
        (match op {
            AtomicOp::Add => RiscVAtomicOpCode::Add,
            AtomicOp::Sub => RiscVAtomicOpCode::Sub,
            AtomicOp::Neg => RiscVAtomicOpCode::Neg,
            AtomicOp::And => RiscVAtomicOpCode::And,
            AtomicOp::Or => RiscVAtomicOpCode::Or,
            AtomicOp::Xor => RiscVAtomicOpCode::Xor,
            AtomicOp::Nand => RiscVAtomicOpCode::Nand,
            AtomicOp::Max => RiscVAtomicOpCode::Max,
            AtomicOp::Min => RiscVAtomicOpCode::Min,
            AtomicOp::Umax => RiscVAtomicOpCode::Umax,
            AtomicOp::Umin => RiscVAtomicOpCode::Umin,
            AtomicOp::Swap => RiscVAtomicOpCode::Swap,
        }) as i64
    }

    fn memory_order_code(order: MemoryOrder) -> i64 {
        (match order {
            MemoryOrder::Relaxed => RiscVMemoryOrderCode::Relaxed,
            MemoryOrder::Acquire => RiscVMemoryOrderCode::Acquire,
            MemoryOrder::Release => RiscVMemoryOrderCode::Release,
            MemoryOrder::AcqRel => RiscVMemoryOrderCode::AcqRel,
            MemoryOrder::SeqCst => RiscVMemoryOrderCode::SeqCst,
        }) as i64
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_atomic_rmw(
        &mut self,
        dst: VReg,
        addr: &Address,
        src: VReg,
        op: AtomicOp,
        width: MemWidth,
        order: MemoryOrder,
        pc: u64,
    ) -> Result<(), LowerError> {
        let (op_width, size) = Self::scalar_atomic_width(width)?;
        self.load_addr_to(addr, ADDR)?;
        self.load_vreg_to(src, 2, op_width)?;
        self.emit_ldst_unsigned(0, STATE, true, Regs::CTX_OFFSET as u32);
        self.emit_mov_imm(3, i64::from(size), OpWidth::W64)?;
        self.emit_mov_imm(4, Self::atomic_op_code(op), OpWidth::W64)?;
        self.emit_mov_imm(5, Self::memory_order_code(order), OpWidth::W64)?;
        self.emit_ldst_unsigned(TARGET, STATE, true, Regs::ATOMIC_RMW_FN_OFFSET as u32);
        self.emit_blr(TARGET);
        self.emit_trap_unless_one(1, pc)?;
        self.store_reg_to(dst, 0, OpWidth::W64)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_cas(
        &mut self,
        dst: VReg,
        success: VReg,
        addr: &Address,
        expected: VReg,
        new_val: VReg,
        width: MemWidth,
        order: MemoryOrder,
        pc: u64,
    ) -> Result<(), LowerError> {
        let (op_width, size) = Self::scalar_atomic_width(width)?;
        self.load_addr_to(addr, ADDR)?;
        self.load_vreg_to(expected, 2, op_width)?;
        self.load_vreg_to(new_val, 3, op_width)?;
        self.emit_ldst_unsigned(0, STATE, true, Regs::CTX_OFFSET as u32);
        self.emit_mov_imm(4, i64::from(size), OpWidth::W64)?;
        self.emit_mov_imm(5, Self::memory_order_code(order), OpWidth::W64)?;
        self.emit_ldst_unsigned(TARGET, STATE, true, Regs::CAS_FN_OFFSET as u32);
        self.emit_blr(TARGET);

        // Status is 0=fault, 1=compare failed, 2=swapped. Subtract one to
        // obtain the SMIR Boolean and accept exactly the closed interval 0..1.
        self.emit_addsub_imm(1, 1, 1, true, false, OpWidth::W64)?;
        self.emit_addsub_imm(31, 1, 1, true, true, OpWidth::W64)?;
        let valid = self.emit_cond_branch_placeholder(Self::condition_code(Condition::Ule)?);
        self.emit_arch_exit(pc, EXIT_TRAP)?;
        self.patch_cond_branch_to_current(valid, Self::condition_code(Condition::Ule)?)?;
        self.store_reg_to(dst, 0, OpWidth::W64)?;
        self.store_reg_to(success, 1, OpWidth::W64)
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
        pc: u64,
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
                    "RISC-V AArch64 pair CAS failure order {failure_order:?} for {order:?}"
                ),
            });
        }

        self.load_addr_to(addr, ADDR)?;
        self.load_vreg_to(expected_lo, 2, OpWidth::W64)?;
        self.load_vreg_to(expected_hi, 3, OpWidth::W64)?;
        self.load_vreg_to(new_lo, 4, OpWidth::W64)?;
        self.load_vreg_to(new_hi, 5, OpWidth::W64)?;
        self.emit_mov_imm(6, Self::memory_order_code(order), OpWidth::W64)?;
        self.emit_mov_imm(7, Self::memory_order_code(failure_order), OpWidth::W64)?;
        self.emit_ldst_unsigned(0, STATE, true, Regs::CTX_OFFSET as u32);
        self.emit_ldst_unsigned(TARGET, STATE, true, Regs::CAS_PAIR_FN_OFFSET as u32);

        // AAPCS64 passes argument nine on the stack. Reserve one pointer slot
        // plus an independent high-result slot while retaining 16-byte SP
        // alignment. The helper returns old_lo/status in X0/X1.
        self.emit_addsub_imm(31, 31, 16, true, false, OpWidth::W64)?;
        self.emit_addsub_imm(TMP0, 31, 8, false, false, OpWidth::W64)?;
        self.emit_ldst_unsigned(TMP0, 31, false, 0);
        self.emit_mov_imm(TMP1, 0, OpWidth::W64)?;
        self.emit_ldst_unsigned(TMP1, 31, false, 8);
        self.emit_blr(TARGET);
        self.emit_ldst_unsigned(RHS, 31, true, 8);
        self.emit_addsub_imm(31, 31, 16, false, false, OpWidth::W64)?;

        self.emit_addsub_imm(1, 1, 1, true, false, OpWidth::W64)?;
        self.emit_addsub_imm(31, 1, 1, true, true, OpWidth::W64)?;
        let valid = self.emit_cond_branch_placeholder(Self::condition_code(Condition::Ule)?);
        self.emit_arch_exit(pc, EXIT_TRAP)?;
        self.patch_cond_branch_to_current(valid, Self::condition_code(Condition::Ule)?)?;
        self.store_reg_to(dst_lo, 0, OpWidth::W64)?;
        self.store_reg_to(dst_hi, RHS, OpWidth::W64)?;
        self.store_reg_to(success, 1, OpWidth::W64)
    }

    pub(super) fn lower_load_exclusive(
        &mut self,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
        pc: u64,
    ) -> Result<(), LowerError> {
        let (_, size) = Self::scalar_atomic_width(width)?;
        self.load_addr_to(addr, ADDR)?;
        self.emit_ldst_unsigned(0, STATE, true, Regs::CTX_OFFSET as u32);
        self.emit_mov_imm(2, i64::from(size), OpWidth::W64)?;
        self.emit_ldst_unsigned(TARGET, STATE, true, Regs::LOAD_EXCLUSIVE_FN_OFFSET as u32);
        self.emit_blr(TARGET);
        self.emit_trap_unless_one(1, pc)?;
        self.store_reg_to(dst, 0, OpWidth::W64)
    }

    pub(super) fn lower_store_exclusive(
        &mut self,
        status: VReg,
        src: VReg,
        addr: &Address,
        width: MemWidth,
        pc: u64,
    ) -> Result<(), LowerError> {
        let (op_width, size) = Self::scalar_atomic_width(width)?;
        self.load_addr_to(addr, ADDR)?;
        self.load_vreg_to(src, 2, op_width)?;
        self.emit_ldst_unsigned(0, STATE, true, Regs::CTX_OFFSET as u32);
        self.emit_mov_imm(3, i64::from(size), OpWidth::W64)?;
        self.emit_ldst_unsigned(TARGET, STATE, true, Regs::STORE_EXCLUSIVE_FN_OFFSET as u32);
        self.emit_blr(TARGET);
        self.emit_trap_unless_one(1, pc)?;
        self.emit_addsub_imm(31, 0, 0, true, true, OpWidth::W64)?;
        self.emit_cond_select(
            ACC,
            31,
            31,
            Self::condition_code(Condition::Eq)? ^ 1,
            true,
            OpWidth::W64,
        )?;
        self.store_reg_to(status, ACC, OpWidth::W64)
    }

    pub(super) fn lower_clear_exclusive(&mut self) -> Result<(), LowerError> {
        self.emit_ldst_unsigned(0, STATE, true, Regs::CTX_OFFSET as u32);
        self.emit_ldst_unsigned(TARGET, STATE, true, Regs::CLEAR_EXCLUSIVE_FN_OFFSET as u32);
        self.emit_blr(TARGET);
        Ok(())
    }
}
