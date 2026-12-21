use super::super::*;

impl X86_64Lowerer {
    /// Mark blocks as JIT native-exit stubs (block-id ⇒ resume guest PC). Call
    /// after `new()` and before `lower_function`. Each marked block lowers to an
    /// exit stub that records `exit_pc` and returns; its ops/terminator are not
    /// emitted. Requires the block to be reachable only as an exit edge.
    pub fn set_native_exits(&mut self, exits: std::collections::HashMap<BlockId, u64>) {
        self.native_exits = exits;
    }

    /// Mark individual branch edges as JIT native-exit stubs. Call after `new()`
    /// and before `lower_function`.
    pub fn set_native_exit_edges(
        &mut self,
        exits: std::collections::HashMap<(BlockId, BlockId), u64>,
    ) {
        self.native_exit_edges = exits;
    }

    /// Lower edges in `native_exit_edges` as `GuestRegs::loop_budget`-guarded
    /// native loops: while `loop_budget > 1`, decrement in place and jump to
    /// the internal target block; when `loop_budget <= 1`, exit cleanly at the
    /// edge's resume PC.
    pub fn set_budgeted_native_exit_edges(&mut self, on: bool) {
        self.budgeted_native_exit_edges = on;
    }

    /// Enable precise JIT-only guarded exits for native instructions whose
    /// host fault conditions must be handled by the guest interpreter.
    pub fn set_jit_fault_deopt_guards(&mut self, on: bool) {
        self.jit_fault_deopt_guards = on;
    }

    pub(crate) fn emit_jcc_placeholder(&mut self, cond: X86Cond) -> usize {
        let off = self.code.position();
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_jcc_rel32(cond, 0);
        off + 2
    }

    pub(crate) fn patch_rel32_to_current(&mut self, offset: usize) -> Result<(), LowerError> {
        let target = self.code.position();
        let rel = target as i64 - offset as i64 - 4;
        if rel < i32::MIN as i64 || rel > i32::MAX as i64 {
            return Err(LowerError::RelocationOutOfRange { offset, target });
        }
        self.code.patch_i32(offset, rel as i32);
        Ok(())
    }

    pub(crate) fn emit_native_exit(&mut self, resume_pc: u64) {
        // JIT native-exit stub: record the resume guest PC into `exit_pc` and
        // return to the trampoline. The state pointer lives at
        // [rbp+X86_STATE_PTR_AT_RBP] in the enter_native frame; borrow RAX as
        // scratch via push/pop so no guest register is disturbed.
        self.code.emit_u8(0x50); // push rax
        // mov rax, [rbp+state_ptr]
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x8B);
        self.code.emit_u8(0x45);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8);
        // mov dword [rax+exit_pc], resume_pc<low32>   (C7 80 <disp32> <imm32>)
        self.code.emit_u8(0xC7);
        self.code.emit_u8(0x80);
        self.code.emit_u32(X86_GUEST_EXIT_PC_OFFSET as u32);
        self.code.emit_u32(resume_pc as u32);
        // mov dword [rax+exit_pc+4], resume_pc<high32>
        self.code.emit_u8(0xC7);
        self.code.emit_u8(0x80);
        self.code.emit_u32((X86_GUEST_EXIT_PC_OFFSET + 4) as u32);
        self.code.emit_u32((resume_pc >> 32) as u32);
        self.code.emit_u8(0x58); // pop rax
        self.emit_epilogue_with_ret(None);
    }

    /// x86 encoding (0..31) of an architectural GPR VReg, or Err for a
    /// non-arch / non-GPR operand (so the region bails to the interpreter).
    pub(crate) fn jit_arch_enc(&self, v: VReg) -> Result<u8, LowerError> {
        use crate::smir::ir::types::ArchReg;
        match v {
            VReg::Arch(ArchReg::X86(r)) => r.gpr_index().ok_or_else(|| LowerError::UnsupportedOp {
                op: "jit-mem: non-GPR operand".to_string(),
            }),
            _ => Err(LowerError::UnsupportedOp {
                op: "jit-mem: non-arch operand".to_string(),
            }),
        }
    }

    /// Stage any architectural x86 GPR in caller-owned host-stack space. The
    /// identity-mapped legacy registers are read directly; guest RSP/RBP and
    /// APX EGPRs are read from their canonical GuestRegs slots because they do
    /// not have a usable identity-mapped host register.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn emit_jit_stage_arch_gpr(
        &mut self,
        source: VReg,
        caller_stack_offset: i32,
    ) -> Result<(), LowerError> {
        let index = Self::x86_gpr_index(source).ok_or_else(|| LowerError::InvalidOperand {
            op: "guarded x86 DIV".to_string(),
            operand: "divisor must be an architectural x86 GPR".to_string(),
        })?;
        if index <= 15 && !matches!(index, 4 | 5) {
            let source = self.get_reg(source)?;
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_mr(PhysReg::Rsp, caller_stack_offset, source, OpWidth::W64);
            return Ok(());
        }

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_push(PhysReg::Rax);
            emitter.emit_push(PhysReg::Rcx);
            emitter.emit_mov_rm(
                PhysReg::Rax,
                PhysReg::Rbp,
                X86_STATE_PTR_AT_RBP,
                OpWidth::W64,
            );
            emitter.emit_mov_rm(
                PhysReg::Rcx,
                PhysReg::Rax,
                i32::from(index) * 8,
                OpWidth::W64,
            );
            emitter.emit_mov_mr(
                PhysReg::Rsp,
                caller_stack_offset + 16,
                PhysReg::Rcx,
                OpWidth::W64,
            );
            emitter.emit_pop(PhysReg::Rcx);
            emitter.emit_pop(PhysReg::Rax);
        }
        Ok(())
    }
}
