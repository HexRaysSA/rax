//! Fault-precise, state-backed SWAPGS lowering.

use crate::regalloc::PhysReg;
use crate::{
    LowerError, X86_GUEST_CPL_OFFSET, X86_GUEST_GS_BASE_OFFSET, X86_GUEST_KERNEL_GS_BASE_OFFSET,
};
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{ArchReg, OpWidth, VReg, X86Reg};

use super::{X86_64Lowerer, X86Emitter};

/// Validate the exact architectural state operands emitted by the x86 lifter.
pub(crate) fn x86_swapgs_shape_valid(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::X86SwapGs {
            gs_base: VReg::Arch(ArchReg::X86(X86Reg::GsBase)),
            kernel_gs_base: VReg::Arch(ArchReg::X86(X86Reg::KernelGsBase)),
        }
    )
}

impl X86_64Lowerer {
    /// Exchange the two guest base values through `GuestRegs`. CPL faults
    /// deoptimize at the original guest PC before either value is written; the
    /// mode-aware CPU admission gate separately rejects SWAPGS outside CS.L=1.
    pub(crate) fn emit_x86_swapgs(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        if !self.jit_fault_deopt_guards {
            return Err(LowerError::UnsupportedOp {
                op: "X86SwapGs requires JIT fault-deoptimization guards".to_string(),
            });
        }
        if !x86_swapgs_shape_valid(&op.kind) {
            return Err(LowerError::InvalidOperand {
                op: "X86SwapGs".to_string(),
                operand: "requires exact GS.base and IA32_KERNEL_GS_BASE operands".to_string(),
            });
        }

        let (rax, rcx, rdx) = (PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx);
        let scratch = [rax, rcx, rdx];
        for register in scratch {
            X86Emitter::new(&mut self.code).emit_push(register);
        }
        self.emit_load_state_ptr_rax();
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(rcx, rax, X86_GUEST_CPL_OFFSET, OpWidth::W64);
        let fault = self.emit_jump_unless_rcx_is_zero();

        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(rdx, rax, X86_GUEST_GS_BASE_OFFSET, OpWidth::W64);
        emitter.emit_mov_rm(rcx, rax, X86_GUEST_KERNEL_GS_BASE_OFFSET, OpWidth::W64);
        emitter.emit_mov_mr(rax, X86_GUEST_GS_BASE_OFFSET, rcx, OpWidth::W64);
        emitter.emit_mov_mr(rax, X86_GUEST_KERNEL_GS_BASE_OFFSET, rdx, OpWidth::W64);
        for register in scratch.into_iter().rev() {
            X86Emitter::new(&mut self.code).emit_pop(register);
        }
        let done = self.emit_jump_placeholder();

        // CPL != 0 => #GP(0). No guest state has been modified at this point.
        self.patch_rel32_to_current(fault)?;
        for register in scratch.into_iter().rev() {
            X86Emitter::new(&mut self.code).emit_pop(register);
        }
        self.emit_native_exit(op.guest_pc);

        self.patch_rel32_to_current(done)?;
        Ok(())
    }
}
