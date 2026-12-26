//! Fault-precise, host-safe CLAC/STAC lowering.

use crate::regalloc::PhysReg;
use crate::{LowerError, X86_GUEST_AC_FLAG_OFFSET, X86_GUEST_CPL_OFFSET, X86_GUEST_CR0_OFFSET};
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{DispSize, OpWidth};

use super::{X86_64Lowerer, X86Cond, X86Emitter};

const X86_AC_BIT: i64 = 1 << 18;
const HOST_SAFE_RFLAGS_MASK: i32 = -0x44101; // ~(TF | NT | AC)

/// CLAC/STAC have no explicit operands; this predicate keeps target admission
/// fail-closed if the operation taxonomy changes.
pub(crate) fn x86_set_ac_shape_valid(kind: &OpKind) -> bool {
    matches!(kind, OpKind::SetAC { .. })
}

impl X86_64Lowerer {
    /// Materialize native status flags while sourcing guest AC from its shadow.
    /// The temporary flag mutations used to merge AC are undone before the
    /// next operation observes RFLAGS.
    pub(crate) fn emit_x86_read_flags_with_ac(&mut self, dst: PhysReg) -> Result<(), LowerError> {
        Self::ensure_flag_stack_operands_safe("ReadFlags", &[dst])?;

        self.code.emit_u8(0x9C); // preserve the original host-safe flag image
        self.code.emit_u8(0x50); // save guest RAX
        self.emit_load_state_ptr_rax();
        self.code.emit_bytes(&[0x48, 0x83, 0xB8]); // cmp qword [rax+ac],0
        self.code.emit_u32(X86_GUEST_AC_FLAG_OFFSET as u32);
        self.code.emit_u8(0);
        self.code.emit_u8(0x58); // restore guest RAX without changing cmp flags
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_pop(dst);
        }
        let clear_ac = self.emit_jcc_placeholder(X86Cond::E);
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_or_ri(dst, X86_AC_BIT, OpWidth::W64);
        }
        self.code.emit_u8(0xE9);
        let restore_flags = self.code.position();
        self.code.emit_u32(0);

        self.patch_rel32_to_current(clear_ac)?;
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_and_ri(dst, !X86_AC_BIT, OpWidth::W64);
        }
        self.patch_rel32_to_current(restore_flags)?;

        // Restore the exact pre-ReadFlags native flags, except for host-unsafe
        // control bits. The architectural result remains in `dst` with guest
        // AC merged into it.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_push(dst);
        }
        self.code.emit_bytes(&[0x48, 0x81, 0x24, 0x24]);
        self.code.emit_i32(HOST_SAFE_RFLAGS_MASK);
        self.code.emit_u8(0x9D);
        Ok(())
    }

    /// Split guest AC out of a materialized flag image before loading the
    /// remaining host-safe flags with POPFQ.
    pub(crate) fn emit_x86_write_flags_with_ac(&mut self, src: PhysReg) -> Result<(), LowerError> {
        Self::ensure_flag_stack_operands_safe("WriteFlags", &[src])?;

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_push(src);
        }
        self.code.emit_u8(0x50); // save guest RAX above the incoming image
        self.emit_load_state_ptr_rax();
        self.code.emit_bytes(&[0xF7, 0x44, 0x24, 0x08]); // test dword [rsp+8],AC
        self.code.emit_i32(X86_AC_BIT as i32);
        let clear_ac = self.emit_jcc_placeholder(X86Cond::E);
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_mi_disp(
                PhysReg::Rax,
                X86_GUEST_AC_FLAG_OFFSET,
                DispSize::Auto,
                1,
                OpWidth::W64,
            );
        }
        self.code.emit_u8(0xE9);
        let restore_rax = self.code.position();
        self.code.emit_u32(0);

        self.patch_rel32_to_current(clear_ac)?;
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_mi_disp(
                PhysReg::Rax,
                X86_GUEST_AC_FLAG_OFFSET,
                DispSize::Auto,
                0,
                OpWidth::W64,
            );
        }
        self.patch_rel32_to_current(restore_rax)?;

        self.code.emit_u8(0x58); // restore guest RAX
        self.code.emit_bytes(&[0x48, 0x81, 0x24, 0x24]);
        self.code.emit_i32(HOST_SAFE_RFLAGS_MASK);
        self.code.emit_u8(0x9D);
        Ok(())
    }

    /// Update the guest AC shadow without executing host CLAC/STAC or loading
    /// AC into host RFLAGS, and select the inline TLBs for the new rights.
    /// Protected-mode CPL failures deoptimize at the original instruction
    /// before the shadow is modified; real mode bypasses the CPL check.
    pub(crate) fn emit_x86_set_ac(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        if !self.jit_fault_deopt_guards {
            return Err(LowerError::UnsupportedOp {
                op: "SetAC requires JIT fault-deoptimization guards".to_string(),
            });
        }
        let OpKind::SetAC { value } = &op.kind else {
            return Err(LowerError::InvalidOperand {
                op: "SetAC".to_string(),
                operand: "requires the exact operand-free SetAC form".to_string(),
            });
        };

        let (rax, rcx) = (PhysReg::Rax, PhysReg::Rcx);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(rax);
        emitter.emit_push(rcx);
        self.emit_load_state_ptr_rax();
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(rcx, rax, X86_GUEST_CPL_OFFSET, OpWidth::W64);
        let not_supervisor = self.emit_jump_unless_rcx_is_zero();
        let permitted = self.code.position();
        self.emit_select_access_rights(*value);
        self.emit_scratch_pop();
        let done = self.emit_jump_placeholder();

        // #UD iff CR0.PE=1 and effective CPL != 0. Virtual-8086 mode is
        // marshalled as CPL3. CR0.PE=0 permits a stale nonzero selector RPL.
        self.patch_rel32_to_current(not_supervisor)?;
        self.code.emit_u8(0x9C); // pushfq
        self.code.emit_bytes(&[0xF7, 0x80]); // test dword [rax+cr0],1
        self.code.emit_u32(X86_GUEST_CR0_OFFSET as u32);
        self.code.emit_u32(1);
        let fault = self.emit_jcc_placeholder(X86Cond::Ne);
        self.code.emit_u8(0x9D); // popfq
        let real_mode = self.emit_jump_placeholder();
        self.code
            .patch_i32(real_mode, permitted as i32 - (real_mode as i32 + 4));

        self.patch_rel32_to_current(fault)?;
        self.code.emit_u8(0x9D); // popfq
        self.emit_scratch_pop();
        self.emit_native_exit(op.guest_pc);

        self.patch_rel32_to_current(done)?;
        Ok(())
    }

    fn emit_scratch_pop(&mut self) {
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_pop(PhysReg::Rcx);
        emitter.emit_pop(PhysReg::Rax);
    }
}
