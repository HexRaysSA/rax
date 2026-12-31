//! XGETBV: XCR0 in native code, and the state components in use through a helper.

use crate::lower::helper_ops::X86_XSAVE_TAG_XGETBV;
use crate::lower::{X86_64Lowerer, X86Cond, X86Emitter};
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_GUEST_CR4_OFFSET, X86_GUEST_XCR0_OFFSET, X86_STATE_PTR_AT_RBP};
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{DispSize, OpWidth};

const CR4_OSXSAVE: i64 = 1 << 18;

impl X86_64Lowerer {
    /// Lower XGETBV. ECX = 0 selects XCR0 and ECX = 1 the enabled components in
    /// use, which the helper of XSAVE finds out from the registers.
    ///
    /// The instruction changes no flag. If CR4.OSXSAVE is clear or ECX selects
    /// another register, the region ends in front of the instruction with every
    /// register as it was, and the interpreter raises #UD or #GP(0).
    pub(crate) fn emit_x86_xgetbv(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        let OpKind::X86XGetBv {
            dst_low,
            dst_high,
            selector,
        } = op.kind
        else {
            unreachable!("emit_x86_xgetbv requires X86XGetBv");
        };
        if self.get_dst_reg(dst_low)? != PhysReg::Rax
            || self.get_dst_reg(dst_high)? != PhysReg::Rdx
            || self.get_reg(selector)? != PhysReg::Rcx
        {
            return Err(LowerError::InvalidOperand {
                op: "X86XGetBv".to_string(),
                operand: "requires EAX/EDX destinations and ECX selector".to_string(),
            });
        }

        self.code.emit_u8(0x9C); // pushfq
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(PhysReg::Rax);
        emitter.emit_mov_rm(
            PhysReg::Rax,
            PhysReg::Rbp,
            X86_STATE_PTR_AT_RBP,
            OpWidth::W64,
        );
        emitter.emit_test_mi_disp(
            PhysReg::Rax,
            X86_GUEST_CR4_OFFSET,
            DispSize::Auto,
            CR4_OSXSAVE,
            OpWidth::W32,
        );
        let is_disabled = self.emit_jcc_placeholder(X86Cond::E);
        X86Emitter::new(&mut self.code).emit_cmp_ri(PhysReg::Rcx, 1, OpWidth::W32);
        let selects_components = self.emit_jcc_placeholder(X86Cond::E);
        let is_invalid = self.emit_jcc_placeholder(X86Cond::A);

        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(
            PhysReg::Rdx,
            PhysReg::Rax,
            X86_GUEST_XCR0_OFFSET,
            OpWidth::W64,
        );
        emitter.emit_mov_rr(PhysReg::Rax, PhysReg::Rdx, OpWidth::W32);
        emitter.emit_shr_ri(PhysReg::Rdx, 32, OpWidth::W64);
        // The previous RAX.
        emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 8);
        self.code.emit_u8(0x9D); // popfq
        let has_control_register = self.emit_jump_placeholder();

        self.patch_rel32_to_current(is_disabled)?;
        self.patch_rel32_to_current(is_invalid)?;
        self.emit_restore_rax_and_flags();
        self.emit_native_exit(op.guest_pc);

        self.patch_rel32_to_current(selects_components)?;
        self.emit_restore_rax_and_flags();
        // Programs read XCR0. The other value is for context switches with AMX.
        let helper_calls = self.helper_call_count;
        self.emit_x86_xsave_helper_call(None, X86_XSAVE_TAG_XGETBV, op.guest_pc)?;
        self.helper_call_count = helper_calls;

        self.patch_rel32_to_current(has_control_register)
    }

    fn emit_restore_rax_and_flags(&mut self) {
        X86Emitter::new(&mut self.code).emit_pop(PhysReg::Rax);
        self.code.emit_u8(0x9D); // popfq
    }
}
