//! Shared marshalling around helpers that publish the complete guest state.
//!
//! Every guest CALL of a region runs through one sequence. A call site pushes
//! what differs between the calls and continues at the return address.

use super::super::{X86_64Lowerer, X86Emitter};
use super::Boundary;
use super::shared::SharedCode;
use crate::regalloc::PhysReg;
use crate::{
    LowerError, RelocKind, X86_GUEST_CALL_FN_OFFSET, X86_GUEST_RETIRED_COUNT_OFFSET,
    X86_GUEST_RFLAGS_OFFSET, X86_STATE_PTR_AT_RBP,
};
use rax_smir::ir::types::{BlockId, DispSize, OpWidth};

/// Where a guest CALL finds its target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum GuestCallTarget {
    /// The site pushes the low half. The high half is the one of the return
    /// address.
    Direct,
    /// The site pushes the index of a guest register.
    Register,
    /// The word in front of what the site pushes, with a second word above it
    /// that keeps the alignment of the stack.
    Stack,
}

/// Guest CALL whose operands fit into the words of a site.
pub(super) struct GuestCall {
    pub(super) target: GuestCallTarget,
    /// Word for the target, as [`GuestCallTarget`] describes.
    pub(super) operand: u32,
    pub(super) return_pc: u64,
    pub(super) call_pc: u64,
    pub(super) continuation: BlockId,
}

/// Words of a site above its return address, from the last to the first push:
/// the instruction length and the pending count, the low half of the return
/// PC, the target and the guest RAX.
const LENGTH: i32 = 8;
const RETURN_PC: i32 = 16;
const TARGET: i32 = 24;
const SAVED_RAX: i32 = 32;
const STACK_TARGET: i32 = 40;
const SITE_BYTES: u16 = 32;
/// Bytes that hold a target on the stack.
const STACK_TARGET_BYTES: u16 = 16;

impl X86_64Lowerer {
    /// Emit the site of `call`. Returns false without code if the shared
    /// sequence cannot perform it.
    pub(super) fn try_emit_shared_guest_call(
        &mut self,
        call: &GuestCall,
    ) -> Result<bool, LowerError> {
        let length = call.return_pc.wrapping_sub(call.call_pc);
        let (Ok(length), Ok(retired)) = (
            u8::try_from(length),
            u16::try_from(self.unpublished_retirement),
        ) else {
            return Ok(false);
        };
        if self.shared_code.is_none() {
            return Ok(false);
        }
        self.unpublished_retirement = 0;

        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(PhysReg::Rax);
        emitter.emit_push_imm32(call.operand as i32);
        emitter.emit_push_imm32(call.return_pc as i32);
        emitter.emit_push_imm32(i32::from(retired) << 8 | i32::from(length));
        self.emit_shared_call(SharedCode::GuestCall {
            target: call.target,
            high: (call.return_pc >> 32) as u32,
        });
        if self.next_layout_block != Some(call.continuation) {
            self.code.emit_u8(0xE9); // jmp .continuation
            let field = self.code.position();
            self.code.emit_u32(0);
            self.pending_jumps
                .push((field, call.continuation, RelocKind::PcRel32));
        }
        Ok(true)
    }

    /// Body of [`SharedCode::GuestCall`]. The site has pushed 32 bytes, and a
    /// target on the stack takes 16 more, so that the flags make the stack
    /// pointer a multiple of 16.
    pub(super) fn emit_guest_call_body(&mut self, target: GuestCallTarget, high: u32) {
        // Behind the flags, every word of the site is 8 bytes further away.
        const FLAGS: i32 = 8;
        let (rax, rcx, rdx, rsi, rsp) = (
            PhysReg::Rax,
            PhysReg::Rcx,
            PhysReg::Rdx,
            PhysReg::Rsi,
            PhysReg::Rsp,
        );
        let vectors = self.preserve_vector_call_helpers;
        self.code.emit_u8(0x9C); // pushfq
        self.emit_load_state_ptr_rax();
        self.emit_spill_legacy_gprs_to_state_from_rax(FLAGS + SAVED_RAX);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(rcx, rsp, 0, OpWidth::W64);
        emitter.emit_mov_mr(rax, X86_GUEST_RFLAGS_OFFSET, rcx, OpWidth::W64);
        let pending = FLAGS + LENGTH + 1;
        emitter.emit_movzx_rm_disp(
            rcx,
            rsp,
            pending,
            DispSize::Auto,
            OpWidth::W16,
            OpWidth::W32,
        );
        self.code.emit_bytes(&[0x48, 0x01, 0x88]); // add [rax + retired_count], rcx
        self.code.emit_i32(X86_GUEST_RETIRED_COUNT_OFFSET);
        self.emit_helper_call_state(rax, true, vectors);

        // SysV arguments: RDI = state, RSI = target, RDX = return PC, RCX = PC
        // of the CALL.
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rr(PhysReg::Rdi, rax, OpWidth::W64);
        emitter.emit_mov_rm(rdx, rsp, FLAGS + RETURN_PC, OpWidth::W32);
        if high != 0 {
            self.emit_movabs(rcx.encoding(), u64::from(high) << 32);
            X86Emitter::new(&mut self.code).emit_or_rr(rdx, rcx, OpWidth::W64);
        }
        let mut emitter = X86Emitter::new(&mut self.code);
        match target {
            GuestCallTarget::Direct => {
                emitter.emit_mov_rm(rsi, rsp, FLAGS + TARGET, OpWidth::W32);
                if high != 0 {
                    emitter.emit_or_rr(rsi, rcx, OpWidth::W64);
                }
            }
            GuestCallTarget::Register => {
                emitter.emit_mov_rm(rcx, rsp, FLAGS + TARGET, OpWidth::W32);
                self.code.emit_bytes(&[0x48, 0x8B, 0x34, 0xC8]); // mov rsi, [rax + rcx*8]
            }
            GuestCallTarget::Stack => {
                emitter.emit_mov_rm(rsi, rsp, FLAGS + STACK_TARGET, OpWidth::W64);
            }
        }
        let mut emitter = X86Emitter::new(&mut self.code);
        let length = FLAGS + LENGTH;
        emitter.emit_movzx_rm_disp(rcx, rsp, length, DispSize::Auto, OpWidth::W8, OpWidth::W32);
        emitter.emit_neg(rcx, OpWidth::W64);
        emitter.emit_add_rr(rcx, rdx, OpWidth::W64);
        self.emit_host_c_helper_call(X86_GUEST_CALL_FN_OFFSET as u32);

        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(rcx, PhysReg::Rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
        emitter.emit_test_rr(rax, rax, OpWidth::W64);
        self.emit_shared_branch(&[0x0F, 0x84], SharedCode::StateExit { vectors });
        self.emit_shared_call(SharedCode::RestoreState { vectors });
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_lea(rsp, rsp, FLAGS);
        emitter.emit_ret_imm16(match target {
            GuestCallTarget::Stack => SITE_BYTES + STACK_TARGET_BYTES,
            _ => SITE_BYTES,
        });
    }

    /// Body of [`SharedCode::RestoreState`].
    pub(super) fn emit_restore_state_body(&mut self, vectors: bool) {
        let rcx = PhysReg::Rcx;
        self.emit_helper_call_state(rcx, false, vectors);
        self.code.emit_bytes(&[0xFF, 0xB1]); // push qword [rcx + rflags]
        self.code.emit_i32(X86_GUEST_RFLAGS_OFFSET);
        self.code.emit_bytes(&[0x48, 0x81, 0x24, 0x24]); // and qword [rsp], imm32
        self.code.emit_i32(-0x44101); // keep host TF/NT/AC clear
        self.code.emit_u8(0x9D); // popfq
        self.emit_sync_saved_rbp_from_state(rcx);
        self.emit_reload_all(rcx);
    }

    /// Body of [`SharedCode::StateExit`].
    pub(super) fn emit_state_exit_body(&mut self, vectors: bool) {
        self.emit_shared_call(SharedCode::RestoreState { vectors });
        self.emit_epilogue_from_frame_pointer();
    }

    /// Leave the region from any stack depth. RBP is the frame pointer of every
    /// region that holds the state pointer.
    pub(super) fn emit_epilogue_from_frame_pointer(&mut self) {
        self.publish_frame_retirement();
        self.emit_region_registers(Boundary::Exit);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_lea(PhysReg::Rsp, PhysReg::Rbp, 0);
        emitter.emit_pop(PhysReg::Rbp);
        emitter.emit_ret();
    }
}
