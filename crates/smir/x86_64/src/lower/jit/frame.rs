//! ENTER without nested frames and LEAVE through the inline TLB.

use super::super::{X86_64Lowerer, X86Cond, X86Emitter};
use super::AccessHelper;
use super::fast_tlb::host_supports_lahf_lm;
use super::memory_address::make_x86_stack_address;
use crate::lower::scalar::X86EnterEncoding;
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_STATE_PTR_AT_RBP};
use rax_smir::ir::types::{Address, DispSize, OpWidth};

const PAGE_SIZE: i32 = 0x1000;
/// Offsets of the guest RSP and RBP in the state.
const RSP_SLOT: i32 = 4 * 8;
const RBP_SLOT: i32 = 5 * 8;

/// Width of a write to a register of the state. A 32-bit result clears the upper
/// half, and a 16-bit one leaves the rest of the register alone.
fn state_width(width: OpWidth) -> OpWidth {
    match width {
        OpWidth::W16 => OpWidth::W16,
        _ => OpWidth::W64,
    }
}

impl X86_64Lowerer {
    /// Width of the stack pointer.
    pub(in super::super) fn stack_pointer_width(&self) -> OpWidth {
        if !self.x86_mode32 && !self.x86_mode16 {
            OpWidth::W64
        } else if self.x86_stack16 {
            OpWidth::W16
        } else {
            OpWidth::W32
        }
    }

    /// Complete the instruction without a helper call if everything from the
    /// new stack pointer to the old one is in one writable page. This covers the
    /// write of RBP and the final check of the instruction, which requires that
    /// the new top of the stack can be written. The general code has to follow,
    /// with all registers and flags as in front of the instruction. Returns the
    /// `rel32` field of the jump over it, or `None` without code.
    pub(in super::super) fn emit_inline_enter(
        &mut self,
        encoding: &X86EnterEncoding,
    ) -> Result<Option<usize>, LowerError> {
        let operand = encoding.width.bits() as i32 / 8;
        let allocation = i32::from(encoding.allocation_size);
        let size = allocation + operand;
        if encoding.nesting_level != 0 || encoding.requires_apx || size > PAGE_SIZE {
            return Ok(None);
        }
        let stack_width = self.stack_pointer_width();
        let address = make_x86_stack_address(stack_width, self.x86_segmented, i64::from(-size));
        let Some(address) = self.classify_fast_tlb_addr(&address) else {
            return Ok(None);
        };

        let (rax, rsi, rdi) = (PhysReg::Rax, PhysReg::Rsi, PhysReg::Rdi);
        let use_lahf = host_supports_lahf_lm();
        let miss = self.emit_fast_tlb_probe(address, false, size, 1, 0, use_lahf);
        let mut refusals = vec![miss];
        self.emit_load_state_ptr_rdi();
        if stack_width == OpWidth::W16 {
            // Such a frame would continue at the end of the segment.
            let mut emitter = X86Emitter::new(&mut self.code);
            let size = i64::from(size);
            emitter.emit_alu_mi_disp(7, rdi, RSP_SLOT, DispSize::Auto, size, OpWidth::W16);
            refusals.push(self.emit_jcc_placeholder(X86Cond::B));
        }

        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(rax, rdi, RBP_SLOT, OpWidth::W64);
        emitter.emit_mov_mr(rsi, allocation, rax, encoding.width);
        // The new RBP is a copy of RSP behind the push.
        emitter.emit_mov_rm(rax, rdi, RSP_SLOT, OpWidth::W64);
        emitter.emit_lea(rax, rax, -operand);
        if stack_width == OpWidth::W32 || encoding.width == OpWidth::W32 {
            emitter.emit_mov_rr(rax, rax, OpWidth::W32);
        }
        emitter.emit_mov_mr(rdi, RBP_SLOT, rax, state_width(encoding.width));
        emitter.emit_lea(rax, rax, -allocation);
        emitter.emit_mov_mr(rdi, RSP_SLOT, rax, state_width(stack_width));
        self.emit_sync_saved_rbp_from_state(rdi);
        self.emit_fast_tlb_release(use_lahf);
        self.code.emit_u8(0xE9); // jmp done
        let done = self.code.position();
        self.code.emit_u32(0);

        for refusal in refusals {
            self.patch_rel32_to_current(refusal)?;
        }
        self.emit_fast_tlb_slow_restore(use_lahf);
        Ok(Some(done))
    }

    /// LEAVE at `guest_pc` with an operand of `width` at `address`, the memory
    /// at RBP. A refused load leaves the region at the instruction, before any
    /// register changes. Returns false without code if the instruction needs
    /// another form.
    pub(in super::super) fn emit_called_leave(
        &mut self,
        guest_pc: u64,
        width: OpWidth,
        address: &Address,
    ) -> bool {
        if !self.can_call_probe(guest_pc) {
            return false;
        }
        let Some(address) = self.classify_fast_tlb_addr(address) else {
            return false;
        };
        let (rbp, rsi, rdi) = (PhysReg::Rbp, PhysReg::Rsi, PhysReg::Rdi);
        let size = width.bits() as u8 / 8;
        let stack_width = self.stack_pointer_width();
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(rsi);
        emitter.emit_push(rdi);
        self.emit_called_access_address(&address, 0);
        let load = AccessHelper::Load {
            size,
            signed: false,
        };
        self.emit_called_probe(load, guest_pc);

        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(rdi);
        emitter.emit_mov_rm(rsi, rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
        emitter.emit_mov_rm(rdi, rsi, RBP_SLOT, OpWidth::W64);
        emitter.emit_lea(rdi, rdi, i32::from(size));
        if stack_width == OpWidth::W32 {
            emitter.emit_mov_rr(rdi, rdi, OpWidth::W32);
        }
        emitter.emit_mov_mr(rsi, RSP_SLOT, rdi, state_width(stack_width));
        emitter.emit_pop(rdi);
        emitter.emit_mov_mr(rsi, RBP_SLOT, rdi, state_width(width));
        // The epilogue of the region takes the guest RBP from there.
        emitter.emit_mov_mr(rbp, 0, rdi, state_width(width));
        emitter.emit_pop(rdi);
        emitter.emit_pop(rsi);
        true
    }
}
