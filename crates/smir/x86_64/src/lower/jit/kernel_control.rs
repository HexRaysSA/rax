//! CLI, STI, CLAC, STAC, PUSHF and POPF without a helper.
//!
//! Kernels execute these instructions in every system call and interrupt. The
//! code here handles the cases of a supervisor that change only the flag that
//! the instruction names, and the region continues behind them. The caller has
//! code for the other cases, which leaves the region.

use super::super::{X86_64Lowerer, X86Cond, X86Emitter};
use super::access_helper::AccessHelper;
use super::fast_tlb::host_supports_lahf_lm;
use crate::regalloc::PhysReg;
use crate::{
    LowerError, X86_GUEST_AC_FLAG_OFFSET, X86_GUEST_CPL_OFFSET, X86_GUEST_FIXED_RFLAGS_OFFSET,
    X86_GUEST_INTERRUPT_FLAGS_OFFSET, X86_GUEST_INTERRUPT_SHADOW_OFFSET, X86_GUEST_READ_TLB_OFFSET,
    X86_GUEST_RETIRED_COUNT_OFFSET, X86_GUEST_RFLAGS_OFFSET, X86_GUEST_TLBS_BY_AC_OFFSET,
    X86_GUEST_WRITE_TLB_OFFSET, X86_STATE_PTR_AT_RBP,
};
use rax_smir::abi::x86_64::X86_GUEST_INTERRUPT_ENABLE_CPL_OFFSET;
use rax_smir::ir::X86LiftMode;
use rax_smir::ir::types::{DispSize, OpWidth};

/// RFLAGS bits that the host has for the guest: the status flags and DF.
const HOST_FLAGS: i64 = 0x0CD5;
const IF_BIT: u8 = 9;
const IF: i64 = 1 << IF_BIT;
const AC_BIT: u8 = 18;
const AC: i64 = 1 << AC_BIT;
const RF: i64 = 1 << 16;
const VM: i64 = 1 << 17;
/// TF, IOPL, NT, RF, AC and ID. A POPF that changes one of them needs its
/// helper. It clears RF and does not load it.
const OTHER_POPPED_FLAGS: i64 = 1 << 8 | 3 << 12 | 1 << 14 | RF | AC | 1 << 21;

/// State word of the guest RSP.
const RSP_SLOT: i32 = 4 * 8;

impl X86_64Lowerer {
    /// Whether [`Self::emit_inline_push_flags`] and
    /// [`Self::emit_inline_pop_flags`] can perform an instruction at `guest_pc`
    /// with an operand of `width`: PUSHFQ and POPFQ, or PUSHFD and POPFD on a
    /// flat stack.
    pub(in super::super) fn has_inline_stack_flags(&self, guest_pc: u64, width: OpWidth) -> bool {
        let has_form = match self.x86_lift_mode() {
            X86LiftMode::Mode64 => width == OpWidth::W64,
            X86LiftMode::Mode32 => {
                width == OpWidth::W32 && !self.x86_stack16 && !self.x86_segmented
            }
            _ => false,
        };
        has_form && self.can_call_probe(guest_pc)
    }

    /// CLI or, with `value`, STI at CPL 0. Returns the jump to the code behind
    /// the instruction, or `None` without code if the region does not count its
    /// instructions. The code behind this handles the other privilege levels,
    /// and an STI for which the run loop waits.
    pub(in super::super) fn emit_inline_interrupt_flag(
        &mut self,
        value: bool,
    ) -> Result<Option<usize>, LowerError> {
        if !self.x86_instruction_retirement {
            return Ok(None);
        }
        let (rax, rcx) = (PhysReg::Rax, PhysReg::Rcx);
        let use_lahf = host_supports_lahf_lm();
        X86Emitter::new(&mut self.code).emit_push(rax);
        self.emit_save_status_flags(use_lahf);
        self.emit_load_state_ptr_rax();
        let level = if value {
            X86_GUEST_INTERRUPT_ENABLE_CPL_OFFSET
        } else {
            X86_GUEST_CPL_OFFSET
        };
        self.emit_compare_cpl(rax, level, 0);
        let refused = self.emit_jcc_placeholder(X86Cond::Ne);

        // bts or btr dword [rax + interrupt_flags], 9. CF is the old value.
        self.code
            .emit_bytes(&[0x0F, 0xBA, if value { 0xA8 } else { 0xB0 }]);
        self.code.emit_u32(X86_GUEST_INTERRUPT_FLAGS_OFFSET as u32);
        self.code.emit_u8(IF_BIT);
        if value {
            // Only a change of IF inhibits interrupts for one instruction.
            let was_set = self.emit_jcc_placeholder(X86Cond::B);
            let retired = self.unpublished_retirement + 1;
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_push(rcx);
            emitter.emit_mov_rm(rcx, rax, X86_GUEST_RETIRED_COUNT_OFFSET, OpWidth::W64);
            emitter.emit_lea(rcx, rcx, retired);
            emitter.emit_mov_mr(rax, X86_GUEST_INTERRUPT_SHADOW_OFFSET, rcx, OpWidth::W64);
            emitter.emit_pop(rcx);
            self.patch_rel32_to_current(was_set)?;
        }
        self.emit_release_status_flags(use_lahf);
        X86Emitter::new(&mut self.code).emit_pop(rax);
        let done = self.emit_jump_placeholder();

        self.patch_rel32_to_current(refused)?;
        self.emit_release_status_flags(use_lahf);
        X86Emitter::new(&mut self.code).emit_pop(rax);
        Ok(Some(done))
    }

    /// Set the guest AC flag to `value`, and let native code use the inline
    /// TLBs for it. RAX is the state pointer. Changes RCX and no flag.
    pub(in super::super) fn emit_select_access_rights(&mut self, value: bool) {
        let (rax, rcx) = (PhysReg::Rax, PhysReg::Rcx);
        let tables = X86_GUEST_TLBS_BY_AC_OFFSET + 16 * i32::from(value);
        let mut emitter = X86Emitter::new(&mut self.code);
        for (source, table) in [
            (tables, X86_GUEST_READ_TLB_OFFSET),
            (tables + 8, X86_GUEST_WRITE_TLB_OFFSET),
        ] {
            emitter.emit_mov_rm(rcx, rax, source, OpWidth::W64);
            emitter.emit_mov_mr(rax, table, rcx, OpWidth::W64);
        }
        emitter.emit_mov_mi_disp(
            rax,
            X86_GUEST_AC_FLAG_OFFSET,
            DispSize::Auto,
            i64::from(value),
            OpWidth::W64,
        );
    }

    /// Jump to code that is not in place yet unless RCX is zero. No flag
    /// changes. Returns the field to patch.
    pub(in super::super) fn emit_jump_unless_rcx_is_zero(&mut self) -> usize {
        self.code.emit_bytes(&[0xE3, 5]); // jrcxz over the jump
        self.emit_jump_placeholder()
    }

    /// `jmp rel32`. Returns the field to patch.
    pub(in super::super) fn emit_jump_placeholder(&mut self) -> usize {
        self.code.emit_u8(0xE9);
        let field = self.code.position();
        self.code.emit_u32(0);
        field
    }

    /// Compare the CPL in `word` of the state at `state`, which is one of the
    /// first eight registers but RSP, with `cpl`.
    fn emit_compare_cpl(&mut self, state: PhysReg, word: i32, cpl: u8) {
        self.code.emit_bytes(&[0x48, 0x83, 0xB8 | state.encoding()]);
        self.code.emit_i32(word);
        self.code.emit_u8(cpl);
    }

    /// PUSHF at `guest_pc` with an operand of `width`. Requires
    /// [`Self::has_inline_stack_flags`]. With RFLAGS.AC at CPL 3 the region ends
    /// in front of the instruction, which can require an alignment check.
    pub(in super::super) fn emit_inline_push_flags(
        &mut self,
        guest_pc: u64,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let (rax, rbp, rsi, rdi) = (PhysReg::Rax, PhysReg::Rbp, PhysReg::Rsi, PhysReg::Rdi);
        let size = width.bits() as u8 / 8;
        let use_lahf = host_supports_lahf_lm();
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(rsi);
        emitter.emit_push(rdi);
        self.code.emit_u8(0x9C); // pushfq
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_pop(rdi);
        emitter.emit_push(rax);
        self.emit_save_status_flags(use_lahf);
        self.emit_load_state_ptr_rax();
        self.emit_load_state_flags(rsi, rax);
        X86Emitter::new(&mut self.code).emit_test_ri(rsi, AC, OpWidth::W32);
        let has_alignment_flag = self.emit_jcc_placeholder(X86Cond::Ne);
        let needs_no_check = self.code.position();
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_and_ri(rsi, !(RF | VM), OpWidth::W32);
        emitter.emit_and_ri(rdi, HOST_FLAGS, OpWidth::W32);
        emitter.emit_or_rr(rdi, rsi, OpWidth::W32);
        // Outside 64-bit mode the probe discards the upper half of the address.
        emitter.emit_mov_rm(rsi, rax, RSP_SLOT, OpWidth::W64);
        emitter.emit_lea(rsi, rsi, -i32::from(size));
        self.emit_release_status_flags(use_lahf);
        X86Emitter::new(&mut self.code).emit_pop(rax);
        self.emit_called_probe(AccessHelper::Store { size }, guest_pc);

        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(rdi, rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
        emitter.emit_mov_rm(rsi, rdi, RSP_SLOT, OpWidth::W64);
        emitter.emit_lea(rsi, rsi, -i32::from(size));
        emitter.emit_mov_mr(rdi, RSP_SLOT, rsi, width);
        emitter.emit_pop(rdi);
        emitter.emit_pop(rsi);
        let done = self.emit_jump_placeholder();

        self.patch_rel32_to_current(has_alignment_flag)?;
        self.emit_compare_cpl(rax, X86_GUEST_CPL_OFFSET, 3);
        let is_supervisor = self.emit_jcc_placeholder(X86Cond::Ne);
        let distance = needs_no_check as i32 - (is_supervisor as i32 + 4);
        self.code.patch_i32(is_supervisor, distance);
        self.emit_release_status_flags(use_lahf);
        for register in [rax, rdi, rsi] {
            X86Emitter::new(&mut self.code).emit_pop(register);
        }
        self.emit_native_exit(guest_pc);
        self.patch_rel32_to_current(done)
    }

    /// POPF at `guest_pc` with an operand of `width` that changes only the status
    /// flags, DF and, at CPL 0, IF. Requires [`Self::has_inline_stack_flags`].
    /// Returns the jump to the code behind the instruction. The code behind this
    /// handles the other images and RFLAGS.AC, which can require an alignment
    /// check.
    pub(in super::super) fn emit_inline_pop_flags(
        &mut self,
        guest_pc: u64,
        width: OpWidth,
    ) -> Result<usize, LowerError> {
        let (rax, rbp, rsi, rdi) = (PhysReg::Rax, PhysReg::Rbp, PhysReg::Rsi, PhysReg::Rdi);
        let size = width.bits() as u8 / 8;
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(rsi);
        emitter.emit_push(rdi);
        emitter.emit_mov_rm(rsi, rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
        emitter.emit_mov_rm(rsi, rsi, RSP_SLOT, OpWidth::W64);
        let load = AccessHelper::Load {
            size,
            signed: false,
        };
        self.emit_called_probe(load, guest_pc);

        // EAX = bits that the image in EDI would change.
        X86Emitter::new(&mut self.code).emit_push(rax);
        self.code.emit_u8(0x9C); // pushfq
        X86Emitter::new(&mut self.code).emit_mov_rm(rsi, rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
        self.emit_load_state_flags(rax, rsi);
        X86Emitter::new(&mut self.code).emit_test_ri(rax, AC, OpWidth::W32);
        let checks_alignment = self.emit_jcc_placeholder(X86Cond::Ne);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_and_ri(rdi, !RF, OpWidth::W32);
        emitter.emit_xor_rr(rax, rdi, OpWidth::W32);
        emitter.emit_test_ri(rax, OTHER_POPPED_FLAGS, OpWidth::W32);
        let changes_other = self.emit_jcc_placeholder(X86Cond::Ne);
        X86Emitter::new(&mut self.code).emit_test_ri(rax, IF, OpWidth::W32);
        let keeps_if = self.emit_jcc_placeholder(X86Cond::E);
        // While the run loop waits for IF, it is clear, and only a helper sets it.
        self.emit_compare_cpl(rsi, X86_GUEST_INTERRUPT_ENABLE_CPL_OFFSET, 0);
        let refused = self.emit_jcc_placeholder(X86Cond::Ne);
        self.code.emit_bytes(&[0x81, 0xB6]); // xor dword [rsi + disp32], imm32
        self.code.emit_u32(X86_GUEST_INTERRUPT_FLAGS_OFFSET as u32);
        self.code.emit_u32(IF as u32);
        self.patch_rel32_to_current(keeps_if)?;

        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_and_ri(rdi, HOST_FLAGS, OpWidth::W32);
        // The exit of the region takes DF from there.
        emitter.emit_mov_mr(rsi, X86_GUEST_RFLAGS_OFFSET, rdi, OpWidth::W64);
        emitter.emit_mov_mr(PhysReg::Rsp, 0, rdi, OpWidth::W64);
        emitter.emit_alu_mi_disp(0, rsi, RSP_SLOT, DispSize::Auto, i64::from(size), width);
        self.emit_flags_frame_pop();
        let done = self.emit_jump_placeholder();

        for field in [checks_alignment, changes_other, refused] {
            self.patch_rel32_to_current(field)?;
        }
        self.emit_flags_frame_pop();
        Ok(done)
    }

    /// Restore RFLAGS, RAX, RDI and RSI from the stack.
    fn emit_flags_frame_pop(&mut self) {
        self.code.emit_u8(0x9D); // popfq
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_pop(PhysReg::Rax);
        emitter.emit_pop(PhysReg::Rdi);
        emitter.emit_pop(PhysReg::Rsi);
    }

    /// `destination` = guest RFLAGS without those that the host has. `state` is
    /// the state pointer. Both are among the first eight registers. Changes the
    /// flags.
    fn emit_load_state_flags(&mut self, destination: PhysReg, state: PhysReg) {
        let register = destination.encoding();
        let operands = 0x80 | register << 3 | state.encoding();
        self.code.emit_bytes(&[0x8B, operands]); // mov destination, [state + ac_flag]
        self.code.emit_u32(X86_GUEST_AC_FLAG_OFFSET as u32);
        self.code.emit_bytes(&[0xC1, 0xE0 | register, AC_BIT]); // shl destination, 18
        for word in [
            X86_GUEST_FIXED_RFLAGS_OFFSET,
            X86_GUEST_INTERRUPT_FLAGS_OFFSET,
        ] {
            self.code.emit_bytes(&[0x0B, operands]); // or destination, [state + word]
            self.code.emit_u32(word as u32);
        }
    }
}
