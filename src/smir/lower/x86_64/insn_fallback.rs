//! Per-instruction runtime fallback lowering (`GuestRegs.insn_fallback_fn`).
//!
//! When a compiled x86-64 region contains an instruction requiring a host ISA
//! extension absent on the running CPU (for example guest AVX-512/AVX10.2 on
//! an AVX2 host), that individual retirement block is lowered as a state-synced
//! helper call to `rax_jit_exec_fallback_insn` rather than ejecting the entire
//! region to the interpreter.

use super::{X86_64Lowerer, X86Emitter};
use crate::smir::ir::types::BlockId;
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::{
    LowerError, X86_GUEST_INSN_FALLBACK_FN_OFFSET, X86_GUEST_RFLAGS_OFFSET, X86_STATE_PTR_AT_RBP,
};
use std::collections::HashMap;

impl X86_64Lowerer {
    /// Register single-instruction retirement blocks to lower through
    /// `GuestRegs.insn_fallback_fn(state, guest_pc, expected_next_pc)`.
    /// Each entry maps `block_id -> (guest_pc, expected_next_pc, target_block)`.
    pub fn set_fallback_blocks(&mut self, blocks: HashMap<BlockId, (u64, u64, BlockId)>) {
        self.fallback_blocks = blocks;
    }

    /// Emit one fault-precise, SMC-safe single-instruction helper callout and
    /// resume native execution at `target` when the helper returns non-zero.
    pub(crate) fn emit_jit_insn_fallback(
        &mut self,
        source: BlockId,
        guest_pc: u64,
        expected_next_pc: u64,
        target: BlockId,
    ) -> Result<(), LowerError> {
        // --- spill: push rax; rax=state ptr; pushfq; spill GPRs + RAX + RFLAGS ---
        self.code.emit_u8(0x50); // push rax
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x8B);
        self.code.emit_u8(0x45);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8); // mov rax, [rbp + state_ptr]
        self.code.emit_u8(0x9C); // pushfq
        for enc in [1u8, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
            self.emit_struct_mov(PhysReg::Rax, enc, (enc as i32) * 8, true);
        }
        // mov rcx, [rsp+8] (saved guest RAX) -> gr.gpr[0]
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x8B);
        self.code.emit_u8(0x4C);
        self.code.emit_u8(0x24);
        self.code.emit_u8(0x08);
        self.emit_struct_mov(PhysReg::Rax, 1, 0, true);
        // mov rcx, [rsp+0] (saved guest RFLAGS) -> gr.rflags
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x8B);
        self.code.emit_u8(0x0C);
        self.code.emit_u8(0x24);
        self.emit_struct_mov(PhysReg::Rax, 1, X86_GUEST_RFLAGS_OFFSET, true);

        // Spill any active native vector/MMX/MXCSR registers and clear DF for C ABI.
        self.emit_helper_call_state(PhysReg::Rax, true, self.native_vector_state_active);

        // SysV args: RDI = state, RSI = guest_pc, RDX = expected_next_pc.
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x89);
        self.code.emit_u8(0xC7); // mov rdi, rax
        self.emit_movabs(6, guest_pc); // movabs rsi, guest_pc
        self.emit_movabs(2, expected_next_pc); // movabs rdx, expected_next_pc

        self.emit_host_c_helper_call(X86_GUEST_INSN_FALLBACK_FN_OFFSET as u32);
        // mov rcx, [rbp + state_ptr]
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x8B);
        self.code.emit_u8(0x4D);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8);
        // test rax, rax; jz bail
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x85);
        self.code.emit_u8(0xC0);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x84);
        let jz_pos = self.code.position();
        self.code.emit_u32(0);

        // --- success: reload post-instruction state and continue to target ---
        self.emit_helper_call_state(PhysReg::Rcx, false, self.native_vector_state_active);
        self.code.emit_u8(0xFF);
        self.code.emit_u8(0xB1);
        self.code.emit_u32(X86_GUEST_RFLAGS_OFFSET as u32); // push qword [rcx + rflags]
        self.code.emit_bytes(&[0x48, 0x81, 0x24, 0x24]);
        self.code.emit_i32(-0x44101); // keep host TF/NT/AC clear
        self.code.emit_u8(0x9D); // popfq
        self.emit_sync_saved_rbp_from_state(PhysReg::Rcx);
        self.emit_reload_all(PhysReg::Rcx);
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        self.emit_branch_edge(source, target)?;

        // --- bailout: helper published exit_pc; restore state and exit ---
        let bail = self.code.position();
        self.code
            .patch_i32(jz_pos, (bail as i64 - (jz_pos as i64 + 4)) as i32);
        self.emit_helper_call_state(PhysReg::Rcx, false, self.native_vector_state_active);
        self.code.emit_u8(0xFF);
        self.code.emit_u8(0xB1);
        self.code.emit_u32(X86_GUEST_RFLAGS_OFFSET as u32);
        self.code.emit_bytes(&[0x48, 0x81, 0x24, 0x24]);
        self.code.emit_i32(-0x44101);
        self.code.emit_u8(0x9D);
        self.emit_sync_saved_rbp_from_state(PhysReg::Rcx);
        self.emit_reload_all(PhysReg::Rcx);
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        self.emit_epilogue_with_ret(None);
        Ok(())
    }
}
