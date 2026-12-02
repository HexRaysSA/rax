//! Per-instruction runtime fallback lowering (`GuestRegs.insn_fallback_fn`).
//!
//! When a compiled x86-64 region contains an instruction requiring a host ISA
//! extension absent on the running CPU (for example guest AVX-512/AVX10.2 on
//! an AVX2 host), an unmasked-MXCSR FP op, or a Mode32 long-mode-only system
//! op, that individual retirement block is lowered as a state-synced helper
//! call to `rax_jit_exec_fallback_insn` rather than ejecting the entire region
//! to the interpreter.

use super::{X86_64Lowerer, X86Emitter};
use crate::smir::ir::types::BlockId;
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::{
    LowerError, X86_GUEST_INSN_FALLBACK_FN_OFFSET, X86_GUEST_RFLAGS_OFFSET, X86_STATE_PTR_AT_RBP,
};
use std::collections::HashMap;

/// Descriptor for one single-instruction retirement block lowered through
/// `GuestRegs.insn_fallback_fn(state, guest_pc, expected_next_pc, alt_next_pc, has_alt)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86FallbackBlock {
    /// Guest PC of the instruction to execute via the direct interpreter.
    pub guest_pc: u64,
    /// Primary post-instruction PC (return value `1` -> jump to `next_target`).
    pub next_pc: u64,
    /// Native successor block corresponding to `next_pc`.
    pub next_target: BlockId,
    /// Optional secondary post-instruction `(pc, target_block)` for conditional
    /// branch fallbacks (return value `2` -> jump to `alt_target`).
    pub alt_target: Option<(u64, BlockId)>,
}

impl X86_64Lowerer {
    /// Register single-instruction retirement blocks to lower through
    /// `GuestRegs.insn_fallback_fn`.
    pub fn set_fallback_blocks(&mut self, blocks: HashMap<BlockId, X86FallbackBlock>) {
        self.fallback_blocks = blocks;
    }

    fn emit_fallback_restore_state(&mut self) {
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
    }

    /// Emit one fault-precise, SMC-safe single-instruction helper callout and
    /// resume native execution at `next_target` (rc == 1) or `alt_target`
    /// (rc == 2), or exit cleanly when the helper returns `0`.
    pub(crate) fn emit_jit_insn_fallback(
        &mut self,
        source: BlockId,
        desc: X86FallbackBlock,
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

        // SysV args: RDI = state, RSI = guest_pc, RDX = next_pc, RCX = alt_pc, R8 = has_alt.
        let (alt_pc, has_alt) = match desc.alt_target {
            Some((pc, _)) => (pc, 1u32),
            None => (0u64, 0u32),
        };
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x89);
        self.code.emit_u8(0xC7); // mov rdi, rax
        self.emit_movabs(6, desc.guest_pc); // movabs rsi, guest_pc
        self.emit_movabs(2, desc.next_pc); // movabs rdx, next_pc
        self.emit_movabs(1, alt_pc); // movabs rcx, alt_pc
        self.code.emit_bytes(&[0x41, 0xB8]); // mov r8d, has_alt
        self.code.emit_u32(has_alt);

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

        // Optional secondary target dispatch (`rax == 2` -> `alt_block`).
        let je_alt_pos = if desc.alt_target.is_some() {
            // cmp rax, 2; je alt_path
            self.code.emit_bytes(&[0x48, 0x83, 0xF8, 0x02, 0x0F, 0x84]);
            let pos = self.code.position();
            self.code.emit_u32(0);
            Some(pos)
        } else {
            None
        };

        // --- primary success (`rax == 1`): reload state and continue to next_target ---
        self.emit_fallback_restore_state();
        self.emit_branch_edge(source, desc.next_target)?;

        // --- secondary success (`rax == 2`): reload state and continue to alt_block ---
        if let (Some(je_pos), Some((_, alt_block))) = (je_alt_pos, desc.alt_target) {
            let alt_off = self.code.position();
            self.code
                .patch_i32(je_pos, (alt_off as i64 - (je_pos as i64 + 4)) as i32);
            self.emit_fallback_restore_state();
            self.emit_branch_edge(source, alt_block)?;
        }

        // --- bailout (`rax == 0`): helper published exit_pc; restore state and exit ---
        let bail = self.code.position();
        self.code
            .patch_i32(jz_pos, (bail as i64 - (jz_pos as i64 + 4)) as i32);
        self.emit_fallback_restore_state();
        self.emit_epilogue_with_ret(None);
        Ok(())
    }
}
