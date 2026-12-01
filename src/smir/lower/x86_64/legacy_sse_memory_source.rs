//! Unified helper-backed `[rsp]`-staged lowering for legacy SSE/SSE2/SSE3/
//! SSSE3/SSE4.1/SSE4.2/AES-NI/GFNI memory-operand instructions.
//!
//! Loads perform optional 16-byte alignment validation, read the exact
//! 1/2/4/8/16-byte operand via `rax_jit_vec_load` into nonarchitectural
//! `GuestRegs.vector_scratch`, stage 16 bytes onto the 16-byte-aligned host
//! stack slot `[rsp]` using flag-neutral GPR moves (clobbering zero XMM
//! registers, so even implicit-`XMM0` `BLENDV*` instructions execute verbatim),
//! replay the rewritten `[rsp]` instruction, and tear down the 16-byte frame
//! with flag-neutral `lea rsp, [rsp+16]`.
//!
//! Stores execute the rewritten `[rsp]` store instruction into the temporary
//! host stack slot (mutating zero guest state on fault), copy the bytes into
//! `GuestRegs.vector_scratch`, and commit exactly `mem_size` bytes to guest
//! memory via `rax_jit_vec_store`.

use std::collections::HashMap;

use super::{X86_64Lowerer, X86Emitter};
use crate::smir::ir::types::{OpWidth, VReg};
use crate::smir::ir::{SmirBlock, X86LegacySseMemorySpecial};
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::{
    LowerError, X86_GUEST_VECTOR_SCRATCH_OFFSET, X86_JIT_VECTOR_SCRATCH_INDEX,
};

impl X86_64Lowerer {
    /// Copy 16 bytes from `GuestRegs.vector_scratch[0..16]` into `[rsp..rsp+16]`
    /// using only saved GPRs `RAX` and `RDX` (zero XMM touches, RFLAGS-neutral).
    fn emit_copy_vector_scratch_to_rsp_16(&mut self) {
        self.code.emit_u8(0x50); // push guest RAX
        self.code.emit_u8(0x52); // push guest RDX (caller [rsp] is now [rsp+16])
        self.emit_load_state_ptr_rax();
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(
                PhysReg::Rdx,
                PhysReg::Rax,
                X86_GUEST_VECTOR_SCRATCH_OFFSET,
                OpWidth::W64,
            );
            emitter.emit_mov_mr(PhysReg::Rsp, 16, PhysReg::Rdx, OpWidth::W64);
            emitter.emit_mov_rm(
                PhysReg::Rdx,
                PhysReg::Rax,
                X86_GUEST_VECTOR_SCRATCH_OFFSET + 8,
                OpWidth::W64,
            );
            emitter.emit_mov_mr(PhysReg::Rsp, 24, PhysReg::Rdx, OpWidth::W64);
        }
        self.code.emit_u8(0x5A); // pop guest RDX
        self.code.emit_u8(0x58); // pop guest RAX
    }

    /// Copy 16 bytes from `[rsp..rsp+16]` into `GuestRegs.vector_scratch[0..16]`
    /// using only saved GPRs `RAX` and `RDX` (zero XMM touches, RFLAGS-neutral).
    fn emit_copy_rsp_to_vector_scratch_16(&mut self) {
        self.code.emit_u8(0x50); // push guest RAX
        self.code.emit_u8(0x52); // push guest RDX (caller [rsp] is now [rsp+16])
        self.emit_load_state_ptr_rax();
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(PhysReg::Rdx, PhysReg::Rsp, 16, OpWidth::W64);
            emitter.emit_mov_mr(
                PhysReg::Rax,
                X86_GUEST_VECTOR_SCRATCH_OFFSET,
                PhysReg::Rdx,
                OpWidth::W64,
            );
            emitter.emit_mov_rm(PhysReg::Rdx, PhysReg::Rsp, 24, OpWidth::W64);
            emitter.emit_mov_mr(
                PhysReg::Rax,
                X86_GUEST_VECTOR_SCRATCH_OFFSET + 8,
                PhysReg::Rdx,
                OpWidth::W64,
            );
        }
        self.code.emit_u8(0x5A); // pop guest RDX
        self.code.emit_u8(0x58); // pop guest RAX
    }

    /// Fuse one validated legacy SSE memory-operand span.
    pub(crate) fn try_lower_jit_legacy_sse_memory_source(
        &mut self,
        block: &SmirBlock,
        index: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(sequence) = crate::smir::lower::runtime::x86_jit_legacy_sse_memory_sequence(
            block,
            index,
            true,
            &self.x86_instruction_bytes,
            virtual_definitions,
            virtual_uses,
        ) else {
            return Ok(None);
        };

        let guest_pc = block.ops[index].guest_pc;
        let encoding = sequence.encoding;

        // 1. If the lifted instruction enforces 16-byte guest alignment, run
        //    that check before any memory access.
        if sequence.has_align16_check {
            self.lower_op(&block.ops[index])?;
        }

        if encoding.is_store {
            // Store: replay into temporary aligned [rsp], copy to vector_scratch,
            // then commit exactly `mem_size` bytes through the precise MMU helper.
            {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
            }
            self.code.emit_bytes(encoding.stack_instruction.as_slice());
            self.emit_copy_rsp_to_vector_scratch_16();
            {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
            }
            self.emit_jit_vector_mem_helper(
                guest_pc,
                false,
                X86_JIT_VECTOR_SCRATCH_INDEX as u8,
                &sequence.address,
                encoding.mem_size,
                false,
                true,
            )?;
            return Ok(Some(sequence.consumed));
        }

        // Load: read exact `mem_size` bytes into `GuestRegs.vector_scratch`
        // (zeroing upper bytes), then stage onto `[rsp]` and replay.
        self.emit_jit_vector_mem_helper(
            guest_pc,
            true,
            X86_JIT_VECTOR_SCRATCH_INDEX as u8,
            &sequence.address,
            encoding.mem_size,
            true,
            true,
        )?;

        let estimate = encoding.special == X86LegacySseMemorySpecial::EstimateControl;
        if estimate {
            self.emit_estimate_control_enter();
        }
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
        }
        self.emit_copy_vector_scratch_to_rsp_16();

        if let Some(dst_gpr) = encoding.state_gpr_dst {
            // `CVT[T]SS2SI` / `CVT[T]SD2SI` targeting guest RSP (4) or RBP (5):
            // rewritten instruction targets host RAX and reads `[rsp+8]` while
            // guest RAX is pushed at `[rsp]`.
            self.code.emit_u8(0x50); // push guest RAX
            self.code.emit_bytes(encoding.stack_instruction.as_slice());
            self.code.emit_u8(0x52); // push guest RDX
            {
                let mut emitter = X86Emitter::new(&mut self.code);
                // Load GuestRegs pointer into RDX from [rbp + state_ptr].
                emitter.emit_mov_rm(
                    PhysReg::Rdx,
                    PhysReg::Rbp,
                    crate::smir::lower::X86_STATE_PTR_AT_RBP,
                    OpWidth::W64,
                );
                emitter.emit_mov_mr(
                    PhysReg::Rdx,
                    i32::from(dst_gpr) * 8,
                    PhysReg::Rax,
                    OpWidth::W64,
                );
                if dst_gpr == 5 {
                    // Keep the prologue's saved guest RBP coherent.
                    emitter.emit_mov_mr(PhysReg::Rbp, 0, PhysReg::Rax, OpWidth::W64);
                }
            }
            self.code.emit_u8(0x5A); // pop guest RDX
            self.code.emit_u8(0x58); // pop guest RAX
        } else {
            self.code.emit_bytes(encoding.stack_instruction.as_slice());
        }

        if encoding.special == X86LegacySseMemorySpecial::PtestFlags {
            self.emit_ptest_defined_flag_canonicalization();
        }
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        if estimate {
            self.emit_estimate_control_exit();
        }

        Ok(Some(sequence.consumed))
    }
}
