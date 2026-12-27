//! Unified lowering for legacy SSE/SSE2/SSE3/SSSE3/SSE4.1/SSE4.2/AES-NI/GFNI
//! memory-operand instructions.
//!
//! In a function with inline TLB probes, the instruction runs with the host
//! address of the operand (`jit/vector_operand.rs`). RCPPS, RCPSS, RSQRTPS and
//! RSQRTSS, and code without probes, use the stack slot described below.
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

use super::super::jit::{OperandInstruction, OperandResult};
use super::{X86_64Lowerer, X86Emitter};
use crate::admission::X86JitLegacySseMemorySequence;
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_GUEST_VECTOR_SCRATCH_OFFSET, X86_JIT_VECTOR_SCRATCH_INDEX};
use rax_smir::ir::types::{OpWidth, VReg};
use rax_smir::ir::{SmirBlock, X86LegacySseMemorySpecial};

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

    /// Run the instruction with its operand in guest RAM. Returns false without
    /// any code if this function has no inline TLB probes.
    fn try_emit_legacy_sse_operand(
        &mut self,
        guest_pc: u64,
        sequence: &X86JitLegacySseMemorySequence,
    ) -> Result<bool, LowerError> {
        let encoding = &sequence.encoding;
        // The host would raise #GP for the address of an operand that needs no
        // alignment check.
        if encoding.mem_size == 16 && !sequence.has_align16_check {
            return Ok(false);
        }
        let result = match encoding.special {
            X86LegacySseMemorySpecial::Normal
            | X86LegacySseMemorySpecial::EnterMmx
            | X86LegacySseMemorySpecial::MmxDst => OperandResult::Vector,
            X86LegacySseMemorySpecial::FlagCompare => OperandResult::Flags,
            X86LegacySseMemorySpecial::PtestFlags => OperandResult::TestFlags,
            X86LegacySseMemorySpecial::GprDst => OperandResult::Register(encoding.reg_index),
            // The estimate runs with an MXCSR of its own.
            X86LegacySseMemorySpecial::EstimateControl => return Ok(false),
        };
        let operand = OperandInstruction {
            guest_pc,
            is_load: !encoding.is_store,
            size: encoding.mem_size,
            alignment: if sequence.has_align16_check { 16 } else { 1 },
            instruction: encoding.stack_instruction,
            narrow_leaf: false,
            result,
        };
        self.try_emit_operand_instruction(&operand, &sequence.address)
    }

    /// Fuse one validated legacy SSE memory-operand span.
    pub(crate) fn try_lower_jit_legacy_sse_memory_source(
        &mut self,
        block: &SmirBlock,
        index: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(sequence) = crate::admission::x86_jit_legacy_sse_memory_sequence(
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

        if self.try_emit_legacy_sse_operand(guest_pc, &sequence)? {
            if encoding.special.enters_mmx() {
                self.lower_op(&block.ops[index + sequence.consumed - 1])?;
            }
            return Ok(Some(sequence.consumed));
        }

        if encoding.is_store {
            // MOVAPS, MOVDQA and the non-temporal stores are plain moves with a
            // lowering of their own. Any other check runs before the store.
            if sequence.has_align16_check {
                self.lower_op(&block.ops[index])?;
            }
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
        self.emit_jit_aligned_vector_load(
            guest_pc,
            X86_JIT_VECTOR_SCRATCH_INDEX as u8,
            &sequence.address,
            encoding.mem_size,
            if sequence.has_align16_check { 16 } else { 1 },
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
            // `CVT[T]SS2SI` / `CVT[T]SD2SI` targeting guest RSP (4), RBP (5) or
            // R16 to R31: rewritten instruction targets host RAX and reads
            // `[rsp+8]` while guest RAX is pushed at `[rsp]`.
            self.code.emit_u8(0x50); // push guest RAX
            self.code.emit_bytes(encoding.stack_instruction.as_slice());
            self.code.emit_u8(0x52); // push guest RDX
            {
                let mut emitter = X86Emitter::new(&mut self.code);
                // Load GuestRegs pointer into RDX from [rbp + state_ptr].
                emitter.emit_mov_rm(
                    PhysReg::Rdx,
                    PhysReg::Rbp,
                    crate::X86_STATE_PTR_AT_RBP,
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
        if encoding.special.enters_mmx() {
            self.lower_op(&block.ops[index + sequence.consumed - 1])?;
        }

        Ok(Some(sequence.consumed))
    }
}
