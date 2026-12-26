//! Helper-backed VEX scalar and 128-bit chunk extraction to memory.

use std::collections::HashMap;

use super::super::jit::OperandResult;
use super::X86_64Lowerer;
use crate::admission::X86JitVexExtractMemorySequence;
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_JIT_VECTOR_SCRATCH_INDEX, X86_STATE_PTR_AT_RBP};
use rax_smir::ir::SmirBlock;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{VReg, VecWidth};

impl X86_64Lowerer {
    /// Fuse one exact VEX scalar or 128-bit chunk extraction whose destination
    /// is guest memory.
    ///
    /// Native extraction writes only preserved host RAX or a borrowed XMM
    /// register. The selected bytes are copied to the nonarchitectural
    /// transfer slot, all borrowed architectural carriers are restored, and
    /// the precise helper performs the sole 1-/2-/4-/8-/16-byte guest write.
    /// A helper failure therefore exits at the instruction PC without
    /// committing guest registers, flags, MXCSR, or memory.
    pub(crate) fn try_lower_jit_vex_extract_memory_destination(
        &mut self,
        block: &SmirBlock,
        index: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(sequence) = crate::admission::x86_jit_vex_extract_memory_sequence(
            block,
            index,
            true,
            &self.x86_instruction_bytes,
            virtual_definitions,
            virtual_uses,
        ) else {
            return Ok(None);
        };

        let (address, size) = match &sequence {
            X86JitVexExtractMemorySequence::Scalar(sequence) => match &block.ops[index + 1].kind {
                OpKind::Store { addr, .. } => (addr, sequence.encoding.memory_width.bytes()),
                _ => unreachable!("validated VEX scalar extraction ends with Store"),
            },
            X86JitVexExtractMemorySequence::Chunk(_) => match &block.ops[index + 6].kind {
                OpKind::VStore { addr, .. } => (addr, 16),
                _ => unreachable!("validated VEX chunk extraction ends with VStore"),
            },
        };
        if self.try_emit_vex_operand(block, index, false, address, size, OperandResult::Vector)? {
            return Ok(Some(sequence.consumed()));
        }

        match &sequence {
            X86JitVexExtractMemorySequence::Scalar(sequence) => {
                let encoding = sequence.encoding;
                self.code.emit_u8(0x50); // push guest RAX
                self.code
                    .emit_bytes(encoding.register_instruction.as_slice());
                self.code.emit_u8(0x51); // push guest RCX
                self.code.emit_bytes(&[0x48, 0x8B, 0x4D]);
                self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8); // mov rcx,[rbp+state]
                self.emit_jit_vector_scratch_gpr_store(encoding.memory_width);
                self.code.emit_u8(0x59); // pop guest RCX
                self.code.emit_u8(0x58); // pop guest RAX
            }
            X86JitVexExtractMemorySequence::Chunk(sequence) => {
                let encoding = sequence.encoding;
                self.code.emit_u8(0x50); // push guest RAX
                self.code
                    .emit_bytes(encoding.register_instruction.as_slice());
                self.emit_load_state_ptr_rax();
                self.emit_jit_vector_scratch_store(PhysReg::Xmm(encoding.scratch), VecWidth::V128);
                self.emit_jit_vector_scratch_restore(encoding.scratch);
                self.code.emit_u8(0x58); // pop guest RAX
            }
        }

        self.emit_jit_vector_mem_helper(
            block.ops[index].guest_pc,
            false,
            X86_JIT_VECTOR_SCRATCH_INDEX as u8,
            address,
            size,
            false,
            true,
        )?;
        Ok(Some(sequence.consumed()))
    }
}
