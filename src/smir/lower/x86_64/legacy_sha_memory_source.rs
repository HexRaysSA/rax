//! Helper-backed legacy SSE SHA-NI memory-source lowering.

use std::collections::HashMap;

use super::X86_64Lowerer;
use crate::smir::ir::SmirBlock;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{VReg, VecWidth};
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::{LowerError, X86_JIT_VECTOR_SCRATCH_INDEX};

impl X86_64Lowerer {
    /// Fuse the exact 11-op legacy SHA-NI memory-source sequence.
    ///
    /// First checks 16-byte memory alignment (`#GP` before reading memory),
    /// reads 16 bytes into nonarchitectural `GuestRegs.vector_scratch`, loads
    /// that value into a borrowed low XMM scratch register, replays the exact
    /// register-form SHA-NI instruction (preserving upper YMM/ZMM bits), and
    /// restores the borrowed register completely. Works under `SseXmm16`,
    /// `AvxYmm16`, and AVX-512 vector bridges.
    pub(crate) fn try_lower_jit_legacy_sha_memory_source(
        &mut self,
        block: &SmirBlock,
        index: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(sequence) = crate::smir::lower::runtime::x86_jit_legacy_sha_memory_sequence(
            block,
            index,
            true,
            &self.x86_instruction_bytes,
            virtual_definitions,
            virtual_uses,
        ) else {
            return Ok(None);
        };
        let address = match &block.ops[index + 1].kind {
            OpKind::VLoad { addr, .. } => addr,
            _ => unreachable!("validated legacy SHA sequence has VLoad at index + 1"),
        };
        // 1. 16-byte alignment check precedes memory translation/read.
        self.lower_op(&block.ops[index])?;
        // 2. Load 16-byte memory source into nonarchitectural scratch.
        self.emit_jit_vector_mem_helper(
            block.ops[index].guest_pc,
            true,
            X86_JIT_VECTOR_SCRATCH_INDEX as u8,
            address,
            16,
            true,
            true,
        )?;
        // 3. Replay register-form SHA-NI with borrowed scratch XMM, preserving
        //    upper YMM/ZMM bits of both destination and scratch.
        let scratch = PhysReg::Xmm(sequence.encoding.scratch);
        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.emit_jit_vector_scratch_load(scratch, VecWidth::V128);
        self.code
            .emit_bytes(sequence.encoding.register_instruction.as_slice());
        self.emit_jit_vector_scratch_restore(sequence.encoding.scratch);
        self.code.emit_u8(0x58); // pop guest RAX
        Ok(Some(sequence.consumed))
    }
}
