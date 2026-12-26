//! Helper-backed VEX unary memory-source lowering.

use std::collections::HashMap;

use super::{VecEncoding, VecEncodingKind, X86_64Lowerer};
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_JIT_VECTOR_SCRATCH_INDEX};
use rax_smir::ir::SmirBlock;
use rax_smir::ir::ops::{OpKind, X86SsePrefix, X86VecMap};
use rax_smir::ir::types::{VReg, VecWidth};

impl X86_64Lowerer {
    /// Fuse one exact VEX.128 `VPHMINPOSUW` memory source.
    ///
    /// The precise MMU helper commits only the nonarchitectural 16-byte
    /// transfer slot. A byte-validated register-source rewrite consumes the
    /// helper value from a borrowed low XMM register, which is restored in
    /// full before continuation.
    pub(crate) fn try_lower_jit_vex_phminposuw_memory_source(
        &mut self,
        block: &SmirBlock,
        index: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(sequence) = crate::admission::x86_jit_vex_phminposuw_memory_sequence(
            block,
            index,
            true,
            &self.x86_instruction_bytes,
            virtual_definitions,
            virtual_uses,
        ) else {
            return Ok(None);
        };
        let address = match &block.ops[index].kind {
            OpKind::VLoad { addr, .. } => addr,
            _ => unreachable!("validated VEX PHMINPOSUW sequence starts with VLoad"),
        };
        if self.try_emit_vex_source_operand(
            block,
            index,
            address,
            16,
            sequence.encoding.destination,
        )? {
            return Ok(Some(sequence.consumed));
        }
        self.emit_jit_vector_mem_helper(
            block.ops[index].guest_pc,
            true,
            X86_JIT_VECTOR_SCRATCH_INDEX as u8,
            address,
            16,
            true,
            true,
        )?;

        let encoding = sequence.encoding;
        let scratch = PhysReg::Xmm(encoding.scratch);
        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.emit_jit_vector_scratch_load(scratch, VecWidth::V128);
        self.code
            .emit_bytes(encoding.register_instruction.as_slice());
        self.emit_jit_vector_scratch_restore(encoding.scratch);
        self.code.emit_u8(0x58); // pop guest RAX

        if self.avx_ymm16_vector_state {
            self.emit_avx_ymm16_state_backed_upper_clear(encoding.destination);
        }
        Ok(Some(sequence.consumed))
    }

    fn vex_packed_abs_phys_reg(index: u8, width: VecWidth) -> PhysReg {
        match width {
            VecWidth::V128 => PhysReg::Xmm(index),
            VecWidth::V256 => PhysReg::Ymm(index),
            _ => unreachable!("validated VEX packed-absolute-value width"),
        }
    }

    /// Fuse one byte-validated VEX `VPABSB`/`VPABSW`/`VPABSD` memory source.
    /// The MMU helper commits only a nonarchitectural transfer slot. A low
    /// vector register not named by the guest instruction carries the helper
    /// result and is restored in full before continuation.
    pub(crate) fn try_lower_jit_vex_packed_abs_memory_source(
        &mut self,
        block: &SmirBlock,
        index: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(sequence) = crate::admission::x86_jit_vex_packed_abs_memory_sequence(
            block,
            index,
            true,
            &self.x86_instruction_bytes,
            virtual_definitions,
            virtual_uses,
        ) else {
            return Ok(None);
        };
        let address = match &block.ops[index].kind {
            OpKind::VLoad { addr, .. } => addr,
            _ => unreachable!("validated VEX packed-absolute-value sequence starts with VLoad"),
        };
        if self.try_emit_vex_source_operand(
            block,
            index,
            address,
            sequence.memory_size,
            sequence.destination,
        )? {
            return Ok(Some(sequence.consumed));
        }
        self.emit_jit_vector_mem_helper(
            block.ops[index].guest_pc,
            true,
            X86_JIT_VECTOR_SCRATCH_INDEX as u8,
            address,
            sequence.memory_size,
            true,
            true,
        )?;

        let scratch_index = (0..16u8)
            .find(|candidate| *candidate != sequence.destination)
            .expect("one VEX destination leaves fifteen scratch registers");
        let scratch = Self::vex_packed_abs_phys_reg(scratch_index, sequence.width);
        let destination = Self::vex_packed_abs_phys_reg(sequence.destination, sequence.width);

        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.emit_jit_vector_scratch_load(scratch, sequence.width);
        self.emit_vec_rr(
            VecEncoding {
                kind: VecEncodingKind::Vex,
                map: X86VecMap::Map0F38,
                pp: X86SsePrefix::OpSize,
                opcode: sequence.opcode,
                width: sequence.width,
                w: sequence.w,
            },
            destination,
            scratch,
            0,
        );
        self.emit_jit_vector_scratch_restore(scratch_index);
        self.code.emit_u8(0x58); // pop guest RAX

        if self.avx_ymm16_vector_state {
            self.emit_avx_ymm16_state_backed_upper_clear(sequence.destination);
        }
        Ok(Some(sequence.consumed))
    }
}
