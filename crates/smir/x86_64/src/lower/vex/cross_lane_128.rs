//! Helper-backed VEX 128-bit cross-lane memory-source lowering.

use std::collections::HashMap;

use super::X86_64Lowerer;
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_JIT_VECTOR_SCRATCH_INDEX};
use rax_smir::ir::SmirBlock;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{VReg, VecWidth};

impl X86_64Lowerer {
    fn vex_cross_lane_128_memory_phys_reg(index: u8, width: VecWidth) -> PhysReg {
        match width {
            VecWidth::V128 => PhysReg::Xmm(index),
            VecWidth::V256 => PhysReg::Ymm(index),
            _ => unreachable!("validated VEX cross-lane source width"),
        }
    }

    /// Fuse one exact VEX 128-bit cross-lane memory-source decomposition.
    ///
    /// The MMU helper commits only the nonarchitectural vector transfer slot.
    /// A byte-validated register-source rewrite consumes the helper value from
    /// a borrowed low vector register that cannot alias the destination or
    /// first source and is restored completely before continuation.
    pub(crate) fn try_lower_jit_vex_cross_lane_128_memory_source(
        &mut self,
        block: &SmirBlock,
        index: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(sequence) = crate::admission::x86_jit_vex_cross_lane_128_memory_sequence(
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
            _ => unreachable!("validated VEX cross-lane sequence starts with VLoad"),
        };
        if self.try_emit_vex_source_operand(
            block,
            index,
            address,
            sequence.encoding.memory_size,
            sequence.encoding.destination,
        )? {
            return Ok(Some(sequence.consumed));
        }
        self.emit_jit_vector_mem_helper(
            block.ops[index].guest_pc,
            true,
            X86_JIT_VECTOR_SCRATCH_INDEX as u8,
            address,
            sequence.encoding.memory_size,
            true,
            true,
        )?;

        let encoding = sequence.encoding;
        let scratch =
            Self::vex_cross_lane_128_memory_phys_reg(encoding.scratch, encoding.source_width);
        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.emit_jit_vector_scratch_load(scratch, encoding.source_width);
        self.code
            .emit_bytes(encoding.register_instruction.as_slice());
        self.emit_jit_vector_scratch_restore(encoding.scratch);
        self.code.emit_u8(0x58); // pop guest RAX

        if self.avx_ymm16_vector_state {
            self.emit_avx_ymm16_state_backed_upper_clear(encoding.destination);
        }
        Ok(Some(sequence.consumed))
    }
}
