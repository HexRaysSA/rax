//! Helper-backed AMD VEX FMA4 memory-source lowering.

use std::collections::HashMap;

use super::X86_64Lowerer;
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_JIT_VECTOR_SCRATCH_INDEX};
use rax_smir::ir::SmirBlock;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{VReg, VecWidth};

impl X86_64Lowerer {
    fn vex_fma4_memory_phys_reg(index: u8, width: VecWidth) -> PhysReg {
        match width {
            VecWidth::V128 => PhysReg::Xmm(index),
            VecWidth::V256 => PhysReg::Ymm(index),
            _ => unreachable!("validated FMA4 vector width"),
        }
    }

    /// Fuse one exact scalar or packed FMA4 memory-source decomposition.
    ///
    /// The MMU helper commits only the nonarchitectural vector transfer slot.
    /// A byte-validated register-source rewrite consumes the helper value from
    /// a borrowed low vector register, which is restored completely before
    /// continuation. Guest MXCSR remains active for the fused operation, and
    /// the enclosing vector trampoline captures accrued status.
    pub(crate) fn try_lower_jit_vex_fma4_memory_source(
        &mut self,
        block: &SmirBlock,
        index: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(sequence) = crate::admission::x86_jit_vex_fma4_memory_sequence(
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
            OpKind::Load { addr, .. } | OpKind::VLoad { addr, .. } => addr,
            _ => unreachable!("validated FMA4 sequence starts with a memory load"),
        };
        self.emit_jit_vector_mem_helper(
            block.ops[index].guest_pc,
            true,
            X86_JIT_VECTOR_SCRATCH_INDEX as u8,
            address,
            sequence.encoding.memory_size,
            true,
            true,
        )?;

        let scratch =
            Self::vex_fma4_memory_phys_reg(sequence.encoding.scratch, sequence.encoding.width);
        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.emit_jit_vector_scratch_load(scratch, sequence.encoding.width);
        self.code
            .emit_bytes(sequence.encoding.register_instruction.as_slice());
        self.emit_jit_vector_scratch_restore(sequence.encoding.scratch);
        self.code.emit_u8(0x58); // pop guest RAX

        if self.avx_ymm16_vector_state {
            self.emit_avx_ymm16_state_backed_upper_clear(sequence.encoding.destination);
        }
        Ok(Some(sequence.consumed))
    }
}
