//! Helper-backed VEX `VDPPS`/`VDPPD` memory-source lowering.

use std::collections::HashMap;

use super::{VecEncoding, VecEncodingKind, X86_64Lowerer};
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_JIT_VECTOR_SCRATCH_INDEX};
use rax_smir::ir::SmirBlock;
use rax_smir::ir::ops::{OpKind, X86SsePrefix, X86VecMap};
use rax_smir::ir::types::{VReg, VecElementType, VecWidth};

impl X86_64Lowerer {
    fn vex_fp_dot_product_phys_reg(index: u8, width: VecWidth) -> PhysReg {
        match width {
            VecWidth::V128 => PhysReg::Xmm(index),
            VecWidth::V256 => PhysReg::Ymm(index),
            _ => unreachable!("validated VEX floating-point dot-product width"),
        }
    }

    /// Fuse the exact two-op decomposition for one VEX `VDPPS`/`VDPPD`
    /// memory source. The MMU helper commits only the nonarchitectural vector
    /// transfer slot. A byte-validated register-source instruction consumes
    /// that value from a borrowed low vector register, which is restored
    /// completely before native execution continues.
    ///
    /// Guest MXCSR remains active after the helper, so the native dot product
    /// accrues its stage-ordered status flags. CPU-level native admission
    /// separately requires all six exception masks, preventing host
    /// #XM/SIGFPE from escaping the precise guest frontier.
    pub(crate) fn try_lower_jit_vex_fp_dot_product_memory_source(
        &mut self,
        block: &SmirBlock,
        index: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(sequence) = crate::admission::x86_jit_vex_fp_dot_product_memory_sequence(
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
            _ => unreachable!("validated VEX floating-point dot product starts with VLoad"),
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
            .find(|candidate| *candidate != sequence.destination && *candidate != sequence.source1)
            .expect("two VEX operands leave at least fourteen scratch registers");
        let scratch = Self::vex_fp_dot_product_phys_reg(scratch_index, sequence.width);
        let destination = Self::vex_fp_dot_product_phys_reg(sequence.destination, sequence.width);
        let source1 = Self::vex_fp_dot_product_phys_reg(sequence.source1, sequence.width);
        let opcode = match sequence.elem {
            VecElementType::F32 => 0x40,
            VecElementType::F64 => 0x41,
            _ => unreachable!("validated floating-point dot-product element"),
        };

        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.emit_jit_vector_scratch_load(scratch, sequence.width);
        self.emit_vec_rrr_imm(
            VecEncoding {
                kind: VecEncodingKind::Vex,
                map: X86VecMap::Map0F3A,
                pp: X86SsePrefix::OpSize,
                opcode,
                width: sequence.width,
                // Intel defines VEX.W as ignored; preserve source provenance.
                w: sequence.w,
            },
            destination,
            source1,
            scratch,
            sequence.immediate,
        );
        self.emit_jit_vector_scratch_restore(scratch_index);
        self.code.emit_u8(0x58); // pop guest RAX

        if self.avx_ymm16_vector_state {
            self.emit_avx_ymm16_state_backed_upper_clear(sequence.destination);
        }
        Ok(Some(sequence.consumed))
    }
}
