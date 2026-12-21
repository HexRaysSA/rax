//! Helper-backed EVEX VPSHUFD/VPSHUFHW/VPSHUFLW memory lowering.

use std::collections::HashMap;

use super::{X86_64Lowerer, X86Emitter};
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_JIT_VECTOR_SCRATCH_INDEX};
use rax_smir::ir::SmirBlock;
use rax_smir::ir::X86EvexLaneShuffleMemoryReplay;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{SignExtend, VReg, VecWidth};

impl X86_64Lowerer {
    fn evex_lane_shuffle_phys_reg(index: u8, width: VecWidth) -> PhysReg {
        match width {
            VecWidth::V128 => PhysReg::Xmm(index),
            VecWidth::V256 => PhysReg::Ymm(index),
            VecWidth::V512 => PhysReg::Zmm(index),
            _ => unreachable!("validated EVEX packed lane-shuffle width"),
        }
    }

    fn emit_evex_lane_shuffle_broadcast_replay(
        &mut self,
        block: &SmirBlock,
        index: usize,
        sequence: crate::admission::X86JitEvexLaneShuffleMemorySequence,
        memory_width: rax_smir::ir::types::MemWidth,
        stack_instruction: rax_smir::ir::X86InstructionBytes,
    ) -> Result<(), LowerError> {
        let address = match &block.ops[index + sequence.address_offset].kind {
            OpKind::Load {
                addr,
                width,
                sign: SignExtend::Zero,
                ..
            } if *width == memory_width => addr,
            _ => unreachable!("validated EVEX lane shuffle owns its dword load"),
        };
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
        }
        self.emit_jit_mem_op(
            block.ops[index].guest_pc,
            true,
            None,
            Some(16),
            None,
            None,
            None,
            address,
            memory_width,
            SignExtend::Zero,
            16,
        )?;
        self.code.emit_bytes(stack_instruction.as_slice());
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        Ok(())
    }

    /// Fuse one exact EVEX VPSHUFD/VPSHUFHW/VPSHUFLW memory decomposition.
    ///
    /// Type E4NF/E4NF.nb requires one complete 16/32/64-byte vector or 4-byte
    /// broadcast helper access before any destination update, including when
    /// every writemask lane is inactive. Full tuples replay from an otherwise
    /// unused low vector register; dword broadcasts replay from `[rsp]{1toN}`.
    pub(crate) fn try_lower_jit_evex_lane_shuffle_memory_source(
        &mut self,
        block: &SmirBlock,
        index: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(sequence) = crate::admission::x86_jit_evex_lane_shuffle_memory_sequence(
            block,
            index,
            true,
            &self.x86_instruction_bytes,
            virtual_definitions,
            virtual_uses,
        ) else {
            return Ok(None);
        };
        if self.avx_ymm16_vector_state {
            return Err(LowerError::InvalidOperand {
                op: "EVEX packed lane-shuffle memory source".to_string(),
                operand: "AVX-only vector bridge cannot carry AVX-512 state".to_string(),
            });
        }

        match sequence.encoding.replay {
            X86EvexLaneShuffleMemoryReplay::Vector {
                scratch,
                register_instruction,
            } => {
                let address = match &block.ops[index + sequence.address_offset].kind {
                    OpKind::VLoad { addr, .. } => addr,
                    _ => unreachable!("validated EVEX lane shuffle sequence starts with VLoad"),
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
                let scratch_reg =
                    Self::evex_lane_shuffle_phys_reg(scratch, sequence.encoding.width);
                self.code.emit_u8(0x50); // push guest RAX
                self.emit_load_state_ptr_rax();
                self.emit_jit_vector_scratch_load(scratch_reg, sequence.encoding.width);
                self.code.emit_bytes(register_instruction.as_slice());
                self.emit_jit_vector_scratch_restore(scratch);
                self.code.emit_u8(0x58); // pop guest RAX
            }
            X86EvexLaneShuffleMemoryReplay::Broadcast {
                memory_width,
                stack_instruction,
            } => self.emit_evex_lane_shuffle_broadcast_replay(
                block,
                index,
                sequence,
                memory_width,
                stack_instruction,
            )?,
        }

        Ok(Some(sequence.consumed))
    }
}
