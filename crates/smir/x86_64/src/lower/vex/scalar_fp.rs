//! Helper-backed VEX `VMOVSS`/`VMOVSD` scalar memory lowering.

use std::collections::HashMap;

use super::X86_64Lowerer;
use crate::LowerError;
use rax_smir::ir::SmirBlock;
use rax_smir::ir::X86VexScalarFpMemoryKind;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::VReg;

impl X86_64Lowerer {
    /// Fuse one exact VEX `VMOVSS` or `VMOVSD` memory decomposition.
    ///
    /// A precise MMU helper transfers exactly 4 or 8 guest bytes through the
    /// nonarchitectural vector scratch. A canonical native VEX VMOVD/VMOVQ
    /// bit transfer then moves the scalar between that trusted slot and the
    /// live architectural XMM register without changing flags or MXCSR.
    /// Loads zero every destination bit above the scalar; stores preserve the
    /// entire architectural vector file.
    pub(crate) fn try_lower_jit_vex_scalar_fp_memory_source(
        &mut self,
        block: &SmirBlock,
        index: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(sequence) = crate::admission::x86_jit_vex_scalar_fp_memory_sequence(
            block,
            index,
            true,
            &self.x86_instruction_bytes,
            virtual_definitions,
            virtual_uses,
        ) else {
            return Ok(None);
        };
        let encoding = sequence.encoding;
        let address = match encoding.kind {
            X86VexScalarFpMemoryKind::Load => match &block.ops[index].kind {
                OpKind::Load { addr, .. } => addr,
                _ => unreachable!("validated VEX scalar floating load starts with Load"),
            },
            X86VexScalarFpMemoryKind::Store => match &block.ops[index + 1].kind {
                OpKind::Store { addr, .. } => addr,
                _ => unreachable!("validated VEX scalar floating store ends with Store"),
            },
        };
        if self.try_emit_vex_scalar_move_operand(
            block,
            index,
            encoding.kind == X86VexScalarFpMemoryKind::Load,
            address,
            encoding.memory_width.bytes(),
            encoding.vector,
        )? {
            return Ok(Some(sequence.consumed));
        }
        self.emit_jit_vector_scratch_scalar_memory_transfer(
            block.ops[index].guest_pc,
            encoding.kind == X86VexScalarFpMemoryKind::Load,
            encoding.vector,
            address,
            encoding.memory_width,
        )?;
        Ok(Some(sequence.consumed))
    }
}
