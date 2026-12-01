//! Helper-backed native lowering for legacy and APX `MOVDIR64B`.
//!
//! Lowers `[X86CheckAlignment(64), VLoad(V512, tmp), VStore(V512, tmp)]` using
//! the existing 64-byte alignment guard plus `vec_load_fn`/`vec_store_fn`
//! staged through non-architectural `GuestRegs.vector_scratch` (index 32) —
//! requiring zero AVX-512 host instructions and never materializing `tmp`.

use std::collections::HashMap;

use super::X86_64Lowerer;
use crate::smir::ir::SmirBlock;
use crate::smir::ir::types::VReg;
use crate::smir::lower::{LowerError, X86_JIT_VECTOR_SCRATCH_INDEX};

impl X86_64Lowerer {
    pub(crate) fn try_lower_jit_movdir64b(
        &mut self,
        block: &SmirBlock,
        index: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(seq) = crate::smir::lower::runtime::x86_jit_movdir64b_sequence(
            block,
            index,
            true,
            virtual_definitions,
            virtual_uses,
        ) else {
            return Ok(None);
        };
        // 1. Check 64-byte destination alignment first (deopts on misalignment
        //    before reading source memory, matching Intel SDM & direct movdir.rs).
        self.lower_op(&block.ops[index])?;
        // 2. Read 64 bytes from `src_addr` into `GuestRegs.vector_scratch`.
        self.emit_jit_vector_mem_helper(
            seq.guest_pc,
            true,
            X86_JIT_VECTOR_SCRATCH_INDEX as u8,
            seq.src_addr,
            64,
            false,
            self.preserve_vector_mem_helpers,
        )?;
        // 3. Write 64 bytes from `GuestRegs.vector_scratch` to `dst_addr`.
        self.emit_jit_vector_mem_helper(
            seq.guest_pc,
            false,
            X86_JIT_VECTOR_SCRATCH_INDEX as u8,
            seq.dst_addr,
            64,
            false,
            self.preserve_vector_mem_helpers,
        )?;
        Ok(Some(seq.consumed))
    }
}
