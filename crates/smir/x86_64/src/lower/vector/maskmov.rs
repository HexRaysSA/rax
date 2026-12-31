//! Lowering of the lifted MASKMOVDQU and VMASKMOVDQU sequences.

use std::collections::HashMap;

use super::X86_64Lowerer;
use crate::LowerError;
use rax_smir::ir::SmirBlock;
use rax_smir::ir::types::VReg;

impl X86_64Lowerer {
    /// Lower the sixteen conditional byte stores from `idx` onwards as one
    /// operation. Returns their number of operations.
    pub(crate) fn try_lower_jit_maskmovdqu(
        &mut self,
        block: &SmirBlock,
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(stores) = crate::admission::x86_jit_maskmovdqu_sequence(
            block,
            idx,
            true,
            virtual_definitions,
            virtual_uses,
        ) else {
            return Ok(None);
        };
        let consumed = stores.consumed;
        self.emit_masked_bytes(block.ops[idx].guest_pc, stores)?;
        Ok(Some(consumed))
    }
}
