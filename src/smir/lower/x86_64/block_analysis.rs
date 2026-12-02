//! Block-local facts shared by x86 native admission and emission.

use std::collections::HashMap;

use crate::smir::ir::types::{BlockId, GuestAddr, VReg};
use crate::smir::ir::{
    SmirBlock, X86InstructionBytes, X86NativeReplaySpan, x86_native_replay_spans,
};

pub(crate) type X86BlockAnalyses = crate::smir::FastHashMap<BlockId, X86BlockAnalysis>;

pub(crate) struct X86BlockAnalysis {
    pub(crate) replay_spans: HashMap<usize, X86NativeReplaySpan>,
    pub(crate) virtual_definitions: HashMap<VReg, usize>,
    pub(crate) virtual_uses: HashMap<VReg, usize>,
}

impl X86BlockAnalysis {
    pub(crate) fn new(
        block: &SmirBlock,
        instruction_bytes: &HashMap<(BlockId, GuestAddr), X86InstructionBytes>,
    ) -> Self {
        let mut virtual_definitions = HashMap::new();
        let mut virtual_uses = HashMap::new();
        for op in &block.ops {
            for reg in op.kind.dests() {
                if matches!(reg, VReg::Virtual(_)) {
                    *virtual_definitions.entry(reg).or_insert(0) += 1;
                }
            }
            for reg in op.kind.source_vregs() {
                if matches!(reg, VReg::Virtual(_)) {
                    *virtual_uses.entry(reg).or_insert(0) += 1;
                }
            }
        }
        Self {
            replay_spans: x86_native_replay_spans(block, instruction_bytes),
            virtual_definitions,
            virtual_uses,
        }
    }
}
