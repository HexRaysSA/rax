//! Execution class of every source instruction of a compiled region.

#[cfg(target_arch = "x86_64")]
use rax_smir::ir::SmirFunction;
use rax_smir::ir::types::BlockId;
#[cfg(target_arch = "x86_64")]
use rax_smir_x86_64::lower::X86FallbackBlock;
#[cfg(target_arch = "x86_64")]
use std::collections::HashSet;
use std::collections::{BTreeMap, HashMap};

/// How native execution handles one guest instruction, best class last.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in super::super) enum InsnClass {
    /// The region ends before the instruction, and the run loop interprets it.
    Exit,
    /// The interpreter fetches, decodes and runs the instruction, and the region
    /// continues.
    Callout,
    /// The hot path calls a function of the runtime for the instruction, with its
    /// operands or, for some vector instructions, with its encoding.
    Helper,
    /// Emitted host code. A cold memory path may still call a helper.
    Native,
}

/// Classes by guest PC. An instruction whose guard block returns to the
/// interpreter at the same PC keeps the class of its executing block.
#[derive(Clone, Debug, Default)]
pub(in super::super) struct RegionProfile {
    classes: BTreeMap<u64, InsnClass>,
    blocks: HashMap<BlockId, u64>,
    refusals: BTreeMap<u64, String>,
    /// Instructions that `region_end` executes behind the region.
    #[cfg(target_arch = "x86_64")]
    pub(super) region_ends: HashSet<u64>,
}

impl RegionProfile {
    /// Profile of a lowerer that reports the class of every instruction.
    #[cfg(target_arch = "aarch64")]
    pub(super) fn from_classes(
        classes: impl IntoIterator<Item = (u64, InsnClass)>,
        refusals: impl IntoIterator<Item = (u64, String)>,
    ) -> Self {
        Self {
            classes: classes.into_iter().collect(),
            refusals: refusals.into_iter().collect(),
            ..Self::default()
        }
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) fn new(
        func: &SmirFunction,
        exits: &HashMap<BlockId, u64>,
        fallbacks: &HashMap<BlockId, X86FallbackBlock>,
        region_ends: HashSet<u64>,
        refusals: Vec<(u64, String)>,
    ) -> Self {
        let mut profile = Self {
            refusals: refusals.into_iter().collect(),
            region_ends,
            ..Self::default()
        };
        for block in &func.blocks {
            let class = if exits.contains_key(&block.id) {
                if profile.region_ends.contains(&block.guest_pc) {
                    InsnClass::Helper
                } else {
                    InsnClass::Exit
                }
            } else if let Some(fallback) = fallbacks.get(&block.id) {
                if fallback.decoded != 0 {
                    InsnClass::Helper
                } else {
                    InsnClass::Callout
                }
            } else {
                profile.blocks.insert(block.id, block.guest_pc);
                InsnClass::Native
            };
            let entry = profile.classes.entry(block.guest_pc).or_insert(class);
            *entry = (*entry).max(class);
        }
        profile
    }

    /// Demote the instructions whose lowered block calls a runtime helper.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn with_helpers(mut self, helpers: &HashSet<BlockId>) -> Self {
        for block in helpers {
            if let Some(pc) = self.blocks.get(block)
                && let Some(class) = self.classes.get_mut(pc)
                && *class == InsnClass::Native
            {
                *class = InsnClass::Helper;
            }
        }
        self
    }

    pub(in super::super) fn class_at(&self, pc: u64) -> Option<InsnClass> {
        self.classes.get(&pc).copied()
    }

    /// Gate that kept the instruction from running natively.
    pub(in super::super) fn refusal_at(&self, pc: u64) -> Option<&str> {
        self.refusals.get(&pc).map(String::as_str)
    }
}
