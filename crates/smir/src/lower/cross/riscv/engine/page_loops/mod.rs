//! Loops whose accesses use address translations from before an iteration.
//!
//! [`crate::optimize::page_loops`] adds the second copy of such a loop. This
//! module selects the loops of a region, and [`code`] contains the blocks between
//! the copies. A jump to `step` or `wait` contains the few instructions of the
//! block. The fast copy looks for requests to the hart only on its way to the
//! guard.
//!
//! A translation stays valid until the native code ends or calls the runtime
//! for an operation that can change it. A loop with such an operation has one
//! copy only.

mod code;

use std::ops::Deref;

use super::analysis::Graph;
use super::host_calls::ends_with_host_call;
use crate::ir::SmirFunction;
use crate::ir::ops::OpKind;
use crate::ir::types::{BlockId, MemWidth};
use crate::lower::cross::riscv::lowerer::RegionOptions;
use crate::optimize::page_loops as shared;
use crate::optimize::page_loops::{PageLoopRules, Role};

/// Most translations that the fast copy of a loop keeps.
pub(super) const MAX_STREAMS: usize = 4;

/// A region with a second copy of some loops.
pub(super) struct PageLoops {
    shared: shared::PageLoops,
    /// The options of the region for the blocks of both copies.
    pub options: RegionOptions,
}

impl Deref for PageLoops {
    type Target = shared::PageLoops;

    fn deref(&self) -> &Self::Target {
        &self.shared
    }
}

/// Whether translations stay valid across `kind` and all of its accesses are
/// ordinary ones.
fn keeps_translations(kind: &OpKind) -> bool {
    match kind {
        OpKind::Load { .. }
        | OpKind::RvFp { .. }
        | OpKind::RvIntCrypto { .. }
        | OpKind::DivU { .. }
        | OpKind::DivS { .. }
        | OpKind::Fence { .. }
        | OpKind::SpinHint => true,
        // CBO.ZERO writes the block that contains the address.
        OpKind::Store { width, .. } => *width != MemWidth::B64,
        OpKind::RvVector { .. } => false,
        _ => !(kind.reads_memory() || kind.writes_memory() || kind.has_side_effects()),
    }
}

impl PageLoops {
    /// The region with a second copy of its suitable loops, or `None` when it
    /// has none.
    pub fn new(func: &SmirFunction, options: &RegionOptions) -> Option<Self> {
        if !options.fast_tlb {
            return None;
        }
        let graph = Graph::new(func);
        let position = |id| func.blocks.iter().position(|block| block.id == id);
        let rules = PageLoopRules {
            streams: MAX_STREAMS,
            blocks: 16,
            operations: 192,
            added_operations: 768,
            span: 512,
            fixed_span: 4096,
            step: 256,
            enters_slowly: false,
            checks_alignment: false,
            first_id: 0,
            is_suitable: &|block| {
                !options.exits.callouts.contains_key(&block.id)
                    && !ends_with_host_call(block, func, options)
                    && block.ops.iter().all(|op| keeps_translations(&op.kind))
            },
            can_use: &|_, _| true,
            weight: &|id| position(id).map_or(1, |index| graph.weight[index]),
        };
        let shared = shared::PageLoops::new(func, &rules)?;
        let mut options = options.clone();
        shared.copy_values(&mut options.block_insn_counts);
        shared.copy_values(&mut options.return_pcs);
        shared.copy_values(&mut options.exits.observed_jumps);
        options.backedges = shared.map_edges(&options.backedges);
        Some(Self { shared, options })
    }

    /// Whether `block` translates the addresses of a loop.
    pub fn is_guard(&self, block: BlockId) -> bool {
        matches!(self.role(block), Some(Role::Guard(_)))
    }
}

#[cfg(test)]
mod tests;
