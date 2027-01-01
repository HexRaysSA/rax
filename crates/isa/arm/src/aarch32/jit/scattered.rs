//! Finds the memory accesses that often leave the last page of their base register, see
//! [`page_changes`](rax_smir::runtime::page_changes).

use rax_smir::abi::aarch32::recent_pages::CHANGES_PER_REPORT;
use rax_smir::abi::aarch32::region::A32NativeState;
use rax_smir::hash::FastHashSet;
use rax_smir::runtime::page_changes::{ChangeCosts, ComparedPages, ScatteredAccesses};
use std::sync::Arc;

/// Measured with programs that walk through many pages. A lookup in the table saves
/// little compared with a wrong prediction of the comparison, so an access that leaves
/// its page once in some dozen times is better without it.
const CHANGE_COSTS: ChangeCosts = ChangeCosts {
    insns_per_change: if cfg!(target_arch = "aarch64") {
        1024
    } else {
        256
    },
    changes_per_compiled_insn: 1024,
};

/// What a CPU knows about the pages of its accesses.
pub(super) struct Scattered(ScatteredAccesses);

impl Default for Scattered {
    fn default() -> Self {
        // The C library copies and fills memory with dozens of accesses that change their
        // page equally often.
        Scattered(ScatteredAccesses::of_large_groups(CHANGE_COSTS))
    }
}

impl Scattered {
    /// The addresses of the instructions whose accesses look into the table at once.
    pub(super) fn known(&self) -> Arc<FastHashSet<u64>> {
        self.0.known()
    }

    /// Has new regions treat the accesses of the instructions at these addresses so.
    #[cfg(test)]
    pub(super) fn add(&mut self, addresses: impl IntoIterator<Item = u64>) {
        self.0.add(addresses.into_iter().collect());
    }

    /// Takes the report that native code has left in `state`, if there is one, when the
    /// CPU has run `instructions` natively. Returns the address of an instruction if the
    /// `regions` that contain its access have to be compiled again.
    pub(super) fn take_report<'a>(
        &mut self,
        state: &mut A32NativeState,
        instructions: u64,
        regions: impl Iterator<Item = &'a ComparedPages>,
    ) -> Option<u64> {
        // Native code goes on counting after its report.
        let changes = CHANGES_PER_REPORT.wrapping_sub(state.page_changes_left);
        if changes < CHANGES_PER_REPORT {
            return None;
        }
        state.page_changes_left = CHANGES_PER_REPORT;
        let access = state.page_change_pc;
        let is_stale = self.0.report(access, changes, instructions, regions);
        is_stale.then_some(access)
    }
}
