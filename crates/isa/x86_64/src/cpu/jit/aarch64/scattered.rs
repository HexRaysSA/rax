//! Accesses that change their page most of the time, see
//! [`page_changes`](rax_smir::runtime::page_changes).

use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::runtime::page_changes::{CHANGES_PER_REPORT, ChangeCosts};

use super::super::JitRegion;
use crate::cpu::X86_64Vcpu;

/// An access that is executed once in 8 instructions changes its page in one of 64 cases
/// with this number of instructions. Most instructions of a program for this guest
/// access memory, so a few accesses with many mistakes have a small share of them.
pub(super) const CHANGE_COSTS: ChangeCosts = ChangeCosts {
    insns_per_change: 512,
    changes_per_compiled_insn: 4096,
};

impl X86_64Vcpu {
    /// Look at the changes that native code has counted in `registers`.
    #[inline]
    pub(super) fn jit_look_at_page_changes(&mut self, registers: &mut Aarch64GuestRegs) {
        // Native code goes on counting after its report.
        let changes = CHANGES_PER_REPORT.wrapping_sub(registers.page_changes_left);
        if changes >= CHANGES_PER_REPORT {
            self.jit_take_page_report(registers, changes);
        }
    }

    /// Let regions that are compiled from now on treat the accesses at `code` as
    /// scattered.
    #[cfg(test)]
    pub(in crate::cpu) fn jit_scatter_accesses(&mut self, code: std::ops::Range<u64>) {
        self.jit_host.scattered.add(code.collect());
    }

    #[cold]
    fn jit_take_page_report(&mut self, registers: &mut Aarch64GuestRegs, changes: u64) {
        registers.page_changes_left = CHANGES_PER_REPORT;
        let access = registers.page_change_pc;
        if let Some(stats) = &mut self.jit_host.stats {
            stats.count_page_changes(changes);
        }
        let regions = self.jit_cache.values().flatten();
        let compared = regions.map(|region| &region.compared_pages);
        let scattered = &mut self.jit_host.scattered;
        if !scattered.report(access, changes, self.insn_count, compared) {
            return;
        }

        // The next arrivals compile these regions again.
        let compares = |region: &JitRegion| region.compared_pages.has(access);
        self.jit_translations.forget(compares);
        let mut regions = std::mem::take(&mut self.jit_cache);
        regions.retain(|_, region| region.as_ref().is_none_or(|region| !compares(region)));
        self.jit_cache = regions;
        self.jit_host.invalidate_code();
    }
}
