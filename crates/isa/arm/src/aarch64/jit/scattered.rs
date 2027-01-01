//! Finds the memory accesses that change their page most of the time, see
//! [`page_changes`].
//!
//! On AArch64 hosts, a scattered load that decides a branch expects the distance
//! between guest and host addresses that the last such load through its base
//! register had.
//!
//! The CPUs that share native code also share what is known about its accesses.
//!
//! [`page_changes`]: rax_smir::runtime::page_changes

use super::compile::RegionCode;
use super::*;
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::runtime::page_changes::ChangeCosts;
pub(super) use rax_smir::runtime::page_changes::{CHANGES_PER_REPORT, PageChanges};

const CHANGE_COSTS: ChangeCosts = ChangeCosts {
    // An access that is executed once in 8 instructions changes its page in one of 8
    // cases with this number on AArch64 hosts, and the comparison is right too seldom
    // to be worth its mistakes. A lookup in the whole TLB costs more on x86-64 hosts:
    // a mix of small copies loses 2 % with it, and the search in a tree, which changes
    // the page in fewer than 28 instructions, gains 15 %.
    insns_per_change: if cfg!(target_arch = "aarch64") {
        64
    } else {
        28
    },
    // With 1024, a product of matrices gives up the columns after a few of them and
    // takes 15 % more cycles.
    changes_per_compiled_insn: 4096,
};

/// Without followers, the search in a tree on an x86-64 host keeps one access that changes
/// its page each time, and takes 15 % more cycles. With this number from the beginning,
/// the small copies take 7 % more.
const INSNS_PER_FURTHER_CHANGE: u64 = if cfg!(target_arch = "aarch64") {
    512
} else {
    256
};

pub(super) fn no_page_changes() -> PageChanges {
    PageChanges::new(CHANGE_COSTS).with_followers(INSNS_PER_FURTHER_CHANGE)
}

impl AArch64Cpu {
    /// Look at the changes that native code has counted in `registers`.
    #[inline]
    pub(super) fn jit_look_at_page_changes(&mut self, registers: &mut Aarch64GuestRegs) {
        // Native code goes on counting after its report.
        let changes = CHANGES_PER_REPORT.wrapping_sub(registers.page_changes_left);
        if changes >= CHANGES_PER_REPORT {
            self.jit_take_page_report(registers, changes);
        }
    }

    #[cold]
    fn jit_take_page_report(&mut self, registers: &mut Aarch64GuestRegs, changes: u64) {
        registers.page_changes_left = CHANGES_PER_REPORT;
        let access = registers.page_change_pc;
        self.jit_count(|stats| stats.count_page_changes(access, changes));
        let period = &mut self.jit.page_changes;
        if !period.add(access, changes, self.insn_count) {
            return;
        }

        let compares = |region: &RegionCode| region.compares_page_of(access);
        let regions = self.jit.multi_cache.values();
        let regions: Vec<_> = regions.filter(|region| compares(region)).collect();
        let counts = regions.iter().map(|region| region.instruction_count());
        let insns = counts.sum();
        let is_there = |access| regions.iter().any(|region| region.compares_page_of(access));
        if regions.is_empty() || !period.outweigh(is_there, insns) {
            return;
        }
        let scattered = period.take_scattered(is_there);
        self.jit.translations.add_scattered(&scattered);

        // Native code may still execute these regions until it returns. The next
        // arrival compiles them again, and also the code where execution
        // continues.
        let arrivals = &mut self.jit.arrivals;
        self.jit.multi_cache.retain(|&(head, _), region| {
            let is_stale = compares(region);
            if is_stale {
                arrivals.expect(head);
            }
            !is_stale
        });
        arrivals.expect(registers.pc);
        self.jit.unlink_regions();
    }
}
