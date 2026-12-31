//! Finds the memory accesses that change their page most of the time.
//!
//! Native code compares the address of an access with the page that the same
//! base register accessed last, see [`rax_smir::abi::aarch64::recent_pages`].
//! That is faster than a lookup in the whole TLB, unless nearly every access goes
//! to another page, as in a hash table. Native code therefore counts the changes
//! of a page and reports the PC of every [`CHANGES_PER_REPORT`]th.
//!
//! If there are so many changes that they slow down the program, the accesses with
//! a noticeable share of them are scattered. The regions that contain one are
//! compiled again as soon as its changes have cost about as much time as that
//! takes. They then look it up in the whole TLB at once.
//!
//! On AArch64 hosts, a scattered load that decides a branch expects the distance
//! between guest and host addresses that the last such load through its base
//! register had.
//!
//! The CPUs that share native code also share what is known about its accesses.
//! Only the speed of the code depends on it, never what the code does.

use super::compile::RegionCode;
use super::*;
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::hash::{FastHashMap, FastHashSet};

/// Changes of a page between two reports. This is a prime number, so that the
/// accesses of a loop take turns.
pub(super) const CHANGES_PER_REPORT: u64 = 65_521;
/// Changes slow down a program if fewer instructions than this retire for each.
/// An access that is executed once in 8 instructions then changes its page in one
/// of 8 cases on AArch64, and the comparison is right too seldom to be worth its
/// mistakes. A lookup in the whole TLB costs more on x86-64 hosts: a mix of small
/// copies loses 2 % with it, and the search in a tree, which changes the page in
/// fewer than 28 instructions, gains 15 %.
const INSNS_PER_CHANGE: u64 = if cfg!(target_arch = "aarch64") {
    64
} else {
    28
};
/// A scattered access has at least one in this many changes. Code that walks
/// through objects has a dozen accesses that change their page together.
const CHANGES_PER_OWN_CHANGE: u64 = 32;
/// Changes that cost as much time as it takes to compile one instruction.
const CHANGES_PER_COMPILED_INSN: u64 = 4096;
/// Changes after which the counts start over, because the program may do
/// something else by now.
const CHANGES_PER_PERIOD: u64 = 1 << 24;

/// The reports for one access.
#[derive(Clone, Copy, Default)]
struct Reported {
    reports: u32,
    /// All changes since the reports before.
    changes: u64,
}

impl Reported {
    /// Whether the access has a noticeable share of `all` changes. A single report
    /// may have met any access.
    fn is_scattered(&self, all: u64) -> bool {
        self.reports > 1 && self.changes >= all / CHANGES_PER_OWN_CHANGE
    }
}

/// What native code has reported in the current period.
#[derive(Default)]
pub(crate) struct PageChanges {
    /// `AArch64Cpu::insn_count` at the start.
    start: u64,
    changes: u64,
    accesses: FastHashMap<u64, Reported>,
}

impl PageChanges {
    /// Add the report of `access` after `changes` when the CPU has executed
    /// `insn_count` instructions. Returns its changes in this period if it is
    /// scattered and has been reported twice as often as the last time.
    fn add(&mut self, access: u64, changes: u64, insn_count: u64) -> Option<u64> {
        self.changes += changes;
        let insns = insn_count.wrapping_sub(self.start);
        let are_rare = insns / INSNS_PER_CHANGE >= self.changes;
        if are_rare || self.changes > CHANGES_PER_PERIOD {
            *self = Self {
                start: insn_count,
                ..Self::default()
            };
            return None;
        }
        let reported = self.accesses.entry(access).or_default();
        reported.reports += 1;
        reported.changes += changes;
        (reported.reports.is_power_of_two() && reported.is_scattered(self.changes))
            .then_some(reported.changes)
    }

    /// The scattered accesses, if changes are frequent.
    fn scattered(&self) -> FastHashSet<u64> {
        let accesses = self.accesses.iter();
        accesses
            .filter(|(_, reported)| reported.is_scattered(self.changes))
            .map(|(&access, _)| access)
            .collect()
    }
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
        let Some(changes) = period.add(access, changes, self.insn_count) else {
            return;
        };

        let compares = |region: &RegionCode| region.compares_page_of(access);
        let regions = self.jit.multi_cache.values();
        let insns: u64 = regions
            .filter(|region| compares(region))
            .map(|region| region.instruction_count())
            .sum();
        if changes / CHANGES_PER_COMPILED_INSN < insns {
            return;
        }
        let scattered = self.jit.page_changes.scattered();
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

#[cfg(test)]
mod tests {
    use super::*;

    const REPORT: u64 = CHANGES_PER_REPORT;

    #[test]
    fn an_access_is_scattered_after_the_second_report() {
        let mut period = PageChanges::default();
        assert_eq!(period.add(0x1000, REPORT, 10 * REPORT), None);
        assert_eq!(period.add(0x1004, REPORT, 20 * REPORT), None);
        assert_eq!(period.scattered(), FastHashSet::default());
        assert_eq!(period.add(0x1000, REPORT, 30 * REPORT), Some(2 * REPORT));
        assert_eq!(period.scattered(), [0x1000].into_iter().collect());
        // It costs less to look at it again after twice as many.
        assert_eq!(period.add(0x1000, REPORT, 40 * REPORT), None);
        assert_eq!(period.add(0x1000, REPORT, 50 * REPORT), Some(4 * REPORT));
    }

    #[test]
    fn rare_changes_do_not_count() {
        let mut period = PageChanges::default();
        let step = INSNS_PER_CHANGE * REPORT;
        for report in 1..10 {
            assert_eq!(period.add(0x1000, REPORT, report * step), None);
        }
        // They are frequent from now on, and what was before is irrelevant.
        assert_eq!(period.add(0x1000, REPORT, 9 * step + 1), None);
        assert_eq!(period.add(0x1000, REPORT, 9 * step + 2), Some(2 * REPORT));

        // The access at 0x1000 has a small share of frequent changes.
        let mut period = PageChanges::default();
        let step = INSNS_PER_CHANGE * REPORT / 8;
        for report in 1..=128 {
            let access = if report % 64 == 0 { 0x1000 } else { 0x2000 };
            let found = period.add(access, REPORT, report * step);
            assert!(access == 0x2000 || found.is_none(), "report {report}");
        }
        assert_eq!(period.scattered(), [0x2000].into_iter().collect());
    }

    /// None of the accesses changes its page often enough to slow down the program,
    /// but all of them together do.
    #[test]
    fn several_accesses_can_cause_the_changes() {
        let mut period = PageChanges::default();
        let step = INSNS_PER_CHANGE * REPORT - 1;
        let accesses = [0x1000, 0x2000, 0x3000, 0x4000];
        for (report, access) in (1..).zip(accesses.repeat(2)) {
            let found = period.add(access, REPORT, report * step);
            assert_eq!(found.is_some(), report > 4, "report {report}");
        }
        assert_eq!(period.scattered(), accesses.into_iter().collect());
    }

    #[test]
    fn a_period_ends() {
        let mut period = PageChanges::default();
        let reports = CHANGES_PER_PERIOD / REPORT;
        for report in 0..reports {
            period.add(0x1000, REPORT, report);
        }
        assert!(!period.scattered().is_empty());
        assert_eq!(period.add(0x1000, REPORT, reports), None);
        assert!(period.scattered().is_empty());
    }
}
