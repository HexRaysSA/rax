//! Finds the memory accesses that change their page most of the time.
//!
//! Native code compares the address of an access with the page that the same base
//! register accessed last, see [`crate::abi::recent_pages`]. That is faster than a
//! lookup in the whole TLB, unless nearly every access goes to another page, as in
//! a hash table. Native code therefore counts the changes of a page and reports the
//! PC of every [`CHANGES_PER_REPORT`]th.
//!
//! If there are so many changes that they slow down the program, the accesses with
//! a noticeable share of them are scattered. The regions that contain one are
//! compiled again as soon as its changes have cost about as much time as that
//! takes. They then look it up in the whole TLB at once.
//!
//! Only the speed of the code depends on it, never what the code does.

use std::sync::Arc;

use crate::hash::{FastHashMap, FastHashSet};

/// Changes of a page between two reports. This is a prime number, so that the
/// accesses of a loop take turns.
pub const CHANGES_PER_REPORT: u64 = 65_521;
/// A scattered access has at least one in this many changes. Code that walks
/// through objects has a dozen accesses that change their page together.
const CHANGES_PER_OWN_CHANGE: u64 = 32;
/// Changes after which the counts start over, because the program may do
/// something else by now.
const CHANGES_PER_PERIOD: u64 = 1 << 24;

/// Scattered accesses after which a CPU starts again to look for them. Only a computer
/// that runs many programs has as many.
const CAPACITY: usize = 4096;

/// The reports for one access.
#[derive(Clone, Copy, Default)]
struct Reported {
    reports: u32,
    /// All changes since the reports before.
    changes: u64,
}

impl Reported {
    /// Whether the access has its `share` of `all` changes. A single report may have met
    /// any access.
    fn is_scattered(&self, all: u64, share: Share) -> bool {
        let needed = match share {
            Share::Noticeable => all / CHANGES_PER_OWN_CHANGE,
            Share::Any => 0,
        };
        self.reports > 1 && self.changes >= needed
    }
}

/// What part of all changes a scattered access has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Share {
    /// At least one in [`CHANGES_PER_OWN_CHANGE`].
    Noticeable,
    Any,
}

/// What the changes cost a program. The values depend on the guest and on what a lookup
/// in the whole TLB costs on the host, so measure them with programs that walk through
/// many pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChangeCosts {
    /// Changes slow down a program if fewer instructions than this retire for each.
    pub insns_per_change: u64,
    /// Changes that cost as much time as it takes to compile one instruction. A low
    /// value also gives up accesses that change their page for a short time only.
    pub changes_per_compiled_insn: u64,
}

/// What native code has reported in the current period.
pub struct PageChanges {
    costs: ChangeCosts,
    share: Share,
    /// Instruction count of the CPU at the start.
    start: u64,
    changes: u64,
    accesses: FastHashMap<u64, Reported>,
    /// Some accesses were scattered, in this period or before.
    has_scattered: bool,
    /// Takes the place of [`ChangeCosts::insns_per_change`] then.
    insns_per_further_change: u64,
}

impl PageChanges {
    pub fn new(costs: ChangeCosts) -> Self {
        Self::with_share(costs, Share::Noticeable)
    }

    fn with_share(costs: ChangeCosts, share: Share) -> Self {
        Self {
            costs,
            share,
            start: 0,
            changes: 0,
            accesses: FastHashMap::default(),
            has_scattered: false,
            insns_per_further_change: costs.insns_per_change,
        }
    }

    /// As soon as some accesses are scattered, let the others follow if fewer
    /// instructions than this retire for each change. A scattered access does not record
    /// its page, so another one through the same base register, which had that page
    /// before, then has to look for it itself at nearly every execution.
    pub fn with_followers(self, insns_per_further_change: u64) -> Self {
        Self {
            insns_per_further_change,
            ..self
        }
    }

    /// Add the report of `access` after `changes` when the CPU has executed
    /// `insn_count` instructions. Returns whether the access is scattered and has been
    /// reported twice as often as the last time. The caller then has to look at its
    /// regions with [`Self::outweigh`].
    pub fn add(&mut self, access: u64, changes: u64, insn_count: u64) -> bool {
        self.changes += changes;
        let insns = insn_count.wrapping_sub(self.start);
        let insns_per_change = if self.has_scattered {
            self.insns_per_further_change
        } else {
            self.costs.insns_per_change
        };
        let are_rare = insns / insns_per_change >= self.changes;
        if are_rare || self.changes > CHANGES_PER_PERIOD {
            *self = Self {
                start: insn_count,
                has_scattered: self.has_scattered,
                insns_per_further_change: self.insns_per_further_change,
                ..Self::with_share(self.costs, self.share)
            };
            return false;
        }
        let reported = self.accesses.entry(access).or_default();
        reported.reports += 1;
        reported.changes += changes;
        reported.reports.is_power_of_two() && reported.is_scattered(self.changes, self.share)
    }

    /// Whether the changes of the accesses for which `compares` holds have cost more
    /// than to compile their regions with `insns` instructions again. All of the
    /// accesses count, because the regions get rid of them together.
    pub fn outweigh(&self, compares: impl Fn(u64) -> bool, insns: u64) -> bool {
        let accesses = self.accesses.iter();
        let changes: u64 = accesses
            .filter(|&(&access, _)| compares(access))
            .map(|(_, reported)| reported.changes)
            .sum();
        changes / self.costs.changes_per_compiled_insn >= insns
    }

    /// Remove the scattered accesses for which `compares` holds. The next code for their
    /// regions does not report them.
    pub fn take_scattered(&mut self, compares: impl Fn(u64) -> bool) -> FastHashSet<u64> {
        let all = self.changes;
        let share = self.share;
        let mut scattered = FastHashSet::default();
        self.accesses.retain(|&access, reported| {
            // The code is compiled anyway, so a single report is enough for `Share::Any`.
            let is_known = share == Share::Any || reported.is_scattered(all, share);
            let is_scattered = is_known && compares(access);
            if is_scattered {
                scattered.insert(access);
                self.changes -= reported.changes;
            }
            !is_scattered
        });
        self.has_scattered |= !scattered.is_empty();
        scattered
    }
}

/// The accesses of a region that look at a recent page.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ComparedPages {
    /// Sorted guest PCs.
    accesses: Vec<u64>,
    /// Instructions of the region.
    insns: u64,
}

impl ComparedPages {
    /// The accesses at the PCs `accesses`, in ascending order, of a region with `insns`
    /// instructions.
    pub fn new(accesses: Vec<u64>, insns: u64) -> Self {
        debug_assert!(accesses.is_sorted());
        Self { accesses, insns }
    }

    pub fn has(&self, access: u64) -> bool {
        self.accesses.binary_search(&access).is_ok()
    }

    /// Whether one of the accesses is in `scattered`.
    pub fn has_any(&self, scattered: &FastHashSet<u64>) -> bool {
        self.accesses.iter().any(|pc| scattered.contains(pc))
    }
}

/// What a CPU knows about the pages of its accesses.
pub struct ScatteredAccesses {
    changes: PageChanges,
    /// Guest PCs of the accesses that new regions look up in the whole TLB.
    known: Arc<FastHashSet<u64>>,
}

impl ScatteredAccesses {
    pub fn new(costs: ChangeCosts) -> Self {
        Self::with_share(costs, Share::Noticeable)
    }

    /// For programs in which dozens of accesses change their page together, so that none
    /// of them ever has a noticeable share. Any share is enough, and regions that are
    /// compiled again also give up the accesses with a single report.
    pub fn of_large_groups(costs: ChangeCosts) -> Self {
        Self::with_share(costs, Share::Any)
    }

    fn with_share(costs: ChangeCosts, share: Share) -> Self {
        Self {
            changes: PageChanges::with_share(costs, share),
            known: Arc::default(),
        }
    }

    /// Guest PCs of the accesses for the next region.
    pub fn known(&self) -> Arc<FastHashSet<u64>> {
        Arc::clone(&self.known)
    }

    /// Let new regions look up these accesses in the whole TLB as well.
    pub fn add(&mut self, accesses: FastHashSet<u64>) {
        if accesses.is_empty() {
            return;
        }
        let known = Arc::make_mut(&mut self.known);
        if known.len() + accesses.len() > CAPACITY {
            known.clear();
        }
        known.extend(accesses);
    }

    /// Take the report of `access` after `changes` when the CPU has executed
    /// `insn_count` instructions. Returns whether the `regions` that compare its page
    /// have to be compiled again.
    pub fn report<'a>(
        &mut self,
        access: u64,
        changes: u64,
        insn_count: u64,
        regions: impl Iterator<Item = &'a ComparedPages>,
    ) -> bool {
        if !self.changes.add(access, changes, insn_count) {
            return false;
        }
        let regions: Vec<_> = regions.filter(|region| region.has(access)).collect();
        let insns = regions.iter().map(|region| region.insns).sum();
        let is_there = |access| regions.iter().any(|region| region.has(access));
        if regions.is_empty() || !self.changes.outweigh(is_there, insns) {
            return false;
        }
        let scattered = self.changes.take_scattered(is_there);
        self.add(scattered);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REPORT: u64 = CHANGES_PER_REPORT;
    const INSNS_PER_CHANGE: u64 = 64;
    const COSTS: ChangeCosts = ChangeCosts {
        insns_per_change: INSNS_PER_CHANGE,
        changes_per_compiled_insn: 1024,
    };

    fn period() -> PageChanges {
        PageChanges::new(COSTS)
    }

    #[test]
    fn an_access_is_scattered_after_the_second_report() {
        let mut period = period();
        assert!(!period.add(0x1000, REPORT, 10 * REPORT));
        assert!(!period.add(0x1004, REPORT, 20 * REPORT));
        assert!(period.add(0x1000, REPORT, 30 * REPORT));
        // It costs less to look at it again after twice as many.
        assert!(!period.add(0x1000, REPORT, 40 * REPORT));
        assert!(period.add(0x1000, REPORT, 50 * REPORT));

        assert!(period.take_scattered(|pc| pc > 0x1000).is_empty());
        assert_eq!(
            period.take_scattered(|_| true),
            [0x1000].into_iter().collect()
        );
        assert!(period.take_scattered(|_| true).is_empty());
        assert_eq!(period.changes, REPORT, "that of the other access");
    }

    #[test]
    fn rare_changes_do_not_count() {
        let mut period = period();
        let step = INSNS_PER_CHANGE * REPORT;
        for report in 1..10 {
            assert!(!period.add(0x1000, REPORT, report * step));
        }
        // They are frequent from now on, and what was before is irrelevant.
        assert!(!period.add(0x1000, REPORT, 9 * step + 1));
        assert!(period.add(0x1000, REPORT, 9 * step + 2));

        // The access at 0x1000 has a small share of frequent changes.
        let mut period = PageChanges::new(COSTS);
        let step = INSNS_PER_CHANGE * REPORT / 8;
        for report in 1..=128 {
            let access = if report % 64 == 0 { 0x1000 } else { 0x2000 };
            let found = period.add(access, REPORT, report * step);
            assert!(access == 0x2000 || !found, "report {report}");
        }
        assert_eq!(
            period.take_scattered(|_| true),
            [0x2000].into_iter().collect()
        );
    }

    /// The changes of an access that remains can be too rare on their own.
    #[test]
    fn accesses_follow_a_scattered_one() {
        let step = INSNS_PER_CHANGE * REPORT;
        let without_followers = PageChanges::new(COSTS);
        let with_followers = || PageChanges::new(COSTS).with_followers(8 * INSNS_PER_CHANGE);
        let scatter = |period: &mut PageChanges| {
            assert!(!period.add(0x1000, REPORT, 1));
            assert!(period.add(0x1000, REPORT, 2));
            assert_eq!(period.take_scattered(|_| true).len(), 1);
        };
        for (mut period, has_scattered, follows) in [
            (without_followers, true, false),
            (with_followers(), false, false),
            (with_followers(), true, true),
        ] {
            if has_scattered {
                scatter(&mut period);
            }
            assert!(!period.add(0x1004, REPORT, 4 * step));
            assert_eq!(period.add(0x1004, REPORT, 8 * step), follows);
        }
        // They still do in the next period.
        let mut period = with_followers();
        scatter(&mut period);
        assert!(!period.add(0x1004, REPORT, 8 * step));
        assert!(period.accesses.is_empty(), "a new period");
        assert!(!period.add(0x1004, REPORT, 12 * step));
        assert!(period.add(0x1004, REPORT, 16 * step));
    }

    /// None of the accesses changes its page often enough to slow down the program,
    /// but all of them together do.
    #[test]
    fn several_accesses_can_cause_the_changes() {
        let mut period = period();
        let step = INSNS_PER_CHANGE * REPORT - 1;
        let accesses = [0x1000, 0x2000, 0x3000, 0x4000];
        for (report, access) in (1..).zip(accesses.repeat(2)) {
            let found = period.add(access, REPORT, report * step);
            assert_eq!(found, report > 4, "report {report}");
        }
        let scattered = period.take_scattered(|_| true);
        assert_eq!(scattered, accesses.into_iter().collect());
    }

    #[test]
    fn a_period_ends() {
        let mut period = period();
        let reports = CHANGES_PER_PERIOD / REPORT;
        for report in 0..reports {
            period.add(0x1000, REPORT, report);
        }
        assert!(!period.accesses.is_empty());
        assert!(!period.add(0x1000, REPORT, reports));
        assert!(period.accesses.is_empty());
    }

    #[test]
    fn regions_are_compiled_again_when_their_changes_have_cost_as_much() {
        const INSNS: u64 = 100;
        let needed = INSNS * COSTS.changes_per_compiled_insn;
        let mut period = period();
        period.add(0x1000, needed / 2, 0);
        period.add(0x3000, needed, 0);
        let is_in_region = |access| access < 0x3000;
        assert!(!period.outweigh(is_in_region, INSNS));
        period.add(0x2000, needed / 2 - 1, 0);
        assert!(!period.outweigh(is_in_region, INSNS));
        period.add(0x2000, 1, 0);
        assert!(period.outweigh(is_in_region, INSNS));
    }

    #[test]
    fn a_report_is_for_the_regions_with_the_access() {
        let regions = [
            ComparedPages::new(vec![0x1000, 0x1008], 10),
            ComparedPages::new(vec![0x1008, 0x3000], 10),
            ComparedPages::new(vec![0x2000], 10),
        ];
        let mut scattered = ScatteredAccesses::new(COSTS);
        let mut report = |access| scattered.report(access, REPORT, 1, regions.iter());
        // Of the three accesses, only the last one is in no region with the first.
        assert_eq!([0x1000, 0x1008, 0x2000].map(&mut report), [false; 3]);
        assert_eq!([0x3000, 0x2000].map(&mut report), [false, true]);
        assert_eq!(*scattered.known(), [0x2000].into_iter().collect());
        let mut report = |access| scattered.report(access, REPORT, 1, regions.iter());
        assert_eq!(
            [0x1000, 0x4000, 0x4000].map(&mut report),
            [true, false, false]
        );
        assert!([0x1000, 0x2000].map(|access| scattered.known().contains(&access)) == [true; 2]);
        assert!(regions[0].has_any(&scattered.known()));
        assert!(!regions[1].has_any(&scattered.known()));
    }

    #[test]
    fn accesses_of_a_large_group_do_not_need_a_noticeable_share() {
        let group: Vec<u64> = (0..2 * CHANGES_PER_OWN_CHANGE)
            .map(|n| 0x1000 + 4 * n)
            .collect();
        let region = ComparedPages::new(group.clone(), 1);
        let [mut others, mut large] = [
            ScatteredAccesses::new(COSTS),
            ScatteredAccesses::of_large_groups(COSTS),
        ];
        let reports = group.iter().chain(&group);
        for (index, &access) in reports.clone().enumerate() {
            let mut report = |scattered: &mut ScatteredAccesses| {
                scattered.report(access, REPORT, 1, [&region].into_iter())
            };
            assert!(!report(&mut others), "report {index}");
            // All accesses have one report now, and this is the second one of the first.
            assert_eq!(report(&mut large), index == group.len(), "report {index}");
            if index == group.len() {
                break;
            }
        }
        assert!(others.known().is_empty());
        assert_eq!(*large.known(), group.into_iter().collect());
    }

    #[test]
    fn a_cpu_with_too_many_scattered_accesses_starts_again() {
        let mut scattered = ScatteredAccesses::new(COSTS);
        scattered.add((0..CAPACITY as u64).collect());
        assert_eq!(scattered.known().len(), CAPACITY);
        scattered.add([3].into_iter().collect());
        assert_eq!(*scattered.known(), [3].into_iter().collect());
    }
}
