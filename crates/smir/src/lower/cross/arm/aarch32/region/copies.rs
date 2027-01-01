//! Copies of extension registers in host registers.
//!
//! The extension registers are in memory. A load that follows a store there
//! waits several cycles for it. So the host also keeps copies of the registers
//! that the code uses in vector registers of its own, and reads the copies.
//! A copy can be ahead of the memory, until the runtime or other code needs the
//! register there.
//!
//! A copy lasts until the register is written or the runtime is called.
//! Where paths join, those remain that all paths have. That would leave a
//! loop without any, so [`plan`] finds the registers that a loop reads
//! before it writes them, and those that it writes. Every jump to the loop
//! provides their copies.

use super::scalar::Precision;

/// Consecutive words of the extension register file: an S, D or Q register,
/// or the list of a load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct View {
    pub first: u8,
    /// 1, 2 or 4 for a register.
    pub words: u8,
}

impl View {
    /// Whether a value of `self` contains the value of `other`.
    pub fn contains(self, other: View) -> bool {
        self.first <= other.first && other.first + other.words <= self.first + self.words
    }

    pub fn overlaps(self, other: View) -> bool {
        self.first < other.first + other.words && other.first < self.first + self.words
    }

    /// The words of the view, one bit for each.
    fn mask(self) -> u64 {
        (((1u128 << self.words) - 1) << self.first) as u64
    }

    /// The lower and the upper half of a register with several words.
    pub fn halves(self) -> Option<(View, View)> {
        let words = self.words / 2;
        let half = |first| View { first, words };
        matches!(self.words, 2 | 4).then(|| (half(self.first), half(self.first + words)))
    }

    /// The word that has a byte of the register file.
    pub fn word_at(byte: u8) -> View {
        View {
            first: byte / 4,
            words: 1,
        }
    }
}

/// The register that holds a value from the word `first` on. A
/// half-precision result clears the upper halfword of its word.
pub(super) fn view(precision: Precision, first: u8) -> View {
    View {
        first,
        words: precision.words(),
    }
}

/// A D register, or the Q register that starts with it.
pub(super) fn registers(d: u8, quad: bool) -> View {
    View {
        first: d * 2,
        words: if quad { 4 } else { 2 },
    }
}

/// What the host code of an instruction does with the register file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Access {
    Read(View),
    Write(View),
    /// Writes a part of a word, also in every copy with it.
    Update(View),
    /// Calls the runtime, after which no copy is valid.
    Runtime,
}

/// An access, and whether it depends on a condition.
#[derive(Clone, Copy, Debug)]
pub(super) struct BlockAccess {
    pub access: Access,
    pub is_conditional: bool,
}

/// A set of views: one bit for each first word, for each size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ViewSet([u64; 3]);

impl ViewSet {
    const ALL: ViewSet = ViewSet([u64::MAX; 3]);

    /// Every view that shares a word with `view`.
    fn overlapping(view: View) -> Self {
        let mut set = ViewSet::default();
        for (size, bits) in set.0.iter_mut().enumerate() {
            let words = 1u32 << size;
            let low = (u32::from(view.first) + 1).saturating_sub(words);
            let high = u32::from(view.first + view.words);
            *bits = ((1u128 << high) - (1u128 << low)) as u64;
        }
        set
    }

    fn insert(&mut self, view: View) {
        self.0[view.words.ilog2() as usize] |= 1 << view.first;
    }

    fn contains(&self, view: View) -> bool {
        self.0[view.words.ilog2() as usize] >> view.first & 1 != 0
    }

    /// Whether a view in the set shares a word with `view`.
    pub fn overlaps(&self, view: View) -> bool {
        let overlapping = Self::overlapping(view);
        self.0.iter().zip(overlapping.0).any(|(a, b)| a & b != 0)
    }

    fn union(self, other: Self) -> Self {
        self.combine(other, |a, b| a | b)
    }

    fn without(self, other: Self) -> Self {
        self.combine(other, |a, b| a & !b)
    }

    fn combine(mut self, other: Self, op: impl Fn(u64, u64) -> u64) -> Self {
        for (bits, other) in self.0.iter_mut().zip(other.0) {
            *bits = op(*bits, other);
        }
        self
    }
}

/// Numbers of the host registers for copies, each with what it holds.
pub(super) type Assignment = Vec<(usize, View)>;

/// The copies around one block.
#[derive(Clone, Debug, Default)]
pub(super) struct BlockCopies {
    /// The copies that every path provides that leads to a loop, whose first
    /// block this is. Other blocks keep what the paths have in common.
    pub entry: Option<Assignment>,
    /// The registers that later code reads before it writes them. The
    /// copies of other registers are not worth keeping.
    pub live: Option<ViewSet>,
    /// Where the loops around the block have their copies, the innermost
    /// loop first.
    pub homes: Assignment,
    /// The words that the loops around the block write, one bit for each. Their
    /// copies can be ahead of the memory where a loop starts.
    pub written: u64,
    /// The number of the block.
    pub index: usize,
    /// The number of the last block of the loop that starts with this one, if
    /// that block is in no other loop within it. Its jump here is likely.
    pub repeated_by: Option<usize>,
}

impl BlockCopies {
    /// Whether a copy of `view` can be ahead of the memory at the start of the
    /// block.
    pub fn can_be_ahead(&self, view: View) -> bool {
        self.written & view.mask() != 0
    }
}

/// The effect of a block on copies that exist before it.
struct Summary {
    /// Read before a write or a call of the runtime.
    reads: ViewSet,
    /// Invalid at the end.
    lost: ViewSet,
}

impl Summary {
    fn new(accesses: &[BlockAccess]) -> Self {
        let mut summary = Summary {
            reads: ViewSet::default(),
            lost: ViewSet::default(),
        };
        for &BlockAccess {
            access,
            is_conditional,
        } in accesses
        {
            match access {
                Access::Read(view) if !summary.lost.contains(view) => summary.reads.insert(view),
                Access::Read(_) | Access::Update(_) => {}
                // The copy is replaced, or the old one remains.
                Access::Write(_) if is_conditional => {}
                Access::Write(view) => {
                    summary.lost = summary.lost.union(ViewSet::overlapping(view));
                }
                Access::Runtime => summary.lost = ViewSet::ALL,
            }
        }
        summary
    }
}

/// The views that each of the `blocks` and the blocks among them that follow
/// it read before they lose the copy.
fn live_views(
    summaries: &[Summary],
    successors: &[Vec<usize>],
    blocks: std::ops::RangeInclusive<usize>,
) -> Vec<ViewSet> {
    let mut live = vec![ViewSet::default(); summaries.len()];
    loop {
        let mut changed = false;
        for index in blocks.clone().rev() {
            let after = successors[index]
                .iter()
                .filter(|&next| blocks.contains(next))
                .fold(ViewSet::default(), |set, &next| set.union(live[next]));
            let summary = &summaries[index];
            let before = summary.reads.union(after.without(summary.lost));
            changed |= before != live[index];
            live[index] = before;
        }
        if !changed {
            return live;
        }
    }
}

/// A loop from the target of a backward jump to its last source, and the blocks
/// between them.
struct Loop {
    blocks: std::ops::RangeInclusive<usize>,
    entry: Assignment,
    /// The words that the loop writes.
    written: u64,
}

/// What a host does with copies.
#[derive(Clone, Copy, Debug)]
pub(super) struct HostCopies {
    /// The number of host registers for them.
    pub slots: usize,
    /// A copy can be ahead of the memory.
    pub delays_stores: bool,
}

/// Plans the copies of a region. `successors` are the blocks that can follow
/// each block.
pub(super) fn plan(
    accesses: &[Vec<BlockAccess>],
    successors: &[Vec<usize>],
    HostCopies {
        slots,
        delays_stores,
    }: HostCopies,
) -> Vec<BlockCopies> {
    if accesses.is_empty() {
        return Vec::new();
    }
    let summaries: Vec<_> = accesses.iter().map(|block| Summary::new(block)).collect();
    let mut loops: Vec<Loop> = Vec::new();
    for first in 0..accesses.len() {
        let members = blocks_of_loop(successors, first);
        let jumps_back = |&&index: &&usize| successors[index].contains(&first);
        let Some(&last) = members.iter().rev().find(jumps_back) else {
            continue;
        };
        let live = live_views(&summaries, successors, first..=last)[first];
        let body: Vec<BlockAccess> = members
            .iter()
            .flat_map(|&index| accesses[index].iter().copied())
            .collect();
        let body = &body[..];
        let count = registers_of(body).len();
        // Some registers remain for the values in between.
        let limit = if count <= slots { slots } else { slots * 3 / 4 };
        let mut demand = demanded_views(body, live, limit);
        let around: Vec<_> = loops
            .iter()
            .filter(|outer| outer.blocks.contains(&first))
            .flat_map(|outer| outer.entry.iter().copied())
            .collect();
        let mut written = 0;
        if delays_stores {
            written = written_words(body);
            add_written_views(&mut demand, body, limit);
            let others = count.saturating_sub(demand.len());
            let limit = slots.saturating_sub(others).max(slots / 2);
            add_unused_views(&mut demand, &around, body, limit);
        }
        let entry = assign(&demand, &around, slots);
        loops.push(Loop {
            blocks: first..=last,
            entry,
            written,
        });
    }

    let live = live_views(&summaries, successors, 0..=accesses.len() - 1);
    live.into_iter()
        .enumerate()
        .map(|(index, live)| {
            let mut homes = Assignment::new();
            let mut written = 0;
            for around in loops.iter().rev() {
                if !around.blocks.contains(&index) {
                    continue;
                }
                written |= around.written;
                for &(slot, view) in &around.entry {
                    if homes.iter().all(|&(_, known)| known != view) {
                        homes.push((slot, view));
                    }
                }
            }
            let own_loop = loops
                .iter()
                .find(|candidate| *candidate.blocks.start() == index);
            let last = own_loop.map(|own| *own.blocks.end());
            let is_in_inner_loop = |last: &usize| {
                loops
                    .iter()
                    .any(|inner| inner.blocks.contains(last) && !inner.blocks.contains(&index))
            };
            BlockCopies {
                entry: own_loop.map(|own| own.entry.clone()),
                live: Some(live),
                homes,
                written,
                index,
                repeated_by: last.filter(|last| !is_in_inner_loop(last)),
            }
        })
        .collect()
}

/// The blocks from `first` on that a loop from there runs, in their order. Code
/// that jumps back to `first` is not in a loop if nothing leads from there to
/// the jump.
pub(super) fn blocks_of_loop(successors: &[Vec<usize>], first: usize) -> Vec<usize> {
    let mut is_reached = vec![false; successors.len()];
    let mut pending = vec![first];
    while let Some(index) = pending.pop() {
        if !std::mem::replace(&mut is_reached[index], true) {
            pending.extend(successors[index].iter().filter(|&&next| next > first));
        }
    }
    let mut returns = vec![false; successors.len()];
    loop {
        let mut changed = false;
        for index in (first..successors.len()).rev() {
            let leads_back = |&next: &usize| next == first || next > first && returns[next];
            if is_reached[index] && !returns[index] && successors[index].iter().any(leads_back) {
                returns[index] = true;
                changed = true;
            }
        }
        if !changed {
            return (first..successors.len())
                .filter(|&index| returns[index])
                .collect();
        }
    }
}

/// The registers that a loop uses.
fn registers_of(body: &[BlockAccess]) -> Vec<View> {
    let mut registers = Vec::new();
    for access in body {
        if let Access::Read(view) | Access::Write(view) = access.access
            && matches!(view.words, 1 | 2 | 4)
            && !registers.contains(&view)
        {
            registers.push(view);
        }
    }
    registers
}

/// The words that a loop writes.
fn written_words(body: &[BlockAccess]) -> u64 {
    let written = |access: &BlockAccess| match access.access {
        Access::Write(view) | Access::Update(view) => view.mask(),
        Access::Read(_) | Access::Runtime => 0,
    };
    body.iter().fold(0, |set, access| set | written(access))
}

/// Adds the registers with the values that an iteration of a loop leaves
/// behind. Their copies can stay ahead of the memory until the loop ends.
fn add_written_views(demand: &mut Vec<View>, body: &[BlockAccess], limit: usize) {
    for access in body.iter().rev() {
        match access.access {
            Access::Runtime => return,
            Access::Write(view) => {
                let is_register = matches!(view.words, 1 | 2 | 4);
                let is_known = demand.iter().any(|known| known.overlaps(view));
                if is_register && !is_known && demand.len() < limit {
                    demand.push(view);
                }
            }
            Access::Read(_) | Access::Update(_) => {}
        }
    }
}

/// Adds the registers of the loops around a loop that it leaves alone.
fn add_unused_views(
    demand: &mut Vec<View>,
    around: &Assignment,
    body: &[BlockAccess],
    limit: usize,
) {
    let calls_runtime = |access: &BlockAccess| access.access == Access::Runtime;
    if body.iter().any(calls_runtime) {
        return;
    }
    let written = written_words(body);
    for &(_, view) in around {
        let is_known = demand.iter().any(|known| known.overlaps(view));
        if written & view.mask() == 0 && !is_known && demand.len() < limit {
            demand.push(view);
        }
    }
}

/// The first `limit` views of `live` in the order in which the code reads
/// them.
fn demanded_views(body: &[BlockAccess], live: ViewSet, limit: usize) -> Vec<View> {
    let mut demand = Vec::new();
    for access in body {
        if demand.len() == limit {
            break;
        }
        if let Access::Read(view) = access.access
            && live.contains(view)
            && !demand.contains(&view)
        {
            demand.push(view);
        }
    }
    demand
}

/// Gives each view a host register, the one that it has in the loops around
/// if possible.
fn assign(views: &[View], around: &Assignment, slots: usize) -> Assignment {
    let mut is_taken = vec![false; slots];
    let mut entry = Assignment::new();
    let mut rest = Vec::new();
    for &view in views {
        let home = around
            .iter()
            .find(|&&(slot, known)| known == view && !is_taken[slot]);
        match home {
            Some(&(slot, _)) => {
                is_taken[slot] = true;
                entry.push((slot, view));
            }
            None => rest.push(view),
        }
    }
    for view in rest {
        let is_used_around = |slot: usize| around.iter().any(|&(used, _)| used == slot);
        let slot = (0..slots)
            .filter(|&slot| !is_taken[slot])
            .min_by_key(|&slot| is_used_around(slot));
        if let Some(slot) = slot {
            is_taken[slot] = true;
            entry.push((slot, view));
        }
    }
    entry
}

#[cfg(test)]
mod tests {
    use super::*;

    const S0: View = View { first: 0, words: 1 };
    const S1: View = View { first: 1, words: 1 };
    const D0: View = View { first: 0, words: 2 };
    const D1: View = View { first: 2, words: 2 };
    const D31: View = View {
        first: 62,
        words: 2,
    };
    const Q0: View = View { first: 0, words: 4 };
    const Q1: View = View { first: 4, words: 4 };

    /// A host with `slots` registers that stores every result at once.
    fn host(slots: usize) -> HostCopies {
        HostCopies {
            slots,
            delays_stores: false,
        }
    }

    fn accesses(list: &[Access]) -> Vec<BlockAccess> {
        list.iter()
            .map(|&access| BlockAccess {
                access,
                is_conditional: false,
            })
            .collect()
    }

    #[test]
    fn sets_know_which_views_overlap() {
        let views = [S0, S1, D0, D1, D31, Q0, Q1];
        for a in views {
            let mut set = ViewSet::default();
            set.insert(a);
            assert!(set.contains(a));
            for b in views {
                assert_eq!(set.overlaps(b), a.overlaps(b), "{a:?} {b:?}");
                assert_eq!(ViewSet::overlapping(a).contains(b), a.overlaps(b));
                assert_eq!(set.contains(b), a == b);
            }
        }
        assert!(Q0.contains(D1) && !D1.contains(Q0) && !Q0.contains(Q1));
    }

    #[test]
    fn a_loop_starts_with_what_it_reads_first() {
        use Access::{Read, Write};
        // D0 accumulates products of D1 and a value that the loop loads.
        let blocks = [
            accesses(&[Write(D0)]),
            accesses(&[Write(Q1), Read(D1), Read(Q1), Read(D0), Write(D0)]),
            accesses(&[Read(D0)]),
        ];
        let plan = plan(&blocks, &[vec![1], vec![2, 1], vec![]], host(16));
        assert!(plan[0].entry.is_none() && plan[2].entry.is_none());
        let entry = plan[1].entry.as_ref().unwrap();
        assert_eq!(entry[..], [(0, D1), (1, D0)]);
        assert_eq!(plan[1].homes, *entry);
        assert!(plan[2].homes.is_empty());
        let live = |block: usize| plan[block].live.unwrap();
        assert!(live(0).contains(D1) && !live(0).overlaps(D0));
        assert!(live(2).contains(D0) && !live(2).overlaps(D1));
    }

    #[test]
    fn a_call_of_the_runtime_ends_the_copies() {
        use Access::{Read, Runtime, Write};
        let blocks = [accesses(&[Read(D0), Runtime, Read(D1), Write(D1)])];
        let plan = plan(&blocks, &[vec![0]], host(16));
        assert_eq!(plan[0].entry.as_ref().unwrap()[..], [(0, D0)]);
    }

    #[test]
    fn a_conditional_write_leaves_a_copy() {
        use Access::{Read, Write};
        let conditional = BlockAccess {
            access: Write(D0),
            is_conditional: true,
        };
        let mut blocks = [vec![conditional]];
        blocks[0].extend(accesses(&[Read(D0)]));
        let entry =
            |blocks: &[Vec<BlockAccess>]| plan(blocks, &[vec![0]], host(16))[0].entry.clone();
        assert_eq!(entry(&blocks).unwrap()[..], [(0, D0)]);
        blocks[0][0].is_conditional = false;
        assert!(entry(&blocks).unwrap().is_empty());
    }

    #[test]
    fn nested_loops_share_their_registers() {
        use Access::{Read, Write};
        let blocks = [
            accesses(&[Read(D31), Read(Q0)]),
            accesses(&[Read(Q1), Read(Q0), Write(D31)]),
            accesses(&[]),
        ];
        let plan = plan(&blocks, &[vec![1], vec![2, 1], vec![0]], host(4));
        let outer = plan[0].entry.as_ref().unwrap();
        let inner = plan[1].entry.as_ref().unwrap();
        assert_eq!(outer[..], [(0, D31), (1, Q0), (2, Q1)]);
        assert_eq!(inner[..], [(2, Q1), (1, Q0)]);
        assert_eq!(plan[1].homes[..], [(2, Q1), (1, Q0), (0, D31)]);
        assert_eq!(plan[2].homes, *outer);
    }

    #[test]
    fn some_registers_remain_free() {
        let entry_length = |registers| {
            let blocks = [(0..registers)
                .map(|first| BlockAccess {
                    access: Access::Read(View { first, words: 1 }),
                    is_conditional: false,
                })
                .collect()];
            let plan = plan(&blocks, &[vec![0]], host(16));
            plan[0].entry.as_ref().unwrap().len()
        };
        assert_eq!(entry_length(32), 12);
        assert_eq!(entry_length(17), 12);
        // No other values need a place.
        assert_eq!(entry_length(16), 16);
    }

    #[test]
    fn code_that_only_shares_its_end_is_no_loop() {
        use Access::Read;
        // The first block goes on at the third one, which returns to the
        // second one. That one leaves.
        let blocks = [
            accesses(&[]),
            accesses(&[Read(D0)]),
            accesses(&[Read(D1)]),
            accesses(&[Read(Q1)]),
        ];
        let successors = [vec![1, 2], vec![], vec![1, 3], vec![2]];
        assert!(blocks_of_loop(&successors, 1).is_empty());
        assert_eq!(blocks_of_loop(&successors, 2), [2, 3]);
        let plan = plan(&blocks, &successors, host(4));
        assert!(plan[1].entry.is_none());
        assert_eq!(plan[2].entry.as_ref().unwrap()[..], [(0, D1), (1, Q1)]);
        assert_eq!(plan[2].repeated_by, Some(3));

        // A block within a loop that does not lead back is not a part of it.
        let successors = [vec![1, 2], vec![], vec![0]];
        assert_eq!(blocks_of_loop(&successors, 0), [0, 2]);
    }

    #[test]
    fn the_end_of_an_inner_loop_does_not_repeat_the_outer_one() {
        let blocks = [accesses(&[]), accesses(&[]), accesses(&[])];
        let repeated_by = |successors: &[Vec<usize>]| -> Vec<Option<usize>> {
            let plan = plan(&blocks, successors, host(4));
            plan.iter().map(|block| block.repeated_by).collect()
        };
        let inner_first = [vec![1], vec![1, 2], vec![0]];
        assert_eq!(repeated_by(&inner_first), [Some(2), Some(1), None]);
        // The loop of the last two blocks also contains the jump to the first.
        let inner_last = [vec![1], vec![2, 0], vec![1]];
        assert_eq!(repeated_by(&inner_last), [None, Some(2), None]);
    }

    #[test]
    fn a_loop_keeps_what_it_writes_and_what_it_leaves_alone() {
        use Access::{Read, Runtime, Update, Write};
        const D2: View = View { first: 4, words: 2 };
        let delays = |slots| HostCopies {
            slots,
            delays_stores: true,
        };
        let successors = [vec![1], vec![2, 1], vec![0]];
        let blocks = [
            accesses(&[Read(D31)]),
            // Only the last write of a word leaves its value behind.
            accesses(&[Write(Q0), Read(Q0), Write(D1), Write(D2), Read(D2)]),
            accesses(&[Update(S0)]),
        ];
        let plan = plan(&blocks, &successors, delays(16));
        let views = |block: usize| -> Vec<View> {
            let entry = plan[block].entry.as_ref().unwrap();
            entry.iter().map(|&(_, view)| view).collect()
        };
        assert_eq!(views(1), [D2, D1, D31]);
        assert_eq!(views(0), [D31, D2, D1]);
        let ahead = |block: usize, view| plan[block].can_be_ahead(view);
        assert!(ahead(1, D1) && ahead(1, D2) && ahead(1, S0) && !ahead(1, D31));

        // The runtime ends the copies of an iteration.
        let blocks = [accesses(&[Write(D1), Runtime, Write(D0)])];
        let plan = super::plan(&blocks, &[vec![0]], delays(16));
        assert_eq!(plan[0].entry.as_ref().unwrap()[..], [(0, D0)]);
        // A host without delayed stores only keeps what it reads.
        let plan = super::plan(&blocks, &[vec![0]], host(16));
        assert_eq!(plan[0].entry.as_ref().unwrap()[..], []);
    }
}
