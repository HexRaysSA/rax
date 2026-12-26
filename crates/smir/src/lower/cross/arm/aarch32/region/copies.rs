//! Copies of extension registers in host registers.
//!
//! The extension registers are in memory, and every result is stored there
//! at once. A load that follows the store waits several cycles for it. So the
//! host also keeps copies of the registers that the code uses in vector
//! registers of its own, and reads the copies.
//!
//! A copy lasts until the register is written or the runtime is called.
//! Where paths join, those remain that all paths have. That would leave a
//! loop without any, so [`plan`] finds the registers that a loop reads
//! before it writes them. Every jump to the loop provides their copies.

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
                Access::Read(_) => {}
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

/// Consecutive blocks from the target of a backward jump to its last source.
struct Loop {
    blocks: std::ops::RangeInclusive<usize>,
    entry: Assignment,
}

/// Plans the copies of a region for a host with `slots` registers for them.
/// `successors` are the blocks that can follow each block.
pub(super) fn plan(
    accesses: &[Vec<BlockAccess>],
    successors: &[Vec<usize>],
    slots: usize,
) -> Vec<BlockCopies> {
    if accesses.is_empty() {
        return Vec::new();
    }
    let summaries: Vec<_> = accesses.iter().map(|block| Summary::new(block)).collect();
    let mut loops: Vec<Loop> = Vec::new();
    for first in 0..accesses.len() {
        let jumps_back = |&index: &usize| successors[index].contains(&first);
        let Some(last) = (first..accesses.len()).rev().find(jumps_back) else {
            continue;
        };
        let live = live_views(&summaries, successors, first..=last)[first];
        // Some registers remain for the values in between.
        let demand = demanded_views(&accesses[first..=last], live, slots * 3 / 4);
        let around: Vec<_> = loops
            .iter()
            .filter(|outer| outer.blocks.contains(&first))
            .flat_map(|outer| outer.entry.iter().copied())
            .collect();
        let entry = assign(&demand, &around, slots);
        let blocks = first..=last;
        loops.push(Loop { blocks, entry });
    }

    let live = live_views(&summaries, successors, 0..=accesses.len() - 1);
    live.into_iter()
        .enumerate()
        .map(|(index, live)| {
            let mut homes = Assignment::new();
            for around in loops.iter().rev() {
                if !around.blocks.contains(&index) {
                    continue;
                }
                for &(slot, view) in &around.entry {
                    if homes.iter().all(|&(_, known)| known != view) {
                        homes.push((slot, view));
                    }
                }
            }
            BlockCopies {
                entry: loops
                    .iter()
                    .find(|candidate| *candidate.blocks.start() == index)
                    .map(|candidate| candidate.entry.clone()),
                live: Some(live),
                homes,
            }
        })
        .collect()
}

/// The first `limit` views of `live` in the order in which the code reads
/// them.
fn demanded_views(blocks: &[Vec<BlockAccess>], live: ViewSet, limit: usize) -> Vec<View> {
    let mut demand = Vec::new();
    for access in blocks.iter().flatten() {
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
        let plan = plan(&blocks, &[vec![1], vec![2, 1], vec![]], 16);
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
        let plan = plan(&blocks, &[vec![0]], 16);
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
        let entry = |blocks: &[Vec<BlockAccess>]| plan(blocks, &[vec![0]], 16)[0].entry.clone();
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
        let plan = plan(&blocks, &[vec![1], vec![2, 1], vec![0]], 4);
        let outer = plan[0].entry.as_ref().unwrap();
        let inner = plan[1].entry.as_ref().unwrap();
        assert_eq!(outer[..], [(0, D31), (1, Q0), (2, Q1)]);
        assert_eq!(inner[..], [(2, Q1), (1, Q0)]);
        assert_eq!(plan[1].homes[..], [(2, Q1), (1, Q0), (0, D31)]);
        assert_eq!(plan[2].homes, *outer);
    }

    #[test]
    fn some_registers_remain_free() {
        let blocks = [(0..32)
            .map(|first| BlockAccess {
                access: Access::Read(View { first, words: 1 }),
                is_conditional: false,
            })
            .collect()];
        let plan = plan(&blocks, &[vec![0]], 16);
        assert_eq!(plan[0].entry.as_ref().unwrap().len(), 12);
    }
}
