//! Where the code of a region takes its instructions out of the budget.
//!
//! The budget has to cover every instruction before it runs, but the code does not have
//! to look at it in each block. Only some blocks do, the *heads*. A head takes the
//! longest way to the next heads out of the budget at once, and the blocks on this way
//! take nothing. If a shorter way leads on to the same block or to a head, or out of the
//! region, the code gives the difference back there. A
//! [service site](super::ServiceSite::unretired) knows how far the budget is ahead of
//! the instructions.
//!
//! Every loop has a head, and the code behind a loop starts with one, so that no
//! iteration pays for it. In a block from which the region ends in another way than by a
//! branch to a constant address, the budget is exact when the last instruction runs.

use super::Region;
use super::calls::{self, Flow};
use super::emit::{Driver, HostEmitter, Label, block_at, branch_target};
use super::flag_sources::FlagSources;
use super::layout::Layout;
use super::op::Op;
use super::pairs::ExclusivePair;
use super::placement::Exchanges;
use std::cmp::Reverse;

/// Instructions that a head takes at most, unless its block alone has more. If the budget
/// ends on the way of a head, the interpreter runs the instructions up to there, so this
/// is no more than the longest blocks have.
const LONGEST_WAY: u32 = 32;

/// A way from the end of one block to another one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Edge {
    target: usize,
    /// Whether code on this way needs a place and a jump of its own.
    is_branch: bool,
}

/// What decides how a block uses the budget.
#[derive(Clone, Debug, Default)]
struct Facts {
    /// Instructions of the block.
    length: u32,
    edges: Vec<Edge>,
    /// Whether code that is not in `edges` of a block leads here.
    is_entered: bool,
    /// Whether the budget has to be exact at the end.
    is_exact: bool,
}

/// How the code of a block uses the budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Use {
    is_head: bool,
    /// What a head takes at its start, and what other blocks find taken there.
    taken: u32,
    /// What is still taken behind the last instruction.
    surplus: u32,
}

/// How the blocks of a region use the budget.
#[derive(Debug, Default)]
pub(super) struct BudgetPlan {
    uses: Vec<Use>,
    lengths: Vec<u32>,
}

impl BudgetPlan {
    pub fn new(region: &Region, layout: &Layout, pairs: &[ExclusivePair]) -> Self {
        let mut facts: Vec<Facts> = (0..region.blocks.len())
            .map(|index| Facts::of(region, index))
            .collect();
        // A fast copy counts for itself and goes on in the middle of a block of the slow
        // one, as does the copy of the code between two exclusive accesses.
        let in_loops = layout.loops.iter().flat_map(|found| &found.blocks);
        let in_pairs = pairs
            .iter()
            .filter(|pair| !pair.following.is_empty())
            .flat_map(|pair| pair.following.iter().chain([&pair.load.0]));
        for &block in in_loops.chain(in_pairs) {
            facts[block].is_entered = true;
            facts[block].is_exact = true;
        }
        for block in &region.blocks {
            if calls::flow_behind(block) == Flow::Call
                && let Some(next) = block_at(region, block.next_start())
            {
                facts[next].is_entered = true;
            }
        }
        Self::of(&facts)
    }

    fn of(facts: &[Facts]) -> Self {
        let loops = loops(facts);
        let is_in = |&(first, last): &(usize, usize), block: usize| (first..=last).contains(&block);
        let mut is_head: Vec<bool> = facts.iter().map(|block| block.is_entered).collect();
        let mut has_way = vec![false; facts.len()];
        for (from, block) in facts.iter().enumerate() {
            for &Edge { target, .. } in &block.edges {
                has_way[target] = true;
                let leaves_loop = loops
                    .iter()
                    .any(|found| is_in(found, from) && !is_in(found, target));
                is_head[target] |= target <= from || block.is_exact || leaves_loop;
            }
        }
        for (index, has_way) in has_way.into_iter().enumerate() {
            is_head[index] |= index == 0 || !has_way;
        }
        let ways = loop {
            let ways = longest_ways(facts, &is_head);
            let Some(block) = block_too_far(facts, &is_head, &ways) else {
                break ways;
            };
            is_head[block] = true;
        };

        let mut uses = vec![Use::default(); facts.len()];
        for (index, block) in facts.iter().enumerate() {
            let taken = if is_head[index] {
                ways[index]
            } else {
                // The way that runs most often gives nothing back.
                let into_block = |from: usize| {
                    let edges = facts[from].edges.iter();
                    edges
                        .filter(|edge| edge.target == index)
                        .map(move |edge| (from, edge.is_branch))
                };
                let preference = |&(from, is_branch): &(usize, bool)| {
                    let common = loops
                        .iter()
                        .filter(|found| is_in(found, from) && is_in(found, index));
                    (common.count(), is_branch, Reverse(uses[from].surplus))
                };
                (0..index)
                    .flat_map(into_block)
                    .max_by_key(preference)
                    .map_or(ways[index], |(from, _)| uses[from].surplus)
            };
            debug_assert!(taken >= ways[index]);
            uses[index] = Use {
                is_head: is_head[index],
                taken,
                surplus: if block.is_exact {
                    0
                } else {
                    taken - block.length
                },
            };
        }
        BudgetPlan {
            uses,
            lengths: facts.iter().map(|block| block.length).collect(),
        }
    }

    /// Whether the block looks at the budget.
    pub fn is_head(&self, block: usize) -> bool {
        self.uses[block].is_head
    }

    /// The instructions that a head takes out of the budget at its start. The other
    /// blocks find as many taken there.
    pub fn taken(&self, block: usize) -> u32 {
        self.uses[block].taken
    }

    /// The instructions that the block gives back at its start.
    pub fn refund_at_start(&self, block: usize) -> i32 {
        let Use { taken, surplus, .. } = self.uses[block];
        (taken - self.lengths[block] - surplus) as i32
    }

    /// The instructions that are taken out of the budget at the end of the block, but
    /// belong to code behind it.
    pub fn surplus(&self, block: usize) -> u32 {
        self.uses[block].surplus
    }

    /// The instructions to give back on the way from the end of a block to `target`, which
    /// is a block or outside of the region. It is negative for a target that other code
    /// reaches with more taken.
    pub fn refund(&self, block: usize, target: Option<usize>) -> i32 {
        let expected = match target.map(|target| self.uses[target]) {
            Some(target) if !target.is_head => target.taken,
            _ => 0,
        };
        self.uses[block].surplus as i32 - expected as i32
    }
}

impl Facts {
    fn of(region: &Region, index: usize) -> Self {
        let block = &region.blocks[index];
        let mut edges = Vec::new();
        let mut lead_to = |target: u64, is_branch: bool| {
            let target = block_at(region, target);
            edges.extend(target.map(|target| Edge { target, is_branch }));
        };
        if let Some(insn) = block.insns.last() {
            match insn.op {
                Op::Branch {
                    target,
                    thumb,
                    link,
                } => {
                    let is_branch = insn.condition.is_some() && link.is_none();
                    lead_to(branch_target(target, thumb), is_branch);
                }
                Op::CompareBranch { target, .. } => {
                    lead_to(branch_target(target, block.thumb), true);
                }
                _ => {}
            }
        }
        if !block.is_closed() {
            lead_to(block.next_start(), false);
        }
        let leaves = |op: &Op| {
            let is_branch = matches!(op, Op::Branch { .. } | Op::CompareBranch { .. });
            op.is_control() && !is_branch
        };
        Facts {
            length: block.insns.len() as u32,
            edges,
            is_entered: false,
            is_exact: block.insns.iter().any(|insn| leaves(&insn.op)),
        }
    }
}

/// A way of its own for a branch, on which the budget changes, the code stores flags or
/// guest registers exchange their places.
pub(super) struct Detour {
    from: Label,
    refund: i32,
    /// The sources of the flags to store.
    flags: FlagSources,
    /// The exchanges in front of this way and behind it.
    exchanges: [Exchanges; 2],
    to: Label,
}

impl<E: HostEmitter> Driver<'_, E> {
    /// Emits what the block `index` does with the budget at its start. It needs
    /// `reserve` besides its own instructions.
    pub(super) fn start_block(&mut self, index: usize, reserve: u32) {
        let taken = self.plan.taken(index);
        self.budgets[index] = taken + reserve;
        if self.plan.is_head(index) {
            let start = self.region.blocks[index].start();
            self.emitter.enter_block(taken, reserve, start);
        } else {
            self.change_budget(self.plan.refund_at_start(index));
        }
    }

    /// The instructions that are taken out of the budget at the end of the current block,
    /// but belong to code behind it.
    pub(super) fn surplus(&self) -> u32 {
        self.plan.surplus(self.layout.pieces[self.piece].block)
    }

    /// Emits what the current block does with the flags, the budget and the registers
    /// before it goes on at `target`.
    pub(super) fn settle(&mut self, target: u64) {
        self.emitter.store_flags(self.flags_on_way(target));
        self.change_budget(self.refund(target));
        if let Some(exchanges) = self.exchanges_at(target) {
            self.emitter.exchange_registers(exchanges);
        }
    }

    /// Where a branch goes that leads to the code at `target`, which has the label `to`.
    pub(super) fn settle_aside(&mut self, target: u64, to: Label) -> Label {
        // The exits of a fast copy settle all of this themselves.
        if self.target(target).is_none() {
            return to;
        }
        let refund = self.refund(target);
        let stored = self.flags_on_way(target);
        let here = self.exchanges();
        let there = self.exchanges_at(target).unwrap_or(here);
        if refund == 0 && stored == 0 && here == there {
            return to;
        }
        let from = self.emitter.new_label();
        self.detours.push(Detour {
            from,
            refund,
            flags: self.flags_behind().only(stored),
            exchanges: [here, there],
            to,
        });
        from
    }

    /// Emits the ways of the branches so far. The preceding code must not fall through.
    pub(super) fn detours(&mut self) {
        for Detour {
            from,
            refund,
            flags,
            exchanges: [here, there],
            to,
        } in std::mem::take(&mut self.detours)
        {
            self.emitter.bind(from);
            self.emitter.set_exchanges(here);
            self.emitter.set_flag_sources(flags);
            self.emitter.store_flags(flags.missing());
            self.change_budget(refund);
            self.emitter.exchange_registers(there);
            self.emitter.jump(to);
        }
    }

    /// Where the condition flags are at the end of the current piece.
    pub(super) fn flags_behind(&self) -> FlagSources {
        let block = self.layout.pieces[self.piece].block;
        let end = self.region.blocks[block].insns.len();
        self.flags.sources(self.piece, end)
    }

    /// The flags that the code has to store between the end of the current piece and
    /// `target`.
    fn flags_on_way(&self, target: u64) -> u8 {
        let outside_of_loop = || Some(self.layout.entry(block_at(self.region, target)?));
        let to = self.target(target).or_else(outside_of_loop);
        self.flags.stored_on_way(self.piece, to)
    }

    /// The instructions to give back on the way from the current block to `target`. The
    /// fast copy of a loop counts for itself.
    fn refund(&self, target: u64) -> i32 {
        if self.fast_loop().is_some() {
            return 0;
        }
        let block = self.layout.pieces[self.piece].block;
        self.plan.refund(block, block_at(self.region, target))
    }

    fn change_budget(&mut self, refund: i32) {
        if refund > 0 {
            self.emitter.refund(refund.unsigned_abs());
        } else if refund < 0 {
            self.emitter.charge(refund.unsigned_abs());
        }
    }
}

/// The first and the last block of each loop.
fn loops(facts: &[Facts]) -> Vec<(usize, usize)> {
    let mut loops = Vec::new();
    for (from, block) in facts.iter().enumerate() {
        let backward = block.edges.iter().filter(|edge| edge.target <= from);
        loops.extend(backward.map(|edge| (edge.target, from)));
    }
    loops
}

/// The instructions from the start of each block to the next heads on the longest way.
fn longest_ways(facts: &[Facts], is_head: &[bool]) -> Vec<u32> {
    let mut ways = vec![0; facts.len()];
    for (index, block) in facts.iter().enumerate().rev() {
        let following = block.edges.iter().filter(|edge| !is_head[edge.target]);
        let rest = following.map(|edge| ways[edge.target]).max();
        ways[index] = block.length + rest.unwrap_or(0);
    }
    ways
}

/// A block that has to be a head for a way to be short enough.
fn block_too_far(facts: &[Facts], is_head: &[bool], ways: &[u32]) -> Option<usize> {
    facts.iter().zip(ways).rev().find_map(|(block, &way)| {
        if way <= LONGEST_WAY {
            return None;
        }
        let following = block.edges.iter().filter(|edge| !is_head[edge.target]);
        following
            .max_by_key(|edge| ways[edge.target])
            .map(|edge| edge.target)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts(length: u32, targets: &[(usize, bool)]) -> Facts {
        let edges = targets.iter();
        Facts {
            length,
            edges: edges
                .map(|&(target, is_branch)| Edge { target, is_branch })
                .collect(),
            ..Facts::default()
        }
    }

    fn uses(facts: &[Facts]) -> Vec<(bool, u32, u32)> {
        let plan = BudgetPlan::of(facts);
        let of_block = |used: &Use| (used.is_head, used.taken, used.surplus);
        plan.uses.iter().map(of_block).collect()
    }

    #[test]
    fn one_block_takes_the_longest_way() {
        // 0 -> 1 or 2, and both lead to 3.
        let blocks = [
            facts(3, &[(2, true), (1, false)]),
            facts(5, &[(3, false)]),
            facts(2, &[(3, false)]),
            facts(4, &[]),
        ];
        assert_eq!(
            uses(&blocks),
            [(true, 12, 9), (false, 9, 4), (false, 9, 7), (false, 4, 0)]
        );
        let plan = BudgetPlan::of(&blocks);
        assert_eq!(plan.refund(1, Some(3)), 0);
        assert_eq!(plan.refund(2, Some(3)), 3);
        assert_eq!(plan.refund(0, None), 9);
    }

    #[test]
    fn a_loop_takes_one_iteration() {
        // 0 jumps to the test of the loop in 2, whose body is 1. 3 is behind it.
        let blocks = [
            facts(4, &[(2, false)]),
            facts(6, &[(2, false)]),
            facts(2, &[(1, true), (3, false)]),
            facts(7, &[]),
        ];
        assert_eq!(
            uses(&blocks),
            [(true, 6, 2), (true, 8, 2), (false, 2, 0), (true, 7, 0)]
        );
    }

    #[test]
    fn a_block_that_ends_the_region_is_exact() {
        let mut blocks = [
            facts(4, &[(2, true), (1, false)]),
            facts(3, &[(2, false)]),
            facts(9, &[]),
        ];
        blocks[1].is_exact = true;
        assert_eq!(uses(&blocks), [(true, 7, 3), (false, 3, 0), (true, 9, 0)]);
    }

    #[test]
    fn a_way_has_a_largest_length() {
        // Three blocks of 10 instructions fit, and the last one is longer alone.
        let mut blocks: Vec<Facts> = (1..=20).map(|next| facts(10, &[(next, false)])).collect();
        blocks.push(facts(LONGEST_WAY + 8, &[]));
        let plan = BudgetPlan::of(&blocks);
        assert!(plan.uses[..20].iter().all(|used| used.taken <= LONGEST_WAY));
        let heads = plan.uses.iter().filter(|used| used.is_head).count();
        assert_eq!(heads, 8);
    }

    /// Follows arbitrary ways through arbitrary graphs with a budget that the code
    /// changes as planned, and with the number of instructions that it has left.
    #[test]
    fn the_budget_is_exact_where_it_counts() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = move |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 20) as usize % below
        };
        for graph in 0..4000 {
            let count = 1 + random(12);
            let blocks: Vec<Facts> = (0..count)
                .map(|index| {
                    let mut targets = Vec::new();
                    if index + 1 < count && random(4) != 0 {
                        targets.push((index + 1, false));
                    }
                    if random(3) != 0 {
                        targets.push((random(count), random(4) != 0));
                    }
                    Facts {
                        is_entered: random(12) == 0,
                        is_exact: random(8) == 0,
                        ..facts(1 + random(32) as u32, &targets)
                    }
                })
                .collect();
            let plan = BudgetPlan::of(&blocks);
            for walk in 0..20 {
                let label = format!("graph {graph}, walk {walk}: {blocks:?} {plan:?}");
                let mut block = random(count);
                let mut left = 1000 + random(100) as i32;
                let mut budget = left;
                // An entry from outside takes what the block expects to be taken.
                if !plan.is_head(block) {
                    budget -= plan.taken(block) as i32;
                }
                // How many instructions the last look at the budget covers.
                let mut covered = plan.taken(block);
                for _ in 0..30 {
                    if plan.is_head(block) {
                        assert_eq!(budget, left, "{label}");
                        budget -= plan.taken(block) as i32;
                        covered = plan.taken(block);
                    }
                    assert_eq!(budget, left - plan.taken(block) as i32, "{label}");
                    budget += plan.refund_at_start(block);
                    let length = blocks[block].length;
                    assert!(covered >= length, "{label}");
                    covered -= length;
                    left -= length as i32;
                    assert_eq!(budget, left - plan.surplus(block) as i32, "{label}");
                    assert!(!blocks[block].is_exact || budget == left, "{label}");
                    let edges = &blocks[block].edges;
                    let next = random(edges.len() + 1);
                    let Some(edge) = edges.get(next) else {
                        budget += plan.refund(block, None);
                        assert_eq!(budget, left, "{label}");
                        break;
                    };
                    budget += plan.refund(block, Some(edge.target));
                    block = edge.target;
                }
            }
        }
    }
}
