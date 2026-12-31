//! Edges of the control flow graph that count completed instructions.
//!
//! `GuestRegs::retired_count` has to be exact only where the region ends or
//! calls a helper that reads it. The lowerer knows for each block how many
//! completed instructions the state does not count at its start, and every exit
//! adds them. An edge changes the count of the state only if the numbers of its
//! two blocks differ from the instructions between them.
//!
//! The edges without such code form a spanning tree of the graph, as in the
//! counting algorithm of Knuth and Stevenson that Ball and Larus use for
//! profiles. The tree takes the edges that execute more often first. Every cycle
//! keeps at least one edge that counts.

use std::collections::HashSet;

use super::X86_64Lowerer;
use rax_smir::hash::FastHashMap;
use rax_smir::ir::types::BlockId;
use rax_smir::ir::{SmirBlock, Terminator};

/// An edge between two blocks of the layout.
struct Edge {
    source: usize,
    target: usize,
    /// Instructions that complete on the edge.
    completed: i32,
    /// Edges with a higher value leave the count alone if possible.
    weight: u8,
}

/// Blocks that are connected by edges without code. The number of a block is the
/// number of the root of its set plus an offset.
struct Sets {
    /// Parent of each block, and its offset from there.
    parents: Vec<(usize, i32)>,
    /// Lowest offset in the set of each root.
    lowest: Vec<i32>,
}

impl Sets {
    fn new(count: usize) -> Self {
        Self {
            parents: (0..count).map(|index| (index, 0)).collect(),
            lowest: vec![0; count],
        }
    }

    /// Root of the set of `member`, and the offset of the member from it.
    fn find(&mut self, member: usize) -> (usize, i32) {
        let (mut root, mut offset) = (member, 0);
        while self.parents[root].0 != root {
            offset += self.parents[root].1;
            root = self.parents[root].0;
        }
        // Later searches from this path take one step.
        let (mut current, mut remaining) = (member, offset);
        while current != root {
            let (parent, step) = self.parents[current];
            self.parents[current] = (root, remaining);
            remaining -= step;
            current = parent;
        }
        (root, offset)
    }

    /// Give `target` the number of `source` plus `distance`, unless both already
    /// have a relation. `ground` is the block whose number is zero. No member of
    /// its set gets a negative number.
    fn join(&mut self, source: usize, target: usize, distance: i32, ground: usize) {
        let (first, first_offset) = self.find(source);
        let (second, second_offset) = self.find(target);
        if first == second {
            return;
        }
        let offset = first_offset + distance - second_offset;
        let (root, child, offset) = if second == ground {
            (second, first, -offset)
        } else {
            (first, second, offset)
        };
        let lowest = self.lowest[child] + offset;
        if root == ground && lowest < 0 {
            return;
        }
        self.parents[child] = (root, offset);
        self.lowest[root] = self.lowest[root].min(lowest);
    }
}

impl X86_64Lowerer {
    /// Choose the number of pending instructions for the start of each block.
    /// `combined` tells for each block of the layout whether it is the only way
    /// to the next one. Such an edge has no code.
    /// Edges between blocks of `cyclic` execute more often.
    pub(super) fn assign_pending_counts(
        &mut self,
        blocks: &[&SmirBlock],
        combined: &[bool],
        cyclic: &HashSet<BlockId>,
    ) {
        let positions: FastHashMap<BlockId, usize> = blocks
            .iter()
            .enumerate()
            .map(|(position, block)| (block.id, position))
            .collect();
        // The last member stands for a block whose number is zero.
        let ground = blocks.len();
        let mut sets = Sets::new(blocks.len() + 1);
        sets.join(ground, 0, 0, ground);
        let mut edges = Vec::new();
        for (source, block) in blocks.iter().enumerate() {
            if !self.accepts_pending_count(block) {
                sets.join(ground, source, 0, ground);
            }
            for target in self.uncounted_successors(block) {
                if let Some(&target) = positions.get(&target) {
                    sets.join(ground, target, 0, ground);
                }
            }
            for (target, completed) in self.counted_successors(block) {
                let Some(&position) = positions.get(&target) else {
                    continue;
                };
                let follows = position == source + 1;
                let is_hot = cyclic.contains(&block.id) && cyclic.contains(&target);
                let ends_cycle = self.is_page_step(block.id)
                    || self.native_exit_edges.contains_key(&(block.id, target));
                let weight = if combined[source] && follows {
                    8
                } else {
                    // Code on the edge to the next block needs no jump.
                    u8::from(is_hot) * 4 + u8::from(!ends_cycle) * 2 + u8::from(!follows)
                };
                edges.push(Edge {
                    source,
                    target: position,
                    completed,
                    weight,
                });
            }
        }
        edges.sort_by_key(|edge| std::cmp::Reverse(edge.weight));
        for edge in &edges {
            sets.join(edge.source, edge.target, edge.completed, ground);
        }
        self.pending_counts = positions
            .into_iter()
            .map(|(block, position)| {
                let (root, offset) = sets.find(position);
                // A set without the ground is a cycle that nothing enters.
                let base = if root == ground { 0 } else { sets.lowest[root] };
                (block, offset - base)
            })
            .collect();
    }

    /// Completed instructions that the state does not count at the start of the
    /// block.
    pub(super) fn pending_count(&self, block: BlockId) -> i32 {
        self.pending_counts.get(&block).copied().unwrap_or(0)
    }

    /// What an edge to `target` has to add to the count of the state, at the end
    /// of the block that is being lowered. `completed` is the number of
    /// instructions that complete on it.
    pub(super) fn edge_count(&self, target: BlockId, completed: i32) -> i32 {
        self.unpublished_retirement + completed - self.pending_count(target)
    }

    /// [`Self::edge_count`] for both edges of a conditional branch at `source`.
    pub(super) fn branch_counts(
        &self,
        source: BlockId,
        true_target: BlockId,
        false_target: BlockId,
    ) -> (i32, i32) {
        let traps = self
            .block_guest_pcs
            .get(&source)
            .is_some_and(|&guest_pc| self.traps_at(true_target, guest_pc));
        (
            self.edge_count(true_target, i32::from(!traps)),
            self.edge_count(false_target, 1),
        )
    }

    /// Whether the branch at `guest_pc` is a trap of a conditional instruction
    /// if it continues at `target`. Such an instruction does not complete.
    fn traps_at(&self, target: BlockId, guest_pc: u64) -> bool {
        self.native_exits.get(&target) == Some(&guest_pc)
    }

    /// Successors whose edge can count, and the instructions that complete on it.
    fn counted_successors(&self, block: &SmirBlock) -> Vec<(BlockId, i32)> {
        if self.native_exits.contains_key(&block.id) || self.fallback_blocks.contains_key(&block.id)
        {
            return Vec::new();
        }
        if self.page_role(block.id).is_some() {
            let successors = block.terminator.successors().into_iter();
            return successors.map(|target| (target, 0)).collect();
        }
        match block.terminator {
            Terminator::Branch { target } => vec![(target, 1)],
            Terminator::CondBranch {
                true_target,
                false_target,
                ..
            } => {
                let traps = self.traps_at(true_target, block.guest_pc);
                vec![(true_target, i32::from(!traps)), (false_target, 1)]
            }
            _ => Vec::new(),
        }
    }

    /// Successors behind a helper that needs the exact count, or behind code
    /// that does not distinguish them.
    fn uncounted_successors(&self, block: &SmirBlock) -> Vec<BlockId> {
        if self.native_exits.contains_key(&block.id) {
            return Vec::new();
        }
        if let Some(callout) = self.fallback_blocks.get(&block.id) {
            let alternative = callout.alt_target.map(|(_, target)| target);
            return std::iter::once(callout.next_target)
                .chain(alternative)
                .collect();
        }
        match block.terminator {
            Terminator::Branch { .. } | Terminator::CondBranch { .. } => Vec::new(),
            Terminator::Call { continuation, .. } => vec![continuation],
            _ => block.terminator.successors().into_iter().collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Sets;

    #[test]
    fn numbers_follow_the_edges_that_were_joined_first() {
        // 0 -> 1 -> 2, 0 -> 2, 2 -> 0
        let ground = 3;
        let mut sets = Sets::new(4);
        sets.join(ground, 0, 0, ground);
        for (source, target) in [(0, 1), (1, 2), (0, 2), (2, 0)] {
            sets.join(source, target, 1, ground);
        }
        let numbers = [0, 1, 2].map(|member| sets.find(member));
        assert_eq!(numbers, [(ground, 0), (ground, 1), (ground, 2)]);
    }

    #[test]
    fn a_block_in_front_of_a_fixed_one_gets_no_negative_number() {
        // 1 -> 2, and 2 is fixed.
        let ground = 3;
        let mut sets = Sets::new(4);
        sets.join(ground, 0, 0, ground);
        sets.join(ground, 2, 0, ground);
        sets.join(1, 2, 1, ground);
        assert_eq!(sets.find(1), (1, 0));
        // An edge that completes no instruction can join them.
        sets.join(1, 2, 0, ground);
        assert_eq!(sets.find(1), (ground, 0));
    }

    #[test]
    fn sets_without_the_ground_keep_their_lowest_number() {
        let ground = 4;
        let mut sets = Sets::new(5);
        sets.join(2, 1, -3, ground);
        sets.join(2, 3, 1, ground);
        let (root, offset) = sets.find(1);
        assert_eq!(offset - sets.lowest[root], 0);
        let (same, offset) = sets.find(3);
        assert_eq!((same, offset - sets.lowest[same]), (root, 4));
    }
}
