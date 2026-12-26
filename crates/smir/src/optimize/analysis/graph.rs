//! Control-flow graph of a function: edges, orders, dominators and loops.

use crate::hash::FastHashMap;
use crate::ir::types::BlockId;
use crate::ir::{SmirFunction, Terminator};

/// Position that stands for "no block".
const NONE: u32 = u32::MAX;

/// Edges between the blocks of a function. Blocks are named by their position
/// in `SmirFunction::blocks`.
pub(in crate::optimize) struct Graph {
    positions: FastHashMap<BlockId, u32>,
    successors: Vec<u32>,
    successor_ends: Vec<u32>,
    predecessors: Vec<u32>,
    predecessor_ends: Vec<u32>,
    /// Whether the terminator can continue outside the function.
    exits: Vec<bool>,
}

/// Slice of `flat` that belongs to `block`, given the end of every slice.
fn slice<'a>(flat: &'a [u32], ends: &[u32], block: usize) -> &'a [u32] {
    let start = if block == 0 { 0 } else { ends[block - 1] };
    &flat[start as usize..ends[block] as usize]
}

/// Whether control can leave the function through `terminator` when every
/// direct target is a block of the function.
fn always_exits(terminator: &Terminator) -> bool {
    !matches!(
        terminator,
        Terminator::Branch { .. } | Terminator::CondBranch { .. } | Terminator::Switch { .. }
    )
}

impl Graph {
    /// Build the edges. O(B + E).
    pub(in crate::optimize) fn new(function: &SmirFunction) -> Self {
        let count = function.blocks.len();
        let mut positions = FastHashMap::with_capacity_and_hasher(count, Default::default());
        for (position, block) in function.blocks.iter().enumerate() {
            positions.insert(block.id, position as u32);
        }

        let mut successors = Vec::with_capacity(count * 2);
        let mut successor_ends = Vec::with_capacity(count);
        let mut exits = Vec::with_capacity(count);
        for block in &function.blocks {
            let mut leaves = always_exits(&block.terminator);
            let mut add = |target: BlockId| match positions.get(&target) {
                Some(&position) => successors.push(position),
                None => leaves = true,
            };
            match &block.terminator {
                Terminator::Branch { target } => add(*target),
                Terminator::CondBranch {
                    true_target,
                    false_target,
                    ..
                } => {
                    add(*true_target);
                    add(*false_target);
                }
                other => other.successors().into_iter().for_each(add),
            }
            exits.push(leaves);
            successor_ends.push(successors.len() as u32);
        }

        let mut predecessor_ends = vec![0u32; count];
        for &target in &successors {
            predecessor_ends[target as usize] += 1;
        }
        let mut total = 0;
        for end in &mut predecessor_ends {
            total += *end;
            *end = total;
        }
        // Fill each slice from its end; the decremented ends become the starts.
        let mut next = predecessor_ends.clone();
        let mut predecessors = vec![0u32; successors.len()];
        for block in (0..count).rev() {
            for &target in slice(&successors, &successor_ends, block).iter().rev() {
                next[target as usize] -= 1;
                predecessors[next[target as usize] as usize] = block as u32;
            }
        }
        Self {
            positions,
            successors,
            successor_ends,
            predecessors,
            predecessor_ends,
            exits,
        }
    }

    /// Record that control can leave the function in `block` as well.
    pub(in crate::optimize) fn add_exit(&mut self, block: BlockId) {
        if let Some(position) = self.position(block) {
            self.exits[position] = true;
        }
    }

    pub(in crate::optimize) fn len(&self) -> usize {
        self.exits.len()
    }

    pub(in crate::optimize) fn position(&self, block: BlockId) -> Option<usize> {
        self.positions
            .get(&block)
            .map(|&position| position as usize)
    }

    /// Successors within the function, once per edge.
    pub(in crate::optimize) fn successors(&self, block: usize) -> &[u32] {
        slice(&self.successors, &self.successor_ends, block)
    }

    /// Predecessors within the function, once per edge.
    pub(in crate::optimize) fn predecessors(&self, block: usize) -> &[u32] {
        slice(&self.predecessors, &self.predecessor_ends, block)
    }

    /// Whether control can leave the function after `block`: to another
    /// function, to the interpreter, or to a target that is not a block here.
    pub(in crate::optimize) fn exits(&self, block: usize) -> bool {
        self.exits[block]
    }

    /// Reverse post-order of the blocks reachable from `entry`, followed by the
    /// blocks that no path from `entry` reaches, in function order.
    fn reverse_post_order(&self, entry: usize) -> (Vec<u32>, usize) {
        let mut order = Vec::with_capacity(self.len());
        let mut visited = vec![false; self.len()];
        let mut stack = vec![(entry, 0usize)];
        visited[entry] = true;
        while let Some((block, next)) = stack.last_mut() {
            let successors = self.successors(*block);
            // Visiting the last successor first puts the first one, the taken
            // or only target, directly behind the block in the final order.
            if let Some(&target) = successors
                .len()
                .checked_sub(*next + 1)
                .map(|i| &successors[i])
            {
                *next += 1;
                if !visited[target as usize] {
                    visited[target as usize] = true;
                    stack.push((target as usize, 0));
                }
            } else {
                order.push(*block as u32);
                stack.pop();
            }
        }
        order.reverse();
        let reachable = order.len();
        order.extend((0..self.len()).filter(|&b| !visited[b]).map(|b| b as u32));
        (order, reachable)
    }
}

/// Orders, dominators and loops of the blocks reachable from the entry.
pub(in crate::optimize) struct Structure {
    /// Reachable blocks in reverse post-order, then the unreachable ones.
    pub(in crate::optimize) order: Vec<u32>,
    /// Number of reachable blocks, a prefix of `order`.
    pub(in crate::optimize) reachable: usize,
    /// Position of each block in `order`.
    rank: Vec<u32>,
    /// Immediate dominator by rank; the entry dominates itself.
    dominator: Vec<u32>,
    kinds: Vec<EntryKind>,
}

/// How control reaches a block, seen from a walk in reverse post-order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::optimize) enum EntryKind {
    /// Every predecessor comes earlier in the order.
    Forward,
    /// Head of a natural loop: it dominates every predecessor that comes later.
    LoopHead,
    /// A later predecessor that this block does not dominate reaches it.
    Irreducible,
}

impl Structure {
    /// Compute the structure for `entry`. O((B + E) * D) time, where D is the
    /// loop nesting depth, and O(B) space.
    pub(in crate::optimize) fn new(graph: &Graph, entry: usize) -> Self {
        let (order, reachable) = graph.reverse_post_order(entry);
        let mut rank = vec![0u32; graph.len()];
        for (position, &block) in order.iter().enumerate() {
            rank[block as usize] = position as u32;
        }

        // Cooper, Harvey and Kennedy, "A Simple, Fast Dominance Algorithm":
        // iterate over the reverse post-order until no dominator changes.
        let mut dominator = vec![NONE; reachable];
        dominator[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for position in 1..reachable {
                let mut found = NONE;
                for &predecessor in graph.predecessors(order[position] as usize) {
                    let mut other = rank[predecessor as usize];
                    if other as usize >= reachable || dominator[other as usize] == NONE {
                        continue;
                    }
                    if found == NONE {
                        found = other;
                        continue;
                    }
                    while found != other {
                        while other > found {
                            other = dominator[other as usize];
                        }
                        while found > other {
                            found = dominator[found as usize];
                        }
                    }
                }
                if dominator[position] != found {
                    dominator[position] = found;
                    changed = true;
                }
            }
        }

        let mut structure = Self {
            order,
            reachable,
            rank,
            dominator,
            kinds: Vec::new(),
        };
        structure.kinds = (0..graph.len())
            .map(|block| {
                let mut kind = EntryKind::Forward;
                for &predecessor in graph.predecessors(block) {
                    let predecessor = predecessor as usize;
                    if !structure.is_reachable(predecessor)
                        || structure.rank[predecessor] < structure.rank[block]
                    {
                        continue;
                    }
                    if !structure.dominates(block, predecessor) {
                        return EntryKind::Irreducible;
                    }
                    kind = EntryKind::LoopHead;
                }
                kind
            })
            .collect();
        structure
    }

    pub(in crate::optimize) fn is_reachable(&self, block: usize) -> bool {
        (self.rank[block] as usize) < self.reachable
    }

    /// Whether the walk in [`Structure::order`] reaches `first` before `second`.
    pub(in crate::optimize) fn precedes(&self, first: usize, second: usize) -> bool {
        self.rank[first] < self.rank[second]
    }

    /// Whether every path from the entry to `inner` passes `outer`. Both blocks
    /// are reachable.
    pub(in crate::optimize) fn dominates(&self, outer: usize, inner: usize) -> bool {
        let outer = self.rank[outer];
        let mut inner = self.rank[inner];
        while inner > outer {
            inner = self.dominator[inner as usize];
        }
        inner == outer
    }

    /// The last block that every path from the entry to `block` passes before
    /// it. The entry is its own dominator.
    pub(in crate::optimize) fn immediate_dominator(&self, block: usize) -> usize {
        let dominator = self.dominator[self.rank[block] as usize];
        self.order[dominator as usize] as usize
    }

    pub(in crate::optimize) fn entry_kind(&self, block: usize) -> EntryKind {
        self.kinds[block]
    }

    /// Blocks of the natural loop with head `head`, including the head: every
    /// block that reaches a back edge of the head without passing the head.
    pub(in crate::optimize) fn loop_body(&self, graph: &Graph, head: usize) -> Vec<u32> {
        let mut inside = vec![false; graph.len()];
        inside[head] = true;
        let mut body = vec![head as u32];
        let mut pending = 0;
        let latch = |&block: &u32| {
            self.is_reachable(block as usize) && !self.precedes(block as usize, head)
        };
        for &block in graph.predecessors(head).iter().filter(|block| latch(block)) {
            if !std::mem::replace(&mut inside[block as usize], true) {
                body.push(block);
            }
        }
        while let Some(&block) = body.get(pending) {
            pending += 1;
            if block as usize == head {
                continue;
            }
            for &predecessor in graph.predecessors(block as usize) {
                if self.is_reachable(predecessor as usize)
                    && !std::mem::replace(&mut inside[predecessor as usize], true)
                {
                    body.push(predecessor);
                }
            }
        }
        body
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::SmirBlock;
    use crate::ir::types::{FunctionId, VReg};

    /// A function whose block `i` continues at the blocks `edges[i]`.
    fn function(edges: &[&[u32]]) -> SmirFunction {
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
        for (index, targets) in edges.iter().enumerate() {
            let mut block = SmirBlock::new(BlockId(index as u32), 0x1000 + index as u64);
            block.terminator = match targets {
                [] => Terminator::Return { values: Vec::new() },
                [target] => Terminator::Branch {
                    target: BlockId(*target),
                },
                [first, second] => Terminator::CondBranch {
                    cond: VReg::virt(0),
                    true_target: BlockId(*first),
                    false_target: BlockId(*second),
                },
                _ => unreachable!("test graphs have at most two successors"),
            };
            function.add_block(block);
        }
        function
    }

    fn analyze(edges: &[&[u32]]) -> (Graph, Structure) {
        let graph = Graph::new(&function(edges));
        let structure = Structure::new(&graph, 0);
        (graph, structure)
    }

    /// Dominance by definition: `inner` is unreachable once `outer` is removed.
    fn dominates_by_removal(edges: &[&[u32]], outer: u32, inner: u32) -> bool {
        if outer == inner {
            return true;
        }
        let mut seen = vec![false; edges.len()];
        let mut stack = if outer == 0 { vec![] } else { vec![0u32] };
        while let Some(block) = stack.pop() {
            if std::mem::replace(&mut seen[block as usize], true) {
                continue;
            }
            stack.extend(edges[block as usize].iter().filter(|&&next| next != outer));
        }
        !seen[inner as usize]
    }

    #[test]
    fn edges_and_exits_follow_the_terminators() {
        let (graph, structure) = analyze(&[&[1, 2], &[3], &[3], &[], &[3, 9]]);
        assert_eq!(graph.successors(0), [1, 2]);
        assert_eq!(graph.predecessors(3), [1, 2, 4]);
        assert!(graph.exits(3));
        assert!(graph.exits(4), "block 9 is not part of the function");
        assert!(!graph.exits(0));
        assert_eq!(structure.reachable, 4);
        assert_eq!(structure.order, [0, 1, 2, 3, 4]);
        assert!(!structure.is_reachable(4));
        assert_eq!(graph.position(BlockId(9)), None);
    }

    #[test]
    fn loops_and_irreducible_entries_are_told_apart() {
        // 1 heads a loop with body 1, 2, 3; 2 heads the inner loop 2, 3.
        let (graph, structure) = analyze(&[&[1], &[2, 4], &[3], &[2, 1], &[]]);
        assert_eq!(structure.entry_kind(1), EntryKind::LoopHead);
        assert_eq!(structure.entry_kind(2), EntryKind::LoopHead);
        assert_eq!(structure.entry_kind(3), EntryKind::Forward);
        let sorted = |mut body: Vec<u32>| {
            body.sort_unstable();
            body
        };
        assert_eq!(sorted(structure.loop_body(&graph, 1)), [1, 2, 3]);
        assert_eq!(sorted(structure.loop_body(&graph, 2)), [2, 3]);

        // 1 and 2 form a cycle that the entry enters at both blocks.
        let (_, structure) = analyze(&[&[1, 2], &[2], &[1]]);
        let kinds = [structure.entry_kind(1), structure.entry_kind(2)];
        assert!(kinds.contains(&EntryKind::Irreducible), "{kinds:?}");
    }

    #[test]
    fn dominators_match_their_definition_on_random_graphs() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = |bound: u32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 33) as u32 % bound
        };
        for _ in 0..500 {
            let count = 2 + random(9);
            let targets: Vec<Vec<u32>> = (0..count)
                .map(|_| (0..random(3)).map(|_| random(count)).collect())
                .collect();
            let edges: Vec<&[u32]> = targets.iter().map(Vec::as_slice).collect();
            let (graph, structure) = analyze(&edges);
            for outer in 0..count {
                for inner in 0..count {
                    let (o, i) = (outer as usize, inner as usize);
                    if structure.is_reachable(o) && structure.is_reachable(i) {
                        assert_eq!(
                            structure.dominates(o, i),
                            dominates_by_removal(&edges, outer, inner),
                            "{outer} dominates {inner} in {edges:?}"
                        );
                    }
                }
            }
            for block in 0..count as usize {
                for &predecessor in graph.predecessors(block) {
                    assert!(
                        graph
                            .successors(predecessor as usize)
                            .contains(&(block as u32))
                    );
                }
            }
        }
    }
}
