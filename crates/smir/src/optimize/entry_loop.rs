//! The loop in which a region probably spends its time.
//!
//! A lowerer gives host registers to the values that the program uses most often. The
//! number of loops around a block says little about that if a region has several of
//! them, or if it begins in the middle of one. But a region begins where the CPU has
//! arrived often. So the loop through the entry is the one that runs now, and the other
//! loops of the region matter less, however deep they are.

use std::collections::VecDeque;

use super::analysis::graph::{EntryKind, Graph, Structure};
use crate::hash::{FastHashMap, FastHashSet};
use crate::ir::SmirFunction;
use crate::ir::types::BlockId;

/// How much more often the blocks of [`entry_loop`] run than others with as many loops
/// around them. With 8, inner loops of code that seldom runs still took registers of
/// a sorting function away; from 64 on, no program changed any more.
pub(crate) const ENTRY_LOOP_WEIGHT: u64 = 64;

/// The blocks on the shortest way from the entry back to it, and those of the loops that
/// begin on this way. Empty if no way leads back. O(B + E) time for the way and for
/// each of the loops.
///
/// The way leads through a procedure that the loop calls, and back to the right one of
/// its callers.
pub(crate) fn entry_loop(function: &SmirFunction) -> FastHashSet<BlockId> {
    let graph = Graph::new(function);
    let Some(entry) = graph.position(function.entry) else {
        return FastHashSet::default();
    };
    let way = way_back(&graph, entry);
    if way.is_empty() {
        return FastHashSet::default();
    }

    let mut is_member = vec![false; graph.len()];
    let structure = Structure::new(&graph, entry);
    for &block in &way {
        is_member[block] = true;
        if block == entry || structure.entry_kind(block) == EntryKind::Forward {
            continue;
        }
        let body = structure.loop_body(&graph, block);
        if !body.contains(&(entry as u32)) {
            for member in body {
                is_member[member as usize] = true;
            }
        }
    }
    let blocks = function.blocks.iter().map(|block| block.id);
    blocks
        .filter(|&id| graph.position(id).is_some_and(|block| is_member[block]))
        .collect()
}

/// How often the blocks of the function run, as a guess: eight times as often for each
/// loop around them up to the fourth, and [`ENTRY_LOOP_WEIGHT`] times as often in the
/// [`entry_loop`]. O(B * L) time for L loops.
pub fn block_weights(function: &SmirFunction) -> FastHashMap<BlockId, u64> {
    const LOOP_WEIGHT: u64 = 8;
    const MAX_DEPTH: u32 = 4;

    let graph = Graph::new(function);
    let mut depths = vec![0u32; graph.len()];
    if let Some(entry) = graph.position(function.entry) {
        let structure = Structure::new(&graph, entry);
        for head in 0..graph.len() {
            if structure.entry_kind(head) != EntryKind::Forward {
                for block in structure.loop_body(&graph, head) {
                    depths[block as usize] += 1;
                }
            }
        }
    }
    let entered = entry_loop(function);
    let blocks = function.blocks.iter().map(|block| block.id);
    blocks
        .map(|id| {
            let depth = graph.position(id).map_or(0, |block| depths[block]);
            let weight = LOOP_WEIGHT.pow(depth.min(MAX_DEPTH));
            let factor = if entered.contains(&id) {
                ENTRY_LOOP_WEIGHT
            } else {
                1
            };
            (id, weight * factor)
        })
        .collect()
}

/// The blocks on the shortest way from `entry` back to it.
fn way_back(graph: &Graph, entry: usize) -> Vec<usize> {
    let mut previous = vec![None; graph.len()];
    let mut reached = VecDeque::from([entry]);
    while let Some(block) = reached.pop_front() {
        for &next in graph.successors(block) {
            let next = next as usize;
            if next == entry {
                let mut way = vec![block];
                while let Some(before) = previous[way[way.len() - 1]] {
                    way.push(before);
                }
                return way;
            }
            if previous[next].is_none() {
                previous[next] = Some(block);
                reached.push_back(next);
            }
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::{FunctionId, VReg};
    use crate::ir::{FunctionBuilder, Terminator};

    /// A function whose block `n` has the successors `edges[n]`, and its blocks.
    fn build(edges: &[&[usize]]) -> (SmirFunction, Vec<BlockId>) {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        let mut blocks = vec![builder.current_block()];
        blocks.extend((1..edges.len()).map(|block| builder.create_block(block as u64)));
        for (&block, successors) in blocks.iter().zip(edges) {
            builder.switch_to_block(block);
            builder.set_terminator(match **successors {
                [] => Terminator::Return { values: vec![] },
                [target] => Terminator::Branch {
                    target: blocks[target],
                },
                [first, second] => Terminator::CondBranch {
                    cond: VReg::Imm(1),
                    true_target: blocks[first],
                    false_target: blocks[second],
                },
                _ => panic!("a block has at most two successors"),
            });
        }
        (builder.finish(), blocks)
    }

    /// Numbers of the blocks that [`entry_loop`] finds.
    fn found(edges: &[&[usize]]) -> Vec<usize> {
        let (function, blocks) = build(edges);
        let hot = entry_loop(&function);
        let numbers = (0..edges.len()).filter(|&block| hot.contains(&blocks[block]));
        numbers.collect()
    }

    /// The [`block_weights`] in the order of the blocks.
    fn weights(edges: &[&[usize]]) -> Vec<u64> {
        let (function, blocks) = build(edges);
        let weights = block_weights(&function);
        blocks.iter().map(|block| weights[block]).collect()
    }

    #[test]
    fn weights_grow_with_the_loops_around_a_block() {
        // Block 1 heads a loop with block 2, which is a loop of its own. The entry is in
        // none of them.
        let edges: [&[usize]; 5] = [&[1], &[2], &[2, 3], &[1, 4], &[]];
        assert_eq!(weights(&edges), [1, 8, 64, 8, 1]);
        // The same loops where the last block returns to the entry.
        let edges: [&[usize]; 5] = [&[1], &[2], &[2, 3], &[1, 4], &[0]];
        let expected = [8, 64, 512, 64, 8].map(|weight| weight * ENTRY_LOOP_WEIGHT);
        assert_eq!(weights(&edges), expected);
    }

    #[test]
    fn code_without_a_way_back_has_none() {
        assert!(found(&[&[1], &[]]).is_empty());
        // The loop of block 1 does not lead to the entry.
        assert!(found(&[&[1], &[1, 2], &[]]).is_empty());
    }

    #[test]
    fn the_shortest_way_back_counts() {
        assert_eq!(found(&[&[0, 1], &[]]), [0]);
        // 0 -> 1 -> 0 is shorter than 0 -> 2 -> 3 -> 0.
        assert_eq!(found(&[&[2, 1], &[0], &[3], &[0]]), [0, 1]);
    }

    #[test]
    fn loops_that_begin_on_the_way_belong_to_it() {
        // Block 1 heads an inner loop with block 2, and block 4 a loop behind the end.
        let edges: [&[usize]; 6] = [&[1], &[2, 3], &[1], &[0, 4], &[4, 5], &[]];
        assert_eq!(found(&edges), [0, 1, 2, 3]);
    }

    #[test]
    fn an_outer_loop_around_the_entry_does_not_belong_to_it() {
        // The entry is in the loop 0 -> 1 -> 0, which is part of 2 -> 0 -> 1 -> 2.
        let edges: [&[usize]; 3] = [&[1], &[0, 2], &[0]];
        assert_eq!(found(&edges), [0, 1]);
    }
}
