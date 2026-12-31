//! A separate first iteration for loops with vector instructions.
//!
//! A VEX or EVEX instruction clears the upper parts of its destination. At the
//! start of a loop these parts can have any value, but every later iteration
//! finds them clear. The emitter can use that only if the first iteration has
//! its own code, so this module copies the blocks of the loop in front of it.

use std::collections::{HashMap, HashSet};

use crate::ir::types::BlockId;
use crate::ir::{SmirFunction, Terminator};

use super::control::region_successors;

/// Limit for the instructions of a loop that gets a copy.
const MAX_LOOP_INSTRUCTIONS: usize = 128;
/// Limit for the copied instructions of a region.
const MAX_COPIED_INSTRUCTIONS: usize = 256;

pub(super) type BlockMap = HashMap<BlockId, BlockId>;

/// Copy the first iteration of the loops that begin at `heads`. A copy receives
/// every branch into its loop and continues at the head of the loop.
///
/// The result does not copy large loops, enclosing loops, and loops that contain
/// a block of `callouts`, whose instructions the interpreter runs. It comes with
/// the block of `function` for each new one. Returns `None` if there is nothing
/// to copy.
pub(super) fn peel_loops(
    function: &SmirFunction,
    exits: &HashMap<BlockId, u64>,
    callouts: &HashSet<BlockId>,
    heads: impl Iterator<Item = BlockId>,
) -> Option<(SmirFunction, BlockMap)> {
    let graph = Graph::new(function, exits);
    let mut loops: Vec<(BlockId, HashSet<BlockId>)> = heads
        .filter_map(|head| Some((head, graph.natural_loop(head)?)))
        .filter(|(_, body)| body.is_disjoint(callouts))
        .collect();
    loops.sort_unstable_by_key(|(head, body)| (body.len(), head.0));

    let ids = function.blocks.iter().map(|block| block.id);
    let mut next_id = ids.chain(exits.keys().copied()).map(|id| id.0).max()? + 1;
    let mut copied: HashSet<BlockId> = HashSet::new();
    let mut originals = BlockMap::new();
    let mut result = function.clone();
    for (head, body) in loops {
        if !copied.is_disjoint(&body) || copied.len() + body.len() > MAX_COPIED_INSTRUCTIONS {
            continue;
        }
        let blocks = function.blocks.iter().map(|block| block.id);
        let copies: BlockMap = blocks
            .filter(|id| body.contains(id))
            .zip((next_id..).map(BlockId))
            .collect();
        next_id += copies.len() as u32;
        insert_copy(&mut result, head, &copies);
        originals.extend(copies.into_iter().map(|(original, copy)| (copy, original)));
        copied.extend(body);
    }
    (!copied.is_empty()).then_some((result, originals))
}

/// Edges between the reachable blocks of a region.
struct Graph {
    entry: BlockId,
    predecessors: HashMap<BlockId, Vec<BlockId>>,
    /// The predecessors of each block that a path from the entry reaches through
    /// the block itself.
    loop_ends: HashMap<BlockId, Vec<BlockId>>,
}

impl Graph {
    fn new(function: &SmirFunction, exits: &HashMap<BlockId, u64>) -> Self {
        let successors: HashMap<BlockId, Vec<BlockId>> = function
            .blocks
            .iter()
            .filter(|block| !exits.contains_key(&block.id))
            .map(|block| (block.id, region_successors(&block.terminator)))
            .collect();
        let mut graph = Self {
            entry: function.entry,
            predecessors: HashMap::new(),
            loop_ends: HashMap::new(),
        };
        let mut reached = HashSet::from([function.entry]);
        // The path to the current block, with the next successor of each block.
        let mut path = vec![(function.entry, 0)];
        let mut on_path = reached.clone();
        while let Some((id, index)) = path.last_mut() {
            let id = *id;
            let successor = successors.get(&id).and_then(|ids| ids.get(*index)).copied();
            let Some(successor) = successor else {
                on_path.remove(&id);
                path.pop();
                continue;
            };
            *index += 1;
            graph.predecessors.entry(successor).or_default().push(id);
            if on_path.contains(&successor) {
                graph.loop_ends.entry(successor).or_default().push(id);
            }
            if reached.insert(successor) {
                on_path.insert(successor);
                path.push((successor, 0));
            }
        }
        graph
    }

    /// The blocks of the loop that begins at `head`. Returns `None` if there is
    /// no such loop, if it is too large, or if control can enter it at another
    /// block.
    fn natural_loop(&self, head: BlockId) -> Option<HashSet<BlockId>> {
        let mut pending = self.loop_ends.get(&head)?.clone();
        let mut body = HashSet::from([head]);
        while let Some(id) = pending.pop() {
            if body.insert(id) {
                pending.extend(self.predecessors.get(&id).into_iter().flatten());
            }
            // The search passes the head only if a path avoids it.
            if body.len() > MAX_LOOP_INSTRUCTIONS || (id == self.entry && id != head) {
                return None;
            }
        }
        Some(body)
    }
}

/// Add the first iteration of a loop. `copies` has all blocks of the loop.
fn insert_copy(function: &mut SmirFunction, head: BlockId, copies: &BlockMap) {
    let originals = function.blocks.iter();
    let mut iteration: Vec<_> = originals
        .filter(|block| copies.contains_key(&block.id))
        .cloned()
        .collect();
    for block in &mut iteration {
        block.id = copies[&block.id];
        redirect(&mut block.terminator, |target| {
            let copy = copies.get(&target).filter(|_| target != head);
            copy.copied().unwrap_or(target)
        });
    }
    let first = copies[&head];
    let enter = |target| if target == head { first } else { target };
    for block in &mut function.blocks {
        if !copies.contains_key(&block.id) {
            redirect(&mut block.terminator, enter);
        }
    }
    function.entry = enter(function.entry);
    function.blocks.extend(iteration);
}

/// Change the successors that [`region_successors`] returns.
fn redirect(terminator: &mut Terminator, map: impl Fn(BlockId) -> BlockId) {
    match terminator {
        Terminator::Branch { target } => *target = map(*target),
        Terminator::CondBranch {
            true_target,
            false_target,
            ..
        } => {
            *true_target = map(*true_target);
            *false_target = map(*false_target);
        }
        Terminator::Call { continuation, .. } => *continuation = map(*continuation),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::SmirBlock;
    use crate::ir::types::{FunctionId, VReg, VirtualId};

    /// A region whose block `i` has the successors `graph[i]`.
    fn region(graph: &[&[u32]]) -> SmirFunction {
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0);
        for (id, successors) in (0..).zip(graph) {
            let mut block = SmirBlock::new(BlockId(id), u64::from(id));
            block.terminator = match *successors {
                [] => Terminator::Unreachable,
                [target] => Terminator::Branch {
                    target: BlockId(*target),
                },
                [taken, not_taken] => Terminator::CondBranch {
                    cond: VReg::Virtual(VirtualId(0)),
                    true_target: BlockId(*taken),
                    false_target: BlockId(*not_taken),
                },
                _ => panic!("too many successors"),
            };
            function.add_block(block);
        }
        function
    }

    /// The entry and the successors of all blocks after the loops at `heads`
    /// got a copy.
    fn peeled(graph: &[&[u32]], callouts: &[u32], heads: &[u32]) -> Option<(u32, Vec<Vec<u32>>)> {
        let callouts = callouts.iter().map(|id| BlockId(*id)).collect();
        let heads = heads.iter().map(|id| BlockId(*id));
        let region = region(graph);
        let (function, originals) = peel_loops(&region, &HashMap::new(), &callouts, heads)?;
        let new = function.blocks.len() - region.blocks.len();
        assert_eq!(originals.len(), new);
        for (copy, original) in originals {
            let pc =
                |function: &SmirFunction, id| function.get_block(id).map(|block| block.guest_pc);
            assert_eq!(pc(&function, copy), pc(&region, original));
        }
        let mut blocks: Vec<_> = function
            .blocks
            .iter()
            .map(|block| {
                let successors = region_successors(&block.terminator);
                (block.id.0, successors.iter().map(|id| id.0).collect())
            })
            .collect();
        blocks.sort_unstable_by_key(|(id, _): &(u32, Vec<u32>)| *id);
        let successors = blocks.into_iter().map(|(_, successors)| successors);
        Some((function.entry.0, successors.collect()))
    }

    fn graph_of(successors: &[&[u32]]) -> Vec<Vec<u32>> {
        successors.iter().map(|ids| ids.to_vec()).collect()
    }

    #[test]
    fn the_first_iteration_has_its_own_blocks() {
        // Blocks 1 and 2 are the loop.
        let graph: &[&[u32]] = &[&[1], &[2], &[1, 3], &[]];
        let expected: &[&[u32]] = &[&[4], &[2], &[1, 3], &[], &[5], &[1, 3]];
        assert_eq!(peeled(graph, &[], &[1]), Some((0, graph_of(expected))));
        // The loop is the start of the region.
        let graph: &[&[u32]] = &[&[1], &[0, 2], &[]];
        let expected: &[&[u32]] = &[&[1], &[0, 2], &[], &[4], &[0, 2]];
        assert_eq!(peeled(graph, &[], &[0]), Some((3, graph_of(expected))));
        // A loop with two ends.
        let graph: &[&[u32]] = &[&[1, 2], &[0], &[0]];
        let expected: &[&[u32]] = &[&[1, 2], &[0], &[0], &[4, 5], &[0], &[0]];
        assert_eq!(peeled(graph, &[], &[0]), Some((3, graph_of(expected))));
    }

    #[test]
    fn an_inner_loop_is_copied_instead_of_the_outer_one() {
        let graph: &[&[u32]] = &[&[1], &[1, 2], &[0, 3], &[]];
        let (entry, successors) = peeled(graph, &[], &[0, 1]).unwrap();
        assert_eq!(entry, 0);
        assert_eq!(successors.len(), 5);
        assert_eq!(successors[0], [4]);
        assert_eq!(successors[4], [1, 2]);
    }

    #[test]
    fn some_loops_have_no_copy() {
        // Another way into the loop avoids its head.
        assert_eq!(peeled(&[&[1, 2], &[2], &[1, 3], &[]], &[], &[1]), None);
        // The interpreter runs one of the instructions.
        assert_eq!(peeled(&[&[1], &[0, 2], &[]], &[1], &[0]), None);
        // Not a loop.
        assert_eq!(peeled(&[&[1], &[]], &[], &[1]), None);
        // The loop has too many instructions.
        let length = MAX_LOOP_INSTRUCTIONS as u32 + 1;
        let successors: Vec<Vec<u32>> = (1..length).chain([0]).map(|id| vec![id]).collect();
        let graph: Vec<&[u32]> = successors.iter().map(Vec::as_slice).collect();
        assert_eq!(peeled(&graph, &[], &[0]), None);
    }
}
