//! Order of the blocks in the emitted code.
//!
//! A lowerer emits the blocks in the order of the function and needs no branch
//! for an edge to the block that follows. The order in which a region compiler
//! discovers guest code is mostly breadth first and separates such blocks.
//!
//! The compiler of the guest program has already placed the likely successor of
//! a branch behind it and the test of a loop behind its body, so the layout
//! follows the guest addresses. It departs from them in two cases:
//!
//! - the target of an unconditional branch follows it unless the code in front
//!   of the target falls through into it. The body of an inlined procedure is an
//!   example. Behind a call instruction of the host, the code to return to
//!   follows instead;
//! - blocks that only leave the region go last, or behind a block that has no
//!   other successor left. Elsewhere they would only separate code.

use crate::ir::types::BlockId;
use crate::ir::{SmirBlock, SmirFunction, Terminator};
use crate::optimize::analysis::graph::Graph;

/// Whether `block` does nothing but leave the function.
fn only_leaves(block: &SmirBlock) -> bool {
    block.ops.is_empty()
        && block.phis.is_empty()
        && matches!(block.terminator, Terminator::Return { .. })
}

/// Choice of the block that follows another one.
struct Layout<'a> {
    function: &'a SmirFunction,
    graph: Graph,
    /// The blocks in the order of their guest addresses.
    by_address: &'a [usize],
    /// Position of every block in `by_address`.
    ranks: Vec<usize>,
    placed: Vec<bool>,
    /// See [`arrange_blocks`].
    behind_call: &'a dyn Fn(BlockId) -> Option<BlockId>,
}

impl Layout<'_> {
    /// Whether the block in front of `target` in the guest program continues
    /// there and still has to be placed.
    fn awaits_predecessor(&self, target: usize) -> bool {
        self.ranks[target].checked_sub(1).is_some_and(|rank| {
            let block = self.by_address[rank];
            !self.placed[block] && self.graph.successors(block).contains(&(target as u32))
        })
    }

    /// Successor of `block` that belongs behind it, if there is one.
    fn follower(&self, block: usize) -> Option<usize> {
        let behind = (self.behind_call)(self.function.blocks[block].id);
        if let Some(target) = behind.and_then(|target| self.graph.position(target)) {
            return (!self.placed[target]).then_some(target);
        }

        let rank = self.ranks[block];
        let mut successors = self
            .graph
            .successors(block)
            .iter()
            .map(|&target| target as usize)
            .filter(|&target| !self.placed[target]);
        match self.function.blocks[block].terminator {
            Terminator::Branch { .. } => {
                successors.find(|&target| !self.awaits_predecessor(target))
            }
            // The closest one behind the branch, which is where it falls
            // through, or else the target of a backward branch.
            Terminator::CondBranch { .. } => successors.min_by_key(|&target| {
                let leaves = only_leaves(&self.function.blocks[target]);
                let position = self.ranks[target];
                (leaves, position < rank, position)
            }),
            _ => None,
        }
    }

    /// Positions of the blocks in the new order, which starts with `entry`.
    fn arrange(mut self, entry: usize) -> Vec<usize> {
        let mut order = Vec::with_capacity(self.by_address.len());
        let mut next = Some(entry);
        let function = self.function;
        let blocks = self.by_address.iter().copied();
        let mut remaining = blocks
            .clone()
            .filter(|&block| !only_leaves(&function.blocks[block]));
        while let Some(block) = next.or_else(|| remaining.find(|&block| !self.placed[block])) {
            self.placed[block] = true;
            order.push(block);
            next = self.follower(block);
        }
        order.extend(blocks.filter(|&block| !self.placed[block]));
        order
    }
}

/// Put the blocks of `function` into an order that needs few branches. The
/// entry comes first. Returns whether the order changed. O(B log B + E).
///
/// `behind_call` names the block that native code continues at behind the call
/// instruction of the host that a block ends with.
///
/// This is the last step before a lowerer that emits the blocks in the order of
/// the function. The blocks themselves stay as they are.
pub fn arrange_blocks(
    function: &mut SmirFunction,
    behind_call: &dyn Fn(BlockId) -> Option<BlockId>,
) -> bool {
    let count = function.blocks.len();
    // Blocks with one address keep their order: a region compiler splits an
    // instruction into parts that follow each other.
    let mut by_address: Vec<usize> = (0..count).collect();
    by_address.sort_by_key(|&block| function.blocks[block].guest_pc);
    let mut ranks = vec![0; count];
    for (rank, &block) in by_address.iter().enumerate() {
        ranks[block] = rank;
    }

    let graph = Graph::new(function);
    let Some(entry) = graph.position(function.entry) else {
        return false;
    };
    let layout = Layout {
        function,
        graph,
        by_address: &by_address,
        ranks,
        placed: vec![false; count],
        behind_call,
    };
    let order = layout.arrange(entry);
    if order.iter().enumerate().all(|(new, &old)| new == old) {
        return false;
    }
    let mut blocks: Vec<Option<SmirBlock>> = std::mem::take(&mut function.blocks)
        .into_iter()
        .map(Some)
        .collect();
    function
        .blocks
        .extend(order.into_iter().filter_map(|block| blocks[block].take()));
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ops::{OpKind, SmirOp};
    use crate::ir::types::{BlockId, FunctionId, OpId, VReg};

    /// Successors of a block: none, one, or the taken and the other target.
    type Edges<'a> = &'a [u32];

    /// Arrange blocks given as `(address, successors)`; block 0 is the entry. A
    /// block without successors only leaves the function if `leaves` has it.
    fn arrange(blocks: &[(u64, Edges<'_>)], leaves: &[u32]) -> Vec<u32> {
        arrange_with_calls(blocks, leaves, &[])
    }

    /// The same for `calls` with the block behind each.
    fn arrange_with_calls(
        blocks: &[(u64, Edges<'_>)],
        leaves: &[u32],
        calls: &[(u32, u32)],
    ) -> Vec<u32> {
        let behind_call = |block: BlockId| {
            let call = calls.iter().find(|(call, _)| *call == block.0);
            call.map(|&(_, behind)| BlockId(behind))
        };
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), blocks[0].0);
        for (id, &(address, targets)) in blocks.iter().enumerate() {
            let id = id as u32;
            let mut block = SmirBlock::new(BlockId(id), address);
            if !leaves.contains(&id) {
                block.push_op(SmirOp::new(OpId(0), address, OpKind::Nop));
            }
            block.terminator = match *targets {
                [] => Terminator::Return { values: Vec::new() },
                [target] => Terminator::Branch {
                    target: BlockId(target),
                },
                [taken, other] => Terminator::CondBranch {
                    cond: VReg::virt(0),
                    true_target: BlockId(taken),
                    false_target: BlockId(other),
                },
                _ => unreachable!("at most two successors"),
            };
            function.add_block(block);
        }
        let original: Vec<u32> = function.blocks.iter().map(|block| block.id.0).collect();
        let changed = arrange_blocks(&mut function, &behind_call);
        let order: Vec<u32> = function.blocks.iter().map(|block| block.id.0).collect();
        assert_eq!(changed, order != original);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, original, "every block stays");
        assert!(
            !arrange_blocks(&mut function, &behind_call),
            "a second run changes nothing"
        );
        order
    }

    #[test]
    fn the_other_successor_of_a_branch_follows_it() {
        // Breadth-first discovery puts the taken block 1 before block 2.
        let blocks: &[(u64, Edges<'_>)] =
            &[(0x100, &[1, 2]), (0x140, &[3]), (0x110, &[3]), (0x150, &[])];
        assert_eq!(arrange(blocks, &[]), [0, 2, 1, 3]);
    }

    #[test]
    fn a_loop_test_stays_behind_the_body() {
        // The entry jumps to the test 1, which branches back to the body 2.
        let blocks: &[(u64, Edges<'_>)] =
            &[(0x100, &[1]), (0x120, &[2, 3]), (0x110, &[1]), (0x130, &[])];
        assert_eq!(arrange(blocks, &[]), [0, 2, 1, 3]);
    }

    #[test]
    fn a_loop_head_follows_the_block_in_front_of_it() {
        // Block 2 lies below the entry, but block 1 comes next in the program.
        let blocks: &[(u64, Edges<'_>)] =
            &[(0x200, &[1]), (0x210, &[1, 2]), (0x100, &[3]), (0x110, &[])];
        assert_eq!(arrange(blocks, &[]), [0, 1, 2, 3]);
    }

    #[test]
    fn a_procedure_with_one_caller_follows_the_call() {
        let blocks: &[(u64, Edges<'_>)] =
            &[(0x100, &[2]), (0x104, &[]), (0x900, &[3]), (0x910, &[1])];
        assert_eq!(arrange(blocks, &[]), [0, 2, 3, 1]);
        // The host returns to the code behind its call.
        assert_eq!(arrange_with_calls(blocks, &[], &[(0, 1)]), [0, 1, 2, 3]);
    }

    #[test]
    fn blocks_that_only_leave_go_last() {
        let blocks: &[(u64, Edges<'_>)] = &[
            (0x100, &[1, 2]),
            (0x108, &[]),
            (0x110, &[3, 4]),
            (0x118, &[]),
            (0x120, &[]),
        ];
        assert_eq!(arrange(blocks, &[1, 3]), [0, 2, 4, 1, 3]);
        // Nothing else can follow block 1.
        let blocks: &[(u64, Edges<'_>)] =
            &[(0x100, &[2, 1]), (0x108, &[3]), (0x110, &[]), (0x118, &[])];
        assert_eq!(arrange(blocks, &[3]), [0, 1, 3, 2]);
        // The entry stays first even when it leaves at once.
        assert_eq!(arrange(&[(0x100, &[]), (0x80, &[])], &[0]), [0, 1]);
    }
}
