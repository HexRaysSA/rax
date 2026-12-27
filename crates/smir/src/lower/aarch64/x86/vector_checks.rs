//! Where a region makes sure that host registers hold the vector state.
//!
//! Control can come from a region or a callee without vector code, after which
//! the state may be in memory. Often it stays there, because a function has its
//! vector code in a branch that it rarely takes. A vector instruction therefore
//! checks where the state is, unless an instruction on every path to it has done
//! so. A loop with vector code does not repeat the check: the code in front of
//! the loop makes it.

use std::collections::{HashMap, HashSet};

use crate::ir::types::BlockId;
use crate::ir::{SmirBlock, Terminator};

use super::control::region_successors;
use super::vector::is_vector_instruction;

#[derive(Default)]
pub(super) struct VectorChecks {
    /// Blocks that begin with a check.
    blocks: HashSet<BlockId>,
    /// Blocks of loops with vector code and without calls. Every way into such a
    /// loop has a check.
    loops: HashSet<BlockId>,
}

/// What matters about one block of the region, in the order of the code.
struct Step {
    uses_vectors: bool,
    is_call: bool,
    /// Positions of the blocks that can follow in the region.
    successors: Vec<usize>,
    is_in_loop: bool,
    /// Whether the state is in host registers on every path to the block.
    is_loaded: bool,
}

impl VectorChecks {
    /// `order` has the blocks with code, the entry first. `get_block` returns
    /// those that have native code or call the interpreter, and `is_callout`
    /// tells the latter.
    pub(super) fn new<'f>(
        order: &[BlockId],
        get_block: impl Fn(BlockId) -> Option<&'f SmirBlock>,
        is_callout: impl Fn(BlockId) -> bool,
    ) -> Self {
        let positions: HashMap<BlockId, usize> = order.iter().copied().zip(0..).collect();
        let mut steps: Vec<Step> = order
            .iter()
            .map(|id| {
                let block = get_block(*id);
                let successors = block.map(|block| region_successors(&block.terminator));
                let successors = successors.unwrap_or_default().into_iter();
                Step {
                    uses_vectors: block
                        .is_some_and(|block| !is_callout(*id) && is_vector_instruction(&block.ops)),
                    is_call: block
                        .is_some_and(|block| matches!(block.terminator, Terminator::Call { .. })),
                    successors: successors
                        .filter_map(|successor| positions.get(&successor).copied())
                        .collect(),
                    is_in_loop: false,
                    is_loaded: true,
                }
            })
            .collect();
        if !steps.iter().any(|step| step.uses_vectors) {
            return Self::default();
        }
        find_loops(&mut steps);
        follow_paths(&mut steps);

        let mut checks = Self::default();
        for (id, step) in order.iter().zip(&steps) {
            if step.is_in_loop {
                checks.loops.insert(*id);
            }
            if !step.is_loaded && loads_vectors(step, &steps) {
                checks.blocks.insert(*id);
            }
        }
        checks
    }

    /// Whether the code of `block` begins with a check.
    pub(super) fn is_before(&self, block: BlockId) -> bool {
        self.blocks.contains(&block)
    }

    /// Whether code that continues at `block` from outside of the region, or
    /// from a callee, has to make a check.
    pub(super) fn is_on_entry_to(&self, block: BlockId) -> bool {
        self.loops.contains(&block)
    }
}

/// Mark the blocks between the head and the end of each loop that has vector code
/// and no calls. The callee can move the state to memory.
fn find_loops(steps: &mut [Step]) {
    for end in 0..steps.len() {
        for index in 0..steps[end].successors.len() {
            let head = steps[end].successors[index];
            let Some(range) = steps.get_mut(head..=end) else {
                // A branch forwards.
                continue;
            };
            if range.iter().any(|step| step.uses_vectors) && !range.iter().any(|step| step.is_call)
            {
                range.iter_mut().for_each(|step| step.is_in_loop = true);
            }
        }
    }
}

/// Whether the state has to be in host registers for `step` or because a loop
/// can begin behind it.
fn loads_vectors(step: &Step, steps: &[Step]) -> bool {
    let mut successors = step.successors.iter();
    let begins_loop = !step.is_in_loop
        && !step.is_call
        && successors.any(|successor| steps[*successor].is_in_loop);
    step.uses_vectors || begins_loop
}

/// Find the blocks that control reaches with the state in memory on some path.
fn follow_paths(steps: &mut [Step]) {
    if let [entry, ..] = steps {
        entry.is_loaded = entry.is_in_loop;
    }
    let mut has_changed = true;
    while has_changed {
        has_changed = false;
        for index in 0..steps.len() {
            let step = &steps[index];
            let is_call = step.is_call;
            let is_loaded = !is_call && (step.is_loaded || loads_vectors(step, steps));
            if is_loaded {
                continue;
            }
            for next in 0..steps[index].successors.len() {
                let successor = steps[index].successors[next];
                let next = &mut steps[successor];
                // The code behind the call makes the check for a loop.
                if next.is_loaded && !(is_call && next.is_in_loop) {
                    next.is_loaded = false;
                    has_changed = true;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Blocks by number: whether they have vector code, whether they are calls,
    /// and their successors.
    fn checks(graph: &[(bool, bool, &[usize])]) -> (Vec<usize>, Vec<usize>) {
        let mut steps: Vec<Step> = graph
            .iter()
            .map(|(uses_vectors, is_call, successors)| Step {
                uses_vectors: *uses_vectors,
                is_call: *is_call,
                successors: successors.to_vec(),
                is_in_loop: false,
                is_loaded: true,
            })
            .collect();
        find_loops(&mut steps);
        follow_paths(&mut steps);
        let positions = |has: &dyn Fn(&Step) -> bool| {
            let numbers = 0..steps.len();
            numbers.filter(|index| has(&steps[*index])).collect()
        };
        (
            positions(&|step| !step.is_loaded && loads_vectors(step, &steps)),
            positions(&|step| step.is_in_loop),
        )
    }

    #[test]
    fn the_first_vector_instruction_of_each_path_checks() {
        // 0 branches to 1 or 3, and both paths meet at 4.
        let graph: [(bool, bool, &[usize]); 6] = [
            (false, false, &[1, 3]),
            (true, false, &[2]),
            (true, false, &[4]),
            (false, false, &[4]),
            (true, false, &[5]),
            (true, false, &[]),
        ];
        assert_eq!(checks(&graph), (vec![1, 4], vec![]));
    }

    #[test]
    fn a_check_is_necessary_behind_a_call() {
        let graph: [(bool, bool, &[usize]); 4] = [
            (true, false, &[1]),
            (false, true, &[2]),
            (true, false, &[3]),
            (true, false, &[]),
        ];
        assert_eq!(checks(&graph), (vec![0, 2], vec![]));
    }

    #[test]
    fn a_loop_does_not_check() {
        // 2 to 4 are a loop behind 1.
        let graph: [(bool, bool, &[usize]); 6] = [
            (false, false, &[1]),
            (false, false, &[2]),
            (false, false, &[3]),
            (true, false, &[4]),
            (false, false, &[2, 5]),
            (true, false, &[]),
        ];
        assert_eq!(checks(&graph), (vec![1], vec![2, 3, 4]));
        // The loop begins at the entry, whose code makes the check.
        assert_eq!(checks(&[(true, false, &[0])]), (vec![], vec![0]));
    }

    #[test]
    fn a_loop_with_a_call_checks_in_each_iteration() {
        let graph: [(bool, bool, &[usize]); 5] = [
            (false, false, &[1]),
            (true, false, &[2]),
            (false, true, &[3]),
            // An inner loop directly behind the call.
            (true, false, &[3, 4]),
            (false, false, &[1]),
        ];
        assert_eq!(checks(&graph), (vec![1], vec![3]));
    }
}
