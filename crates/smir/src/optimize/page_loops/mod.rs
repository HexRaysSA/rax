//! Loops whose accesses use address translations from before an iteration.
//!
//! Most loops over memory change their addresses by a small constant in every
//! iteration, or look values up in a small table. This module gives such a loop
//! a second copy. The slow copy translates every access. The fast copy uses
//! translations that a guard in front of it has looked up, and counts the
//! iterations in which every access stays in the page of its translation. The
//! guard computes that number from the addresses at the start of the iteration
//! and from their steps:
//!
//! ```text
//! outside -> guard -> fast copy -> step -> fast copy ...
//!              ^ |                   |
//!              | +-> slow copy       |
//!              |        |            |
//!              +------ wait          |
//!              +---------------------+
//! ```
//!
//! `guard`, `step` and `wait` are blocks without instructions, whose code the
//! lowerer of the region provides. The guard goes to the slow copy when a
//! translation is missing. That copy fills the TLB, performs the accesses that
//! cross a page and takes their faults. With
//! [`enters_slowly`](PageLoopRules::enters_slowly), a fourth block `enter` comes
//! before the slow copy, which then runs the first iterations: a loop that ends
//! soon does not pay for the guard.
//!
//! The analysis knows nothing about the memory of the guest. The lowerer decides
//! how long a translation stays valid, and [`PageLoopRules::is_suitable`] keeps
//! loops out in which it does not.

mod forms;
mod streams;

use crate::hash::FastHashMap;
use crate::ir::ops::OpKind;
use crate::ir::types::{Address, BlockId, VReg};
use crate::ir::{SmirBlock, SmirFunction, Terminator};

pub use self::streams::{Alignment, Stream};
use self::streams::{Candidate, Finder};
use super::analysis::graph::{EntryKind, Graph, Structure};
use super::local::guest::Guest;

/// Which loops get a second copy.
pub struct PageLoopRules<'a> {
    /// Most translations that the fast copy of a loop keeps.
    pub streams: usize,
    /// Most blocks and operations of a loop.
    pub blocks: usize,
    pub operations: usize,
    /// Most operations that the function gains.
    pub added_operations: usize,
    /// Most bytes that the accesses of an iteration to one stream span.
    pub span: i64,
    /// The same for a stream whose address stays the same.
    pub fixed_span: i64,
    /// Largest step of an address. A page then lasts for some iterations.
    pub step: i64,
    /// Whether the slow copy runs the first iterations.
    pub enters_slowly: bool,
    /// Whether the guard checks the alignment that an instruction needs for its
    /// operand, so that the fast copy does not. Otherwise each access does it.
    pub checks_alignment: bool,
    /// Lowest number of a new block. The region can name blocks that the function
    /// does not have.
    pub first_id: u32,
    /// Whether translations stay valid across the block, and whether it may be
    /// copied.
    pub is_suitable: &'a dyn Fn(&SmirBlock) -> bool,
    /// Whether the ordinary access at a position of a block can use a
    /// translation from the guard.
    pub can_use: &'a dyn Fn(BlockId, usize) -> bool,
    /// How often a block runs in relation to the others.
    pub weight: &'a dyn Fn(BlockId) -> u64,
}

/// What a block without instructions does for the loop with this number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Run some iterations of the slow copy.
    Enter(usize),
    /// Translate the streams and enter the fast copy or the slow one.
    Guard(usize),
    /// Count an iteration of the fast copy.
    Step(usize),
    /// Count an iteration of the slow copy.
    Wait(usize),
}

#[derive(Clone, Debug)]
pub struct PageLoop {
    /// First blocks of the two copies. The slow one is the original.
    pub slow: BlockId,
    pub fast: BlockId,
    pub guard: BlockId,
    pub streams: Vec<Stream>,
    step: BlockId,
    wait: BlockId,
    /// Where the blocks outside continue instead of at `slow`.
    entry: BlockId,
    /// The blocks of the slow copy with those of the fast one.
    copies: Vec<(BlockId, BlockId)>,
}

impl PageLoop {
    /// The block of the fast copy that stands for `block`.
    pub fn fast_copy(&self, block: BlockId) -> Option<BlockId> {
        let copy = self.copies.iter().find(|(slow, _)| *slow == block);
        copy.map(|&(_, fast)| fast)
    }

    /// The blocks of the slow copy.
    pub fn blocks(&self) -> impl Iterator<Item = BlockId> {
        self.copies.iter().map(|&(slow, _)| slow)
    }
}

/// A function with a second copy of some loops.
pub struct PageLoops {
    pub func: SmirFunction,
    pub loops: Vec<PageLoop>,
    roles: FastHashMap<BlockId, Role>,
    /// Stream of each access in a fast copy, by block and position.
    accesses: FastHashMap<(BlockId, usize), usize>,
    weights: FastHashMap<BlockId, u64>,
    /// The block of the slow copy for each one of a fast copy.
    originals: FastHashMap<BlockId, BlockId>,
}

/// The memory operand of an instruction, if all its accesses are ordinary ones
/// with the same address.
pub fn single_operand(block: &SmirBlock) -> Option<&Address> {
    let mut operand = None;
    for op in &block.ops {
        let address = match &op.kind {
            OpKind::Load { addr, .. }
            | OpKind::Store { addr, .. }
            | OpKind::VLoad { addr, .. }
            | OpKind::VStore { addr, .. } => addr,
            kind if kind.reads_memory() || kind.writes_memory() => return None,
            _ => continue,
        };
        if operand.is_some_and(|known| known != address) {
            return None;
        }
        operand = Some(address);
    }
    operand
}

fn can_retarget(terminator: &Terminator) -> bool {
    matches!(
        terminator,
        Terminator::Branch { .. }
            | Terminator::CondBranch { .. }
            | Terminator::Switch { .. }
            | Terminator::IndirectBranch { .. }
    )
}

/// Replace every successor inside the function.
fn retarget(terminator: &mut Terminator, target: impl Fn(BlockId) -> BlockId) {
    match terminator {
        Terminator::Branch { target: next } => *next = target(*next),
        Terminator::CondBranch {
            true_target,
            false_target,
            ..
        } => {
            *true_target = target(*true_target);
            *false_target = target(*false_target);
        }
        Terminator::Switch {
            targets, default, ..
        } => {
            for next in targets {
                *next = target(*next);
            }
            *default = target(*default);
        }
        Terminator::IndirectBranch {
            possible_targets, ..
        } => {
            for next in possible_targets {
                *next = target(*next);
            }
        }
        Terminator::Call { continuation, .. } => *continuation = target(*continuation),
        _ => {}
    }
}

impl PageLoops {
    /// The function with a second copy of its suitable loops, or `None` when it
    /// has none. O(B * L + N) for `B` blocks, `N` operations and `L` loops.
    pub fn new(func: &SmirFunction, rules: &PageLoopRules) -> Option<Self> {
        if func.blocks.iter().any(|block| !block.phis.is_empty()) {
            return None;
        }
        let mut blocks = func.blocks.iter();
        let entry = blocks.position(|block| block.id == func.entry)?;
        let graph = Graph::new(func);
        let structure = Structure::new(&graph, entry);
        let guest = Guest::of(func);
        let mut added = 0;
        let mut candidates: Vec<Candidate> = Vec::new();
        for header in 0..func.blocks.len() {
            if !structure.is_reachable(header)
                || structure.entry_kind(header) != EntryKind::LoopHead
            {
                continue;
            }
            let body = structure.loop_body(&graph, header);
            let is_suitable = |block: &u32| {
                let block = &func.blocks[*block as usize];
                can_retarget(&block.terminator) && (rules.is_suitable)(block)
            };
            if body.len() > rules.blocks || !body.iter().all(is_suitable) {
                continue;
            }
            let found = Finder::new(func, &graph, &structure, header, guest)
                .and_then(|finder| finder.candidate(rules))
                .filter(|candidate| candidate.operations <= rules.operations);
            if let Some(candidate) = found {
                added += candidate.operations;
                if added <= rules.added_operations {
                    candidates.push(candidate);
                }
            }
        }
        if candidates.is_empty() {
            return None;
        }
        let weights = func.blocks.iter().map(|block| block.id);
        let mut builder = Builder {
            result: Self {
                func: func.clone(),
                loops: Vec::new(),
                roles: FastHashMap::default(),
                accesses: FastHashMap::default(),
                weights: weights.map(|id| (id, (rules.weight)(id))).collect(),
                originals: FastHashMap::default(),
            },
            slow: Vec::new(),
            next_id: func
                .blocks
                .iter()
                .map(|block| block.id.0 + 1)
                .fold(rules.first_id, u32::max),
            enters_slowly: rules.enters_slowly,
        };
        for candidate in candidates {
            builder.add(candidate);
        }
        Some(builder.finish())
    }

    pub fn role(&self, block: BlockId) -> Option<Role> {
        self.roles.get(&block).copied()
    }

    /// How often `block` runs in relation to the others.
    pub fn weight(&self, block: BlockId) -> u64 {
        self.weights.get(&block).copied().unwrap_or(1)
    }

    /// Stream of the access at `position` of `block`, if a guard translated its
    /// address.
    pub fn stream(&self, block: BlockId, position: usize) -> Option<usize> {
        self.accesses.get(&(block, position)).copied()
    }

    /// Stream of all accesses of `block`, whose code then needs one translation. The
    /// block is one instruction with a [single operand](single_operand).
    pub fn stream_of_block(&self, block: &SmirBlock) -> Option<usize> {
        let accesses = (0..block.ops.len()).filter(|&position| {
            let kind = &block.ops[position].kind;
            kind.reads_memory() || kind.writes_memory()
        });
        let mut streams = accesses.map(|position| self.stream(block.id, position));
        let first = streams.next()??;
        streams.all(|stream| stream == Some(first)).then_some(first)
    }

    /// Where a block outside the loops continues instead of at `block`.
    pub fn entry_of(&self, block: BlockId) -> BlockId {
        let found = self.loops.iter().find(|found| found.slow == block);
        found.map_or(block, |found| found.entry)
    }

    /// The block of the slow copy that `block` of a fast copy stands for.
    pub fn original(&self, block: BlockId) -> Option<BlockId> {
        self.originals.get(&block).copied()
    }

    /// Where the slow copy continues behind the block that `block` of a fast copy
    /// stands for, if that is always the same place.
    pub fn slow_successor(&self, block: BlockId) -> Option<BlockId> {
        match self.func.get_block(self.original(block)?)?.terminator {
            Terminator::Branch { target } => Some(target),
            _ => None,
        }
    }

    /// Let `values` contain those of the copied blocks for their copies.
    pub fn copy_values<T: Clone, S: std::hash::BuildHasher>(
        &self,
        values: &mut std::collections::HashMap<BlockId, T, S>,
    ) {
        for &(slow, fast) in self.loops.iter().flat_map(|found| &found.copies) {
            if let Some(value) = values.get(&slow).cloned() {
                values.insert(fast, value);
            }
        }
    }

    /// `edges` between blocks of the original function as those of this one.
    pub fn map_edges<T: Clone, S: std::hash::BuildHasher + Default>(
        &self,
        edges: &std::collections::HashMap<(BlockId, BlockId), T, S>,
    ) -> std::collections::HashMap<(BlockId, BlockId), T, S> {
        let mut result: Vec<_> = edges
            .iter()
            .map(|(&(from, to), value)| (from, to, value.clone()))
            .collect();
        for found in &self.loops {
            for (from, to, value) in std::mem::take(&mut result) {
                let Some(source) = found.fast_copy(from) else {
                    let to = if to == found.slow { found.entry } else { to };
                    result.push((from, to, value));
                    continue;
                };
                let (slow, fast) = if to == found.slow {
                    (found.wait, found.step)
                } else {
                    (to, found.fast_copy(to).unwrap_or(to))
                };
                result.push((from, slow, value.clone()));
                result.push((source, fast, value));
            }
        }
        result
            .into_iter()
            .map(|(from, to, value)| ((from, to), value))
            .collect()
    }
}

/// Adds the copies to a function.
struct Builder {
    result: PageLoops,
    /// Blocks that run rarely. They follow all others.
    slow: Vec<SmirBlock>,
    next_id: u32,
    enters_slowly: bool,
}

impl Builder {
    fn new_id(&mut self) -> BlockId {
        let id = BlockId(self.next_id);
        self.next_id += 1;
        id
    }

    /// A block without instructions. The guest PC is that of the loop, which
    /// an indirect jump to it compares.
    fn block(id: BlockId, pc: u64, terminator: Terminator) -> SmirBlock {
        let mut block = SmirBlock::new(id, pc);
        block.set_terminator(terminator);
        block
    }

    fn either(true_target: BlockId, false_target: BlockId) -> Terminator {
        // The code for the role decides.
        Terminator::CondBranch {
            cond: VReg::Imm(0),
            true_target,
            false_target,
        }
    }

    fn add(&mut self, candidate: Candidate) {
        let Candidate {
            header,
            blocks,
            streams,
            accesses,
            ..
        } = candidate;
        let [guard, step, wait] = std::array::from_fn(|_| self.new_id());
        let enter = self.enters_slowly.then(|| self.new_id());
        let entry = enter.unwrap_or(guard);
        let copies: Vec<(BlockId, BlockId)> =
            blocks.iter().map(|&id| (id, self.new_id())).collect();
        let result = &mut self.result;
        let number = result.loops.len();
        let found = PageLoop {
            slow: header,
            fast: copies
                .iter()
                .find(|(slow, _)| *slow == header)
                .map_or(header, |&(_, fast)| fast),
            guard,
            streams,
            step,
            wait,
            entry,
            copies,
        };
        let roles = [
            (Some(guard), Role::Guard(number)),
            (Some(step), Role::Step(number)),
            (Some(wait), Role::Wait(number)),
            (enter, Role::Enter(number)),
        ];
        for (id, role) in roles {
            if let Some(id) = id {
                result.roles.insert(id, role);
            }
        }
        for (block, position, stream) in accesses {
            if let Some(copy) = found.fast_copy(block) {
                result.accesses.insert((copy, position), stream);
            }
        }
        for &(slow, fast) in &found.copies {
            result.originals.insert(fast, slow);
        }

        let enters = |id: BlockId| if id == header { entry } else { id };
        let mut pc = 0;
        let last = blocks[blocks.len() - 1];
        let mut kept = Vec::with_capacity(result.func.blocks.len() + blocks.len() + 3);
        for mut block in std::mem::take(&mut result.func.blocks) {
            let Some(copy_id) = found.fast_copy(block.id) else {
                retarget(&mut block.terminator, enters);
                kept.push(block);
                continue;
            };
            let is_last = block.id == last;
            let weight = result.weights.get(&block.id).copied().unwrap_or(1);
            let rare = (weight / 8).max(1);
            if block.id == header {
                pc = block.guest_pc;
                if let Some(enter) = enter {
                    let target = Terminator::Branch { target: header };
                    kept.push(Self::block(enter, pc, target));
                    result.weights.insert(enter, rare);
                }
                kept.push(Self::block(guard, pc, Self::either(found.fast, header)));
                result.weights.insert(step, weight);
                result.weights.extend([(guard, rare), (wait, rare)]);
            }
            let mut copy = block.clone();
            copy.id = copy_id;
            retarget(&mut copy.terminator, |id| {
                if id == header {
                    step
                } else {
                    found.fast_copy(id).unwrap_or(id)
                }
            });
            retarget(
                &mut block.terminator,
                |id| {
                    if id == header { wait } else { id }
                },
            );
            result.weights.insert(copy.id, weight);
            result.weights.insert(block.id, rare);
            kept.push(copy);
            self.slow.push(block);
            if is_last {
                kept.push(Self::block(step, pc, Self::either(guard, found.fast)));
            }
        }
        for block in &mut self.slow {
            if found.fast_copy(block.id).is_none() {
                retarget(&mut block.terminator, enters);
            }
        }
        result.func.blocks = kept;
        self.slow
            .push(Self::block(wait, pc, Self::either(guard, header)));
        if result.func.entry == header {
            result.func.entry = entry;
        }
        result.loops.push(found);
    }

    fn finish(mut self) -> PageLoops {
        self.result.func.blocks.append(&mut self.slow);
        self.result
    }
}

#[cfg(test)]
mod tests;
