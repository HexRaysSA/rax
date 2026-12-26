//! Loops whose accesses stay in one page for several iterations.
//!
//! Most loops over memory change their addresses by a small constant in every
//! iteration. This module compiles such a loop twice. The slow copy translates
//! every access. The fast copy uses translations that a guard in front of it
//! has looked up, and counts the iterations in which every access stays in the
//! page of its translation. The guard computes that number from the addresses
//! at the start of the iteration and from their steps:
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
//! `guard`, `step` and `wait` are blocks without instructions. The guard goes to
//! the slow copy when a translation is missing. That copy fills the TLB,
//! performs the accesses that cross a page and takes their faults. A jump to
//! `step` or `wait` contains the few instructions of the block. The fast copy
//! looks for requests to the hart only on its way to the guard.
//!
//! A translation stays valid until the native code ends or calls the runtime
//! for an operation that can change it. A loop with such an operation has one
//! copy only.

mod code;
mod forms;

use std::collections::{BTreeSet, HashMap};

use self::forms::{Form, Values};
use super::analysis::{Graph, Loop, guest_int};
use crate::ir::ops::OpKind;
use crate::ir::types::{BlockId, MemWidth, VReg};
use crate::ir::{SmirBlock, SmirFunction, Terminator};
use crate::lower::cross::riscv::lowerer::RegionOptions;

/// Most translations that the fast copy of a loop keeps.
pub(super) const MAX_STREAMS: usize = 4;
/// Most blocks and operations of a loop that gets a second copy.
const MAX_BLOCKS: usize = 16;
const MAX_OPERATIONS: usize = 192;
/// Most operations that a region gains.
const MAX_ADDED_OPERATIONS: usize = 768;
/// Most bytes that the accesses of an iteration to one stream span.
const MAX_SPAN: i64 = 512;
/// Largest step of an address. A page then lasts for some iterations.
const MAX_STEP: i64 = 256;

/// What a block without instructions does for the loop with this number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Role {
    /// Translate the streams and enter the fast copy or the slow one.
    Guard(usize),
    /// Count an iteration of the fast copy.
    Step(usize),
    /// Count an iteration of the slow copy.
    Wait(usize),
}

/// Accesses at a constant distance from one another in every iteration.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Stream {
    /// Registers whose sum, each shifted left by the second number, is the
    /// address at the start of an iteration.
    terms: Vec<(usize, u32)>,
    /// Distance of the first byte from that sum.
    low: i64,
    span: u32,
    /// Some of the accesses write, so the translation has to be one for writes.
    writes: bool,
    /// Change of the address in an iteration, at least and at most. The two do
    /// not have different signs.
    step: (i64, i64),
}

#[derive(Clone, Debug)]
struct PageLoop {
    slow: BlockId,
    fast: BlockId,
    guard: BlockId,
    streams: Vec<Stream>,
}

/// A region with a second copy of some loops.
pub(super) struct PageLoops {
    pub func: SmirFunction,
    pub options: RegionOptions,
    loops: Vec<PageLoop>,
    roles: HashMap<BlockId, Role>,
    /// Stream of each access in a fast copy, by block and position.
    accesses: HashMap<(BlockId, usize), usize>,
    weights: HashMap<BlockId, u64>,
}

/// A memory access in a loop.
struct Access {
    block: usize,
    position: usize,
    form: Form,
    bytes: i64,
    writes: bool,
}

/// A loop that gets a second copy.
struct Candidate {
    header: BlockId,
    /// Blocks in the order of the function.
    blocks: Vec<BlockId>,
    operations: usize,
    streams: Vec<Stream>,
    /// Block, position and stream of the accesses.
    accesses: Vec<(BlockId, usize, usize)>,
}

/// Whether translations stay valid across `kind` and all of its accesses are
/// ordinary ones.
fn keeps_translations(kind: &OpKind) -> bool {
    match kind {
        OpKind::Load { .. }
        | OpKind::RvFp { .. }
        | OpKind::RvIntCrypto { .. }
        | OpKind::DivU { .. }
        | OpKind::DivS { .. }
        | OpKind::Fence { .. }
        | OpKind::SpinHint => true,
        // CBO.ZERO writes the block that contains the address.
        OpKind::Store { width, .. } => *width != MemWidth::B64,
        OpKind::RvVector { .. } => false,
        _ => !(kind.reads_memory() || kind.writes_memory() || kind.has_side_effects()),
    }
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
        _ => {}
    }
}

/// Finds the streams of one loop.
struct Finder<'a> {
    func: &'a SmirFunction,
    graph: &'a Graph,
    header: usize,
    /// Blocks so that every one comes after its predecessors, except the header.
    order: Vec<usize>,
}

impl<'a> Finder<'a> {
    /// `None` when the loop has another entry than its header or contains
    /// another loop.
    fn new(func: &'a SmirFunction, graph: &'a Graph, found: &Loop) -> Option<Self> {
        let header = found.header;
        let body = &found.body;
        let is_entered_at_header = body
            .iter()
            .filter(|&&block| block != header)
            .all(|&block| graph.preds[block].iter().all(|pred| body.contains(pred)));
        if !is_entered_at_header || graph.order[0] != header && body.contains(&graph.order[0]) {
            return None;
        }
        let mut order = vec![header];
        let mut placed = BTreeSet::from([header]);
        while order.len() < body.len() {
            let next = body.iter().copied().find(|block| {
                !placed.contains(block)
                    && graph.preds[*block].iter().all(|pred| placed.contains(pred))
            })?;
            placed.insert(next);
            order.push(next);
        }
        Some(Self {
            func,
            graph,
            header,
            order,
        })
    }

    fn is_tail(&self, block: usize) -> bool {
        self.graph.succs[block].contains(&self.header)
    }

    /// Whether every iteration that completes runs `block`.
    fn always_runs(&self, block: usize) -> bool {
        if block == self.header {
            return true;
        }
        let mut reached = BTreeSet::from([self.header]);
        for &next in &self.order {
            if next == block || !reached.contains(&next) {
                continue;
            }
            if self.is_tail(next) {
                return false;
            }
            reached.extend(&self.graph.succs[next]);
        }
        true
    }

    /// The accesses, and the values of the registers at the end of an iteration.
    fn follow(&self) -> (Vec<Access>, Values) {
        let mut entries: HashMap<usize, Values> = HashMap::from([(self.header, Values::default())]);
        let mut accesses = Vec::new();
        let mut end: Option<Values> = None;
        let join = |place: Option<&mut Values>, values: &Values| match place {
            Some(known) => {
                known.meet(values);
                None
            }
            None => Some(values.clone()),
        };
        for &index in &self.order {
            let Some(mut values) = entries.remove(&index) else {
                continue;
            };
            for (position, op) in self.func.blocks[index].ops.iter().enumerate() {
                let access = match &op.kind {
                    OpKind::Load { addr, width, .. } => Some((addr, width, false)),
                    OpKind::Store { addr, width, .. } => Some((addr, width, true)),
                    _ => None,
                };
                if let Some((address, width, writes)) = access
                    && let Some(form) = values.address(address)
                {
                    accesses.push(Access {
                        block: index,
                        position,
                        form,
                        bytes: i64::from(width.bytes()),
                        writes,
                    });
                }
                values.step(&op.kind);
            }
            for &next in &self.graph.succs[index] {
                if next == self.header {
                    if let Some(first) = join(end.as_mut(), &values) {
                        end = Some(first);
                    }
                } else if self.order.contains(&next)
                    && let Some(first) = join(entries.get_mut(&next), &values)
                {
                    entries.insert(next, first);
                }
            }
        }
        (accesses, end.unwrap_or_default())
    }

    /// The registers of an address with their shifts, and the step of their sum.
    fn terms(form: &Form, end: &Values) -> Option<(Vec<(usize, u32)>, (i64, i64))> {
        let mut terms = Vec::new();
        let mut step = (0i64, 0i64);
        for &(n, coefficient) in &form.terms {
            if !matches!(coefficient, 1 | 2 | 4 | 8) {
                return None;
            }
            let (low, high) = end.read(guest_int(n))?.distance_from(n)?;
            step.0 = step.0.checked_add(low.checked_mul(coefficient)?)?;
            step.1 = step.1.checked_add(high.checked_mul(coefficient)?)?;
            terms.push((n, coefficient.trailing_zeros()));
        }
        let is_small = step.0 >= -MAX_STEP && step.1 <= MAX_STEP;
        let has_direction = step.0 >= 0 || step.1 <= 0;
        (is_small && has_direction).then_some((terms, step))
    }

    fn candidate(&self) -> Option<Candidate> {
        let (accesses, end) = self.follow();
        // Only accesses of every iteration make a stream: the page of another
        // one may never get a translation. Then others join it.
        let (always, sometimes): (Vec<Access>, Vec<Access>) = accesses
            .into_iter()
            .partition(|access| self.always_runs(access.block));
        let mut streams: Vec<Stream> = Vec::new();
        let mut members = Vec::new();
        for (access, may_open) in always
            .iter()
            .map(|access| (access, true))
            .chain(sometimes.iter().map(|access| (access, false)))
        {
            let Some((terms, step)) = Self::terms(&access.form, &end) else {
                continue;
            };
            let first = access.form.low;
            let Some(last) = access.form.high.checked_add(access.bytes) else {
                continue;
            };
            let joined = streams.iter_mut().enumerate().find_map(|(index, stream)| {
                let low = stream.low.min(first);
                let high = (stream.low + i64::from(stream.span)).max(last);
                let fits = high.checked_sub(low).is_some_and(|span| span <= MAX_SPAN);
                let writes = stream.writes || access.writes;
                if stream.terms != terms || !fits || !may_open && writes != stream.writes {
                    return None;
                }
                stream.low = low;
                stream.span = (high - low) as u32;
                stream.writes = writes;
                Some(index)
            });
            let stream = match joined {
                Some(index) => index,
                None => {
                    let span = last.checked_sub(first).filter(|&span| span <= MAX_SPAN);
                    let Some(span) = span else {
                        continue;
                    };
                    if !may_open || streams.len() == MAX_STREAMS {
                        continue;
                    }
                    streams.push(Stream {
                        terms,
                        low: first,
                        span: span as u32,
                        writes: access.writes,
                        step,
                    });
                    streams.len() - 1
                }
            };
            members.push((self.func.blocks[access.block].id, access.position, stream));
        }
        if streams.is_empty() {
            return None;
        }
        let mut indices = self.order.clone();
        indices.sort_unstable();
        Some(Candidate {
            header: self.func.blocks[self.header].id,
            blocks: indices.iter().map(|&i| self.func.blocks[i].id).collect(),
            operations: indices.iter().map(|&i| self.func.blocks[i].ops.len()).sum(),
            streams,
            accesses: members,
        })
    }
}

impl PageLoops {
    /// The region with a second copy of its suitable loops, or `None` when it
    /// has none.
    pub fn new(func: &SmirFunction, options: &RegionOptions) -> Option<Self> {
        if !options.fast_tlb || func.blocks.iter().any(|block| !block.phis.is_empty()) {
            return None;
        }
        let graph = Graph::new(func);
        let is_suitable = |block: usize| {
            let block = &func.blocks[block];
            can_retarget(&block.terminator)
                && !options.exits.callouts.contains_key(&block.id)
                && block.ops.iter().all(|op| keeps_translations(&op.kind))
        };
        let mut added = 0;
        let candidates: Vec<Candidate> = graph
            .loops
            .iter()
            .filter(|found| found.body.len() <= MAX_BLOCKS)
            .filter(|found| found.body.iter().all(|&block| is_suitable(block)))
            .filter_map(|found| Finder::new(func, &graph, found)?.candidate())
            .filter(|candidate| {
                added += candidate.operations;
                candidate.operations <= MAX_OPERATIONS && added <= MAX_ADDED_OPERATIONS
            })
            .collect();
        if candidates.is_empty() {
            return None;
        }
        let weights = func.blocks.iter().map(|block| block.id).zip(graph.weight);
        let mut builder = Builder {
            result: Self {
                func: func.clone(),
                options: options.clone(),
                loops: Vec::new(),
                roles: HashMap::new(),
                accesses: HashMap::new(),
                weights: weights.collect(),
            },
            slow: Vec::new(),
            next_id: func.blocks.iter().map(|block| block.id.0).max()? + 1,
        };
        for candidate in candidates {
            builder.add(candidate);
        }
        Some(builder.finish())
    }

    pub fn role(&self, block: BlockId) -> Option<Role> {
        self.roles.get(&block).copied()
    }

    /// Whether `block` translates the addresses of a loop.
    pub fn is_guard(&self, block: BlockId) -> bool {
        matches!(self.role(block), Some(Role::Guard(_)))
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
}

/// Adds the copies to a function.
struct Builder {
    result: PageLoops,
    /// Blocks that run rarely. They follow all others.
    slow: Vec<SmirBlock>,
    next_id: u32,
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
        let copies: HashMap<BlockId, BlockId> =
            blocks.iter().map(|&id| (id, self.new_id())).collect();
        let fast = copies[&header];
        let copy_of = |id: BlockId| copies.get(&id).copied().unwrap_or(id);
        let result = &mut self.result;

        let number = result.loops.len();
        result.loops.push(PageLoop {
            slow: header,
            fast,
            guard,
            streams,
        });
        for (id, role) in [
            (guard, Role::Guard(number)),
            (step, Role::Step(number)),
            (wait, Role::Wait(number)),
        ] {
            result.roles.insert(id, role);
        }
        for (block, position, stream) in accesses {
            result.accesses.insert((copies[&block], position), stream);
        }

        let mut pc = 0;
        let last = blocks[blocks.len() - 1];
        let mut kept = Vec::with_capacity(result.func.blocks.len() + blocks.len() + 2);
        for mut block in std::mem::take(&mut result.func.blocks) {
            if !copies.contains_key(&block.id) {
                retarget(
                    &mut block.terminator,
                    |id| {
                        if id == header { guard } else { id }
                    },
                );
                kept.push(block);
                continue;
            }
            let is_last = block.id == last;
            if block.id == header {
                pc = block.guest_pc;
                kept.push(Self::block(guard, pc, Self::either(fast, header)));
            }
            let mut copy = block.clone();
            copy.id = copies[&block.id];
            retarget(&mut copy.terminator, |id| {
                if id == header { step } else { copy_of(id) }
            });
            retarget(
                &mut block.terminator,
                |id| {
                    if id == header { wait } else { id }
                },
            );
            let weight = result.weights[&block.id];
            result.weights.insert(copy.id, weight);
            let rare = (weight / 8).max(1);
            result.weights.insert(block.id, rare);
            if block.id == header {
                result.weights.insert(step, weight);
                result.weights.extend([(guard, rare), (wait, rare)]);
            }
            kept.push(copy);
            self.slow.push(block);
            if is_last {
                kept.push(Self::block(step, pc, Self::either(guard, fast)));
            }
        }
        for block in &mut self.slow {
            if !copies.contains_key(&block.id) {
                retarget(
                    &mut block.terminator,
                    |id| {
                        if id == header { guard } else { id }
                    },
                );
            }
        }
        result.func.blocks = kept;
        self.slow
            .push(Self::block(wait, pc, Self::either(guard, header)));
        if result.func.entry == header {
            result.func.entry = guard;
        }

        let options = &mut result.options;
        for (&id, &copy) in &copies {
            if let Some(&count) = options.block_insn_counts.get(&id) {
                options.block_insn_counts.insert(copy, count);
            }
            if let Some(&pc) = options.return_pcs.get(&id) {
                options.return_pcs.insert(copy, pc);
            }
            if let Some(&pc) = options.exits.observed_jumps.get(&id) {
                options.exits.observed_jumps.insert(copy, pc);
            }
        }
        for ((from, to), pc) in std::mem::take(&mut options.backedges) {
            let is_inside = copies.contains_key(&from);
            let target = match (to == header, is_inside) {
                (true, true) => wait,
                (true, false) => guard,
                (false, _) => to,
            };
            options.backedges.insert((from, target), pc);
            if is_inside {
                let target = if to == header { step } else { copy_of(to) };
                options.backedges.insert((copies[&from], target), pc);
            }
        }
    }

    fn finish(mut self) -> PageLoops {
        self.result.func.blocks.append(&mut self.slow);
        self.result
    }
}

#[cfg(test)]
mod tests;
