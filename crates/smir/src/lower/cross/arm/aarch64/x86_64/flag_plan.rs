//! Where NZCV has to be in its slot of the guest state.
//!
//! Everything that leaves the native code publishes NZCV. An access that may fault
//! would therefore need it in the slot, and so would each loop edge, which leaves when
//! the budget ends. A linked region does without most of these stores. As long as the
//! operands of a comparison keep their values, see [`FlagSource`], the code of the exit
//! compares again and stores NZCV then. An instruction that tests a condition after
//! RFLAGS has been lost does the same.
//!
//! Different comparisons can reach the head of a loop. An edge that knows its comparison
//! then stores a marker for it, which is one instruction instead of three, and the exits
//! of the head compare again as the marker tells them. Every other edge stores NZCV, which
//! differs from all markers.

use crate::hash::{FastHashMap, FastHashSet};
use crate::ir::ops::{ArmRuntimeOp, OpKind};
use crate::ir::types::{BlockId, VReg};
use crate::ir::{SmirBlock, SmirFunction, Terminator};
use crate::optimize::page_loops::{PageLoops, Role};

use super::conditional_compare::{self, ConditionalCompare};
use super::flag_sources::FlagSource;
use super::region::{BlockPlan, Exits, NZCV, changes_nzcv, may_exit, terminator_exits};

/// The largest number of comparisons for one block that markers tell apart. Each exit has
/// code for all of them.
const MARKERS: usize = 3;
/// How often the analysis looks at one block before it gives up on it.
const VISITS: usize = 8;

/// What code knows about NZCV that the slot lacks.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum KnownFlags {
    /// This comparison gives it again.
    Comparison(FlagSource),
    /// The slot has NZCV or the marker of one of these, which gives it again.
    Marked(Vec<FlagSource>),
}

impl KnownFlags {
    fn comparison(&self) -> Option<&FlagSource> {
        match self {
            Self::Comparison(source) => Some(source),
            Self::Marked(_) => None,
        }
    }

    fn is_marked(&self) -> bool {
        matches!(self, Self::Marked(_))
    }

    /// The same behind `kind`, which writes `dests` and does not change NZCV.
    fn behind(self, kind: &OpKind, dests: &[VReg]) -> Option<Self> {
        Some(match self {
            Self::Comparison(source) => Self::Comparison(source.behind(kind, dests)?),
            Self::Marked(sources) => {
                let sources = sources.into_iter();
                let moved: Option<_> = sources.map(|source| source.behind(kind, dests)).collect();
                Self::Marked(moved?)
            }
        })
    }
}

/// What the ordinary code of an edge stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EdgeStore {
    Nothing,
    Nzcv,
    /// The marker of the comparison at this place in [`KnownFlags::Marked`].
    Marker(usize),
}

/// NZCV in one block. The terminator counts as the operation after the last one.
#[derive(Debug, Default)]
pub(super) struct BlockFlags {
    /// Whether the slot has to hold NZCV before each operation.
    stored: Vec<bool>,
    known: FlagChanges,
    /// What the edges at the end store.
    edges: Vec<(BlockId, EdgeStore)>,
    /// Whether the terminator uses NZCV where the slot may lack it.
    used_at_end: bool,
}

impl BlockFlags {
    /// Whether the slot has to hold NZCV before operation `index`.
    pub(super) fn stored_before(&self, index: usize) -> bool {
        self.stored.get(index).copied().unwrap_or(true)
    }

    /// What gives NZCV again before operation `index`. `None` if the slot has it.
    pub(super) fn known_before(&self, index: usize) -> Option<&KnownFlags> {
        if self.stored_before(index) {
            None
        } else {
            self.known.before(index)
        }
    }

    /// The comparison that gives NZCV again before operation `index`, without a look at
    /// the slot.
    pub(super) fn comparison_before(&self, index: usize) -> Option<&FlagSource> {
        self.known_before(index)?.comparison()
    }

    /// Whether NZCV has a use at the end of the block other than in code that runs
    /// rarely.
    pub(super) fn is_used_at_end(&self) -> bool {
        self.used_at_end || self.stored.last().copied().unwrap_or(true)
    }
}

/// What is known about NZCV before each operation of a block.
#[derive(Debug, Default)]
struct FlagChanges {
    /// The value from each of these operations on, in ascending order.
    changes: Vec<(usize, Option<KnownFlags>)>,
    /// The value before the terminator.
    end: Option<KnownFlags>,
}

impl FlagChanges {
    /// Those of `block`, which NZCV from `entry` reaches.
    fn new(block: &SmirBlock, plan: &BlockPlan, entry: Option<KnownFlags>) -> Self {
        let mut changes = vec![(0, entry.clone())];
        let mut last = entry;
        // The last operation of a conditional comparison, and what it leaves.
        let mut conditional: Option<(usize, Option<KnownFlags>)> = None;
        for (index, op) in block.ops.iter().enumerate() {
            if let Some(KnownFlags::Comparison(earlier)) = &last
                && let Some(compare) = ConditionalCompare::of(&block.ops[index..])
            {
                let source = earlier.clone().with_conditional(&compare);
                let end = index + conditional_compare::LENGTH - 1;
                conditional = Some((end, source.map(KnownFlags::Comparison)));
            }
            let dests = plan.registers.dests(index);
            let behind = if conditional.as_ref().is_some_and(|&(end, _)| end == index) {
                conditional.take().and_then(|(_, known)| known)
            } else if changes_nzcv(&op.kind, dests) {
                FlagSource::of(&op.kind).map(KnownFlags::Comparison)
            } else if runs_in_cpu(&op.kind) {
                None
            } else {
                last.clone().and_then(|known| known.behind(&op.kind, dests))
            };
            if behind != last {
                changes.push((index + 1, behind.clone()));
                last = behind;
            }
        }
        Self { changes, end: last }
    }

    fn before(&self, index: usize) -> Option<&KnownFlags> {
        let count = self.changes.partition_point(|&(first, _)| first <= index);
        let (_, known) = self.changes.get(count.checked_sub(1)?)?;
        known.as_ref()
    }

    fn on_entry(&self) -> Option<&KnownFlags> {
        self.before(0)
    }
}

/// Whether the CPU behind the guest state runs the instruction, which may change more
/// than the operation names.
fn runs_in_cpu(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::ArmRuntime(ArmRuntimeOp::Execute { .. } | ArmRuntimeOp::Sequence(_))
            | OpKind::ArmInstructionBegin { .. }
            | OpKind::ArmInstructionCommit { .. }
            | OpKind::ArmPauth(..)
    )
}

/// How a run of operations treats the slot.
#[derive(Clone, Copy, Debug, Default)]
struct SlotUse {
    /// The run needs the value from before it in the slot.
    needs: bool,
    /// The run replaces NZCV on every path.
    replaces: bool,
}

impl SlotUse {
    fn of_all(operations: &[Self]) -> Self {
        let mut whole = Self::default();
        for operation in operations {
            whole.needs |= operation.needs && !whole.replaces;
            whole.replaces |= operation.replaces;
        }
        whole
    }

    /// Whether the slot has to hold the value before the run if it has to after it.
    fn needed_before(self, after: bool) -> bool {
        self.needs || (after && !self.replaces)
    }
}

/// The slot in a block while the analysis runs.
struct Flow {
    block: BlockId,
    /// Uses of NZCV.
    operations: Vec<SlotUse>,
    whole: SlotUse,
    /// Uses of NZCV or a marker, where the slot has one of them.
    marked: SlotUse,
    /// The terminator needs NZCV in the slot in any case.
    ends_stored: bool,
    /// The same for NZCV or a marker.
    ends_marked: bool,
    /// The edges at the end can compare again in their ordinary code.
    compares: bool,
    /// They can do so in code that runs rarely.
    is_known: bool,
    tests_condition: bool,
    successors: Vec<BlockId>,
}

/// The analysis of one function.
struct Analysis<'a> {
    func: &'a SmirFunction,
    exits: &'a Exits<'a>,
    copies: Option<&'a PageLoops>,
    blocks: &'a FastHashMap<BlockId, BlockPlan>,
    known: FastHashMap<BlockId, FlagChanges>,
    /// Blocks that need NZCV in the slot on entry.
    stored_on_entry: FastHashSet<BlockId>,
    /// Blocks that need NZCV or a marker in the slot on entry.
    marked_on_entry: FastHashSet<BlockId>,
}

/// How the code of a function finds NZCV.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct FlagOptions {
    /// It compares again.
    pub(super) compares_again: bool,
    /// The slot has room for markers.
    pub(super) has_markers: bool,
}

/// Results for a function.
#[derive(Default)]
pub(super) struct FlagPlan {
    /// Blocks that need NZCV in the slot on entry.
    pub(super) stored_on_entry: FastHashSet<BlockId>,
    pub(super) blocks: FastHashMap<BlockId, BlockFlags>,
}

impl FlagPlan {
    pub(super) fn new(
        func: &SmirFunction,
        exits: &Exits,
        copies: Option<&PageLoops>,
        blocks: &FastHashMap<BlockId, BlockPlan>,
        options: FlagOptions,
    ) -> Self {
        // Every exit publishes NZCV. A fallback block reads it.
        let leaving = func.blocks.iter().map(|block| block.id);
        let mut analysis = Analysis {
            func,
            exits,
            copies,
            blocks,
            known: FastHashMap::default(),
            stored_on_entry: leaving.filter(|&id| !exits.has_operations(id)).collect(),
            marked_on_entry: FastHashSet::default(),
        };
        if options.compares_again {
            analysis.find_comparisons(options.has_markers);
        }
        let mut blocks = analysis.find_slot_uses();
        for (block, flags) in &mut blocks {
            flags.known = analysis.known.remove(block).unwrap_or_default();
        }
        Self {
            blocks,
            stored_on_entry: analysis.stored_on_entry,
        }
    }

    /// What the ordinary code of the edge from `block` to `target` stores if the slot
    /// lacks NZCV.
    pub(super) fn edge_store(&self, block: BlockId, target: BlockId) -> EdgeStore {
        let edges = self.blocks.get(&block).map(|flags| &flags.edges);
        edges
            .and_then(|edges| edges.iter().find(|(successor, _)| *successor == target))
            .map_or(EdgeStore::Nzcv, |&(_, store)| store)
    }
}

impl Analysis<'_> {
    fn role(&self, block: BlockId) -> Option<Role> {
        self.copies.and_then(|pages| pages.role(block))
    }

    fn on_entry(&self, block: BlockId) -> Option<&KnownFlags> {
        self.known.get(&block)?.on_entry()
    }

    fn at_end(&self, block: BlockId) -> Option<&KnownFlags> {
        self.known.get(&block)?.end.as_ref()
    }

    /// Find what is known in every block that the entry of the function reaches.
    fn find_comparisons(&mut self, has_markers: bool) {
        // The runtime and the code around the interpreter leave NZCV in the slot.
        let mut entered = FastHashSet::from_iter([self.func.entry]);
        for fallback in self.exits.fallbacks.values() {
            entered.insert(fallback.next_target);
            entered.extend(fallback.alt_target.map(|(_, target)| target));
        }
        let mut predecessors: FastHashMap<BlockId, Vec<BlockId>> = FastHashMap::default();
        for block in &self.func.blocks {
            for successor in block.terminator.successors() {
                predecessors.entry(successor).or_default().push(block.id);
            }
        }
        let mut visits: FastHashMap<BlockId, usize> = FastHashMap::default();
        let mut changed = true;
        while changed {
            changed = false;
            for block in &self.func.blocks {
                let Some(plan) = self.blocks.get(&block.id) else {
                    continue;
                };
                let sources = predecessors.get(&block.id).map_or(&[][..], Vec::as_slice);
                let sources: Vec<BlockId> = sources
                    .iter()
                    .copied()
                    .filter(|source| self.known.contains_key(source))
                    .collect();
                let is_entered = entered.contains(&block.id);
                let count = visits.entry(block.id).or_default();
                if !is_entered && sources.is_empty() || *count == VISITS {
                    continue;
                }
                let entry = self.merge(block.id, &sources, is_entered, has_markers);
                let known = self.known.get(&block.id);
                if known.is_some_and(|known| known.on_entry() == entry.as_ref()) {
                    continue;
                }
                *count += 1;
                // It is always right to have NZCV in the slot.
                let entry = entry.filter(|_| *count < VISITS);
                let changes = FlagChanges::new(block, plan, entry);
                self.known.insert(block.id, changes);
                changed = true;
            }
        }
    }

    /// What is known on entry of `block` from `predecessors`, and from outside if
    /// `is_entered` is set.
    fn merge(
        &self,
        block: BlockId,
        predecessors: &[BlockId],
        is_entered: bool,
        has_markers: bool,
    ) -> Option<KnownFlags> {
        let mut ends = predecessors.iter().map(|&id| self.at_end(id));
        if !is_entered {
            let first = ends.next()?;
            if ends.all(|end| end == first) {
                return first.cloned();
            }
        }
        // The edges around the copies of a loop have code of their own.
        let has_role = |&id: &BlockId| self.role(id).is_some();
        if !has_markers || has_role(&block) || predecessors.iter().any(has_role) {
            return None;
        }
        let mut sources: Vec<FlagSource> = Vec::new();
        for &id in predecessors {
            if let Some(KnownFlags::Comparison(source)) = self.at_end(id)
                && !sources.contains(source)
            {
                sources.push(source.clone());
            }
        }
        let is_suitable = (1..=MARKERS).contains(&sources.len());
        is_suitable.then_some(KnownFlags::Marked(sources))
    }

    /// Find where the slot has to hold NZCV or a marker.
    fn find_slot_uses(&mut self) -> FastHashMap<BlockId, BlockFlags> {
        let blocks = self.func.blocks.iter().rev();
        let flows: Vec<Flow> = blocks.filter_map(|block| self.flow(block)).collect();
        let mut changed = true;
        while changed {
            changed = false;
            for flow in &flows {
                if flow.whole.needed_before(self.ends_stored(flow)) {
                    changed |= self.stored_on_entry.insert(flow.block);
                }
                let is_marked = self.on_entry(flow.block).is_some_and(KnownFlags::is_marked);
                if is_marked && flow.marked.needed_before(self.ends_marked(flow)) {
                    changed |= self.marked_on_entry.insert(flow.block);
                }
            }
        }
        let results = flows.iter().map(|flow| (flow.block, self.results(flow)));
        results.collect()
    }

    /// The results for the block of `flow`, without what is known.
    fn results(&self, flow: &Flow) -> BlockFlags {
        let mut stored = vec![self.ends_stored(flow); flow.operations.len() + 1];
        for (index, operation) in flow.operations.iter().enumerate().rev() {
            stored[index] = operation.needed_before(stored[index + 1]);
        }
        let successors = flow.successors.iter();
        let edges = successors.map(|&target| (target, self.edge_store(flow, target)));
        BlockFlags {
            stored,
            known: FlagChanges::default(),
            edges: edges.collect(),
            used_at_end: flow.tests_condition || self.count_stores(flow) != 0,
        }
    }

    fn flow(&self, block: &SmirBlock) -> Option<Flow> {
        let plan = self.blocks.get(&block.id)?;
        let known = self.known.get(&block.id);
        let (mut operations, mut marked) = (Vec::new(), Vec::new());
        for (index, op) in block.ops.iter().enumerate() {
            let known = known.and_then(|known| known.before(index));
            let replaces = plan.replaces_nzcv(index, &op.kind);
            // A translation from the guard of a loop is always valid.
            let has_pin = self
                .copies
                .is_some_and(|pages| pages.stream(block.id, index).is_some());
            let needs = !has_pin && plan.needs_slot(index, &op.kind, known);
            operations.push(SlotUse { needs, replaces });
            let needs = !has_pin && may_exit(&op.kind) && known.is_some_and(KnownFlags::is_marked);
            marked.push(SlotUse { needs, replaces });
        }
        let successors = block.terminator.successors();
        // The guard of a loop has no code for NZCV.
        let is_guard = matches!(self.role(block.id), Some(Role::Guard(_)));
        let end = self.at_end(block.id).filter(|_| !is_guard);
        let compares = end.is_some_and(|end| end.comparison().is_some());
        let tests_condition = matches!(
            &block.terminator,
            Terminator::CondBranch { cond, .. } if plan.reads_condition(cond)
        );
        let mut edges = successors.iter().map(|&target| (block.id, target));
        let leaves = edges.any(|edge| self.exits.edges.contains_key(&edge));
        Some(Flow {
            block: block.id,
            whole: SlotUse::of_all(&operations),
            operations,
            marked: SlotUse::of_all(&marked),
            ends_stored: terminator_exits(&block.terminator)
                || end.is_none() && leaves
                || !compares && tests_condition,
            ends_marked: end.is_some_and(KnownFlags::is_marked) && leaves,
            compares,
            is_known: end.is_some(),
            tests_condition,
            successors,
        })
    }

    /// What the ordinary code of the edge from the block of `flow` to `target` stores.
    /// Behind the end of an iteration, code that runs rarely leads to the guard of the
    /// loop.
    fn edge_store(&self, flow: &Flow, target: BlockId) -> EdgeStore {
        let end = self.at_end(flow.block);
        let passes_marker = |block: BlockId| self.on_entry(block) == end;
        let needs_nzcv = |block: BlockId| {
            self.stored_on_entry.contains(&block)
                || self.marked_on_entry.contains(&block) && !passes_marker(block)
        };
        let copy = match (self.copies, self.role(target)) {
            (Some(pages), Some(Role::Step(index))) => {
                let found = &pages.loops[index];
                Some((found.fast, found.guard))
            }
            (Some(pages), Some(Role::Wait(index))) => {
                let found = &pages.loops[index];
                Some((found.slow, found.guard))
            }
            _ => None,
        };
        let needs = match copy {
            Some((head, guard)) => needs_nzcv(head) || !flow.is_known && needs_nzcv(guard),
            None => needs_nzcv(target),
        };
        if !needs {
            return EdgeStore::Nothing;
        }
        let sources = match self.on_entry(target) {
            Some(KnownFlags::Marked(sources)) if !self.stored_on_entry.contains(&target) => sources,
            _ => return EdgeStore::Nzcv,
        };
        let comparison = end.and_then(KnownFlags::comparison);
        let marker = sources.iter().position(|source| Some(source) == comparison);
        marker.map_or(EdgeStore::Nzcv, EdgeStore::Marker)
    }

    /// The number of edges at the end of `flow` that store NZCV.
    fn count_stores(&self, flow: &Flow) -> usize {
        let successors = flow.successors.iter();
        successors
            .filter(|&&target| self.edge_store(flow, target) == EdgeStore::Nzcv)
            .count()
    }

    /// Whether the slot has to hold NZCV before the terminator. An edge stores NZCV
    /// itself if it can and another one does without.
    fn ends_stored(&self, flow: &Flow) -> bool {
        let count = self.count_stores(flow);
        flow.ends_stored || count != 0 && (!flow.compares || count == flow.successors.len())
    }

    /// Whether the slot has to hold NZCV or a marker before the terminator.
    fn ends_marked(&self, flow: &Flow) -> bool {
        let end = self.at_end(flow.block);
        let mut successors = flow.successors.iter();
        flow.ends_marked
            || end.is_some_and(KnownFlags::is_marked)
                && successors.any(|target| {
                    self.marked_on_entry.contains(target) && self.on_entry(*target) == end
                })
    }
}

impl BlockPlan {
    /// Whether operation `index`, which is `kind`, needs NZCV from before it in the
    /// slot, although its code can use `known`.
    fn needs_slot(&self, index: usize, kind: &OpKind, known: Option<&KnownFlags>) -> bool {
        let exits = may_exit(kind) && (known.is_none() || runs_in_cpu(kind));
        let tests_condition = matches!(
            kind,
            OpKind::TestCondition { .. }
                | OpKind::SetCC { .. }
                | OpKind::CMove { .. }
                | OpKind::Select { .. }
        ) && !self.registers.sources(index).contains(&NZCV);
        let compares = known.is_some_and(|known| known.comparison().is_some());
        exits || self.reads_nzcv(index, kind) && !(compares && tests_condition)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::abi::aarch64::A64FallbackBlock;
    use crate::ir::FunctionBuilder;
    use crate::ir::flags::FlagUpdate;
    use crate::ir::types::{
        Address, ArchReg, ArmReg, Condition, FpPrecision, FunctionId, MemWidth, OpWidth,
        SignExtend, SrcOperand,
    };
    use crate::lower::cross::arm::aarch64::x86_64::region::RegionPlan;

    const W64: OpWidth = OpWidth::W64;
    const LINKED: FlagOptions = FlagOptions {
        compares_again: true,
        has_markers: true,
    };

    fn x(number: u8) -> VReg {
        VReg::Arch(ArchReg::Arm(ArmReg::X(number)))
    }

    /// `cmp register, #0`
    fn compare(register: u8) -> OpKind {
        OpKind::Cmp {
            src1: x(register),
            src2: SrcOperand::Imm(0),
            width: W64,
        }
    }

    /// `fcmp d0, d1`, which nothing repeats.
    fn compare_floats() -> OpKind {
        let vector = |number| VReg::Arch(ArchReg::Arm(ArmReg::V(number)));
        OpKind::FCmp {
            src1: vector(0),
            src2: vector(1),
            precision: FpPrecision::F64,
            signaling: false,
        }
    }

    fn load() -> OpKind {
        OpKind::Load {
            dst: x(9),
            addr: Address::Direct(x(10)),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        }
    }

    fn add_one(register: u8) -> OpKind {
        OpKind::Add {
            dst: x(register),
            src1: x(register),
            src2: SrcOperand::Imm(1),
            width: W64,
            flags: FlagUpdate::None,
        }
    }

    fn replace(register: u8) -> OpKind {
        OpKind::Mov {
            dst: x(register),
            src: SrcOperand::Reg(x(11)),
            width: W64,
        }
    }

    fn set_if_equal() -> OpKind {
        OpKind::SetCC {
            dst: x(12),
            cond: Condition::Eq,
            width: W64,
        }
    }

    /// The operations of `ccmp register, #0, #4, ne`, with temporaries from `first` on.
    fn compare_if_not_equal(register: u8, first: u32) -> Vec<OpKind> {
        let [tested, result, compared, selected] = [0, 1, 2, 3].map(|id| VReg::virt(first + id));
        let copy = |dst, src| OpKind::Mov {
            dst,
            src: SrcOperand::Reg(src),
            width: W64,
        };
        vec![
            OpKind::TestCondition {
                dst: tested,
                cond: Condition::Ne,
            },
            OpKind::Sub {
                dst: result,
                src1: x(register),
                src2: SrcOperand::Imm(0),
                width: W64,
                flags: FlagUpdate::All,
            },
            copy(compared, NZCV),
            OpKind::Select {
                dst: selected,
                cond: tested,
                src_true: compared,
                src_false: VReg::Imm(4 << 28),
                width: W64,
            },
            copy(NZCV, selected),
        ]
    }

    /// The end of a block.
    enum End {
        To(u32),
        /// A test of NZCV.
        IfEqual(u32, u32),
        /// A test of a register.
        If(u32, u32),
        Return,
    }

    /// The plan for blocks with the numbers 0 to n.
    fn plan_with(
        blocks: Vec<(Vec<OpKind>, End)>,
        options: FlagOptions,
        edges: &HashMap<(BlockId, BlockId), u64>,
        fallbacks: &HashMap<BlockId, A64FallbackBlock>,
    ) -> FlagPlan {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        for _ in 1..blocks.len() {
            builder.create_block(0);
        }
        for (index, (operations, end)) in (0..).zip(blocks) {
            builder.switch_to_block(BlockId(index));
            for kind in operations {
                builder.push_op(0, kind);
            }
            let condition = VReg::virt(100 + index);
            let branch = |cond, first, second| Terminator::CondBranch {
                cond,
                true_target: BlockId(first),
                false_target: BlockId(second),
            };
            let terminator = match end {
                End::To(target) => Terminator::Branch {
                    target: BlockId(target),
                },
                End::IfEqual(first, second) => {
                    let test = OpKind::TestCondition {
                        dst: condition,
                        cond: Condition::Eq,
                    };
                    builder.push_op(0, test);
                    branch(condition, first, second)
                }
                End::If(first, second) => branch(x(13), first, second),
                End::Return => Terminator::Return { values: vec![] },
            };
            builder.set_terminator(terminator);
        }
        let exits = Exits {
            blocks: &HashMap::new(),
            edges,
            fallbacks,
        };
        RegionPlan::new(&builder.finish(), &exits, None, options).flags
    }

    fn plan(blocks: Vec<(Vec<OpKind>, End)>) -> FlagPlan {
        plan_with(blocks, LINKED, &HashMap::new(), &HashMap::new())
    }

    /// The plan for a block with `operations`. The next block replaces NZCV.
    fn plan_of(operations: Vec<OpKind>) -> BlockFlags {
        let next = (vec![compare(8)], End::Return);
        let mut plan = plan(vec![(operations, End::To(1)), next]);
        plan.blocks.remove(&BlockId(0)).expect("the block")
    }

    fn is_marked_on_entry(plan: &FlagPlan, block: u32) -> bool {
        let known = plan.blocks[&BlockId(block)].known_before(0);
        known.is_some_and(KnownFlags::is_marked)
    }

    fn stores(plan: &FlagPlan, edges: &[(u32, u32)]) -> Vec<EdgeStore> {
        let edges = edges.iter();
        edges
            .map(|&(from, to)| plan.edge_store(BlockId(from), BlockId(to)))
            .collect()
    }

    #[test]
    fn an_exit_compares_again_as_long_as_the_operands_are_there() {
        let flags = plan_of(vec![compare(1), load(), add_one(1), load()]);
        let known = [1, 2, 3, 4].map(|index| {
            assert!(!flags.stored_before(index), "before operation {index}");
            flags.comparison_before(index).expect("a comparison")
        });
        assert_eq!(known[0], known[1]);
        assert_ne!(known[1], known[2]);
        assert_eq!(known[2], known[3]);

        // The second load needs NZCV, so the slot has it from the comparison on.
        let flags = plan_of(vec![compare(1), load(), replace(1), load()]);
        for index in 1..=3 {
            assert!(flags.stored_before(index), "before operation {index}");
            assert_eq!(flags.known_before(index), None);
        }
        assert!(!flags.stored_before(0) && !flags.stored_before(4));

        let flags = plan_of(vec![compare_floats(), load()]);
        assert!(flags.stored_before(1) && !flags.stored_before(2));
    }

    #[test]
    fn a_test_of_a_condition_compares_again_and_other_uses_need_the_slot() {
        let flags = plan_of(vec![compare(1), load(), set_if_equal()]);
        assert!(!flags.stored_before(2));
        let add_carry = OpKind::Adc {
            dst: x(12),
            src1: x(12),
            src2: SrcOperand::Imm(0),
            width: W64,
            flags: FlagUpdate::None,
        };
        let flags = plan_of(vec![compare(1), load(), add_carry]);
        assert!(flags.stored_before(2));
    }

    /// The CPU takes NZCV from the slot, and may leave another one there.
    #[test]
    fn an_instruction_in_the_cpu_needs_nzcv_in_the_slot() {
        let execute = OpKind::ArmRuntime(ArmRuntimeOp::Execute {
            raw: 0xd503_201f,
            target: None,
        });
        let flags = plan_of(vec![compare(1), execute, load()]);
        assert!(flags.stored_before(1) && flags.stored_before(2));
        assert_eq!(flags.known.before(2), None);
    }

    #[test]
    fn code_without_links_stores_nzcv_for_every_exit() {
        let blocks = vec![
            (vec![compare(1), load()], End::To(1)),
            (vec![compare(8)], End::Return),
        ];
        let plan = plan_with(
            blocks,
            FlagOptions::default(),
            &HashMap::new(),
            &HashMap::new(),
        );
        assert!(plan.blocks[&BlockId(0)].stored_before(1));
    }

    #[test]
    fn markers_tell_the_comparisons_of_a_loop_head_apart() {
        let plan = plan(vec![
            (vec![compare(1)], End::To(1)),
            (vec![load(), compare(2)], End::IfEqual(1, 2)),
            (vec![compare(8)], End::Return),
        ]);
        let [outside, back] = [EdgeStore::Marker(0), EdgeStore::Marker(1)];
        assert_eq!(
            stores(&plan, &[(0, 1), (1, 1), (1, 2)]),
            [outside, back, EdgeStore::Nothing]
        );
        assert!(is_marked_on_entry(&plan, 1));
        let head = &plan.blocks[&BlockId(1)];
        assert_eq!(head.comparison_before(0), None);
        assert!(head.comparison_before(2).is_some());
    }

    #[test]
    fn edges_without_a_comparison_store_nzcv_for_a_head_with_markers() {
        let head = || (vec![load(), compare(2)], End::IfEqual(1, 2));
        let end = || (vec![compare(8)], End::Return);
        let found = plan(vec![(vec![compare_floats()], End::To(1)), head(), end()]);
        assert_eq!(
            stores(&found, &[(0, 1), (1, 1)]),
            [EdgeStore::Nzcv, EdgeStore::Marker(0)]
        );
        // The runtime enters the first block with NZCV in the slot.
        let found = plan(vec![
            (vec![load(), compare(2)], End::IfEqual(0, 1)),
            (vec![compare(8)], End::Return),
        ]);
        assert_eq!(stores(&found, &[(0, 0)]), [EdgeStore::Marker(0)]);
        assert!(is_marked_on_entry(&found, 0));
        // So does the interpreter with the block behind its instruction.
        let fallback = A64FallbackBlock {
            guest_pc: 0,
            next_pc: 4,
            next_target: BlockId(1),
            alt_target: None,
        };
        let blocks = vec![
            (vec![compare(1)], End::If(1, 2)),
            (vec![load(), compare(8)], End::Return),
            (vec![], End::To(1)),
        ];
        let fallbacks = HashMap::from([(BlockId(2), fallback)]);
        let found = plan_with(blocks, LINKED, &HashMap::new(), &fallbacks);
        assert!(is_marked_on_entry(&found, 1));
        assert_eq!(
            stores(&found, &[(0, 1), (0, 2)]),
            [EdgeStore::Marker(0), EdgeStore::Nzcv]
        );
    }

    #[test]
    fn a_head_that_tests_a_condition_has_nzcv_in_the_slot() {
        for first in [set_if_equal(), replace(1)] {
            let plan = plan(vec![
                (vec![compare(1)], End::To(1)),
                (vec![first, load(), compare(2)], End::IfEqual(1, 2)),
                (vec![compare(8)], End::Return),
            ]);
            assert_eq!(
                stores(&plan, &[(0, 1), (1, 1)]),
                [EdgeStore::Nzcv, EdgeStore::Nzcv]
            );
        }
    }

    #[test]
    fn a_marker_passes_through_blocks_that_keep_nzcv() {
        let plan = plan(vec![
            (vec![compare(1)], End::To(1)),
            (vec![], End::If(2, 3)),
            (vec![compare(2)], End::To(1)),
            (vec![load(), compare(8)], End::Return),
        ]);
        assert_eq!(
            stores(&plan, &[(0, 1), (2, 1), (1, 2), (1, 3)]),
            [
                EdgeStore::Marker(0),
                EdgeStore::Marker(1),
                EdgeStore::Nothing,
                EdgeStore::Nothing
            ]
        );
        assert!(is_marked_on_entry(&plan, 3));
    }

    #[test]
    fn an_edge_with_a_budget_needs_what_its_exit_looks_for() {
        let edges = HashMap::from([((BlockId(1), BlockId(1)), 0)]);
        let plan = |first: OpKind, inside: Vec<OpKind>| {
            let blocks = vec![
                (vec![first], End::To(1)),
                (inside, End::If(1, 2)),
                (vec![compare(8)], End::Return),
            ];
            plan_with(blocks, LINKED, &edges, &HashMap::new())
        };
        // The loop keeps the comparison, so only the exit needs NZCV.
        let found = plan(compare(1), vec![]);
        assert_eq!(stores(&found, &[(0, 1)]), [EdgeStore::Nothing]);
        assert!(!found.blocks[&BlockId(1)].stored_before(0));
        // It changes the operand in each iteration.
        let found = plan(compare(1), vec![add_one(1)]);
        assert_eq!(stores(&found, &[(0, 1)]), [EdgeStore::Nzcv]);
        let found = plan(compare_floats(), vec![]);
        assert_eq!(stores(&found, &[(0, 1)]), [EdgeStore::Nzcv]);
    }

    #[test]
    fn a_conditional_comparison_keeps_the_one_before_it() {
        let chain = |first: OpKind, length: u32| {
            let mut operations = vec![first];
            for index in 0..length {
                operations.extend(compare_if_not_equal(2, 10 * index));
            }
            let end = operations.len();
            operations.push(load());
            let flags = plan_of(operations);
            (
                flags.stored_before(end),
                flags.comparison_before(end).cloned(),
            )
        };
        let (is_stored, known) = chain(compare(1), 1);
        assert!(!is_stored);
        assert_ne!(known, chain(compare(3), 1).1);
        assert_ne!(known, chain(compare(2), 0).1);
        assert!(chain(compare_floats(), 1).0);
        // An exit would have too much code for a longer chain.
        assert!(!chain(compare(1), 3).0);
        assert!(chain(compare(1), 4).0);
    }
}
