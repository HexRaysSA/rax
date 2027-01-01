//! Compiles the instructions reachable from an entry PC into one native
//! function with a block for every branch target.

use std::cell::Cell;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::{Arc, OnceLock};

use rax_model_riscv::{Insn, RiscVConfig, Xlen};
use rax_smir::ir::types::{ArchReg, BlockId, FunctionId, OpId, RiscVReg, VReg};
use rax_smir::ir::{CallingConv, SmirBlock, SmirFunction, Terminator};
use rax_smir::lift::{ControlFlow, LiftResult};
#[cfg(target_arch = "aarch64")]
use rax_smir::lower::cross::riscv::aarch64::RiscVAarch64Lowerer as HostLowerer;
use rax_smir::lower::cross::riscv::region::{RiscVCallout, RiscVRegionExits};
#[cfg(target_arch = "x86_64")]
use rax_smir::lower::cross::riscv::x86_64::RiscVX86_64Lowerer as HostLowerer;
use rax_smir::lower::{LowerError, SmirLowerer};
use rax_smir::optimize::moving_objects::accesses_through;
use rax_smir::optimize::{OptLevel, RegionContract, arrange_blocks, optimize_region};
use rax_smir::runtime::executable_memory::ExecutableMemory;
use rax_smir::runtime::page_changes::{ChangeCosts, ComparedPages, ScatteredAccesses};

use super::executed::Executed;
use super::helpers::Callout;
use super::plan::{Plan, Planner, completes_in_parts};
use super::source::{CodeReader, Source};
use super::{calls, csr, plan};

/// Not a legal `vtype`: the code of a region does not expect a value.
const ANY_VTYPE: u64 = u64::MAX;

/// What a change of the page costs a hart on an AArch64 host. To compile an instruction
/// takes 3 to 4 us there, the time of about 1024 changes.
const CHANGE_COSTS: ChangeCosts = ChangeCosts {
    insns_per_change: 512,
    changes_per_compiled_insn: 1024,
};

fn integer_register(number: usize) -> VReg {
    VReg::Arch(ArchReg::RiscV(RiscVReg::X(number as u8)))
}

/// What a region can contain.
#[derive(Clone, Copy, Debug)]
pub(super) struct Limits<'a> {
    pub instructions: usize,
    /// Retirement is bounded at block entries, so a block's size is also the
    /// number of instructions that may remain for the interpreter.
    pub block_instructions: usize,
    /// Instructions of the largest procedure that a call adds to the region.
    /// Calls of larger ones leave it.
    pub procedure: usize,
    /// Leave out the targets of branches and returns that were not executed.
    pub executed: Option<&'a Executed>,
    /// The code can be replaced after more observation, when the hart spends
    /// much time in it.
    pub provisional: bool,
}

impl Limits<'_> {
    pub const REGION: Self = Self {
        instructions: 512,
        block_instructions: 32,
        procedure: Self::ANY_PROCEDURE,
        executed: None,
        provisional: false,
    };
    /// Instructions of a region that the hart often left for another one. Code
    /// that stays in its region gains nothing from a larger one, whose
    /// procedures share the host registers.
    pub const JOINED_INSTRUCTIONS: usize = 1024;
    pub const SINGLE: Self = Self {
        instructions: 1,
        block_instructions: 1,
        procedure: Self::ANY_PROCEDURE,
        executed: None,
        provisional: false,
    };
    const ANY_PROCEDURE: usize = usize::MAX;

    fn admits_any_procedure(&self) -> bool {
        self.procedure == Self::ANY_PROCEDURE
    }

    fn is_executed(&self, pc: u64) -> bool {
        self.executed.is_none_or(|executed| executed.contains(pc))
    }

    /// The sides of a conditional branch that belong to the region.
    fn sides(&self, targets: [u64; 2]) -> impl Iterator<Item = u64> {
        let keep = targets.map(|target| self.is_executed(target));
        // Without either, nothing is known about the branch.
        let keep = if keep == [false; 2] { [true; 2] } else { keep };
        targets
            .into_iter()
            .zip(keep)
            .filter_map(|(target, keep)| keep.then_some(target))
    }
}

/// Position of an instruction inside its block.
#[derive(Clone, Copy)]
pub(super) struct Position {
    pc: u64,
    /// Instructions before it in the block. The block's own count is added to
    /// `retired_count` only when the block completes.
    pub preceding: u32,
    /// Size in bytes.
    pub length: u8,
    /// The interpreter raises a fault of the instruction.
    pub replay_faults: bool,
    /// The generated code of the instruction has at most one memory access.
    pub is_single: bool,
}

/// What the code of a region depends on besides its instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Variant {
    pub level: OptLevel,
    config: RiscVConfig,
    translates: bool,
    /// `vtype` that the code may require at its entry.
    entry_vtype: u64,
    /// Whether the code works without NaN-boxed values at its entry and in
    /// rounding modes that the host lacks.
    unknown_floats: bool,
    /// Whether loads that decide a branch expect their host address.
    expects_distances: bool,
    /// Whether another compilation would gain nothing: no call leaves the region
    /// because of the size of its procedure, and no jump has a target that is
    /// only guessed from few executions.
    complete: bool,
}

impl Variant {
    fn accepts(&self, vtype: u64) -> bool {
        self.entry_vtype == ANY_VTYPE || self.entry_vtype == vtype
    }

    /// Whether this code serves where `wanted` would be compiled.
    pub fn covers(&self, wanted: &Self) -> bool {
        self.level == wanted.level
            && self.config == wanted.config
            && self.translates == wanted.translates
            && self.accepts(wanted.entry_vtype)
            && (self.unknown_floats || !wanted.unknown_floats)
            && self.expects_distances == wanted.expects_distances
            && (self.complete || !wanted.complete)
    }
}

/// Compiled code and what the runtime needs to enter it and to interpret its
/// exits. No hart owns it, see [`super::shared`].
pub(super) struct Code {
    executable: ExecutableMemory,
    size: usize,
    entry_offset: usize,
    pub entry_pc: u64,
    /// Instructions of the entry block, the least budget that makes progress.
    pub entry_instructions: u64,
    positions: Box<[Position]>,
    /// The instructions that access memory, by PC. Native code can leave before
    /// them, and the runtime then executes them without another decode.
    accesses: Box<[(u64, Insn)]>,
    /// The accesses that look at the last page of their base register first.
    pub compared_pages: ComparedPages,
    /// Generated code refers to these by address.
    #[allow(clippy::redundant_allocation)]
    _callouts: Box<[Box<Callout>]>,
    pub source: Source,
    pub variant: Variant,
}

impl Code {
    /// Bytes of generated code.
    pub fn size(&self) -> usize {
        self.size
    }

    pub fn entry_offset(&self) -> usize {
        self.entry_offset
    }

    /// Addresses of the instructions.
    pub fn instructions(&self) -> impl Iterator<Item = u64> {
        self.positions.iter().map(|position| position.pc)
    }

    pub fn executable(&self) -> &ExecutableMemory {
        &self.executable
    }

    /// Host address that a chained exit jumps to.
    pub fn entry_address(&self) -> u64 {
        self.executable.as_ptr() as u64
    }

    /// The instruction at `pc`.
    pub fn position(&self, pc: u64) -> Option<Position> {
        let index = self
            .positions
            .binary_search_by_key(&pc, |position| position.pc)
            .ok()?;
        Some(self.positions[index])
    }

    /// The instruction at `pc` if it accesses memory.
    pub fn memory_access(&self, pc: u64) -> Option<Insn> {
        let index = self
            .accesses
            .binary_search_by_key(&pc, |(pc, _)| *pc)
            .ok()?;
        Some(self.accesses[index].1)
    }
}

/// Code that a hart can enter.
pub(super) struct Region {
    pub code: Arc<Code>,
    /// Physical address of every run of the source.
    pub physical: Box<[u64]>,
    /// Code generation at which the source bytes were last compared.
    pub compared: Cell<u64>,
    /// Entries with another `vtype` that the code refused.
    refusals: Cell<u32>,
    /// Entries with a suitable `vtype` that the code refused.
    float_refusals: Cell<u32>,
    /// Earlier compilations of the region for other values of `vtype`.
    specializations: u32,
    /// How often [`sample`](Self::sample) found the hart in the region.
    samples: Cell<u32>,
    /// The samples after which the hart soon entered another region.
    departures: Cell<u32>,
    /// Whether the hart now wants other code than this at the same place.
    is_outdated: Cell<bool>,
}

impl Region {
    /// Entries refused for one reason before the region is compiled again.
    const MAX_REFUSALS: u32 = 4;
    /// Samples after which the time in the region justifies another
    /// compilation with all procedures that it calls and the usual targets of
    /// its jumps.
    pub const HOT_SAMPLES: u32 = 32;

    /// Use `code`, whose source runs are at the addresses in `physical`.
    pub fn new(code: Arc<Code>, physical: Box<[u64]>, specializations: u32) -> Box<Self> {
        debug_assert_eq!(code.source.runs.len(), physical.len());
        Box::new(Self {
            code,
            physical,
            compared: Cell::new(0),
            refusals: Cell::new(0),
            float_refusals: Cell::new(0),
            specializations,
            samples: Cell::new(0),
            departures: Cell::new(0),
            is_outdated: Cell::new(false),
        })
    }

    /// Have the region compiled again before its next entry.
    pub fn outdate(&self) {
        self.is_outdated.set(true);
    }

    fn accepts(&self, vtype: u64) -> bool {
        self.code.variant.accepts(vtype)
    }

    /// Whether the code is still mapped to the same physical pages and, with
    /// `compare`, still has the same bytes.
    pub fn is_current(&self, reader: &mut CodeReader<'_>, compare: bool) -> bool {
        let runs = &self.code.source.runs;
        runs.iter().zip(&self.physical).all(|(run, &physical)| {
            reader.physical(run.address) == Some(physical) && (!compare || run.matches(reader))
        })
    }

    /// Note that the code did not execute anything when entered with `vtype`.
    pub fn refuse(&self, vtype: u64) {
        let refusals = if self.accepts(vtype) {
            &self.float_refusals
        } else {
            &self.refusals
        };
        refusals.set(refusals.get().saturating_add(1));
    }

    /// Whether registers without a NaN-boxed value, or a rounding mode that the
    /// host lacks, stopped several entries. The first instruction may have left
    /// for another reason, which costs one more compilation.
    fn needs_unknown_floats(&self) -> bool {
        self.float_refusals.get() >= Self::MAX_REFUSALS && !self.code.variant.unknown_floats
    }

    fn is_refused(&self, vtype: u64) -> bool {
        self.refusals.get() >= Self::MAX_REFUSALS && !self.accepts(vtype)
            || self.needs_unknown_floats()
    }

    /// Note that the hart was in the region at a moment that does not depend on
    /// the code, and whether it jumped to another region soon after that.
    pub fn sample(&self, departs: bool) {
        self.samples.set(self.samples.get().saturating_add(1));
        self.departures
            .set(self.departures.get().saturating_add(departs.into()));
    }

    /// Whether the hart usually stays only for few instructions, because the
    /// code that it runs is spread over several regions.
    pub fn is_left_often(&self) -> bool {
        self.departures.get() > self.samples.get() / 2
    }

    #[cfg(test)]
    pub fn is_complete(&self) -> bool {
        self.code.variant.complete
    }

    fn is_hot(&self) -> bool {
        self.samples.get() >= Self::HOT_SAMPLES
    }

    /// Whether the region should be compiled again before an entry with `vtype`.
    pub fn is_unsuitable(&self, vtype: u64) -> bool {
        self.is_refused(vtype)
            || self.is_hot() && !self.code.variant.complete
            || self.is_outdated.get()
    }
}

pub(super) struct Planned {
    pub insn: Insn,
    pub plan: Plan,
}

impl Planned {
    fn is_callout(&self) -> bool {
        matches!(self.plan, Plan::Callout { .. })
    }
}

/// Decoded instructions and block entries of a region.
pub(super) struct Graph {
    entry: u64,
    pub mask: u64,
    pub instructions: BTreeMap<u64, Planned>,
    leaders: BTreeSet<u64>,
    /// Likely targets of indirect jumps, by the PC of the jump.
    jump_targets: BTreeMap<u64, Vec<u64>>,
    /// Procedures of calls that the search did not follow yet.
    called: Vec<u64>,
    /// Whether a call leaves the region because of the size of its procedure.
    omits_procedure: bool,
}

impl Graph {
    fn new(entry: u64, mask: u64) -> Self {
        Self {
            entry,
            mask,
            instructions: BTreeMap::new(),
            leaders: BTreeSet::from([entry]),
            jump_targets: BTreeMap::new(),
            called: Vec::new(),
            omits_procedure: false,
        }
    }

    /// The instruction `insn` at `pc` alone.
    fn single(pc: u64, mask: u64, planned: Planned) -> Self {
        Self {
            instructions: BTreeMap::from([(pc, planned)]),
            ..Self::new(pc, mask)
        }
    }

    /// Add the code of `procedure`.
    fn absorb(&mut self, procedure: Self) {
        for (pc, planned) in procedure.instructions {
            match self.instructions.entry(pc) {
                Entry::Vacant(entry) => {
                    entry.insert(planned);
                }
                Entry::Occupied(_) => {
                    self.leaders.insert(pc);
                }
            }
        }
        self.leaders.extend(procedure.leaders);
        self.called.extend(procedure.called);
    }

    /// Whether the region contains vector instructions, the only ones whose
    /// code can depend on `vtype`.
    fn reads_vtype(&self) -> bool {
        self.instructions.values().any(|planned| {
            let raw = planned.insn.raw;
            let width = raw >> 12 & 0b111;
            match raw & 0x7f {
                // OP-V and OP-VE.
                0x57 | 0x77 => true,
                // LOAD-FP and STORE-FP, whose other widths are scalar.
                0x07 | 0x27 => !(1..=4).contains(&width),
                // Vendor instructions.
                0x0b | 0x2b | 0x5b | 0x7b => true,
                _ => false,
            }
        })
    }

    pub fn next(&self, pc: u64, insn: &Insn) -> u64 {
        pc.wrapping_add(u64::from(insn.len)) & self.mask
    }
}

/// Compiles regions for one hart configuration.
pub(super) struct RegionCompiler {
    config: RiscVConfig,
    translates: bool,
    /// Value of `vtype` that regions are compiled for. They check it when they
    /// depend on it.
    entry_vtype: u64,
    /// Whether the next region must not expect NaN-boxed values and a rounding
    /// mode of the host at its entry.
    unknown_floats: bool,
    /// Whether loads of the next regions expect their host address.
    expects_distances: bool,
    /// Whether accesses look at the last page of their base register before they use
    /// the fast TLB.
    ///
    /// Only AArch64 hosts gain from that. An x86-64 host compares the tag of an entry
    /// in memory, so that both ways differ by two instructions, and programs took 1 to
    /// 4 % more cycles. That was measured below Rosetta only.
    looks_at_recent_pages: bool,
    /// Accesses that change their page too often to look at the last one first.
    pub scattered: ScatteredAccesses,
    /// Numbers of the integer registers whose page changed at many arrivals at the
    /// entry of the next region.
    moving: Vec<usize>,
    /// Earlier compilations of the next region for other values.
    specializations: u32,
    /// Instructions the host lowerer refused. The runtime executes them.
    unlowerable: HashSet<u32>,
    /// Procedures that exceeded [`Limits::procedure`]. The code there can have
    /// changed since, so this is a guess.
    large_procedures: HashSet<u64>,
}

impl RegionCompiler {
    const MAX_LARGE_PROCEDURES: usize = 4096;

    pub fn new(config: RiscVConfig, translates: bool) -> Self {
        Self {
            config,
            translates,
            entry_vtype: ANY_VTYPE,
            unknown_floats: false,
            expects_distances: false,
            looks_at_recent_pages: cfg!(target_arch = "aarch64"),
            scattered: ScatteredAccesses::new(CHANGE_COSTS),
            moving: Vec::new(),
            specializations: 0,
            unlowerable: HashSet::new(),
            large_procedures: HashSet::new(),
        }
    }

    /// Compile the next region for entry with the hart's current `vtype`.
    /// `replaced` is the unsuitable region that it takes the place of. After
    /// several of them, code for any `vtype` is faster than another attempt.
    pub fn set_entry_vtype(&mut self, vtype: u64, replaced: Option<&Region>) {
        const MAX_SPECIALIZATIONS: u32 = 4;
        self.unknown_floats = replaced.is_some_and(|region| {
            region.code.variant.unknown_floats || region.needs_unknown_floats()
        });
        self.specializations = replaced.map_or(0, |region| {
            region.specializations + u32::from(region.is_refused(vtype))
        });
        self.entry_vtype = if self.specializations < MAX_SPECIALIZATIONS {
            vtype
        } else {
            ANY_VTYPE
        };
    }

    /// Let loads that decide a branch expect the distance between guest and host
    /// addresses of the last access through their base register, or not.
    pub fn set_expected_distances(&mut self, on: bool) {
        self.expects_distances = on;
    }

    /// Look at the last page on this host in any case, except for the accesses of the
    /// instructions at `scattered`.
    #[cfg(test)]
    pub fn use_recent_pages(&mut self, scattered: impl IntoIterator<Item = u64>) {
        self.looks_at_recent_pages = true;
        self.scattered.add(scattered.into_iter().collect());
    }

    /// Tell which integer registers had an address in another page at many arrivals
    /// at the entry of the next region.
    pub fn set_moving_registers(&mut self, numbers: Vec<usize>) {
        self.moving = numbers;
    }

    /// The code that [`compile`](Self::compile) produces next.
    pub fn variant(&self, level: OptLevel, limits: Limits) -> Variant {
        Variant {
            level,
            config: self.config,
            translates: self.translates,
            entry_vtype: self.entry_vtype,
            unknown_floats: self.unknown_floats,
            expects_distances: self.expects_distances,
            complete: !limits.provisional,
        }
    }

    /// Earlier compilations of the next region for other values of `vtype`.
    pub fn specializations(&self) -> u32 {
        self.specializations
    }

    /// Whether the compiler was made for this hart configuration.
    pub fn matches(&self, config: &RiscVConfig, translates: bool) -> bool {
        self.config == *config && self.translates == translates
    }

    /// Compile the code reachable from `entry`, or return `None` when its first
    /// instruction cannot be read ahead of execution.
    pub fn compile(
        &mut self,
        reader: &mut CodeReader<'_>,
        entry: u64,
        level: OptLevel,
        limits: Limits,
    ) -> Option<Code> {
        let mut limits = limits;
        loop {
            let graph = self.discover(reader, entry, limits)?;
            let source = Source::capture(
                graph
                    .instructions
                    .iter()
                    .map(|(&pc, planned)| (pc, &planned.insn)),
            )?;
            match self.lower(graph, source, level, limits) {
                Ok(code) => return Some(code),
                // The frame is too large, or the code for a branch of the host.
                Err(LowerError::StackOverflow { .. } | LowerError::RelocationOutOfRange { .. })
                    if limits.instructions > 1 =>
                {
                    limits.instructions = limits.instructions.div_ceil(2);
                    limits.block_instructions = limits.block_instructions.div_ceil(2);
                }
                Err(error) => {
                    // The interpreter would hide the missing operation.
                    if cfg!(test) {
                        panic!("the region at {entry:#x} does not lower: {error}");
                    }
                    if !self.exclude_unlowerable(reader, entry, level, limits) {
                        return None;
                    }
                }
            }
        }
    }

    /// Compile the instruction `insn` at `pc` alone, without callouts.
    pub fn compile_single(&mut self, pc: u64, insn: Insn, level: OptLevel) -> Option<Code> {
        let mut planner = Planner::new(self.config, self.translates);
        let plan = planner.plan(pc, &insn);
        let Plan::Native { lifted, .. } = &plan else {
            return None;
        };
        // Its accesses can reach devices, which a second execution would read
        // twice.
        let accesses = lifted
            .ops
            .iter()
            .filter(|op| op.kind.reads_memory() || op.kind.writes_memory())
            .count();
        if accesses > 1
            && matches!(
                plan,
                Plan::Native {
                    replay_faults: true,
                    ..
                }
            )
        {
            return None;
        }
        let graph = Graph::single(pc, self.address_mask(), Planned { insn, plan });
        self.lower(graph, Source::default(), level, Limits::SINGLE)
            .ok()
    }

    fn address_mask(&self) -> u64 {
        match self.config.xlen {
            Xlen::Rv32 => u64::from(u32::MAX),
            Xlen::Rv64 => u64::MAX,
        }
    }

    /// Decode from `entry` until `limits` is reached: along the direct edges that
    /// it admits, and then after the calls whose procedures the region contains
    /// up to a return.
    fn discover(
        &mut self,
        reader: &mut CodeReader<'_>,
        entry: u64,
        limits: Limits,
    ) -> Option<Graph> {
        let mut planner = Planner::new(self.config, self.translates);
        let mut graph = Graph::new(entry, self.address_mask());
        let mut pending = VecDeque::from([entry]);
        loop {
            self.follow(&mut graph, &mut planner, reader, pending, limits);
            graph.jump_targets = calls::jump_targets(&graph, limits.executed);
            pending = VecDeque::new();
            for (jump, targets) in &graph.jump_targets {
                if !limits.admits_any_procedure() && calls::is_call(&graph.instructions[jump].insn)
                {
                    graph.called.extend(targets);
                    continue;
                }
                for &target in targets {
                    let is_new =
                        graph.leaders.insert(target) && !graph.instructions.contains_key(&target);
                    if is_new && limits.is_executed(target) {
                        pending.push_back(target);
                    }
                }
            }
            let mut has_grown = false;
            for procedure in std::mem::take(&mut graph.called) {
                has_grown |=
                    self.add_procedure(&mut graph, &mut planner, reader, procedure, limits);
            }
            if pending.is_empty() && !has_grown {
                break;
            }
        }
        (!graph.instructions.is_empty()).then_some(graph)
    }

    /// Add the code of the procedure at `start` unless it is too large. Returns
    /// whether the region has grown.
    fn add_procedure(
        &mut self,
        graph: &mut Graph,
        planner: &mut Planner,
        reader: &mut CodeReader<'_>,
        start: u64,
        limits: Limits,
    ) -> bool {
        if graph.instructions.contains_key(&start) {
            graph.leaders.insert(start);
            return false;
        }
        if !limits.is_executed(start) {
            return false;
        }
        if self.large_procedures.contains(&start) {
            graph.omits_procedure = true;
            return false;
        }
        let mut procedure = Graph::new(start, graph.mask);
        let search = Limits {
            instructions: limits.procedure + 1,
            ..limits
        };
        let pending = VecDeque::from([start]);
        self.follow(&mut procedure, planner, reader, pending, search);
        let size = procedure.instructions.len();
        if size > limits.procedure {
            if self.large_procedures.len() == Self::MAX_LARGE_PROCEDURES {
                self.large_procedures.clear();
            }
            self.large_procedures.insert(start);
            graph.omits_procedure = true;
            return false;
        }
        if size == 0 || graph.instructions.len() + size > limits.instructions {
            return false;
        }
        graph.absorb(procedure);
        true
    }

    /// Decode from every address in `pending` along direct edges.
    fn follow(
        &self,
        graph: &mut Graph,
        planner: &mut Planner,
        reader: &mut CodeReader<'_>,
        mut pending: VecDeque<u64>,
        limits: Limits,
    ) {
        // Breadth first, so a limit keeps the code close to the entry.
        while let Some(start) = pending.pop_front() {
            let mut pc = start;
            loop {
                if graph.instructions.contains_key(&pc) {
                    graph.leaders.insert(pc);
                    break;
                }
                if graph.instructions.len() >= limits.instructions {
                    break;
                }
                let Some(insn) = reader.instruction(&self.config, pc) else {
                    break;
                };
                let plan = if self.unlowerable.contains(&insn.raw) {
                    planner.runtime(&insn)
                } else {
                    planner.plan(pc, &insn)
                };
                let next = graph.next(pc, &insn);
                let mut targets = Vec::with_capacity(2);
                let mut continues = false;
                match &plan {
                    Plan::Callout { falls_through } => {
                        // The callout is a block of its own.
                        graph.leaders.insert(pc);
                        if *falls_through {
                            targets.push(next);
                        }
                    }
                    Plan::Native { lifted, .. } => match lifted.control_flow {
                        ControlFlow::Fallthrough | ControlFlow::NextInsn => continues = true,
                        ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                            let target = target & graph.mask;
                            if !limits.admits_any_procedure() && calls::is_call(&insn) {
                                graph.called.push(target);
                            } else {
                                targets.push(target);
                            }
                        }
                        ControlFlow::CondBranchReg {
                            taken, not_taken, ..
                        } => {
                            let sides = [not_taken & graph.mask, taken & graph.mask];
                            // Other code can still run into a side that is left
                            // out here.
                            graph.leaders.extend(sides);
                            targets.extend(limits.sides(sides));
                        }
                        _ => {}
                    },
                }
                graph.instructions.insert(pc, Planned { insn, plan });
                for target in targets {
                    graph.leaders.insert(target);
                    if !graph.instructions.contains_key(&target) {
                        pending.push_back(target);
                    }
                }
                if !continues {
                    break;
                }
                pc = next;
            }
        }
    }

    /// Find the instructions of the region that do not lower on their own and
    /// remember them. Returns whether there were any.
    fn exclude_unlowerable(
        &mut self,
        reader: &mut CodeReader<'_>,
        entry: u64,
        level: OptLevel,
        limits: Limits,
    ) -> bool {
        let Some(graph) = self.discover(reader, entry, limits) else {
            return false;
        };
        let known = self.unlowerable.len();
        for (pc, planned) in graph.instructions {
            if planned.is_callout() {
                continue;
            }
            let raw = planned.insn.raw;
            let single = Graph::single(pc, graph.mask, planned);
            if self
                .lower(single, Source::default(), level, Limits::SINGLE)
                .is_err()
            {
                self.unlowerable.insert(raw);
            }
        }
        self.unlowerable.len() > known
    }

    fn lower(
        &mut self,
        graph: Graph,
        source: Source,
        level: OptLevel,
        limits: Limits,
    ) -> Result<Code, LowerError> {
        let entry_pc = graph.entry;
        let mut variant = self.variant(level, limits);
        if !graph.reads_vtype() {
            variant.entry_vtype = ANY_VTYPE;
        }
        let guesses_jumps = calls::guesses_jumps(&graph);
        variant.complete = !limits.provisional || !graph.omits_procedure && !guesses_jumps;
        let recursive_calls = if HostLowerer::REMEMBERS_CALLS {
            calls::recursive_calls(&graph, limits.executed)
        } else {
            HashMap::new()
        };
        let mut builder = BlockBuilder::new(graph, limits.block_instructions);
        builder.build()?;
        let observed_jumps = if variant.complete {
            HashMap::new()
        } else {
            std::mem::take(&mut builder.indirect_jumps)
        };
        let BlockBuilder {
            blocks,
            counts,
            return_pcs,
            mut positions,
            mut accesses,
            callouts,
            callout_insns,
            exits,
            ..
        } = builder;
        let mode_changes = callout_insns
            .iter()
            .filter_map(|(id, insn)| Some((*id, csr::mode_change(insn)?)))
            .collect();
        let csr_accesses = callout_insns
            .into_iter()
            .filter_map(|(id, insn)| {
                let access = csr::access(&insn, &self.config, self.translates)?;
                Some((id, access))
            })
            .collect();

        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), entry_pc);
        function.blocks = blocks;
        function
            .refresh_guest_range()
            .map_err(|why| LowerError::UnsupportedOp { op: why.into() })?;
        function.calling_convention = CallingConv::RiscVStd;
        function.attrs.precise_memory_exits = true;
        function.attrs.yield_backward_edges = true;
        optimize(&mut function, &exits, &recursive_calls, level);

        let entry_instructions = counts.get(&BlockId(0)).copied().unwrap_or(1);
        let backedges = backedges(&function);
        let mut lowerer = HostLowerer::new();
        lowerer.set_return_pcs(return_pcs);
        lowerer.set_fast_tlb(true);
        lowerer.set_expected_distances(variant.expects_distances);
        if self.looks_at_recent_pages {
            let moving: Vec<_> = self.moving.drain(..).map(integer_register).collect();
            self.scattered.add(accesses_through(&function, &moving));
            lowerer.set_recent_pages(self.scattered.known());
        }
        // A page has a write entry only while its stores need no report, and
        // LR evicts the entry of its page, so AMOs may use the entries too.
        lowerer.set_inline_atomics(true);
        lowerer.set_inline_reservations(true);
        lowerer.set_entry_vtype(variant.entry_vtype);
        lowerer.set_unknown_floats(variant.unknown_floats);
        lowerer.set_block_insn_counts(counts);
        lowerer.set_backedges(backedges);
        lowerer.set_recursive_calls(recursive_calls);
        lowerer.set_region_exits(RiscVRegionExits {
            callouts: exits,
            csr_accesses,
            mode_changes,
            hart: csr::hart_layout(&self.config),
            observed_jumps,
            exact_budget: true,
            chained: true,
        });
        let lowered = lowerer.lower_function(&function)?;
        if !lowered.relocations.is_empty() {
            return Err(LowerError::UnsupportedOp {
                op: "RISC-V region with relocations".to_string(),
            });
        }
        let bytes = lowerer.finalize()?;
        let executable =
            ExecutableMemory::new(&bytes).map_err(|error| LowerError::UnsupportedOp {
                op: format!("mapping of a RISC-V region: {error:?}"),
            })?;
        positions.sort_unstable_by_key(|position| position.pc);
        accesses.sort_unstable_by_key(|(pc, _)| *pc);
        let compared_pages = lowerer.compared_pages().to_vec();
        Ok(Code {
            executable,
            compared_pages: ComparedPages::new(compared_pages, positions.len() as u64),
            size: bytes.len(),
            entry_offset: lowered.entry_offset,
            entry_pc,
            entry_instructions,
            positions: positions.into_boxed_slice(),
            accesses: accesses.into_boxed_slice(),
            _callouts: callouts.into_boxed_slice(),
            source,
            variant,
        })
    }
}

/// Turns a [`Graph`] into blocks. Every instruction belongs to one block, so a
/// guest PC identifies the retirement position of an exit.
struct BlockBuilder {
    graph: Graph,
    block_limit: usize,
    ids: HashMap<u64, BlockId>,
    pending: VecDeque<u64>,
    stubs: HashMap<u64, BlockId>,
    next_id: u32,
    blocks: Vec<SmirBlock>,
    /// Exits of conditional branches, which follow all other blocks.
    stub_blocks: Vec<SmirBlock>,
    counts: HashMap<BlockId, u64>,
    return_pcs: HashMap<BlockId, u64>,
    positions: Vec<Position>,
    accesses: Vec<(u64, Insn)>,
    callouts: Vec<Box<Callout>>,
    callout_insns: Vec<(BlockId, Insn)>,
    exits: HashMap<BlockId, RiscVCallout>,
    /// Blocks that end with an indirect jump other than a return, and its PC.
    indirect_jumps: HashMap<BlockId, u64>,
}

impl BlockBuilder {
    fn new(graph: Graph, block_limit: usize) -> Self {
        let entry = graph.entry;
        Self {
            block_limit,
            ids: HashMap::from([(entry, BlockId(0))]),
            pending: VecDeque::from([entry]),
            stubs: HashMap::new(),
            next_id: 1,
            blocks: Vec::new(),
            stub_blocks: Vec::new(),
            counts: HashMap::new(),
            return_pcs: HashMap::new(),
            positions: Vec::with_capacity(graph.instructions.len()),
            accesses: Vec::new(),
            callouts: Vec::new(),
            callout_insns: Vec::new(),
            exits: HashMap::new(),
            indirect_jumps: HashMap::new(),
            graph,
        }
    }

    fn build(&mut self) -> Result<(), LowerError> {
        while let Some(start) = self.pending.pop_front() {
            let id = self.ids[&start];
            self.build_block(id, start)?;
        }
        // The first block is the entry.
        debug_assert_eq!(self.blocks.first().map(|block| block.id), Some(BlockId(0)));
        self.blocks.append(&mut self.stub_blocks);
        Ok(())
    }

    fn build_block(&mut self, id: BlockId, start: u64) -> Result<(), LowerError> {
        let mut extent = rax_smir::ir::GuestExtent::empty(start);
        let mut ops = Vec::new();
        let mut count = 0;
        let mut pc = start;
        let terminator = loop {
            let Some(planned) = self.graph.instructions.remove(&pc) else {
                break self.jump(id, pc);
            };
            let next = self.graph.next(pc, &planned.insn);
            extent
                .record(pc, u64::from(planned.insn.len))
                .map_err(|why| LowerError::UnsupportedOp { op: why.into() })?;
            let mut position = Position {
                pc,
                preceding: count,
                length: planned.insn.len,
                replay_faults: false,
                is_single: !completes_in_parts(planned.insn.op),
            };
            let (lifted, replay_faults) = match planned.plan {
                Plan::Callout { .. } => {
                    position.preceding = 0;
                    self.positions.push(position);
                    count = 1;
                    self.add_callout(id, pc, planned.insn);
                    break self.jump(id, next);
                }
                Plan::Native {
                    lifted,
                    replay_faults,
                } => (lifted, replay_faults),
            };
            position.replay_faults = replay_faults;
            position.is_single &= !replay_faults;
            self.positions.push(position);
            if plan::accesses_memory(&planned.insn, &lifted) {
                self.accesses.push((pc, planned.insn));
            }
            count += 1;
            let LiftResult {
                ops: lifted_ops,
                control_flow,
                ..
            } = lifted;
            ops.extend(lifted_ops);
            match control_flow {
                ControlFlow::Fallthrough | ControlFlow::NextInsn => {}
                ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                    break self.jump(id, target & self.graph.mask);
                }
                ControlFlow::CondBranchReg {
                    cond,
                    taken,
                    not_taken,
                } => {
                    break Terminator::CondBranch {
                        cond,
                        true_target: self.target(taken & self.graph.mask),
                        false_target: self.target(not_taken & self.graph.mask),
                    };
                }
                ControlFlow::IndirectBranch { target } => {
                    if !calls::is_return(&planned.insn) {
                        self.indirect_jumps.insert(id, pc);
                    }
                    let likely = self.graph.jump_targets.remove(&pc).unwrap_or_default();
                    break Terminator::IndirectBranch {
                        target,
                        possible_targets: likely
                            .into_iter()
                            .filter(|&target| self.is_block(target))
                            .collect::<Vec<_>>()
                            .into_iter()
                            .map(|target| self.target(target))
                            .collect(),
                    };
                }
                _ => unreachable!("the planner admits only native control flow"),
            }
            pc = next;
            // Without its instructions, a block that another one expects at `pc`
            // would only branch to itself.
            let starts_block = self.graph.leaders.contains(&pc) || self.ids.contains_key(&pc);
            if count as usize >= self.block_limit || starts_block {
                break self.jump(id, pc);
            }
        };
        debug_assert_ne!(count, 0, "the block at {start:#x} has no instructions");
        for (index, op) in ops.iter_mut().enumerate() {
            op.id = OpId(index as u16);
        }
        self.counts.insert(id, u64::from(count));
        self.blocks.push(SmirBlock {
            id,
            guest_pc: start,
            phis: Vec::new(),
            ops,
            terminator,
            extent: Some(extent),
            exec_count: 0,
        });
        Ok(())
    }

    fn add_callout(&mut self, id: BlockId, pc: u64, insn: Insn) {
        let callout = Box::new(plan::callout(insn));
        if callout.registers.accesses_memory() {
            self.accesses.push((pc, insn));
        }
        self.exits.insert(
            id,
            RiscVCallout {
                guest_pc: pc,
                token: &raw const *callout as usize as u64,
            },
        );
        self.callouts.push(callout);
        self.callout_insns.push((id, insn));
    }

    fn allocate_id(&mut self) -> BlockId {
        let id = BlockId(self.next_id);
        self.next_id += 1;
        id
    }

    /// Leave block `id` for `pc`.
    fn jump(&mut self, id: BlockId, pc: u64) -> Terminator {
        if self.is_block(pc) {
            return Terminator::Branch {
                target: self.target(pc),
            };
        }
        self.return_pcs.insert(id, pc);
        Terminator::Return { values: Vec::new() }
    }

    fn is_block(&self, pc: u64) -> bool {
        self.ids.contains_key(&pc) || self.graph.instructions.contains_key(&pc)
    }

    /// The block that continues at `pc`: one of the region or an exit.
    fn target(&mut self, pc: u64) -> BlockId {
        if let Some(&id) = self.ids.get(&pc) {
            return id;
        }
        if self.graph.instructions.contains_key(&pc) {
            let id = self.allocate_id();
            self.ids.insert(pc, id);
            self.pending.push_back(pc);
            return id;
        }
        if let Some(&id) = self.stubs.get(&pc) {
            return id;
        }
        let id = self.allocate_id();
        self.stubs.insert(pc, id);
        self.return_pcs.insert(id, pc);
        self.counts.insert(id, 0);
        self.stub_blocks.push(SmirBlock {
            id,
            guest_pc: pc,
            phis: Vec::new(),
            ops: Vec::new(),
            terminator: Terminator::Return { values: Vec::new() },
            extent: Some(rax_smir::ir::GuestExtent::empty(pc)),
            exec_count: 0,
        });
        id
    }
}

/// Optimize the region and put its blocks into an order with few branches.
///
/// Native code can stop at every block entry, where the runtime reads all
/// registers. A value that one block computes is still known in the next one.
fn optimize(
    function: &mut SmirFunction,
    callouts: &HashMap<BlockId, RiscVCallout>,
    recursive_calls: &HashMap<u64, u64>,
    level: OptLevel,
) {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    let disabled = *DISABLED.get_or_init(|| std::env::var_os("RAX_JIT_NO_OPT").is_some());
    if disabled || level == OptLevel::O0 {
        return;
    }
    let callouts: HashSet<BlockId> = callouts.keys().copied().collect();
    let stops: HashSet<BlockId> = function.blocks.iter().map(|block| block.id).collect();
    let contract = RegionContract {
        single_entry: true,
        callouts: Some(&callouts),
        stops_after: Some(&stops),
        keep_blocks: false,
    };
    optimize_region(function, level, &contract);

    // The host returns to the instruction behind its call.
    let starts: HashMap<u64, BlockId> = function
        .blocks
        .iter()
        .map(|block| (block.guest_pc, block.id))
        .collect();
    let behind_calls: HashMap<BlockId, BlockId> = function
        .blocks
        .iter()
        .filter_map(|block| {
            let address = recursive_calls.get(&block.ops.last()?.guest_pc)?;
            Some((block.id, *starts.get(address)?))
        })
        .collect();
    arrange_blocks(function, &|block| behind_calls.get(&block).copied());
}

/// Edges to a block that is still on the depth-first path from the entry, with
/// the guest PC of that block.
fn backedges(function: &SmirFunction) -> HashMap<(BlockId, BlockId), u64> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Visit {
        Open,
        Closed,
    }
    let blocks: HashMap<BlockId, &SmirBlock> = function
        .blocks
        .iter()
        .map(|block| (block.id, block))
        .collect();
    let mut visits = HashMap::from([(function.entry, Visit::Open)]);
    let mut found = HashMap::new();
    let mut path = vec![(
        function.entry,
        blocks[&function.entry].terminator.successors(),
    )];
    while let Some((source, successors)) = path.last_mut() {
        let source = *source;
        let Some(target) = successors.pop() else {
            visits.insert(source, Visit::Closed);
            path.pop();
            continue;
        };
        match visits.get(&target) {
            None => {
                visits.insert(target, Visit::Open);
                path.push((target, blocks[&target].terminator.successors()));
            }
            Some(Visit::Open) => {
                found.insert((source, target), blocks[&target].guest_pc);
            }
            Some(Visit::Closed) => {}
        }
    }
    found
}
