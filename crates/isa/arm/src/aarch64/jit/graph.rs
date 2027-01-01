//! The control flow graph of a native region.
//!
//! [`discover`] follows direct branches, calls and fallthrough from the entry
//! up to code that has a region of its own, and plans every instruction it
//! reaches. [`Discovery::assemble`] turns the
//! result into a SMIR function with one block per straight run of native
//! instructions, one block per interpreter callout, and one block per address
//! where native code ends.
//!
//! Blocks are created in ascending address order and numbered in that order, so
//! every cycle contains an edge to the same or a lower number. Those edges use
//! the loop budget.

use std::collections::{HashMap, HashSet};

use super::levels::changes_level;
use super::plan::{Branch, Execution, Guard, PlannedInstruction, Planner};
use super::source::{RegionSource, SourceReader};
use super::stack::{StackState, StackStates};
use super::tags::compares_tags;
use super::words::is_sp_based_access;
use super::*;
use rax_model_arm::common::fp_access::{FpAccessRequirements, is_streaming_instruction};
use rax_smir::abi::aarch64::A64FallbackBlock;
use rax_smir::hash::{FastHashMap, FastHashSet};
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{ArchReg, ArmReg, BlockId, FunctionId, OpId, OpWidth, SrcOperand, VReg};
use rax_smir::ir::{CallTarget, SmirBlock, SmirFunction, Terminator};
use rax_smir::lift::ControlFlow;
use rax_smir::lower::aarch64::{A64Call, A64Return};

/// Addresses that a branch to a register compares its target with before it leaves
/// the region.
const PREDICTIONS: usize = 4;
/// The same for a return that is one of the host and makes no comparison as a rule.
const RECURSIVE_PREDICTIONS: usize = 8;
/// Whether the lowerer makes calls and returns inside a region those of the host.
/// Code for x86-64 hosts takes the same cycles with them and without them.
const HAS_HOST_CALLS: bool = cfg!(target_arch = "aarch64");
/// Code that has a region of more instructions than this is not copied into
/// other regions. They branch to its region instead, so the size of the native
/// code and the time to compile it grow with the guest code and not with the
/// number of paths through it.
pub(super) const LARGEST_COPY: u64 = 32;

/// How much guest code one region may contain.
#[derive(Clone, Copy, Debug)]
pub(super) struct RegionLimits {
    pub(super) instructions: usize,
    pub(super) blocks: usize,
}

/// A planned instruction and the guest function that it was reached in.
struct Site {
    instruction: PlannedInstruction,
    /// The region entry, or the target of the call that leads here.
    function: u64,
}

/// The instructions of a region, before they are divided into blocks.
pub(super) struct Discovery<'a> {
    planner: Planner<'a>,
    entry: u64,
    sites: FastHashMap<u64, Site>,
    /// Addresses where a block starts, in the order they were found.
    leaders: Vec<u64>,
    /// Return addresses of the calls inside the region, by called function.
    return_addresses: FastHashMap<u64, Vec<u64>>,
    /// The functions that each function calls inside the region.
    callees: FastHashMap<u64, Vec<u64>>,
    /// Targets inside the region of its other branches to a register.
    usual_targets: FastHashMap<u64, Vec<u64>>,
    /// What the native instructions and callouts need FP access for.
    pub(super) fp_access: FpAccessRequirements,
    source: RegionSource,
}

/// A region in SMIR with what the lowerer has to know about its blocks.
pub(super) struct RegionGraph {
    pub(super) function: SmirFunction,
    /// Blocks where native code ends, with the address to continue at.
    pub(super) exits: HashMap<BlockId, u64>,
    pub(super) callouts: HashMap<BlockId, A64FallbackBlock>,
    /// Guest instructions of each native block.
    pub(super) instruction_counts: HashMap<BlockId, u64>,
    /// Address ranges of the native blocks in ascending order.
    pub(super) block_ranges: Vec<(u64, u64)>,
    /// The region must not start with a misaligned SP.
    pub(super) needs_aligned_sp: bool,
    /// Native code writes fields of the CPU.
    pub(super) writes_cpu: bool,
    /// Exits before an instruction that native code cannot run now: an access
    /// through a misaligned SP, or one that its [`Guard`] refuses.
    pub(super) guard_exits: HashSet<BlockId>,
    /// Blocks that end or complete a branch to a register that sets PSTATE.BTYPE,
    /// with its value.
    pub(super) branch_types: HashMap<BlockId, u8>,
    /// The calls of functions that return to several places in the region, by the
    /// block that ends with the branch to the function.
    pub(super) calls: HashMap<BlockId, A64Call>,
    /// The returns of these functions, by the block in front of the comparisons.
    pub(super) returns: HashMap<BlockId, A64Return>,
    /// PSTATE.BTYPE in the CPU may not be 0 when a region starts.
    pub(super) clears_branch_type: bool,
    /// The memory has allocation tags, and the instructions at these addresses do
    /// not compare them.
    pub(super) unchecked_accesses: Option<FastHashSet<u64>>,
}

/// Collect the instructions that execution can reach from the PC of `cpu`. A
/// branch to a register only leads to its usual targets. Returns `None` if native
/// code cannot start there.
pub(super) fn discover(cpu: &AArch64Cpu, limits: RegionLimits) -> Option<Discovery<'_>> {
    let entry = cpu.pc;
    let mut planner = Planner::new(cpu);
    let mut source = SourceReader::new(cpu);
    let mut sites: FastHashMap<u64, Site> = Default::default();
    let mut leaders = Leaders::default();
    // Room for a region of the usual size.
    sites.reserve(100);
    leaders.members.reserve(50);
    let mut return_addresses: FastHashMap<u64, Vec<u64>> = Default::default();
    let mut callees: FastHashMap<u64, Vec<u64>> = Default::default();
    let mut usual_targets: FastHashMap<u64, Vec<u64>> = Default::default();
    let mut fp_access = FpAccessRequirements::default();
    let mut native_instructions = 0usize;

    let mode = cpu.jit_mode_tag();
    let has_large_region = |target: u64| {
        let region = cpu.jit.multi_cache.get(&(target, mode));
        target != entry && region.is_some_and(|region| region.instruction_count() > LARGEST_COPY)
    };
    // Without a record of the entry, every path may have been taken.
    let executed = &cpu.jit.executed;
    let is_recorded = executed.contains(entry);
    let was_taken = |target: u64| !is_recorded || executed.contains(target);
    leaders.insert(entry);
    // Paths still to follow. The last one is next, so that a function is
    // followed to its end before the functions that it calls.
    let mut paths = vec![(entry, entry)];
    while let Some((start, function)) = paths.pop() {
        let mut pc = start;
        while sites.len() < limits.instructions && !sites.contains_key(&pc) {
            let Some(raw) = source.take(pc) else {
                break;
            };
            let instruction = planner.plan(pc, raw);
            let next = pc.wrapping_add(4);
            let execution = instruction.execution;
            let continues = match execution {
                Execution::Exit => {
                    leaders.insert(pc);
                    false
                }
                Execution::Callout => {
                    fp_access.observe(raw);
                    leaders.insert(pc);
                    leaders.insert(next);
                    true
                }
                Execution::Native => {
                    fp_access.observe(raw);
                    native_instructions += 1;
                    let mut follow = |target: u64, function: u64| {
                        // A backward branch may close a loop, which has to stay
                        // in one region.
                        let stops = !was_taken(target) || target > pc && has_large_region(target);
                        let continues = !stops && source.covers(target);
                        if continues {
                            paths.push((target, function));
                        }
                        if stops || continues {
                            leaders.insert(target);
                        }
                        continues
                    };
                    match instruction.flow {
                        ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                            follow(target, function);
                        }
                        ControlFlow::CondBranch {
                            target,
                            fallthrough,
                            ..
                        }
                        | ControlFlow::CondBranchReg {
                            taken: target,
                            not_taken: fallthrough,
                            ..
                        } => {
                            follow(target, function);
                            follow(fallthrough, function);
                        }
                        ControlFlow::Call {
                            target: CallTarget::GuestAddr(target),
                        } if was_taken(target) && !has_large_region(target) => {
                            follow(target, target);
                            follow(next, function);
                            return_addresses.entry(target).or_default().push(next);
                            callees.entry(function).or_default().push(target);
                        }
                        ControlFlow::IndirectBranch { .. }
                        | ControlFlow::Call {
                            target: CallTarget::Indirect(_),
                        } if !is_return(raw)
                            && !changes_level(raw)
                            && !is_streaming_instruction(raw) =>
                        {
                            let mut inside = Vec::new();
                            for target in executed.usual_targets(pc) {
                                let callee = if is_call(raw) { target } else { function };
                                if !has_large_region(target)
                                    && planner.may_land(target, instruction.branch_type)
                                    && follow(target, callee)
                                {
                                    inside.push(target);
                                }
                            }
                            if is_call(raw) && !inside.is_empty() {
                                follow(next, function);
                                for &target in &inside {
                                    return_addresses.entry(target).or_default().push(next);
                                }
                                callees.entry(function).or_default().extend(&inside);
                            }
                            usual_targets.insert(pc, inside);
                        }
                        _ => {}
                    }
                    !instruction.flow.ends_block()
                }
            };
            let site = Site {
                instruction,
                function,
            };
            sites.insert(pc, site);
            if !continues {
                break;
            }
            pc = next;
        }
    }

    let starts_native = sites
        .get(&entry)
        .is_some_and(|site| site.instruction.execution != Execution::Exit);
    (starts_native && native_instructions != 0).then(|| Discovery {
        planner,
        entry,
        sites,
        leaders: leaders.order,
        return_addresses,
        callees,
        usual_targets,
        fp_access,
        source: source.finish(),
    })
}

/// A set of addresses that remembers the insertion order.
#[derive(Default)]
struct Leaders {
    order: Vec<u64>,
    members: FastHashSet<u64>,
}

impl Leaders {
    fn insert(&mut self, pc: u64) {
        if self.members.insert(pc) {
            self.order.push(pc);
        }
    }
}

impl Discovery<'_> {
    /// Whether native code may access guest memory.
    pub(super) fn allows_memory(&self) -> bool {
        self.planner.allows_memory()
    }

    /// Divide the instructions into at most `limits.blocks` runs. Addresses
    /// beyond the limit are exits when something branches to them.
    pub(super) fn assemble(mut self, limits: RegionLimits) -> (RegionSource, RegionGraph) {
        let mut starts = std::mem::take(&mut self.leaders);
        starts.truncate(limits.blocks);
        starts.sort_unstable();
        let start_set = starts.iter().copied().collect();
        let clears_branch_type = self.planner.sets_branch_types();
        let stack = self.stack_states(&start_set);
        let unchecked_accesses = self.planner.memory_has_tags().then(|| {
            let sites = self.sites.iter();
            sites
                .filter(|(_, site)| !compares_tags(site.instruction.raw))
                .map(|(&pc, _)| pc)
                .collect()
        });
        let recursive = if HAS_HOST_CALLS {
            self.recursive_functions()
        } else {
            FastHashSet::default()
        };
        let mut assembler = Assembler {
            planner: self.planner,
            entry: self.entry,
            sites: self.sites,
            starts: start_set,
            stack,
            return_addresses: self.return_addresses,
            recursive,
            usual_targets: self.usual_targets,
            landings: Default::default(),
            labels: Default::default(),
            next_block: 0,
            graph: RegionGraph {
                function: SmirFunction::new(FunctionId(self.entry as u32), BlockId(0), self.entry),
                exits: HashMap::new(),
                callouts: HashMap::new(),
                instruction_counts: HashMap::new(),
                block_ranges: Vec::new(),
                needs_aligned_sp: false,
                writes_cpu: false,
                guard_exits: HashSet::new(),
                branch_types: HashMap::new(),
                calls: HashMap::new(),
                returns: HashMap::new(),
                clears_branch_type,
                unchecked_accesses,
            },
        };
        // Number the runs by address, whatever refers to them first.
        for &start in &starts {
            if assembler.is_run(start) {
                assembler.next_block += BLOCKS_PER_RUN;
                let block = BlockId(assembler.next_block);
                assembler.labels.insert(start, block);
            }
        }
        for &start in &starts {
            if assembler.is_run(start) {
                assembler.run(start);
            }
        }
        (self.source, assembler.finish())
    }

    /// The functions that call themselves inside the region, also through others.
    /// O(F * C) for `F` functions with `C` calls.
    fn recursive_functions(&self) -> FastHashSet<u64> {
        let calls_itself = |&function: &u64| {
            let mut reached: FastHashSet<u64> = FastHashSet::default();
            let mut pending = vec![function];
            while let Some(caller) = pending.pop() {
                for &callee in self.callees.get(&caller).into_iter().flatten() {
                    if callee == function {
                        return true;
                    }
                    if reached.insert(callee) {
                        pending.push(callee);
                    }
                }
            }
            false
        };
        let functions = self.callees.keys().copied();
        functions.filter(calls_itself).collect()
    }

    /// What is known about SP at the start of each run of the region, whose
    /// blocks start at `starts`. Returns `None` if accesses do not check SP.
    fn stack_states(&self, starts: &FastHashSet<u64>) -> Option<StackStates> {
        if !self.planner.checks_sp() {
            return None;
        }
        let mut states = StackStates::default();
        states.reach(self.entry, StackState::AsOnEntry);
        while let Some((start, mut state)) = states.next() {
            let mut pc = start;
            while let Some(site) = self.sites.get(&pc) {
                let PlannedInstruction {
                    raw,
                    flow,
                    execution,
                    ..
                } = &site.instruction;
                if *execution == Execution::Exit {
                    break;
                }
                // The interpreter does not check SP for an SVE prefetch.
                state = state.after(*raw, *execution == Execution::Native);
                self.for_each_target(pc, site, |target| states.reach(target, state));
                if flow.ends_block() {
                    break;
                }
                pc = pc.wrapping_add(4);
                if starts.contains(&pc) {
                    states.reach(pc, state);
                    break;
                }
            }
        }
        Some(states)
    }

    /// Visit the addresses that the instruction at `pc` may branch to within the
    /// region.
    fn for_each_target(&self, pc: u64, site: &Site, visit: impl FnMut(u64)) {
        let predicted = match site.instruction.flow {
            ControlFlow::Branch { target }
            | ControlFlow::DirectBranch(target)
            | ControlFlow::Call {
                target: CallTarget::GuestAddr(target),
            } => return [target].into_iter().for_each(visit),
            ControlFlow::CondBranch {
                target,
                fallthrough,
                ..
            }
            | ControlFlow::CondBranchReg {
                taken: target,
                not_taken: fallthrough,
                ..
            } => return [target, fallthrough].into_iter().for_each(visit),
            ControlFlow::IndirectBranch { .. } | ControlFlow::Call { .. } => {
                if is_return(site.instruction.raw) {
                    self.return_addresses.get(&site.function)
                } else {
                    self.usual_targets.get(&pc)
                }
            }
            _ => None,
        };
        predicted.into_iter().flatten().copied().for_each(visit);
    }
}

/// Numbers reserved for the blocks of one run: its instructions, the parts
/// behind stack pointer checks and predictions, and the landings in front of the
/// next run.
const BLOCKS_PER_RUN: u32 = 0x1000;
/// Exit blocks are numbered from here. They have no successors.
const FIRST_EXIT: u32 = 0x8000_0000;

struct Assembler<'a> {
    planner: Planner<'a>,
    entry: u64,
    sites: FastHashMap<u64, Site>,
    starts: FastHashSet<u64>,
    /// See [`Discovery::stack_states`].
    stack: Option<StackStates>,
    return_addresses: FastHashMap<u64, Vec<u64>>,
    /// See [`Discovery::recursive_functions`].
    recursive: FastHashSet<u64>,
    usual_targets: FastHashMap<u64, Vec<u64>>,
    /// Number of landing blocks in front of each address.
    landings: FastHashMap<u64, u32>,
    /// The block of each address that something may branch to.
    labels: FastHashMap<u64, BlockId>,
    next_block: u32,
    graph: RegionGraph,
}

impl Assembler<'_> {
    /// Whether a run of native instructions or a callout starts at `pc`.
    fn is_run(&self, pc: u64) -> bool {
        self.starts.contains(&pc)
            && self
                .sites
                .get(&pc)
                .is_some_and(|site| site.instruction.execution != Execution::Exit)
    }

    /// A new block where native code ends with the PC at `pc`.
    fn exit(&mut self, pc: u64) -> BlockId {
        let block = BlockId(FIRST_EXIT + self.graph.exits.len() as u32);
        self.graph.exits.insert(block, pc);
        block
    }

    /// The block to branch to for the instruction at `pc`.
    fn label(&mut self, pc: u64) -> BlockId {
        if let Some(&block) = self.labels.get(&pc) {
            return block;
        }
        let block = self.exit(pc);
        self.labels.insert(pc, block);
        block
    }

    fn push(&mut self, block: SmirBlock) {
        self.graph.function.add_block(block);
    }

    /// Close `block`, which holds `count` instructions up to `end`.
    fn close(&mut self, mut block: SmirBlock, terminator: Terminator, count: u64, end: u64) {
        block.terminator = terminator;
        self.graph.instruction_counts.insert(block.id, count);
        self.graph.block_ranges.push((block.guest_pc, end));
        self.push(block);
    }

    /// Assemble the instructions from `start` to the next block start.
    fn run(&mut self, start: u64) {
        let id = self.label(start);
        if self.sites[&start].instruction.execution == Execution::Callout {
            let next_pc = start.wrapping_add(4);
            let next_target = self.label(next_pc);
            let callout = A64FallbackBlock {
                guest_pc: start,
                next_pc,
                next_target,
                alt_target: None,
            };
            self.graph.callouts.insert(id, callout);
            let mut block = SmirBlock::new(id, start);
            block.terminator = Terminator::Branch {
                target: next_target,
            };
            self.push(block);
            return;
        }

        let mut stack = self.stack.as_ref().map(|states| states.at(start));
        let mut block = SmirBlock::new(id, start);
        let mut pc = start;
        let mut count = 0;
        loop {
            let ends_before = pc != start && self.starts.contains(&pc);
            let native = self
                .sites
                .get(&pc)
                .is_some_and(|site| site.instruction.execution == Execution::Native);
            // Each instruction belongs to one run only.
            let site = if native && !ends_before {
                self.sites.remove(&pc)
            } else {
                None
            };
            let Some(Site {
                instruction,
                function,
            }) = site
            else {
                let target = self.label(pc);
                return self.close(block, Terminator::Branch { target }, count, pc);
            };
            self.graph.writes_cpu |= instruction.writes_cpu();

            if let Some(state) = &mut stack {
                if is_sp_based_access(instruction.raw) {
                    // The exit in front of the first instruction would lead to
                    // this region again.
                    self.graph.needs_aligned_sp |=
                        *state == StackState::AsOnEntry || pc == self.entry;
                    if *state == StackState::Unknown {
                        let guard = self.stack_guard(pc);
                        block = self.guard(block, guard, count, pc);
                        count = 0;
                    }
                }
                *state = state.after(instruction.raw, true);
            }
            if let Some(guard) = instruction.guard {
                block = self.guard(block, guard, count, pc);
                count = 0;
            }
            append(&mut block, instruction.ops);
            count += 1;
            let next = pc.wrapping_add(4);

            let terminator = match instruction.flow {
                ControlFlow::Fallthrough | ControlFlow::NextInsn => {
                    pc = next;
                    continue;
                }
                ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                    Terminator::Branch {
                        target: self.label(target),
                    }
                }
                ControlFlow::CondBranch {
                    cond,
                    target,
                    fallthrough,
                } => {
                    let holds = self.planner.temporary();
                    let test = OpKind::TestCondition { dst: holds, cond };
                    append(&mut block, vec![SmirOp::new(OpId(0), pc, test)]);
                    Terminator::CondBranch {
                        cond: holds,
                        true_target: self.label(target),
                        false_target: self.label(fallthrough),
                    }
                }
                ControlFlow::CondBranchReg {
                    cond,
                    taken,
                    not_taken,
                } => Terminator::CondBranch {
                    cond,
                    true_target: self.label(taken),
                    false_target: self.label(not_taken),
                },
                ControlFlow::Call {
                    target: CallTarget::GuestAddr(target),
                } if self.is_labelled_run(target) => {
                    self.note_call(block.id, target, next);
                    Terminator::Branch {
                        target: self.label(target),
                    }
                }
                ControlFlow::IndirectBranch { target } if is_return(instruction.raw) => {
                    let predicted = self.places_to_return(function);
                    if self.has_host_returns(function, &predicted) {
                        // The comparisons follow in a block of their own.
                        let comparisons = BlockId(block.id.0 + 1);
                        self.graph
                            .returns
                            .insert(block.id, A64Return { function, target });
                        let otherwise = Terminator::Branch {
                            target: comparisons,
                        };
                        self.close(block, otherwise, count, next);
                        block = SmirBlock::new(comparisons, next);
                        count = 0;
                    }
                    let branch = (instruction.raw, instruction.branch_type);
                    return self.indirect(block, target, &predicted, branch, count, next);
                }
                ControlFlow::IndirectBranch { target }
                | ControlFlow::Call {
                    target: CallTarget::Indirect(target),
                } => {
                    let predicted = self.runs_among(self.usual_targets.get(&pc), PREDICTIONS);
                    let branch = (instruction.raw, instruction.branch_type);
                    return self.indirect(block, target, &predicted, branch, count, next);
                }
                ControlFlow::Call { target } => Terminator::Call {
                    target,
                    args: Vec::new(),
                    continuation: self.exit(next),
                },
                ControlFlow::Return
                | ControlFlow::ReturnTo(_)
                | ControlFlow::IndirectBranchMem { .. }
                | ControlFlow::Trap { .. }
                | ControlFlow::CondTrap { .. }
                | ControlFlow::Syscall => {
                    unreachable!("the planner ends regions before this control flow")
                }
            };
            return self.close(block, terminator, count, next);
        }
    }

    /// The guard of an access through SP at `pc`, which faults if SP is
    /// misaligned.
    fn stack_guard(&mut self, pc: u64) -> Guard {
        let misaligned = self.planner.temporary();
        let test = OpKind::And {
            dst: misaligned,
            src1: VReg::Arch(ArchReg::Arm(ArmReg::Sp)),
            src2: SrcOperand::Imm(0xf),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        };
        Guard {
            ops: vec![SmirOp::new(OpId(0), pc, test)],
            refused: misaligned,
            otherwise: None,
        }
    }

    /// End `block`, which holds `count` instructions, with the `guard` of the
    /// instruction at `pc`. Returns the block for that instruction. A guard with
    /// another way to execute it is that of a branch.
    fn guard(&mut self, mut block: SmirBlock, guard: Guard, count: u64, pc: u64) -> SmirBlock {
        append(&mut block, guard.ops);
        let accepted = BlockId(block.id.0 + 1);
        let refused = if let Some(Branch { ops, target }) = guard.otherwise {
            // The accepted branch ends the run in its own block.
            let other = BlockId(block.id.0 + 2);
            let mut execution = SmirBlock::new(other, pc);
            append(&mut execution, ops);
            let leave = Terminator::IndirectBranch {
                target,
                possible_targets: Vec::new(),
            };
            self.close(execution, leave, 1, pc.wrapping_add(4));
            other
        } else {
            let exit = self.exit(pc);
            self.graph.guard_exits.insert(exit);
            exit
        };
        let check = Terminator::CondBranch {
            cond: guard.refused,
            true_target: refused,
            false_target: accepted,
        };
        self.close(block, check, count, pc);
        SmirBlock::new(accepted, pc)
    }

    /// The first `count` of `targets` that are inside the region.
    fn runs_among(&self, targets: Option<&Vec<u64>>, count: usize) -> Vec<u64> {
        let targets = targets.into_iter().flatten().copied();
        targets
            .filter(|&pc| self.is_labelled_run(pc))
            .take(count)
            .collect()
    }

    /// The addresses that a return of `function` compares its target with.
    fn places_to_return(&self, function: u64) -> Vec<u64> {
        let count = if self.recursive.contains(&function) {
            RECURSIVE_PREDICTIONS
        } else {
            PREDICTIONS
        };
        self.runs_among(self.return_addresses.get(&function), count)
    }

    /// Whether the calls and returns of `function`, which returns to `places`, are
    /// those of the host. The host learns where other functions return from the
    /// branches in front of the return.
    fn has_host_returns(&self, function: u64, places: &[u64]) -> bool {
        self.recursive.contains(&function) && places.len() > 1
    }

    /// Note that `block` ends with a branch to `function`, which it calls with the
    /// return address `return_pc`. Returns `false` if this need not be a call of the
    /// host.
    fn note_call(&mut self, block: BlockId, function: u64, return_pc: u64) -> bool {
        let places = self.places_to_return(function);
        if !self.has_host_returns(function, &places) || !places.contains(&return_pc) {
            return false;
        }
        let call = A64Call {
            function,
            return_pc,
            continuation: self.label(return_pc),
        };
        self.graph.calls.insert(block, call);
        true
    }

    /// Whether `pc` is the start of a run, assembled or not.
    fn is_labelled_run(&self, pc: u64) -> bool {
        self.labels
            .get(&pc)
            .is_some_and(|block| block.0 < FIRST_EXIT)
    }

    /// A new block that completes a branch to the run at `pc`, which has left
    /// `branch_type` in PSTATE.BTYPE.
    ///
    /// Its number is between those of all blocks at a lower address and that of
    /// the run. Native code that stops before this block, on a loop edge, thus
    /// stops at `pc` with the branch type.
    fn landing(&mut self, pc: u64, branch_type: u8) -> BlockId {
        let run = self.label(pc);
        let landings = self.landings.entry(pc).or_default();
        *landings += 1;
        let id = BlockId(run.0 - *landings);
        let mut block = SmirBlock::new(id, pc);
        let clear = self.planner.store_branch_type(0);
        append(&mut block, vec![SmirOp::new(OpId(0), pc, clear)]);
        self.graph.branch_types.insert(id, branch_type);
        self.close(block, Terminator::Branch { target: run }, 0, pc);
        id
    }

    /// End `block` with the branch or call `raw` to the address in `target`: to the
    /// block of the first equal address in `predicted`, or out of the region.
    fn indirect(
        &mut self,
        mut block: SmirBlock,
        target: VReg,
        predicted: &[u64],
        (raw, branch_type): (u32, u8),
        mut count: u64,
        end: u64,
    ) {
        let pc = end.wrapping_sub(4);
        let is_call = is_call(raw);
        for &address in predicted {
            let difference = self.planner.temporary();
            let compare = OpKind::Xor {
                dst: difference,
                src1: target,
                src2: SrcOperand::Imm64(address as i64),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            };
            append(&mut block, vec![SmirOp::new(OpId(0), pc, compare)]);
            let mut other = BlockId(block.id.0 + 1);
            let mut run = if branch_type == 0 {
                self.label(address)
            } else {
                self.landing(address, branch_type)
            };
            if is_call && self.note_call(other, address, end) {
                // The call has a block of its own.
                let call = SmirBlock::new(other, end);
                other.0 += 1;
                let function = Terminator::Branch { target: run };
                run = call.id;
                self.close(call, function, 0, end);
            }
            let predicted = Terminator::CondBranch {
                cond: difference,
                true_target: other,
                false_target: run,
            };
            self.close(block, predicted, count, end);
            // The instruction is complete. The rest of the comparisons cannot
            // fault and count nothing.
            block = SmirBlock::new(other, end);
            count = 0;
        }
        if branch_type != 0 {
            self.graph.branch_types.insert(block.id, branch_type);
        }
        let leave = Terminator::IndirectBranch {
            target,
            possible_targets: Vec::new(),
        };
        self.close(block, leave, count, end);
    }

    fn finish(mut self) -> RegionGraph {
        self.graph.function.entry = self.label(self.entry);
        // Landings were added with the branches that lead to them.
        self.graph.function.blocks.sort_by_key(|block| block.id.0);
        let mut exits: Vec<_> = self
            .graph
            .exits
            .iter()
            .map(|(&id, &pc)| (id.0, pc))
            .collect();
        exits.sort_unstable();
        for (id, pc) in exits {
            let mut block = SmirBlock::new(BlockId(id), pc);
            block.terminator = Terminator::Return { values: Vec::new() };
            self.push(block);
        }
        self.graph.function.attrs.preserve_interpreter_frontiers = true;
        self.graph.function.attrs.precise_memory_exits = true;
        // The region stops at a loop edge when its budget is used up.
        self.graph.function.attrs.yield_backward_edges = true;
        self.graph.block_ranges.sort_unstable();
        self.graph
    }
}

/// Whether the branch to a register `raw` is a form of `BLR`.
fn is_call(raw: u32) -> bool {
    raw & 1 << 21 != 0
}

/// Whether `raw` is `RET`, `RETAA` or `RETAB`.
fn is_return(raw: u32) -> bool {
    raw & 0xffff_fc1f == 0xd65f_0000 || raw & 0xffff_fbff == 0xd65f_0bff
}

/// Visit the successors of a block that ends with `terminator`. The usual ones
/// need no list.
fn for_each_successor(terminator: &Terminator, mut visit: impl FnMut(BlockId)) {
    match terminator {
        Terminator::Branch { target } => visit(*target),
        Terminator::CondBranch {
            true_target,
            false_target,
            ..
        } => {
            visit(*true_target);
            visit(*false_target);
        }
        other => other.successors().into_iter().for_each(visit),
    }
}

/// Append the operations of one instruction to `block`.
fn append(block: &mut SmirBlock, ops: Vec<SmirOp>) {
    for mut op in ops {
        op.id = OpId(block.ops.len() as u16);
        block.ops.push(op);
    }
}

impl RegionGraph {
    /// Edges to the same or an earlier block, with the address of their target.
    /// Every loop has one.
    pub(super) fn loop_edges(&self) -> HashMap<(BlockId, BlockId), u64> {
        let blocks = self.function.blocks.iter();
        let addresses: FastHashMap<BlockId, u64> =
            blocks.map(|block| (block.id, block.guest_pc)).collect();
        let mut edges = HashMap::new();
        for block in &self.function.blocks {
            for_each_successor(&block.terminator, |successor| {
                if successor.0 <= block.id.0 {
                    edges.insert((block.id, successor), addresses[&successor]);
                }
            });
        }
        edges
    }

    /// The largest number of instructions between the entry, or the target of a
    /// loop edge, and the next loop edge or exit.
    pub(super) fn longest_pass(&self) -> u64 {
        // Forward edges lead to higher numbers only.
        let mut blocks: Vec<&SmirBlock> = self.function.blocks.iter().collect();
        blocks.sort_unstable_by_key(|block| std::cmp::Reverse(block.id.0));
        let mut longest: FastHashMap<BlockId, u64> = FastHashMap::default();
        longest.reserve(blocks.len());
        for block in blocks {
            let own = if self.callouts.contains_key(&block.id) {
                1
            } else {
                self.instruction_counts.get(&block.id).copied().unwrap_or(0)
            };
            let mut after = 0;
            for_each_successor(&block.terminator, |successor| {
                if successor.0 > block.id.0 {
                    after = after.max(longest.get(&successor).copied().unwrap_or(0));
                }
            });
            longest.insert(block.id, own + after);
        }
        longest.values().copied().max().unwrap_or(0).max(1)
    }

    /// The blocks that the instruction counts, exits and callouts refer to.
    #[cfg(debug_assertions)]
    pub(super) fn block_ids(&self) -> HashSet<BlockId> {
        self.function.blocks.iter().map(|block| block.id).collect()
    }
}
