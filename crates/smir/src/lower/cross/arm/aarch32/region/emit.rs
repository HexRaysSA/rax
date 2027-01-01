//! Emission of a region, independent of the host instruction set.
//!
//! The driver lays out the blocks, decides which condition flags an instruction has to
//! leave behind and [where](super::flag_plan), puts conditional instructions behind
//! branches or [selects](super::selects) their results, takes the instructions out of the
//! [budget](super::budget), emits the [segments](super::windows) that share translations
//! and numbers the service sites. A [`HostEmitter`] supplies the host code of single
//! instructions. It keeps [copies](super::copies) of extension registers. The driver
//! emits a region that uses these registers twice, since only the code tells which copies
//! it needs.
//!
//! The code consists of the [pieces](super::layout) of the region: one for each
//! block, and more for a [loop with two copies](super::page_loops), which
//! [`fast_copy`](super::fast_copy) emits.

use super::budget::{BudgetPlan, Detour};
use super::calls::{CallPlan, Flow, HostCalls};
use super::copies::{self, Access, BlockAccess, BlockCopies, HostCopies};
use super::deciding_loads::{self, DecidingLoads};
use super::effects::Registers;
use super::fast_copy::{FastCopies, Refusals};
use super::flag_facts::{FlagFacts, runtime_uses, segments};
use super::flag_plan::{FlagPlan, live_flags};
use super::flag_sources::FlagSources;
use super::layout::{Layout, Piece, Role};
use super::op::{
    Address, CalloutFlow, Dest, Exclusive, Index, Insn, ItState, LoadKind, Offset, Op, Value, flags,
};
use super::page_loops::{self, AddressCosts, PageLoop};
use super::pairs::{self, ExclusivePair, Position};
use super::placement::{Exchanges, PlacementPlan};
use super::recent_pages::Lookup;
use super::selects::{self, Form};
use super::simd::SimdOp;
use super::windows::{Segment, Window, WindowUse};
use super::{
    Block, Class, CompiledRegion, Region, RegionConfig, ServiceKind, ServiceSite, SingleTransfer,
};
use crate::abi::aarch32::region::{A32_WINDOWS, a32_jump_target};
use crate::hash::FastHashSet;
use crate::lower::positions;
use rax_model_arm::decoder::Condition;

/// A position in the emitted code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Label(pub(super) usize);

/// How the code of an instruction reaches the runtime and memory.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Route {
    /// Where the code goes instead of calling the runtime. Nothing of the
    /// instruction has been done by then.
    pub(super) retreat: Option<Label>,
    /// The window that covers the memory access.
    pub(super) window: Option<WindowUse>,
    /// The slot with the difference between the host and the guest address of the
    /// memory access.
    pub(super) pin: Option<usize>,
    /// How the memory access finds its page, if it has neither.
    pub(super) lookup: Lookup,
}

/// When the host code of a data-processing operation of the extension
/// registers calls the runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RuntimeUse {
    Never,
    /// For the operands or results for which the host differs from the guest.
    Sometimes,
    Always,
}

/// The floating-point control bits that host code runs under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FloatControl {
    /// Those of the FPSCR.
    Fpscr,
    /// Those that AArch32 fixes for Advanced SIMD arithmetic.
    Standard,
}

/// Host code generation for one region.
///
/// A jump target is an [`a32_jump_target`]. Between instructions all guest state
/// is in its assigned host location.
pub(super) trait HostEmitter: Sized {
    const COPIES: HostCopies;
    const ADDRESS_COSTS: AddressCosts;
    /// Which [calls and returns](super::calls) of the guest are calls and returns of the
    /// host.
    const HOST_CALLS: HostCalls;
    /// Whether [some loads](super::deciding_loads) expect their distance.
    const EXPECTS_DISTANCES: bool;
    /// Whether the code [leaves out stores](super::flag_plan) of condition flags. A host
    /// that keeps them itself has none.
    const DELAYS_FLAGS: bool;
    /// The guest registers without a host register outside of regions.
    const REGISTERS_IN_MEMORY: Registers = 0;

    fn new(config: &RegionConfig) -> Self;

    /// Says which guest registers [have exchanged their places](super::placement) at this
    /// point of the code.
    fn set_exchanges(&mut self, _exchanges: Exchanges) {}

    /// Moves the guest registers to the places that they have after these exchanges.
    fn exchange_registers(&mut self, _exchanges: Exchanges) {}

    fn new_label(&mut self) -> Label;
    /// A label for a block that runs under `control` from its start. Every
    /// jump there switches the control bits if it has to, and loads the
    /// copies that the code there relies on.
    fn new_block_label(&mut self, control: FloatControl, copies: BlockCopies) -> Label;
    fn bind(&mut self, label: Label);
    fn position(&self) -> usize;

    /// Charges `instructions` to the budget. If less than `reserve` would be
    /// left of it, nothing is charged and the region ends at `start`, the
    /// target that the block is at.
    fn enter_block(&mut self, instructions: u32, reserve: u32, start: u64);

    /// Charges `instructions` that an earlier block has left in the budget for this.
    fn charge(&mut self, instructions: u32);

    /// Returns `instructions` to the budget.
    fn refund(&mut self, instructions: u32);

    fn jump(&mut self, label: Label);
    fn jump_if(&mut self, condition: Condition, label: Label);
    fn jump_if_register(&mut self, rn: u8, nonzero: bool, label: Label);

    /// Goes on at a target outside the region. The control bits are then those
    /// of the FPSCR.
    fn leave(&mut self, target: u64);

    /// Jumps to the start of a function with a call of the host. The code at the return
    /// address follows.
    fn call(&mut self, label: Label);

    /// The same for a function outside the region.
    fn leave_to_function(&mut self, target: u64);

    /// Says how the next instruction goes on at an address in a register.
    fn set_flow(&mut self, flow: Flow);

    /// Whether the code at the label of an emitted block relies on more than
    /// the state between regions.
    fn needs_entry(&self, label: Label) -> bool;

    /// Starts code that is reached from outside of the region.
    fn arrive_from_outside(&mut self);

    /// The accesses to extension registers that the code since the last call
    /// makes, in their order.
    fn register_accesses(&mut self) -> Vec<Access>;

    /// Says where the condition flags are at this point of the code.
    fn set_flag_sources(&mut self, _sources: FlagSources) {}

    /// Stores those of `flags` that are missing in memory.
    fn store_flags(&mut self, _flags: u8) {}

    /// Sets the route of the following instructions.
    fn set_route(&mut self, route: Route);

    /// Translates the addresses of a window. Goes to `miss` if one
    /// translation does not cover it.
    fn open_window(&mut self, window: &Window, lookup: Lookup, miss: Label);

    /// Translates the pages of the streams of a loop, reserves the budget for the
    /// iterations that stay in them and runs into the fast copy. Goes to the
    /// label for the reason if the copy cannot run.
    fn guard(&mut self, page_loop: &PageLoop, refusals: &Refusals);

    /// Charges the `instructions` of the first block of the fast copy, or of all its
    /// rounds. Goes to `end` with them charged if that is more than the guard allows.
    fn enter_iteration(&mut self, instructions: u32, end: Label);

    /// Returns the `instructions` of a round to the budget. Goes to the `round` if the
    /// guard allows the rest.
    fn enter_round(&mut self, instructions: u32, round: Label);

    /// Adds `step` to the host address in a slot.
    fn move_host_address(&mut self, slot: usize, step: i32);

    /// Returns to the budget what the guard has reserved, and `refund`
    /// instructions.
    fn leave_loop(&mut self, refund: u32);

    /// Sets the number of iterations that the slow copy runs until the guard looks
    /// again, less one.
    fn set_wait(&mut self, iterations: u32);

    /// Counts an iteration of the slow copy. Goes to `guard` after the last one.
    fn wait(&mut self, guard: Label);

    /// Writes a constant to a guest register without changing the flags.
    fn set_register(&mut self, rd: u8, value: u32);

    /// Emits one instruction other than a direct branch. `site` is the
    /// number for its service call. `live` are the flags that a later
    /// instruction or exit can observe.
    fn instruction(&mut self, insn: &Insn, site: u32, live: LiveFlags) -> Class;

    /// The number of host instructions of [`Self::select`] for an operation, or
    /// `None` if it has no short form without a branch.
    fn cost_of_select(&self, op: &Op) -> Option<u32>;

    /// Emits an instruction that has a [cost](Self::cost_of_select) and runs under
    /// `condition`, without a branch.
    fn select(&mut self, insn: &Insn, condition: Condition);

    /// Emits the load of an exclusive pair. `load` is its address.
    fn paired_load(&mut self, access: &Exclusive, load: u32, site: u32);

    /// Emits the store of an exclusive pair, whose result goes to `rd`.
    fn paired_store(&mut self, rd: u8, access: &Exclusive, site: u32);

    /// Emits an exclusive store in shared memory whose load is not known. The
    /// runtime runs it if there can be a reservation.
    fn unpaired_store(&mut self, rd: u8, access: &Exclusive, site: u32);

    /// When the host code of a data-processing operation calls the runtime.
    fn runtime_use(&self, op: &SimdOp) -> RuntimeUse;

    /// Whether the host code of a data-processing operation never calls the
    /// runtime.
    fn runs_inline(&self, op: &SimdOp) -> bool {
        self.runtime_use(op) == RuntimeUse::Never
    }

    /// The control bits that the host code of an operation needs, or `None`
    /// if it runs under any.
    fn float_control(&self, op: &Op) -> Option<FloatControl>;

    /// Whether the out-of-line code has to be placed now to stay in range.
    fn stubs_due(&self) -> bool;
    /// Places the out-of-line code. The preceding code must not fall
    /// through.
    fn flush_stubs(&mut self);

    fn finish(self) -> Vec<u8>;
}

/// The flags that a later instruction or exit can observe.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct LiveFlags {
    /// Those that the instruction has to leave in memory, or where the host has them.
    pub(super) stored: u8,
    /// Those that have another [origin](super::flag_sources::Origin).
    pub(super) delayed: u8,
}

impl LiveFlags {
    pub(super) fn is_empty(self) -> bool {
        self.all() == 0
    }

    pub(super) fn all(self) -> u8 {
        self.stored | self.delayed
    }
}

/// The code of the instructions that share one condition check.
struct ConditionGroup {
    condition: Condition,
    skip: Label,
}

/// How an instruction of a block is emitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Emission {
    Ordinary,
    /// The load of an exclusive pair.
    PairedLoad,
    /// The store of an exclusive pair.
    PairedStore,
    /// An exclusive load or store of shared memory without a pair.
    Unpaired,
}

/// The segment that is being emitted.
struct ActiveSegment {
    segment: Segment,
    /// The label of each instruction in the copy that calls the runtime.
    retreats: Vec<Label>,
}

/// The copy of a segment that calls the runtime, which has not been emitted
/// yet.
struct PendingCopy {
    piece: usize,
    /// Position of the first instruction.
    first: usize,
    retreats: Vec<Label>,
    /// Where the block goes on after the segment, unless it ends with it.
    end: Option<Label>,
}

pub(super) struct Driver<'a, E> {
    pub(super) emitter: E,
    pub(super) region: &'a Region,
    pub(super) layout: &'a Layout,
    pub(super) deciding: &'a DecidingLoads,
    pub(super) placement: &'a PlacementPlan,
    pub(super) calls: &'a CallPlan,
    /// The addresses of the instructions whose accesses do not look at recent pages.
    scattered: &'a FastHashSet<u64>,
    /// Those whose accesses do.
    compared: Vec<u64>,
    /// The piece of code that is being emitted.
    pub(super) piece: usize,
    pub(super) fast: FastCopies,
    /// Whether other CPUs store to the memory.
    is_shared: bool,
    /// The exclusive pairs, each with the label after its store.
    pairs: Vec<(ExclusivePair, Label)>,
    /// What each piece does with the extension registers.
    accesses: Vec<Vec<BlockAccess>>,
    segment: Option<ActiveSegment>,
    copies: Vec<PendingCopy>,
    pub(super) plan: &'a BudgetPlan,
    pub(super) flags: &'a FlagPlan,
    pub(super) detours: Vec<Detour>,
    /// The label of each piece.
    pub(super) labels: Vec<Label>,
    /// The labels behind the checks of those pieces that are also entered there, by code
    /// with another check.
    pub(super) bodies: Vec<Option<Label>>,
    /// The offset of the code of each block, and the budget that it needs.
    offsets: Vec<Option<usize>>,
    pub(super) budgets: Vec<u32>,
    /// Blocks to which a call returns, with the offset of the code behind the call
    /// that leads there.
    pub(super) returns: Vec<(usize, usize)>,
    sites: Vec<ServiceSite>,
    classes: Vec<Class>,
    site_base: u32,
    group: Option<ConditionGroup>,
}

/// What the driver knows about a region before it emits it.
#[derive(Clone, Copy)]
struct Analysis<'a> {
    region: &'a Region,
    layout: &'a Layout,
    pairs: &'a [ExclusivePair],
    budget: &'a BudgetPlan,
    flags: &'a FlagPlan,
    deciding: &'a DecidingLoads,
    placement: &'a PlacementPlan,
    calls: &'a CallPlan,
    scattered: &'a FastHashSet<u64>,
}

pub(super) fn compile<E: HostEmitter>(
    region: &Region,
    config: &RegionConfig,
    site_base: u32,
    scattered: &FastHashSet<u64>,
) -> CompiledRegion {
    let successors: Vec<_> = (0..region.blocks.len())
        .map(|index| successors(region, index))
        .collect();
    let emitter = E::new(config);
    let is_plain = |op: &Op| keeps_translations(op, &emitter);
    let loops = page_loops::find(region, &successors, is_plain, E::ADDRESS_COSTS);
    let mut layout = Layout::new(region, loops);
    let deciding = if E::EXPECTS_DISTANCES {
        DecidingLoads::find(region, &successors)
    } else {
        DecidingLoads::default()
    };
    let pairs = if config.shared {
        pairs::find(region, |op| service_kind(op, &emitter).is_none())
    } else {
        Vec::new()
    };
    let in_memory = E::REGISTERS_IN_MEMORY;
    let placement = PlacementPlan::new(region, &successors, in_memory, &pairs, |op| {
        always_calls_runtime(op, &emitter)
    });
    let calls = CallPlan::new(region, &successors, E::HOST_CALLS);
    let budget = BudgetPlan::new(region, &layout, &pairs);
    let facts = FlagFacts {
        region,
        successors: &successors,
        budget: &budget,
        pairs: &pairs,
        emitter: &emitter,
    };
    let flags = facts.plan(&mut layout);
    let successors = layout.successors(&successors);
    let analysis = Analysis {
        region,
        layout: &layout,
        pairs: &pairs,
        budget: &budget,
        flags: &flags,
        deciding: &deciding,
        placement: &placement,
        calls: &calls,
        scattered,
    };
    let unplanned = vec![BlockCopies::default(); layout.pieces.len()];
    let (compiled, accesses) = emit::<E>(analysis, config, site_base, &successors, unplanned);
    let uses_registers = accesses
        .iter()
        .flatten()
        .any(|access| access.access != Access::Runtime);
    if !uses_registers {
        return compiled;
    }
    let plan = copies::plan(&accesses, &successors, E::COPIES);
    emit::<E>(analysis, config, site_base, &successors, plan).0
}

/// Emits a region with the planned copies. `successors` are the pieces that can
/// follow each piece. Also returns what each piece does with the extension
/// registers.
fn emit<E: HostEmitter>(
    analysis: Analysis<'_>,
    config: &RegionConfig,
    site_base: u32,
    successors: &[Vec<usize>],
    copies: Vec<BlockCopies>,
) -> (CompiledRegion, Vec<Vec<BlockAccess>>) {
    let Analysis {
        region,
        layout,
        pairs,
        budget,
        flags,
        deciding,
        placement,
        calls,
        scattered,
    } = analysis;
    let mut emitter = E::new(config);
    let (mut labels, mut bodies) = (Vec::new(), Vec::new());
    let controls = piece_controls((region, layout), successors, &emitter);
    for (index, (control, copies)) in controls.into_iter().zip(copies).enumerate() {
        let Piece { block, role } = layout.pieces[index];
        let has_other_check = flags.has_own_check(index)
            || role == Role::Only && layout.pieces[layout.entry(block)].role == Role::Check;
        let body = has_other_check.then(|| emitter.new_block_label(control, copies.clone()));
        bodies.push(body);
        labels.push(emitter.new_block_label(control, copies));
    }
    let pairs = pairs
        .iter()
        .map(|pair| (pair.clone(), emitter.new_label()))
        .collect();
    let mut driver = Driver {
        emitter,
        region,
        layout,
        deciding,
        placement,
        calls,
        scattered,
        compared: Vec::new(),
        piece: 0,
        fast: FastCopies::default(),
        is_shared: config.shared,
        pairs,
        accesses: vec![Vec::new(); layout.pieces.len()],
        segment: None,
        copies: Vec::new(),
        plan: budget,
        flags,
        detours: Vec::new(),
        labels,
        bodies,
        offsets: vec![None; region.blocks.len()],
        budgets: vec![0; region.blocks.len()],
        returns: Vec::new(),
        sites: Vec::new(),
        classes: Vec::new(),
        site_base,
        group: None,
    };
    for piece in 0..layout.pieces.len() {
        driver.piece(piece);
    }
    driver.returns_to_slow_copies();
    driver.outside_entries();
    driver.compared.sort_unstable();
    driver.compared.dedup();
    let compiled = CompiledRegion {
        code: driver.emitter.finish(),
        blocks: driver.offsets,
        budgets: driver.budgets,
        sites: driver.sites,
        classes: driver.classes,
        compared: driver.compared,
    };
    (compiled, driver.accesses)
}

/// The blocks of the region that the end of a block leads to.
pub(super) fn successors(region: &Region, index: usize) -> Vec<usize> {
    targets(&region.blocks[index])
        .filter_map(|target| block_at(region, target))
        .collect()
}

/// The constant addresses to which the end of a block leads.
pub(super) fn targets(block: &Block) -> impl Iterator<Item = u64> {
    let next = (!block.is_closed()).then(|| block.next_start());
    let target = block.insns.last().and_then(|insn| match insn.op {
        Op::Branch { target, thumb, .. } => Some(branch_target(target, thumb)),
        Op::CompareBranch { target, .. } => Some(branch_target(target, block.thumb)),
        _ => None,
    });
    [next, target].into_iter().flatten()
}

/// The control bits that each piece of code starts under: those of the first
/// operation that needs any, in the piece or after it. If the paths after a
/// piece differ, it has the bits for Advanced SIMD, so that a vector loop
/// does not switch them in each round.
fn piece_controls<E: HostEmitter>(
    (region, layout): (&Region, &Layout),
    successors: &[Vec<usize>],
    emitter: &E,
) -> Vec<FloatControl> {
    /// What the instructions of a piece say.
    enum Need {
        Known(Option<FloatControl>),
        /// The need of the pieces after it.
        Following,
    }
    let need = |piece: &Piece| {
        let insns = match piece.role {
            Role::Guard(_) | Role::Wait(_) | Role::Check => &[][..],
            Role::Only | Role::First | Role::Fast(..) | Role::Slow(_) => {
                &region.blocks[piece.block].insns
            }
        };
        for insn in insns {
            let control = emitter.float_control(&insn.op);
            // The runtime returns with the bits of the FPSCR.
            if control.is_some() || always_calls_runtime(&insn.op, emitter) {
                return Need::Known(control);
            }
        }
        Need::Following
    };
    let needs: Vec<_> = layout.pieces.iter().map(need).collect();
    let mut standard: Vec<_> = needs
        .iter()
        .map(|need| matches!(need, Need::Known(Some(FloatControl::Standard))))
        .collect();
    loop {
        let mut changed = false;
        for (index, need) in needs.iter().enumerate() {
            if matches!(need, Need::Following)
                && !standard[index]
                && successors[index].iter().any(|&next| standard[next])
            {
                standard[index] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let control = |standard| {
        if standard {
            FloatControl::Standard
        } else {
            FloatControl::Fpscr
        }
    };
    standard.into_iter().map(control).collect()
}

/// The block of the region at `target`.
pub(super) fn block_at(region: &Region, target: u64) -> Option<usize> {
    region
        .blocks
        .iter()
        .position(|block| block.start() == target)
}

/// Whether the code of an operation calls the runtime for all operands.
pub(super) fn always_calls_runtime<E: HostEmitter>(op: &Op, emitter: &E) -> bool {
    match op {
        Op::System(_) | Op::Raise | Op::Callout(_) | Op::Simd(SimdOp::Helper) => true,
        Op::Simd(op @ (SimdOp::Scalar(_) | SimdOp::Vector(_))) => {
            emitter.runtime_use(op) == RuntimeUse::Always
        }
        _ => false,
    }
}

/// Whether translations stay valid across an operation as long as its operands
/// do not need the runtime. An exclusive access changes the translations for
/// stores, and a change of the mode or of the address translation changes all.
pub(super) fn keeps_translations<E: HostEmitter>(op: &Op, emitter: &E) -> bool {
    let is_exclusive = matches!(
        op,
        Op::LoadExclusive(_) | Op::StoreExclusive { .. } | Op::ClearExclusive
    );
    !is_exclusive && !op.changes_state() && !always_calls_runtime(op, emitter)
}

impl<E: HostEmitter> Driver<'_, E> {
    /// Emits a piece of the region.
    fn piece(&mut self, piece: usize) {
        self.piece = piece;
        let Piece { block, role } = self.layout.pieces[piece];
        self.emitter.bind(self.labels[piece]);
        match role {
            Role::Guard(_) => self.note_cold(),
            _ => self.note_instruction(self.region.blocks[block].pc),
        }
        if self.layout.entry(block) == piece {
            self.offsets[block] = Some(self.emitter.position());
        }
        self.emitter.set_exchanges(self.placement.of(block));
        self.emitter.set_flag_sources(self.flags.start(piece));
        match role {
            Role::Only | Role::First | Role::Slow(_) => self.block(block),
            Role::Check => {
                self.start_block(block, 0);
                self.enter_body(block);
            }
            Role::Guard(index) => self.guard(index),
            Role::Fast(index, round) => self.fast_block((index, round), block),
            Role::Wait(index) => self.wait(index),
        }
    }

    fn block(&mut self, index: usize) {
        let region = self.region;
        let block = &region.blocks[index];
        // A load in this block whose store is in a later one.
        let open_pair = self
            .pairs
            .iter()
            .find(|(pair, _)| pair.load.0 == index && !pair.following.is_empty())
            .cloned();
        let reserve = open_pair.as_ref().map_or(0, |(pair, _)| {
            let blocks = pair.following.iter();
            blocks
                .map(|&next| region.blocks[next].insns.len() as u32)
                .sum()
        });
        self.start_block(index, reserve);
        if let Some(body) = self.bodies[self.piece] {
            self.emitter.bind(body);
        }

        let role = self.layout.pieces[self.piece].role;
        let segments = segments(block, A32_WINDOWS, |_| false, &self.emitter);
        let runtime = runtime_uses(block, &segments, |_| false, &self.emitter);
        let live = self.live_flags(block, &runtime);
        let mut segments = segments.into_iter().peekable();
        for (position, insn) in block.insns.iter().enumerate() {
            self.note_instruction(insn.pc);
            if role == Role::First && self.branch_to_next_piece(block, insn) {
                return;
            }
            if let Some(segment) = segments.next_if(|segment| segment.first == position) {
                self.begin_segment(segment);
            }
            self.return_from_fast_copy((index, position));
            self.route((index, position), insn);
            let emission = self.emission((index, position), &insn.op);
            let class = self.instruction(block, position, live[position], emission);
            self.record_accesses(insn);
            if role != Role::First {
                self.classes.push(class);
            }
            self.finish_segment(index, position);
            self.bind_ends_of_pairs((index, position));
        }
        self.emitter.set_route(Route::default());
        self.close_group();

        if let Some((pair, end)) = open_pair {
            self.finish_pair(&pair, end);
            return;
        }
        if block.is_closed() {
            if !self.place_return(block) {
                self.flush();
            }
            return;
        }
        let next = block.next_start();
        self.settle(next);
        if self.target(next) == Some(self.piece + 1) && !self.emitter.stubs_due() {
            return;
        }
        self.go_to(next);
        self.flush();
    }

    /// Goes on behind the check of the block, for which the code has looked at the budget.
    fn enter_body(&mut self, block: usize) {
        let body = self.bodies[self.layout.piece(block, Role::Only)];
        self.emitter.jump(body.expect("the piece has other checks"));
    }

    /// Keeps what the host code of `insn` has done with the extension registers.
    pub(super) fn record_accesses(&mut self, insn: &Insn) {
        let accesses = self.emitter.register_accesses().into_iter();
        self.accesses[self.piece].extend(accesses.map(|access| BlockAccess {
            access,
            is_conditional: insn.condition.is_some(),
        }));
    }

    pub(super) fn note_instruction(&self, pc: u32) {
        let position = positions::Position::Instruction(u64::from(pc));
        positions::note(self.emitter.position(), position);
    }

    fn note_cold(&self) {
        positions::note(self.emitter.position(), positions::Position::Cold);
    }

    /// Where the code that calls the runtime for the instruction at `position`
    /// of the active segment starts.
    pub(super) fn segment_retreat(&self, position: usize) -> Option<Label> {
        let active = self.segment.as_ref()?;
        Some(active.retreats[position - active.segment.first])
    }

    fn begin_segment(&mut self, segment: Segment) {
        let retreats = (segment.first..=segment.last())
            .map(|_| self.emitter.new_label())
            .collect();
        self.segment = Some(ActiveSegment { segment, retreats });
    }

    /// Opens the windows for the instruction at `at` and tells the emitter what to
    /// do when it needs the runtime.
    fn route(&mut self, at: Position, insn: &Insn) {
        let Some(active) = self.segment.take() else {
            let lookup = self.lookup(at, insn);
            self.emitter.set_route(Route {
                lookup,
                ..Route::default()
            });
            return;
        };
        let position = at.1;
        let retreat = active.retreats[position - active.segment.first];
        for window in &active.segment.windows {
            if window.opened == position {
                debug_assert!(insn.condition.is_none());
                self.close_group();
                self.open_window(at.0, &active.segment, window, retreat);
            }
        }
        let window = active.segment.window_at(position);
        let lookup = if window.is_some() {
            Lookup::default()
        } else {
            self.lookup(at, insn)
        };
        self.emitter.set_route(Route {
            retreat: Some(retreat),
            window,
            pin: None,
            lookup,
        });
        self.segment = Some(active);
    }

    /// How the access of the instruction at `at` finds its page, if it has one and
    /// neither a window nor a pin.
    pub(super) fn lookup(&mut self, at: Position, insn: &Insn) -> Lookup {
        let service = self.service_kind(&insn.op);
        let is_plain = matches!(service, Some(ServiceKind::Access { as_user: false, .. }));
        if !is_plain || insn.op.is_synchronization() {
            return Lookup::default();
        }
        let distance = self.deciding.distance_of_load(at, &insn.op);
        self.lookup_at(insn.pc, distance)
    }

    /// The same for the instruction at the address `pc`. If it does not look at a recent
    /// page, it expects the `distance`.
    fn lookup_at(&mut self, pc: u32, distance: Option<usize>) -> Lookup {
        if self.scattered.contains(&u64::from(pc)) {
            return Lookup::Table { distance };
        }
        self.compared.push(pc.into());
        Lookup::Recent { pc }
    }

    /// Opens a window of a segment of `block`.
    pub(super) fn open_window(
        &mut self,
        block: usize,
        segment: &Segment,
        window: &Window,
        miss: Label,
    ) {
        let mut accesses = segment.accesses(window);
        let decides = accesses.any(|position| self.deciding.contains((block, position)));
        let distance = decides.then(|| deciding_loads::distance_of(window.base));
        let lookup = if window.as_user {
            Lookup::default()
        } else {
            let opener = &self.region.blocks[block].insns[window.opened];
            self.lookup_at(opener.pc, distance.flatten())
        };
        self.emitter.open_window(window, lookup, miss);
    }

    /// Ends the segment if `position` is that of its last instruction.
    fn finish_segment(&mut self, block: usize, position: usize) {
        let is_last = |active: &mut ActiveSegment| active.segment.last() == position;
        let Some(active) = self.segment.take_if(is_last) else {
            return;
        };
        self.emitter.set_route(Route::default());
        self.close_group();
        let is_open = position + 1 < self.region.blocks[block].insns.len()
            || !self.region.blocks[block].is_closed();
        let end = is_open.then(|| {
            let end = self.emitter.new_label();
            self.emitter.bind(end);
            end
        });
        self.copies.push(PendingCopy {
            piece: self.piece,
            first: active.segment.first,
            retreats: active.retreats,
            end,
        });
    }

    /// Places the out-of-line code. The preceding code must not fall
    /// through.
    pub(super) fn flush(&mut self) {
        self.note_cold();
        self.emitter.flush_stubs();
        self.exits_of_fast_copies();
        if self.copies.is_empty() {
            self.detours();
            return;
        }
        for copy in std::mem::take(&mut self.copies) {
            self.runtime_copy(&copy);
        }
        self.detours();
        self.emitter.flush_stubs();
    }

    /// Emits the copy of a segment in which each access has its own check
    /// and service call.
    fn runtime_copy(&mut self, copy: &PendingCopy) {
        let current = std::mem::replace(&mut self.piece, copy.piece);
        let block = &self.region.blocks[self.layout.pieces[copy.piece].block];
        let runtime = runtime_uses(block, &[], |_| false, &self.emitter);
        let live = self.live_flags(block, &runtime);
        self.emitter.set_exchanges(self.exchanges());
        for (position, &retreat) in (copy.first..).zip(&copy.retreats) {
            self.close_other_group(&block.insns[position]);
            self.emitter.bind(retreat);
            self.instruction(block, position, live[position], Emission::Ordinary);
        }
        self.close_group();
        if let Some(end) = copy.end {
            self.emitter.jump(end);
        }
        // The plan is for the main path.
        self.emitter.register_accesses();
        self.piece = current;
    }

    /// Emits the code through which blocks are entered from outside that run
    /// under other control bits than those of the FPSCR, that start with
    /// copies of extension registers, that rely on a budget taken before or whose
    /// check relies on flags of the code before it, or whose guest registers have
    /// exchanged their places. A block whose instructions rely on such flags has no
    /// entry. For a block to which a call returns, the code can already be
    /// [behind the call](Self::place_return).
    fn outside_entries(&mut self) {
        for index in 0..self.region.blocks.len() {
            let known = self.returns.iter().find(|(block, _)| *block == index);
            if let Some(&(_, offset)) = known {
                self.offsets[index] = Some(offset);
            } else if !self.has_outside_entry(index) {
                self.offsets[index] = None;
            } else if !self.is_entry(index) || self.emitter.needs_entry(self.entry_label(index)) {
                self.offsets[index] = Some(self.emitter.position());
                self.enter_from_outside(index);
            }
        }
    }

    /// Whether code from outside can enter a block.
    pub(super) fn has_outside_entry(&self, block: usize) -> bool {
        let entry = self.layout.entry(block);
        !self.flags.relies_on_origins(entry) || self.flags.has_own_check(entry)
    }

    /// Whether it enters the block where the code of the region does, unless the emitted
    /// code [says otherwise](HostEmitter::needs_entry).
    pub(super) fn is_entry(&self, block: usize) -> bool {
        let has_own_check = self.flags.has_own_check(self.layout.entry(block));
        self.plan.is_head(block) && !has_own_check && self.placement.of(block).is_empty()
    }

    fn entry_label(&self, block: usize) -> Label {
        self.labels[self.layout.entry(block)]
    }

    /// Emits the code through which other code enters a block.
    pub(super) fn enter_from_outside(&mut self, block: usize) {
        let has_own_check = self.flags.has_own_check(self.layout.entry(block));
        self.emitter.arrive_from_outside();
        self.emitter.set_exchanges(Exchanges::default());
        self.emitter.set_flag_sources(FlagSources::default());
        if !self.plan.is_head(block) || has_own_check {
            let start = self.region.blocks[block].start();
            self.emitter.enter_block(self.plan.taken(block), 0, start);
        }
        self.emitter.exchange_registers(self.placement.of(block));
        if has_own_check {
            self.enter_body(block);
        } else {
            self.emitter.jump(self.entry_label(block));
        }
    }

    /// How the instruction at `at` runs in its block.
    fn emission(&self, at: Position, op: &Op) -> Emission {
        let has_pair = |is_member: &dyn Fn(&ExclusivePair) -> bool| {
            self.pairs.iter().any(|(p, _)| is_member(p))
        };
        match op {
            Op::LoadExclusive(_) | Op::StoreExclusive { .. } if !self.is_shared => {
                Emission::Ordinary
            }
            Op::LoadExclusive(_) if has_pair(&|pair| pair.load == at) => Emission::PairedLoad,
            // In a later block than the load, the store has two copies. This
            // one is for code that comes from elsewhere.
            Op::StoreExclusive { .. }
                if has_pair(&|pair| pair.store == at && pair.following.is_empty()) =>
            {
                Emission::PairedStore
            }
            Op::LoadExclusive(_) | Op::StoreExclusive { .. } => Emission::Unpaired,
            _ => Emission::Ordinary,
        }
    }

    /// Emits the code after a block whose exclusive load has its store in a
    /// later one: a copy of the instructions up to the store, which goes on
    /// after the original store.
    fn finish_pair(&mut self, pair: &ExclusivePair, end: Label) {
        let region = self.region;
        for &index in &pair.following {
            let block = &region.blocks[index];
            self.emitter.charge(block.insns.len() as u32);
            let runtime = runtime_uses(block, &[], |_| false, &self.emitter);
            let (live, _) = live_flags(&block.insns, &runtime, flags::ALL);
            let count = if index == pair.store.0 {
                pair.store.1 + 1
            } else {
                block.insns.len()
            };
            for position in 0..count {
                let emission = if (index, position) == pair.store {
                    Emission::PairedStore
                } else {
                    Emission::Ordinary
                };
                self.instruction(block, position, live[position], emission);
            }
            self.close_group();
        }
        self.emitter.jump(end);
        self.emitter.register_accesses();
        self.flush();
    }

    /// Places the labels after an exclusive store, where the copies of it go
    /// on.
    fn bind_ends_of_pairs(&mut self, store: Position) {
        let ends: Vec<Label> = self
            .pairs
            .iter()
            .filter(|(pair, _)| pair.store == store && !pair.following.is_empty())
            .map(|&(_, end)| end)
            .collect();
        if ends.is_empty() {
            return;
        }
        self.close_group();
        for end in ends {
            self.emitter.bind(end);
        }
    }

    /// Emits the instruction at `position` of `block` and tells how it runs. `live` are
    /// the flags that a later instruction or exit can observe.
    pub(super) fn instruction(
        &mut self,
        block: &Block,
        position: usize,
        live: u8,
        emission: Emission,
    ) -> Class {
        let sources = [position, position + 1].map(|at| self.flags.sources(self.piece, at));
        self.emitter.set_flag_sources(sources[0]);
        let delayed = sources[1].missing() & block.insns[position].op.flags_written();
        let live = LiveFlags {
            stored: live & !delayed,
            delayed,
        };
        let class = self.instruction_with_flags((block, position), live, emission);
        self.emitter.set_flag_sources(sources[1]);
        class
    }

    fn instruction_with_flags(
        &mut self,
        (block, position): (&Block, usize),
        live: LiveFlags,
        emission: Emission,
    ) -> Class {
        let insn = &block.insns[position];
        let site = self.site_base + self.sites.len() as u32;
        let unretired = (block.insns.len() - position) as u32 + self.surplus();
        let service = |kind: ServiceKind, leaves: bool| ServiceSite {
            pc: insn.pc,
            size: insn.size,
            thumb: block.thumb,
            it: insn.it,
            unretired: unretired as u16,
            leaves,
            kind,
        };
        match (&insn.op, emission) {
            (Op::LoadExclusive(access), Emission::PairedLoad) => {
                self.enter_group(insn.condition);
                let load = insn.pc | u32::from(block.thumb);
                self.emitter.paired_load(access, load, site);
                let kind = ServiceKind::PairedLoad { size: access.size };
                // The runtime makes a reservation, which the paired store would
                // not use.
                self.sites.push(service(kind, true));
                return Class::Native;
            }
            (&Op::StoreExclusive { rd, access }, Emission::PairedStore) => {
                self.enter_group(insn.condition);
                self.emitter.paired_store(rd, &access, site);
                let kind = ServiceKind::PairedStore { rd, access };
                self.sites.push(service(kind, false));
                return Class::Native;
            }
            (&Op::StoreExclusive { rd, access }, Emission::Unpaired) => {
                self.enter_group(insn.condition);
                self.emitter.unpaired_store(rd, &access, site);
                self.sites.push(service(ServiceKind::UnpairedStore, false));
                return Class::Helper;
            }
            (_, Emission::Unpaired) => {
                self.enter_group(insn.condition);
                let served = Insn {
                    op: Op::System(CalloutFlow::Falls),
                    ..insn.clone()
                };
                self.sites.push(service(ServiceKind::System, false));
                return self.emitter.instruction(&served, site, live);
            }
            _ => {}
        }
        match insn.op {
            Op::Branch {
                target,
                thumb,
                link,
            } => {
                self.close_group();
                self.branch(insn.condition, branch_target(target, thumb), link);
                return Class::Native;
            }
            Op::CompareBranch {
                rn,
                nonzero,
                target,
            } => {
                // The architecture does not define this branch in an IT block.
                // The interpreter makes it conditional.
                self.enter_group(insn.condition);
                self.compare_branch(rn, nonzero, branch_target(target, block.thumb));
                return Class::Native;
            }
            _ => {}
        }
        let form = selects::form(&block.insns, position, |op| self.emitter.cost_of_select(op));
        if let (Form::Select, Some(condition)) = (form, insn.condition) {
            self.close_group();
            self.emitter.select(insn, condition);
            return Class::Native;
        }
        // The interpreter checks the condition of its instructions itself.
        let is_checked = form == Form::Branch && !matches!(insn.op, Op::Callout(_));
        self.enter_group(insn.condition.filter(|_| is_checked));

        // In a segment and in the fast copy of a loop, the other copy has the
        // site.
        let kind = self
            .service_kind(&insn.op)
            .filter(|_| self.segment.is_none() && self.fast_loop().is_none());
        self.emitter.set_flow(self.flow(insn));
        let class = self.emitter.instruction(insn, site, live);
        if let Some(kind) = kind {
            let leaves = insn.op.is_control() && !insn.op.is_served() && !insn.op.falls_through();
            self.sites.push(service(kind, leaves));
        }
        if insn.op.flags_written() != 0 || insn.op.is_served() {
            self.close_group();
        }
        class
    }

    /// Ends the condition group unless `insn` belongs to it.
    pub(super) fn close_other_group(&mut self, insn: &Insn) {
        if self.group.as_ref().map(|group| group.condition) != insn.condition {
            self.close_group();
        }
    }

    /// Makes the following code conditional on `condition`.
    pub(super) fn enter_group(&mut self, condition: Option<Condition>) {
        if self.group.as_ref().map(|group| group.condition) == condition {
            return;
        }
        self.close_group();
        if let Some(condition) = condition {
            let skip = self.emitter.new_label();
            self.emitter.jump_if(condition.invert(), skip);
            self.group = Some(ConditionGroup { condition, skip });
        }
    }

    pub(super) fn close_group(&mut self) {
        if let Some(group) = self.group.take() {
            self.emitter.bind(group.skip);
        }
    }

    fn branch(&mut self, condition: Option<Condition>, target: u64, link: Option<u32>) {
        let mut internal = self.internal(target);
        if condition.is_some() && internal.is_none() {
            internal = self.exit_of_fast_copy(target);
        }
        match (condition, internal, link) {
            (Some(condition), Some(label), None) => {
                let label = self.settle_aside(target, label);
                self.emitter.jump_if(condition, label);
            }
            (Some(condition), _, _) => {
                let skip = self.emitter.new_label();
                self.emitter.jump_if(condition.invert(), skip);
                self.branch_always(target, link);
                self.emitter.bind(skip);
                self.emitter.set_exchanges(self.exchanges());
            }
            (None, _, _) => self.branch_always(target, link),
        }
    }

    fn branch_always(&mut self, target: u64, link: Option<u32>) {
        self.settle(target);
        if let Some(link) = link {
            self.emitter.set_register(14, link);
            self.call(target);
        } else {
            self.go_to(target);
        }
    }

    fn compare_branch(&mut self, rn: u8, nonzero: bool, target: u64) {
        let internal = self.internal(target);
        if let Some(label) = internal.or_else(|| self.exit_of_fast_copy(target)) {
            let label = self.settle_aside(target, label);
            self.emitter.jump_if_register(rn, nonzero, label);
            return;
        }
        let skip = self.emitter.new_label();
        self.emitter.jump_if_register(rn, !nonzero, skip);
        self.settle(target);
        self.emitter.leave(target);
        self.emitter.bind(skip);
        self.emitter.set_exchanges(self.exchanges());
    }

    /// The registers that have exchanged their places in the current block.
    pub(super) fn exchanges(&self) -> Exchanges {
        self.placement.of(self.layout.pieces[self.piece].block)
    }

    /// The same for the code at `target`, if the region has a block there.
    pub(super) fn exchanges_at(&self, target: u64) -> Option<Exchanges> {
        block_at(self.region, target).map(|block| self.placement.of(block))
    }

    /// Continues at a target, inside the region if it has a block there.
    pub(super) fn go_to(&mut self, target: u64) {
        match self.internal(target) {
            Some(label) => self.emitter.jump(label),
            None if self.fast_loop().is_some() => self.leave_fast_copy(target),
            None => self.emitter.leave(target),
        }
    }

    pub(super) fn internal(&self, target: u64) -> Option<Label> {
        self.target(target).map(|piece| self.labels[piece])
    }

    /// The piece at which the current one goes on with the code at `target`. There
    /// is none outside of the region, or outside of the loop if the current piece
    /// belongs to a fast copy.
    pub(super) fn target(&self, target: u64) -> Option<usize> {
        self.layout
            .target(self.piece, block_at(self.region, target)?)
    }

    /// The service an instruction can need, or `None` if it never leaves
    /// native code.
    pub(super) fn service_kind(&self, op: &Op) -> Option<ServiceKind> {
        service_kind(op, &self.emitter)
    }

    /// The flags that each instruction of the current block has to leave behind, if the
    /// `runtime` sees the state in front of the instructions.
    pub(super) fn live_flags(&self, block: &Block, runtime: &[RuntimeUse]) -> Vec<u8> {
        let behind = self.flags.live_behind(self.piece);
        live_flags(&block.insns, runtime, behind).0
    }
}

/// The service an instruction can need, or `None` if it never leaves native code.
pub(super) fn service_kind<E: HostEmitter>(op: &Op, emitter: &E) -> Option<ServiceKind> {
    let access = |size: u32, write: bool| ServiceKind::Access {
        size: size as u16,
        write,
        as_user: false,
        single: None,
    };
    match op {
        Op::Load {
            dest,
            kind,
            address,
        } => Some(ServiceKind::Access {
            size: kind.size().into(),
            write: false,
            as_user: address.as_user,
            single: match dest {
                Dest::Reg(register) => {
                    let is_signed = matches!(kind, LoadKind::SignedHalf | LoadKind::SignedByte);
                    single_transfer(*register, is_signed, address)
                }
                _ => None,
            },
        }),
        Op::Store {
            source,
            size,
            address,
        } => Some(ServiceKind::Access {
            size: (*size).into(),
            write: true,
            as_user: address.as_user,
            single: match source {
                Value::Reg(register) => single_transfer(*register, false, address),
                _ => None,
            },
        }),
        Op::LoadDual { .. } => Some(access(8, false)),
        Op::StoreDual { .. } => Some(access(8, true)),
        Op::LoadMultiple { transfer, .. } => Some(access(transfer.size(), false)),
        Op::StoreMultiple { transfer, .. } => Some(access(transfer.size(), true)),
        Op::TableBranch { half, .. } => Some(access(1 << u32::from(*half), false)),
        Op::LoadExclusive(exclusive) => Some(ServiceKind::Reserve {
            size: exclusive.size,
        }),
        Op::StoreExclusive {
            access: exclusive, ..
        } => Some(access(u32::from(exclusive.size), true)),
        Op::ClearExclusive | Op::WriteStatus { .. } | Op::KeepSystemRegister { .. } => {
            Some(ServiceKind::System)
        }
        Op::LoadAcquire { size, .. } => Some(access(u32::from(*size), false)),
        Op::StoreRelease { size, .. } | Op::Swap { size, .. } => {
            Some(access(u32::from(*size), true))
        }
        Op::Simd(SimdOp::Helper) => Some(ServiceKind::Helper),
        Op::Simd(SimdOp::WriteFpscr { .. }) => Some(ServiceKind::System),
        Op::Simd(op @ (SimdOp::Scalar(_) | SimdOp::Vector(_))) => {
            (!emitter.runs_inline(op)).then_some(ServiceKind::Helper)
        }
        Op::Simd(op) => op.access().map(|(size, write)| access(size, write)),
        Op::System(_) => Some(ServiceKind::System),
        op if op.changes_state() => Some(ServiceKind::System),
        Op::Raise => Some(ServiceKind::Raise),
        Op::Callout(_) => Some(ServiceKind::Callout),
        _ => None,
    }
}

/// The transfer of `register` at `address`, unless the new value of the base
/// register depends on another register.
fn single_transfer(register: u8, is_signed: bool, address: &Address) -> Option<SingleTransfer> {
    let writeback = match (address.base, address.index, &address.offset) {
        (_, Index::Offset, _) => None,
        (Value::Reg(base), Index::Pre, _) => Some((base, 0)),
        (Value::Reg(base), Index::Post, Offset::Const(offset)) => Some((base, *offset)),
        _ => return None,
    };
    Some(SingleTransfer {
        register,
        is_signed,
        writeback,
    })
}

/// The jump target of a branch, which is the last instruction of an IT block or
/// outside of one.
pub(super) fn branch_target(pc: u32, thumb: bool) -> u64 {
    a32_jump_target(pc | u32::from(thumb), ItState::default().status())
}
