//! Emission of a region, independent of the host instruction set.
//!
//! The driver lays out the blocks, decides which condition flags an
//! instruction has to leave behind, puts conditional instructions behind
//! branches, emits the [segments](super::windows) that share translations
//! and numbers the service sites. A [`HostEmitter`] supplies the host code of
//! single instructions. It keeps [copies](super::copies) of extension
//! registers. The driver emits a region that uses these registers twice,
//! since only the code tells which copies it needs.

use super::copies::{self, Access, BlockAccess, BlockCopies};
use super::op::{
    Address, CalloutFlow, Dest, Exclusive, Index, Insn, ItState, LoadKind, Offset, Op, Value, flags,
};
use super::pairs::{self, ExclusivePair, Position};
use super::simd::SimdOp;
use super::windows::{self, Segment, Window, WindowUse};
use super::{
    Block, Class, CompiledRegion, Region, RegionConfig, ServiceKind, ServiceSite, SingleTransfer,
};
use crate::abi::aarch32::region::{A32_WINDOWS, a32_jump_target};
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
    /// The number of host registers for copies of extension registers.
    const COPIES: usize;

    fn new(config: &RegionConfig) -> Self;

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

    /// Charges `instructions` that an earlier block has reserved.
    fn charge(&mut self, instructions: u32);

    fn jump(&mut self, label: Label);
    fn jump_if(&mut self, condition: Condition, label: Label);
    fn jump_if_register(&mut self, rn: u8, nonzero: bool, label: Label);

    /// Goes on at a target outside the region. The control bits are then those
    /// of the FPSCR.
    fn leave(&mut self, target: u64);

    /// Whether the code at the label of an emitted block relies on more than
    /// the state between regions.
    fn needs_entry(&self, label: Label) -> bool;

    /// Goes to a block of the region from outside of it.
    fn enter_from_outside(&mut self, label: Label);

    /// The accesses to extension registers that the code since the last call
    /// makes, in their order.
    fn register_accesses(&mut self) -> Vec<Access>;

    /// Sets the route of the following instructions.
    fn set_route(&mut self, route: Route);

    /// Translates the addresses of a window. Goes to `miss` if one
    /// translation does not cover it.
    fn open_window(&mut self, window: &Window, miss: Label);

    /// Writes a constant to a guest register without changing the flags.
    fn set_register(&mut self, rd: u8, value: u32);

    /// Emits one instruction other than a direct branch. `site` is the
    /// number for its service call. `live` are the flags that a later
    /// instruction or exit can observe.
    fn instruction(&mut self, insn: &Insn, site: u32, live: u8) -> Class;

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

/// The code of the instructions that share one condition check.
struct ConditionGroup {
    condition: Condition,
    skip: Label,
}

/// How an instruction of a block is emitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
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
    block: usize,
    /// Position of the first instruction.
    first: usize,
    retreats: Vec<Label>,
    /// Where the block goes on after the segment, unless it ends with it.
    end: Option<Label>,
}

struct Driver<'a, E> {
    emitter: E,
    region: &'a Region,
    /// Whether other CPUs store to the memory.
    is_shared: bool,
    /// The exclusive pairs, each with the label after its store.
    pairs: Vec<(ExclusivePair, Label)>,
    /// What each block does with the extension registers.
    accesses: Vec<Vec<BlockAccess>>,
    segment: Option<ActiveSegment>,
    copies: Vec<PendingCopy>,
    /// The label of each block.
    labels: Vec<Label>,
    offsets: Vec<usize>,
    budgets: Vec<u32>,
    sites: Vec<ServiceSite>,
    classes: Vec<Class>,
    site_base: u32,
    group: Option<ConditionGroup>,
}

pub(super) fn compile<E: HostEmitter>(
    region: &Region,
    config: &RegionConfig,
    site_base: u32,
) -> CompiledRegion {
    let successors: Vec<_> = (0..region.blocks.len())
        .map(|index| successors(region, index))
        .collect();
    let unplanned = vec![BlockCopies::default(); region.blocks.len()];
    let (compiled, accesses) = emit::<E>(region, config, site_base, &successors, unplanned);
    let uses_registers = accesses
        .iter()
        .flatten()
        .any(|access| matches!(access.access, Access::Read(_)));
    if !uses_registers {
        return compiled;
    }
    let plan = copies::plan(&accesses, &successors, E::COPIES);
    emit::<E>(region, config, site_base, &successors, plan).0
}

/// Emits a region with the planned copies. Also returns what each block does
/// with the extension registers.
fn emit<E: HostEmitter>(
    region: &Region,
    config: &RegionConfig,
    site_base: u32,
    successors: &[Vec<usize>],
    copies: Vec<BlockCopies>,
) -> (CompiledRegion, Vec<Vec<BlockAccess>>) {
    let mut emitter = E::new(config);
    let labels = block_controls(region, successors, &emitter)
        .into_iter()
        .zip(copies)
        .map(|(control, copies)| emitter.new_block_label(control, copies))
        .collect();
    let mut driver = Driver {
        emitter,
        region,
        is_shared: config.shared,
        pairs: Vec::new(),
        accesses: vec![Vec::new(); region.blocks.len()],
        segment: None,
        copies: Vec::new(),
        labels,
        offsets: Vec::with_capacity(region.blocks.len()),
        budgets: Vec::with_capacity(region.blocks.len()),
        sites: Vec::new(),
        classes: Vec::new(),
        site_base,
        group: None,
    };
    if config.shared {
        let pairs = pairs::find(region, |op| driver.service_kind(op).is_none());
        driver.pairs = pairs
            .into_iter()
            .map(|pair| (pair, driver.emitter.new_label()))
            .collect();
    }
    for index in 0..region.blocks.len() {
        driver.block(index);
    }
    driver.outside_entries();
    let compiled = CompiledRegion {
        code: driver.emitter.finish(),
        blocks: driver.offsets,
        budgets: driver.budgets,
        sites: driver.sites,
        classes: driver.classes,
    };
    (compiled, driver.accesses)
}

/// The blocks of the region that the end of a block leads to.
fn successors(region: &Region, index: usize) -> Vec<usize> {
    let block = &region.blocks[index];
    let next = (!block.is_closed()).then(|| block.next_start());
    let target = block.insns.last().and_then(|insn| match insn.op {
        Op::Branch { target, thumb, .. } => Some(branch_target(target, thumb)),
        Op::CompareBranch { target, .. } => Some(branch_target(target, block.thumb)),
        _ => None,
    });
    [next, target]
        .into_iter()
        .flatten()
        .filter_map(|target| block_at(region, target))
        .collect()
}

/// The control bits that each block starts under: those of the first
/// operation that needs any, in the block or after it. If the paths after a
/// block differ, it has the bits for Advanced SIMD, so that a vector loop
/// does not switch them in each round.
fn block_controls<E: HostEmitter>(
    region: &Region,
    successors: &[Vec<usize>],
    emitter: &E,
) -> Vec<FloatControl> {
    /// What the instructions of a block say.
    enum Need {
        Known(Option<FloatControl>),
        /// The need of the blocks after it.
        Following,
    }
    let need = |block: &Block| {
        for insn in &block.insns {
            let control = emitter.float_control(&insn.op);
            // The runtime returns with the bits of the FPSCR.
            if control.is_some() || always_calls_runtime(&insn.op, emitter) {
                return Need::Known(control);
            }
        }
        Need::Following
    };
    let needs: Vec<_> = region.blocks.iter().map(need).collect();
    let mut standard: Vec<_> = needs
        .iter()
        .map(|need| matches!(need, Need::Known(Some(FloatControl::Standard))))
        .collect();
    loop {
        let mut changed = false;
        for (index, need) in needs.iter().enumerate() {
            if matches!(need, Need::Following)
                && !standard[index]
                && successors[index].iter().any(|&block| standard[block])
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
fn block_at(region: &Region, target: u64) -> Option<usize> {
    region
        .blocks
        .iter()
        .position(|block| block.start() == target)
}

/// Whether the code of an operation calls the runtime for all operands.
fn always_calls_runtime<E: HostEmitter>(op: &Op, emitter: &E) -> bool {
    match op {
        Op::System(_) | Op::Raise | Op::Callout(_) | Op::Simd(SimdOp::Helper) => true,
        Op::Simd(op @ (SimdOp::Scalar(_) | SimdOp::Vector(_))) => {
            emitter.runtime_use(op) == RuntimeUse::Always
        }
        _ => false,
    }
}

impl<E: HostEmitter> Driver<'_, E> {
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
        self.emitter.bind(self.labels[index]);
        self.offsets.push(self.emitter.position());
        self.note_instruction(block.pc);
        let count = block.insns.len() as u32;
        self.budgets.push(count + reserve);
        self.emitter.enter_block(count, reserve, block.start());

        let segments = self.segments(block);
        let live = self.live_flags(block, &segments);
        let mut segments = segments.into_iter().peekable();
        for (position, insn) in block.insns.iter().enumerate() {
            self.note_instruction(insn.pc);
            if let Some(segment) = segments.next_if(|segment| segment.first == position) {
                self.begin_segment(segment);
            }
            self.route(insn, position);
            let role = self.role((index, position), &insn.op);
            let class = self.instruction(block, position, live[position], role);
            let accesses = self.emitter.register_accesses().into_iter();
            self.accesses[index].extend(accesses.map(|access| BlockAccess {
                access,
                is_conditional: insn.condition.is_some(),
            }));
            self.classes.push(class);
            self.finish_segment(index, position);
            self.bind_ends_of_pairs((index, position));
        }
        self.close_group();

        if let Some((pair, end)) = open_pair {
            self.finish_pair(&pair, end);
            return;
        }
        if block.is_closed() {
            self.flush();
            return;
        }
        let next = block.next_start();
        let following = self.region.blocks.get(index + 1);
        let falls_into_next = following.is_some_and(|following| following.start() == next);
        if falls_into_next && !self.emitter.stubs_due() {
            return;
        }
        self.go_to(next);
        self.flush();
    }

    fn note_instruction(&self, pc: u32) {
        let position = positions::Position::Instruction(u64::from(pc));
        positions::note(self.emitter.position(), position);
    }

    /// The segments of a block. An exclusive access changes the translations
    /// for stores, and a change of the mode or of the address translation
    /// changes all, so no window lasts across one.
    fn segments(&self, block: &Block) -> Vec<Segment> {
        windows::plan(block, A32_WINDOWS, |op| {
            let is_exclusive = matches!(
                op,
                Op::LoadExclusive(_) | Op::StoreExclusive { .. } | Op::ClearExclusive
            );
            !is_exclusive && !op.changes_state() && !always_calls_runtime(op, &self.emitter)
        })
    }

    fn begin_segment(&mut self, segment: Segment) {
        let retreats = (segment.first..=segment.last())
            .map(|_| self.emitter.new_label())
            .collect();
        self.segment = Some(ActiveSegment { segment, retreats });
    }

    /// Opens the windows for the instruction at `position` and tells the
    /// emitter what to do when it needs the runtime.
    fn route(&mut self, insn: &Insn, position: usize) {
        let Some(active) = self.segment.take() else {
            return;
        };
        let retreat = active.retreats[position - active.segment.first];
        for window in &active.segment.windows {
            if window.opened == position {
                debug_assert!(insn.condition.is_none());
                self.close_group();
                self.emitter.open_window(window, retreat);
            }
        }
        self.emitter.set_route(Route {
            retreat: Some(retreat),
            window: active.segment.window_at(position),
        });
        self.segment = Some(active);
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
            block,
            first: active.segment.first,
            retreats: active.retreats,
            end,
        });
    }

    /// Places the out-of-line code. The preceding code must not fall
    /// through.
    fn flush(&mut self) {
        positions::note(self.emitter.position(), positions::Position::Cold);
        self.emitter.flush_stubs();
        if self.copies.is_empty() {
            return;
        }
        for copy in std::mem::take(&mut self.copies) {
            self.runtime_copy(&copy);
        }
        self.emitter.flush_stubs();
    }

    /// Emits the copy of a segment in which each access has its own check
    /// and service call.
    fn runtime_copy(&mut self, copy: &PendingCopy) {
        let block = &self.region.blocks[copy.block];
        let live = self.live_flags(block, &[]);
        for (position, &retreat) in (copy.first..).zip(&copy.retreats) {
            let condition = block.insns[position].condition;
            if self.group.as_ref().map(|group| group.condition) != condition {
                self.close_group();
            }
            self.emitter.bind(retreat);
            self.instruction(block, position, live[position], Role::Ordinary);
        }
        self.close_group();
        if let Some(end) = copy.end {
            self.emitter.jump(end);
        }
        // The plan is for the main path.
        self.emitter.register_accesses();
    }

    /// Emits the code through which blocks are entered from outside that run
    /// under other control bits than those of the FPSCR or that start with
    /// copies of extension registers.
    fn outside_entries(&mut self) {
        for (offset, &label) in self.offsets.iter_mut().zip(&self.labels) {
            if self.emitter.needs_entry(label) {
                *offset = self.emitter.position();
                self.emitter.enter_from_outside(label);
            }
        }
    }

    /// How the instruction at `at` runs in its block.
    fn role(&self, at: Position, op: &Op) -> Role {
        let has_pair = |is_member: &dyn Fn(&ExclusivePair) -> bool| {
            self.pairs.iter().any(|(p, _)| is_member(p))
        };
        match op {
            Op::LoadExclusive(_) | Op::StoreExclusive { .. } if !self.is_shared => Role::Ordinary,
            Op::LoadExclusive(_) if has_pair(&|pair| pair.load == at) => Role::PairedLoad,
            // In a later block than the load, the store has two copies. This
            // one is for code that comes from elsewhere.
            Op::StoreExclusive { .. }
                if has_pair(&|pair| pair.store == at && pair.following.is_empty()) =>
            {
                Role::PairedStore
            }
            Op::LoadExclusive(_) | Op::StoreExclusive { .. } => Role::Unpaired,
            _ => Role::Ordinary,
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
            let live = self.live_flags(block, &[]);
            let count = if index == pair.store.0 {
                pair.store.1 + 1
            } else {
                block.insns.len()
            };
            for position in 0..count {
                let role = if (index, position) == pair.store {
                    Role::PairedStore
                } else {
                    Role::Ordinary
                };
                self.instruction(block, position, live[position], role);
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

    /// Emits the instruction at `position` of `block` and tells how it runs.
    fn instruction(&mut self, block: &Block, position: usize, live: u8, role: Role) -> Class {
        let insn = &block.insns[position];
        let site = self.site_base + self.sites.len() as u32;
        let service = |kind: ServiceKind, leaves: bool| ServiceSite {
            pc: insn.pc,
            size: insn.size,
            thumb: block.thumb,
            it: insn.it,
            unretired: (block.insns.len() - position) as u16,
            leaves,
            kind,
        };
        match (&insn.op, role) {
            (Op::LoadExclusive(access), Role::PairedLoad) => {
                self.enter_group(insn.condition);
                let load = insn.pc | u32::from(block.thumb);
                self.emitter.paired_load(access, load, site);
                let kind = ServiceKind::PairedLoad { size: access.size };
                // The runtime makes a reservation, which the paired store would
                // not use.
                self.sites.push(service(kind, true));
                return Class::Native;
            }
            (&Op::StoreExclusive { rd, access }, Role::PairedStore) => {
                self.enter_group(insn.condition);
                self.emitter.paired_store(rd, &access, site);
                let kind = ServiceKind::PairedStore { rd, access };
                self.sites.push(service(kind, false));
                return Class::Native;
            }
            (&Op::StoreExclusive { rd, access }, Role::Unpaired) => {
                self.enter_group(insn.condition);
                self.emitter.unpaired_store(rd, &access, site);
                self.sites.push(service(ServiceKind::UnpairedStore, false));
                return Class::Helper;
            }
            (_, Role::Unpaired) => {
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
        // The interpreter checks the condition of its instructions itself.
        let is_callout = matches!(insn.op, Op::Callout(_));
        self.enter_group(insn.condition.filter(|_| !is_callout));

        // In a segment, the copy that calls the runtime has the site.
        let kind = self
            .service_kind(&insn.op)
            .filter(|_| self.segment.is_none());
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

    /// Makes the following code conditional on `condition`.
    fn enter_group(&mut self, condition: Option<Condition>) {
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

    fn close_group(&mut self) {
        if let Some(group) = self.group.take() {
            self.emitter.bind(group.skip);
        }
    }

    fn branch(&mut self, condition: Option<Condition>, target: u64, link: Option<u32>) {
        let internal = self.internal(target);
        match (condition, internal, link) {
            (Some(condition), Some(label), None) => self.emitter.jump_if(condition, label),
            (Some(condition), _, _) => {
                let skip = self.emitter.new_label();
                self.emitter.jump_if(condition.invert(), skip);
                self.link(link);
                self.go_to(target);
                self.emitter.bind(skip);
            }
            (None, _, _) => {
                self.link(link);
                self.go_to(target);
            }
        }
    }

    fn compare_branch(&mut self, rn: u8, nonzero: bool, target: u64) {
        if let Some(label) = self.internal(target) {
            self.emitter.jump_if_register(rn, nonzero, label);
            return;
        }
        let skip = self.emitter.new_label();
        self.emitter.jump_if_register(rn, !nonzero, skip);
        self.emitter.leave(target);
        self.emitter.bind(skip);
    }

    fn link(&mut self, link: Option<u32>) {
        if let Some(link) = link {
            self.emitter.set_register(14, link);
        }
    }

    /// Continues at a target, inside the region if it has a block there.
    fn go_to(&mut self, target: u64) {
        match self.internal(target) {
            Some(label) => self.emitter.jump(label),
            None => self.emitter.leave(target),
        }
    }

    fn internal(&self, target: u64) -> Option<Label> {
        block_at(self.region, target).map(|index| self.labels[index])
    }

    /// The service an instruction can need, or `None` if it never leaves
    /// native code.
    fn service_kind(&self, op: &Op) -> Option<ServiceKind> {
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
                (!self.emitter.runs_inline(op)).then_some(ServiceKind::Helper)
            }
            Op::Simd(op) => op.access().map(|(size, write)| access(size, write)),
            Op::System(_) => Some(ServiceKind::System),
            op if op.changes_state() => Some(ServiceKind::System),
            Op::Raise => Some(ServiceKind::Raise),
            Op::Callout(_) => Some(ServiceKind::Callout),
            _ => None,
        }
    }

    /// The flags each instruction of a block has to leave behind in the copy
    /// of the block that contains `segments`.
    ///
    /// The runtime observes the whole architectural state. That can only
    /// happen at an instruction with a service or at the end of the block,
    /// so a flag that is written again before either is dead. An access in a
    /// window has no service. It needs the flags only where the window is
    /// opened, because the code can go on in the other copy there.
    fn live_flags(&self, block: &Block, segments: &[Segment]) -> Vec<u8> {
        let mut opens = vec![false; block.insns.len()];
        let mut is_covered = vec![false; block.insns.len()];
        for segment in segments {
            for (position, window) in (segment.first..).zip(&segment.uses) {
                is_covered[position] = window.is_some();
            }
            for window in &segment.windows {
                opens[window.opened] = true;
            }
        }
        let mut live = flags::ALL;
        let mut result = vec![0; block.insns.len()];
        for (position, insn) in block.insns.iter().enumerate().rev() {
            result[position] = live;
            let has_service = self.service_kind(&insn.op).is_some();
            if opens[position] || has_service && !is_covered[position] {
                live = flags::ALL;
                continue;
            }
            if insn.condition.is_none() {
                live &= !insn.op.flags_written();
            }
            live |= insn.op.flags_read();
            if let Some(condition) = insn.condition {
                live |= flags::read_by(condition);
            }
        }
        result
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
fn branch_target(pc: u32, thumb: bool) -> u64 {
    a32_jump_target(pc | u32::from(thumb), ItState::default().status())
}
