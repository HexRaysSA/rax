//! Compiler for RISC-V regions shared by the AArch64 and x86-64 hosts.
//!
//! Frequently used guest registers stay in host registers for the whole
//! region. An exit writes back the registers that may have changed, so the
//! guest state is precise wherever native execution can stop: before a faulting
//! instruction, at a block boundary and around every runtime callback that reads
//! it. Paths that need the runtime are emitted after the blocks.

mod analysis;
mod atomics;
mod calls;
mod crypto;
mod csr;
mod directed;
mod distances;
mod environment;
mod exits;
mod fp;
mod host_calls;
mod integer;
mod integral;
pub(in crate::lower::cross::riscv) mod masm;
mod memory;
mod modes;
mod page_loops;
mod recent_pages;
mod reservations;
pub(in crate::lower::cross::riscv) mod return_tables;
mod runs;
mod shifted;
mod significand;
mod values;
mod vector;
mod vector_elements;
mod vector_estimate;
mod vector_fixed;
mod vector_float;
mod vector_loop;
mod vector_mask;
mod vector_memory;
mod vector_ops;
mod vector_permute;
mod vector_plan;
mod vector_underflow;

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use self::analysis::{Analysis, HostRegisters, RegSet};
use self::host_calls::HostCalls;
use self::masm::{Alu, Cc, Gpr, Label, Masm};
use self::page_loops::PageLoops;
use self::values::state_offset;
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::hash::{FastHashMap, FastHashSet};
use crate::ir::ops::OpKind;
use crate::ir::types::{BlockId, VReg, VirtualId};
use crate::ir::{CallTarget, SmirBlock, SmirFunction, Terminator, TrapKind};
use crate::lower::cross::riscv::lowerer::{RegionCode, RegionOptions};
use crate::lower::positions::{self, Position};
use crate::lower::{LowerError, LowerResult};
use crate::optimize::constant_objects::constant_objects;
use crate::optimize::deciding_loads::deciding_loads;

#[cfg(all(
    test,
    feature = "jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(in crate::lower::cross::riscv) use self::exits::SLICE;
pub(in crate::lower::cross::riscv) use self::fp::Inline;
pub(in crate::lower::cross::riscv) use self::vector::is_vector_type;

/// Where a virtual register lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    Register(Gpr),
    /// Offset from the frame base.
    Slot(i32),
    Constant(u64),
}

/// Compile-time knowledge at one point of the region.
#[derive(Clone, Debug, Default)]
struct State {
    /// Pinned registers whose state copy may be stale.
    dirty: RegSet,
    /// Pinned floating-point registers that hold a binary32 value.
    singles: u32,
    /// Members of `singles` whose upper 32 bits are not all ones yet.
    unboxed: u32,
    facts: vector::Facts,
    places: HashMap<VirtualId, Place>,
    free: Vec<Gpr>,
    /// Translations that later accesses of the block use again.
    runs: Vec<runs::ActiveRun>,
    /// Instructions of the current block that are already counted as retired.
    counted: u64,
    /// The host floating-point environment is the one the guest selected, except
    /// for a deferred rounding mode.
    environment: bool,
    rounding: environment::Rounding,
    /// The reservation of an LR may be open.
    open_reservation: bool,
    /// The bits of `v0` alone tell which elements of the vector instruction
    /// that is being compiled are active.
    lanes_from_mask: bool,
    pc: u64,
    /// First unused frame slot. Blocks reuse the slots of other blocks.
    next_slot: i32,
}

/// Largest region frame. A region that needs more has too many values that are
/// live across blocks.
const MAX_FRAME: usize = 16 * 1024;

type ColdCode<'a, M> = Box<dyn FnOnce(&mut Engine<'a, M>) -> Result<(), LowerError> + 'a>;

struct Cold<'a, M: Masm> {
    entry: Label,
    state: State,
    code: ColdCode<'a, M>,
}

/// Byte offsets inside the region frame.
mod frame {
    /// Stack arguments of a call.
    pub const OUTGOING: i32 = 0;
    pub const ENVIRONMENT: i32 = 32;
    /// Result a callback stores through a pointer, or values of a floating-point
    /// operation.
    pub const RESULT: i32 = 40;
    /// Operands of a comparison whose flags are lost before their last use.
    pub const COMPARISON: i32 = 48;
    /// Retired count at which the retirement register reaches 0: the end of the slice.
    pub const BUDGET: i32 = 64;
    /// Host address of a vector access.
    pub const HOST_ADDRESS: i32 = 72;
    /// Rounding mode of the guest when the host environment was last selected.
    pub const ROUNDING: i32 = 80;
    /// Host address and size of a vector access that continues in the next page.
    pub const NEXT_PAGE: i32 = 88;
    pub const BYTES: i32 = 96;
    /// Values of a page loop that have no host register.
    pub const PAGE_COUNT: i32 = 104;
    pub const PAGE_ADDENDS: i32 = 112;
    pub const INTEGERS: i32 = PAGE_ADDENDS + 8 * super::page_loops::MAX_STREAMS as i32;
    pub const SIMD: i32 = INTEGERS + 32 * 8;
    pub const VIRTUALS: i32 = SIMD + 32 * 16;
}

pub(in crate::lower::cross::riscv) struct Engine<'a, M: Masm> {
    m: M,
    func: &'a SmirFunction,
    options: &'a RegionOptions,
    /// The loops of `func` with two copies.
    pages: Option<&'a PageLoops>,
    /// Loads that expect the last distance of their base register.
    deciding: FastHashSet<(BlockId, usize)>,
    /// Addresses of the objects that the program names, by the operations that access
    /// them.
    objects: FastHashMap<(BlockId, usize), u64>,
    /// Guest PCs of the accesses that look at a recent page.
    compared_pages: BTreeSet<u64>,
    regions: Analysis,
    inline: Inline,
    exact_budget: bool,
    /// The region changes `frm`, so operations that use it check it first.
    writes_fcsr: bool,
    state: State,
    labels: HashMap<BlockId, Label>,
    host_calls: HostCalls,
    cold: VecDeque<Cold<'a, M>>,
    tails: HashMap<exits::TailKey, Label>,
    leave: Label,
    dispatch: Label,
    dispatch_used: bool,
    /// The code for the end of a slice.
    next_slice: Label,
    next_slice_used: bool,
    /// Frame slots of virtual registers that are live across blocks.
    shared_slots: HashMap<VirtualId, i32>,
    /// End of the shared slots.
    block_slots: i32,
    /// End of the highest slot any block uses.
    slots_end: i32,
    /// Last use of every virtual register in the current block.
    last_use: HashMap<VirtualId, usize>,
    /// The terminator's condition is still in the host flags.
    fused: Option<(VirtualId, Cc)>,
    /// Operands of the last comparison when its flags may be lost.
    saved_comparison: Option<integer::SavedComparison>,
    /// Block position of an operation that was combined with an earlier one.
    skip: Option<usize>,
    /// Index of the current block.
    block: usize,
    frame_size: u32,
}

pub(super) fn unsupported<T>(what: impl std::fmt::Display) -> Result<T, LowerError> {
    Err(LowerError::UnsupportedOp {
        op: format!("RISC-V region compiler: {what}"),
    })
}

/// Compile `func`.
pub(in crate::lower::cross::riscv) fn compile<M: Masm>(
    m: M,
    func: &SmirFunction,
    options: &RegionOptions,
    inline: Inline,
    max_temporaries: usize,
) -> Result<RegionCode, LowerError> {
    let host = HostRegisters {
        saved: M::SAVED,
        volatile: M::VOLATILE,
        simd: M::SIMD,
        max_temporaries,
        early_underflow: M::EARLY_UNDERFLOW,
    };
    if func.get_block(func.entry).is_none() {
        return Err(LowerError::UndefinedLabel {
            label: format!("entry block {}", func.entry.0),
        });
    }
    let pages = PageLoops::new(func, options);
    let pages = pages.as_ref();
    let (func, options) = pages.map_or((func, options), |pages| (&pages.func, &pages.options));
    let exact_budget = options.exits.exact_budget;
    let regions = Analysis::new(func, options, &host, inline, pages);
    let mut m = m;
    let leave = m.new_label();
    let dispatch = m.new_label();
    let next_slice = m.new_label();
    let host_calls = HostCalls::new(&mut m, func, options);
    let writes_fcsr = func.blocks.iter().flat_map(|block| &block.ops).any(|op| {
        !matches!(op.kind, OpKind::RvFp { .. } | OpKind::RvVector { .. })
            && op.kind.dests().iter().any(|&reg| {
                analysis::guest_register(reg) == Some(analysis::Guest::Int(analysis::FCSR))
            })
    }) || !options.exits.callouts.is_empty();
    let engine = Engine {
        m,
        func,
        options,
        pages,
        deciding: if options.expects_distances {
            deciding_loads(func)
        } else {
            FastHashSet::default()
        },
        objects: if options.scattered.is_some() {
            constant_objects(func)
        } else {
            FastHashMap::default()
        },
        compared_pages: BTreeSet::new(),
        regions,
        inline,
        exact_budget,
        writes_fcsr,
        state: State::default(),
        labels: HashMap::new(),
        host_calls,
        cold: VecDeque::new(),
        tails: HashMap::new(),
        leave,
        dispatch,
        dispatch_used: false,
        next_slice,
        next_slice_used: false,
        shared_slots: HashMap::new(),
        block_slots: frame::VIRTUALS,
        slots_end: frame::VIRTUALS,
        last_use: HashMap::new(),
        fused: None,
        saved_comparison: None,
        skip: None,
        block: 0,
        frame_size: 0,
    };
    engine.run()
}

impl<'a, M: Masm> Engine<'a, M> {
    fn run(mut self) -> Result<RegionCode, LowerError> {
        for block in &self.func.blocks {
            let label = self.m.new_label();
            self.labels.insert(block.id, label);
        }
        self.assign_shared_slots();

        // The frame size is only known after the last block, so the slots of a
        // block are bounded by its number of virtual registers up front.
        let slots = self.count_block_slots();
        let size = (self.block_slots as usize + slots * 8 + 15) & !15;
        if size > MAX_FRAME {
            return Err(LowerError::StackOverflow {
                required: size,
                limit: MAX_FRAME,
            });
        }
        self.frame_size = size as u32;
        // Other regions continue at offset 0, with the registers of the host
        // saved and the state pointer in its register.
        let start = self.m.new_label();
        self.m.bind(start);
        self.m.allocate_frame(self.frame_size);
        let order = self.regions.order.clone();
        self.enter_region(order[0])?;

        for (position, &index) in order.iter().enumerate() {
            let next = order.get(position + 1).map(|&i| self.func.blocks[i].id);
            self.lower_block(index, next)?;
        }
        self.note_position(Position::Cold);
        self.emit_cold()?;
        if self.dispatch_used {
            // Its call has code out of line as well.
            self.emit_dispatch()?;
            self.emit_cold()?;
        }
        if self.next_slice_used {
            self.emit_next_slice();
        }
        self.m.bind(self.leave);
        self.m.release_frame(self.frame_size);
        self.m.restore_host();

        let entry = self.m.new_label();
        self.m.bind(entry);
        self.m.save_host();
        // Callbacks read `x0` from the state.
        self.m.imm(M::T0, 0);
        self.m.store(M::T0, M::STATE, state_offset(0), 8);
        self.m.jump(start);

        if self.slots_end as usize > size {
            return unsupported("frame slots exceed the reserved size");
        }
        let code = self.m.finish()?;
        let block_offsets = self
            .labels
            .iter()
            .map(|(&id, &label)| (id, self.m.offset_of(label)))
            .collect();
        let result = LowerResult {
            code_size: code.len(),
            entry_offset: self.m.offset_of(entry),
            block_offsets,
            relocations: Vec::new(),
            stack_size: size + M::SAVED_BYTES,
        };
        Ok(RegionCode {
            bytes: code,
            result,
            compared_pages: self.compared_pages.into_iter().collect(),
        })
    }

    fn note_position(&mut self, position: Position) {
        let here = self.m.new_label();
        self.m.bind(here);
        positions::note(self.m.offset_of(here), position);
    }

    /// Emit the code that [`Self::cold`] collected.
    fn emit_cold(&mut self) -> Result<(), LowerError> {
        while let Some(cold) = self.cold.pop_front() {
            self.m.bind(cold.entry);
            self.state = cold.state;
            (cold.code)(self)?;
        }
        Ok(())
    }

    /// Most slots a single block can use: one per virtual register it names and
    /// one per phi of its successors, all of which may be staged at once.
    fn count_block_slots(&self) -> usize {
        let phis = self.func.blocks.iter().map(|block| block.phis.len());
        let phis = phis.max().unwrap_or(0);
        let names = self.func.blocks.iter().map(|block| {
            let mut ids: HashSet<VirtualId> = HashSet::new();
            for op in &block.ops {
                ids.extend(op.kind.dests().into_iter().filter_map(virtual_id));
                ids.extend(op.kind.source_vregs().into_iter().filter_map(virtual_id));
            }
            ids.len()
        });
        names.max().unwrap_or(0) + phis + 1
    }

    fn new_slot(&mut self) -> i32 {
        let slot = self.state.next_slot;
        self.state.next_slot += 8;
        self.slots_end = self.slots_end.max(self.state.next_slot);
        slot
    }

    /// Give a frame slot to every virtual register that a block reads without
    /// defining it first.
    fn assign_shared_slots(&mut self) {
        let mut shared = Vec::new();
        for block in &self.func.blocks {
            let mut defined = HashSet::new();
            for phi in &block.phis {
                shared.extend(virtual_id(phi.dst));
                shared.extend(phi.sources.iter().filter_map(|&(_, reg)| virtual_id(reg)));
            }
            for op in &block.ops {
                let sources = op.kind.source_vregs();
                shared.extend(
                    sources
                        .into_iter()
                        .filter_map(virtual_id)
                        .filter(|id| !defined.contains(id)),
                );
                defined.extend(op.kind.dests().into_iter().filter_map(virtual_id));
            }
            shared.extend(
                analysis::terminator_uses(&block.terminator)
                    .into_iter()
                    .filter_map(virtual_id)
                    .filter(|id| !defined.contains(id)),
            );
        }
        for id in shared {
            let next = self.block_slots;
            if *self.shared_slots.entry(id).or_insert(next) == next {
                self.block_slots += 8;
            }
        }
        self.slots_end = self.block_slots;
    }

    /// Run `code` out of line with the current state. Returns its entry.
    fn cold(&mut self, code: impl FnOnce(&mut Self) -> Result<(), LowerError> + 'a) -> Label {
        let entry = self.m.new_label();
        self.cold.push_back(Cold {
            entry,
            state: self.state.clone(),
            code: Box::new(code),
        });
        entry
    }

    fn lower_block(&mut self, index: usize, next: Option<BlockId>) -> Result<(), LowerError> {
        let block = &self.func.blocks[index];
        let label = self.labels[&block.id];
        self.m.bind(label);
        self.state = State {
            dirty: self.regions.dirty_in[index],
            singles: self.regions.single_in[index],
            unboxed: self.regions.single_in[index],
            facts: self.regions.facts_in[index],
            places: HashMap::new(),
            free: self.regions.temporaries.clone(),
            runs: Vec::new(),
            counted: 0,
            environment: self.regions.has_float_environment,
            rounding: environment::Rounding::default(),
            open_reservation: self.regions.reservations.open_in[index],
            lanes_from_mask: false,
            pc: block.guest_pc,
            next_slot: self.block_slots,
        };
        self.fused = None;
        self.saved_comparison = None;
        self.skip = None;
        self.block = index;
        self.note_position(Position::Instruction(block.guest_pc));
        if let Some(role) = self.pages.and_then(|pages| pages.role(block.id)) {
            self.prepare_successors(index)?;
            return self.lower_page_block(role, next);
        }
        let count = self
            .options
            .block_insn_counts
            .get(&block.id)
            .copied()
            .unwrap_or(0);
        if self.exact_budget && count > 0 {
            if self.pages.is_some_and(|pages| pages.is_covered(block.id)) {
                self.count_covered_block(count)?;
            } else {
                self.emit_budget_check(block.guest_pc, count)?;
            }
        }
        let mut count_at_end = !self.exact_budget;
        if let Some(callout) = self.options.exits.callouts.get(&block.id).copied() {
            let exits = &self.options.exits;
            let access = exits.csr_accesses.get(&block.id).copied();
            let change = exits.mode_changes.get(&block.id).copied();
            match (access, change) {
                (Some(access), _) => self.emit_csr_access(index, callout, access, count)?,
                (None, Some(change)) => self.emit_mode_change(index, callout, change, count)?,
                (None, None) => self.emit_callout(index, callout, count)?,
            }
            count_at_end = false;
        }

        self.last_use = last_uses(block);
        // End of the operations that were lowered together.
        let mut lowered = 0;
        for (position, op) in block.ops.iter().enumerate() {
            self.state.pc = op.guest_pc;
            self.note_position(Position::Instruction(op.guest_pc));
            if position >= lowered
                && let Some(length) = self.lower_rounding_access(block, position)?
            {
                lowered = position + length;
            }
            if position < lowered {
                // Part of an access to the rounding mode.
            } else if self.is_dead(&op.kind) {
                // The comparison may have been left to a dead selection.
                self.fused = None;
            } else {
                self.lower_op(block, position)?;
            }
            self.state.facts.step(&op.kind);
            self.release(&op.kind, position);
            self.end_runs(position);
        }

        if self.fused.is_none() && !analysis::successors(block).is_empty() {
            // Blocks start with the rounding mode in place.
            self.settle_rounding();
        }
        if count_at_end && count > 0 {
            let retired = self.retire_pin();
            self.m.add_keep_flags(retired, retired, count as i32);
        }
        self.state.counted = 0;
        self.lower_terminator(index, block, next)
    }

    fn retire_pin(&self) -> Gpr {
        // Analysis assigns this register before all others.
        self.regions.int_pins[analysis::RETIRE].unwrap_or(M::T2)
    }

    /// An operation without observable effects whose results are never read.
    fn is_dead(&self, kind: &OpKind) -> bool {
        let pure_op = matches!(
            kind,
            OpKind::Mov { .. }
                | OpKind::Add { .. }
                | OpKind::Sub { .. }
                | OpKind::And { .. }
                | OpKind::Or { .. }
                | OpKind::Xor { .. }
                | OpKind::AndNot { .. }
                | OpKind::Not { .. }
                | OpKind::Neg { .. }
                | OpKind::Shl { .. }
                | OpKind::Shr { .. }
                | OpKind::Sar { .. }
                | OpKind::SetCC { .. }
                | OpKind::Select { .. }
                | OpKind::ZeroExtend { .. }
                | OpKind::SignExtend { .. }
                | OpKind::Truncate { .. }
        );
        pure_op
            && kind.dests().iter().all(|&reg| {
                virtual_id(reg).is_some_and(|id| {
                    !self.last_use.contains_key(&id) && !self.shared_slots.contains_key(&id)
                })
            })
    }

    /// Return temporaries whose last use was the operation at `position`.
    fn release(&mut self, kind: &OpKind, position: usize) {
        let named = kind.source_vregs().into_iter().chain(kind.dests());
        for id in named.filter_map(virtual_id) {
            if self.last_use.get(&id).is_some_and(|&last| last > position) {
                continue;
            }
            if let Some(Place::Register(reg)) = self.state.places.remove(&id) {
                self.state.free.push(reg);
            }
        }
    }

    fn lower_op(&mut self, block: &'a SmirBlock, position: usize) -> Result<(), LowerError> {
        let kind = &block.ops[position].kind;
        self.settle_before(kind);
        if self.lower_integer(block, position)? {
            return Ok(());
        }
        match kind {
            OpKind::Load {
                dst,
                addr,
                width,
                sign,
            } => self.lower_load(block, position, *dst, addr, *width, *sign),
            OpKind::Store { src, addr, width } => self.lower_store(position, *src, addr, *width),
            OpKind::LoadExclusive { .. } => self.lower_load_reserved(block, position),
            OpKind::AtomicRmw { .. }
            | OpKind::Cas { .. }
            | OpKind::CasPair { .. }
            | OpKind::StoreExclusive { .. }
            | OpKind::ClearExclusive => self.lower_atomic(kind),
            OpKind::RvIntCrypto {
                dst,
                src1,
                src2,
                op,
                imm,
                xlen,
            } => self.lower_int_crypto(*dst, *src1, *src2, *op, *imm, *xlen),
            OpKind::RvFp { .. } => self.lower_rv_fp(kind),
            OpKind::RvVector {
                insn, xlen, state, ..
            } => self.lower_rv_vector(*insn, *xlen, state),
            OpKind::Breakpoint => self.emit_exit(self.state.pc, Regs::EXIT_BREAKPOINT),
            OpKind::Syscall { .. } => self.emit_exit(self.state.pc, Regs::EXIT_SYSCALL),
            other => unsupported(format_args!("operation {other:?}")),
        }
    }

    fn return_pc(&self, block: &SmirBlock) -> u64 {
        if let Some(&pc) = self.options.return_pcs.get(&block.id) {
            return pc;
        }
        match block.ops.last() {
            Some(op) => op.guest_pc.wrapping_add(4),
            None => block.guest_pc,
        }
    }

    fn lower_terminator(
        &mut self,
        index: usize,
        block: &'a SmirBlock,
        next: Option<BlockId>,
    ) -> Result<(), LowerError> {
        if self.fused.is_none() {
            self.prepare_successors(index)?;
        }
        match &block.terminator {
            Terminator::Branch { target } => {
                if self.lower_host_call(block, *target, next)? {
                    return Ok(());
                }
                self.branch_to(block.id, *target, next)
            }
            Terminator::CondBranch {
                cond,
                true_target,
                false_target,
            } => {
                let cc = match self.fused.take() {
                    Some((_, cc)) => cc,
                    None => {
                        let cond = self.value(*cond, M::T0)?;
                        self.m.cmp_imm(true, cond, 0);
                        Cc::Ne
                    }
                };
                self.branch_on(block.id, cc, *true_target, *false_target, next)
            }
            Terminator::Switch {
                index: selector,
                targets,
                default,
            } => {
                let selector = self.value(*selector, M::T0)?;
                for (case, target) in targets.iter().enumerate() {
                    self.m.cmp_imm(true, selector, case as i64);
                    self.branch_if_equal(block.id, *target)?;
                }
                self.branch_to(block.id, *default, next)
            }
            Terminator::Call { target, .. } | Terminator::TailCall { target, .. } => match target {
                CallTarget::GuestAddr(pc) => self.emit_exit(*pc, Regs::EXIT_RETURN),
                CallTarget::Indirect(reg) => self.emit_indirect_exit(*reg),
                other => unsupported(format_args!("call target {other:?}")),
            },
            Terminator::IndirectBranch {
                target,
                possible_targets,
            } => {
                if let Some(address) = self.constant(*target)
                    && let Some(known) = self.block_at(address, possible_targets)
                {
                    if self.lower_host_call(block, known, next)? {
                        return Ok(());
                    }
                    return self.branch_to(block.id, known, next);
                }
                self.emit_host_return(*target, possible_targets)?;
                self.emit_likely_targets(block.id, *target, possible_targets)?;
                if let Some(&pc) = self.options.exits.observed_jumps.get(&block.id) {
                    self.record_jump(pc, *target)?;
                }
                self.emit_indirect_exit(*target)
            }
            Terminator::Return { .. } => {
                let pc = self.return_pc(block);
                self.emit_exit(pc, Regs::EXIT_RETURN)
            }
            Terminator::Trap { kind } => {
                let reason = match kind {
                    TrapKind::SystemCall => Regs::EXIT_SYSCALL,
                    TrapKind::Breakpoint => Regs::EXIT_BREAKPOINT,
                    _ => Regs::EXIT_TRAP,
                };
                let pc = block.ops.last().map_or(block.guest_pc, |op| op.guest_pc);
                self.recount_block(block);
                self.emit_exit(pc, reason)
            }
            Terminator::Unreachable => {
                self.recount_block(block);
                self.emit_exit(block.guest_pc, Regs::EXIT_TRAP)
            }
            other => unsupported(format_args!("terminator {other:?}")),
        }
    }

    /// A trap leaves before its instruction retires. With exact bounds the
    /// block was counted at its entry, so the exit takes the count back; the
    /// runtime adds the instructions in front of the trapping one.
    fn recount_block(&mut self, block: &SmirBlock) {
        if self.exact_budget {
            self.state.counted = self
                .options
                .block_insn_counts
                .get(&block.id)
                .copied()
                .unwrap_or(0);
        }
    }

    fn block_label(&self, target: BlockId) -> Result<Label, LowerError> {
        match self.labels.get(&target) {
            Some(&label) => Ok(label),
            None => Err(LowerError::UndefinedLabel {
                label: format!("block_{}", target.0),
            }),
        }
    }

    /// Bring floating-point registers into the form the successors expect and
    /// write their phi inputs.
    fn prepare_successors(&mut self, index: usize) -> Result<(), LowerError> {
        let block = &self.func.blocks[index];
        let targets = analysis::successors(block);
        for &target in &targets {
            let Some(next) = self.func.blocks.iter().position(|b| b.id == target) else {
                continue;
            };
            let expected = self.regions.single_in[next];
            if expected & !self.state.singles != 0 {
                return unsupported("binary32 register form differs between analysis and code");
            }
            let live = self.regions.live_in[next].f | self.state.dirty.f;
            self.box_singles(self.state.unboxed & !expected & live);
        }
        self.write_phi_inputs(block.id, &targets)
    }

    /// Whether [`Self::prepare_successors`] emits code for this block.
    fn successors_need_code(&self, block: &SmirBlock) -> bool {
        analysis::successors(block).iter().any(|&target| {
            let Some(next) = self.func.blocks.iter().position(|b| b.id == target) else {
                return false;
            };
            let live = self.regions.live_in[next].f | self.state.dirty.f;
            self.state.unboxed & !self.regions.single_in[next] & live != 0
                || !self.func.blocks[next].phis.is_empty()
        })
    }

    fn write_phi_inputs(&mut self, from: BlockId, targets: &[BlockId]) -> Result<(), LowerError> {
        for &target in targets {
            let Some(block) = self.func.get_block(target) else {
                continue;
            };
            // Read every input before the first phi is overwritten.
            let mark = self.state.next_slot;
            let mut staged = Vec::new();
            for phi in &block.phis {
                let Some(&(_, input)) = phi.sources.iter().find(|(pred, _)| *pred == from) else {
                    return unsupported(format_args!("phi without an input from {from:?}"));
                };
                let value = self.value(input, M::T0)?;
                let slot = self.new_slot();
                self.m.store(value, M::FRAME, slot, 8);
                staged.push((phi.dst, slot));
            }
            for (dst, slot) in staged {
                self.m.load(M::T0, M::FRAME, slot, 8, false);
                self.define(dst, M::T0)?;
            }
            self.state.next_slot = mark;
        }
        Ok(())
    }

    fn branch_to(
        &mut self,
        from: BlockId,
        target: BlockId,
        next: Option<BlockId>,
    ) -> Result<(), LowerError> {
        self.jump_to(target, self.polled_edge(from, target), next)
    }

    /// Whether [`Self::branch_to`] emits more than a jump for this edge.
    fn edge_needs_code(&self, from: BlockId, target: BlockId) -> bool {
        self.polled_edge(from, target).is_some() || self.counts_iterations(target)
    }

    /// The block of `candidates` that starts at the guest address `address`.
    fn block_at(&self, address: u64, candidates: &[BlockId]) -> Option<BlockId> {
        candidates.iter().copied().find(|&candidate| {
            self.func
                .get_block(candidate)
                .is_some_and(|block| block.guest_pc == address)
        })
    }

    /// Continue in the block of the region that starts at the guest address in
    /// `target`. Falls through when none of `likely` does.
    ///
    /// The blocks that probably run most often come first. A host without long
    /// immediates compares the distance from the first of them, because the others
    /// are seldom far from it.
    fn emit_likely_targets(
        &mut self,
        from: BlockId,
        target: VReg,
        likely: &[BlockId],
    ) -> Result<(), LowerError> {
        let mut candidates = Vec::with_capacity(likely.len());
        for (index, block) in self.func.blocks.iter().enumerate() {
            if likely.contains(&block.id) {
                candidates.push((self.regions.weight[index], block.guest_pc, block.id));
            }
        }
        candidates.sort_by_key(|&(weight, pc, _)| (std::cmp::Reverse(weight), pc));
        let Some(&(_, first, _)) = candidates.first() else {
            return Ok(());
        };
        let address = self.value(target, M::T0)?;
        let (value, base) = if M::LONG_IMMEDIATES || candidates.len() == 1 {
            (address, 0)
        } else {
            self.m.imm(M::T1, first);
            self.m.alu(Alu::Sub, true, M::T1, address, M::T1);
            (M::T1, first)
        };
        for (_, pc, candidate) in candidates {
            self.m.cmp_imm(true, value, pc.wrapping_sub(base) as i64);
            self.branch_if_equal(from, candidate)?;
        }
        Ok(())
    }

    fn branch_if_equal(&mut self, from: BlockId, target: BlockId) -> Result<(), LowerError> {
        if self.edge_needs_code(from, target) {
            let other = self.m.new_label();
            self.m.jump_if(Cc::Ne, other);
            self.branch_to(from, target, None)?;
            self.m.bind(other);
        } else {
            let label = self.block_label(target)?;
            self.m.jump_if(Cc::Eq, label);
        }
        Ok(())
    }

    fn branch_on(
        &mut self,
        from: BlockId,
        cc: Cc,
        taken: BlockId,
        other: BlockId,
        next: Option<BlockId>,
    ) -> Result<(), LowerError> {
        let taken_needs_code = self.edge_needs_code(from, taken);
        let other_needs_code = self.edge_needs_code(from, other);
        if !taken_needs_code && next != Some(taken) {
            let label = self.block_label(taken)?;
            self.m.jump_if(cc, label);
            return self.branch_to(from, other, next);
        }
        if !other_needs_code {
            let label = self.block_label(other)?;
            self.m.jump_if(cc.negate(), label);
            return self.branch_to(from, taken, next);
        }
        let skip = self.m.new_label();
        self.m.jump_if(cc.negate(), skip);
        self.branch_to(from, taken, None)?;
        self.m.bind(skip);
        self.branch_to(from, other, next)
    }
}

fn virtual_id(reg: VReg) -> Option<VirtualId> {
    match reg {
        VReg::Virtual(id) => Some(id),
        _ => None,
    }
}

/// Position of the last use of each virtual register. The terminator uses the
/// position after the last operation.
fn last_uses(block: &SmirBlock) -> HashMap<VirtualId, usize> {
    let mut result = HashMap::new();
    for (position, op) in block.ops.iter().enumerate() {
        for id in op.kind.source_vregs().into_iter().filter_map(virtual_id) {
            result.insert(id, position);
        }
    }
    for id in analysis::terminator_uses(&block.terminator)
        .into_iter()
        .filter_map(virtual_id)
    {
        result.insert(id, block.ops.len());
    }
    result
}
