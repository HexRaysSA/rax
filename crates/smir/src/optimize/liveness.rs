//! Frontier-aware register and flag liveness for SMIR regions.

use std::collections::HashMap;

use crate::ir::flags::FlagSet;
use crate::ir::ops::OpKind;
use crate::ir::types::{ArchReg, BlockId, OpWidth, VReg, VecWidth};
use crate::ir::{FunctionAttrs, SmirBlock, SmirFunction, Terminator};

use super::analysis::effects::{BlockEffects, Effects, flags_read_by};
use super::analysis::graph::Graph;
use super::analysis::registers::{RegisterTable, contains, holds_status_flags, insert, set_words};
use super::cfg::YieldingBlocks;
use super::local::transfer::scalar_result;

/// Destination width of an integer op, when it has architecturally meaningful
/// width (used for x86 partial-register liveness). `None` for ops without a
/// single integer result width (vectors, memory, etc.).
pub(super) fn op_out_width(kind: &OpKind) -> Option<OpWidth> {
    match kind {
        OpKind::ArmDpRegShift { .. } => Some(OpWidth::W32),
        OpKind::Add { width, .. }
        | OpKind::X86Xadd(crate::ir::ops::X86XaddOp { width, .. })
        | OpKind::Sub { width, .. }
        | OpKind::Adc { width, .. }
        | OpKind::Sbb { width, .. }
        | OpKind::Neg { width, .. }
        | OpKind::Inc { width, .. }
        | OpKind::Dec { width, .. }
        | OpKind::And { width, .. }
        | OpKind::Or { width, .. }
        | OpKind::Xor { width, .. }
        | OpKind::AndNot { width, .. }
        | OpKind::Not { width, .. }
        | OpKind::Shl { width, .. }
        | OpKind::Shr { width, .. }
        | OpKind::Sar { width, .. }
        | OpKind::Shld { width, .. }
        | OpKind::Shrd { width, .. }
        | OpKind::X86NddDoubleShift { width, .. }
        | OpKind::Rol { width, .. }
        | OpKind::Ror { width, .. }
        | OpKind::ArmRegShift { width, .. }
        | OpKind::Rcl { width, .. }
        | OpKind::Rcr { width, .. }
        | OpKind::MulU { width, .. }
        | OpKind::MulS { width, .. }
        | OpKind::DivU { width, .. }
        | OpKind::DivS { width, .. }
        | OpKind::Mov { width, .. }
        | OpKind::Cwd { width, .. }
        | OpKind::Clz { width, .. }
        | OpKind::Ctz { width, .. }
        | OpKind::Popcnt { width, .. }
        | OpKind::X86Count { width, .. }
        | OpKind::X86Bls { width, .. }
        | OpKind::X86Tbm { width, .. }
        | OpKind::X86Adx { width, .. }
        | OpKind::Bswap { width, .. }
        | OpKind::Bt { width, .. }
        | OpKind::Bts { width, .. }
        | OpKind::Btr { width, .. }
        | OpKind::Btc { width, .. } => Some(*width),
        // CRC32 always commits a zero-extended 32-bit Castagnoli residue,
        // including the r64,r/m64 encoding, so it fully defines the GPR.
        OpKind::Crc32C { .. } => Some(OpWidth::W64),
        // ZeroExtend / SignExtend write the *destination* (to) width.
        OpKind::ZeroExtend { to_width, .. } | OpKind::SignExtend { to_width, .. } => {
            Some(*to_width)
        }
        // LEA computes a full pointer; SETcc writes a single byte.
        OpKind::Lea { .. } => Some(OpWidth::W64),
        OpKind::X86Lea { width, .. } => Some(*width),
        OpKind::SetCC { .. } => Some(OpWidth::W8),
        OpKind::VBitSelect { width, .. } => match width {
            VecWidth::V64 => Some(OpWidth::W64),
            VecWidth::V128 => Some(OpWidth::W128),
            _ => None,
        },
        OpKind::X86XopPackedBit { .. } => Some(OpWidth::W128),
        _ => None,
    }
}

/// True if executing `op` fully overwrites every architectural register it
/// defines, so an earlier definition of the same register becomes dead.
/// Conservative: returns false when unsure (the register stays live — this is
/// the safe direction; it can only cost a missed optimization, never delete a
/// live definition).
pub(crate) fn op_fully_defines(kind: &OpKind) -> bool {
    fully_defines(kind, &kind.dests())
}

/// [`op_fully_defines`] for a caller that has the destinations `dests` of
/// `kind`.
pub(super) fn fully_defines(kind: &OpKind, dests: &[VReg]) -> bool {
    if dests.is_empty() {
        return true;
    }
    // Conditional or input-dependent writes may preserve their prior
    // destination value (CMOVcc when the condition is false; BSF/BSR when the
    // source is zero on x86-64 hardware and the direct interpreter; a
    // predicated load when its predicate is false). Never treat them as killing
    // an earlier definition of `dst`.
    if matches!(
        kind,
        OpKind::CMove { .. }
            | OpKind::Bsf { .. }
            | OpKind::Bsr { .. }
            | OpKind::PredLoad { .. }
            | OpKind::PredVLoad { .. }
    ) {
        return false;
    }
    // SSA virtual temporaries are defined in full by their (single) writer.
    if dests.iter().all(|d| matches!(d, VReg::Virtual(_))) {
        return true;
    }
    // Only x86 registers keep the bits above a narrow result. Hexagon packets
    // have register rules of their own.
    if let Some((VReg::Arch(ArchReg::Arm(_) | ArchReg::RiscV(_) | ArchReg::Ebpf(_)), _)) =
        scalar_result(kind)
    {
        return true;
    }
    matches!(
        op_out_width(kind),
        Some(OpWidth::W32) | Some(OpWidth::W64) | Some(OpWidth::W128)
    )
}

/// Whether a division can leave native code for its divide-error exception.
///
/// x86 divisions fault for a zero divisor and for a quotient that does not
/// fit, and SBPF divisions trap. The other guests define both cases as values.
fn division_exits(kind: &OpKind) -> bool {
    let (OpKind::DivU { quot, src1, .. } | OpKind::DivS { quot, src1, .. }) = kind else {
        return false;
    };
    !matches!(
        (quot, src1),
        (VReg::Arch(ArchReg::Arm(_) | ArchReg::RiscV(_)), _)
            | (_, VReg::Arch(ArchReg::Arm(_) | ArchReg::RiscV(_)))
    )
}

/// Whether an x86 operation that can access memory leaves native code for other
/// reasons too: a privilege, descriptor or stack check, a disabled unit, or a
/// state change that ends the native region.
fn x86_system_operation(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::X86CacheControl { .. }
            | OpKind::X86DescriptorTableLoad(..)
            | OpKind::X86DescriptorTableStore(..)
            | OpKind::X86Enter(..)
            | OpKind::X86FarCall(..)
            | OpKind::X86FarJump(..)
            | OpKind::X86FarReturn(..)
            | OpKind::X86Invpcid(..)
            | OpKind::X86Leave(..)
            | OpKind::X86Lmsw(..)
            | OpKind::X86LoadMxcsr { .. }
            | OpKind::X86MonitorMwait(..)
            | OpKind::X86SelectorQuery(..)
            | OpKind::X86SelectorVerify(..)
            | OpKind::X86Smsw(..)
            | OpKind::X86StackFlags(..)
            | OpKind::X86StoreMxcsr { .. }
            | OpKind::X86SystemSelectorLoad(..)
            | OpKind::X86SystemSelectorStore(..)
            | OpKind::X86WaitPkg(..)
            | OpKind::X86X87Control { .. }
            | OpKind::X86X87Data { .. }
    )
}

/// Whether an operation has a conditional edge that returns control to the
/// architectural interpreter before any following operation executes.
///
/// Every architectural register and status flag is observable on that edge.
/// Ordinary memory accesses are left to `FunctionAttrs::precise_memory_exits`.
/// Every other operation with side effects counts, except those that only
/// update status and never leave native code. Extend the exceptions, not the
/// rule, when an op is known to complete.
pub(super) fn op_has_precise_deopt_edge(kind: &OpKind) -> bool {
    if matches!(
        kind,
        OpKind::ArmInstructionBegin { .. }
            | OpKind::ArmInstructionCommit { .. }
            | OpKind::ArmPauth(..)
            | OpKind::EbpfInstruction { .. }
            | OpKind::AtomicLoad { .. }
            | OpKind::AtomicStore { .. }
            | OpKind::AtomicRmw { .. }
            | OpKind::Cas { .. }
            | OpKind::CasPair { .. }
            | OpKind::AtomicCmpXadd { .. }
            | OpKind::X86Cmpxchg8b16b { .. }
            | OpKind::LoadExclusive { .. }
            | OpKind::StoreExclusive { .. }
            | OpKind::Undefined { .. }
            // A state save reads the registers of its components, and a restore
            // can leave some of them unchanged. Neither names them.
            | OpKind::X86FxSave { .. }
            | OpKind::X86FxRstor { .. }
            | OpKind::X86XSave { .. }
            | OpKind::X86XRstor { .. }
    ) || x86_system_operation(kind)
    {
        return true;
    }
    // A reserved or dynamic RISC-V rounding mode can raise an illegal
    // instruction exception. The static modes 0 to 4 cannot.
    if let OpKind::RvFp { rm_field, .. } = kind {
        return *rm_field >= 5;
    }
    if matches!(kind, OpKind::DivU { .. } | OpKind::DivS { .. }) {
        return division_exits(kind);
    }
    if kind.reads_memory() || kind.writes_memory() || !kind.has_side_effects() {
        return false;
    }
    let completes = kind.has_fp_status_side_effects()
        || matches!(
            kind,
            OpKind::WriteFlags { .. }
                | OpKind::SetCF { .. }
                | OpKind::CmcCF
                | OpKind::SetDF { .. }
                | OpKind::MaterializeFlags
                | OpKind::X86XTest
                | OpKind::SpinHint
                | OpKind::ClearExclusive
                | OpKind::SatN { .. }
        );
    !completes
}

/// Whether the interpreter can take over at `kind` in a function with `attrs`,
/// and so observe the registers and flags defined before it.
pub(super) fn op_exit_observes_state(kind: &OpKind, attrs: &FunctionAttrs) -> bool {
    op_has_precise_deopt_edge(kind)
        || (attrs.precise_memory_exits && (kind.reads_memory() || kind.writes_memory()))
}

/// Status flags that something observes before `kind`, when `after` holds those
/// observed behind it: a later operation, or the interpreter where it can take
/// over in a function with `attrs`.
pub fn flags_observed_before(kind: &OpKind, after: FlagSet, attrs: &FunctionAttrs) -> FlagSet {
    if op_exit_observes_state(kind, attrs) {
        return FlagSet::ALL_X86;
    }
    after
        .difference(kind.flags_must_write())
        .union(flags_read_by(kind))
}

/// Status flags that something observes after each block of `function`, when
/// native code runs the blocks that are not `outside`.
///
/// The optimizer lets flags live across an operation that does not update them.
/// A lowerer may give such an operation to a host instruction that writes the
/// flags only where this set, brought before the later operations by
/// [`flags_observed_before`], is empty.
pub fn flags_observed_after(
    function: &SmirFunction,
    outside: impl Fn(BlockId) -> bool,
) -> HashMap<BlockId, FlagSet> {
    let mut graph = Graph::new(function);
    YieldingBlocks::of(function, &graph).add_exits(&mut graph);
    let mut after: Vec<FlagSet> = function
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| {
            let observed = graph.exits(index)
                || terminator_reg_uses(&block.terminator)
                    .into_iter()
                    .any(holds_status_flags);
            if observed {
                FlagSet::ALL_X86
            } else {
                FlagSet::EMPTY
            }
        })
        .collect();
    // Flags observed before a block: `always`, and those of `passed` that are
    // observed after it.
    let blocks: Vec<(FlagSet, FlagSet)> = function
        .blocks
        .iter()
        .map(|block| {
            if outside(block.id) {
                return (FlagSet::ALL_X86, FlagSet::EMPTY);
            }
            let mut always = FlagSet::EMPTY;
            let mut passed = FlagSet::ALL_X86;
            for op in block.ops.iter().rev() {
                always = flags_observed_before(&op.kind, always, &function.attrs);
                passed = flags_observed_before(&op.kind, passed, &function.attrs);
            }
            (always, passed)
        })
        .collect();

    // The sets only grow, so the loop ends.
    let mut changed = true;
    while changed {
        changed = false;
        for index in (0..after.len()).rev() {
            let mut flags = after[index];
            for &next in graph.successors(index) {
                let (always, passed) = blocks[next as usize];
                flags = flags
                    .union(always)
                    .union(after[next as usize].intersection(passed));
            }
            if flags != after[index] {
                after[index] = flags;
                changed = true;
            }
        }
    }
    let ids = function.blocks.iter().map(|block| block.id);
    ids.zip(after).collect()
}

/// Registers read by a terminator (used at the block's exit point).
pub fn terminator_reg_uses(term: &Terminator) -> Vec<VReg> {
    let mut uses = Vec::new();
    append_terminator_uses(term, &mut uses);
    uses
}

/// [`terminator_reg_uses`] that adds the registers to `uses`.
fn append_terminator_uses(term: &Terminator, uses: &mut Vec<VReg>) {
    match term {
        Terminator::CondBranch { cond, .. } => uses.push(*cond),
        Terminator::Switch { index, .. } => uses.push(*index),
        Terminator::IndirectBranch { target, .. } => uses.push(*target),
        Terminator::IndirectBranchMem { addr, .. } => uses.extend(addr.registers()),
        Terminator::Return { values } => uses.extend(values.iter().copied()),
        Terminator::Call { target, args, .. } | Terminator::TailCall { target, args } => {
            uses.extend(target.regs());
            uses.extend(args.iter().copied());
        }
        _ => {}
    }
}

/// Registers and flags that a block needs before it, as a function of those
/// observed after it: `before = (after & !replaced) | read`.
#[derive(Default)]
struct Summaries {
    /// Words of one register set.
    words: usize,
    /// Registers of the table that the sets cover.
    registers: usize,
    read: Vec<u64>,
    replaced: Vec<u64>,
    /// The same two sets of the status flags.
    flags: Vec<(FlagSet, FlagSet)>,
    /// Blocks whose operations changed after they were summarized.
    outdated: Vec<bool>,
    /// Memory for the last summary of one block.
    previous: Vec<u64>,
}

impl Summaries {
    /// Drop every summary and make room for `blocks` blocks and `registers`
    /// registers.
    fn reset(&mut self, blocks: usize, registers: usize) {
        self.words = set_words(registers);
        self.registers = registers;
        self.read.clear();
        self.read.resize(blocks * self.words, 0);
        self.replaced.clear();
        self.replaced.resize(blocks * self.words, 0);
        self.flags.clear();
        self.flags.resize(blocks, (FlagSet::EMPTY, FlagSet::EMPTY));
        self.outdated.clear();
        self.outdated.resize(blocks, true);
    }

    /// Words of the register sets of `block`.
    fn range(&self, block: usize) -> std::ops::Range<usize> {
        block * self.words..(block + 1) * self.words
    }

    /// [`Self::summarize`] `block` again. Returns whether the block still needs
    /// the same before it when `registers_out` and `flags_out`, or less, are
    /// observed after it.
    fn update(
        &mut self,
        block: usize,
        effects: BlockEffects<'_>,
        table: &RegisterTable,
        architectural: &[u64],
        registers_out: &[u64],
        flags_out: FlagSet,
    ) -> bool {
        let range = self.range(block);
        let mut previous = std::mem::take(&mut self.previous);
        previous.clear();
        previous.extend_from_slice(&self.read[range.clone()]);
        previous.extend_from_slice(&self.replaced[range.clone()]);
        let (flags_read, flags_replaced) = self.flags[block];

        self.summarize(block, effects, table, architectural);

        // Of what is observed after the block, the same part has to pass.
        let (read, replaced) = previous.split_at(self.words);
        let mut words = registers_out
            .iter()
            .zip(replaced)
            .zip(&self.replaced[range.clone()]);
        let registers_pass = words.all(|((out, before), now)| out & (before ^ now) == 0);
        let (flags_read_now, flags_replaced_now) = self.flags[block];
        let passed = |replaced: FlagSet| flags_out.difference(replaced);
        let is_same = registers_pass
            && read == &self.read[range]
            && passed(flags_replaced) == passed(flags_replaced_now)
            && flags_read == flags_read_now;
        self.previous = previous;
        is_same
    }

    /// Summarize the operations of `block`. `architectural` holds every
    /// architectural register of `table`.
    fn summarize(
        &mut self,
        block: usize,
        effects: BlockEffects<'_>,
        table: &RegisterTable,
        architectural: &[u64],
    ) {
        let range = self.range(block);
        let read = &mut self.read[range.clone()];
        let replaced = &mut self.replaced[range];
        read.fill(0);
        replaced.fill(0);
        let mut flags_read = FlagSet::EMPTY;
        let mut flags_replaced = FlagSet::EMPTY;
        let expose = |read: &mut [u64], replaced: &[u64], number: u32| {
            if !contains(replaced, number) {
                insert(read, number);
            }
        };
        for effect in effects.ops() {
            if effect.exit_observes {
                for ((read, &replaced), &observed) in
                    read.iter_mut().zip(&*replaced).zip(architectural)
                {
                    *read |= observed & !replaced;
                }
                flags_read = flags_read.union(FlagSet::ALL_X86.difference(flags_replaced));
            }
            for &source in effects.sources(effect) {
                expose(read, replaced, source);
                for name in table.other_names(source) {
                    expose(read, replaced, name);
                }
            }
            if !effect.flags_read.is_empty() {
                for &name in table.flag_names() {
                    expose(read, replaced, name);
                }
            }
            for &destination in effects.destinations(effect) {
                if effect.defines_fully {
                    insert(replaced, destination);
                } else if effect.reads_destinations {
                    expose(read, replaced, destination);
                }
            }
            flags_read = flags_read.union(effect.flags_read.difference(flags_replaced));
            flags_replaced = flags_replaced.union(effect.flags_must_write);
        }
        self.flags[block] = (flags_read, flags_replaced);
        self.outdated[block] = false;
    }
}

/// Registers and flags that are live after each block of a function.
///
/// All architectural state is live where control can leave the function.
#[derive(Default)]
pub(super) struct Liveness {
    table: RegisterTable,
    /// Operation effects, kept for a block that does not change.
    effects: Effects,
    /// Blocks that `effects` describes.
    blocks: Vec<BlockId>,
    /// Every architectural register of the table.
    architectural: Vec<u64>,
    summaries: Summaries,
    registers_out: Vec<u64>,
    flags_out: Vec<FlagSet>,
    /// Sets before each block while [`Self::propagate`] runs.
    registers_in: Vec<u64>,
    flags_in: Vec<FlagSet>,
}

impl Liveness {
    /// Read `block`, the one at `index`, again after its operations changed.
    ///
    /// The live sets stay what they were at the last [`Self::update`]. They are
    /// still upper bounds when the changes let no block read a register or flag
    /// from before it that it did not read there already. Returns whether the
    /// sets cover every register of the block.
    pub(super) fn refresh(
        &mut self,
        index: usize,
        block: &SmirBlock,
        attrs: &FunctionAttrs,
    ) -> bool {
        self.collect(index, block, attrs);
        self.table.len() == self.summaries.registers
    }

    fn collect(&mut self, index: usize, block: &SmirBlock, attrs: &FunctionAttrs) {
        self.effects.collect(index, block, attrs, &mut self.table);
        self.summaries.outdated[index] = true;
    }

    /// Bring the live sets up to date with `function`, whose edges are `graph`.
    ///
    /// `changed` holds the blocks whose operations changed since the last call
    /// or [`Self::refresh`], and `graph_changed` tells whether a terminator or
    /// the list of blocks did.
    ///
    /// Each block has a summary over dense bitsets, so a sweep over the blocks
    /// costs O(B + E) set operations, and mostly acyclic graphs need two
    /// sweeps.
    pub(super) fn update(
        &mut self,
        function: &SmirFunction,
        graph: &Graph,
        graph_changed: bool,
        changed: &[bool],
    ) {
        let count = function.blocks.len();
        let same_blocks = self.blocks.len() == count
            && self
                .blocks
                .iter()
                .zip(&function.blocks)
                .all(|(&id, block)| id == block.id);
        if !same_blocks {
            self.blocks = function.blocks.iter().map(|block| block.id).collect();
            self.effects.reset(count, function.op_count());
            self.summaries.reset(count, 0);
        }
        for (index, block) in function.blocks.iter().enumerate() {
            if !same_blocks || changed[index] {
                self.collect(index, block, &function.attrs);
            }
        }
        if same_blocks && !graph_changed && self.keeps_live_sets() {
            debug_assert!(self.agrees_with_new_analysis(function, graph));
            return;
        }

        self.collect_uses(function, graph);
        for index in 0..count {
            if self.summaries.outdated[index] {
                let effects = self.effects.block(index);
                self.summaries
                    .summarize(index, effects, &self.table, &self.architectural);
            }
        }
        self.propagate(graph);
    }

    /// Bring the summaries of the changed blocks up to date. Returns whether
    /// the live sets are still those of the function, given that the edges and
    /// the terminators are the same as before.
    fn keeps_live_sets(&mut self) -> bool {
        if self.table.len() != self.summaries.registers {
            return false;
        }
        let mut is_same = true;
        for index in 0..self.blocks.len() {
            if self.summaries.outdated[index] {
                let range = self.summaries.range(index);
                is_same &= self.summaries.update(
                    index,
                    self.effects.block(index),
                    &self.table,
                    &self.architectural,
                    &self.registers_out[range],
                    self.flags_out[index],
                );
            }
        }
        is_same
    }

    /// Whether an analysis of `function` from the start finds the same live
    /// sets.
    fn agrees_with_new_analysis(&self, function: &SmirFunction, graph: &Graph) -> bool {
        let mut new = Self::default();
        new.update(function, graph, true, &[]);
        (0..function.blocks.len()).all(|index| {
            let is_live = |live: &Self, register: VReg| {
                let number = live.table.number(register);
                number.is_some_and(|number| contains(live.registers_out(index), number))
            };
            self.flags_out(index) == new.flags_out(index)
                && (0..new.table.len() as u32)
                    .map(|number| new.table.register(number))
                    .all(|register| is_live(self, register) == is_live(&new, register))
        })
    }

    /// Start the sets after each block with what its terminator and the code
    /// outside the function observe.
    fn collect_uses(&mut self, function: &SmirFunction, graph: &Graph) {
        let count = function.blocks.len();
        let mut registers = Vec::new();
        let mut uses = Vec::new();
        self.flags_out.clear();
        self.flags_out.resize(count, FlagSet::EMPTY);
        for (index, block) in function.blocks.iter().enumerate() {
            registers.clear();
            append_terminator_uses(&block.terminator, &mut registers);
            for &register in &registers {
                let number = self.table.intern(register);
                uses.extend(number.map(|number| (index, number)));
                if holds_status_flags(register) {
                    self.flags_out[index] = FlagSet::ALL_X86;
                }
            }
        }
        // Phi operands are not tied to their edges here: keep them live.
        for phi in function.blocks.iter().flat_map(|block| &block.phis) {
            for &(_, source) in &phi.sources {
                let number = self.table.intern(source);
                uses.extend((0..count).filter_map(|index| Some((index, number?))));
            }
        }

        if self.table.len() != self.summaries.registers {
            self.summaries.reset(count, self.table.len());
            self.architectural.clear();
            self.architectural.resize(self.summaries.words, 0);
            for number in 0..self.table.len() as u32 {
                if matches!(self.table.register(number), VReg::Arch(_)) {
                    insert(&mut self.architectural, number);
                }
            }
        }
        self.registers_out.clear();
        self.registers_out.resize(count * self.summaries.words, 0);
        for index in (0..count).filter(|&index| graph.exits(index)) {
            self.registers_out[self.summaries.range(index)].copy_from_slice(&self.architectural);
            self.flags_out[index] = FlagSet::ALL_X86;
        }
        for (index, number) in uses {
            let out = &mut self.registers_out[self.summaries.range(index)];
            insert(out, number);
            for name in self.table.other_names(number) {
                insert(out, name);
            }
        }
    }

    /// Add what the blocks behind each block observe to the sets after it. The
    /// sets only grow, so the loop ends.
    fn propagate(&mut self, graph: &Graph) {
        let summaries = &self.summaries;
        let words = summaries.words;
        let count = self.blocks.len();
        self.registers_in.clear();
        self.registers_in.resize(count * words, 0);
        self.flags_in.clear();
        self.flags_in.resize(count, FlagSet::EMPTY);
        let mut changed = true;
        while changed {
            changed = false;
            for index in (0..count).rev() {
                let out = &mut self.registers_out[summaries.range(index)];
                let mut flags = self.flags_out[index];
                for &next in graph.successors(index) {
                    let next = next as usize;
                    let before = &self.registers_in[summaries.range(next)];
                    for (word, &live) in out.iter_mut().zip(before) {
                        *word |= live;
                    }
                    flags = flags.union(self.flags_in[next]);
                }
                self.flags_out[index] = flags;

                for (word, &live) in out.iter().enumerate() {
                    let position = index * words + word;
                    let next = (live & !summaries.replaced[position]) | summaries.read[position];
                    if self.registers_in[position] != next {
                        self.registers_in[position] = next;
                        changed = true;
                    }
                }
                let (flags_read, flags_replaced) = summaries.flags[index];
                let next = flags.difference(flags_replaced).union(flags_read);
                if self.flags_in[index] != next {
                    self.flags_in[index] = next;
                    changed = true;
                }
            }
        }
    }

    pub(super) fn table(&self) -> &RegisterTable {
        &self.table
    }

    pub(super) fn effects(&self, block: usize) -> BlockEffects<'_> {
        self.effects.block(block)
    }

    /// Every architectural register of the table.
    pub(super) fn architectural(&self) -> &[u64] {
        &self.architectural
    }

    /// Registers live after `block`, including the uses of its terminator.
    pub(super) fn registers_out(&self, block: usize) -> &[u64] {
        &self.registers_out[self.summaries.range(block)]
    }

    /// Status flags live after `block`.
    pub(super) fn flags_out(&self, block: usize) -> FlagSet {
        self.flags_out[block]
    }
}
