//! Frontier-aware register and flag liveness for SMIR regions.

use std::collections::HashMap;

use crate::ir::flags::FlagSet;
use crate::ir::ops::OpKind;
use crate::ir::types::{ArchReg, BlockId, OpWidth, VReg, VecWidth};
use crate::ir::{FunctionAttrs, SmirFunction, Terminator};

use super::analysis::effects::{BlockEffects, flags_read};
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
    let dests = kind.dests();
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
        .union(flags_read(kind, &kind.source_vregs()))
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
    let graph = Graph::new(function);
    let yielding = YieldingBlocks::of(function);
    let mut after: Vec<FlagSet> = function
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| {
            let observed = graph.exits(index)
                || yielding.contains(block.id)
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
    let mut v = Vec::new();
    match term {
        Terminator::CondBranch { cond, .. } => v.push(*cond),
        Terminator::Switch { index, .. } => v.push(*index),
        Terminator::IndirectBranch { target, .. } => v.push(*target),
        Terminator::IndirectBranchMem { addr, .. } => v.extend(addr.regs()),
        Terminator::Return { values } => v.extend(values.iter().copied()),
        Terminator::Call { target, args, .. } | Terminator::TailCall { target, args } => {
            v.extend(target.regs());
            v.extend(args.iter().copied());
        }
        _ => {}
    }
    v
}

/// Registers and flags that are live after each block of a function.
///
/// All architectural state is live where control can leave the function.
#[derive(Default)]
pub(super) struct Liveness {
    table: RegisterTable,
    /// Operation effects of each block, kept while the block does not change.
    effects: Vec<BlockEffects>,
    /// Blocks that `effects` describes.
    blocks: Vec<BlockId>,
    /// Every architectural register of the table.
    architectural: Vec<u64>,
    words: usize,
    registers_out: Vec<u64>,
    flags_out: Vec<FlagSet>,
}

impl Liveness {
    /// Bring the live sets up to date with `function`, whose edges are `graph`.
    ///
    /// `changed` holds the blocks whose operations changed since the last call.
    /// When the list of blocks itself changed, all of them are read again. All
    /// state is live after the `yielding` blocks.
    ///
    /// Each block has an affine register and flag summary over a dense bitset,
    /// so a sweep over the blocks costs O(B + E) set operations, and mostly
    /// acyclic graphs need two sweeps.
    pub(super) fn update(
        &mut self,
        function: &SmirFunction,
        graph: &Graph,
        yielding: &YieldingBlocks,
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
            self.effects.resize_with(count, BlockEffects::default);
        }
        for (index, block) in function.blocks.iter().enumerate() {
            if !same_blocks || changed[index] {
                self.effects[index].collect(block, &function.attrs, &mut self.table);
            }
        }

        // The terminators change without a change to the operations.
        let mut uses = Vec::new();
        let mut use_ends = Vec::with_capacity(count);
        self.flags_out.clear();
        self.flags_out.resize(count, FlagSet::EMPTY);
        for (block, flags) in function.blocks.iter().zip(&mut self.flags_out) {
            for register in terminator_reg_uses(&block.terminator) {
                uses.extend(self.table.intern(register));
                if holds_status_flags(register) {
                    *flags = FlagSet::ALL_X86;
                }
            }
            use_ends.push(uses.len());
        }
        // Phi operands are not tied to their edges here: keep them live.
        let phi_sources: Vec<u32> = function
            .blocks
            .iter()
            .flat_map(|block| &block.phis)
            .flat_map(|phi| &phi.sources)
            .filter_map(|&(_, source)| self.table.intern(source))
            .collect();

        let words = set_words(self.table.len());
        self.words = words;
        self.architectural.clear();
        self.architectural.resize(words, 0);
        for number in 0..self.table.len() as u32 {
            if matches!(self.table.register(number), VReg::Arch(_)) {
                insert(&mut self.architectural, number);
            }
        }

        // rin = (rout & !kill) | gen, and the same for the flags.
        let mut generated = vec![0u64; count * words];
        let mut killed = vec![0u64; count * words];
        let mut flags_generated = vec![FlagSet::EMPTY; count];
        let mut flags_killed = vec![FlagSet::EMPTY; count];
        for (index, effects) in self.effects.iter().enumerate() {
            let range = index * words..(index + 1) * words;
            let generated = &mut generated[range.clone()];
            let killed = &mut killed[range];
            let mut flags = FlagSet::EMPTY;
            let mut dead_flags = FlagSet::EMPTY;
            let expose = |generated: &mut [u64], killed: &[u64], number: u32| {
                if !contains(killed, number) {
                    insert(generated, number);
                }
            };
            for effect in effects.ops() {
                if effect.exit_observes {
                    for word in 0..words {
                        generated[word] |= self.architectural[word] & !killed[word];
                    }
                    flags = flags.union(FlagSet::ALL_X86.difference(dead_flags));
                }
                for &source in effects.sources(effect) {
                    expose(generated, killed, source);
                    for name in self.table.other_names(source) {
                        expose(generated, killed, name);
                    }
                }
                if !effect.flags_read.is_empty() {
                    for &name in self.table.flag_names() {
                        expose(generated, killed, name);
                    }
                }
                for &destination in effects.destinations(effect) {
                    if effect.defines_fully {
                        insert(killed, destination);
                    } else if effect.reads_destinations {
                        expose(generated, killed, destination);
                    }
                }
                flags = flags.union(effect.flags_read.difference(dead_flags));
                dead_flags = dead_flags.union(effect.flags_must_write);
            }
            flags_generated[index] = flags;
            flags_killed[index] = dead_flags;
        }

        self.registers_out.clear();
        self.registers_out.resize(count * words, 0);
        for (index, block) in function.blocks.iter().enumerate() {
            let out = &mut self.registers_out[index * words..(index + 1) * words];
            if graph.exits(index) || yielding.contains(block.id) {
                out.copy_from_slice(&self.architectural);
                self.flags_out[index] = FlagSet::ALL_X86;
            }
            let first = if index == 0 { 0 } else { use_ends[index - 1] };
            for &number in uses[first..use_ends[index]].iter().chain(&phi_sources) {
                insert(out, number);
                for name in self.table.other_names(number) {
                    insert(out, name);
                }
            }
        }

        // The live sets only grow, so the loop ends.
        let mut registers_in = vec![0u64; count * words];
        let mut flags_in = vec![FlagSet::EMPTY; count];
        let mut changed = true;
        while changed {
            changed = false;
            for index in (0..count).rev() {
                let out = &mut self.registers_out[index * words..(index + 1) * words];
                let mut flags = self.flags_out[index];
                for &next in graph.successors(index) {
                    let next = next as usize;
                    for (word, &live) in out.iter_mut().zip(&registers_in[next * words..]) {
                        *word |= live;
                    }
                    flags = flags.union(flags_in[next]);
                }
                self.flags_out[index] = flags;

                for (word, &live) in out.iter().enumerate() {
                    let position = index * words + word;
                    let next = (live & !killed[position]) | generated[position];
                    if registers_in[position] != next {
                        registers_in[position] = next;
                        changed = true;
                    }
                }
                let next = flags
                    .difference(flags_killed[index])
                    .union(flags_generated[index]);
                if flags_in[index] != next {
                    flags_in[index] = next;
                    changed = true;
                }
            }
        }
    }

    pub(super) fn table(&self) -> &RegisterTable {
        &self.table
    }

    pub(super) fn effects(&self, block: usize) -> &BlockEffects {
        &self.effects[block]
    }

    /// Every architectural register of the table.
    pub(super) fn architectural(&self) -> &[u64] {
        &self.architectural
    }

    /// Registers live after `block`, including the uses of its terminator.
    pub(super) fn registers_out(&self, block: usize) -> &[u64] {
        &self.registers_out[block * self.words..(block + 1) * self.words]
    }

    /// Status flags live after `block`.
    pub(super) fn flags_out(&self, block: usize) -> FlagSet {
        self.flags_out[block]
    }
}
