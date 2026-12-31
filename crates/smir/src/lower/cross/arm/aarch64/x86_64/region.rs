//! What the lowerer knows about a whole function before it emits code.
//!
//! The analysis finds how often each block runs, which temporaries stay inside
//! one block, which conditions can be evaluated where they are used, and where
//! NZCV is still needed.

use std::collections::HashMap;

use super::block_registers::BlockRegisters;
use crate::abi::aarch64::A64FallbackBlock;
use crate::hash::{FastHashMap, FastHashSet};
use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{ArmRuntimeOp, OpKind};
use crate::ir::types::{
    ArchReg, ArmReg, BlockId, Condition, OpWidth, SrcOperand, VLaneOp, VReg, VecElementType,
    VirtualId,
};
use crate::ir::{SmirBlock, SmirFunction, Terminator};
use crate::lower::runs::BlockRuns;
use crate::optimize::page_loops::PageLoops;

/// Weight of a loop body relative to the code around it.
const LOOP_WEIGHT: u32 = 8;
const MAX_WEIGHT: u32 = LOOP_WEIGHT * LOOP_WEIGHT * LOOP_WEIGHT;

const NZCV: VReg = VReg::Arch(ArchReg::Arm(ArmReg::Nzcv));
const SYSREG_NZCV: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (2 << 3);

/// A temporary that never reaches a register, because its users can evaluate it.
#[derive(Clone, Copy, Debug)]
pub(super) enum Fused {
    /// 1 if the condition holds for NZCV, otherwise 0.
    Condition(Condition),
    /// Nonzero if the low `width` bits of the register have a bit in common
    /// with the mask.
    Bits {
        source: VReg,
        mask: u64,
        width: OpWidth,
    },
    /// Nonzero if the 64-bit register differs from the constant.
    Difference { source: VReg, value: i64 },
    /// A constant, of which the low bits that the operation computes count.
    Constant(i64),
    /// The same constant count in each element, for a shift by a vector.
    Splat(i8),
}

impl Fused {
    /// The register that the value is computed from.
    fn source(&self) -> Option<VReg> {
        match *self {
            Self::Bits { source, .. } | Self::Difference { source, .. } => Some(source),
            Self::Condition(_) | Self::Constant(_) | Self::Splat(_) => None,
        }
    }
}

/// The result of an operation that has only constant operands.
fn constant_result(kind: &OpKind) -> Option<(VirtualId, i64)> {
    let immediate = |operand: &SrcOperand| match operand {
        SrcOperand::Imm(value) | SrcOperand::Imm64(value) => Some(*value),
        SrcOperand::Reg(VReg::Imm(value)) => Some(*value),
        _ => None,
    };
    match kind {
        OpKind::Add {
            dst: VReg::Virtual(id),
            src1: VReg::Imm(first),
            src2,
            flags: FlagUpdate::None,
            ..
        } => Some((*id, first.wrapping_add(immediate(src2)?))),
        OpKind::Sub {
            dst: VReg::Virtual(id),
            src1: VReg::Imm(first),
            src2,
            flags: FlagUpdate::None,
            ..
        } => Some((*id, first.wrapping_sub(immediate(src2)?))),
        OpKind::Neg {
            dst: VReg::Virtual(id),
            src: VReg::Imm(value),
            flags: FlagUpdate::None,
            ..
        } => Some((*id, value.wrapping_neg())),
        OpKind::Not {
            dst: VReg::Virtual(id),
            src: VReg::Imm(value),
            ..
        } => Some((*id, !value)),
        _ => None,
    }
}

/// Whether the lowerer has inline code for a shift of `elem` by a constant: to
/// the left, or to the right for a negative `count`.
pub(super) fn constant_shift_fits(count: i8, elem: VecElementType) -> bool {
    let bits = 8 * elem.bytes() as i32;
    (-bits..bits).contains(&i32::from(count))
}

/// Register class of a temporary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Class {
    General,
    Vector,
}

/// A temporary that is defined and used in one block.
#[derive(Clone, Copy, Debug)]
pub(super) struct Temporary {
    pub(super) class: Class,
    /// Index of the operation that defines it.
    pub(super) defined: usize,
    /// Index of the last operation that reads it, or the operation count if the
    /// terminator does.
    pub(super) last_use: usize,
}

#[derive(Default)]
pub(super) struct BlockPlan {
    pub(super) weight: u32,
    pub(super) temporaries: FastHashMap<VirtualId, Temporary>,
    pub(super) fused: FastHashMap<VirtualId, Fused>,
    pub(super) registers: BlockRegisters,
    /// Accesses that share a translation.
    pub(super) runs: BlockRuns,
    /// Whether NZCV is needed before each operation, and before the terminator.
    nzcv_needed: Vec<bool>,
}

impl BlockPlan {
    /// Whether NZCV as it is before operation `index` is still needed.
    pub(super) fn needs_nzcv_before(&self, index: usize) -> bool {
        self.nzcv_needed.get(index).copied().unwrap_or(true)
    }
}

/// Results for every block that is lowered from its operations.
#[derive(Default)]
pub(super) struct RegionPlan {
    pub(super) blocks: FastHashMap<BlockId, BlockPlan>,
    /// Weight of the blocks that the runtime executes.
    pub(super) interpreted: u32,
    /// Blocks that need NZCV on entry.
    nzcv_on_entry: FastHashSet<BlockId>,
}

/// How a run of operations treats NZCV.
#[derive(Clone, Copy, Debug, Default)]
struct NzcvUse {
    /// The run needs the value from before it.
    needs: bool,
    /// The run replaces the value on every path.
    replaces: bool,
}

impl NzcvUse {
    /// Whether NZCV is needed before the run if it is needed after it.
    fn needed_before(self, after: bool) -> bool {
        self.needs || (after && !self.replaces)
    }
}

/// Blocks and edges that leave the native code.
pub(super) struct Exits<'a> {
    pub(super) blocks: &'a HashMap<BlockId, u64>,
    pub(super) edges: &'a HashMap<(BlockId, BlockId), u64>,
    pub(super) fallbacks: &'a HashMap<BlockId, A64FallbackBlock>,
}

impl Exits<'_> {
    /// Whether `block` is lowered from its operations.
    pub(super) fn has_operations(&self, block: BlockId) -> bool {
        !self.blocks.contains_key(&block) && !self.fallbacks.contains_key(&block)
    }
}

impl RegionPlan {
    /// The plan for `func`, some of whose loops have the second copies `copies`.
    pub(super) fn new(func: &SmirFunction, exits: &Exits, copies: Option<&PageLoops>) -> Self {
        let weights = match copies {
            Some(pages) => {
                let weight = |id| u32::try_from(pages.weight(id)).unwrap_or(MAX_WEIGHT);
                let ids = func.blocks.iter().map(|block| block.id);
                ids.map(|id| (id, weight(id))).collect()
            }
            None => block_weights(func),
        };
        // The copies of a block have the same temporaries.
        let original = |id: BlockId| copies.and_then(|pages| pages.original(id)).unwrap_or(id);
        let registers: Vec<(&SmirBlock, BlockRegisters)> = func
            .blocks
            .iter()
            .filter(|block| exits.has_operations(block.id))
            .map(|block| (block, BlockRegisters::new(block)))
            .collect();
        let homes = virtual_blocks(&registers, original);
        let mut plan = Self::default();
        plan.interpreted = func
            .blocks
            .iter()
            .filter(|block| exits.fallbacks.contains_key(&block.id))
            .filter_map(|block| weights.get(&block.id))
            .fold(0, |total: u32, &weight| total.saturating_add(weight));
        for (block, registers) in registers {
            let home = original(block.id);
            let temporaries =
                temporaries(block, &registers, |id| homes.get(&id) == Some(&Some(home)));
            let mut block_plan = BlockPlan {
                weight: weights.get(&block.id).copied().unwrap_or(1),
                fused: fused_values(block, &registers, &temporaries),
                temporaries,
                registers,
                runs: BlockRuns::default(),
                nzcv_needed: Vec::new(),
            };
            block_plan.extend_fused_sources();
            plan.blocks.insert(block.id, block_plan);
        }
        plan.find_nzcv_uses(func, exits);
        plan
    }

    pub(super) fn needs_nzcv_on_entry(&self, block: BlockId) -> bool {
        self.nzcv_on_entry.contains(&block)
    }

    fn find_nzcv_uses(&mut self, func: &SmirFunction, exits: &Exits) {
        // Every exit publishes NZCV. A fallback block reads it.
        self.nzcv_on_entry = func
            .blocks
            .iter()
            .map(|block| block.id)
            .filter(|&id| !exits.has_operations(id))
            .collect();

        /// NZCV in a block, whose terminator needs it if `at_end` is set.
        struct Flow {
            block: BlockId,
            operations: Vec<NzcvUse>,
            whole: NzcvUse,
            at_end: bool,
            successors: Vec<BlockId>,
        }
        let mut flows: Vec<Flow> = func
            .blocks
            .iter()
            .rev()
            .filter_map(|block| {
                let plan = self.blocks.get(&block.id)?;
                let operations: Vec<NzcvUse> = block
                    .ops
                    .iter()
                    .enumerate()
                    .map(|(index, op)| NzcvUse {
                        needs: may_exit(&op.kind) || plan.reads_nzcv(index, &op.kind),
                        replaces: plan.replaces_nzcv(index, &op.kind),
                    })
                    .collect();
                let mut whole = NzcvUse::default();
                for operation in &operations {
                    whole.needs |= operation.needs && !whole.replaces;
                    whole.replaces |= operation.replaces;
                }
                let successors = block.terminator.successors();
                let at_end = terminator_exits(&block.terminator)
                    || successors
                        .iter()
                        .any(|successor| exits.edges.contains_key(&(block.id, *successor)))
                    || matches!(
                        &block.terminator,
                        Terminator::CondBranch { cond, .. } if plan.reads_condition(cond)
                    );
                Some(Flow {
                    block: block.id,
                    operations,
                    whole,
                    at_end,
                    successors,
                })
            })
            .collect();

        let mut changed = true;
        while changed {
            changed = false;
            for flow in &mut flows {
                flow.at_end |= flow
                    .successors
                    .iter()
                    .any(|successor| self.nzcv_on_entry.contains(successor));
                if flow.whole.needed_before(flow.at_end) {
                    changed |= self.nzcv_on_entry.insert(flow.block);
                }
            }
        }
        for flow in flows {
            let mut needed = vec![flow.at_end; flow.operations.len() + 1];
            for (index, operation) in flow.operations.iter().enumerate().rev() {
                needed[index] = operation.needed_before(needed[index + 1]);
            }
            if let Some(plan) = self.blocks.get_mut(&flow.block) {
                plan.nzcv_needed = needed;
            }
        }
    }
}

impl BlockPlan {
    /// Keep a temporary until the last use of the fused value that is computed
    /// from it.
    fn extend_fused_sources(&mut self) {
        for (id, value) in &self.fused {
            let Some(VReg::Virtual(source)) = value.source() else {
                continue;
            };
            let Some(last_use) = self.temporaries.get(id).map(|range| range.last_use) else {
                continue;
            };
            if let Some(range) = self.temporaries.get_mut(&source) {
                range.last_use = range.last_use.max(last_use);
            }
        }
    }

    fn reads_condition(&self, vreg: &VReg) -> bool {
        matches!(vreg, VReg::Virtual(id) if matches!(self.fused.get(id), Some(Fused::Condition(_))))
    }

    /// Whether operation `index`, which is `kind`, replaces all of NZCV on every
    /// path.
    fn replaces_nzcv(&self, index: usize, kind: &OpKind) -> bool {
        !kind.flags_must_write().is_empty()
            || writes_nzcv_directly(kind, self.registers.dests(index))
    }

    /// Whether operation `index`, which is `kind`, reads NZCV.
    fn reads_nzcv(&self, index: usize, kind: &OpKind) -> bool {
        let fused_definition = matches!(
            kind,
            OpKind::TestCondition { dst: VReg::Virtual(id), .. } if self.fused.contains_key(id)
        );
        if fused_definition {
            return false;
        }
        !kind.flags_read().is_empty()
            || matches!(
                kind,
                OpKind::ReadSysReg {
                    reg: SYSREG_NZCV,
                    ..
                }
            )
            || self
                .registers
                .sources(index)
                .iter()
                .any(|source| *source == NZCV || self.reads_condition(source))
    }
}

/// Whether an operation that writes `dests` may change NZCV.
fn changes_nzcv(kind: &OpKind, dests: &[VReg]) -> bool {
    !kind.flags_written().is_empty() || writes_nzcv_directly(kind, dests)
}

fn writes_nzcv_directly(kind: &OpKind, dests: &[VReg]) -> bool {
    matches!(
        kind,
        OpKind::FCmp { .. }
            | OpKind::WriteSysReg {
                reg: SYSREG_NZCV,
                ..
            }
    ) || dests.contains(&NZCV)
}

/// Whether the operation may leave the native code, which publishes NZCV.
pub(super) fn may_exit(kind: &OpKind) -> bool {
    !matches!(
        kind,
        OpKind::Nop
            | OpKind::SpinHint
            | OpKind::Mov { .. }
            | OpKind::Add { .. }
            | OpKind::Sub { .. }
            | OpKind::Adc { .. }
            | OpKind::Sbb { .. }
            | OpKind::Neg { .. }
            | OpKind::MulU { .. }
            | OpKind::MulS { .. }
            | OpKind::MulAdd { .. }
            | OpKind::MulSub { .. }
            | OpKind::DivU { .. }
            | OpKind::DivS { .. }
            | OpKind::And { .. }
            | OpKind::Or { .. }
            | OpKind::Xor { .. }
            | OpKind::AndNot { .. }
            | OpKind::Not { .. }
            | OpKind::Cmp { .. }
            | OpKind::Cmn { .. }
            | OpKind::Test { .. }
            | OpKind::Clz { .. }
            | OpKind::Ctz { .. }
            | OpKind::Popcnt { .. }
            | OpKind::Bswap { .. }
            | OpKind::Rbit { .. }
            | OpKind::Bfx { .. }
            | OpKind::Bfi { .. }
            | OpKind::Crc32C { .. }
            | OpKind::Shl { .. }
            | OpKind::Shr { .. }
            | OpKind::Sar { .. }
            | OpKind::Rol { .. }
            | OpKind::Ror { .. }
            | OpKind::ZeroExtend { .. }
            | OpKind::SignExtend { .. }
            | OpKind::Truncate { .. }
            | OpKind::Select { .. }
            | OpKind::CMove { .. }
            | OpKind::TestCondition { .. }
            | OpKind::SetCC { .. }
            | OpKind::ReadSysReg { .. }
            | OpKind::WriteSysReg { .. }
            | OpKind::Fence { .. }
            | OpKind::Prefetch { .. }
            | OpKind::FAbs { .. }
            | OpKind::FNeg { .. }
            | OpKind::VMov { .. }
            | OpKind::VAnd { .. }
            | OpKind::VAndNot { .. }
            | OpKind::VOr { .. }
            | OpKind::VXor { .. }
            | OpKind::VBitSelect { .. }
            | OpKind::VBroadcast { .. }
            | OpKind::VInsertLane { .. }
            | OpKind::VExtractLane { .. }
            | OpKind::ArmRuntime(
                ArmRuntimeOp::Load { .. }
                    | ArmRuntimeOp::Store { .. }
                    | ArmRuntimeOp::SelectLevel { .. }
                    | ArmRuntimeOp::SelectRegions { .. }
            )
    )
}

fn terminator_exits(terminator: &Terminator) -> bool {
    !matches!(
        terminator,
        Terminator::Branch { .. } | Terminator::CondBranch { .. } | Terminator::Switch { .. }
    )
}

/// Estimated relative frequency of each block. A branch to an earlier address
/// closes a loop over all blocks in between.
pub(super) fn block_weights(func: &SmirFunction) -> FastHashMap<BlockId, u32> {
    let addresses: FastHashMap<BlockId, u64> = func
        .blocks
        .iter()
        .map(|block| (block.id, block.guest_pc))
        .collect();
    let mut loops = FastHashSet::default();
    for block in &func.blocks {
        for successor in block.terminator.successors() {
            if let Some(&start) = addresses.get(&successor)
                && start <= block.guest_pc
            {
                loops.insert((start, block.guest_pc));
            }
        }
    }
    func.blocks
        .iter()
        .map(|block| {
            let depth = loops
                .iter()
                .filter(|(start, end)| (*start..=*end).contains(&block.guest_pc))
                .count() as u32;
            let weight = LOOP_WEIGHT.saturating_pow(depth).min(MAX_WEIGHT);
            (block.id, weight)
        })
        .collect()
}

/// The only block that names a temporary, or `None` if several do. All blocks
/// with the same `original` count as that one.
fn virtual_blocks(
    registers: &[(&SmirBlock, BlockRegisters)],
    original: impl Fn(BlockId) -> BlockId,
) -> FastHashMap<VirtualId, Option<BlockId>> {
    let mut blocks = FastHashMap::default();
    for (block, registers) in registers {
        let block = original(block.id);
        for vreg in registers.all() {
            let VReg::Virtual(id) = vreg else { continue };
            blocks
                .entry(id)
                .and_modify(|home| {
                    if *home != Some(block) {
                        *home = None;
                    }
                })
                .or_insert(Some(block));
        }
    }
    blocks
}

/// Temporaries of `block` with a definition that precedes every use. A later
/// definition extends the range like a use, so that the register stays taken.
/// `is_local` tells whether no other block names a temporary.
fn temporaries(
    block: &SmirBlock,
    registers: &BlockRegisters,
    is_local: impl Fn(VirtualId) -> bool,
) -> FastHashMap<VirtualId, Temporary> {
    let mut found: FastHashMap<VirtualId, Temporary> = FastHashMap::default();
    let mut rejected = FastHashSet::default();
    let mut read = |found: &mut FastHashMap<VirtualId, Temporary>, vreg: VReg, index: usize| {
        if let VReg::Virtual(id) = vreg {
            match found.get_mut(&id) {
                Some(temporary) => temporary.last_use = index,
                None => {
                    rejected.insert(id);
                }
            }
        }
    };
    let mut mixed = FastHashSet::default();
    for (index, op) in block.ops.iter().enumerate() {
        for &source in registers.sources(index) {
            read(&mut found, source, index);
        }
        for &dst in registers.dests(index) {
            let VReg::Virtual(id) = dst else { continue };
            let class = result_class(&op.kind);
            let temporary = found.entry(id).or_insert(Temporary {
                class,
                defined: index,
                last_use: index,
            });
            temporary.last_use = index;
            if temporary.class != class {
                mixed.insert(id);
            }
        }
    }
    for &source in &registers.terminator {
        read(&mut found, source, block.ops.len());
    }
    found.retain(|id, _| is_local(*id) && !rejected.contains(id) && !mixed.contains(id));
    found
}

/// Register class in which an operation computes its result.
fn result_class(kind: &OpKind) -> Class {
    match kind {
        OpKind::FAdd { .. }
        | OpKind::FSub { .. }
        | OpKind::FMul { .. }
        | OpKind::FDiv { .. }
        | OpKind::FFma { .. }
        | OpKind::FSqrt { .. }
        | OpKind::FAbs { .. }
        | OpKind::FNeg { .. }
        | OpKind::FMin { .. }
        | OpKind::FMax { .. }
        | OpKind::FConvert { .. }
        | OpKind::FRound { .. }
        | OpKind::IntToFp { .. }
        | OpKind::VMov { .. }
        | OpKind::VAnd { .. }
        | OpKind::VAndNot { .. }
        | OpKind::VOr { .. }
        | OpKind::VXor { .. }
        | OpKind::VBitSelect { .. }
        | OpKind::VAdd { .. }
        | OpKind::VSub { .. }
        | OpKind::VAddSubSat { .. }
        | OpKind::VMul { .. }
        | OpKind::VDiv { .. }
        | OpKind::VMax { .. }
        | OpKind::VMin { .. }
        | OpKind::VFMinMaxNm { .. }
        | OpKind::VFma { .. }
        | OpKind::VUnary { .. }
        | OpKind::VReduce { .. }
        | OpKind::VPermute2 { .. }
        | OpKind::VTableLookup { .. }
        | OpKind::VInterleave { .. }
        | OpKind::VShuffle { .. }
        | OpKind::VByteShuffle { .. }
        | OpKind::VHorizontalBin { .. }
        | OpKind::VLane { .. }
        | OpKind::VNavg { .. }
        | OpKind::VShift { .. }
        | OpKind::VShiftAcc { .. }
        | OpKind::VCmp { .. }
        | OpKind::VBroadcast { .. }
        | OpKind::VInsertLane { .. }
        | OpKind::ArmSimdSaturating(_)
        | OpKind::ArmSimdLong(_)
        | OpKind::ArmSimdNarrow(_) => Class::Vector,
        _ => Class::General,
    }
}

/// Whether operations change `register` without naming it as a destination.
fn changes_unnamed(register: VReg) -> bool {
    matches!(
        register,
        VReg::Arch(ArchReg::Arm(ArmReg::Nzcv | ArmReg::Fpsr))
    )
}

/// Temporaries of `block` that can be evaluated where they are used.
fn fused_values(
    block: &SmirBlock,
    registers: &BlockRegisters,
    temporaries: &FastHashMap<VirtualId, Temporary>,
) -> FastHashMap<VirtualId, Fused> {
    let mut fused = FastHashMap::default();
    for (index, op) in block.ops.iter().enumerate() {
        let (id, value) = match &op.kind {
            OpKind::TestCondition {
                dst: VReg::Virtual(id),
                cond,
            } if !matches!(cond, Condition::Parity | Condition::NoParity) => {
                (*id, Fused::Condition(*cond))
            }
            OpKind::ZeroExtend {
                dst: VReg::Virtual(id),
                src,
                from_width: from_width @ (OpWidth::W8 | OpWidth::W16 | OpWidth::W32),
                ..
            } => (
                *id,
                Fused::Bits {
                    source: *src,
                    mask: from_width.mask(),
                    width: OpWidth::W32,
                },
            ),
            OpKind::And {
                dst: VReg::Virtual(id),
                src1,
                src2: SrcOperand::Imm(mask) | SrcOperand::Imm64(mask),
                width: width @ (OpWidth::W32 | OpWidth::W64),
                flags: FlagUpdate::None,
            } => (
                *id,
                Fused::Bits {
                    source: *src1,
                    mask: *mask as u64 & width.mask(),
                    width: *width,
                },
            ),
            OpKind::Xor {
                dst: VReg::Virtual(id),
                src1,
                src2: SrcOperand::Imm(value) | SrcOperand::Imm64(value),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            } => (
                *id,
                Fused::Difference {
                    source: *src1,
                    value: *value,
                },
            ),
            OpKind::VBroadcast {
                dst: VReg::Virtual(id),
                scalar: VReg::Imm(count),
                elem,
                ..
            } if constant_shift_fits(*count as i8, *elem) => (*id, Fused::Splat(*count as i8)),
            kind => match constant_result(kind) {
                Some((id, value)) => (id, Fused::Constant(value)),
                None => continue,
            },
        };
        if value.source().is_some_and(changes_unnamed) {
            continue;
        }
        if let Some(range) = temporaries.get(&id)
            && range.defined == index
            && every_use_tests(block, registers, VReg::Virtual(id), *range, &value)
        {
            fused.insert(id, value);
        }
    }
    fused
}

/// Whether all uses of `vreg`, a temporary with the range `range`, only test it
/// and still see the value it was computed from.
fn every_use_tests(
    block: &SmirBlock,
    registers: &BlockRegisters,
    vreg: VReg,
    range: Temporary,
    value: &Fused,
) -> bool {
    let shape = match block.ops[range.defined].kind {
        OpKind::VBroadcast { elem, lanes, .. } => Some((elem, lanes)),
        _ => None,
    };
    let mut changed = false;
    let behind = block.ops.iter().enumerate();
    for (index, op) in behind.take(range.last_use + 1).skip(range.defined + 1) {
        let dests = registers.dests(index);
        if dests.contains(&vreg) {
            return false;
        }
        let uses = registers
            .sources(index)
            .iter()
            .filter(|source| **source == vreg)
            .count();
        if uses != 0 {
            let tested = matches!(
                (&op.kind, value),
                (OpKind::Select { cond, .. }, Fused::Condition(_)) if *cond == vreg
            ) || matches!(
                (&op.kind, value),
                (
                    OpKind::VLane {
                        src2,
                        elem,
                        lanes,
                        op: VLaneOp::ShiftSigned8 | VLaneOp::ShiftSigned8Rnd,
                        set_ovf: false,
                        ..
                    },
                    Fused::Splat(_)
                ) if *src2 == vreg && shape == Some((*elem, *lanes))
            ) || matches!(
                (&op.kind, value),
                (OpKind::Select { cond, .. }, Fused::Constant(_)) if *cond != vreg
            );
            if changed || uses != 1 || !tested {
                return false;
            }
        }
        changed |= match value {
            Fused::Condition(_) => changes_nzcv(&op.kind, dests),
            Fused::Bits { source, .. } | Fused::Difference { source, .. } => dests.contains(source),
            Fused::Constant(_) | Fused::Splat(_) => false,
        };
    }
    let uses = registers
        .terminator
        .iter()
        .filter(|source| **source == vreg)
        .count();
    let tested = !matches!(value, Fused::Constant(_) | Fused::Splat(_))
        && matches!(&block.terminator, Terminator::CondBranch { cond, .. } if *cond == vreg);
    uses == 0 || (uses == 1 && tested && !changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::FunctionBuilder;
    use crate::ir::types::FunctionId;

    /// Whether a branch on `source & 0x10` tests `source` itself, behind a
    /// comparison of other registers.
    fn branch_tests_source(source: ArmReg) -> bool {
        let register = |register: ArmReg| VReg::Arch(ArchReg::Arm(register));
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        let targets = [0x1010, 0x1020].map(|pc| builder.create_block(pc));
        let masked = builder.alloc_vreg();
        builder.push_op(
            0x1000,
            OpKind::And {
                dst: masked,
                src1: register(source),
                src2: SrcOperand::Imm(0x10),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        builder.push_op(
            0x1004,
            OpKind::Cmp {
                src1: register(ArmReg::X(1)),
                src2: SrcOperand::Imm(0),
                width: OpWidth::W64,
            },
        );
        builder.set_terminator(Terminator::CondBranch {
            cond: masked,
            true_target: targets[0],
            false_target: targets[1],
        });
        for target in targets {
            builder.switch_to_block(target);
            builder.set_terminator(Terminator::Return { values: vec![] });
        }
        let function = builder.finish();
        let exits = Exits {
            blocks: &HashMap::new(),
            edges: &HashMap::new(),
            fallbacks: &HashMap::new(),
        };
        !RegionPlan::new(&function, &exits, None).blocks[&function.entry]
            .fused
            .is_empty()
    }

    #[test]
    fn a_branch_does_not_read_a_status_register_again() {
        assert!(branch_tests_source(ArmReg::X(0)));
        // The comparison changes NZCV without naming it, and floating-point
        // operations add to FPSR in the same way.
        assert!(!branch_tests_source(ArmReg::Nzcv));
        assert!(!branch_tests_source(ArmReg::Fpsr));
    }
}
