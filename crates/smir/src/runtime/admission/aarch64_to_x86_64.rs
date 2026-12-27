use std::collections::{HashMap, HashSet};

use crate::ir::ops::{ArmRuntimeOp, OpKind, SmirOp};
use crate::ir::types::{ArchReg, ArmReg, BlockId, FpPrecision, VLaneOp, VReg};
use crate::ir::{CallTarget, SmirFunction, Terminator};
use crate::lower::cross::arm::aarch64::x86_64::{
    lowers_encoded_access, lowers_encoded_instruction, lowers_sequence,
};

const SYSREG_NZCV: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (2 << 3);
const SYSREG_FPCR: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (4 << 3);
const SYSREG_FPSR: u32 = SYSREG_FPCR | 1;

/// Admission gate for AArch64 guest regions on an x86-64 host, which
/// [`Aarch64X86_64Lowerer`] compiles.
///
/// Every guest register has a slot in [`Aarch64GuestRegs`] or a home that the
/// lowerer assigns, and every virtual register one of its own, so unlike
/// [`super::is_aarch64_native_clobber_safe_excluding`] this gate excludes no
/// general-purpose register. Exclusive accesses and pairs need callbacks that
/// only some callers provide. Traps, `ReadSysReg` and `WriteSysReg` of registers
/// outside the guest state, and operations of other guests are rejected.
///
/// [`Aarch64X86_64Lowerer`]: crate::lower::cross::arm::aarch64::x86_64::Aarch64X86_64Lowerer
/// [`Aarch64GuestRegs`]: crate::abi::aarch64::Aarch64GuestRegs
pub fn is_aarch64_x86_64_native_safe_excluding(
    func: &SmirFunction,
    excluded: &HashMap<BlockId, u64>,
    allow_mem: bool,
) -> bool {
    is_aarch64_x86_64_native_safe_with_fallbacks(func, excluded, allow_mem, false, &HashSet::new())
}

/// Extended admission gate for `Aarch64X86_64Lowerer` used by the unified
/// multi-block AArch64 JIT runtime: skips `fallback_blocks` (lowered via
/// `insn_fallback_fn`) and optionally admits `LoadPair`/`StorePair`,
/// `LoadExclusive`/`StoreExclusive`/`ClearExclusive`, and `Call`/`TailCall`
/// terminators (which exit cleanly with `EXIT_REASON_CALL` for fast region
/// chaining).
pub fn is_aarch64_x86_64_native_safe_with_fallbacks(
    func: &SmirFunction,
    excluded: &HashMap<BlockId, u64>,
    allow_mem: bool,
    allow_pairs_and_calls: bool,
    fallback_blocks: &HashSet<BlockId>,
) -> bool {
    func.locals.is_empty()
        && func
            .blocks
            .iter()
            .filter(|b| !excluded.contains_key(&b.id) && !fallback_blocks.contains(&b.id))
            .all(|block| {
                block.phis.is_empty()
                    && admits_terminator(&block.terminator, allow_pairs_and_calls)
                    && block
                        .ops
                        .iter()
                        .all(|op| admits(&op.kind, allow_mem, allow_pairs_and_calls))
            })
}

/// Whether [`is_aarch64_x86_64_native_safe_with_fallbacks`] admits a block with
/// `ops`, pairs and calls included. It does not look at the terminator.
pub fn is_aarch64_x86_64_native_safe_instruction(ops: &[SmirOp], allow_mem: bool) -> bool {
    ops.iter().all(|op| admits(&op.kind, allow_mem, true))
}

/// Whether the guest state or the lowerer has a place for `vreg`.
fn has_place(vreg: &VReg) -> bool {
    match vreg {
        VReg::Virtual(_) | VReg::Imm(_) => true,
        VReg::Arch(ArchReg::Arm(reg)) => matches!(
            reg,
            ArmReg::X(0..=30)
                | ArmReg::Sp
                | ArmReg::Pc
                | ArmReg::Nzcv
                | ArmReg::Fpcr
                | ArmReg::Fpsr
                | ArmReg::V(0..=31)
        ),
        VReg::Arch(_) => false,
    }
}

fn admits_terminator(terminator: &Terminator, allow_calls: bool) -> bool {
    match terminator {
        Terminator::Branch { .. } | Terminator::Return { .. } => true,
        Terminator::CondBranch { cond: register, .. }
        | Terminator::Switch {
            index: register, ..
        }
        | Terminator::IndirectBranch {
            target: register, ..
        } => has_place(register),
        Terminator::Call { target, .. } | Terminator::TailCall { target, .. } => {
            allow_calls
                && match target {
                    CallTarget::GuestAddr(_) => true,
                    CallTarget::Indirect(register) => has_place(register),
                    _ => false,
                }
        }
        Terminator::IndirectBranchMem { .. }
        | Terminator::Trap { .. }
        | Terminator::Unreachable => false,
    }
}

fn admits(kind: &OpKind, allow_mem: bool, allow_pairs: bool) -> bool {
    let allowed = match kind {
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
        | OpKind::Shl { .. }
        | OpKind::Shr { .. }
        | OpKind::Sar { .. }
        | OpKind::Rol { .. }
        | OpKind::Ror { .. }
        | OpKind::Clz { .. }
        | OpKind::Ctz { .. }
        | OpKind::Popcnt { .. }
        | OpKind::Bswap { .. }
        | OpKind::Rbit { .. }
        | OpKind::Bfx { .. }
        | OpKind::Bfi { .. }
        | OpKind::Crc32C { .. }
        | OpKind::ZeroExtend { .. }
        | OpKind::SignExtend { .. }
        | OpKind::Truncate { .. }
        | OpKind::Select { .. }
        | OpKind::CMove { .. }
        | OpKind::TestCondition { .. }
        | OpKind::SetCC { .. }
        | OpKind::Fence { .. }
        | OpKind::Prefetch { .. } => true,
        OpKind::ReadSysReg { reg, .. } | OpKind::WriteSysReg { reg, .. } => {
            matches!(*reg, SYSREG_NZCV | SYSREG_FPCR | SYSREG_FPSR)
        }
        OpKind::Load { .. }
        | OpKind::Store { .. }
        | OpKind::VLoad { .. }
        | OpKind::VStore { .. }
        | OpKind::AtomicLoad { .. }
        | OpKind::AtomicStore { .. }
        | OpKind::AtomicRmw { .. }
        | OpKind::Cas { .. }
        | OpKind::CasPair { .. } => allow_mem,
        OpKind::LoadPair { .. } | OpKind::StorePair { .. } => {
            allow_mem && allow_pairs && super::register_pair::aarch64_pair_shape_valid(kind)
        }
        OpKind::LoadExclusive { .. } | OpKind::StoreExclusive { .. } | OpKind::ClearExclusive => {
            allow_mem && allow_pairs
        }
        OpKind::FAdd { precision, .. }
        | OpKind::FSub { precision, .. }
        | OpKind::FMul { precision, .. }
        | OpKind::FDiv { precision, .. }
        | OpKind::FFma { precision, .. }
        | OpKind::FSqrt { precision, .. }
        | OpKind::FAbs { precision, .. }
        | OpKind::FNeg { precision, .. }
        | OpKind::FMin { precision, .. }
        | OpKind::FMax { precision, .. }
        | OpKind::FCmp { precision, .. }
        | OpKind::FRound { precision, .. } => *precision != FpPrecision::F80,
        OpKind::FConvert { from, to, .. } => *from != FpPrecision::F80 && *to != FpPrecision::F80,
        OpKind::IntToFp { fp_precision, .. } | OpKind::FpToInt { fp_precision, .. } => {
            *fp_precision != FpPrecision::F80
        }
        OpKind::VMov { .. }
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
        | OpKind::VNavg { .. }
        | OpKind::VShift { .. }
        | OpKind::VShiftAcc { .. }
        | OpKind::VCmp { .. }
        | OpKind::VBroadcast { .. }
        | OpKind::VInsertLane { .. }
        | OpKind::VExtractLane { .. } => true,
        OpKind::VLane {
            set_ovf: false,
            op:
                VLaneOp::Add
                | VLaneOp::Sub
                | VLaneOp::Mul
                | VLaneOp::Min
                | VLaneOp::Max
                | VLaneOp::And
                | VLaneOp::Or
                | VLaneOp::Xor
                | VLaneOp::AndNot
                | VLaneOp::OrNot
                | VLaneOp::Not
                | VLaneOp::AddSat
                | VLaneOp::SubSat
                | VLaneOp::Avg
                | VLaneOp::AvgRnd
                | VLaneOp::Sign
                | VLaneOp::AbsDiff
                | VLaneOp::ShiftSigned8
                | VLaneOp::ShiftSigned8Rnd,
            ..
        } => true,
        OpKind::ArmSimdSaturating(s) => s.shape_valid(),
        OpKind::ArmSimdLong(l) => l.shape_valid(),
        OpKind::ArmSimdNarrow(n) => n.shape_valid(),
        OpKind::ArmRuntime(ArmRuntimeOp::Sequence(sequence)) => {
            (allow_mem || !kind.reads_memory() && !kind.writes_memory())
                && lowers_sequence(sequence)
        }
        OpKind::ArmRuntime(operation) => operation.valid() && (allow_mem || !kind.reads_memory()),
        OpKind::ArmHost(operation) => lowers_encoded_instruction(operation),
        OpKind::ArmHostAccess(access) => allow_mem && lowers_encoded_access(access),
        _ => false,
    };
    allowed && kind.dests().iter().all(has_place) && kind.source_vregs().iter().all(has_place)
}
