/// Admission gate for AArch64 guest regions lowered to an x86-64 host via the
/// state-backed [`crate::lower::cross::arm::aarch64::x86_64::Aarch64X86_64Lowerer`].
///
/// Unlike [`super::is_aarch64_native_clobber_safe_excluding`], the x86-64 cross
/// lowerer keeps all guest X/SP/PC/NZCV/V/FPCR/FPSR slots in
/// [`crate::abi::aarch64::Aarch64GuestRegs`] and allocates 16-byte stack slots for `VReg::Virtual`,
/// so `X18`/`X28`/`X30`/`SP` and virtual temporaries are safe. Operations that
/// require unmarshalled CPU state (exclusive monitors, non-FP/NZCV sysregs,
/// traps, pair memory ops that risk replay, scalar FMin/FMax whose lifter
/// collapses FMIN/FMINNM, or x86-only ops) remain fail-closed.
pub fn is_aarch64_x86_64_native_safe_excluding(
    func: &crate::ir::SmirFunction,
    excluded: &std::collections::HashMap<crate::ir::types::BlockId, u64>,
    allow_mem: bool,
) -> bool {
    is_aarch64_x86_64_native_safe_with_fallbacks(
        func,
        excluded,
        allow_mem,
        false,
        &std::collections::HashSet::new(),
    )
}

/// Extended admission gate for `Aarch64X86_64Lowerer` used by the unified
/// multi-block AArch64 JIT runtime: skips `fallback_blocks` (lowered via
/// `insn_fallback_fn`) and optionally admits `LoadPair`/`StorePair`,
/// `LoadExclusive`/`StoreExclusive`/`ClearExclusive`, `FMin`/`FMax`, and
/// `Call`/`TailCall` terminators (which exit cleanly with `EXIT_REASON_CALL`
/// for fast region chaining).
pub fn is_aarch64_x86_64_native_safe_with_fallbacks(
    func: &crate::ir::SmirFunction,
    excluded: &std::collections::HashMap<crate::ir::types::BlockId, u64>,
    allow_mem: bool,
    allow_pairs_and_calls: bool,
    fallback_blocks: &std::collections::HashSet<crate::ir::types::BlockId>,
) -> bool {
    use crate::ir::ops::OpKind;
    use crate::ir::types::{ArchReg, ArmReg, FpPrecision, VLaneOp, VReg};
    use crate::ir::{CallTarget, Terminator};

    const SYSREG_NZCV: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (2 << 3);
    const SYSREG_FPCR: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (4 << 3);
    const SYSREG_FPSR: u32 = SYSREG_FPCR | 1;

    if !func.locals.is_empty() {
        return false;
    }

    let valid_vreg = |v: &VReg| match v {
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
    };

    for block in func
        .blocks
        .iter()
        .filter(|b| !excluded.contains_key(&b.id) && !fallback_blocks.contains(&b.id))
    {
        if !block.phis.is_empty() {
            return false;
        }
        if matches!(
            block.terminator,
            Terminator::Trap { .. } | Terminator::Unreachable
        ) {
            return false;
        }
        match &block.terminator {
            Terminator::Branch { .. } | Terminator::Return { .. } => {}
            Terminator::CondBranch { cond, .. } => {
                if !valid_vreg(cond) {
                    return false;
                }
            }
            Terminator::Switch { index, .. } => {
                if !valid_vreg(index) {
                    return false;
                }
            }
            Terminator::IndirectBranch { target, .. } => {
                if !valid_vreg(target) {
                    return false;
                }
            }
            Terminator::Call { target, .. } | Terminator::TailCall { target, .. }
                if allow_pairs_and_calls =>
            {
                let target_ok = match target {
                    CallTarget::GuestAddr(_) => true,
                    CallTarget::Indirect(reg) => valid_vreg(reg),
                    _ => false,
                };
                if !target_ok {
                    return false;
                }
            }
            Terminator::Call { .. }
            | Terminator::TailCall { .. }
            | Terminator::IndirectBranchMem { .. } => return false,
            Terminator::Trap { .. } | Terminator::Unreachable => return false,
        }

        for op in &block.ops {
            if !op.kind.dests().iter().all(valid_vreg)
                || !op.kind.source_vregs().iter().all(valid_vreg)
            {
                return false;
            }
            let allowed = match &op.kind {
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
                    allow_mem
                        && allow_pairs_and_calls
                        && super::register_pair::aarch64_pair_shape_valid(&op.kind)
                }
                OpKind::LoadExclusive { .. }
                | OpKind::StoreExclusive { .. }
                | OpKind::ClearExclusive => allow_mem && allow_pairs_and_calls,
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
                OpKind::FConvert { from, to, .. } => {
                    *from != FpPrecision::F80 && *to != FpPrecision::F80
                }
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
                _ => false,
            };
            if !allowed {
                return false;
            }
        }
    }
    true
}
