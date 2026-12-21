/// AArch64 analogue of [`crate::smir::lower::runtime::is_native_clobber_safe_excluding`]: decide whether the
/// EXECUTED (non-exit) blocks of `func` are safe to run through the identity-map
/// AArch64 entry trampoline (`rax_a64_enter_native`). `excluded` holds the
/// native-exit (frontier) blocks, whose bodies never execute natively.
///
/// The identity map (guest `Xn` ⇒ host `Xn`) leaves every host GPR holding live
/// guest state, and the trampoline reserves host X18 (platform), X28 (state
/// pointer), X30 (link), and SP (host stack). So a block is unsafe if it:
///   1. uses a non-JIT-safe op (touches memory / has side effects / is
///      unvalidated) — except register-destination `Load`/`Store` when
///      `allow_mem` (they lower to MMU helper call-outs), and except `DivU`/
///      `DivS` which are clean on AArch64 (the shared [`crate::smir::ir::ops::OpKind::is_jit_safe`]
///      excludes them only to model x86's `#DE`);
///   2. writes a `VReg::Virtual` temporary (would alias a guest GPR); or
///   3. reads or writes guest X18/X28/X30/SP — a read is tolerated only as a
///      memory operand under `allow_mem` (the helper reads the frozen value
///      from the state struct, not the live host register).
/// A trailing `TestCondition` feeding the block's `CondBranch` is exempt (the
/// lowerer folds it into a `B.cond` and never materializes its dst).
pub fn is_aarch64_native_clobber_safe_excluding(
    func: &crate::smir::ir::SmirFunction,
    excluded: &std::collections::HashMap<crate::smir::ir::types::BlockId, u64>,
    allow_mem: bool,
) -> bool {
    if !func.locals.is_empty() {
        return false;
    }
    if !crate::smir::lower::aarch64::aarch64_fusions_are_private(func) {
        return false;
    }
    for block in func.blocks.iter().filter(|b| !excluded.contains_key(&b.id)) {
        if !block.phis.is_empty() || !aarch64_block_is_clobber_safe(block, allow_mem) {
            return false;
        }
    }
    true
}
pub(crate) fn aarch64_mem_helper_op(op: &crate::smir::ir::ops::OpKind) -> bool {
    use crate::smir::ir::ops::OpKind;

    // Pair helpers remain excluded from the AArch64 native gate because
    // non-bounded regions replay faulting instructions and could duplicate the
    // first store of a faulting STP; bounded_jit_tests also requires LDP/STP
    // to stay at the interpreter frontier.
    matches!(
        op,
        OpKind::Load { .. } | OpKind::Store { .. } | OpKind::VLoad { .. } | OpKind::VStore { .. }
    )
}
pub(crate) fn aarch64_fp_trampoline_vreg(vreg: &crate::smir::ir::types::VReg) -> bool {
    use crate::smir::ir::types::{ArchReg, ArmReg, VReg};

    matches!(
        vreg,
        VReg::Arch(ArchReg::Arm(ArmReg::V(_) | ArmReg::Fpcr | ArmReg::Fpsr))
    )
}
pub(crate) fn aarch64_fp_sysreg(reg: u32) -> bool {
    const SYSREG_FPCR: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (4 << 3);
    const SYSREG_FPSR: u32 = SYSREG_FPCR | 1;

    matches!(reg, SYSREG_FPCR | SYSREG_FPSR)
}
pub(crate) fn aarch64_op_needs_fp_trampoline(op: &crate::smir::ir::ops::OpKind) -> bool {
    use crate::smir::ir::ops::OpKind;

    let touches_raw_fp_sysreg = match op {
        OpKind::ReadSysReg { reg, .. } | OpKind::WriteSysReg { reg, .. } => aarch64_fp_sysreg(*reg),
        _ => false,
    };

    touches_raw_fp_sysreg
        || op.dests().iter().any(aarch64_fp_trampoline_vreg)
        || op.source_vregs().iter().any(aarch64_fp_trampoline_vreg)
}
pub(crate) fn aarch64_block_is_clobber_safe(
    block: &crate::smir::ir::SmirBlock,
    allow_mem: bool,
) -> bool {
    use crate::smir::ir::Terminator;
    use crate::smir::ir::ops::OpKind;
    use crate::smir::ir::types::{ArchReg, ArmReg, VReg};

    // Host BRK/UDF would signal the emulator rather than deliver the guest
    // exception. Excluded frontier blocks are filtered by the caller, so every
    // trap that reaches this predicate must remain interpreter-only.
    if matches!(
        block.terminator,
        Terminator::Trap { .. } | Terminator::Unreachable
    ) {
        return false;
    }

    // Reserved host registers under the identity-map trampoline. A guest write to
    // any of these clobbers host platform/state/link/stack; a guest read returns
    // the host (not guest) value. X28 holds the live state pointer; X18 is the
    // macOS platform register; X30 is the trampoline link; SP is the host stack
    // (guest SP is never loaded).
    let touches_reserved = |v: &VReg| {
        matches!(
            v,
            VReg::Arch(ArchReg::Arm(ArmReg::X(18)))
                | VReg::Arch(ArchReg::Arm(ArmReg::X(28)))
                | VReg::Arch(ArchReg::Arm(ArmReg::X(30)))
                | VReg::Arch(ArchReg::Arm(ArmReg::Sp))
        )
    };

    match &block.terminator {
        Terminator::CondBranch { cond, .. } if touches_reserved(cond) => return false,
        Terminator::Switch { index, .. } if touches_reserved(index) => return false,
        Terminator::IndirectBranch { target, .. } if touches_reserved(target) => return false,
        _ => {}
    }

    let n = block.ops.len();
    let mut fusion_end = 0;
    for (i, op) in block.ops.iter().enumerate() {
        if i < fusion_end {
            continue;
        }
        if let Some(fusion) = crate::smir::lower::aarch64::aarch64_fusion(&block.ops[i..]) {
            fusion_end = i + fusion.consumed;
            continue;
        }
        if i + 1 == n {
            if let (Terminator::CondBranch { cond, .. }, OpKind::TestCondition { dst, .. }) =
                (&block.terminator, &op.kind)
            {
                if dst == cond {
                    continue;
                }
            }
        }
        if !crate::smir::lower::aarch64::integer_scalar_provenance_valid(op) {
            return false;
        }
        // These operations access x86-specific architectural state. The
        // AArch64 guest-state ABI has no corresponding fields or lowerers, so
        // their generic JIT-safety classification must not admit them here.
        if matches!(
            op.kind,
            OpKind::SetAC { .. }
                | OpKind::X86RequireApx
                | OpKind::X86RequireSse4a
                | OpKind::X86RequireTbm
                | OpKind::X86RequireXop
                | OpKind::X86CheckAlignmentAc { .. }
                | OpKind::X86XopPackedBit { .. }
                | OpKind::X86Sse4aBitfield { .. }
                | OpKind::X86Cli { .. }
                | OpKind::X86Sti { .. }
                | OpKind::X86Clts
                | OpKind::X86CacheMaintenance { .. }
                | OpKind::X86Msr(..)
                | OpKind::X86ReadControl { .. }
                | OpKind::X86Smsw(..)
                | OpKind::X86SystemSelectorStore(..)
                | OpKind::X86SystemSelectorLoad(..)
                | OpKind::X86SelectorVerify(..)
                | OpKind::X86SelectorQuery(..)
                | OpKind::X86FarJump(..)
                | OpKind::X86FarCall(..)
                | OpKind::X86FarReturn(..)
                | OpKind::X86FastSystemTransfer(..)
                | OpKind::X86Lmsw(..)
                | OpKind::X86DescriptorTableStore(..)
                | OpKind::X86DescriptorTableLoad(..)
                | OpKind::X86Invlpg(..)
                | OpKind::X86Invpcid(..)
                | OpKind::X86WriteControl { .. }
                | OpKind::X86ReadDebug { .. }
                | OpKind::X86WriteDebug { .. }
                | OpKind::X86X87Control { .. }
                | OpKind::X86X87Data { .. }
                | OpKind::X86Random { .. }
                | OpKind::X86ReadPid { .. }
                | OpKind::X86XGetBv { .. }
                | OpKind::X86XSetBv { .. }
                | OpKind::X86FsGsBase { .. }
                | OpKind::X86SwapGs { .. }
                | OpKind::X86MonitorMwait(..)
                | OpKind::X86WaitPkg(..)
                | OpKind::X86Pkru { .. }
                | OpKind::X86ReadTsc(..)
                | OpKind::X86ReadPmc(..)
                | OpKind::X86Cpuid { .. }
                | OpKind::X86Lea { .. }
        ) {
            return false;
        }
        let mem_ok = allow_mem && aarch64_mem_helper_op(&op.kind);
        // AArch64-clean register-only ops that the x86-tuned `is_jit_safe`
        // whitelist omits: UDIV/SDIV never trap on AArch64 (no x86 `#DE`), and
        // CLZ/RBIT/REV(Bswap)/bitfield insert+extract are pure ALU ops the
        // native lowerer emits correctly (validated by the differential harness
        // in tests/suites/smir/lower/aarch64_native.rs). Admitting them lets the emulator JIT
        // real scalar loops that use them instead of deopting.
        let a64_ok = matches!(
            op.kind,
            OpKind::DivU { .. }
                | OpKind::DivS { .. }
                | OpKind::AndNot { .. }
                | OpKind::MulAdd { .. }
                | OpKind::MulSub { .. }
                | OpKind::Select { .. }
                | OpKind::Truncate { .. }
                | OpKind::Clz { .. }
                | OpKind::Rbit { .. }
                | OpKind::Bswap { .. }
                | OpKind::Bfx { .. }
                | OpKind::Bfi { .. }
                // IEEE-exact / correctly-rounded scalar FP (run via the FP
                // trampoline which marshals V0-V31 + FPCR/FPSR). Scalar FMin/FMax
                // remain excluded because the lowerer emits FMINNM/FMAXNM.
                | OpKind::FAdd { .. }
                | OpKind::FSub { .. }
                | OpKind::FMul { .. }
                | OpKind::FDiv { .. }
                | OpKind::FFma { .. }
                | OpKind::FSqrt { .. }
                | OpKind::FAbs { .. }
                | OpKind::FNeg { .. }
                | OpKind::FCmp { .. }
                | OpKind::FConvert { .. }
                | OpKind::IntToFp { .. }
                | OpKind::FpToInt { .. }
                | OpKind::FRound { .. }
                // NEON three-same vector arithmetic/logic the lowerer emits
                // natively (run via the V-register FP trampoline). Element-type/
                // arrangement forms the lowerer can't handle bail at lower time.
                | OpKind::VAdd { .. }
                | OpKind::VSub { .. }
                | OpKind::VAddSubSat { .. }
                | OpKind::VMul { .. }
                | OpKind::VDiv { .. }
                | OpKind::VUnary { .. }
                | OpKind::VReduce { .. }
                | OpKind::VFMinMaxNm { .. }
                | OpKind::VPermute2 { .. }
                | OpKind::VTableLookup { .. }
                | OpKind::VInterleave { .. }
                | OpKind::VShuffle { .. }
                | OpKind::VByteShuffle { .. }
                | OpKind::VHorizontalBin { .. }
                | OpKind::VMax { .. }
                | OpKind::VMin { .. }
                | OpKind::VAnd { .. }
                | OpKind::VAndNot { .. }
                | OpKind::VOr { .. }
                | OpKind::VXor { .. }
                | OpKind::VBitSelect { .. }
                | OpKind::VFma { .. }
                | OpKind::VLane {
                    set_ovf: false,
                    op: crate::smir::ir::types::VLaneOp::Avg
                        | crate::smir::ir::types::VLaneOp::AvgRnd
                        | crate::smir::ir::types::VLaneOp::Min
                        | crate::smir::ir::types::VLaneOp::Max
                        | crate::smir::ir::types::VLaneOp::AbsDiff,
                    ..
                }
                | OpKind::VNavg { .. }
                | OpKind::VShift { .. }
                | OpKind::VShiftAcc { .. }
                | OpKind::VMov { .. }
                | OpKind::VBroadcast { .. }
                | OpKind::VInsertLane { .. }
                | OpKind::VExtractLane { .. }
        );
        let a64_vcmp_ok = crate::smir::lower::aarch64::aarch64_vcmp_shape_valid(op);
        let a64_lane_ok = crate::smir::lower::aarch64::aarch64_neon_lane_shape_valid(op);
        let a64_cmn_ok = crate::smir::lower::aarch64::aarch64_cmn_shape_valid(op);
        let a64_resize_ok = crate::smir::lower::aarch64::aarch64_resize_shape_valid(op);
        let a64_saturating_ok = crate::smir::lower::aarch64::aarch64_saturating_shape_valid(op);
        if !op.is_jit_safe()
            && !a64_ok
            && !a64_vcmp_ok
            && !a64_lane_ok
            && !a64_cmn_ok
            && !a64_resize_ok
            && !a64_saturating_ok
            && !mem_ok
        {
            return false;
        }
        if op
            .kind
            .dests()
            .iter()
            .any(|d| matches!(d, VReg::Virtual(_)))
        {
            return false;
        }
        if op.kind.dests().iter().any(touches_reserved) {
            return false;
        }
        if !mem_ok && op.kind.source_vregs().iter().any(touches_reserved) {
            return false;
        }
    }
    true
}

/// Hybrid admission gate for `Aarch64Lowerer` with `set_hybrid_state_regs(true)`,
/// `set_mem_helpers(allow_mem)`, `set_atomic_pair_helpers(allow_mem)`, and
/// `set_aarch64_control_exits(true)`.
///
/// Unlike [`is_aarch64_native_clobber_safe_excluding`], this gate admits guest
/// `SP`, `X18`, `X28`, `X30`, scalar `VReg::Virtual` temporaries, MMU-helper
/// atomics/exclusives/pairs, AArch64 `Call`/`TailCall`/`IndirectBranch`
/// dispatcher exits, and `fallback_blocks` lowered via `insn_fallback_fn`.
pub fn is_aarch64_hybrid_native_safe_excluding(
    func: &crate::smir::ir::SmirFunction,
    excluded: &std::collections::HashMap<crate::smir::ir::types::BlockId, u64>,
    allow_mem: bool,
    fallback_blocks: &std::collections::HashSet<crate::smir::ir::types::BlockId>,
) -> bool {
    use crate::smir::ir::Terminator;
    use crate::smir::ir::ops::OpKind;

    if !func.locals.is_empty() {
        return false;
    }
    if !crate::smir::lower::aarch64::aarch64_fusions_are_private(func) {
        return false;
    }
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
            Terminator::Trap { .. }
                | Terminator::Unreachable
                | Terminator::IndirectBranchMem { .. }
        ) {
            return false;
        }
        if let Terminator::Call { args, .. } | Terminator::TailCall { args, .. } = &block.terminator
            && !args.is_empty()
        {
            return false;
        }
        let n = block.ops.len();
        let mut fusion_end = 0;
        for (i, op) in block.ops.iter().enumerate() {
            if i < fusion_end {
                continue;
            }
            if let Some(fusion) = crate::smir::lower::aarch64::aarch64_fusion(&block.ops[i..]) {
                fusion_end = i + fusion.consumed;
                continue;
            }
            if i + 1 == n
                && let (Terminator::CondBranch { cond, .. }, OpKind::TestCondition { dst, .. }) =
                    (&block.terminator, &op.kind)
                && dst == cond
            {
                continue;
            }
            if !crate::smir::lower::aarch64::integer_scalar_provenance_valid(op) {
                return false;
            }
            let mem_or_atomic_ok = allow_mem
                && matches!(
                    op.kind,
                    OpKind::Load { .. }
                        | OpKind::Store { .. }
                        | OpKind::VLoad { .. }
                        | OpKind::VStore { .. }
                        | OpKind::LoadPair { .. }
                        | OpKind::StorePair { .. }
                        | OpKind::AtomicLoad { .. }
                        | OpKind::AtomicStore { .. }
                        | OpKind::AtomicRmw { .. }
                        | OpKind::Cas { .. }
                        | OpKind::CasPair { .. }
                        | OpKind::LoadExclusive { .. }
                        | OpKind::StoreExclusive { .. }
                        | OpKind::ClearExclusive
                );
            let a64_ok = matches!(
                op.kind,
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
                    | OpKind::AndNot { .. }
                    | OpKind::Or { .. }
                    | OpKind::Xor { .. }
                    | OpKind::Not { .. }
                    | OpKind::Cmp { .. }
                    | OpKind::Test { .. }
                    | OpKind::Shl { .. }
                    | OpKind::Shr { .. }
                    | OpKind::Sar { .. }
                    | OpKind::Rol { .. }
                    | OpKind::Ror { .. }
                    | OpKind::Select { .. }
                    | OpKind::CMove { .. }
                    | OpKind::SetCC { .. }
                    | OpKind::TestCondition { .. }
                    | OpKind::ZeroExtend { .. }
                    | OpKind::SignExtend { .. }
                    | OpKind::Truncate { .. }
                    | OpKind::Clz { .. }
                    | OpKind::Ctz { .. }
                    | OpKind::Popcnt { .. }
                    | OpKind::Rbit { .. }
                    | OpKind::Bswap { .. }
                    | OpKind::Bfx { .. }
                    | OpKind::Bfi { .. }
                    | OpKind::Crc32C { .. }
                    | OpKind::Fence { .. }
                    | OpKind::Prefetch { .. }
                    | OpKind::FAdd { .. }
                    | OpKind::FSub { .. }
                    | OpKind::FMul { .. }
                    | OpKind::FDiv { .. }
                    | OpKind::FFma { .. }
                    | OpKind::FSqrt { .. }
                    | OpKind::FAbs { .. }
                    | OpKind::FNeg { .. }
                    | OpKind::FCmp { .. }
                    | OpKind::FConvert { .. }
                    | OpKind::IntToFp { .. }
                    | OpKind::FpToInt { .. }
                    | OpKind::FRound { .. }
                    | OpKind::VAdd { .. }
                    | OpKind::VSub { .. }
                    | OpKind::VAddSubSat { .. }
                    | OpKind::VMul { .. }
                    | OpKind::VDiv { .. }
                    | OpKind::VUnary { .. }
                    | OpKind::VReduce { .. }
                    | OpKind::VFMinMaxNm { .. }
                    | OpKind::VPermute2 { .. }
                    | OpKind::VTableLookup { .. }
                    | OpKind::VInterleave { .. }
                    | OpKind::VShuffle { .. }
                    | OpKind::VByteShuffle { .. }
                    | OpKind::VHorizontalBin { .. }
                    | OpKind::VMax { .. }
                    | OpKind::VMin { .. }
                    | OpKind::VAnd { .. }
                    | OpKind::VAndNot { .. }
                    | OpKind::VOr { .. }
                    | OpKind::VXor { .. }
                    | OpKind::VBitSelect { .. }
                    | OpKind::VFma { .. }
                    | OpKind::VLane {
                        set_ovf: false,
                        op: crate::smir::ir::types::VLaneOp::Avg
                            | crate::smir::ir::types::VLaneOp::AvgRnd
                            | crate::smir::ir::types::VLaneOp::Min
                            | crate::smir::ir::types::VLaneOp::Max
                            | crate::smir::ir::types::VLaneOp::AbsDiff,
                        ..
                    }
                    | OpKind::VNavg { .. }
                    | OpKind::VShift { .. }
                    | OpKind::VShiftAcc { .. }
                    | OpKind::VMov { .. }
                    | OpKind::VBroadcast { .. }
                    | OpKind::VInsertLane { .. }
                    | OpKind::VExtractLane { .. }
            );
            let a64_vcmp_ok = crate::smir::lower::aarch64::aarch64_vcmp_shape_valid(op);
            let a64_lane_ok = crate::smir::lower::aarch64::aarch64_neon_lane_shape_valid(op);
            let a64_cmn_ok = crate::smir::lower::aarch64::aarch64_cmn_shape_valid(op);
            let a64_resize_ok = crate::smir::lower::aarch64::aarch64_resize_shape_valid(op);
            let a64_saturating_ok = crate::smir::lower::aarch64::aarch64_saturating_shape_valid(op);
            if !a64_ok
                && !a64_vcmp_ok
                && !a64_lane_ok
                && !a64_cmn_ok
                && !a64_resize_ok
                && !a64_saturating_ok
                && !mem_or_atomic_ok
            {
                return false;
            }
        }
    }
    true
}
