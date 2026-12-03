//! Production admission gates for AArch32 / Thumb guest SMIR lowered to
//! state-backed x86-64 native code via [`Aarch32X86_64Lowerer`](crate::smir::lower::cross::aarch32_guest_to_x86_64_host::Aarch32X86_64Lowerer).

use std::collections::HashMap;

use crate::smir::ir::SmirFunction;
use crate::smir::ir::flags::{FlagSet, FlagUpdate};
use crate::smir::ir::ops::{OpKind, SmirOp};
use crate::smir::ir::types::{BlockId, OpWidth, SrcOperand, VReg};

use super::aarch64::{aarch32_aarch64_native_op_shape_valid, aarch32_native_function_shape_valid};

/// Decide whether register-only AArch32 / Thumb SMIR is safe to lower and run
/// on an x86-64 host via [`ExecMem::run_aarch32_exit`](crate::smir::lower::runtime::ExecMem::run_aarch32_exit).
///
/// Frontier blocks named in `excluded` emit native exits and are not executed.
pub fn is_aarch32_x86_64_native_safe_excluding(
    func: &SmirFunction,
    excluded: &HashMap<BlockId, u64>,
) -> bool {
    is_aarch32_x86_64_native_safe_excluding_with_mem(func, excluded, false)
}

/// Memory-aware form of [`is_aarch32_x86_64_native_safe_excluding`].
///
/// Validates the exact AArch32 / Thumb SMIR subset implemented by
/// `Aarch32X86_64Lowerer`, including strict `FlagUpdate` checks on arithmetic
/// ops (`None`, `All`, or `Specific(NZCV)`).
pub fn is_aarch32_x86_64_native_safe_excluding_with_mem(
    func: &SmirFunction,
    excluded: &HashMap<BlockId, u64>,
    allow_mem: bool,
) -> bool {
    if !aarch32_native_function_shape_valid(func, excluded, |ops| {
        ops.chunk_by(|lhs, rhs| lhs.guest_pc == rhs.guest_pc)
            .all(|instruction| {
                instruction
                    .iter()
                    .all(|op| aarch32_aarch64_native_op_shape_valid(&op.kind, allow_mem))
                    || (allow_mem && has_local_load_writeback(instruction))
            })
    }) {
        return false;
    }

    let full_or_none = |flags: FlagUpdate| {
        flags == FlagUpdate::None
            || flags == FlagUpdate::All
            || flags == FlagUpdate::Specific(FlagSet::NZCV)
    };

    func.blocks
        .iter()
        .filter(|block| !excluded.contains_key(&block.id))
        .all(|block| {
            block.ops.iter().all(|op| match &op.kind {
                OpKind::Add { flags, .. }
                | OpKind::Sub { flags, .. }
                | OpKind::Adc { flags, .. }
                | OpKind::Sbb { flags, .. }
                | OpKind::Neg { flags, .. } => full_or_none(*flags),
                _ => true,
            })
        })
}

fn has_local_load_writeback(ops: &[SmirOp]) -> bool {
    let [save, load, writeback] = ops else {
        return false;
    };
    let OpKind::Mov {
        dst: saved @ VReg::Virtual(_),
        src: SrcOperand::Reg(original),
        width: OpWidth::W32,
    } = &save.kind
    else {
        return false;
    };
    let aliases_destination = match &load.kind {
        OpKind::Load { dst, .. } => dst == original,
        OpKind::LoadPair { dst1, dst2, .. } => dst1 == original || dst2 == original,
        _ => false,
    };
    if !aliases_destination || !aarch32_aarch64_native_op_shape_valid(&load.kind, true) {
        return false;
    }

    // The x86 lowerer spills the saved index in its frame across the load
    // callback. Validate the remaining writeback as ordinary A32 arithmetic.
    let mut restored = writeback.kind.clone();
    let (OpKind::Add {
        dst,
        src1,
        src2,
        flags: FlagUpdate::None,
        ..
    }
    | OpKind::Sub {
        dst,
        src1,
        src2,
        flags: FlagUpdate::None,
        ..
    }) = &mut restored
    else {
        return false;
    };
    let (SrcOperand::Reg(index) | SrcOperand::Shifted { reg: index, .. }) = src2 else {
        return false;
    };
    if dst != src1 || index != saved {
        return false;
    }
    *index = *original;
    aarch32_aarch64_native_op_shape_valid(&restored, true)
}
