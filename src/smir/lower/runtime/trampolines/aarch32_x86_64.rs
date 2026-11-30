//! Production admission gates for AArch32 / Thumb guest SMIR lowered to
//! state-backed x86-64 native code via [`Aarch32X86_64Lowerer`](crate::smir::lower::cross::aarch32_guest_to_x86_64_host::Aarch32X86_64Lowerer).

use std::collections::HashMap;

use crate::smir::ir::SmirFunction;
use crate::smir::ir::flags::{FlagSet, FlagUpdate};
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::BlockId;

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
    if !super::is_aarch32_aarch64_native_clobber_safe_excluding_with_mem(func, excluded, allow_mem)
    {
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
