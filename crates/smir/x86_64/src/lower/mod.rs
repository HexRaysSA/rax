//! x86_64 code generator for SMIR.
//!
//! This module lowers SMIR IR to native x86_64 machine code.

pub mod avx10;

use std::collections::HashMap;

use rax_smir::ir::flags::{FlagSet, FlagUpdate};
use rax_smir::ir::ops::{
    OpKind, SmirOp, X86AdxKind, X86AluEncoding, X86BlsKind, X86CacheControlKind, X86CountKind,
    X86OpHint, X86RepMode, X86SsePrefix, X86StringKind, X86TbmKind, X86VecAlign, X86VecMap,
    X86X87ControlKind,
};
use rax_smir::ir::types::{
    Address, ArchReg, BlockId, Condition, DispSize, FenceKind, FpRoundMode, GuestAddr, MemWidth,
    OpWidth, ShiftOp, SignExtend, SrcOperand, VLaneOp, VReg, VecCmpCond, VecElementType,
    VecUnaryOp, VecWidth, X86Reg,
};
use rax_smir::ir::{
    CallTarget, SmirBlock, SmirFunction, Terminator, X86InstructionBytes,
    x86_evex_native_replay_spans,
};

use super::regalloc::{PhysReg, RegAlloc, RegLocation};
use super::{
    CodeBuffer, LowerError, LowerResult, RelocKind, RelocTarget, Relocation, SmirLowerer,
    X86_GUEST_APX_ENABLED_OFFSET, X86_GUEST_CALL_FN_OFFSET, X86_GUEST_CMPCCXADD_FN_OFFSET,
    X86_GUEST_CPL_OFFSET, X86_GUEST_CR0_OFFSET, X86_GUEST_CR4_OFFSET, X86_GUEST_CTX_OFFSET,
    X86_GUEST_EXIT_PC_OFFSET, X86_GUEST_FS_BASE_OFFSET, X86_GUEST_GS_BASE_OFFSET,
    X86_GUEST_K_OFFSET, X86_GUEST_LOAD_FN_OFFSET, X86_GUEST_MXCSR_OFFSET,
    X86_GUEST_PAIR_LOAD_FN_OFFSET, X86_GUEST_PAIR_STORE_FN_OFFSET, X86_GUEST_RFLAGS_OFFSET,
    X86_GUEST_STORE_FN_OFFSET, X86_GUEST_TSC_AUX_OFFSET, X86_GUEST_VEC_LOAD_FN_OFFSET,
    X86_GUEST_VEC_STORE_FN_OFFSET, X86_GUEST_X87_TAG_WORD_OFFSET, X86_GUEST_XCR0_OFFSET,
    X86_GUEST_XGETBV1_OFFSET, X86_GUEST_ZMM_OFFSET, X86_HOST_MXCSR_OFFSET, X86_STATE_PTR_AT_RBP,
};

use rax_smir::lower::x86_64::{BitTestRegOp, ShiftCount};
pub use rax_smir::lower::x86_64::{X86Cond, X86Emitter, X86SegPrefix};

mod block_analysis;
mod common;
mod control;
mod dispatch;
#[cfg(feature = "smir-jit")]
mod evex;
pub(crate) mod helper_abi;
mod helper_ops;
mod insn_fallback;
mod jit;
mod legacy;
mod lowerer;
mod memory;
mod native_replay;
mod native_stack_safety;
mod near_control;
mod ops;
mod pending_count;
mod retirement;
mod scalar;
mod split;
mod staged;
mod state;
mod state_backed;
mod system;
#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;
mod vector;
#[cfg(feature = "smir-jit")]
mod vex;

pub use block_analysis::{X86BlockAnalyses, X86BlockAnalysis};
pub use common::*;
pub use control::*;
pub use dispatch::*;
pub use helper_ops::*;
pub use insn_fallback::X86FallbackBlock;
#[cfg(all(test, feature = "smir-jit"))]
pub(crate) use jit::BorrowedOperands;
pub use jit::x86_calls_can_end_region;
pub(crate) use jit::{
    make_x86_stack_address, match_x86_stack_address, x86_guest_segment_base_offset,
};
pub use legacy::*;
pub use lowerer::*;
pub use memory::*;
pub use near_control::*;
pub(crate) use ops::x86_x87_state_shape_valid;
pub use scalar::*;
pub use state::*;
pub use state_backed::*;
pub use system::*;
pub use vector::*;

fn x86_state_backed_arch_gpr(reg: &VReg) -> bool {
    matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some_and(|index| index >= 16 || matches!(index, 4 | 5)))
}

pub(crate) fn x86_state_backed_gpr_cmove_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::CMove { dst, src, .. }
            if x86_state_backed_arch_gpr(dst) || x86_state_backed_arch_gpr(src)
    )
}

pub(crate) fn x86_state_backed_gpr_cmove_valid(op: &SmirOp) -> bool {
    let gpr_index = |reg: &VReg| match reg {
        VReg::Arch(ArchReg::X86(x86)) => x86.gpr_index(),
        _ => None,
    };
    let state_backed = |index: u8| index >= 16 || matches!(index, 4 | 5);

    matches!(
        &op.kind,
        OpKind::CMove {
            dst,
            src,
            cond,
            width: OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
        } if x86_state_backed_gpr_cmove_candidate(op)
            && op.x86_hint.is_none()
            && *cond != Condition::Always
            && gpr_index(dst).is_some()
            && gpr_index(src).is_some()
            && (gpr_index(dst).is_some_and(state_backed)
                || gpr_index(src).is_some_and(state_backed))
    )
}

pub(crate) fn x86_state_backed_gpr_setcc_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::SetCC { dst, .. } if x86_state_backed_arch_gpr(dst)
    )
}

pub(crate) fn x86_state_backed_gpr_setcc_valid(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::SetCC {
            dst,
            cond,
            width: OpWidth::W8 | OpWidth::W64,
        } if x86_state_backed_gpr_setcc_candidate(op)
            && op.x86_hint.is_none()
            && *cond != Condition::Always
            && matches!(dst, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some())
    )
}

pub(crate) fn x86_state_backed_gpr_not_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Not { dst, src, .. }
            if x86_state_backed_arch_gpr(dst) || x86_state_backed_arch_gpr(src)
    )
}

pub(crate) fn x86_state_backed_gpr_not_valid(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Not {
            dst: VReg::Arch(ArchReg::X86(dst)),
            src: VReg::Arch(ArchReg::X86(src)),
            width: OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
        } if x86_state_backed_gpr_not_candidate(op)
            && op.x86_hint.is_none()
            && dst.gpr_index().is_some()
            && src.gpr_index().is_some()
    )
}

pub(crate) fn x86_state_backed_gpr_neg_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Neg { dst, src, .. }
            if x86_state_backed_arch_gpr(dst) || x86_state_backed_arch_gpr(src)
    )
}

pub(crate) fn x86_state_backed_gpr_neg_valid(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Neg {
            dst: VReg::Arch(ArchReg::X86(dst)),
            src: VReg::Arch(ArchReg::X86(src)),
            width: OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
            flags: FlagUpdate::None | FlagUpdate::All,
        } if x86_state_backed_gpr_neg_candidate(op)
            && op.x86_hint.is_none()
            && dst.gpr_index().is_some()
            && src.gpr_index().is_some()
    )
}

pub(crate) fn x86_state_backed_gpr_inc_dec_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Inc { dst, src, .. } | OpKind::Dec { dst, src, .. }
            if x86_state_backed_arch_gpr(dst) || x86_state_backed_arch_gpr(src)
    )
}

pub(crate) fn x86_state_backed_gpr_inc_dec_valid(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Inc {
            dst: VReg::Arch(ArchReg::X86(dst)),
            src: VReg::Arch(ArchReg::X86(src)),
            width: OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
            flags: FlagUpdate::None | FlagUpdate::All,
        }
        | OpKind::Dec {
            dst: VReg::Arch(ArchReg::X86(dst)),
            src: VReg::Arch(ArchReg::X86(src)),
            width: OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
            flags: FlagUpdate::None | FlagUpdate::All,
        } if x86_state_backed_gpr_inc_dec_candidate(op)
            && op.x86_hint.is_none()
            && dst.gpr_index().is_some()
            && src.gpr_index().is_some()
    )
}

pub(crate) fn x86_state_backed_gpr_rotate_candidate(op: &SmirOp) -> bool {
    let state_amount = |amount: &SrcOperand| matches!(amount, SrcOperand::Reg(reg) if x86_state_backed_arch_gpr(reg));

    matches!(
        &op.kind,
        OpKind::Rol {
            dst, src, amount, ..
        }
        | OpKind::Ror {
            dst, src, amount, ..
        } if x86_state_backed_arch_gpr(dst)
            || x86_state_backed_arch_gpr(src)
            || state_amount(amount)
    )
}

pub(crate) fn x86_state_backed_gpr_rotate_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());
    let amount_valid = |amount: &SrcOperand| {
        matches!(amount, SrcOperand::Imm(_))
            || matches!(amount, SrcOperand::Reg(reg) if arch_gpr(reg))
    };
    let rotate_flags = FlagSet::CF.union(FlagSet::OF);
    let flags_valid = |flags: &FlagUpdate| {
        matches!(flags, FlagUpdate::None | FlagUpdate::All)
            || matches!(flags, FlagUpdate::Specific(set) if *set == rotate_flags)
    };

    x86_state_backed_gpr_rotate_candidate(op)
        && op.x86_hint.is_none()
        && match &op.kind {
            OpKind::Rol {
                dst,
                src,
                amount,
                width: OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
                flags,
            }
            | OpKind::Ror {
                dst,
                src,
                amount,
                width: OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
                flags,
            } => arch_gpr(dst) && arch_gpr(src) && amount_valid(amount) && flags_valid(flags),
            _ => false,
        }
}

pub(crate) fn x86_state_backed_gpr_shift_candidate(op: &SmirOp) -> bool {
    let state_amount = |amount: &SrcOperand| matches!(amount, SrcOperand::Reg(reg) if x86_state_backed_arch_gpr(reg));

    matches!(
        &op.kind,
        OpKind::Shl {
            dst, src, amount, ..
        }
        | OpKind::Shr {
            dst, src, amount, ..
        }
        | OpKind::Sar {
            dst, src, amount, ..
        } if x86_state_backed_arch_gpr(dst)
            || x86_state_backed_arch_gpr(src)
            || state_amount(amount)
    )
}

pub(crate) fn x86_state_backed_gpr_shift_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());
    let amount_valid = |amount: &SrcOperand| {
        matches!(amount, SrcOperand::Imm(_))
            || matches!(amount, SrcOperand::Reg(reg) if arch_gpr(reg))
    };

    x86_state_backed_gpr_shift_candidate(op)
        && op.x86_hint.is_none()
        && match &op.kind {
            OpKind::Shl {
                dst,
                src,
                amount,
                width: OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
                flags: FlagUpdate::None | FlagUpdate::All,
            }
            | OpKind::Shr {
                dst,
                src,
                amount,
                width: OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
                flags: FlagUpdate::None | FlagUpdate::All,
            }
            | OpKind::Sar {
                dst,
                src,
                amount,
                width: OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
                flags: FlagUpdate::None | FlagUpdate::All,
            } => arch_gpr(dst) && arch_gpr(src) && amount_valid(amount),
            _ => false,
        }
}

pub(crate) fn x86_state_backed_gpr_carry_rotate_candidate(op: &SmirOp) -> bool {
    let state_amount = |amount: &SrcOperand| matches!(amount, SrcOperand::Reg(reg) if x86_state_backed_arch_gpr(reg));
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());

    matches!(
        &op.kind,
        OpKind::Rcl {
            dst, src, amount, ..
        }
        | OpKind::Rcr {
            dst, src, amount, ..
        } if x86_state_backed_arch_gpr(dst)
            || x86_state_backed_arch_gpr(src)
            || state_amount(amount)
            // The identity-map fast path is exact only for the literal
            // count-one shape. Route every other architectural-GPR form
            // through the existing deterministic CF/OF state-backed merge.
            || (arch_gpr(dst) && arch_gpr(src) && !matches!(amount, SrcOperand::Imm(1)))
    )
}

pub(crate) fn x86_state_backed_gpr_carry_rotate_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());
    let amount_valid = |amount: &SrcOperand| {
        matches!(amount, SrcOperand::Imm(_))
            || matches!(amount, SrcOperand::Reg(reg) if arch_gpr(reg))
    };
    let rotate_flags = FlagSet::CF.union(FlagSet::OF);
    let flags_valid = |flags: &FlagUpdate| {
        matches!(flags, FlagUpdate::None | FlagUpdate::All)
            || matches!(flags, FlagUpdate::Specific(set) if *set == rotate_flags)
    };

    x86_state_backed_gpr_carry_rotate_candidate(op)
        && op.x86_hint.is_none()
        && match &op.kind {
            OpKind::Rcl {
                dst,
                src,
                amount,
                width: OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
                flags,
            }
            | OpKind::Rcr {
                dst,
                src,
                amount,
                width: OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
                flags,
            } => arch_gpr(dst) && arch_gpr(src) && amount_valid(amount) && flags_valid(flags),
            _ => false,
        }
}

pub(crate) fn x86_state_backed_gpr_double_shift_candidate(op: &SmirOp) -> bool {
    let state_amount = |amount: &SrcOperand| matches!(amount, SrcOperand::Reg(reg) if x86_state_backed_arch_gpr(reg));
    let needs_subword_guard = |width: OpWidth, amount: &SrcOperand| {
        width == OpWidth::W16
            && match amount {
                SrcOperand::Imm(value) => (*value as u64 & 0x1f) > 16,
                SrcOperand::Reg(_) => true,
                _ => false,
            }
    };

    match &op.kind {
        OpKind::Shld {
            dst,
            src,
            amount,
            width,
            ..
        }
        | OpKind::Shrd {
            dst,
            src,
            amount,
            width,
            ..
        } => {
            x86_state_backed_arch_gpr(dst)
                || x86_state_backed_arch_gpr(src)
                || state_amount(amount)
                || needs_subword_guard(*width, amount)
        }
        OpKind::X86NddDoubleShift {
            dst,
            base,
            fill,
            amount,
            width,
            ..
        } => {
            x86_state_backed_arch_gpr(dst)
                || x86_state_backed_arch_gpr(base)
                || x86_state_backed_arch_gpr(fill)
                || state_amount(amount)
                || needs_subword_guard(*width, amount)
        }
        _ => false,
    }
}

pub(crate) fn x86_state_backed_gpr_double_shift_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());
    let amount_valid = |amount: &SrcOperand| {
        matches!(amount, SrcOperand::Imm(_))
            || matches!(amount, SrcOperand::Reg(reg) if arch_gpr(reg))
    };
    let ndd_amount_valid = |amount: &SrcOperand| {
        matches!(amount, SrcOperand::Imm(_))
            || matches!(
                amount,
                SrcOperand::Reg(VReg::Arch(ArchReg::X86(X86Reg::Rcx)))
            )
    };

    x86_state_backed_gpr_double_shift_candidate(op)
        && op.x86_hint.is_none()
        && match &op.kind {
            OpKind::Shld {
                dst,
                src,
                amount,
                width: OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
                flags: FlagUpdate::None | FlagUpdate::All,
            }
            | OpKind::Shrd {
                dst,
                src,
                amount,
                width: OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
                flags: FlagUpdate::None | FlagUpdate::All,
            } => arch_gpr(dst) && arch_gpr(src) && amount_valid(amount),
            OpKind::X86NddDoubleShift {
                dst,
                base,
                fill,
                amount,
                width: OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
                flags: FlagUpdate::None | FlagUpdate::All,
                ..
            } => arch_gpr(dst) && arch_gpr(base) && arch_gpr(fill) && ndd_amount_valid(amount),
            _ => false,
        }
}

pub(crate) fn x86_state_backed_gpr_count_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::X86Count { dst, src, .. }
            if x86_state_backed_arch_gpr(dst) || x86_state_backed_arch_gpr(src)
    )
}

pub(crate) fn x86_state_backed_gpr_count_valid(op: &SmirOp) -> bool {
    let OpKind::X86Count {
        dst: VReg::Arch(ArchReg::X86(dst)),
        src: VReg::Arch(ArchReg::X86(src)),
        width: OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
        kind,
        flags,
    } = &op.kind
    else {
        return false;
    };
    let defined = match kind {
        X86CountKind::Popcnt => FlagSet::ALL_X86,
        X86CountKind::Tzcnt | X86CountKind::Lzcnt => FlagSet::CF.union(FlagSet::ZF),
    };

    x86_state_backed_gpr_count_candidate(op)
        && op.x86_hint.is_none()
        && dst.gpr_index().is_some()
        && src.gpr_index().is_some()
        && flags.as_set().difference(defined).is_empty()
}

pub(crate) fn x86_state_backed_gpr_bit_scan_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Bsf { dst, src, .. } | OpKind::Bsr { dst, src, .. }
            if x86_state_backed_arch_gpr(dst) || x86_state_backed_arch_gpr(src)
    )
}

pub(crate) fn x86_state_backed_gpr_bit_scan_valid(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Bsf {
            dst: VReg::Arch(ArchReg::X86(dst)),
            src: VReg::Arch(ArchReg::X86(src)),
            width: OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
            flags: FlagUpdate::None | FlagUpdate::Specific(FlagSet::ZF),
        }
        | OpKind::Bsr {
            dst: VReg::Arch(ArchReg::X86(dst)),
            src: VReg::Arch(ArchReg::X86(src)),
            width: OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
            flags: FlagUpdate::None | FlagUpdate::Specific(FlagSet::ZF),
        } if x86_state_backed_gpr_bit_scan_candidate(op)
            && op.x86_hint.is_none()
            && dst.gpr_index().is_some()
            && src.gpr_index().is_some()
    )
}

pub(crate) fn x86_state_backed_gpr_bit_test_candidate(op: &SmirOp) -> bool {
    let state_index = |index: &SrcOperand| matches!(index, SrcOperand::Reg(reg) if x86_state_backed_arch_gpr(reg));

    match &op.kind {
        OpKind::Bt { src, index, .. } => x86_state_backed_arch_gpr(src) || state_index(index),
        OpKind::Bts {
            dst, src, index, ..
        }
        | OpKind::Btr {
            dst, src, index, ..
        }
        | OpKind::Btc {
            dst, src, index, ..
        } => x86_state_backed_arch_gpr(dst) || x86_state_backed_arch_gpr(src) || state_index(index),
        _ => false,
    }
}

pub(crate) fn x86_state_backed_gpr_bit_test_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());
    let index_valid = |index: &SrcOperand| {
        matches!(index, SrcOperand::Imm(_) | SrcOperand::Imm64(_))
            || matches!(index, SrcOperand::Reg(reg) if arch_gpr(reg))
    };
    let width_valid = |width: &OpWidth| matches!(width, OpWidth::W16 | OpWidth::W32 | OpWidth::W64);

    x86_state_backed_gpr_bit_test_candidate(op)
        && op.x86_hint.is_none()
        && match &op.kind {
            OpKind::Bt { src, index, width } => {
                arch_gpr(src) && index_valid(index) && width_valid(width)
            }
            OpKind::Bts {
                dst,
                src,
                index,
                width,
            }
            | OpKind::Btr {
                dst,
                src,
                index,
                width,
            }
            | OpKind::Btc {
                dst,
                src,
                index,
                width,
            } => dst == src && arch_gpr(dst) && index_valid(index) && width_valid(width),
            _ => false,
        }
}

pub(crate) fn x86_state_backed_gpr_crc32_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Crc32C { dst, crc, data, .. }
            if x86_state_backed_arch_gpr(dst)
                || x86_state_backed_arch_gpr(crc)
                || x86_state_backed_arch_gpr(data)
    )
}

pub(crate) fn x86_state_backed_gpr_crc32_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());

    x86_state_backed_gpr_crc32_candidate(op)
        && op.x86_hint.is_none()
        && matches!(
                &op.kind,
                OpKind::Crc32C {
                    dst,
                    crc,
                    data,
                    data_width: OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
                } if dst == crc && arch_gpr(dst) && arch_gpr(data)
        )
}

pub(crate) fn x86_state_backed_gpr_and_not_candidate(op: &SmirOp) -> bool {
    let state_src2 =
        |src2: &SrcOperand| matches!(src2, SrcOperand::Reg(reg) if x86_state_backed_arch_gpr(reg));

    matches!(
        &op.kind,
        OpKind::AndNot {
            dst, src1, src2, ..
        } if x86_state_backed_arch_gpr(dst)
            || x86_state_backed_arch_gpr(src1)
            || state_src2(src2)
    )
}

pub(crate) fn x86_state_backed_gpr_and_not_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());
    let defined = FlagSet::CF
        .union(FlagSet::ZF)
        .union(FlagSet::SF)
        .union(FlagSet::OF);

    x86_state_backed_gpr_and_not_candidate(op)
        && op.x86_hint.is_none()
        && matches!(
            &op.kind,
            OpKind::AndNot {
                dst,
                src1,
                src2: SrcOperand::Reg(src2),
                width: OpWidth::W32 | OpWidth::W64,
                flags,
            } if arch_gpr(dst)
                && arch_gpr(src1)
                && arch_gpr(src2)
                && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(defined))
        )
}

pub(crate) fn x86_state_backed_gpr_bextr_bzhi_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Bextr {
            dst, src, control, ..
        } if x86_state_backed_arch_gpr(dst)
            || x86_state_backed_arch_gpr(src)
            || x86_state_backed_arch_gpr(control)
    ) || matches!(
        &op.kind,
        OpKind::Bzhi {
            dst, src, index, ..
        } if x86_state_backed_arch_gpr(dst)
            || x86_state_backed_arch_gpr(src)
            || x86_state_backed_arch_gpr(index)
    )
}

pub(crate) fn x86_state_backed_gpr_bextr_bzhi_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());
    let bextr_flags = FlagSet::CF.union(FlagSet::ZF).union(FlagSet::OF);
    let bzhi_flags = FlagSet::CF
        .union(FlagSet::ZF)
        .union(FlagSet::SF)
        .union(FlagSet::OF);

    if !x86_state_backed_gpr_bextr_bzhi_candidate(op) || op.x86_hint.is_some() {
        return false;
    }

    match &op.kind {
        OpKind::Bextr {
            dst,
            src,
            control,
            width: OpWidth::W32 | OpWidth::W64,
            flags,
        } => {
            arch_gpr(dst)
                && arch_gpr(src)
                && (arch_gpr(control) || matches!(control, VReg::Imm(_)))
                && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(bextr_flags))
        }
        OpKind::Bzhi {
            dst,
            src,
            index,
            width: OpWidth::W32 | OpWidth::W64,
            flags,
        } => {
            arch_gpr(dst)
                && arch_gpr(src)
                && arch_gpr(index)
                && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(bzhi_flags))
        }
        _ => false,
    }
}

pub(crate) fn x86_state_backed_gpr_bls_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::X86Bls { dst, src, .. }
            if x86_state_backed_arch_gpr(dst) || x86_state_backed_arch_gpr(src)
    )
}

pub(crate) fn x86_state_backed_gpr_bls_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());
    let defined = FlagSet::CF
        .union(FlagSet::ZF)
        .union(FlagSet::SF)
        .union(FlagSet::OF);

    x86_state_backed_gpr_bls_candidate(op)
        && op.x86_hint.is_none()
        && matches!(
            &op.kind,
            OpKind::X86Bls {
                dst,
                src,
                width: OpWidth::W32 | OpWidth::W64,
                flags,
                ..
            } if arch_gpr(dst)
                && arch_gpr(src)
                && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(defined))
        )
}

pub(crate) fn x86_state_backed_gpr_tbm_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::X86Tbm { dst, src, .. }
            if x86_state_backed_arch_gpr(dst) || x86_state_backed_arch_gpr(src)
    )
}

pub(crate) fn x86_state_backed_gpr_tbm_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());
    let defined = FlagSet::CF
        .union(FlagSet::ZF)
        .union(FlagSet::SF)
        .union(FlagSet::OF);

    x86_state_backed_gpr_tbm_candidate(op)
        && op.x86_hint.is_none()
        && matches!(
            &op.kind,
            OpKind::X86Tbm {
                dst,
                src,
                width: OpWidth::W32 | OpWidth::W64,
                flags,
                ..
            } if arch_gpr(dst)
                && arch_gpr(src)
                && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(defined))
        )
}

pub(crate) fn x86_state_backed_gpr_adx_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::X86Adx {
            dst, src1, src2, ..
        } if x86_state_backed_arch_gpr(dst)
            || x86_state_backed_arch_gpr(src1)
            || x86_state_backed_arch_gpr(src2)
    )
}

pub(crate) fn x86_state_backed_gpr_adx_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());

    let OpKind::X86Adx {
        dst,
        src1,
        src2,
        width: OpWidth::W32 | OpWidth::W64,
        kind,
        flags,
    } = &op.kind
    else {
        return false;
    };
    let output = match kind {
        X86AdxKind::Adcx => FlagSet::CF,
        X86AdxKind::Adox => FlagSet::OF,
    };

    x86_state_backed_gpr_adx_candidate(op)
        && op.x86_hint.is_none()
        && arch_gpr(dst)
        && arch_gpr(src1)
        && arch_gpr(src2)
        && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(output))
}

pub(crate) fn x86_state_backed_gpr_pdep_pext_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Pdep {
            dst, src, mask, ..
        }
        | OpKind::Pext {
            dst, src, mask, ..
        } if x86_state_backed_arch_gpr(dst)
            || x86_state_backed_arch_gpr(src)
            || x86_state_backed_arch_gpr(mask)
    )
}

pub(crate) fn x86_state_backed_gpr_pdep_pext_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());

    x86_state_backed_gpr_pdep_pext_candidate(op)
        && op.x86_hint.is_none()
        && matches!(
            &op.kind,
            OpKind::Pdep {
                dst,
                src,
                mask,
                width: OpWidth::W32 | OpWidth::W64,
            }
            | OpKind::Pext {
                dst,
                src,
                mask,
                width: OpWidth::W32 | OpWidth::W64,
            } if arch_gpr(dst) && arch_gpr(src) && arch_gpr(mask)
        )
}

pub(crate) fn x86_state_backed_gpr_bswap_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Bswap { dst, src, .. }
            if x86_state_backed_arch_gpr(dst) || x86_state_backed_arch_gpr(src)
    )
}

pub(crate) fn x86_state_backed_gpr_bswap_valid(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Bswap {
            dst: VReg::Arch(ArchReg::X86(dst)),
            src: VReg::Arch(ArchReg::X86(src)),
            width: OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
        } if x86_state_backed_gpr_bswap_candidate(op)
            && op.x86_hint.is_none()
            && dst.gpr_index().is_some()
            && src.gpr_index().is_some()
    )
}

pub(crate) fn x86_state_backed_gpr_xchg_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Xchg { reg1, reg2, .. }
            if x86_state_backed_arch_gpr(reg1) || x86_state_backed_arch_gpr(reg2)
    )
}

pub(crate) fn x86_state_backed_gpr_xchg_valid(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Xchg {
            reg1: VReg::Arch(ArchReg::X86(reg1)),
            reg2: VReg::Arch(ArchReg::X86(reg2)),
            width: OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
        } if x86_state_backed_gpr_xchg_candidate(op)
            && op.x86_hint.is_none()
            && reg1.gpr_index().is_some()
            && reg2.gpr_index().is_some()
    )
}

/// An `X86Lea` whose destination or whose effective-address operands name a
/// state-backed GPR (guest RSP/RBP, or an APX EGPR). Under the native identity
/// register map those values live in the `GuestRegs` file rather than in the
/// host register of the same name, so the ordinary LEA lowering would compute
/// against the host frame pointer / host stack pointer.
pub(crate) fn x86_state_backed_gpr_lea_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::X86Lea { dst, addr, .. }
            if x86_state_backed_arch_gpr(dst)
                || addr.regs().iter().any(x86_state_backed_arch_gpr)
    )
}

/// The exact `X86Lea` shapes the state-backed lowering reconstructs from the
/// `GuestRegs` snapshot. LEA never accesses memory and never updates flags, so
/// only forms whose effective address is a pure GPR expression are admitted:
/// segment-relative, RIP-relative, absolute, `GpRel`, and explicit addr32
/// addresses are excluded and fail closed.
pub(crate) fn x86_state_backed_gpr_lea_valid(op: &SmirOp) -> bool {
    let OpKind::X86Lea { dst, addr, width } = &op.kind else {
        return false;
    };
    if !x86_state_backed_gpr_lea_candidate(op)
        || op.x86_hint.is_some()
        || !matches!(width, OpWidth::W16 | OpWidth::W32 | OpWidth::W64)
    {
        return false;
    }
    let gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());
    if !gpr(dst) {
        return false;
    }
    let inner = match addr {
        Address::X86Addr16(inner) => inner.as_ref(),
        other => other,
    };
    match inner {
        Address::Direct(base) => gpr(base),
        Address::BaseOffset { base, offset, .. } => gpr(base) && i32::try_from(*offset).is_ok(),
        Address::BaseIndexScale {
            base, index, scale, ..
        } => {
            base.as_ref().is_none_or(|base| gpr(base))
                && gpr(index)
                && matches!(scale, 1 | 2 | 4 | 8)
        }
        _ => false,
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ShiftRegOp {
    Rol,
    Ror,
    Rcl,
    Rcr,
    Shl,
    Shr,
    Sar,
}

impl ShiftRegOp {
    fn digit(self) -> u8 {
        match self {
            ShiftRegOp::Rol => 0,
            ShiftRegOp::Ror => 1,
            ShiftRegOp::Rcl => 2,
            ShiftRegOp::Rcr => 3,
            ShiftRegOp::Shl => 4,
            ShiftRegOp::Shr => 5,
            ShiftRegOp::Sar => 7,
        }
    }

    fn name(self) -> &'static str {
        match self {
            ShiftRegOp::Rol => "Rol",
            ShiftRegOp::Ror => "Ror",
            ShiftRegOp::Rcl => "Rcl",
            ShiftRegOp::Rcr => "Rcr",
            ShiftRegOp::Shl => "Shl",
            ShiftRegOp::Shr => "Shr",
            ShiftRegOp::Sar => "Sar",
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum VecEncodingKind {
    Vex,
    Evex,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct VecEncoding {
    kind: VecEncodingKind,
    map: X86VecMap,
    pp: X86SsePrefix,
    opcode: u8,
    width: VecWidth,
    w: bool,
}

// ============================================================================
// x86_64 Lowerer
// ============================================================================

/// x86_64 code generator
pub struct X86_64Lowerer {
    /// Code buffer
    code: CodeBuffer,

    /// Register allocator
    regalloc: RegAlloc,

    /// Block offsets in generated code
    block_offsets: HashMap<BlockId, usize>,

    /// Relocations to apply
    relocations: Vec<Relocation>,

    /// Pending jumps to fix up (source offset, target block, reloc kind)
    pending_jumps: Vec<(usize, BlockId, RelocKind)>,

    /// Guest base address used for PC-relative fixups
    guest_base: GuestAddr,

    /// Guest PC for blocks
    block_guest_pcs: HashMap<BlockId, GuestAddr>,

    /// Exact x86 source-instruction provenance copied from the function being
    /// lowered. Only byte-level validated replay families may consume it.
    x86_instruction_bytes: HashMap<(BlockId, GuestAddr), X86InstructionBytes>,

    /// Native-exit blocks (JIT general-exit ABI): block-id ⇒ resume guest PC.
    /// A block in this map is lowered as an EXIT STUB that records `exit_pc`
    /// (via the state pointer saved in the block frame) and returns to the trampoline, instead
    /// of lowering its ops/terminator. Lets the JIT run a hot loop natively and
    /// hand control back to the interpreter at the loop-exit address. Set via
    /// [`X86_64Lowerer::set_native_exits`] before `lower_function`.
    native_exits: std::collections::HashMap<BlockId, u64>,
    /// Emit one count update after each validated guest instruction block.
    x86_instruction_retirement: bool,
    local_retirement: Option<(i32, i32)>,
    next_layout_block: Option<BlockId>,
    /// Value of `unpublished_retirement` at the start of each block.
    pending_counts: std::collections::HashMap<BlockId, i32>,
    /// Completed instructions that the state does not count yet. An exit adds
    /// them.
    unpublished_retirement: i32,
    /// Guest PC behind the instruction whose block is being lowered.
    instruction_end: Option<u64>,
    /// A helper that needs the exact count was called with instructions pending.
    retirement_hidden_from_helper: bool,
    // (conditional jump displacement, source, target, completed instructions)
    retirement_edge_stubs: Vec<(usize, BlockId, BlockId, i32)>,
    /// Lowering a 32-bit compatibility / protected mode region (`CS.L=0, CS.D=1`).
    x86_mode32: bool,
    /// Lowering a 16-bit real / protected mode region (`CS.L=0, !CR0.PE || !CS.D`).
    x86_mode16: bool,
    /// Lowering with a 16-bit stack address width (`!CS.L && !SS.DB`).
    x86_stack16: bool,
    /// Lowering with explicit non-flat segment bases (`CS`/`DS`/`ES`/`SS`).
    x86_segmented: bool,

    /// Native-exit branch edges (source block, target block) => resume guest PC.
    /// Unlike `native_exits`, these do not replace the target block. They only
    /// turn the selected terminator edge into an exit stub, so another path can
    /// still enter and execute the same target block normally.
    native_exit_edges: std::collections::HashMap<(BlockId, BlockId), u64>,
    /// When set, edges in `native_exit_edges` check `GuestRegs::loop_budget`
    /// and branch natively while `loop_budget > 1` (decrementing in place),
    /// exiting only when the budget reaches `<= 1`.
    budgeted_native_exit_edges: bool,

    /// Folded condition for the current block's `CondBranch` terminator.
    /// Set by `lower_block` when the block's last op is a `TestCondition`
    /// feeding the terminator's `cond` vreg: the SETcc-into-a-vreg + `test`
    /// round-trip is elided and the terminator emits `Jcc<cond>` directly off
    /// the live guest flags (the body's last flag-setting op). This avoids
    /// materializing the condition into a host register — which, under the 1:1
    /// identity reg map where every GPR is guest-live, would clobber guest
    /// state (no free scratch). Also faster: one `jcc` instead of setcc+test+jnz.
    pending_cond: Option<Condition>,

    /// Whether to adjust PC-relative displacements for code layout
    pcrel_adjust: bool,

    /// Emit guarded instruction-fault exits that restart the current guest PC
    /// in the interpreter. These exits require the native JIT trampoline's
    /// GuestRegs frame and must remain disabled for standalone lowerer users.
    jit_fault_deopt_guards: bool,

    /// Materialize `LEA` with an explicit guest PC base as its absolute guest
    /// address instead of a native RIP-relative relocation. Native JIT code is
    /// allocated independently of guest virtual addresses, while x86 `LEA`
    /// observes only the numeric effective address and performs no memory access.
    guest_pcrel_lea_immediates: bool,

    /// When set, `Load`/`Store` ops are lowered as calls back into the guest
    /// MMU (via the function pointers in `GuestRegs.load_fn`/`store_fn`) with a
    /// full guest-register spill/reload and a per-op fault-bail stub, instead of
    /// the direct-host-pointer accesses (which assume a flat host-mapped guest
    /// address space). Enables JIT of memory-touching hot regions under paging.
    mem_helpers: bool,

    /// Preserve the complete architectural ZMM/K file around MMU helper calls.
    /// Required when a region mixes admitted vector operations with scalar
    /// guest-memory loads/stores because the platform ABI makes vector/opmask
    /// registers caller-saved.
    preserve_vector_mem_helpers: bool,

    /// Synchronize the complete architectural ZMM/K file through `GuestRegs`
    /// around interpreter callouts. Unlike MMU helpers, the callee may
    /// semantically modify vector state, so the post-call reload consumes the
    /// helper-updated state rather than merely restoring the pre-call snapshot.
    preserve_vector_call_helpers: bool,

    /// Preserve the complete architectural ZMM/K file around system helpers
    /// such as the deterministic guest CPUID evaluator. These helpers do not
    /// modify vector state, but the platform ABI permits them to clobber the
    /// host registers carrying it.
    preserve_vector_system_helpers: bool,

    /// Preserve only YMM0-YMM15 around helper calls for an AVX-YMM16-safe
    /// region. Upper ZMM halves and K0-K7 remain authoritative in `GuestRegs`.
    avx_ymm16_vector_state: bool,

    /// Preserve only XMM0-XMM15 around helper calls using baseline SSE2
    /// `MOVDQU` for a legacy-SSE-only region (zero VEX/EVEX instructions).
    /// Upper YMM/ZMM lanes and K0-K7 remain authoritative in `GuestRegs`.
    sse_xmm16_vector_state: bool,

    /// Whether physical host vector registers also carry architectural state.
    /// State-backed vector operations synchronize their inputs and outputs at
    /// each boundary while this is set.
    native_vector_state_active: bool,

    /// Spill MM0-MM7 and execute host-only EMMS before every Rust helper call,
    /// then reload the complete MMX file from `GuestRegs` after the call. This
    /// is required because MMX aliases the host x87 register/tag file.
    preserve_mmx_helpers: bool,

    /// Use KMOVW instead of KMOVQ at vector helper boundaries. This is enabled
    /// only for admitted AVX512ER regions whose masks contain at most 16
    /// observable bits; partial stores preserve upper architectural K bits.
    narrow_vector_opmask_helpers: bool,

    /// Lower `OpKind::X86Opmask` and EVEX VSIB mask/vector operations via
    /// baseline GPR instructions on `GuestRegs.k[]`/`GuestRegs.zmm[]` instead
    /// of emitting AVX-512 `K*`/`VMOVDQU64` instructions. Enabled on non-AVX-512
    /// hosts under the `SseXmm16` and `AvxYmm16` vector-state bridges.
    software_opmask_state: bool,

    /// When set, a `Terminator::Call` lowers to a runtime call-out (the
    /// `GuestRegs.call_fn` helper) that runs the callee in the interpreter and
    /// resumes native execution at the call's continuation block, instead of
    /// being treated as a region-ending native exit. State-backed memory target
    /// forms first read the 8-byte target through the MMU helper. The
    /// lift-through-calls path.
    call_helpers: bool,

    /// End the region at each `Terminator::Call` that `call_helpers` admits,
    /// see [`Self::set_chained_calls`].
    chained_calls: bool,

    /// Guest PC and code offset of every entry behind a CALL.
    continuation_entries: Vec<(GuestAddr, usize)>,

    /// Leave the region through the word that the entry trampoline provides for
    /// this purpose, see [`Self::set_native_chaining`].
    native_chaining: bool,

    /// Vector registers that the region loads and stores itself, see
    /// [`Self::set_vector_frame`].
    vector_frame: Option<X86VectorFrame>,

    /// Instructions that execute on the host address of their operand.
    host_operands: jit::HostOperands,

    /// Where the status flags of the guest are between two accesses.
    parked_flags: jit::ParkedFlags,

    /// Exits of `native_exits` that resume at the instruction that branches to
    /// them. The run loop has to execute it.
    refusal_exits: std::collections::HashSet<BlockId>,

    /// Code offsets of the disp32 field in each epilogue's `lea rsp, [rsp+frame]`
    /// frame-teardown placeholder. The frame size is not final until every block
    /// is lowered, so each epilogue emits a forced-disp32 LEA and is backpatched
    /// with the final frame size after lowering. Using the frame size (not the
    /// guest-clobberable RBP) keeps the host return path off guest control.
    epilogue_stack_patches: Vec<usize>,

    /// Target block phi nodes keyed by block ID for edge-copy lowering.
    block_phis: HashMap<BlockId, Vec<rax_smir::ir::PhiNode>>,

    /// Physical registers locked during the current operation so subsequent
    /// operand reloads do not evict an operand already loaded for the same op.
    op_locked_regs: Vec<PhysReg>,

    /// Scratch registers allocated during the current operation to be freed
    /// once the operation (and any destination spill stores) finish.
    op_temp_regs: Vec<PhysReg>,

    /// Stack slots already materialized into a scratch register during the
    /// current operation, avoiding duplicate reloads when an op aliases a
    /// spilled virtual across multiple operands.
    op_slot_regs: Vec<(i32, PhysReg)>,

    /// Spilled destination writebacks `(phys_reg, rbp_slot)` flushed via
    /// flag-preserving `mov [rbp + slot], phys_reg` after the current op.
    pending_dst_spills: Vec<(PhysReg, i32)>,

    /// Available host scalar ISA extensions (`BMI1`, `BMI2`, `LZCNT`, `POPCNT`,
    /// `ADX`, `SSE4.2`, `RDRAND`, `RDSEED`). Defaults to [`X86HostScalarCaps::all()`]
    /// for standalone lowering; `X86_64Vcpu` sets [`X86HostScalarCaps::detect_host()`].
    host_scalar_caps: X86HostScalarCaps,

    /// Available host AVX-512 / AVX10 vector extensions. Defaults to
    /// [`avx10::X86HostVectorCaps::all()`] so standalone encoding tests keep
    /// emitting canonical EVEX bytes.
    host_vector_caps: avx10::X86HostVectorCaps,

    /// When enabled, register-only AVX-512 / AVX10 / VNNI ops absent from
    /// `host_vector_caps` lower through the canonical software bridge.
    avx10_sw_bridge_enabled: bool,

    /// Single-instruction retirement blocks lowered via
    /// `GuestRegs.insn_fallback_fn(state, guest_pc, expected_next_pc, alt_next_pc, has_alt)`.
    fallback_blocks: HashMap<BlockId, X86FallbackBlock>,

    /// True while inside `lower_function`, enabling out-of-line cold slow paths
    /// for inline fast-TLB memory ops so hot blocks stay compact in host L1i.
    in_lower_function: bool,

    /// Uses of the code that a region contains once. `None` outside
    /// `lower_function`, where every place contains the code itself.
    shared_code: Option<jit::SharedCodeUses>,

    /// Use the compact forms in blocks outside of loops.
    compact_code: bool,

    /// The current block uses the compact forms.
    compact_block: bool,

    /// Contain shared code at every use, for tests that read one path.
    #[cfg(test)]
    inline_shared_code: bool,

    /// Deferred cold helper-backed slow paths emitted at the tail of `lower_function`.
    deferred_mem_slow_paths: Vec<jit::DeferredMemSlowPath>,

    /// Cold slow paths of the inline vector memory accesses.
    deferred_vector_mem_slow_paths: Vec<jit::DeferredVectorMemSlowPath>,

    /// Cold slow paths of the vector instructions with a memory operand.
    deferred_operand_slow_paths: Vec<jit::DeferredOperandSlowPath>,

    /// Helper calls of the string instructions with an inline form.
    deferred_strings: Vec<jit::DeferredString>,

    /// Helper calls of the x87 instructions with a form for the host FPU.
    deferred_x87: Vec<jit::DeferredX87>,

    /// Blocks lowered through a stack frame by the `staged` module.
    staged_blocks: std::collections::HashSet<BlockId>,

    /// Cold slow paths of the staged blocks' memory accesses.
    deferred_staged_accesses: Vec<staged::DeferredStagedAccess>,

    /// Blocks with an EVEX instruction lowered by the `split` module.
    split_blocks: std::collections::HashSet<BlockId>,

    /// Constants of the split blocks, emitted behind the code.
    split_constants: Vec<split::PoolConstant>,

    /// Host helper calls emitted so far. Cold memory slow paths are emitted
    /// after the blocks and therefore do not count toward any block.
    helper_call_count: usize,

    /// Blocks whose hot path calls a runtime helper.
    helper_blocks: std::collections::HashSet<BlockId>,

    /// Block whose operations the last `lower_function` call refused.
    refused_block: Option<BlockId>,
}

impl Default for X86_64Lowerer {
    fn default() -> Self {
        Self::new()
    }
}

impl SmirLowerer for X86_64Lowerer {
    fn target_arch(&self) -> &'static str {
        "x86_64"
    }

    fn lower_function(&mut self, func: &SmirFunction) -> Result<LowerResult, LowerError> {
        self.lower_function_with_analysis(func, X86BlockAnalyses::default())
    }

    fn code_buffer(&self) -> &CodeBuffer {
        &self.code
    }

    fn finalize(&mut self) -> Result<Vec<u8>, LowerError> {
        Ok(self.code.data().to_vec())
    }
}

impl X86_64Lowerer {
    /// Blocks of the last lowered function whose hot path calls a runtime
    /// helper instead of running entirely in emitted host code.
    pub fn helper_blocks(&self) -> &std::collections::HashSet<BlockId> {
        &self.helper_blocks
    }

    /// Block that stopped the last failed lowering. `None` when the failure
    /// concerns the whole function.
    pub fn refused_block(&self) -> Option<BlockId> {
        self.refused_block
    }

    /// Allocate the frame of the region. A displacement of fixed width takes the
    /// final size without a move of the code behind it. Returns its position.
    fn emit_region_prologue(&mut self) -> usize {
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(PhysReg::Rbp);
        emitter.emit_mov_rr(PhysReg::Rbp, PhysReg::Rsp, OpWidth::W64);
        emitter.emit_lea_disp(PhysReg::Rsp, PhysReg::Rsp, 0, DispSize::Disp32);
        let frame_size = self.code.position() - 4;
        self.emit_region_registers(false);
        self.initialize_frame_retirement();
        frame_size
    }

    /// Reuse block facts produced by the native gate for this exact graph.
    pub fn lower_function_with_analysis(
        &mut self,
        func: &SmirFunction,
        mut analyses: X86BlockAnalyses,
    ) -> Result<LowerResult, LowerError> {
        rax_smir::ir::validate_x86_retirement(func, &self.native_exits)
            .map_err(|error| LowerError::UnsupportedOp { op: error.into() })?;
        self.x86_instruction_retirement = func.attrs.x86_instruction_retirement;
        self.x86_mode32 = func.attrs.x86_mode32;
        self.x86_mode16 = func.attrs.x86_mode16;
        self.x86_stack16 = func.attrs.x86_stack16;
        self.x86_segmented = func.attrs.x86_segmented;
        // Reset state
        self.code.clear();
        self.refused_block = None;
        #[cfg(feature = "smir-jit")]
        if self.mem_helpers && !crate::admission::x86_jit_vsib_function_virtuals_closed(func) {
            return Err(LowerError::InvalidOperand {
                op: "EVEX VSIB memory".to_string(),
                operand: "an elided VSIB virtual escapes through a phi, terminator, or another instruction/block".to_string(),
            });
        }
        #[cfg(feature = "smir-jit")]
        if self.mem_helpers && !crate::admission::x86_jit_scalar_alu_function_virtuals_closed(func)
        {
            return Err(LowerError::InvalidOperand {
                op: "scalar ALU memory".to_string(),
                operand: "an elided scalar virtual escapes through a phi, terminator, or another instruction/block".to_string(),
            });
        }
        self.regalloc.reset();
        self.x86_instruction_bytes = func.x86_instruction_bytes.clone();
        self.local_retirement = self.can_keep_retirement_in_frame(func).then(|| {
            let slots = [(); 2].map(|()| self.regalloc.alloc_stack_slot());
            (slots[0], slots[1])
        });
        self.regalloc.reserve_locals(&func.locals)?;
        if self.fallback_blocks.is_empty()
            && self.staged_blocks.is_empty()
            && self.split_blocks.is_empty()
        {
            self.regalloc.prepare_function(func, &self.native_exits)?;
        } else {
            // Callouts, staged and split blocks do not use the register
            // allocator.
            let mut regalloc_exits = self.native_exits.clone();
            for block in &func.blocks {
                if self.fallback_blocks.contains_key(&block.id)
                    || self.staged_blocks.contains(&block.id)
                    || self.split_blocks.contains(&block.id)
                {
                    regalloc_exits.entry(block.id).or_insert(block.guest_pc);
                }
            }
            self.regalloc.prepare_function(func, &regalloc_exits)?;
        }
        self.find_host_accesses(func);
        self.block_offsets.clear();
        self.relocations.clear();
        self.pending_jumps.clear();
        self.guest_base = func.guest_range.0;
        self.pending_cond = None;
        self.epilogue_stack_patches.clear();
        self.op_locked_regs.clear();
        self.op_temp_regs.clear();
        self.op_slot_regs.clear();
        self.pending_dst_spills.clear();
        self.block_phis = func
            .blocks
            .iter()
            .filter(|block| !self.native_exits.contains_key(&block.id) && !block.phis.is_empty())
            .map(|block| (block.id, block.phis.clone()))
            .collect();
        self.block_guest_pcs = func
            .blocks
            .iter()
            .map(|block| (block.id, block.guest_pc))
            .collect();
        self.refusal_exits = Self::find_refusal_exits(func, &self.native_exits);
        let entry_offset = self.code.position();
        let mut frame_allocations = vec![self.emit_region_prologue()];

        // Lower entry block first, then remaining blocks, collecting cold
        // fast-TLB slow paths out-of-line to keep hot blocks compact in L1i.
        self.deferred_mem_slow_paths.clear();
        self.deferred_vector_mem_slow_paths.clear();
        self.deferred_operand_slow_paths.clear();
        self.deferred_strings.clear();
        self.deferred_x87.clear();
        self.deferred_staged_accesses.clear();
        self.split_constants.clear();
        self.in_lower_function = true;
        self.begin_shared_code();
        let body_res = self.lower_blocks_in_layout(func, &mut analyses);
        self.in_lower_function = false;

        // Emit deferred cold helper slow paths before jump/epilogue fixups.
        let body_res = body_res
            .and_then(|()| self.emit_deferred_mem_slow_paths())
            .and_then(|()| self.emit_deferred_vector_mem_slow_paths())
            .and_then(|()| self.emit_deferred_operand_slow_paths())
            .and_then(|()| self.emit_deferred_strings())
            .and_then(|()| self.emit_deferred_x87())
            .and_then(|()| self.emit_deferred_staged_accesses());
        if body_res.is_err() {
            self.shared_code = None;
        }
        body_res?;
        self.emit_shared_code()?;
        self.emit_split_constants()?;
        frame_allocations.extend(self.emit_continuation_entries(func)?);

        // Fix up all jumps
        self.fixup_jumps()?;

        // LEA preserves guest flags across both frame allocation and teardown.
        {
            let frame = self.regalloc.frame_size();
            let frame_limit = (i32::MAX as usize) - 4096;
            if frame > frame_limit {
                return Err(LowerError::StackOverflow {
                    required: frame,
                    limit: frame_limit,
                });
            }
            let frame = frame as i32;
            for patch_at in frame_allocations {
                self.code.patch_i32(patch_at, -frame);
            }
            for &patch_at in &self.epilogue_stack_patches {
                self.code.patch_i32(patch_at, frame);
            }
        }

        let code_size = self.code.len();

        Ok(LowerResult {
            code_size,
            entry_offset,
            block_offsets: self.block_offsets.clone(),
            relocations: self.relocations.clone(),
            stack_size: self.regalloc.frame_size(),
        })
    }
}

// ============================================================================
// Tests
// ============================================================================
