//! Register encodings and operands for CPU-backed lowering tests.

pub(super) use crate::smir::ir::flags::{FlagSet, FlagUpdate};
pub(super) use crate::smir::ir::ops::{
    ArmDpRegShiftKind, OpKind, SmirOp, X86AdxKind, X86BlsKind, X86CountKind, X86TbmKind,
};
pub(super) use crate::smir::ir::types::{
    Address, ArchReg, ArmReg, AtomicOp, Avx10FP16Op, BlockId, Condition, ExtendOp, FenceKind,
    FpPrecision, FpRoundMode, MemWidth, MemoryOrder, OpWidth, ShiftOp, SignExtend, SrcOperand,
    VLaneOp, VReg, VecElementType, VecPermuteKind, VecReduceOp, VecUnaryOp, VecWidth,
};
pub(super) use crate::smir::ir::{CallTarget, SmirBlock, SmirFunction, Terminator, TrapKind};
pub(super) use crate::smir::lower::{LowerError, SmirLowerer};
pub(super) use std::collections::HashMap;

use rax_smir::abi::aarch64::Aarch64GuestRegs;

/// Reference actions for comparing bit updates with direct CPU execution.
#[derive(Clone, Copy)]
pub(super) enum BitTestAction {
    Test,
    Set,
    Reset,
    Toggle,
}

pub(super) const NZCV_N: i64 = 1_i64 << 31;
pub(super) const NZCV_Z: i64 = 1_i64 << 30;
pub(super) const NZCV_C: i64 = 1_i64 << 29;
pub(super) const NZCV_V: i64 = 1_i64 << 28;
pub(super) const NZCV_MASK: i64 = NZCV_N | NZCV_Z | NZCV_C | NZCV_V;
pub(super) const SYSREG_NZCV: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (2 << 3);
pub(super) const SYSREG_FPCR: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (4 << 3);
pub(super) const SYSREG_FPSR: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (4 << 3) | 1;
pub(super) const A64_STATE_REG: u8 = 28;
pub(super) const A64_GUEST_PC_OFFSET: u32 = Aarch64GuestRegs::PC_OFFSET as u32;
pub(super) const A64_GUEST_EXIT_FLAGS_OFFSET: u32 = Aarch64GuestRegs::EXIT_FLAGS_OFFSET as u32;
pub(super) const A64_GUEST_X86_APX_ENABLED_OFFSET: u32 =
    Aarch64GuestRegs::X86_APX_ENABLED_OFFSET as u32;
pub(super) const A64_GUEST_X86_TBM_ENABLED_OFFSET: u32 =
    Aarch64GuestRegs::X86_TBM_ENABLED_OFFSET as u32;
pub(super) const A64_GUEST_X86_TBM_MODE_VALID_OFFSET: u32 =
    Aarch64GuestRegs::X86_TBM_MODE_VALID_OFFSET as u32;
pub(super) const A64_EXIT_VALID: i64 = 1 << 0;
pub(super) const A64_EXIT_AARCH32_T: i64 = 1 << 1;
pub(super) const A64_EXIT_AARCH32_T_VALID: i64 = 1 << 2;
