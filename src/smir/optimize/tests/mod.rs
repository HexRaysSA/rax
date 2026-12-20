//! Cross-component checks for optimized IR produced by lifters or consumed by execution engines.

use super::*;
use crate::smir::ir::flags::{FlagSet, FlagUpdate};
use crate::smir::ir::ops::{
    OpKind, SmirOp, X86CacheControlKind, X86OpHint, X86SsePrefix, X86X87ControlKind, X86X87DataKind,
};
use crate::smir::ir::types::{
    Address, ArchReg, Avx10FP16Op, BlockId, Condition, FpRoundMode, FunctionId, MemWidth, OpId,
    OpWidth, ShiftOp, SignExtend, SrcOperand, VLaneOp, VReg, VecCmpCond, VecElementType, VecWidth,
    X86AesOp, X86Reg,
};
use crate::smir::ir::{CallTarget, FunctionBuilder, SmirBlock, SmirFunction, Terminator};

mod conditional_liveness;
mod flags;
mod fp_binary;
mod packed_integer_pack_faults;
mod packed_minmax_faults;
mod scalar_merge;
mod vector_alignment;
mod x87_control;
mod x87_transcendental;
