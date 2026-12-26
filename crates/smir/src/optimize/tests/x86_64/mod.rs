//! Optimization of IR that the x86-64 lifter produces.

use crate::ir::flags::{FlagSet, FlagUpdate};
use crate::ir::ops::{
    OpKind, SmirOp, X86CacheControlKind, X86OpHint, X86SsePrefix, X86X87ControlKind, X86X87DataKind,
};
use crate::ir::types::{
    Address, ArchReg, Avx10FP16Op, BlockId, Condition, FpRoundMode, FunctionId, MemWidth, OpId,
    OpWidth, ShiftOp, SignExtend, SrcOperand, VLaneOp, VReg, VecCmpCond, VecElementType, VecWidth,
    X86AesOp, X86Reg,
};
use crate::ir::{CallTarget, FunctionBuilder, SmirBlock, SmirFunction, Terminator};
use crate::optimize::*;

mod flags;
mod fp_binary;
mod packed_integer_pack_faults;
mod packed_minmax_faults;
mod replayed_registers;
mod scalar_merge;
mod x87_control;
mod x87_transcendental;
