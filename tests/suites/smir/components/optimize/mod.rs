//! Optimized IR compared by interpretation and native lowering.

use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::{OpKind, SmirOp, X86OpHint, X86SsePrefix};
use crate::smir::ir::types::{
    Address, ArchReg, BlockId, Condition, FunctionId, MemWidth, OpId, OpWidth, SignExtend,
    SrcOperand, VReg, VecElementType, VecWidth, X86Reg,
};
use crate::smir::ir::{CallTarget, FunctionBuilder, SmirBlock, SmirFunction, Terminator};
use crate::smir::optimize::*;

mod conditional_liveness;
mod vector_alignment;
