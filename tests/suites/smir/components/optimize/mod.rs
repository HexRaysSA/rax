//! Optimized IR compared by interpretation and native lowering.

use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{
    ArchReg, BlockId, Condition, FunctionId, OpWidth, SrcOperand, VReg, X86Reg,
};
use crate::smir::ir::{FunctionBuilder, SmirBlock, SmirFunction, Terminator};
use crate::smir::optimize::*;

mod conditional_liveness;
#[cfg(feature = "smir-jit")]
mod replayed_memory;
