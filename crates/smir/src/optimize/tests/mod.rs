//! Optimization and register liveness invariants.

#[cfg(all(
    feature = "jit",
    feature = "guest-arm",
    feature = "guest-riscv",
    feature = "guest-x86_64"
))]
mod admission;
mod bit_test;
mod carry_flags;
mod conditional_liveness;
mod constant;
mod dead_code;
mod flags;
#[cfg(feature = "guest-arm")]
mod fp_status;
mod function;
mod loads_and_merging;
mod memory_exits;
#[cfg(all(
    feature = "guest-arm",
    feature = "guest-riscv",
    feature = "guest-x86_64"
))]
mod pairs;
#[cfg(all(
    feature = "guest-arm",
    feature = "guest-riscv",
    feature = "guest-x86_64"
))]
mod regions;
mod register_reads;
mod saturating_convert;
mod scalar_fp_convert;
mod scalar_fp_to_int;
mod scalar_int_to_fp;
#[cfg(all(
    feature = "guest-arm",
    feature = "guest-riscv",
    feature = "guest-x86_64"
))]
mod side_exits;
mod strength;
mod value_numbering;
mod vector;
#[cfg(feature = "guest-x86_64")]
mod x86_64;
mod x86_fma;
mod xop;

use std::collections::HashSet;

use super::liveness::{op_fully_defines, op_out_width};
use super::*;
use crate::hash::FastHashSet;
use crate::ir::flags::{FlagSet, FlagUpdate};
use crate::ir::ops::{
    ArmDpRegShiftKind, X86AdxKind, X86BlsKind, X86CountKind, X86RepMode, X86StringKind,
};
use crate::ir::types::{
    Address, ArmReg, Avx10FP16Op, BlockId, Condition, FpRoundMode, FunctionId, HexagonReg,
    MemWidth, OpId, RiscVReg, SignExtend, VLaneOp, VecCmpCond, VecElementType, VecWidth, X86AesOp,
    X86NarrowMode,
};
use crate::ir::{CallTarget, FunctionBuilder, SmirFunction, Terminator};

fn make_op(id: u16, kind: OpKind) -> SmirOp {
    SmirOp::new(OpId(id), 0x1000, kind)
}

/// The operations of one guest instruction after the pass that simplifies
/// scalar operations.
fn simplified(kinds: Vec<OpKind>) -> Vec<OpKind> {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    for kind in kinds {
        builder.push_op(0x1000, kind);
    }
    builder.set_terminator(Terminator::Return { values: vec![] });
    let mut function = builder.finish();
    simplify_scalars(&mut function);
    let block = function.blocks.swap_remove(0);
    block.ops.into_iter().map(|op| op.kind).collect()
}

fn string_compare(rep: X86RepMode) -> OpKind {
    OpKind::X86String {
        kind: X86StringKind::Cmps,
        rep,
        accumulator: VReg::virt(0),
        src_index: VReg::virt(1),
        dst_index: VReg::virt(2),
        count: VReg::virt(3),
        src_segment: None,
        width: MemWidth::B1,
        address_width: OpWidth::W64,
    }
}
