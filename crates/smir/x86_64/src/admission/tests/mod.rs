//! Native admission, replay and interpreter comparison tests.

use super::*;

mod arm;
mod evex;
mod flags;
mod gate;
mod legacy;
mod memory;
mod scalar;
mod system;
mod vector;
mod vector_memory;
mod vex;
mod x86_64_to_aarch64;

use rax_smir::ir::flags::{FlagSet, FlagUpdate};
use rax_smir::ir::ops::{
    OpKind, X86AdxKind, X86BlsKind, X86CacheControlKind, X86CountKind, X86OpHint, X86SsePrefix,
    X86ThreeDNowKind, X86VecMap, X86X87ControlKind,
};
use rax_smir::ir::types::{
    Address, ArchReg, ArmReg, BlockId, Condition, DispSize, FenceKind, FpPrecision, FpRoundMode,
    FunctionId, MemWidth, OpWidth, ShiftOp, SignExtend, SrcOperand, VLaneOp, VReg, VecCmpCond,
    VecElementType, VecUnaryOp, VecWidth, VirtualId, X86AesOp, X86Reg,
};
use rax_smir::ir::{FunctionBuilder, PhiNode, Terminator};

fn x86(reg: X86Reg) -> VReg {
    VReg::Arch(ArchReg::X86(reg))
}

fn arm_x(n: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::X(n)))
}

fn x86_gate(op: OpKind) -> bool {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
    b.push_op(0x1000, op);
    b.set_terminator(Terminator::Return { values: vec![] });
    is_native_clobber_safe(&b.finish())
}

fn aarch64_gate(ops: Vec<OpKind>, allow_mem: bool) -> bool {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
    for (i, op) in ops.into_iter().enumerate() {
        b.push_op(0x1000 + i as u64 * 4, op);
    }
    b.set_terminator(Terminator::Return { values: vec![] });
    is_aarch64_native_clobber_safe_excluding(
        &b.finish(),
        &std::collections::HashMap::new(),
        allow_mem,
    )
}

fn aarch32_gate_with_mem(ops: Vec<OpKind>, allow_mem: bool) -> bool {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
    for (i, op) in ops.into_iter().enumerate() {
        b.push_op(0x1000 + i as u64 * 4, op);
    }
    b.set_terminator(Terminator::Return { values: vec![] });
    is_aarch32_aarch64_native_clobber_safe_excluding_with_mem(
        &b.finish(),
        &std::collections::HashMap::new(),
        allow_mem,
    )
}

fn x86_aarch64_gate(ops: Vec<OpKind>) -> bool {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
    for (i, op) in ops.into_iter().enumerate() {
        b.push_op(0x1000 + i as u64, op);
    }
    b.set_terminator(Terminator::Return { values: vec![] });
    is_x86_aarch64_native_clobber_safe_excluding(&b.finish(), &std::collections::HashMap::new())
}
