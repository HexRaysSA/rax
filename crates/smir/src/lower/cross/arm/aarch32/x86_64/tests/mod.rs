//! Unit tests for [`Aarch32X86_64Lowerer`].

use crate::ir::ops::OpKind;
use crate::ir::types::{
    Address, ArchReg, ArmReg, FunctionId, MemWidth, OpWidth, SignExtend, SrcOperand, VReg,
    VirtualId,
};
use crate::ir::{FunctionBuilder, Terminator};
use crate::lower::SmirLowerer;

use super::Aarch32X86_64Lowerer;

#[cfg(all(feature = "jit", target_arch = "x86_64"))]
mod native_execution;

fn a32_reg(idx: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::X(idx)))
}

#[test]
fn rejects_r15_locals_and_phis_fail_closed() {
    let mut b = FunctionBuilder::new(FunctionId(1), 0x1000);
    b.push_op(
        0x1000,
        OpKind::Mov {
            dst: a32_reg(15),
            src: SrcOperand::Imm(0),
            width: OpWidth::W32,
        },
    );
    b.set_terminator(Terminator::Return { values: Vec::new() });
    let func = b.finish();
    let mut lowerer = Aarch32X86_64Lowerer::new();
    assert!(lowerer.lower_function(&func).is_err());

    let mut b_phi = FunctionBuilder::new(FunctionId(2), 0x1000);
    b_phi.set_terminator(Terminator::Return { values: Vec::new() });
    let mut f_phi = b_phi.finish();
    f_phi.blocks[0].phis.push(crate::ir::PhiNode {
        dst: VReg::Virtual(VirtualId(0)),
        sources: Vec::new(),
    });
    assert!(lowerer.lower_function(&f_phi).is_err());

    let mut b_loc = FunctionBuilder::new(FunctionId(3), 0x1000);
    b_loc.set_terminator(Terminator::Return { values: Vec::new() });
    let mut f_loc = b_loc.finish();
    f_loc.locals.push(crate::ir::LocalSlot {
        id: crate::ir::types::LocalId(0),
        size: 4,
        align: 4,
    });
    assert!(lowerer.lower_function(&f_loc).is_err());
}

#[test]
fn rejects_memory_without_helpers_and_aliasing_load_pair() {
    let mut b = FunctionBuilder::new(FunctionId(10), 0x2000);
    b.push_op(
        0x2000,
        OpKind::Load {
            dst: a32_reg(0),
            addr: Address::Direct(a32_reg(1)),
            width: MemWidth::B4,
            sign: SignExtend::Zero,
        },
    );
    b.set_terminator(Terminator::Return { values: Vec::new() });
    let func = b.finish();
    let mut lowerer = Aarch32X86_64Lowerer::new();
    assert!(lowerer.lower_function(&func).is_err());

    let mut b_pair = FunctionBuilder::new(FunctionId(11), 0x2000);
    b_pair.push_op(
        0x2000,
        OpKind::LoadPair {
            dst1: a32_reg(0),
            dst2: a32_reg(0),
            addr: Address::Direct(a32_reg(1)),
            width: MemWidth::B4,
        },
    );
    b_pair.set_terminator(Terminator::Return { values: Vec::new() });
    let f_pair = b_pair.finish();
    lowerer.set_mem_helpers(true);
    assert!(lowerer.lower_function(&f_pair).is_err());
}
