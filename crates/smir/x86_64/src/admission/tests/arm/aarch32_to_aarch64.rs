//! AArch32 guest blocks on AArch64 hosts.

use super::*;
use rax_smir::ir::ops::ArmDpRegShiftKind;
use rax_smir::ir::types::LocalId;
use rax_smir::ir::{CallTarget, LocalSlot};

fn aarch32_gate(ops: Vec<OpKind>) -> bool {
    aarch32_gate_with_mem(ops, false)
}

fn aarch32_cond_cfg(
    test_dst: VReg,
    branch_cond: VReg,
    condition: Condition,
    op_after_test: Option<OpKind>,
) -> rax_smir::ir::SmirFunction {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    let true_target = builder.create_block(0x2000);
    let false_target = builder.create_block(0x1004);
    builder.push_op(
        0x1000,
        OpKind::TestCondition {
            dst: test_dst,
            cond: condition,
        },
    );
    if let Some(op) = op_after_test {
        builder.push_op(0x1000, op);
    }
    builder.set_terminator(Terminator::CondBranch {
        cond: branch_cond,
        true_target,
        false_target,
    });
    builder.switch_to_block(true_target);
    builder.set_terminator(Terminator::Return { values: Vec::new() });
    builder.switch_to_block(false_target);
    builder.set_terminator(Terminator::Return { values: Vec::new() });
    builder.finish()
}

fn aarch32_call_cfg(
    target: CallTarget,
    link_dst: VReg,
    link_pc: i64,
    link_width: OpWidth,
    args: Vec<VReg>,
    continuation_pc: u64,
) -> rax_smir::ir::SmirFunction {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    let continuation = builder.create_block(continuation_pc);
    builder.push_op(
        0x1000,
        OpKind::Mov {
            dst: link_dst,
            src: SrcOperand::Imm(link_pc),
            width: link_width,
        },
    );
    builder.set_terminator(Terminator::Call {
        target,
        args,
        continuation,
    });
    builder.switch_to_block(continuation);
    builder.set_terminator(Terminator::Return { values: Vec::new() });
    builder.finish()
}

fn aarch32_indirect_cfg(
    target: VReg,
    possible_targets: Vec<BlockId>,
) -> rax_smir::ir::SmirFunction {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    builder.set_terminator(Terminator::IndirectBranch {
        target,
        possible_targets,
    });
    builder.finish()
}

fn aarch32_blx_lr_cfg(
    snapshot_dst: VReg,
    snapshot_src: VReg,
    call_target: VReg,
    link_pc: i64,
    args: Vec<VReg>,
) -> rax_smir::ir::SmirFunction {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    let continuation = builder.create_block(0x1004);
    builder.push_op(
        0x1000,
        OpKind::Mov {
            dst: snapshot_dst,
            src: SrcOperand::Reg(snapshot_src),
            width: OpWidth::W32,
        },
    );
    builder.push_op(
        0x1000,
        OpKind::Mov {
            dst: arm_x(14),
            src: SrcOperand::Imm(link_pc),
            width: OpWidth::W32,
        },
    );
    builder.set_terminator(Terminator::Call {
        target: CallTarget::IndirectInterworking(call_target),
        args,
        continuation,
    });
    builder.switch_to_block(continuation);
    builder.set_terminator(Terminator::Return { values: Vec::new() });
    builder.finish()
}

#[test]
fn aarch32_aarch64_gate_accepts_closed_direct_cfg_and_exact_folded_condition() {
    let mut branch = FunctionBuilder::new(FunctionId(0), 0x1000);
    let exit = branch.create_block(0x2000);
    branch.set_terminator(Terminator::Branch { target: exit });
    branch.switch_to_block(exit);
    branch.set_terminator(Terminator::Return { values: Vec::new() });
    assert!(is_aarch32_aarch64_native_clobber_safe_excluding(
        &branch.finish(),
        &std::collections::HashMap::new(),
    ));

    let cond = VReg::Virtual(VirtualId(7));
    let function = aarch32_cond_cfg(cond, cond, Condition::Ne, None);
    assert!(is_aarch32_aarch64_native_clobber_safe_excluding(
        &function,
        &std::collections::HashMap::new(),
    ));

    let excluded = std::collections::HashMap::from([
        (function.blocks[1].id, function.blocks[1].guest_pc),
        (function.blocks[2].id, function.blocks[2].guest_pc),
    ]);
    assert!(is_aarch32_aarch64_native_clobber_safe_excluding(
        &function, &excluded,
    ));

    let mut zero_test = FunctionBuilder::new(FunctionId(0), 0x1000);
    let nonzero = zero_test.create_block(0x1002);
    let zero = zero_test.create_block(0x1006);
    zero_test.set_terminator(Terminator::CondBranch {
        cond: arm_x(7),
        true_target: nonzero,
        false_target: zero,
    });
    zero_test.switch_to_block(nonzero);
    zero_test.set_terminator(Terminator::Return { values: Vec::new() });
    zero_test.switch_to_block(zero);
    zero_test.set_terminator(Terminator::Return { values: Vec::new() });
    assert!(is_aarch32_aarch64_native_clobber_safe_excluding(
        &zero_test.finish(),
        &std::collections::HashMap::new(),
    ));

    for link_pc in [0x1004, 0x1005] {
        let call = aarch32_call_cfg(
            CallTarget::GuestAddr(0x2000),
            arm_x(14),
            link_pc,
            OpWidth::W32,
            Vec::new(),
            0x1004,
        );
        assert!(is_aarch32_aarch64_native_clobber_safe_excluding(
            &call,
            &std::collections::HashMap::new(),
        ));
    }

    for (target, link_pc) in [
        (
            CallTarget::GuestAddrInterworking {
                addr: 0x2002,
                thumb: true,
            },
            0x1004,
        ),
        (
            CallTarget::GuestAddrInterworking {
                addr: 0x2000,
                thumb: false,
            },
            0x1005,
        ),
        (CallTarget::IndirectInterworking(arm_x(0)), 0x1004),
        (CallTarget::IndirectInterworking(arm_x(13)), 0x1005),
    ] {
        assert!(is_aarch32_aarch64_native_clobber_safe_excluding(
            &aarch32_call_cfg(target, arm_x(14), link_pc, OpWidth::W32, Vec::new(), 0x1004,),
            &std::collections::HashMap::new(),
        ));
    }
    let snapshot = VReg::Virtual(VirtualId(11));
    assert!(is_aarch32_aarch64_native_clobber_safe_excluding(
        &aarch32_blx_lr_cfg(snapshot, arm_x(14), snapshot, 0x1004, Vec::new()),
        &std::collections::HashMap::new(),
    ));

    for target in [arm_x(0), arm_x(7), arm_x(14)] {
        let indirect = aarch32_indirect_cfg(target, Vec::new());
        assert!(is_aarch32_aarch64_native_clobber_safe_excluding(
            &indirect,
            &std::collections::HashMap::new(),
        ));
    }
}

#[test]
fn aarch32_aarch64_gate_rejects_malformed_or_stateful_cfg_shapes() {
    let cond = VReg::Virtual(VirtualId(7));
    let other = VReg::Virtual(VirtualId(8));
    for function in [
        aarch32_cond_cfg(other, cond, Condition::Eq, None),
        aarch32_cond_cfg(cond, arm_x(0), Condition::Eq, None),
        aarch32_cond_cfg(cond, cond, Condition::Parity, None),
        aarch32_cond_cfg(cond, cond, Condition::NoParity, None),
        aarch32_cond_cfg(cond, cond, Condition::Eq, Some(OpKind::Nop)),
    ] {
        assert!(!is_aarch32_aarch64_native_clobber_safe_excluding(
            &function,
            &std::collections::HashMap::new(),
        ));
    }

    let malformed_calls = [
        aarch32_call_cfg(
            CallTarget::GuestAddr(0x2000),
            arm_x(14),
            0x1006,
            OpWidth::W32,
            Vec::new(),
            0x1004,
        ),
        aarch32_call_cfg(
            CallTarget::GuestAddr(0x2000),
            arm_x(13),
            0x1004,
            OpWidth::W32,
            Vec::new(),
            0x1004,
        ),
        aarch32_call_cfg(
            CallTarget::GuestAddr(0x2000),
            arm_x(14),
            0x1004,
            OpWidth::W64,
            Vec::new(),
            0x1004,
        ),
        aarch32_call_cfg(
            CallTarget::GuestAddr(0x2000),
            arm_x(14),
            0x1004,
            OpWidth::W32,
            vec![arm_x(0)],
            0x1004,
        ),
        aarch32_call_cfg(
            CallTarget::GuestAddr(0x2001),
            arm_x(14),
            0x1004,
            OpWidth::W32,
            Vec::new(),
            0x1004,
        ),
        aarch32_call_cfg(
            CallTarget::GuestAddr(u64::from(u32::MAX) + 1),
            arm_x(14),
            0x1004,
            OpWidth::W32,
            Vec::new(),
            0x1004,
        ),
        aarch32_call_cfg(
            CallTarget::Direct(FunctionId(9)),
            arm_x(14),
            0x1004,
            OpWidth::W32,
            Vec::new(),
            0x1004,
        ),
    ];
    for call in malformed_calls {
        assert!(!is_aarch32_aarch64_native_clobber_safe_excluding(
            &call,
            &std::collections::HashMap::new(),
        ));
    }

    let malformed_interworking_calls = [
        aarch32_call_cfg(
            CallTarget::GuestAddrInterworking {
                addr: 0x2001,
                thumb: true,
            },
            arm_x(14),
            0x1004,
            OpWidth::W32,
            Vec::new(),
            0x1004,
        ),
        aarch32_call_cfg(
            CallTarget::GuestAddrInterworking {
                addr: 0x2002,
                thumb: false,
            },
            arm_x(14),
            0x1005,
            OpWidth::W32,
            Vec::new(),
            0x1004,
        ),
        aarch32_call_cfg(
            CallTarget::GuestAddrInterworking {
                addr: 0x2000,
                thumb: true,
            },
            arm_x(14),
            0x1005,
            OpWidth::W32,
            Vec::new(),
            0x1004,
        ),
        aarch32_call_cfg(
            CallTarget::IndirectInterworking(arm_x(14)),
            arm_x(14),
            0x1004,
            OpWidth::W32,
            Vec::new(),
            0x1004,
        ),
        aarch32_call_cfg(
            CallTarget::IndirectInterworking(arm_x(15)),
            arm_x(14),
            0x1004,
            OpWidth::W32,
            Vec::new(),
            0x1004,
        ),
    ];
    for call in malformed_interworking_calls {
        assert!(!is_aarch32_aarch64_native_clobber_safe_excluding(
            &call,
            &std::collections::HashMap::new(),
        ));
    }

    let snapshot = VReg::Virtual(VirtualId(11));
    for call in [
        aarch32_blx_lr_cfg(snapshot, arm_x(13), snapshot, 0x1004, Vec::new()),
        aarch32_blx_lr_cfg(
            snapshot,
            arm_x(14),
            VReg::Virtual(VirtualId(12)),
            0x1004,
            Vec::new(),
        ),
        aarch32_blx_lr_cfg(snapshot, arm_x(14), snapshot, 0x1006, Vec::new()),
        aarch32_blx_lr_cfg(snapshot, arm_x(14), snapshot, 0x1004, vec![arm_x(0)]),
    ] {
        assert!(!is_aarch32_aarch64_native_clobber_safe_excluding(
            &call,
            &std::collections::HashMap::new(),
        ));
    }

    for indirect in [
        aarch32_indirect_cfg(arm_x(15), Vec::new()),
        aarch32_indirect_cfg(VReg::Virtual(VirtualId(9)), Vec::new()),
        aarch32_indirect_cfg(arm_x(0), vec![BlockId(1)]),
    ] {
        assert!(!is_aarch32_aarch64_native_clobber_safe_excluding(
            &indirect,
            &std::collections::HashMap::new(),
        ));
    }

    let mut missing_test = FunctionBuilder::new(FunctionId(0), 0x1000);
    let true_target = missing_test.create_block(0x2000);
    let false_target = missing_test.create_block(0x1004);
    missing_test.set_terminator(Terminator::CondBranch {
        cond,
        true_target,
        false_target,
    });
    missing_test.switch_to_block(true_target);
    missing_test.set_terminator(Terminator::Return { values: Vec::new() });
    missing_test.switch_to_block(false_target);
    missing_test.set_terminator(Terminator::Return { values: Vec::new() });
    assert!(!is_aarch32_aarch64_native_clobber_safe_excluding(
        &missing_test.finish(),
        &std::collections::HashMap::new(),
    ));

    let mut missing_target = FunctionBuilder::new(FunctionId(0), 0x1000);
    missing_target.set_terminator(Terminator::Branch {
        target: BlockId(u32::MAX),
    });
    assert!(!is_aarch32_aarch64_native_clobber_safe_excluding(
        &missing_target.finish(),
        &std::collections::HashMap::new(),
    ));

    let mut nonempty_return = FunctionBuilder::new(FunctionId(0), 0x1000);
    nonempty_return.set_terminator(Terminator::Return {
        values: vec![arm_x(0)],
    });
    assert!(!is_aarch32_aarch64_native_clobber_safe_excluding(
        &nonempty_return.finish(),
        &std::collections::HashMap::new(),
    ));

    let mut structural = aarch32_cond_cfg(cond, cond, Condition::Eq, None);
    let predecessor = structural.blocks[1].id;
    structural.blocks[0].phis.push(PhiNode {
        dst: cond,
        sources: vec![(predecessor, arm_x(0))],
    });
    assert!(!is_aarch32_aarch64_native_clobber_safe_excluding(
        &structural,
        &std::collections::HashMap::new(),
    ));
    structural.blocks[0].phis.clear();
    structural.locals.push(LocalSlot {
        id: LocalId(0),
        size: 4,
        align: 4,
    });
    assert!(!is_aarch32_aarch64_native_clobber_safe_excluding(
        &structural,
        &std::collections::HashMap::new(),
    ));
    structural.locals.clear();
    structural.blocks.push(structural.blocks[0].clone());
    assert!(!is_aarch32_aarch64_native_clobber_safe_excluding(
        &structural,
        &std::collections::HashMap::new(),
    ));

    let function = aarch32_cond_cfg(cond, cond, Condition::Eq, None);
    let nonexistent_exit = std::collections::HashMap::from([(BlockId(u32::MAX), 0x3000)]);
    assert!(!is_aarch32_aarch64_native_clobber_safe_excluding(
        &function,
        &nonexistent_exit,
    ));
    let mut missing_entry = function;
    missing_entry.entry = BlockId(u32::MAX);
    assert!(!is_aarch32_aarch64_native_clobber_safe_excluding(
        &missing_entry,
        &std::collections::HashMap::new(),
    ));
}

#[test]
fn aarch32_aarch64_gate_accepts_scalar_w32_matrix_and_rejects_hidden_state() {
    assert!(aarch32_gate(vec![
        OpKind::Mov {
            dst: arm_x(0),
            src: SrcOperand::Imm(0x1234),
            width: OpWidth::W32,
        },
        OpKind::Add {
            dst: arm_x(1),
            src1: arm_x(2),
            src2: SrcOperand::Shifted {
                reg: arm_x(3),
                shift: ShiftOp::Lsl,
                amount: 7,
            },
            width: OpWidth::W32,
            flags: FlagUpdate::All,
        },
        OpKind::Sub {
            dst: VReg::Virtual(VirtualId(0)),
            src1: arm_x(4),
            src2: SrcOperand::Reg(arm_x(5)),
            width: OpWidth::W32,
            flags: FlagUpdate::All,
        },
        OpKind::MulAdd {
            dst: arm_x(6),
            acc: arm_x(7),
            src1: arm_x(8),
            src2: arm_x(9),
            width: OpWidth::W32,
        },
        OpKind::Clz {
            dst: arm_x(10),
            src: arm_x(11),
            width: OpWidth::W32,
        },
        OpKind::Bswap {
            dst: arm_x(12),
            src: arm_x(14),
            width: OpWidth::W32,
        },
        OpKind::Neg {
            dst: arm_x(4),
            src: arm_x(5),
            width: OpWidth::W32,
            flags: FlagUpdate::All,
        },
        OpKind::SignExtend {
            dst: arm_x(0),
            src: arm_x(1),
            from_width: OpWidth::W8,
            to_width: OpWidth::W32,
        },
        OpKind::ZeroExtend {
            dst: arm_x(2),
            src: arm_x(3),
            from_width: OpWidth::W16,
            to_width: OpWidth::W32,
        },
        // A copy of a whole register, as the optimizer writes it.
        OpKind::Mov {
            dst: arm_x(0),
            src: SrcOperand::Reg(arm_x(1)),
            width: OpWidth::W64,
        },
    ]));

    for rejected in [
        OpKind::Mov {
            dst: arm_x(15),
            src: SrcOperand::Reg(arm_x(0)),
            width: OpWidth::W32,
        },
        OpKind::Mov {
            dst: arm_x(0),
            src: SrcOperand::Reg(arm_x(15)),
            width: OpWidth::W32,
        },
        OpKind::Mov {
            dst: arm_x(0),
            src: SrcOperand::Reg(arm_x(15)),
            width: OpWidth::W64,
        },
        OpKind::Mov {
            dst: arm_x(0),
            src: SrcOperand::Imm(1),
            width: OpWidth::W64,
        },
        OpKind::Mov {
            dst: arm_x(0),
            src: SrcOperand::Shifted {
                reg: arm_x(1),
                shift: ShiftOp::Lsl,
                amount: 1,
            },
            width: OpWidth::W64,
        },
        OpKind::Mov {
            dst: VReg::Virtual(VirtualId(0)),
            src: SrcOperand::Reg(arm_x(1)),
            width: OpWidth::W32,
        },
        OpKind::And {
            dst: arm_x(0),
            src1: arm_x(1),
            src2: SrcOperand::Reg(arm_x(2)),
            width: OpWidth::W32,
            flags: FlagUpdate::All,
        },
        OpKind::Mov {
            dst: arm_x(0),
            src: SrcOperand::Shifted {
                reg: arm_x(1),
                shift: ShiftOp::Rrx,
                amount: 0,
            },
            width: OpWidth::W32,
        },
        OpKind::SignExtend {
            dst: arm_x(0),
            src: arm_x(1),
            from_width: OpWidth::W32,
            to_width: OpWidth::W64,
        },
        OpKind::Adc {
            dst: arm_x(0),
            src1: arm_x(1),
            src2: SrcOperand::Shifted {
                reg: arm_x(2),
                shift: ShiftOp::Lsl,
                amount: 0,
            },
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        },
    ] {
        assert!(!aarch32_gate(vec![rejected.clone()]), "{rejected:?}");
    }
}

#[test]
fn aarch32_aarch64_gate_admits_selective_nzcv_and_independent_register_shifts() {
    let nz = FlagUpdate::Specific(FlagSet::SF.union(FlagSet::ZF));
    let nzc = FlagUpdate::Specific(FlagSet::SF.union(FlagSet::ZF).union(FlagSet::CF));
    let mut accepted = Vec::new();
    for kind in 0..4 {
        accepted.push(match kind {
            0 => OpKind::And {
                dst: arm_x(0),
                src1: arm_x(0),
                src2: SrcOperand::Imm(-1),
                width: OpWidth::W32,
                flags: nz,
            },
            1 => OpKind::Or {
                dst: arm_x(1),
                src1: arm_x(1),
                src2: SrcOperand::Reg(arm_x(2)),
                width: OpWidth::W32,
                flags: nz,
            },
            2 => OpKind::Xor {
                dst: VReg::Virtual(VirtualId(9)),
                src1: arm_x(3),
                src2: SrcOperand::Reg(arm_x(4)),
                width: OpWidth::W32,
                flags: nz,
            },
            _ => OpKind::AndNot {
                dst: arm_x(5),
                src1: VReg::Imm(-1),
                src2: SrcOperand::Reg(arm_x(6)),
                width: OpWidth::W32,
                flags: nz,
            },
        });
    }
    accepted.extend([
        OpKind::MulU {
            dst_lo: arm_x(7),
            dst_hi: None,
            src1: arm_x(7),
            src2: SrcOperand::Reg(arm_x(0)),
            width: OpWidth::W32,
            flags: nz,
        },
        OpKind::Shl {
            dst: arm_x(8),
            src: arm_x(9),
            amount: SrcOperand::Imm(1),
            width: OpWidth::W32,
            flags: nzc,
        },
        OpKind::Shr {
            dst: arm_x(10),
            src: arm_x(11),
            amount: SrcOperand::Imm(32),
            width: OpWidth::W32,
            flags: nzc,
        },
        OpKind::Sar {
            dst: arm_x(12),
            src: arm_x(13),
            amount: SrcOperand::Imm(32),
            width: OpWidth::W32,
            flags: nzc,
        },
    ]);
    for shift in [ShiftOp::Lsl, ShiftOp::Lsr, ShiftOp::Asr, ShiftOp::Ror] {
        accepted.push(OpKind::ArmRegShift {
            dst: arm_x(0),
            src: arm_x(0),
            amount: if shift == ShiftOp::Ror {
                SrcOperand::Imm(0x120)
            } else {
                SrcOperand::Reg(arm_x(1))
            },
            shift,
            width: OpWidth::W32,
            flags: nzc,
        });
    }
    accepted.push(OpKind::ArmRegShift {
        dst: arm_x(2),
        src: arm_x(4),
        amount: SrcOperand::Reg(arm_x(3)),
        shift: ShiftOp::Lsl,
        width: OpWidth::W32,
        flags: FlagUpdate::None,
    });
    assert!(aarch32_gate(accepted));

    let bad_nz = FlagUpdate::Specific(FlagSet::ZF);
    for rejected in [
        OpKind::And {
            dst: arm_x(0),
            src1: VReg::Imm(-1),
            src2: SrcOperand::Reg(arm_x(2)),
            width: OpWidth::W32,
            flags: nz,
        },
        OpKind::And {
            dst: arm_x(0),
            src1: arm_x(1),
            src2: SrcOperand::Reg(arm_x(2)),
            width: OpWidth::W32,
            flags: bad_nz,
        },
        OpKind::MulU {
            dst_lo: arm_x(0),
            dst_hi: Some(arm_x(1)),
            src1: arm_x(2),
            src2: SrcOperand::Reg(arm_x(3)),
            width: OpWidth::W32,
            flags: nz,
        },
        OpKind::Shl {
            dst: arm_x(0),
            src: arm_x(1),
            amount: SrcOperand::Imm(0),
            width: OpWidth::W32,
            flags: nzc,
        },
        OpKind::Shr {
            dst: arm_x(0),
            src: arm_x(1),
            amount: SrcOperand::Imm(33),
            width: OpWidth::W32,
            flags: nzc,
        },
        OpKind::Ror {
            dst: arm_x(0),
            src: arm_x(1),
            amount: SrcOperand::Imm(1),
            width: OpWidth::W32,
            flags: nzc,
        },
        OpKind::ArmRegShift {
            dst: arm_x(0),
            src: arm_x(0),
            amount: SrcOperand::Reg(arm_x(2)),
            shift: ShiftOp::Rrx,
            width: OpWidth::W32,
            flags: nzc,
        },
        OpKind::ArmRegShift {
            dst: arm_x(0),
            src: arm_x(15),
            amount: SrcOperand::Reg(arm_x(2)),
            shift: ShiftOp::Lsl,
            width: OpWidth::W32,
            flags: nzc,
        },
        OpKind::ArmRegShift {
            dst: arm_x(15),
            src: arm_x(0),
            amount: SrcOperand::Reg(arm_x(2)),
            shift: ShiftOp::Lsl,
            width: OpWidth::W32,
            flags: nzc,
        },
        OpKind::ArmRegShift {
            dst: arm_x(0),
            src: arm_x(0),
            amount: SrcOperand::Shifted {
                reg: arm_x(2),
                shift: ShiftOp::Lsl,
                amount: 1,
            },
            shift: ShiftOp::Lsr,
            width: OpWidth::W32,
            flags: nzc,
        },
        OpKind::ArmRegShift {
            dst: arm_x(0),
            src: arm_x(0),
            amount: SrcOperand::Reg(arm_x(15)),
            shift: ShiftOp::Asr,
            width: OpWidth::W32,
            flags: nzc,
        },
        OpKind::ArmRegShift {
            dst: arm_x(0),
            src: arm_x(0),
            amount: SrcOperand::Imm(1),
            shift: ShiftOp::Ror,
            width: OpWidth::W64,
            flags: nzc,
        },
        OpKind::ArmRegShift {
            dst: arm_x(0),
            src: arm_x(0),
            amount: SrcOperand::Imm(1),
            shift: ShiftOp::Ror,
            width: OpWidth::W32,
            flags: bad_nz,
        },
    ] {
        assert!(!aarch32_gate(vec![rejected.clone()]), "{rejected:?}");
    }
}

#[test]
fn aarch32_aarch64_gate_exactly_validates_data_processing_register_shifts() {
    let nzc = FlagSet::SF.union(FlagSet::ZF).union(FlagSet::CF);
    let mut accepted = Vec::new();
    for opcode in 0_u8..16 {
        let kind = ArmDpRegShiftKind::from_opcode(opcode).unwrap();
        for shift in [ShiftOp::Lsl, ShiftOp::Lsr, ShiftOp::Asr, ShiftOp::Ror] {
            for flags in [
                FlagUpdate::None,
                FlagUpdate::Specific(if kind.is_logical() {
                    nzc
                } else {
                    FlagSet::NZCV
                }),
            ] {
                accepted.push(OpKind::ArmDpRegShift {
                    kind,
                    dst: kind.writes_result().then(|| arm_x(14)),
                    rn: kind.uses_rn().then(|| arm_x(13)),
                    rm: arm_x(12),
                    rs: arm_x(11),
                    shift,
                    flags,
                });
            }
        }
    }
    assert!(aarch32_gate(accepted));

    let valid_add = || OpKind::ArmDpRegShift {
        kind: ArmDpRegShiftKind::Add,
        dst: Some(arm_x(0)),
        rn: Some(arm_x(1)),
        rm: arm_x(2),
        rs: arm_x(3),
        shift: ShiftOp::Lsl,
        flags: FlagUpdate::Specific(FlagSet::NZCV),
    };
    let mut rejected = Vec::new();
    for mutate in 0..10 {
        let mut op = valid_add();
        let OpKind::ArmDpRegShift {
            dst,
            rn,
            rm,
            rs,
            shift,
            flags,
            ..
        } = &mut op
        else {
            unreachable!()
        };
        match mutate {
            0 => *dst = None,
            1 => *dst = Some(arm_x(15)),
            2 => *rn = None,
            3 => *rn = Some(arm_x(15)),
            4 => *rm = arm_x(15),
            5 => *rs = arm_x(15),
            6 => *shift = ShiftOp::Rrx,
            7 => *flags = FlagUpdate::Specific(nzc),
            8 => *flags = FlagUpdate::All,
            9 => *dst = Some(VReg::virt(0)),
            _ => unreachable!(),
        }
        rejected.push(op);
    }
    rejected.extend([
        OpKind::ArmDpRegShift {
            kind: ArmDpRegShiftKind::Tst,
            dst: Some(arm_x(15)),
            rn: Some(arm_x(1)),
            rm: arm_x(2),
            rs: arm_x(3),
            shift: ShiftOp::Lsr,
            flags: FlagUpdate::Specific(nzc),
        },
        OpKind::ArmDpRegShift {
            kind: ArmDpRegShiftKind::Mov,
            dst: Some(arm_x(0)),
            rn: Some(arm_x(15)),
            rm: arm_x(2),
            rs: arm_x(3),
            shift: ShiftOp::Ror,
            flags: FlagUpdate::Specific(nzc),
        },
        OpKind::ArmDpRegShift {
            kind: ArmDpRegShiftKind::And,
            dst: Some(arm_x(0)),
            rn: Some(arm_x(1)),
            rm: arm_x(2),
            rs: arm_x(3),
            shift: ShiftOp::Asr,
            flags: FlagUpdate::Specific(FlagSet::NZCV),
        },
    ]);
    for op in rejected {
        assert!(!aarch32_gate(vec![op.clone()]), "{op:?}");
    }
}

#[test]
fn aarch32_aarch64_gate_admits_only_bounded_scalar_memory_shapes() {
    let valid = vec![
        OpKind::Load {
            dst: arm_x(12),
            addr: Address::Absolute(0xffff_fffc),
            width: MemWidth::B2,
            sign: SignExtend::Sign,
        },
        OpKind::Load {
            dst: arm_x(0),
            addr: Address::BaseOffset {
                base: arm_x(13),
                offset: -4,
                disp_size: DispSize::Auto,
            },
            width: MemWidth::B4,
            sign: SignExtend::Zero,
        },
        OpKind::Load {
            dst: arm_x(1),
            addr: Address::BaseIndexScale {
                base: Some(arm_x(2)),
                index: arm_x(3),
                scale: 4,
                disp: 0,
                disp_size: DispSize::Auto,
            },
            width: MemWidth::B1,
            sign: SignExtend::Sign,
        },
        OpKind::Store {
            src: arm_x(14),
            addr: Address::Direct(arm_x(4)),
            width: MemWidth::B2,
        },
        OpKind::LoadPair {
            dst1: arm_x(5),
            dst2: arm_x(6),
            addr: Address::BaseOffset {
                base: arm_x(7),
                offset: -8,
                disp_size: DispSize::Auto,
            },
            width: MemWidth::B4,
        },
        OpKind::StorePair {
            src1: arm_x(8),
            src2: arm_x(9),
            addr: Address::Direct(arm_x(10)),
            width: MemWidth::B4,
        },
    ];
    assert!(!aarch32_gate_with_mem(valid.clone(), false));
    assert!(aarch32_gate_with_mem(valid, true));

    for invalid in [
        OpKind::Load {
            dst: arm_x(15),
            addr: Address::Direct(arm_x(1)),
            width: MemWidth::B4,
            sign: SignExtend::Zero,
        },
        OpKind::Load {
            dst: arm_x(0),
            addr: Address::Direct(arm_x(15)),
            width: MemWidth::B1,
            sign: SignExtend::Zero,
        },
        OpKind::Load {
            dst: arm_x(0),
            addr: Address::Direct(arm_x(1)),
            width: MemWidth::B4,
            sign: SignExtend::Sign,
        },
        OpKind::Load {
            dst: arm_x(0),
            addr: Address::Absolute(u64::from(u32::MAX) + 1),
            width: MemWidth::B4,
            sign: SignExtend::Zero,
        },
        OpKind::Store {
            src: arm_x(0),
            addr: Address::Absolute(0x1000),
            width: MemWidth::B4,
        },
        OpKind::Store {
            src: arm_x(0),
            addr: Address::Direct(arm_x(1)),
            width: MemWidth::B8,
        },
        OpKind::LoadPair {
            dst1: arm_x(0),
            dst2: arm_x(0),
            addr: Address::Direct(arm_x(1)),
            width: MemWidth::B4,
        },
        OpKind::LoadPair {
            dst1: arm_x(0),
            dst2: arm_x(15),
            addr: Address::Direct(arm_x(1)),
            width: MemWidth::B4,
        },
        OpKind::StorePair {
            src1: arm_x(0),
            src2: arm_x(1),
            addr: Address::Direct(arm_x(2)),
            width: MemWidth::B8,
        },
    ] {
        assert!(
            !aarch32_gate_with_mem(vec![invalid.clone()], true),
            "{invalid:?}"
        );
    }
}
