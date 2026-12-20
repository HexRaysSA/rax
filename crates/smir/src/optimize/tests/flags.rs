use super::*;

#[test]
fn x86_string_compare_flag_metadata_handles_zero_count_rep() {
    let plain = string_compare(X86RepMode::None);
    assert_eq!(plain.flags_written(), FlagSet::ALL_X86);
    assert_eq!(plain.flags_must_write(), FlagSet::ALL_X86);

    for rep in [X86RepMode::Repe, X86RepMode::Repne] {
        let repeated = string_compare(rep);
        assert_eq!(repeated.flags_written(), FlagSet::ALL_X86);
        assert_eq!(repeated.flags_must_write(), FlagSet::EMPTY);
    }
}
#[test]
fn x86_bls_metadata_tracks_source_and_partial_flags() {
    let dst = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let src = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    let defined = FlagSet::CF
        .union(FlagSet::ZF)
        .union(FlagSet::SF)
        .union(FlagSet::OF);
    let bls = OpKind::X86Bls {
        dst,
        src,
        width: OpWidth::W64,
        kind: X86BlsKind::Blsmsk,
        flags: FlagUpdate::Specific(defined),
    };
    assert_eq!(bls.dests(), vec![dst]);
    assert_eq!(bls.source_vregs(), vec![src]);
    assert_eq!(bls.flags_written(), defined);
    assert_eq!(bls.flags_must_write(), defined);
    assert!(op_fully_defines(&bls));

    let mut block = SmirBlock::new(BlockId(0), 0x1000);
    block.push_op(make_op(0, bls));
    block.set_terminator(Terminator::Return { values: vec![] });
    assert_eq!(dead_flag_elimination(&mut block), 1);
    assert!(matches!(
        block.ops[0].kind,
        OpKind::X86Bls {
            flags: FlagUpdate::None,
            ..
        }
    ));
}
#[test]
fn mov_from_arm_nzcv_keeps_prior_flag_update_live() {
    let mut block = SmirBlock::new(BlockId(0), 0x1000);
    let cmp_result = VReg::virt(0);
    let src1 = VReg::virt(1);
    let cmp_nzcv = VReg::virt(2);
    let nzcv = VReg::Arch(ArchReg::Arm(ArmReg::Nzcv));

    block.push_op(make_op(
        0,
        OpKind::Sub {
            dst: cmp_result,
            src1,
            src2: SrcOperand::Imm(1),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
    ));
    block.push_op(make_op(
        1,
        OpKind::Mov {
            dst: cmp_nzcv,
            src: SrcOperand::Reg(nzcv),
            width: OpWidth::W32,
        },
    ));
    block.set_terminator(Terminator::Return {
        values: vec![cmp_nzcv],
    });

    let eliminated = dead_flag_elimination(&mut block);
    assert_eq!(eliminated, 0);
    let OpKind::Sub { flags, .. } = &block.ops[0].kind else {
        panic!("expected compare op");
    };
    assert_eq!(*flags, FlagUpdate::All);

    let removed = dead_code_elimination(&mut block);
    assert_eq!(removed, 0);
}
#[test]
fn optimize_function_preserves_cond_compare_flags_for_nzcv_select() {
    use crate::ir::FunctionBuilder;

    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    let cond = builder.alloc_vreg();
    let cmp_result = builder.alloc_vreg();
    let cmp_nzcv = builder.alloc_vreg();
    let final_nzcv = builder.alloc_vreg();
    let nzcv = VReg::Arch(ArchReg::Arm(ArmReg::Nzcv));

    builder.push_op(
        0x1000,
        OpKind::TestCondition {
            dst: cond,
            cond: Condition::Eq,
        },
    );
    builder.push_op(
        0x1000,
        OpKind::Sub {
            dst: cmp_result,
            src1: VReg::Arch(ArchReg::Arm(ArmReg::X(1))),
            src2: SrcOperand::Reg(VReg::Arch(ArchReg::Arm(ArmReg::X(2)))),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
    );
    builder.push_op(
        0x1000,
        OpKind::Mov {
            dst: cmp_nzcv,
            src: SrcOperand::Reg(nzcv),
            width: OpWidth::W32,
        },
    );
    builder.push_op(
        0x1000,
        OpKind::Select {
            dst: final_nzcv,
            cond,
            src_true: cmp_nzcv,
            src_false: VReg::Imm(0x4000_0000),
            width: OpWidth::W32,
        },
    );
    builder.push_op(
        0x1000,
        OpKind::Mov {
            dst: nzcv,
            src: SrcOperand::Reg(final_nzcv),
            width: OpWidth::W32,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });

    let mut func = builder.finish();
    optimize_function(&mut func, OptLevel::O2);

    assert!(
        func.blocks[0].ops.iter().any(|op| matches!(
            op.kind,
            OpKind::Sub {
                flags: FlagUpdate::All,
                ..
            }
        )),
        "conditional compare must keep the flag-producing compare op"
    );
}
