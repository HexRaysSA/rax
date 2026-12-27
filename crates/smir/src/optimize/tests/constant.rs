//! tests::constant tests

use super::*;

#[test]
fn test_constant_propagation() {
    let mut block = SmirBlock::new(BlockId(0), 0x1000);

    let v0 = VReg::virt(0);
    let v1 = VReg::virt(1);
    let v2 = VReg::virt(2);

    // mov v0, 10
    block.push_op(make_op(
        0,
        OpKind::Mov {
            dst: v0,
            src: SrcOperand::Imm(10),
            width: OpWidth::W64,
        },
    ));

    // mov v1, v0 (should propagate to mov v1, 10)
    block.push_op(make_op(
        1,
        OpKind::Mov {
            dst: v1,
            src: SrcOperand::Reg(v0),
            width: OpWidth::W64,
        },
    ));

    // add v2, v1, v0 (v0 should be replaced with 10)
    block.push_op(make_op(
        2,
        OpKind::Add {
            dst: v2,
            src1: v1,
            src2: SrcOperand::Reg(v0),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    ));

    block.set_terminator(Terminator::Return { values: vec![v2] });

    let propagated = constant_propagation(&mut block);

    assert!(propagated >= 2);

    // Check that v0 in add was replaced with immediate
    if let OpKind::Add { src2, .. } = &block.ops[2].kind {
        assert!(matches!(src2, SrcOperand::Imm(10)));
    }
}
#[test]
fn constant_propagation_folds_crc32c_and_propagates_zero_extended_result() {
    let crc = VReg::virt(0);
    let data = VReg::virt(1);
    let result = VReg::virt(2);
    let copy = VReg::virt(3);
    let mut block = SmirBlock::new(BlockId(0), 0x1000);
    block.push_op(make_op(
        0,
        OpKind::Mov {
            dst: crc,
            src: SrcOperand::Imm(0x89AB_CDEF_u32 as i64),
            width: OpWidth::W32,
        },
    ));
    block.push_op(make_op(
        1,
        OpKind::Mov {
            dst: data,
            src: SrcOperand::Imm(0x0123_4567),
            width: OpWidth::W32,
        },
    ));
    block.push_op(make_op(
        2,
        OpKind::Crc32C {
            dst: result,
            crc,
            data,
            data_width: OpWidth::W32,
        },
    ));
    block.push_op(make_op(
        3,
        OpKind::Mov {
            dst: copy,
            src: SrcOperand::Reg(result),
            width: OpWidth::W64,
        },
    ));

    assert_eq!(constant_propagation(&mut block), 2);
    assert!(matches!(
        block.ops[2].kind,
        OpKind::Mov {
            dst,
            src: SrcOperand::Imm(0x796A_B9A9),
            width: OpWidth::W64,
        } if dst == result
    ));
    assert!(matches!(
        block.ops[3].kind,
        OpKind::Mov {
            dst,
            src: SrcOperand::Imm(0x796A_B9A9),
            width: OpWidth::W64,
        } if dst == copy
    ));
    assert!(op_fully_defines(&OpKind::Crc32C {
        dst: result,
        crc,
        data,
        data_width: OpWidth::W64,
    }));
}
#[test]
fn aarch32_selective_flags_and_shift_32_survive_and_propagate_exactly() {
    let mut block = SmirBlock::new(BlockId(0), 0x1000);
    // The register tells the pass that the guest has the shifts of Arm.
    let src = VReg::Arch(ArchReg::Arm(ArmReg::X(0)));
    let movs = VReg::virt(1);
    let lsr = VReg::virt(2);
    let asr = VReg::virt(3);
    let lsr_copy = VReg::virt(4);
    let asr_copy = VReg::virt(5);
    let nz = FlagUpdate::Specific(FlagSet::SF.union(FlagSet::ZF));
    let nzc = FlagUpdate::Specific(FlagSet::SF.union(FlagSet::ZF).union(FlagSet::CF));

    block.push_op(make_op(
        0,
        OpKind::Mov {
            dst: src,
            src: SrcOperand::Imm(0x8000_0001_u32 as i64),
            width: OpWidth::W32,
        },
    ));
    block.push_op(make_op(
        1,
        OpKind::And {
            dst: movs,
            src1: src,
            src2: SrcOperand::Imm(-1),
            width: OpWidth::W32,
            flags: nz,
        },
    ));
    block.push_op(make_op(
        2,
        OpKind::Shr {
            dst: lsr,
            src,
            amount: SrcOperand::Imm(32),
            width: OpWidth::W32,
            flags: nzc,
        },
    ));
    block.push_op(make_op(
        3,
        OpKind::Sar {
            dst: asr,
            src,
            amount: SrcOperand::Imm(32),
            width: OpWidth::W32,
            flags: nzc,
        },
    ));
    block.push_op(make_op(
        4,
        OpKind::Mov {
            dst: lsr_copy,
            src: SrcOperand::Reg(lsr),
            width: OpWidth::W32,
        },
    ));
    block.push_op(make_op(
        5,
        OpKind::Mov {
            dst: asr_copy,
            src: SrcOperand::Reg(asr),
            width: OpWidth::W32,
        },
    ));

    assert!(constant_propagation(&mut block) >= 2);
    assert!(matches!(
        block.ops[1].kind,
        OpKind::And { flags, .. } if flags == nz
    ));
    assert!(matches!(
        block.ops[2].kind,
        OpKind::Shr { flags, .. } if flags == nzc
    ));
    assert!(matches!(
        block.ops[3].kind,
        OpKind::Sar { flags, .. } if flags == nzc
    ));
    assert!(matches!(
        block.ops[4].kind,
        OpKind::Mov {
            src: SrcOperand::Imm(0),
            ..
        }
    ));
    assert!(matches!(
        block.ops[5].kind,
        OpKind::Mov {
            src: SrcOperand::Imm(0xffff_ffff),
            ..
        }
    ));
}
#[test]
fn aarch32_register_shift_metadata_and_low_byte_constants_are_exact() {
    let nzc = FlagUpdate::Specific(FlagSet::SF.union(FlagSet::ZF).union(FlagSet::CF));
    let data = VReg::virt(0);
    let count = VReg::virt(1);
    let copy = VReg::virt(2);

    let metadata = OpKind::ArmRegShift {
        dst: data,
        src: data,
        amount: SrcOperand::Reg(count),
        shift: ShiftOp::Lsl,
        width: OpWidth::W32,
        flags: nzc,
    };
    assert_eq!(metadata.dests(), vec![data]);
    assert_eq!(metadata.source_vregs(), vec![data, count]);
    assert_eq!(metadata.flags_written(), nzc.as_set());
    assert_eq!(metadata.flags_must_write(), nzc.as_set());
    assert_eq!(metadata.flags_read(), FlagSet::CF);

    let flagless_metadata = OpKind::ArmRegShift {
        dst: copy,
        src: data,
        amount: SrcOperand::Reg(count),
        shift: ShiftOp::Ror,
        width: OpWidth::W32,
        flags: FlagUpdate::None,
    };
    assert_eq!(flagless_metadata.flags_read(), FlagSet::EMPTY);

    for (shift, expected) in [
        (ShiftOp::Lsl, 0_i64),
        (ShiftOp::Lsr, 0),
        (ShiftOp::Asr, i64::from(u32::MAX)),
        (ShiftOp::Ror, i64::from(0x8000_0001_u32)),
    ] {
        let mut block = SmirBlock::new(BlockId(0), 0x1000);
        block.push_op(make_op(
            0,
            OpKind::Mov {
                dst: data,
                src: SrcOperand::Imm(i64::from(0x8000_0001_u32)),
                width: OpWidth::W32,
            },
        ));
        block.push_op(make_op(
            1,
            OpKind::Mov {
                dst: count,
                src: SrcOperand::Imm(0x120),
                width: OpWidth::W32,
            },
        ));
        block.push_op(make_op(
            2,
            OpKind::ArmRegShift {
                dst: data,
                src: data,
                amount: SrcOperand::Reg(count),
                shift,
                width: OpWidth::W32,
                flags: nzc,
            },
        ));
        block.push_op(make_op(
            3,
            OpKind::Mov {
                dst: copy,
                src: SrcOperand::Reg(data),
                width: OpWidth::W32,
            },
        ));
        block.set_terminator(Terminator::Return { values: vec![copy] });

        assert!(constant_propagation(&mut block) >= 2);
        assert!(matches!(
            block.ops[2].kind,
            OpKind::ArmRegShift {
                amount: SrcOperand::Imm(0x120),
                flags,
                ..
            } if flags == nzc
        ));
        assert!(matches!(
            block.ops[3].kind,
            OpKind::Mov {
                src: SrcOperand::Imm(value),
                ..
            } if value == expected
        ));
    }

    let mut live_flags = SmirBlock::new(BlockId(0), 0x1000);
    live_flags.push_op(make_op(0, metadata));
    live_flags.set_terminator(Terminator::Return { values: vec![] });
    assert_eq!(dead_code_elimination(&mut live_flags), 0);
    assert_eq!(live_flags.ops.len(), 1);

    let mut dead_flags = SmirBlock::new(BlockId(0), 0x1000);
    dead_flags.push_op(make_op(
        0,
        OpKind::ArmRegShift {
            dst: data,
            src: data,
            amount: SrcOperand::Reg(count),
            shift: ShiftOp::Lsr,
            width: OpWidth::W32,
            flags: nzc,
        },
    ));
    dead_flags.set_terminator(Terminator::Return { values: vec![data] });
    assert_eq!(dead_flag_elimination(&mut dead_flags), 1);
    assert!(matches!(
        dead_flags.ops[0].kind,
        OpKind::ArmRegShift {
            flags: FlagUpdate::None,
            ..
        }
    ));

    let mut flagless_consumer = SmirBlock::new(BlockId(0), 0x1000);
    flagless_consumer.push_op(make_op(
        0,
        OpKind::And {
            dst: data,
            src1: VReg::Imm(0x8000_0001),
            src2: SrcOperand::Imm(-1),
            width: OpWidth::W32,
            flags: nzc,
        },
    ));
    flagless_consumer.push_op(make_op(1, flagless_metadata));
    flagless_consumer.set_terminator(Terminator::Return { values: vec![copy] });
    assert_eq!(dead_flag_elimination(&mut flagless_consumer), 1);
    assert!(matches!(
        flagless_consumer.ops[0].kind,
        OpKind::And {
            flags: FlagUpdate::None,
            ..
        }
    ));
}
#[test]
fn an_operation_with_a_known_result_is_a_constant() {
    let dst = VReg::Arch(ArchReg::RiscV(RiscVReg::X(10)));
    let source = VReg::Arch(ArchReg::RiscV(RiscVReg::X(11)));
    let and_zero = OpKind::And {
        dst,
        src1: source,
        src2: SrcOperand::Imm(0),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    };
    let xor_itself = OpKind::Xor {
        dst,
        src1: source,
        src2: SrcOperand::Reg(source),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    };
    for kind in [and_zero, xor_itself] {
        let kinds = simplified(vec![kind.clone()]);
        assert!(
            matches!(
                kinds[..],
                [OpKind::Mov {
                    src: SrcOperand::Imm(0),
                    ..
                }]
            ),
            "{kind:?} became {kinds:?}"
        );
    }
}
#[test]
fn retains_x86_vector_identities_that_clear_state_above_the_encoded_width() {
    let dst = VReg::Arch(ArchReg::X86(X86Reg::Xmm(0)));
    let src1 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(1)));
    let src2 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(2)));
    let src3 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(3)));

    // Although each low 128-bit result is a source copy, all three x86
    // operations clear shared vector state above bit 127. An unhinted VMov
    // copies the complete internal vector value and is therefore not
    // semantically equivalent, including when destination and source alias.
    let kinds = simplified(vec![
        OpKind::X86TernaryLogic {
            dst,
            src1,
            src2,
            src3,
            mask: None,
            imm: 0xAA,
            width: VecWidth::V128,
            elem: VecElementType::I32,
            zeroing: false,
        },
        OpKind::X86PackedRotate {
            dst,
            src: src1,
            count: None,
            mask: None,
            amount: 64,
            width: VecWidth::V128,
            elem: VecElementType::I32,
            left: true,
            zeroing: false,
        },
        OpKind::X86PackedFunnelShift {
            dst,
            src: src2,
            fill: src3,
            count: None,
            mask: None,
            amount: 128,
            width: VecWidth::V128,
            elem: VecElementType::I64,
            left: false,
            zeroing: false,
        },
    ]);
    assert!(
        matches!(
            kinds[..],
            [
                OpKind::X86TernaryLogic { imm: 0xAA, .. },
                OpKind::X86PackedRotate { amount: 64, .. },
                OpKind::X86PackedFunnelShift { amount: 128, .. },
            ]
        ),
        "{kinds:?}"
    );
}
#[test]
fn optimize_function_preserves_faulting_load_after_mul_zero_fold() {
    use crate::ir::FunctionBuilder;

    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    let load_tmp = builder.alloc_vreg();
    let dst = VReg::Arch(ArchReg::RiscV(RiscVReg::X(10)));

    builder.push_op(
        0x1000,
        OpKind::Load {
            dst: load_tmp,
            addr: Address::Absolute(0x2000),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        },
    );
    builder.push_op(
        0x1003,
        OpKind::MulS {
            dst_lo: dst,
            dst_hi: None,
            src1: load_tmp,
            src2: SrcOperand::Imm(0),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![dst] });

    let mut func = builder.finish();
    optimize_function(&mut func, OptLevel::O2);
    let block = &func.blocks[0];

    assert!(block.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Load { dst, .. } if dst == load_tmp
    )));
    assert!(block.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Mov {
            dst: mov_dst,
            src: SrcOperand::Imm(0),
            ..
        } if mov_dst == dst
    )));
    assert!(
        !block
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::MulS { .. }))
    );
}
#[test]
fn test_copy_propagation() {
    let mut block = SmirBlock::new(BlockId(0), 0x1000);
    let v0 = VReg::virt(0);
    let v1 = VReg::virt(1);
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));

    // mov v0, rbx     (W64 copy)
    block.push_op(make_op(
        0,
        OpKind::Mov {
            dst: v0,
            src: SrcOperand::Reg(rbx),
            width: OpWidth::W64,
        },
    ));
    // add v1, rax, v0  -> v0 rewritten to rbx
    block.push_op(make_op(
        1,
        OpKind::Add {
            dst: v1,
            src1: rax,
            src2: SrcOperand::Reg(v0),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    ));
    block.set_terminator(Terminator::Return { values: vec![v1] });

    let n = copy_propagation(&mut block);
    assert_eq!(n, 1);
    if let OpKind::Add { src2, .. } = &block.ops[1].kind {
        assert!(matches!(src2, SrcOperand::Reg(r) if *r == rbx));
    } else {
        panic!("expected Add");
    }
}
/// `stp x29, x30, [sp, #-32]!` and `mov x29, sp`. The temporary with the
/// written-back address dies at the write of SP, unless the second instruction
/// reads it in the place of SP.
#[test]
fn a_temporary_does_not_take_the_place_of_a_register() {
    let arm = |register| VReg::Arch(ArchReg::Arm(register));
    let sp = arm(ArmReg::Sp);
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    let address = builder.alloc_vreg();
    let move_register = |dst, src| OpKind::Mov {
        dst,
        src: SrcOperand::Reg(src),
        width: OpWidth::W64,
    };
    let below = |dst| OpKind::Add {
        dst,
        src1: sp,
        src2: SrcOperand::Imm(-32),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    };
    let store = |addr| OpKind::StorePair {
        src1: arm(ArmReg::X(29)),
        src2: arm(ArmReg::X(30)),
        addr,
        width: MemWidth::B8,
    };
    builder.push_op(0x1000, below(address));
    builder.push_op(0x1000, store(Address::Direct(address)));
    builder.push_op(0x1000, move_register(sp, address));
    builder.push_op(0x1004, move_register(arm(ArmReg::X(29)), sp));
    builder.set_terminator(Terminator::Return { values: vec![] });
    let mut function = builder.finish();
    function.attrs.precise_memory_exits = true;

    optimize_function(&mut function, OptLevel::O2);
    let kinds: Vec<&OpKind> = function.blocks[0].ops.iter().map(|op| &op.kind).collect();
    let folded = store(Address::BaseOffset {
        base: sp,
        offset: -32,
        disp_size: crate::ir::types::DispSize::Auto,
    });
    let expected = [folded, below(sp), move_register(arm(ArmReg::X(29)), sp)];
    assert_eq!(format!("{kinds:?}"), format!("{expected:?}"));
}
#[test]
fn test_copy_propagation_w32_not_recorded() {
    // A 32-bit copy must NOT be propagated into a 64-bit-equality use.
    let mut block = SmirBlock::new(BlockId(0), 0x1000);
    let v0 = VReg::virt(0);
    let v1 = VReg::virt(1);
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    block.push_op(make_op(
        0,
        OpKind::Mov {
            dst: v0,
            src: SrcOperand::Reg(rbx),
            width: OpWidth::W32, // zero-extends; v0 != rbx in 64 bits
        },
    ));
    block.push_op(make_op(
        1,
        OpKind::Add {
            dst: v1,
            src1: rax,
            src2: SrcOperand::Reg(v0),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    ));
    block.set_terminator(Terminator::Return { values: vec![v1] });
    let n = copy_propagation(&mut block);
    assert_eq!(n, 0); // not propagated
}
#[test]
fn test_copy_propagation_preserves_x86_implicit_operands() {
    use crate::ir::ops::{X86OpHint, X86PackedStringKind};

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    let rdx = VReg::Arch(ArchReg::X86(X86Reg::Rdx));
    let rsi = VReg::Arch(ArchReg::X86(X86Reg::Rsi));
    let rdi = VReg::Arch(ArchReg::X86(X86Reg::Rdi));
    let r8 = VReg::Arch(ArchReg::X86(X86Reg::R8));
    let xmm0 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(0)));
    let xmm1 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(1)));

    // 1) `mov rax, rsi; div rcx` must keep `DivU.src1 == Rax` so native guarded
    //    DIV admission, W8 interpretation, and standalone x86_implicit lowering
    //    never lose the implicit dividend register.
    let mut div_block = SmirBlock::new(BlockId(0), 0x1000);
    div_block.push_op(make_op(
        0,
        OpKind::Mov {
            dst: rax,
            src: SrcOperand::Reg(rsi),
            width: OpWidth::W64,
        },
    ));
    div_block.push_op(make_op(
        1,
        OpKind::DivU {
            quot: rax,
            rem: Some(rdx),
            src1: rax,
            src2: SrcOperand::Reg(rcx),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
    ));
    div_block.set_terminator(Terminator::Return { values: vec![] });
    assert_eq!(copy_propagation(&mut div_block), 0);
    assert!(matches!(
        div_block.ops[1].kind,
        OpKind::DivU { src1, .. } if src1 == rax
    ));

    // 2) `mov rdx, rsi; mulx r8, rdi, rcx` must keep `src1 == Rdx`.
    let mut mulx_block = SmirBlock::new(BlockId(0), 0x1000);
    mulx_block.push_op(make_op(
        0,
        OpKind::Mov {
            dst: rdx,
            src: SrcOperand::Reg(rsi),
            width: OpWidth::W64,
        },
    ));
    let mut mulx = make_op(
        1,
        OpKind::MulU {
            dst_lo: rdi,
            dst_hi: Some(r8),
            src1: rdx,
            src2: SrcOperand::Reg(rcx),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    );
    mulx.x86_hint = Some(X86OpHint::Mulx);
    mulx_block.push_op(mulx);
    mulx_block.set_terminator(Terminator::Return { values: vec![] });
    assert_eq!(copy_propagation(&mut mulx_block), 0);
    assert!(matches!(
        mulx_block.ops[1].kind,
        OpKind::MulU { src1, .. } if src1 == rdx
    ));

    // 3) `mov rax, rsi; cqo` must keep `Cwd.src == Rax`.
    let mut cwd_block = SmirBlock::new(BlockId(0), 0x1000);
    cwd_block.push_op(make_op(
        0,
        OpKind::Mov {
            dst: rax,
            src: SrcOperand::Reg(rsi),
            width: OpWidth::W64,
        },
    ));
    cwd_block.push_op(make_op(
        1,
        OpKind::Cwd {
            dst: rdx,
            src: rax,
            width: OpWidth::W64,
        },
    ));
    cwd_block.set_terminator(Terminator::Return { values: vec![] });
    assert_eq!(copy_propagation(&mut cwd_block), 0);
    assert!(matches!(
        cwd_block.ops[1].kind,
        OpKind::Cwd { src, .. } if src == rax
    ));

    // 4) `mov rcx, rsi; shld rax, rdx, cl` must keep `amount == Reg(Rcx)`.
    let mut shld_block = SmirBlock::new(BlockId(0), 0x1000);
    shld_block.push_op(make_op(
        0,
        OpKind::Mov {
            dst: rcx,
            src: SrcOperand::Reg(rsi),
            width: OpWidth::W64,
        },
    ));
    shld_block.push_op(make_op(
        1,
        OpKind::Shld {
            dst: rax,
            src: rdx,
            amount: SrcOperand::Reg(rcx),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
    ));
    shld_block.set_terminator(Terminator::Return { values: vec![] });
    assert_eq!(copy_propagation(&mut shld_block), 0);
    assert!(matches!(
        shld_block.ops[1].kind,
        OpKind::Shld {
            amount: SrcOperand::Reg(r),
            ..
        } if r == rcx
    ));

    // 5) `mov rax, rsi; mov rdx, rdi; pcmpestri xmm0, xmm1, 0` must keep
    //    explicit length operands `len1 == Some(Rax)` and `len2 == Some(Rdx)`.
    let mut pcmp_block = SmirBlock::new(BlockId(0), 0x1000);
    pcmp_block.push_op(make_op(
        0,
        OpKind::Mov {
            dst: rax,
            src: SrcOperand::Reg(rsi),
            width: OpWidth::W64,
        },
    ));
    pcmp_block.push_op(make_op(
        1,
        OpKind::Mov {
            dst: rdx,
            src: SrcOperand::Reg(rdi),
            width: OpWidth::W64,
        },
    ));
    pcmp_block.push_op(make_op(
        2,
        OpKind::X86PackedStringCompare {
            dst: rcx,
            src1: xmm0,
            src2: xmm1,
            len1: Some(rax),
            len2: Some(rdx),
            length_width: OpWidth::W32,
            kind: X86PackedStringKind::ExplicitIndex,
            imm: 0,
            zero_upper: false,
        },
    ));
    pcmp_block.set_terminator(Terminator::Return { values: vec![] });
    assert_eq!(copy_propagation(&mut pcmp_block), 0);
    assert!(matches!(
        pcmp_block.ops[2].kind,
        OpKind::X86PackedStringCompare {
            len1: Some(l1),
            len2: Some(l2),
            ..
        } if l1 == rax && l2 == rdx
    ));
}
#[test]
fn test_branch_folding_same_target_and_unreachable() {
    use crate::ir::types::FunctionId;
    let b0 = BlockId(0);
    let b1 = BlockId(1);
    let b2 = BlockId(2);
    let mut func = SmirFunction::new(FunctionId(0), b0, 0x1000);

    // b0: cond-branch to b1 either way (same target) -> folds to Branch b1.
    let mut blk0 = SmirBlock::new(b0, 0x1000);
    blk0.set_terminator(Terminator::CondBranch {
        cond: VReg::virt(0),
        true_target: b1,
        false_target: b1,
    });
    func.add_block(blk0);

    // b1: reachable, returns.
    let mut blk1 = SmirBlock::new(b1, 0x1010);
    blk1.set_terminator(Terminator::Return { values: vec![] });
    func.add_block(blk1);

    // b2: unreachable -> removed.
    let mut blk2 = SmirBlock::new(b2, 0x1020);
    blk2.set_terminator(Terminator::Return { values: vec![] });
    func.add_block(blk2);

    let n = branch_folding(&mut func);
    assert!(n >= 2); // 1 fold + 1 unreachable removed
    assert!(matches!(func.blocks[0].terminator, Terminator::Branch { target } if target == b1));
    assert!(func.blocks.iter().all(|b| b.id != b2));
}

/// x86 and eBPF mask the count of a 32-bit shift to five bits, the other
/// guests to six. Propagation must not evaluate the shift for the wrong one.
#[test]
fn propagated_shift_counts_follow_the_guest() {
    use crate::ir::types::EbpfReg;

    let result = |register: fn(u8) -> VReg| {
        let mut block = SmirBlock::new(BlockId(0), 0x1000);
        let moves = [(1, 4), (2, 33)];
        for (index, value) in moves {
            block.push_op(make_op(
                u16::from(index),
                OpKind::Mov {
                    dst: register(index),
                    src: SrcOperand::Imm(value),
                    width: OpWidth::W64,
                },
            ));
        }
        block.push_op(make_op(
            3,
            OpKind::Shr {
                dst: register(3),
                src: register(1),
                amount: SrcOperand::Reg(register(2)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        ));
        block.push_op(make_op(
            4,
            OpKind::Mov {
                dst: register(0),
                src: SrcOperand::Reg(register(3)),
                width: OpWidth::W64,
            },
        ));
        constant_propagation(&mut block);
        match &block.ops[3].kind {
            OpKind::Mov {
                src: SrcOperand::Imm(value),
                ..
            } => Some(*value),
            _ => None,
        }
    };
    let ebpf = result(|index| VReg::Arch(ArchReg::Ebpf(EbpfReg::R(index))));
    assert!(matches!(ebpf, None | Some(2)), "{ebpf:?}");
    let arm = result(|index| VReg::Arch(ArchReg::Arm(ArmReg::X(index))));
    assert_eq!(arm, Some(0));
    // Nothing in a block of temporaries tells which rule holds.
    let unknown = result(|index| VReg::virt(u32::from(index)));
    assert_eq!(unknown, None);
}
