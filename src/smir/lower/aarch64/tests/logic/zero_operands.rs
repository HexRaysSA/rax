use super::*;

#[test]
fn lowers_logical_zero_source_reg_as_mov_or_noop() {
    let cases = [
        (
            OpKind::Or {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Reg(VReg::Imm(0)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![0xd65f_03c0u32],
        ),
        (
            OpKind::Xor {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Reg(VReg::Imm(0)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![0xd65f_03c0u32],
        ),
        (
            OpKind::Or {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Reg(VReg::Imm(0)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            vec![enc_mov_reg(0, 0, 0), 0xd65f_03c0u32],
        ),
        (
            OpKind::Xor {
                dst: x(0),
                src1: x(1),
                src2: SrcOperand::Reg(VReg::Imm(0)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![enc_mov_reg(1, 0, 1), 0xd65f_03c0u32],
        ),
    ];

    for (kind, expected_words) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, kind);
        builder.set_terminator(Terminator::Return { values: vec![] });
        let func = builder.finish();

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&func).unwrap();
        let code = lowerer.finalize().unwrap();

        let mut expected = Vec::new();
        for word in expected_words {
            expected.extend_from_slice(&word.to_le_bytes());
        }
        assert_eq!(code, expected);
    }
}
#[test]
fn lowers_logical_zero_base_extended_as_zero_or_add_zero_base() {
    let cases = [
        (
            OpKind::And {
                dst: x(0),
                src1: VReg::Imm(0),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Uxtw,
                    shift: 0,
                },
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![enc_mov_wide(1, 0b10, 0, 0, 0), 0xd65f_03c0u32],
        ),
        (
            OpKind::AndNot {
                dst: x(0),
                src1: VReg::Imm(0),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Sxtb,
                    shift: 1,
                },
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            vec![enc_mov_wide(0, 0b10, 0, 0, 0), 0xd65f_03c0u32],
        ),
        (
            OpKind::And {
                dst: x(0),
                src1: VReg::Imm(0),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Sxtw,
                    shift: 2,
                },
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
            vec![enc_logical_reg_n(1, 0b11, 0, 0, 31, 31), 0xd65f_03c0u32],
        ),
        (
            OpKind::Or {
                dst: x(0),
                src1: VReg::Imm(0),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Uxtw,
                    shift: 0,
                },
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![enc_bitfield_regs(1, 0b10, 0, 31, 2, 0), 0xd65f_03c0u32],
        ),
        (
            OpKind::Xor {
                dst: x(0),
                src1: VReg::Imm(0),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Uxtb,
                    shift: 1,
                },
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            vec![enc_bitfield_regs(0, 0b10, 31, 7, 2, 0), 0xd65f_03c0u32],
        ),
        (
            OpKind::Or {
                dst: x(0),
                src1: VReg::Imm(0),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Sxtw,
                    shift: 2,
                },
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
            vec![
                enc_bitfield_regs(1, 0b00, 62, 31, 2, 0),
                enc_logical_reg_n(1, 0b11, 0, 31, 0, 0),
                0xd65f_03c0u32,
            ],
        ),
        (
            OpKind::Xor {
                dst: x(0),
                src1: VReg::Imm(0),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Uxtb,
                    shift: 1,
                },
                width: OpWidth::W32,
                flags: FlagUpdate::All,
            },
            vec![
                enc_bitfield_regs(0, 0b10, 31, 7, 2, 0),
                enc_logical_reg_n(0, 0b11, 0, 31, 0, 0),
                0xd65f_03c0u32,
            ],
        ),
    ];

    for (kind, expected_words) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, kind);
        builder.set_terminator(Terminator::Return { values: vec![] });
        let func = builder.finish();

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&func).unwrap();
        let code = lowerer.finalize().unwrap();

        let mut expected = Vec::new();
        for word in expected_words {
            expected.extend_from_slice(&word.to_le_bytes());
        }
        assert_eq!(code, expected);
    }
}
#[test]
fn lowers_and_reg_zero_operand_as_movz_zero() {
    let cases = [
        (
            OpKind::And {
                dst: x(0),
                src1: VReg::Imm(0),
                src2: SrcOperand::Reg(x(1)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            1,
        ),
        (
            OpKind::And {
                dst: x(0),
                src1: x(1),
                src2: SrcOperand::Reg(VReg::Imm(0)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            0,
        ),
    ];

    for (kind, sf) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, kind);
        builder.set_terminator(Terminator::Return { values: vec![] });
        let func = builder.finish();

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&func).unwrap();
        let code = lowerer.finalize().unwrap();

        let mut expected = Vec::new();
        expected.extend_from_slice(&enc_mov_wide(sf, 0b10, 0, 0, 0).to_le_bytes());
        expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
        assert_eq!(code, expected);
    }
}
#[test]
fn lowers_andnot_zero_base_reg_as_movz_zero() {
    let cases = [
        (
            OpKind::AndNot {
                dst: x(0),
                src1: VReg::Imm(0),
                src2: SrcOperand::Reg(x(1)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            1,
        ),
        (
            OpKind::AndNot {
                dst: x(0),
                src1: VReg::Imm(0),
                src2: SrcOperand::Reg(x(1)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            0,
        ),
    ];

    for (kind, sf) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, kind);
        builder.set_terminator(Terminator::Return { values: vec![] });
        let func = builder.finish();

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&func).unwrap();
        let code = lowerer.finalize().unwrap();

        let mut expected = Vec::new();
        expected.extend_from_slice(&enc_mov_wide(sf, 0b10, 0, 0, 0).to_le_bytes());
        expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
        assert_eq!(code, expected);
    }
}
#[test]
fn lowers_andnot_zero_source_reg_as_mov_or_noop() {
    let cases = [
        (
            OpKind::AndNot {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Reg(VReg::Imm(0)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![0xd65f_03c0u32],
        ),
        (
            OpKind::AndNot {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Reg(VReg::Imm(0)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            vec![enc_mov_reg(0, 0, 0), 0xd65f_03c0u32],
        ),
        (
            OpKind::AndNot {
                dst: x(0),
                src1: x(1),
                src2: SrcOperand::Reg(VReg::Imm(0)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![enc_mov_reg(1, 0, 1), 0xd65f_03c0u32],
        ),
    ];

    for (kind, expected_words) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, kind);
        builder.set_terminator(Terminator::Return { values: vec![] });
        let func = builder.finish();

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&func).unwrap();
        let code = lowerer.finalize().unwrap();

        let mut expected = Vec::new();
        for word in expected_words {
            expected.extend_from_slice(&word.to_le_bytes());
        }
        assert_eq!(code, expected);
    }
}
#[test]
fn lowers_xor_reg_same_srcs_as_movz_zero() {
    let cases = [
        (
            OpKind::Xor {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Reg(x(0)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            1,
        ),
        (
            OpKind::Xor {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Reg(x(0)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            0,
        ),
    ];

    for (kind, sf) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, kind);
        builder.set_terminator(Terminator::Return { values: vec![] });
        let func = builder.finish();

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&func).unwrap();
        let code = lowerer.finalize().unwrap();

        let mut expected = Vec::new();
        expected.extend_from_slice(&enc_mov_wide(sf, 0b10, 0, 0, 0).to_le_bytes());
        expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
        assert_eq!(code, expected);
    }
}
#[test]
fn lowers_andnot_reg_same_srcs_as_movz_zero() {
    let cases = [
        (
            OpKind::AndNot {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Reg(x(0)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            1,
        ),
        (
            OpKind::AndNot {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Reg(x(0)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            0,
        ),
    ];

    for (kind, sf) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, kind);
        builder.set_terminator(Terminator::Return { values: vec![] });
        let func = builder.finish();

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&func).unwrap();
        let code = lowerer.finalize().unwrap();

        let mut expected = Vec::new();
        expected.extend_from_slice(&enc_mov_wide(sf, 0b10, 0, 0, 0).to_le_bytes());
        expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
        assert_eq!(code, expected);
    }
}
#[test]
fn lowers_xor_x_zero_base_reg_as_mov_reg() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Xor {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Reg(x(1)),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_mov_reg(1, 0, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_orr_w_zero_same_reg_as_self_mov_zero_ext() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Or {
            dst: x(0),
            src1: x(0),
            src2: SrcOperand::Imm(0),
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_mov_reg(0, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_orr_x_all_ones_imm_as_movn_zero() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Or {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm64(-1),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_mov_wide(1, 0b00, 0, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_orr_w_all_ones_imm_as_movn_zero() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Or {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(-1),
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_mov_wide(0, 0b00, 0, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_eor_x_all_ones_imm_as_mvn() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Xor {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm64(-1),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_logical_reg_n(1, 0b01, 1, 0, 31, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_and_w8_reg_as_and_uxtb() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::And {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Reg(x(2)),
            width: OpWidth::W8,
            flags: FlagUpdate::None,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_logical_reg(0, 0b00, 0, 1, 2).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 7, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_xor_w16_imm_as_eor_uxth() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Xor {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(0x00ff),
            width: OpWidth::W16,
            flags: FlagUpdate::None,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_logical_imm(0, 0b10, 0, 0, 7, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 15, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_andnot_w8_imm_as_and_inverse_uxtb() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::AndNot {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(0xf0),
            width: OpWidth::W8,
            flags: FlagUpdate::None,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_logical_imm(0, 0b00, 0, 0, 3, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 7, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_not_w8_as_mvn_uxtb() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Not {
            dst: x(0),
            src: x(1),
            width: OpWidth::W8,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_logical_reg_n(0, 0b01, 1, 0, 31, 1).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 7, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_not_w16_zero_as_movz() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Not {
            dst: x(0),
            src: VReg::Imm(0),
            width: OpWidth::W16,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_mov_wide(0, 0b10, 0, 0xffff, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_not_x_imm_as_movz() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Not {
            dst: x(0),
            src: VReg::Imm(-16),
            width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_mov_wide(1, 0b10, 0, 15, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_not_w_imm_as_movn() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Not {
            dst: x(0),
            src: VReg::Imm(0x1234),
            width: OpWidth::W32,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_mov_wide(0, 0b00, 0, 0x1234, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_not_x_imm_as_movn() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Not {
            dst: x(0),
            src: VReg::Imm(0x1234),
            width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_mov_wide(1, 0b00, 0, 0x1234, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
