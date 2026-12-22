use super::*;

#[test]
fn lowers_and_w_repeated_byte_mask_imm() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::And {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(0x00ff_00ff),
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
    expected.extend_from_slice(&enc_logical_imm(0, 0b00, 0, 0, 39, 0, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_and_w16_imm_masked_all_ones_as_uxth() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::And {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm64(-1),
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
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 15, 1, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_and_w8_zero_imm_as_movz() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::And {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(0),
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
    expected.extend_from_slice(&enc_mov_wide(0, 0b10, 0, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_xor_w8_zero_imm_as_uxtb() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Xor {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(0),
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
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 7, 1, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_and_x_zero_imm_as_movz_zero() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::And {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(0),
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
    expected.extend_from_slice(&enc_mov_wide(1, 0b10, 0, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_and_x_all_ones_imm_as_mov_reg() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::And {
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
    expected.extend_from_slice(&enc_mov_reg(1, 0, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_and_all_ones_left_imm_reg_as_mov_or_ands() {
    let cases = [
        (
            OpKind::And {
                dst: x(0),
                src1: VReg::Imm(-1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            enc_mov_reg(1, 0, 2),
        ),
        (
            OpKind::And {
                dst: x(0),
                src1: VReg::Imm(0x1_ffff_ffff),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W32,
                flags: FlagUpdate::All,
            },
            enc_logical_reg_n(0, 0b11, 0, 0, 2, 2),
        ),
    ];

    for (op, expected_insn) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, op);
        builder.set_terminator(Terminator::Return { values: vec![] });
        let func = builder.finish();

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&func).unwrap();
        let code = lowerer.finalize().unwrap();

        let mut expected = Vec::new();
        expected.extend_from_slice(&expected_insn.to_le_bytes());
        expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
        assert_eq!(code, expected);
    }
}
#[test]
fn lowers_and_all_ones_left_imm_extended_as_add_zero_base() {
    let cases = [
        (
            OpKind::And {
                dst: x(0),
                src1: VReg::Imm(-1),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Uxtw,
                    shift: 0,
                },
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            // all_ones AND uxtw(x2) == uxtw(x2): UBFIZ x0, x2, #0, #32.
            vec![enc_bitfield_regs(1, 0b10, 0, 31, 2, 0)],
        ),
        (
            OpKind::And {
                dst: x(0),
                src1: VReg::Imm(-1),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Sxtw,
                    shift: 2,
                },
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
            // all_ones ANDS sxtw(x2)<<2: SBFIZ x0, x2, #2, #32 then
            // ANDS x0, x0, x0 (flags from result, not from SP).
            vec![
                enc_bitfield_regs(1, 0b00, 62, 31, 2, 0),
                enc_logical_reg_n(1, 0b11, 0, 0, 0, 0),
            ],
        ),
        (
            OpKind::And {
                dst: x(0),
                src1: VReg::Imm(0x1_ffff_ffff),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Uxtb,
                    shift: 1,
                },
                width: OpWidth::W32,
                flags: FlagUpdate::All,
            },
            // all_ones ANDS uxtb(x2)<<1 (W32): UBFIZ w0, w2, #1, #8 then
            // ANDS w0, w0, w0.
            vec![
                enc_bitfield_regs(0, 0b10, 31, 7, 2, 0),
                enc_logical_reg_n(0, 0b11, 0, 0, 0, 0),
            ],
        ),
    ];

    for (op, expected_words) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, op);
        builder.set_terminator(Terminator::Return { values: vec![] });
        let func = builder.finish();

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&func).unwrap();
        let code = lowerer.finalize().unwrap();

        let mut expected = Vec::new();
        for word in expected_words {
            expected.extend_from_slice(&word.to_le_bytes());
        }
        expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
        assert_eq!(code, expected);
    }
}
#[test]
fn lowers_andnot_all_ones_left_imm_reg_as_mvn_or_flags() {
    let cases = [
        (
            OpKind::AndNot {
                dst: x(0),
                src1: VReg::Imm(-1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![enc_logical_reg_n(1, 0b01, 1, 0, 31, 2), 0xd65f_03c0u32],
        ),
        (
            OpKind::AndNot {
                dst: x(0),
                src1: VReg::Imm(0x1_ffff_ffff),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            vec![enc_logical_reg_n(0, 0b01, 1, 0, 31, 2), 0xd65f_03c0u32],
        ),
        (
            OpKind::AndNot {
                dst: x(0),
                src1: VReg::Imm(-1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
            vec![
                enc_logical_reg_n(1, 0b01, 1, 0, 31, 2),
                enc_logical_reg_n(1, 0b11, 0, 31, 0, 0),
                0xd65f_03c0u32,
            ],
        ),
        (
            OpKind::AndNot {
                dst: x(0),
                src1: VReg::Imm(0x1_ffff_ffff),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W32,
                flags: FlagUpdate::All,
            },
            vec![
                enc_logical_reg_n(0, 0b01, 1, 0, 31, 2),
                enc_logical_reg_n(0, 0b11, 0, 31, 0, 0),
                0xd65f_03c0u32,
            ],
        ),
    ];

    for (op, expected_words) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, op);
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
fn lowers_andnot_all_ones_left_imm_extended_as_add_mvn_or_flags() {
    let cases = [
        (
            OpKind::AndNot {
                dst: x(0),
                src1: VReg::Imm(-1),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Uxtw,
                    shift: 0,
                },
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![
                enc_bitfield_regs(1, 0b10, 0, 31, 2, 0),
                enc_logical_reg_n(1, 0b01, 1, 0, 31, 0),
                0xd65f_03c0u32,
            ],
        ),
        (
            OpKind::AndNot {
                dst: x(0),
                src1: VReg::Imm(0x1_ffff_ffff),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Uxtb,
                    shift: 1,
                },
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            vec![
                enc_bitfield_regs(0, 0b10, 31, 7, 2, 0),
                enc_logical_reg_n(0, 0b01, 1, 0, 31, 0),
                0xd65f_03c0u32,
            ],
        ),
        (
            OpKind::AndNot {
                dst: x(0),
                src1: VReg::Imm(-1),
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
                enc_logical_reg_n(1, 0b01, 1, 0, 31, 0),
                enc_logical_reg_n(1, 0b11, 0, 31, 0, 0),
                0xd65f_03c0u32,
            ],
        ),
        (
            OpKind::AndNot {
                dst: x(0),
                src1: VReg::Imm(0x1_ffff_ffff),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Sxtb,
                    shift: 1,
                },
                width: OpWidth::W32,
                flags: FlagUpdate::All,
            },
            vec![
                enc_bitfield_regs(0, 0b00, 31, 7, 2, 0),
                enc_logical_reg_n(0, 0b01, 1, 0, 31, 0),
                enc_logical_reg_n(0, 0b11, 0, 31, 0, 0),
                0xd65f_03c0u32,
            ],
        ),
    ];

    for (op, expected_words) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, op);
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
fn lowers_orr_all_ones_left_imm_reg_as_movn_or_flags() {
    let cases = [
        (
            OpKind::Or {
                dst: x(0),
                src1: VReg::Imm(-1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![enc_mov_wide(1, 0b00, 0, 0, 0), 0xd65f_03c0u32],
        ),
        (
            OpKind::Or {
                dst: x(0),
                src1: VReg::Imm(0x1_ffff_ffff),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            vec![enc_mov_wide(0, 0b00, 0, 0, 0), 0xd65f_03c0u32],
        ),
        (
            OpKind::Or {
                dst: x(0),
                src1: VReg::Imm(-1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
            vec![
                enc_mov_wide(1, 0b00, 0, 0, 0),
                enc_logical_reg_n(1, 0b11, 0, 31, 0, 0),
                0xd65f_03c0u32,
            ],
        ),
        (
            OpKind::Or {
                dst: x(0),
                src1: VReg::Imm(0x1_ffff_ffff),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W32,
                flags: FlagUpdate::All,
            },
            vec![
                enc_mov_wide(0, 0b00, 0, 0, 0),
                enc_logical_reg_n(0, 0b11, 0, 31, 0, 0),
                0xd65f_03c0u32,
            ],
        ),
    ];

    for (op, expected_words) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, op);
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
fn lowers_orr_all_ones_left_imm_extended_as_movn_or_flags() {
    let cases = [
        (
            OpKind::Or {
                dst: x(0),
                src1: VReg::Imm(-1),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Uxtw,
                    shift: 0,
                },
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![enc_mov_wide(1, 0b00, 0, 0, 0), 0xd65f_03c0u32],
        ),
        (
            OpKind::Or {
                dst: x(0),
                src1: VReg::Imm(0x1_ffff_ffff),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Uxtb,
                    shift: 1,
                },
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            vec![enc_mov_wide(0, 0b00, 0, 0, 0), 0xd65f_03c0u32],
        ),
        (
            OpKind::Or {
                dst: x(0),
                src1: VReg::Imm(-1),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Sxtw,
                    shift: 2,
                },
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
            vec![
                enc_mov_wide(1, 0b00, 0, 0, 0),
                enc_logical_reg_n(1, 0b11, 0, 31, 0, 0),
                0xd65f_03c0u32,
            ],
        ),
        (
            OpKind::Or {
                dst: x(0),
                src1: VReg::Imm(0x1_ffff_ffff),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Sxtb,
                    shift: 1,
                },
                width: OpWidth::W32,
                flags: FlagUpdate::All,
            },
            vec![
                enc_mov_wide(0, 0b00, 0, 0, 0),
                enc_logical_reg_n(0, 0b11, 0, 31, 0, 0),
                0xd65f_03c0u32,
            ],
        ),
    ];

    for (op, expected_words) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, op);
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
fn lowers_xor_all_ones_left_imm_reg_as_eon_or_flags() {
    let cases = [
        (
            OpKind::Xor {
                dst: x(0),
                src1: VReg::Imm(-1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![enc_logical_reg_n(1, 0b10, 1, 0, 31, 2), 0xd65f_03c0u32],
        ),
        (
            OpKind::Xor {
                dst: x(0),
                src1: VReg::Imm(0x1_ffff_ffff),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            vec![enc_logical_reg_n(0, 0b10, 1, 0, 31, 2), 0xd65f_03c0u32],
        ),
        (
            OpKind::Xor {
                dst: x(0),
                src1: VReg::Imm(-1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
            vec![
                enc_logical_reg_n(1, 0b10, 1, 0, 31, 2),
                enc_logical_reg_n(1, 0b11, 0, 31, 0, 0),
                0xd65f_03c0u32,
            ],
        ),
        (
            OpKind::Xor {
                dst: x(0),
                src1: VReg::Imm(0x1_ffff_ffff),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W32,
                flags: FlagUpdate::All,
            },
            vec![
                enc_logical_reg_n(0, 0b10, 1, 0, 31, 2),
                enc_logical_reg_n(0, 0b11, 0, 31, 0, 0),
                0xd65f_03c0u32,
            ],
        ),
    ];

    for (op, expected_words) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, op);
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
fn lowers_xor_all_ones_left_imm_extended_as_add_eon_or_flags() {
    let cases = [
        (
            OpKind::Xor {
                dst: x(0),
                src1: VReg::Imm(-1),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Uxtw,
                    shift: 0,
                },
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![
                enc_bitfield_regs(1, 0b10, 0, 31, 2, 0),
                enc_logical_reg_n(1, 0b10, 1, 0, 31, 0),
                0xd65f_03c0u32,
            ],
        ),
        (
            OpKind::Xor {
                dst: x(0),
                src1: VReg::Imm(0x1_ffff_ffff),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Uxtb,
                    shift: 1,
                },
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            vec![
                enc_bitfield_regs(0, 0b10, 31, 7, 2, 0),
                enc_logical_reg_n(0, 0b10, 1, 0, 31, 0),
                0xd65f_03c0u32,
            ],
        ),
        (
            OpKind::Xor {
                dst: x(0),
                src1: VReg::Imm(-1),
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
                enc_logical_reg_n(1, 0b10, 1, 0, 31, 0),
                enc_logical_reg_n(1, 0b11, 0, 31, 0, 0),
                0xd65f_03c0u32,
            ],
        ),
        (
            OpKind::Xor {
                dst: x(0),
                src1: VReg::Imm(0x1_ffff_ffff),
                src2: SrcOperand::Extended {
                    reg: x(2),
                    extend: ExtendOp::Sxtb,
                    shift: 1,
                },
                width: OpWidth::W32,
                flags: FlagUpdate::All,
            },
            vec![
                enc_bitfield_regs(0, 0b00, 31, 7, 2, 0),
                enc_logical_reg_n(0, 0b10, 1, 0, 31, 0),
                enc_logical_reg_n(0, 0b11, 0, 31, 0, 0),
                0xd65f_03c0u32,
            ],
        ),
    ];

    for (op, expected_words) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, op);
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
fn lowers_orr_x_zero_imm_as_mov_reg() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Or {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(0),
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
fn lowers_logical_same_sources_as_mov_or_noop() {
    let cases = [
        (
            OpKind::And {
                dst: x(0),
                src1: x(1),
                src2: SrcOperand::Reg(x(1)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![enc_mov_reg(1, 0, 1), 0xd65f_03c0u32],
        ),
        (
            OpKind::Or {
                dst: x(0),
                src1: x(1),
                src2: SrcOperand::Reg(x(1)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![enc_mov_reg(1, 0, 1), 0xd65f_03c0u32],
        ),
        (
            OpKind::And {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Reg(x(0)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![0xd65f_03c0u32],
        ),
        (
            OpKind::Or {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Reg(x(0)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            vec![enc_mov_reg(0, 0, 0), 0xd65f_03c0u32],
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
