use super::*;

#[test]
fn lowers_ands_x_zero_imm_as_ands_zero_regs() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::And {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(0),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_logical_reg_n(1, 0b11, 0, 0, 31, 31).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_test_x_zero_imm_as_ands_zero_regs() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Test {
            src1: x(1),
            src2: SrcOperand::Imm(0),
            width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_logical_reg_n(1, 0b11, 0, 31, 31, 31).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_test_zero_imm_operand_as_ands_zero_regs() {
    let cases = [
        (
            OpKind::Test {
                src1: VReg::Imm(0),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W64,
            },
            enc_logical_reg_n(1, 0b11, 0, 31, 31, 31),
        ),
        (
            OpKind::Test {
                src1: VReg::Imm(0x1_0000_0000),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W32,
            },
            enc_logical_reg_n(0, 0b11, 0, 31, 31, 31),
        ),
        (
            OpKind::Test {
                src1: x(1),
                src2: SrcOperand::Imm(0x100),
                width: OpWidth::W8,
            },
            enc_logical_reg_n(0, 0b11, 0, 31, 31, 31),
        ),
        (
            OpKind::Test {
                src1: VReg::Imm(0),
                src2: SrcOperand::Shifted {
                    reg: x(2),
                    shift: ShiftOp::Ror,
                    amount: 4,
                },
                width: OpWidth::W16,
            },
            enc_logical_reg_n(0, 0b11, 0, 31, 31, 31),
        ),
    ];

    for (kind, expected_word) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, kind);
        builder.set_terminator(Terminator::Return { values: vec![] });
        let func = builder.finish();

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&func).unwrap();
        let code = lowerer.finalize().unwrap();

        let mut expected = Vec::new();
        expected.extend_from_slice(&expected_word.to_le_bytes());
        expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
        assert_eq!(code, expected);
    }
}
#[test]
fn lowers_test_all_ones_left_imm_reg_as_self_ands() {
    let cases = [
        (
            OpKind::Test {
                src1: VReg::Imm(-1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W64,
            },
            enc_logical_reg_n(1, 0b11, 0, 31, 2, 2),
        ),
        (
            OpKind::Test {
                src1: VReg::Imm(0x1_ffff_ffff),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W32,
            },
            enc_logical_reg_n(0, 0b11, 0, 31, 2, 2),
        ),
    ];

    for (kind, expected_word) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, kind);
        builder.set_terminator(Terminator::Return { values: vec![] });
        let func = builder.finish();

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&func).unwrap();
        let code = lowerer.finalize().unwrap();

        let mut expected = Vec::new();
        expected.extend_from_slice(&expected_word.to_le_bytes());
        expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
        assert_eq!(code, expected);
    }
}
#[test]
fn lowers_andnot_x_zero_imm_as_mov_reg() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::AndNot {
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
fn lowers_andnot_x_all_ones_imm_as_movz_zero() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::AndNot {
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
    expected.extend_from_slice(&enc_mov_wide(1, 0b10, 0, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_bics_w8_imm_with_flags_as_and_uxtb_ands_when_sign_clear() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::AndNot {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(0xf0),
            width: OpWidth::W8,
            flags: FlagUpdate::All,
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
    expected.extend_from_slice(&enc_logical_reg_n(0, 0b11, 0, 31, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_orrs_x_reg_with_flags_as_orr_ands() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Or {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Reg(x(2)),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_logical_reg_n(1, 0b01, 0, 0, 1, 2).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg_n(1, 0b11, 0, 31, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_eors_w_reg_with_flags_as_eor_ands() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Xor {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Reg(x(2)),
            width: OpWidth::W32,
            flags: FlagUpdate::All,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_logical_reg_n(0, 0b10, 0, 0, 1, 2).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg_n(0, 0b11, 0, 31, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_ands_w_low_mask_imm_to_zero_reg_for_virtual_dst() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::And {
            dst: VReg::virt(0),
            src1: x(1),
            src2: SrcOperand::Imm(0x1f),
            width: OpWidth::W32,
            flags: FlagUpdate::All,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_logical_imm(0, 0b11, 0, 0, 4, 31, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_or_x_non_contiguous_imm_with_destination_scratch() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Or {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(0x55),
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
    expected.extend_from_slice(&enc_mov_wide(1, 0b10, 0, 0x55, 0).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg(1, 0b01, 0, 1, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_andnot_x_unencodable_inverse_imm_with_destination_scratch() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::AndNot {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm64(!0x55_i64),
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
    expected.extend_from_slice(&enc_mov_wide(1, 0b10, 0, 0x55, 0).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg(1, 0b00, 0, 1, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_ands_x_non_contiguous_imm_with_destination_scratch() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::And {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(0x55),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_mov_wide(1, 0b10, 0, 0x55, 0).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg_n(1, 0b11, 0, 0, 1, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_or_w8_non_contiguous_imm_with_destination_scratch() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Or {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(0x5a),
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
    expected.extend_from_slice(&enc_mov_wide(0, 0b10, 0, 0x5a, 0).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg(0, 0b01, 0, 1, 0).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 7, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_andnot_w16_unencodable_inverse_imm_with_destination_scratch() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::AndNot {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm64(!0x5a_i64),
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
    expected.extend_from_slice(&enc_mov_wide(0, 0b10, 0, 0x5a, 0).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg(0, 0b00, 0, 1, 0).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 15, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_ands_w8_non_contiguous_imm_with_destination_scratch() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::And {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(0x5a),
            width: OpWidth::W8,
            flags: FlagUpdate::All,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_mov_wide(0, 0b10, 0, 0x5a, 0).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg(0, 0b00, 0, 1, 0).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 7, 0, 0).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg_n(0, 0b11, 0, 31, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_orr_x_sparse_imm_in_place_as_logical_imms() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Or {
            dst: x(1),
            src1: x(1),
            src2: SrcOperand::Imm(0x5),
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
    expected.extend_from_slice(&enc_logical_imm(1, 0b01, 1, 0, 0, 1, 1).to_le_bytes());
    expected.extend_from_slice(&enc_logical_imm(1, 0b01, 1, 62, 0, 1, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_xors_w_sparse_imm_in_place_as_logical_imms_and_tst() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Xor {
            dst: x(0),
            src1: x(0),
            src2: SrcOperand::Imm(0x21),
            width: OpWidth::W32,
            flags: FlagUpdate::All,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_logical_imm(0, 0b10, 0, 0, 0, 0, 0).to_le_bytes());
    expected.extend_from_slice(&enc_logical_imm(0, 0b10, 0, 27, 0, 0, 0).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg_n(0, 0b11, 0, 31, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_and_x_sparse_clear_imm_in_place_as_logical_imms() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::And {
            dst: x(1),
            src1: x(1),
            src2: SrcOperand::Imm64(!0x5),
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
    expected.extend_from_slice(&enc_logical_imm(1, 0b00, 1, 63, 62, 1, 1).to_le_bytes());
    expected.extend_from_slice(&enc_logical_imm(1, 0b00, 1, 61, 62, 1, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_ands_w_sparse_clear_imm_in_place_as_logical_imms() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::And {
            dst: x(0),
            src1: x(0),
            src2: SrcOperand::Imm(!0x21),
            width: OpWidth::W32,
            flags: FlagUpdate::All,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_logical_imm(0, 0b11, 0, 31, 30, 0, 0).to_le_bytes());
    expected.extend_from_slice(&enc_logical_imm(0, 0b11, 0, 26, 30, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_orr_w8_sparse_imm_in_place_as_logical_imms_and_uxtb() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Or {
            dst: x(1),
            src1: x(1),
            src2: SrcOperand::Imm(0x5),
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
    expected.extend_from_slice(&enc_logical_imm(0, 0b01, 0, 0, 0, 1, 1).to_le_bytes());
    expected.extend_from_slice(&enc_logical_imm(0, 0b01, 0, 30, 0, 1, 1).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 7, 1, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_xor_w16_sparse_imm_in_place_as_logical_imms_and_uxth() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Xor {
            dst: x(1),
            src1: x(1),
            src2: SrcOperand::Imm(0x21),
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
    expected.extend_from_slice(&enc_logical_imm(0, 0b10, 0, 0, 0, 1, 1).to_le_bytes());
    expected.extend_from_slice(&enc_logical_imm(0, 0b10, 0, 27, 0, 1, 1).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 15, 1, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_and_w16_sparse_clear_imm_in_place_as_logical_imms_and_uxth() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::And {
            dst: x(1),
            src1: x(1),
            src2: SrcOperand::Imm(!0x5),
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
    expected.extend_from_slice(&enc_logical_imm(0, 0b00, 0, 31, 30, 1, 1).to_le_bytes());
    expected.extend_from_slice(&enc_logical_imm(0, 0b00, 0, 29, 30, 1, 1).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 15, 1, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_same_width_extend_as_mov_or_noop() {
    let extend_cases = [
        (
            OpKind::ZeroExtend {
                dst: x(0),
                src: x(0),
                from_width: OpWidth::W64,
                to_width: OpWidth::W64,
            },
            vec![0xd65f_03c0u32],
        ),
        (
            OpKind::SignExtend {
                dst: x(0),
                src: x(0),
                from_width: OpWidth::W64,
                to_width: OpWidth::W64,
            },
            vec![0xd65f_03c0u32],
        ),
        (
            OpKind::ZeroExtend {
                dst: x(0),
                src: x(0),
                from_width: OpWidth::W32,
                to_width: OpWidth::W32,
            },
            vec![enc_mov_reg(0, 0, 0), 0xd65f_03c0u32],
        ),
        (
            OpKind::SignExtend {
                dst: x(0),
                src: x(1),
                from_width: OpWidth::W64,
                to_width: OpWidth::W64,
            },
            vec![enc_mov_reg(1, 0, 1), 0xd65f_03c0u32],
        ),
    ];

    for (op, expected_words) in extend_cases {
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
fn lowers_masked_carry_xor_as_cfinv() {
    let code = lower_ops_with_flagm_features(vec![masked_carry_xor_op()], true, true);

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_flagm(0b000).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_masked_carry_xor_without_flagm_via_sysreg_fallback() {
    let code = lower_ops_with_flagm_features(vec![masked_carry_xor_op()], false, false);

    assert!(!code_has_flagm(&code, 0b000));
    for nzcv in 0_u8..16 {
        let (out, out_nzcv, sp) = run_aarch64_code(&code, &[(16, 0x1616_1616_1616_1616)], nzcv);
        assert_eq!(out_nzcv, nzcv ^ 0b0010, "NZCV {nzcv:#06b}");
        assert_eq!(out[16], 0x1616_1616_1616_1616, "x16 preserved");
        assert_eq!(sp, 0x8000, "stack restored");
    }
}
