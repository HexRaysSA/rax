use super::*;

#[test]
fn lowers_mulu_w8_as_mul_uxtb() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulU {
            dst_lo: x(0),
            dst_hi: None,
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
    expected.extend_from_slice(&enc_dp3_regs(0, 0b000, 0, 0, 1, 2, 31).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 7, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_muls_w16_as_mul_uxth() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulS {
            dst_lo: x(0),
            dst_hi: None,
            src1: x(1),
            src2: SrcOperand::Reg(x(2)),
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
    expected.extend_from_slice(&enc_dp3_regs(0, 0b000, 0, 0, 1, 2, 31).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 15, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulu_x_imm_zero_as_movz() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulU {
            dst_lo: x(0),
            dst_hi: None,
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
fn lowers_muls_w16_imm_zero_as_movz() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulS {
            dst_lo: x(0),
            dst_hi: None,
            src1: x(1),
            src2: SrcOperand::Imm64(0),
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
    expected.extend_from_slice(&enc_mov_wide(0, 0b10, 0, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mul_zero_source_reg_as_movz() {
    let cases = [
        (
            OpKind::MulU {
                dst_lo: x(0),
                dst_hi: None,
                src1: x(1),
                src2: SrcOperand::Reg(VReg::Imm(0)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            enc_mov_wide(1, 0b10, 0, 0, 0),
        ),
        (
            OpKind::MulS {
                dst_lo: x(0),
                dst_hi: None,
                src1: x(1),
                src2: SrcOperand::Reg(VReg::Imm(0)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            enc_mov_wide(0, 0b10, 0, 0, 0),
        ),
    ];

    for (kind, movz) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, kind);
        builder.set_terminator(Terminator::Return { values: vec![] });
        let func = builder.finish();

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&func).unwrap();
        let code = lowerer.finalize().unwrap();

        let mut expected = Vec::new();
        expected.extend_from_slice(&movz.to_le_bytes());
        expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
        assert_eq!(code, expected);
    }
}
#[test]
fn lowers_mulu_w_imm_masked_zero_as_movz() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulU {
            dst_lo: x(0),
            dst_hi: None,
            src1: x(1),
            src2: SrcOperand::Imm64(0x1_0000_0000),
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
    expected.extend_from_slice(&enc_mov_wide(0, 0b10, 0, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulu_x_imm_one_as_mov() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulU {
            dst_lo: x(0),
            dst_hi: None,
            src1: x(1),
            src2: SrcOperand::Imm(1),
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
fn lowers_mul_x_imm_one_same_reg_as_noop() {
    let cases = [
        OpKind::MulU {
            dst_lo: x(0),
            dst_hi: None,
            src1: x(0),
            src2: SrcOperand::Imm(1),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
        OpKind::MulS {
            dst_lo: x(0),
            dst_hi: None,
            src1: VReg::Imm(1),
            src2: SrcOperand::Reg(x(0)),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    ];

    for kind in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, kind);
        builder.set_terminator(Terminator::Return { values: vec![] });
        let func = builder.finish();

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&func).unwrap();
        let code = lowerer.finalize().unwrap();

        let mut expected = Vec::new();
        expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
        assert_eq!(code, expected);
    }
}
#[test]
fn lowers_mul_w_imm_one_same_reg_as_self_mov_zero_ext() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulU {
            dst_lo: x(0),
            dst_hi: None,
            src1: x(0),
            src2: SrcOperand::Imm(1),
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
fn lowers_muls_w8_imm_one_as_mov_uxtb() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulS {
            dst_lo: x(0),
            dst_hi: None,
            src1: x(1),
            src2: SrcOperand::Imm64(1),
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
    expected.extend_from_slice(&enc_mov_reg(0, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 7, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulu_w8_imm_masked_one_as_mov_uxtb() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulU {
            dst_lo: x(0),
            dst_hi: None,
            src1: x(1),
            src2: SrcOperand::Imm64(0x101),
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
    expected.extend_from_slice(&enc_mov_reg(0, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 7, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulu_x_imm_power_of_two_as_lsl() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulU {
            dst_lo: x(0),
            dst_hi: None,
            src1: x(1),
            src2: SrcOperand::Imm(8),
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
    expected.extend_from_slice(&enc_bitfield(1, 0b10, 61, 60).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulu_x_left_imm_power_of_two_as_lsl() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulU {
            dst_lo: x(0),
            dst_hi: None,
            src1: VReg::Imm(8),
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
    expected.extend_from_slice(&enc_bitfield(1, 0b10, 61, 60).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_muls_w16_imm_masked_power_of_two_as_lsl_uxth() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulS {
            dst_lo: x(0),
            dst_hi: None,
            src1: x(1),
            src2: SrcOperand::Imm64(0x1_0008),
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
    expected.extend_from_slice(&enc_bitfield(0, 0b10, 29, 12).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulu_x_imm_neg_one_as_neg() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulU {
            dst_lo: x(0),
            dst_hi: None,
            src1: x(1),
            src2: SrcOperand::Imm(-1),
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
    expected.extend_from_slice(&enc_addsub_shift_regs(1, 1, 0, 0, 0, 0, 31, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_muls_w16_imm_neg_one_as_neg_uxth() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulS {
            dst_lo: x(0),
            dst_hi: None,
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
    expected.extend_from_slice(&enc_addsub_shift_regs(0, 1, 0, 0, 0, 0, 31, 1).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 15, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulu_w16_imm_masked_neg_one_as_neg_uxth() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulU {
            dst_lo: x(0),
            dst_hi: None,
            src1: x(1),
            src2: SrcOperand::Imm64(0x1_ffff),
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
    expected.extend_from_slice(&enc_addsub_shift_regs(0, 1, 0, 0, 0, 0, 31, 1).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 15, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulu_x_general_imm_runtime() {
    let src = 0x1020_3040_5060_7080;
    let imm = 0x1234_5678_9abc_def0_u64 as i64;
    let code = lower_single_op(OpKind::MulU {
        dst_lo: x(0),
        dst_hi: None,
        src1: x(1),
        src2: SrcOperand::Imm64(imm),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    });

    let old_nzcv = 0b1010;
    let (out, out_nzcv, sp) =
        run_aarch64_code(&code, &[(1, src), (16, 0x1616_1616_1616_1616)], old_nzcv);

    assert_eq!(out[0], ref_mul(src, imm as u64, false, OpWidth::W64));
    assert_eq!(out[1], src);
    assert_eq!(out[16], 0x1616_1616_1616_1616);
    assert_eq!(out_nzcv, old_nzcv);
    assert_eq!(sp, 0x8000);
}
#[test]
fn lowers_muls_w8_general_imm_runtime() {
    let src = 0xaa55_aa55_aa55_0091;
    let imm = -7;
    let code = lower_single_op(OpKind::MulS {
        dst_lo: x(0),
        dst_hi: None,
        src1: x(16),
        src2: SrcOperand::Imm(imm),
        width: OpWidth::W8,
        flags: FlagUpdate::None,
    });

    let old_nzcv = 0b0101;
    let (out, out_nzcv, sp) =
        run_aarch64_code(&code, &[(16, src), (17, 0x1717_1717_1717_1717)], old_nzcv);

    assert_eq!(out[0], ref_mul(src, imm as u64, true, OpWidth::W8));
    assert_eq!(out[16], src);
    assert_eq!(out[17], 0x1717_1717_1717_1717);
    assert_eq!(out_nzcv, old_nzcv);
    assert_eq!(sp, 0x8000);
}
#[test]
fn lowers_muladd_w8_as_madd_uxtb() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulAdd {
            dst: x(0),
            acc: x(3),
            src1: x(1),
            src2: x(2),
            width: OpWidth::W8,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_dp3_regs(0, 0b000, 0, 0, 1, 2, 3).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 7, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulsub_w16_as_msub_uxth() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulSub {
            dst: x(0),
            acc: x(3),
            src1: x(1),
            src2: x(2),
            width: OpWidth::W16,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_dp3_regs(0, 0b000, 1, 0, 1, 2, 3).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 15, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_muladd_x_imm_one_as_add() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulAdd {
            dst: x(0),
            acc: x(3),
            src1: VReg::Imm(1),
            src2: x(1),
            width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_addsub_shift_regs(1, 0, 0, 0, 0, 0, 3, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulsub_w16_imm_one_as_sub_uxth() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulSub {
            dst: x(0),
            acc: x(3),
            src1: x(1),
            src2: VReg::Imm(1),
            width: OpWidth::W16,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_addsub_shift_regs(0, 1, 0, 0, 0, 0, 3, 1).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 15, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_muladd_x_imm_neg_one_as_sub() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulAdd {
            dst: x(0),
            acc: x(3),
            src1: VReg::Imm(-1),
            src2: x(1),
            width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_addsub_shift_regs(1, 1, 0, 0, 0, 0, 3, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulsub_w8_imm_neg_one_as_add_uxtb() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulSub {
            dst: x(0),
            acc: x(3),
            src1: x(1),
            src2: VReg::Imm(-1),
            width: OpWidth::W8,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_addsub_shift_regs(0, 0, 0, 0, 0, 0, 3, 1).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 7, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulacc_masked_identity_imms_as_addsub() {
    let cases = [
        (
            OpKind::MulAdd {
                dst: x(0),
                acc: x(3),
                src1: VReg::Imm(0x1_0001),
                src2: x(1),
                width: OpWidth::W16,
            },
            enc_addsub_shift_regs(0, 0, 0, 0, 0, 0, 3, 1),
            enc_bitfield_regs(0, 0b10, 0, 15, 0, 0),
        ),
        (
            OpKind::MulSub {
                dst: x(0),
                acc: x(3),
                src1: x(1),
                src2: VReg::Imm(0x1ff),
                width: OpWidth::W8,
            },
            enc_addsub_shift_regs(0, 0, 0, 0, 0, 0, 3, 1),
            enc_bitfield_regs(0, 0b10, 0, 7, 0, 0),
        ),
    ];

    for (kind, addsub, mask) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, kind);
        builder.set_terminator(Terminator::Return { values: vec![] });
        let func = builder.finish();

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&func).unwrap();
        let code = lowerer.finalize().unwrap();

        let mut expected = Vec::new();
        expected.extend_from_slice(&addsub.to_le_bytes());
        expected.extend_from_slice(&mask.to_le_bytes());
        expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
        assert_eq!(code, expected);
    }
}
#[test]
fn lowers_muladd_x_imm_zero_as_acc_mov() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulAdd {
            dst: x(0),
            acc: x(3),
            src1: VReg::Imm(0),
            src2: x(1),
            width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_mov_reg(1, 0, 3).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulsub_w16_imm_masked_zero_as_acc_uxth() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulSub {
            dst: x(0),
            acc: x(3),
            src1: x(1),
            src2: VReg::Imm(0x1_0000),
            width: OpWidth::W16,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 15, 3, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_muladd_x_two_imms_negative_product_as_sub_imm() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulAdd {
            dst: x(0),
            acc: x(3),
            src1: VReg::Imm(-3),
            src2: VReg::Imm(5),
            width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_addsub_imm_regs(1, 1, 0, 0, 15, 0, 3).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulsub_w8_two_imms_wrapping_zero_product_as_acc_uxtb() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulSub {
            dst: x(0),
            acc: x(3),
            src1: VReg::Imm(16),
            src2: VReg::Imm(16),
            width: OpWidth::W8,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 7, 3, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulu_x_two_imms_as_mov() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulU {
            dst_lo: x(0),
            dst_hi: None,
            src1: VReg::Imm(7),
            src2: SrcOperand::Imm(9),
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
    expected.extend_from_slice(&enc_mov_wide(1, 0b10, 0, 63, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_muls_w_two_imms_negative_product_as_movn() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulS {
            dst_lo: x(0),
            dst_hi: None,
            src1: VReg::Imm(-3),
            src2: SrcOperand::Imm(5),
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
    expected.extend_from_slice(&enc_mov_wide(0, 0b00, 0, 0xe, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulu_full_width_when_low_aliases_src1_as_high_then_low() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulU {
            dst_lo: x(1),
            dst_hi: Some(x(0)),
            src1: x(1),
            src2: SrcOperand::Reg(x(2)),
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
    expected.extend_from_slice(&enc_dp3_regs(1, 0b110, 0, 0, 1, 2, 31).to_le_bytes());
    expected.extend_from_slice(&enc_dp3_regs(1, 0b000, 0, 1, 1, 2, 31).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_muls_full_width_when_low_aliases_src2_as_high_then_low() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulS {
            dst_lo: x(2),
            dst_hi: Some(x(0)),
            src1: x(1),
            src2: SrcOperand::Reg(x(2)),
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
    expected.extend_from_slice(&enc_dp3_regs(1, 0b010, 0, 0, 1, 2, 31).to_le_bytes());
    expected.extend_from_slice(&enc_dp3_regs(1, 0b000, 0, 2, 1, 2, 31).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulu_full_width_when_high_aliases_src1_as_low_then_high() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulU {
            dst_lo: x(0),
            dst_hi: Some(x(1)),
            src1: x(1),
            src2: SrcOperand::Reg(x(2)),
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
    expected.extend_from_slice(&enc_dp3_regs(1, 0b000, 0, 0, 1, 2, 31).to_le_bytes());
    expected.extend_from_slice(&enc_dp3_regs(1, 0b110, 0, 1, 1, 2, 31).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_mulu_full_width_zero_source_when_outputs_alias_sources() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulU {
            dst_lo: x(1),
            dst_hi: Some(x(2)),
            src1: x(1),
            src2: SrcOperand::Reg(VReg::Imm(0)),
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
    expected.extend_from_slice(&enc_mov_wide(1, 0b10, 0, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_mov_wide(1, 0b10, 0, 0, 2).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_muls_full_width_two_imms_as_movn_pair() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::MulS {
            dst_lo: x(0),
            dst_hi: Some(x(3)),
            src1: VReg::Imm(-2),
            src2: SrcOperand::Imm64(3),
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
    expected.extend_from_slice(&enc_mov_wide(1, 0b00, 0, 5, 0).to_le_bytes());
    expected.extend_from_slice(&enc_mov_wide(1, 0b00, 0, 0, 3).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_full_width_multiply_when_both_outputs_alias_sources() {
    assert_full_width_mul_lowering(
        "mulu_full_width_outputs_alias_sources",
        false,
        1,
        2,
        1,
        2,
        0xffff_0000_0000_0101,
        0x0002_0000_0000_0011,
    );
    assert_full_width_mul_lowering(
        "muls_full_width_outputs_alias_sources",
        true,
        2,
        1,
        1,
        2,
        0xffff_ffff_ffff_f123,
        0x0000_0000_0000_1357,
    );
}
#[test]
fn lowers_sub64_full_multiply_with_all_architectural_alias_topologies() {
    assert_sub64_full_mul_lowering(
        "mulu_w32_outputs_alias_both_sources",
        false,
        OpWidth::W32,
        1,
        2,
        1,
        2,
        0xffff_ffff,
        0x8000_0003,
    );
    assert_sub64_full_mul_lowering(
        "muls_w32_high_aliases_lhs",
        true,
        OpWidth::W32,
        3,
        1,
        1,
        2,
        0x8000_0001,
        7,
    );
    assert_sub64_full_mul_lowering(
        "mulu_w32_shared_mulx_destination_keeps_high_half",
        false,
        OpWidth::W32,
        1,
        1,
        1,
        2,
        0xffff_fffe,
        0x8000_0003,
    );
    assert_sub64_full_mul_lowering(
        "mulu_w16_source_aliases_implicit_high_destination",
        false,
        OpWidth::W16,
        0,
        2,
        0,
        2,
        0xaaaa_bbbb_cccc_1234,
        0xdddd_eeee_ffff_0003,
    );
    assert_sub64_full_mul_lowering(
        "muls_w16_preserves_both_destination_upper_parts",
        true,
        OpWidth::W16,
        0,
        2,
        0,
        1,
        0xaaaa_bbbb_cccc_fffd,
        0x1111_2222_3333_0004,
    );
}
#[test]
fn lowers_w64_mulx_shared_destination_as_observable_high_half() {
    assert_full_width_mul_lowering(
        "mulu_w64_shared_mulx_destination",
        false,
        1,
        1,
        1,
        2,
        0xffff_ffff_ffff_fffe,
        0x8000_0000_0000_0003,
    );
}
#[test]
fn lowers_full_width_multiply_with_immediate_source() {
    assert_full_width_mul_imm_lowering(
        "mulu_full_width_imm",
        false,
        0,
        3,
        1,
        0xffff_0000_0000_0101,
        SrcOperand::Imm64(0x0002_0000_0000_0011),
        0x0002_0000_0000_0011,
    );
    assert_full_width_mul_imm_lowering(
        "muls_full_width_negative_imm",
        true,
        0,
        3,
        1,
        0xffff_ffff_ffff_f123,
        SrcOperand::Imm(-7),
        (-7_i64) as u64,
    );
    assert_full_width_mul_imm_lowering(
        "mulu_full_width_imm_low_aliases_src1",
        false,
        1,
        0,
        1,
        0x1234_5678_9abc_def0,
        SrcOperand::Imm64(0x12345),
        0x12345,
    );
    assert_full_width_mul_imm_lowering(
        "muls_full_width_imm_high_aliases_src1",
        true,
        0,
        1,
        1,
        0xffff_ffff_ffff_f123,
        SrcOperand::Imm(-3),
        (-3_i64) as u64,
    );
}
