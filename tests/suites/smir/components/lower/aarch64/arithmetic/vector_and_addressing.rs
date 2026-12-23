use super::*;

#[test]
fn lowers_vmultiply_add52_v128_runtime() {
    const MASK52: u64 = 0x000f_ffff_ffff_ffff;

    fn ref_ifma52_lane(acc: u64, lhs: u64, rhs: u64, high: bool) -> u64 {
        let product = ((lhs & MASK52) as u128) * ((rhs & MASK52) as u128);
        let addend = if high {
            ((product >> 52) & MASK52 as u128) as u64
        } else {
            (product & MASK52 as u128) as u64
        };
        acc.wrapping_add(addend)
    }

    fn ref_ifma52(acc: (u64, u64), lhs: (u64, u64), rhs: (u64, u64), high: bool) -> (u64, u64) {
        (
            ref_ifma52_lane(acc.0, lhs.0, rhs.0, high),
            ref_ifma52_lane(acc.1, lhs.1, rhs.1, high),
        )
    }

    let acc_low = (0xffff_ffff_ffff_ff00, 0x0102_0304_0506_0708);
    let acc_high = (0x1111_2222_3333_4444, 0xffff_0000_ffff_0001);
    let alias_acc = (0x4444_3333_2222_1111, 0x8080_7070_6060_5050);
    let lhs = (0xffff_ffff_ffff_ffff, 0x000f_edcb_a987_6543);
    let rhs = (0x0012_3456_789a_bcde, 0x000f_ffff_ffff_ffff);
    let alias_rhs = (0x000f_0000_0000_0003, 0x0000_ffff_ffff_fff1);
    let code = lower_ops(vec![
        OpKind::VMultiplyAdd52 {
            dst: v(0),
            acc: v(1),
            src1: v(2),
            src2: v(3),
            mask: None,
            width: VecWidth::V128,
            high: false,
            zeroing: false,
        },
        OpKind::VMultiplyAdd52 {
            dst: v(4),
            acc: v(5),
            src1: v(2),
            src2: v(3),
            mask: None,
            width: VecWidth::V128,
            high: true,
            zeroing: false,
        },
        OpKind::VMultiplyAdd52 {
            dst: v(6),
            acc: v(6),
            src1: v(6),
            src2: v(7),
            mask: None,
            width: VecWidth::V128,
            high: true,
            zeroing: false,
        },
    ]);

    let (regs, simd, sp) = run_aarch64_code_with_regs_and_simd(
        &code,
        &[
            (13, 0x1313_1313_1313_1313),
            (14, 0x1414_1414_1414_1414),
            (15, 0x1515_1515_1515_1515),
            (16, 0x1616_1616_1616_1616),
            (17, 0x1717_1717_1717_1717),
        ],
        &[
            (1, acc_low.0, acc_low.1),
            (2, lhs.0, lhs.1),
            (3, rhs.0, rhs.1),
            (5, acc_high.0, acc_high.1),
            (6, alias_acc.0, alias_acc.1),
            (7, alias_rhs.0, alias_rhs.1),
        ],
    );

    assert_eq!(simd[0], ref_ifma52(acc_low, lhs, rhs, false));
    assert_eq!(simd[4], ref_ifma52(acc_high, lhs, rhs, true));
    assert_eq!(simd[6], ref_ifma52(alias_acc, alias_acc, alias_rhs, true));
    assert_eq!(simd[1], acc_low);
    assert_eq!(simd[2], lhs);
    assert_eq!(simd[3], rhs);
    assert_eq!(regs[13], 0x1313_1313_1313_1313);
    assert_eq!(regs[14], 0x1414_1414_1414_1414);
    assert_eq!(regs[15], 0x1515_1515_1515_1515);
    assert_eq!(regs[16], 0x1616_1616_1616_1616);
    assert_eq!(regs[17], 0x1717_1717_1717_1717);
    assert_eq!(sp, 0x8000);
}
#[test]
fn lowers_lea_direct_as_add_zero() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Lea {
            dst: x(0),
            addr: Address::Direct(x(1)),
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_addsub_imm_regs(1, 0, 0, 0, 0, 0, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_lea_base_positive_offset_as_add_imm() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Lea {
            dst: x(0),
            addr: Address::BaseOffset {
                base: x(1),
                offset: 0x123,
                disp_size: DispSize::Auto,
            },
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_addsub_imm_regs(1, 0, 0, 0, 0x123, 0, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_lea_base_negative_offset_as_sub_imm() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Lea {
            dst: x(0),
            addr: Address::BaseOffset {
                base: x(1),
                offset: -0x2000,
                disp_size: DispSize::Auto,
            },
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_addsub_imm_regs(1, 1, 0, 1, 2, 0, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_lea_absolute_negative_as_movn() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Lea {
            dst: x(0),
            addr: Address::Absolute(0xffff_ffff_ffff_fff1),
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_mov_wide(1, 0b00, 0, 0xe, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_lea_pcrel_negative_as_movn() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Lea {
            dst: x(0),
            addr: Address::PcRel {
                offset: -15,
                disp_size: DispSize::Auto,
                base: Some(0),
            },
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_mov_wide(1, 0b00, 0, 0xe, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_sign_extend_w8_imm_src_negative_to_x_as_movn() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::SignExtend {
            dst: x(0),
            src: VReg::Imm(0xff),
            from_width: OpWidth::W8,
            to_width: OpWidth::W64,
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
fn lowers_sign_extend_w8_imm_src_negative_to_w16_as_movz() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::SignExtend {
            dst: x(0),
            src: VReg::Imm(0x80),
            from_width: OpWidth::W8,
            to_width: OpWidth::W16,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_mov_wide(0, 0b10, 0, 0xff80, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_cmove_x_always_negative_imm_as_movn() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::CMove {
            dst: x(0),
            src: VReg::Imm(-15),
            cond: Condition::Always,
            width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_mov_wide(1, 0b00, 0, 0xe, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_cmove_w_imm_negative_as_movn_with_false_path_zero_ext() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::CMove {
            dst: x(0),
            src: VReg::Imm(-15),
            cond: Condition::Eq,
            width: OpWidth::W32,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_b_cond(1, 2).to_le_bytes());
    expected.extend_from_slice(&enc_mov_wide(0, 0b00, 0, 0xe, 0).to_le_bytes());
    expected.extend_from_slice(&enc_mov_reg(0, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_flag_setting_inc_dec_runtime() {
    assert_inc_dec_flags_lowering(
        "inc_x_preserves_set_c_and_sets_overflow",
        false,
        0,
        1,
        0x7fff_ffff_ffff_ffff,
        OpWidth::W64,
        0b0010,
    );
    assert_inc_dec_flags_lowering(
        "dec_x_preserves_clear_c_and_sets_overflow",
        true,
        0,
        1,
        0x8000_0000_0000_0000,
        OpWidth::W64,
        0b1101,
    );
    assert_inc_dec_flags_lowering(
        "inc_w_sets_zero_and_preserves_c",
        false,
        0,
        1,
        0xffff_ffff,
        OpWidth::W32,
        0b1010,
    );
    assert_inc_dec_flags_lowering(
        "dec_w_sets_negative_and_preserves_clear_c",
        true,
        0,
        1,
        0,
        OpWidth::W32,
        0b0101,
    );
    assert_inc_dec_flags_lowering(
        "inc_x_dst_aliases_src_flags",
        false,
        1,
        1,
        41,
        OpWidth::W64,
        0b0010,
    );
    assert_inc_dec_flags_lowering(
        "inc_w8_sets_overflow_and_preserves_clear_c",
        false,
        0,
        1,
        0x7f,
        OpWidth::W8,
        0b0000,
    );
    assert_inc_dec_flags_lowering(
        "inc_w8_sets_zero_and_preserves_set_c",
        false,
        0,
        1,
        0xff,
        OpWidth::W8,
        0b0010,
    );
    assert_inc_dec_flags_lowering(
        "dec_w16_sets_overflow_and_preserves_set_c",
        true,
        0,
        1,
        0x8000,
        OpWidth::W16,
        0b0010,
    );
    assert_inc_dec_flags_lowering(
        "dec_w16_dst_aliases_src_preserves_clear_c",
        true,
        1,
        1,
        0,
        OpWidth::W16,
        0b0000,
    );
}
#[test]
fn lowers_full_width_addsub_carry_with_immediate_source_runtime() {
    assert_addsub_carry_lowering(
        "adc_x_imm_carry_in_wraps_to_zero",
        false,
        true,
        x(0),
        1,
        u64::MAX,
        SrcOperand::Imm64(0),
        0,
        OpWidth::W64,
        0b0010,
    );
    assert_addsub_carry_lowering(
        "sbb_w_imm_uses_borrow",
        true,
        true,
        x(0),
        1,
        0,
        SrcOperand::Imm(1),
        1,
        OpWidth::W32,
        0b0000,
    );
    assert_addsub_carry_lowering(
        "adc_w_imm_no_flags_preserves_nzcv",
        false,
        false,
        x(1),
        1,
        0x7fff_ffff,
        SrcOperand::Imm(2),
        2,
        OpWidth::W32,
        0b1001,
    );
    assert_addsub_carry_lowering(
        "sbb_x_imm_neg_one_virtual_dst_sets_flags",
        true,
        true,
        VReg::virt(0),
        1,
        0x10,
        SrcOperand::Imm64(-1),
        u64::MAX,
        OpWidth::W64,
        0b0010,
    );
    assert_addsub_carry_lowering(
        "adc_x_imm_sign_bit_sets_negative",
        false,
        true,
        x(0),
        1,
        0,
        SrcOperand::Imm64(i64::MIN),
        0x8000_0000_0000_0000,
        OpWidth::W64,
        0b0000,
    );
}
#[test]
fn lowers_x86_w16_single_result_signed_multiply_partial_write_alias_matrix() {
    let reg = |index: u8| match index {
        0 => x86(X86Reg::Rax),
        1 => x86(X86Reg::Rcx),
        2 => x86(X86Reg::Rdx),
        3 => x86(X86Reg::Rbx),
        _ => unreachable!("unexpected test register x{index}"),
    };
    let initial = [
        0xaaaa_bbbb_cccc_fffe,
        0x1111_2222_3333_7fff,
        0xdddd_eeee_ffff_0002,
        0xbbbb_cccc_dddd_0003,
    ];
    let cases = [
        (
            "destructive-reg-nf",
            0,
            0,
            SrcOperand::Reg(reg(3)),
            initial[3],
            FlagUpdate::None,
        ),
        (
            "ndd-dst-aliases-src2-nf",
            3,
            0,
            SrcOperand::Reg(reg(3)),
            initial[3],
            FlagUpdate::None,
        ),
        (
            "independent-imm16-nf",
            1,
            2,
            SrcOperand::Imm(0x1234),
            0x1234,
            FlagUpdate::None,
        ),
        (
            "destructive-reg-flags",
            0,
            0,
            SrcOperand::Reg(reg(3)),
            initial[3],
            FlagUpdate::All,
        ),
        (
            "destructive-imm-overflow-flags",
            1,
            1,
            SrcOperand::Imm(2),
            2,
            FlagUpdate::All,
        ),
    ];
    let sentinels = [
        (16, 0x1616_1616_1616_1616),
        (17, 0x1717_1717_1717_1717),
        (15, 0x1515_1515_1515_1515),
        (14, 0x1414_1414_1414_1414),
        (13, 0x1313_1313_1313_1313),
        (12, 0x1212_1212_1212_1212),
    ];

    for (label, dst, src1, src2, src2_value, flags) in cases {
        let code = lower_single_op(OpKind::MulS {
            dst_lo: reg(dst),
            dst_hi: None,
            src1: reg(src1),
            src2,
            width: OpWidth::W16,
            flags,
        });
        let low = ref_mul(initial[src1 as usize], src2_value, true, OpWidth::W16);
        let expected = (initial[dst as usize] & !0xffff) | low;
        let old_nzcv = 0b1011;
        let expected_nzcv = if flags.updates_any() {
            expected_mul_nzcv(initial[src1 as usize], src2_value, true, OpWidth::W16)
        } else {
            old_nzcv
        };
        let mut regs = sentinels.to_vec();
        regs.extend(
            initial
                .iter()
                .enumerate()
                .map(|(index, value)| (index as u8, *value)),
        );
        let (out, out_nzcv, sp) = run_aarch64_code(&code, &regs, old_nzcv);

        assert_eq!(out[dst as usize], expected, "{label}: result");
        for index in 0..4 {
            if index != dst {
                assert_eq!(
                    out[index as usize], initial[index as usize],
                    "{label}: x{index} preserved"
                );
            }
        }
        for (index, value) in sentinels {
            assert_eq!(out[index as usize], value, "{label}: x{index} scratch");
        }
        assert_eq!(out_nzcv, expected_nzcv, "{label}: NZCV");
        assert_eq!(sp, 0x8000, "{label}: stack");
    }
}
#[test]
fn rejects_lea_gprel_address() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Lea {
            dst: x(0),
            addr: Address::GpRel { offset: 4 },
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    let err = lowerer.lower_function(&func).unwrap_err();
    assert!(matches!(err, LowerError::UnsupportedOp { .. }));
}
