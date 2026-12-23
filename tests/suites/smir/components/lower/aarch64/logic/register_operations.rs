use super::*;

// Regression for issue #15: a W8 CMove must leave the FULL destination
// unchanged on the false path and MERGE the low byte (preserving the upper 56
// bits) on the true path for an x86 destination — not CSEL+UXTB, which zeroed
// the upper bits and truncated even when the condition was false.
#[test]
fn issue_15_w8_cmove_preserves_x86_dst_on_false_and_merges_on_true() {
    let dst = x86(X86Reg::Rax);
    let src = x86(X86Reg::Rcx);
    let host_dst = Aarch64Lowerer::gpr_arm_or_x86(dst).unwrap();
    let host_src = Aarch64Lowerer::gpr_arm_or_x86(src).unwrap();
    assert_ne!(host_dst, host_src);

    let code = lower_single_op(OpKind::CMove {
        dst,
        src,
        cond: Condition::Eq,
        width: OpWidth::W8,
    });

    let sentinel = 0xBBBB_CCCC_DDDD_EE7Fu64;
    // ZF clear -> Eq false -> RAX must be FULLY unchanged.
    let (regs_false, _, _) =
        run_aarch64_code(&code, &[(host_dst, sentinel), (host_src, 0x12)], 0b0000);
    assert_eq!(
        regs_false[host_dst as usize], sentinel,
        "false W8 CMove must leave the destination fully unchanged",
    );
    // ZF set (0b0100) -> Eq true -> low byte = src low byte, upper bits kept.
    let (regs_true, _, _) =
        run_aarch64_code(&code, &[(host_dst, sentinel), (host_src, 0x12)], 0b0100);
    assert_eq!(
        regs_true[host_dst as usize], 0xBBBB_CCCC_DDDD_EE12,
        "true W8 CMove merges the low byte and preserves the upper bits",
    );
}
#[test]
fn lowers_x86_sbb_borrow_normalization_complete_width_matrix() {
    const DST_UPPER: u64 = 0xAAAA_BBBB_CCCC_0000;
    const SRC_UPPER: u64 = 0x1111_2222_3333_0000;
    const SCRATCH16: u64 = 0x1616_1616_1616_1616;
    const SCRATCH17: u64 = 0x1717_1717_1717_1717;

    for flagm in [false, true] {
        for width in [OpWidth::W8, OpWidth::W16, OpWidth::W32, OpWidth::W64] {
            for borrow_in in [false, true] {
                for immediate in [false, true] {
                    let mask = width.mask();
                    let dst_initial = (DST_UPPER & !mask) | 0;
                    let src_value = (SRC_UPPER & !mask) | 1;
                    let src2 = if immediate {
                        SrcOperand::Imm64(1)
                    } else {
                        SrcOperand::Reg(x86(X86Reg::Rcx))
                    };
                    let code = lower_ops_with_flagm_features(
                        vec![OpKind::Sbb {
                            dst: x86(X86Reg::Rax),
                            src1: x86(X86Reg::Rax),
                            src2,
                            width,
                            flags: FlagUpdate::None,
                        }],
                        flagm,
                        false,
                    );
                    let initial_nzcv = 0b1101 | (u8::from(borrow_in) << 1);
                    let result = ref_x86_sbb(0, 1, borrow_in, width);
                    let expected = if matches!(width, OpWidth::W8 | OpWidth::W16) {
                        (dst_initial & !mask) | result
                    } else {
                        result
                    };
                    let (out, nzcv, sp) = run_aarch64_code(
                        &code,
                        &[
                            (0, dst_initial),
                            (1, src_value),
                            (16, SCRATCH16),
                            (17, SCRATCH17),
                        ],
                        initial_nzcv,
                    );

                    assert_eq!(
                        out[0], expected,
                        "SBB {width:?} flagm={flagm} borrow={borrow_in} immediate={immediate} result"
                    );
                    assert_eq!(out[1], src_value, "SBB {width:?} source");
                    assert_eq!(out[16], SCRATCH16, "SBB {width:?} x16 scratch");
                    assert_eq!(out[17], SCRATCH17, "SBB {width:?} x17 scratch");
                    assert_eq!(
                        nzcv, initial_nzcv,
                        "no-flag SBB {width:?} must preserve canonical x86 flags"
                    );
                    assert_eq!(sp, 0x8000, "SBB {width:?} stack");
                }
            }
        }
    }
}
#[test]
fn lowers_add_register_and_ret() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: x(0),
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

    assert_eq!(code, [0x20, 0x00, 0x02, 0x8b, 0xc0, 0x03, 0x5f, 0xd6]);
}
#[test]
fn lowers_addsub_w_masked_zero_imm_as_mov_or_self_mov() {
    let cases = [
        (
            OpKind::Add {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Imm64(0x1_0000_0000),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            enc_mov_reg(0, 0, 0),
        ),
        (
            OpKind::Sub {
                dst: x(3),
                src1: x(1),
                src2: SrcOperand::Imm64(0x1_0000_0000),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            enc_mov_reg(0, 3, 1),
        ),
    ];

    for (kind, expected_insn) in cases {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(0, kind);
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
fn lowers_div_one_same_reg_as_noop_or_zero_ext() {
    let div_cases = [
        (
            OpKind::DivU {
                quot: x(0),
                rem: None,
                src1: x(0),
                src2: SrcOperand::Imm(1),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            vec![0xd65f_03c0u32],
        ),
        (
            OpKind::DivS {
                quot: x(0),
                rem: None,
                src1: x(0),
                src2: SrcOperand::Imm64(1),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            vec![enc_mov_reg(0, 0, 0), 0xd65f_03c0u32],
        ),
        (
            OpKind::DivU {
                quot: x(0),
                rem: None,
                src1: x(0),
                src2: SrcOperand::Imm(1),
                width: OpWidth::W8,
                flags: FlagUpdate::None,
            },
            vec![enc_bitfield_regs(0, 0b10, 0, 7, 0, 0), 0xd65f_03c0u32],
        ),
    ];

    for (op, expected_words) in div_cases {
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
fn lowers_divu_x_imm_power_of_two_with_remainder_as_lsr_and() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::DivU {
            quot: x(0),
            rem: Some(x(3)),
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
    expected.extend_from_slice(&enc_bitfield(1, 0b10, 3, 63).to_le_bytes());
    expected.extend_from_slice(&enc_logical_imm(1, 0b00, 1, 0, 2, 3, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_divu_w8_imm_power_of_two_with_remainder_as_lsr_and() {
    assert_div_runtime_lowering(
        "divu_w8_imm_power_of_two_with_remainder",
        false,
        0,
        Some(3),
        1,
        SrcOperand::Imm(8),
        None,
        0xff,
        8,
        OpWidth::W8,
    );
}
#[test]
fn lowers_vpermute_v128_alias_and_two_table_encodings() {
    fn append_masked_index_build(expected: &mut Vec<u32>, dst: u32, indices: u32, mask: i64) {
        let (imm_n, immr, imms) = Aarch64Lowerer::logical_bitmask_imm(mask, OpWidth::W32).unwrap();
        expected.push(enc_ldst_simm_regs(3, 0b00, 0b11, -16, 16, 31));
        for lane in 0..16 {
            let imm5 = (lane << 1) | 1;
            expected.push(enc_simd_umov(16, indices, imm5, false));
            expected.push(enc_logical_imm(0, 0b00, imm_n, immr, imms, 16, 16));
            expected.push(enc_simd_ins_general(dst, 16, imm5));
        }
        expected.push(enc_ldst_simm_regs(3, 0b01, 0b01, 16, 16, 31));
    }

    let alias_words = code_words(&lower_single_op(OpKind::VPermute {
        dst: v(1),
        src1: v(1),
        src2: None,
        indices: v(2),
        elem: VecElementType::I8,
        width: VecWidth::V128,
        overwrite_table: false,
    }));
    let mut alias_expected = vec![
        enc_simd_ldst_simm_regs(0, 0b10, 0b11, -16, 31, 31),
        enc_simd_orr(31, 1, 1),
    ];
    append_masked_index_build(&mut alias_expected, 1, 2, 0x0f);
    alias_expected.push(enc_simd_tbl(1, 31, 1, 1, 0, 0));
    alias_expected.push(enc_simd_ldst_simm_regs(0, 0b11, 0b01, 16, 31, 31));
    alias_expected.push(0xd65f_03c0);
    assert_eq!(alias_words, alias_expected);

    let two_table_words = code_words(&lower_single_op(OpKind::VPermute {
        dst: v(0),
        src1: v(1),
        src2: Some(v(2)),
        indices: v(3),
        elem: VecElementType::I8,
        width: VecWidth::V128,
        overwrite_table: false,
    }));
    let mut two_table_expected = vec![
        enc_simd_ldst_simm_regs(0, 0b10, 0b11, -16, 30, 31),
        enc_simd_ldst_simm_regs(0, 0b10, 0b11, -16, 31, 31),
        enc_simd_orr(30, 1, 1),
        enc_simd_orr(31, 2, 2),
    ];
    append_masked_index_build(&mut two_table_expected, 0, 3, 0x1f);
    two_table_expected.push(enc_simd_tbl(0, 30, 0, 1, 1, 0));
    two_table_expected.push(enc_simd_ldst_simm_regs(0, 0b11, 0b01, 16, 31, 31));
    two_table_expected.push(enc_simd_ldst_simm_regs(0, 0b11, 0b01, 16, 30, 31));
    two_table_expected.push(0xd65f_03c0);
    assert_eq!(two_table_words, two_table_expected);
}
#[test]
fn lowers_xchg_x_as_eor_swap() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Xchg {
            reg1: x(0),
            reg2: x(1),
            width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_logical_reg(1, 0b10, 0, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg(1, 0b10, 1, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg(1, 0b10, 0, 0, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_xchg_w_as_eor_swap_zero_ext() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Xchg {
            reg1: x(0),
            reg2: x(1),
            width: OpWidth::W32,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_logical_reg(0, 0b10, 0, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg(0, 0b10, 1, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg(0, 0b10, 0, 0, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_xchg_w16_as_eor_swap_uxth() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Xchg {
            reg1: x(0),
            reg2: x(1),
            width: OpWidth::W16,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_logical_reg(0, 0b10, 0, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg(0, 0b10, 1, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg(0, 0b10, 0, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 15, 0, 0).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 15, 1, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_xchg_w8_as_eor_swap_uxtb() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Xchg {
            reg1: x(0),
            reg2: x(1),
            width: OpWidth::W8,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_logical_reg(0, 0b10, 0, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg(0, 0b10, 1, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_logical_reg(0, 0b10, 0, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 7, 0, 0).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 7, 1, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
// Regression for issue #35: a large LEA displacement that does not fit an
// add/sub immediate takes the scratch path, which must NOT spill to the guest
// stack ([SP-16]) — that corrupts the word below SP and can fault on an
// unmapped/misaligned SP. The result must be correct, SP unchanged, and the
// word below SP untouched.
#[test]
fn issue_35_large_disp_lea_does_not_touch_stack() {
    let code = lower_ops(vec![OpKind::Lea {
        dst: x(0),
        addr: Address::BaseOffset {
            base: x(1),
            offset: 0x1_2345,
            disp_size: DispSize::Auto,
        },
    }]);
    let sentinel = 0xDEAD_BEEF_CAFE_F00Du64;
    // SP = 0x8000 in the harness; the buggy stack spill targets [SP-16] = 0x7ff0.
    let (regs, _, sp, below_sp) =
        run_aarch64_code_with_memory(&code, &[(1, 0x1000)], 0, 0x7ff0, sentinel, MemWidth::B8);
    assert_eq!(
        regs[0],
        0x1000 + 0x1_2345,
        "LEA result must be base + displacement"
    );
    assert_eq!(sp, 0x8000, "LEA must not modify SP");
    assert_eq!(below_sp, sentinel, "LEA must not write the word below SP");
}
#[test]
fn lowers_cas_with_split_compare_and_destination() {
    assert_cas_lowering(
        "cas_split_destination",
        3,
        None,
        2,
        0,
        MemWidth::B8,
        0x1111_2222_3333_4444,
        0x1111_2222_3333_4444,
        0x5555_6666_7777_8888,
    );
    assert_cas_lowering(
        "cas_split_observable_byte_masks_expected",
        3,
        Some(4),
        2,
        0,
        MemWidth::B1,
        0x7f,
        0x1234_5678_9abc_de7f,
        0xaa,
    );
    assert_cas_lowering(
        "cas_split_success_aliases_destination",
        3,
        Some(3),
        2,
        0,
        MemWidth::B8,
        0x1111_2222_3333_4444,
        0x1111_2222_3333_4444,
        0x5555_6666_7777_8888,
    );
}
#[test]
fn lowers_bfx_full_width_as_mov_or_noop() {
    let bfx_cases = [
        (
            OpKind::Bfx {
                dst: x(0),
                src: x(0),
                lsb: 0,
                width_bits: 64,
                sign_extend: false,
                op_width: OpWidth::W64,
            },
            vec![0xd65f_03c0u32],
        ),
        (
            OpKind::Bfx {
                dst: x(0),
                src: x(0),
                lsb: 0,
                width_bits: 32,
                sign_extend: true,
                op_width: OpWidth::W32,
            },
            vec![enc_mov_reg(0, 0, 0), 0xd65f_03c0u32],
        ),
        (
            OpKind::Bfx {
                dst: x(0),
                src: x(1),
                lsb: 0,
                width_bits: 64,
                sign_extend: true,
                op_width: OpWidth::W64,
            },
            vec![enc_mov_reg(1, 0, 1), 0xd65f_03c0u32],
        ),
    ];

    for (op, expected_words) in bfx_cases {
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
fn lowers_x86_bls_widths_flags_aliases_and_preserves_scratch_state() {
    let cases = [
        (X86BlsKind::Blsr, OpWidth::W64, 0_u64, 0b1011_u8),
        (X86BlsKind::Blsmsk, OpWidth::W32, 0_u64, 0b0101_u8),
        (
            X86BlsKind::Blsi,
            OpWidth::W64,
            0x8000_0000_0000_0000,
            0b0100_u8,
        ),
        (X86BlsKind::Blsr, OpWidth::W32, 0x8000_0018, 0b1111_u8),
        (X86BlsKind::Blsmsk, OpWidth::W64, 0x1200, 0b0001_u8),
        (X86BlsKind::Blsi, OpWidth::W32, 0x8000_0018, 0b1100_u8),
    ];
    for (kind, width, source, old_nzcv) in cases {
        let code = lower_single_op(OpKind::X86Bls {
            dst: x86(X86Reg::Rax),
            src: x86(X86Reg::Rcx),
            width,
            kind,
            flags: bls_flags(),
        });
        let mask = width.mask();
        let source = source & mask;
        let result = match kind {
            X86BlsKind::Blsr => source & source.wrapping_sub(1),
            X86BlsKind::Blsmsk => source ^ source.wrapping_sub(1),
            X86BlsKind::Blsi => source.wrapping_neg() & source,
        } & mask;
        let carry = match kind {
            X86BlsKind::Blsr | X86BlsKind::Blsmsk => source == 0,
            X86BlsKind::Blsi => source != 0,
        };
        let expected_nzcv = ((((result & width.sign_bit()) != 0) as u8) << 3)
            | (((result == 0) as u8) << 2)
            | ((carry as u8) << 1);
        let sentinels = [
            (16, 0x1616_1616_1616_1616),
            (17, 0x1717_1717_1717_1717),
            (15, 0x1515_1515_1515_1515),
        ];
        let mut regs = sentinels.to_vec();
        regs.push((1, source));
        let (out, out_nzcv, sp) = run_aarch64_code(&code, &regs, old_nzcv);
        assert_eq!(out[0], result, "{kind:?} {width:?} result");
        assert_eq!(out[1], source, "{kind:?} {width:?} source preserved");
        assert_eq!(out_nzcv, expected_nzcv, "{kind:?} {width:?} NZCV");
        assert_eq!(sp, 0x8000, "{kind:?} {width:?} stack restored");
        for (reg, value) in sentinels {
            assert_eq!(out[reg as usize], value, "{kind:?} restored x{reg}");
        }
    }

    let code = lower_ops_with_flagm_features(
        vec![OpKind::X86Bls {
            dst: x86(X86Reg::Rax),
            src: x86(X86Reg::Rcx),
            width: OpWidth::W64,
            kind: X86BlsKind::Blsi,
            flags: bls_flags(),
        }],
        false,
        false,
    );
    assert!(!code_has_flagm(&code, 0b000));
    let (out, out_nzcv, sp) = run_aarch64_code(
        &code,
        &[
            (1, 0x18),
            (16, 0x1616_1616_1616_1616),
            (17, 0x1717_1717_1717_1717),
        ],
        0b1101,
    );
    assert_eq!(out[0], 0x8, "baseline-AArch64 BLSI result");
    assert_eq!(out_nzcv, 0b0010, "baseline-AArch64 BLSI flags");
    assert_eq!(out[16], 0x1616_1616_1616_1616);
    assert_eq!(out[17], 0x1717_1717_1717_1717);
    assert_eq!(sp, 0x8000);

    let old_nzcv = 0b1011;
    let code = lower_single_op(OpKind::X86Bls {
        dst: x86(X86Reg::Rax),
        src: x86(X86Reg::Rax),
        width: OpWidth::W64,
        kind: X86BlsKind::Blsi,
        flags: FlagUpdate::None,
    });
    let (out, out_nzcv, sp) = run_aarch64_code(
        &code,
        &[
            (0, 0x18),
            (16, 0x1616_1616_1616_1616),
            (17, 0x1717_1717_1717_1717),
        ],
        old_nzcv,
    );
    assert_eq!(out[0], 0x8, "aliased NF BLSI result");
    assert_eq!(out_nzcv, old_nzcv, "NF BLSI preserves every NZCV bit");
    assert_eq!(out[16], 0x1616_1616_1616_1616);
    assert_eq!(out[17], 0x1717_1717_1717_1717);
    assert_eq!(sp, 0x8000);
}
#[test]
fn lowers_orr_x_low_mask_imm() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Or {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(0x3f),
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
    expected.extend_from_slice(&enc_logical_imm(1, 0b01, 1, 0, 5, 0, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_orr_x_wrapping_mask_imm() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Or {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm64(0x8000_0000_0000_0001_u64 as i64),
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
    expected.extend_from_slice(&enc_logical_imm(1, 0b01, 1, 1, 1, 0, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_and_w_wrapping_mask_imm() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::And {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(0xf000_000f),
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
    expected.extend_from_slice(&enc_logical_imm(0, 0b00, 0, 4, 7, 0, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
