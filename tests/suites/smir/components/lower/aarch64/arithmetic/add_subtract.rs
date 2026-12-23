use super::*;

fn add_or_subtract(
    dst: VReg,
    src1: VReg,
    constant: i64,
    subtract: bool,
    flags: FlagUpdate,
    width: OpWidth,
) -> OpKind {
    let src2 = SrcOperand::Imm(constant);
    if subtract {
        OpKind::Sub {
            dst,
            src1,
            src2,
            width,
            flags,
        }
    } else {
        OpKind::Add {
            dst,
            src1,
            src2,
            width,
            flags,
        }
    }
}

/// `AddWithCarry` in `docs/architecture/arm/asl/arm_defs.asl` for ADD and SUB:
/// the result and NZCV.
fn add_with_carry(first: u64, second: u64, subtract: bool, width: OpWidth) -> (u64, u8) {
    let mask = width_mask(width);
    let sign_extend = |value: u64| match width {
        OpWidth::W32 => i128::from(value as i32),
        _ => i128::from(value as i64),
    };
    let operand = if subtract { !second } else { second };
    let (first, second) = (first & mask, operand & mask);
    let carry_in = u8::from(subtract);
    let unsigned_sum = u128::from(first) + u128::from(second) + u128::from(carry_in);
    let signed_sum = sign_extend(first) + sign_extend(second) + i128::from(carry_in);
    let result = unsigned_sum as u64 & mask;
    let nzcv = [
        sign_extend(result) < 0,
        result == 0,
        u128::from(result) != unsigned_sum,
        sign_extend(result) != signed_sum,
    ];
    let nzcv = nzcv
        .into_iter()
        .fold(0, |bits, flag| (bits << 1) | u8::from(flag));
    (result, nzcv)
}

#[test]
fn a_constant_without_an_immediate_encoding_is_built_in_a_register() {
    const NONE: FlagUpdate = FlagUpdate::None;
    const ALL: FlagUpdate = FlagUpdate::All;
    let discarded = VReg::virt(0);
    // Encodings from `llvm-mc -triple=aarch64`. The constant is built in the
    // destination, or in a saved X16 when the destination is the base or XZR.
    for (name, kind, host) in [
        (
            "movz x0, #0x1790; add x0, x1, x0",
            add_or_subtract(x(0), x(1), 0x1790, false, NONE, OpWidth::W64),
            vec![0xd282_f200, 0x8b00_0020],
        ),
        (
            "movz x0, #0x1790; adds x0, x1, x0",
            add_or_subtract(x(0), x(1), 0x1790, false, ALL, OpWidth::W64),
            vec![0xd282_f200, 0xab00_0020],
        ),
        (
            "movz w0, #0x1790; sub w0, w1, w0",
            add_or_subtract(x(0), x(1), 0x1790, true, NONE, OpWidth::W32),
            vec![0x5282_f200, 0x4b00_0020],
        ),
        (
            "movn x0, #0x1001; add x0, x1, x0",
            add_or_subtract(x(0), x(1), -0x1002, false, NONE, OpWidth::W64),
            vec![0x9282_0020, 0x8b00_0020],
        ),
        (
            "str x16, [sp, #-16]!; movz; movk; add x1, x1, x16; ldr x16, [sp], #16",
            add_or_subtract(x(1), x(1), 0x1234_5678, false, NONE, OpWidth::W64),
            vec![
                0xf81f_0ff0,
                0xd28a_cf10,
                0xf2a2_4690,
                0x8b10_0021,
                0xf841_07f0,
            ],
        ),
        (
            "str x16, [sp, #-16]!; movz; movk; cmp x1, x16; ldr x16, [sp], #16",
            add_or_subtract(discarded, x(1), 0x1234_5678, true, ALL, OpWidth::W64),
            vec![
                0xf81f_0ff0,
                0xd28a_cf10,
                0xf2a2_4690,
                0xeb10_003f,
                0xf841_07f0,
            ],
        ),
    ] {
        let expected = [host, vec![0xd65f_03c0]].concat();
        assert_eq!(code_words(&lower_single_op(kind)), expected, "{name}");
    }
}

#[test]
fn additions_of_any_constant_match_the_specification_for_every_alias() {
    const NZCV: u8 = 0b0110;
    // Both sides of the 12-bit and the shifted 12-bit immediate, constants of
    // one to four 16-bit parts, and the signed boundaries.
    const CONSTANTS: [i64; 14] = [
        0xfff,
        0x1000,
        0x1001,
        0xff_f000,
        0xff_f001,
        0x100_0000,
        0x1234_5678,
        0x7fff_ffff,
        0x8000_0001,
        -0x1001,
        -0xff_f001,
        0x0123_4567_89ab_cdef,
        i64::MIN,
        i64::MAX,
    ];
    const BASES: [u64; 5] = [0, 1, i64::MAX as u64, 0x8000_0000_8000_0000, u64::MAX];
    let discarded = VReg::virt(0);
    for width in [OpWidth::W32, OpWidth::W64] {
        for constant in CONSTANTS {
            for (subtract, set_flags) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                let flags = if set_flags {
                    FlagUpdate::All
                } else {
                    FlagUpdate::None
                };
                for dst in [x(0), x(1), x(16), discarded] {
                    if dst == discarded && !set_flags {
                        continue;
                    }
                    let kind = add_or_subtract(dst, x(1), constant, subtract, flags, width);
                    let case = format!("{kind:?}");
                    let code = lower_single_op(kind);
                    for base in BASES {
                        let mut initial: [u64; 31] =
                            std::array::from_fn(|index| 0xa5a5_0000_5a5a_0000 | index as u64);
                        initial[1] = base;
                        initial[30] = code.len() as u64;
                        let registers: Vec<_> = (0u8..).zip(initial).collect();
                        let (actual, nzcv, sp) = run_aarch64_code(&code, &registers, NZCV);

                        let (result, new_nzcv) =
                            add_with_carry(base, constant as u64, subtract, width);
                        let mut expected = initial;
                        if let VReg::Arch(ArchReg::Arm(ArmReg::X(index))) = dst {
                            expected[usize::from(index)] = result;
                        }
                        let expected_nzcv = if set_flags { new_nzcv } else { NZCV };
                        assert_eq!(actual, expected, "{case} from {base:#x}");
                        assert_eq!(nzcv, expected_nzcv, "{case} from {base:#x}: NZCV");
                        assert_eq!(sp, 0x8000, "{case} from {base:#x}: SP");
                    }
                }
            }
        }
    }
}

// Regression for issue #9: the mem-offset fusion (Add + Load) must not collapse
// `add x0, x1, x2; ldr x3, [x0]` to `ldr x3, [x1, x2]` when x0 is architectural —
// the guest-visible ADD write to x0 must survive.
#[test]
fn issue_9_mem_offset_fusion_preserves_arch_add_write() {
    let code = lower_ops(vec![
        OpKind::Add {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Reg(x(2)),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
        OpKind::Load {
            dst: x(3),
            addr: Address::Direct(x(0)),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        },
    ]);
    let (regs, _, _, _) = run_aarch64_code_with_memory(
        &code,
        &[(1, 0x100), (2, 0x40)],
        0,
        0x140,
        0xCAFE,
        MemWidth::B8,
    );
    assert_eq!(
        regs[0], 0x140,
        "Add must write x0 (mem-offset fusion must not drop it)"
    );
    assert_eq!(regs[3], 0xCAFE, "loaded value");
}
#[test]
fn lowers_mov_x_negative_imm_as_movn() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Mov {
            dst: x(0),
            src: SrcOperand::Imm(-15),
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
fn lowers_add_x_zero_source_reg_as_mov() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: x(0),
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
    expected.extend_from_slice(&enc_mov_reg(1, 0, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_sub_w_zero_source_reg_as_mov() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Sub {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Reg(VReg::Imm(0)),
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
    expected.extend_from_slice(&enc_mov_reg(0, 0, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_add_x_zero_imm_as_mov() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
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
fn lowers_addsub_x_zero_same_reg_as_noop() {
    let cases = [
        OpKind::Add {
            dst: x(0),
            src1: x(0),
            src2: SrcOperand::Reg(VReg::Imm(0)),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
        OpKind::Add {
            dst: x(0),
            src1: x(0),
            src2: SrcOperand::Imm(0),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
        OpKind::Sub {
            dst: x(0),
            src1: x(0),
            src2: SrcOperand::Reg(VReg::Imm(0)),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
        OpKind::Sub {
            dst: x(0),
            src1: x(0),
            src2: SrcOperand::Imm64(0),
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
fn lowers_add_w_zero_same_reg_as_self_mov_zero_ext() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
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
fn lowers_add_x_zero_base_reg_as_mov() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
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
fn lowers_add_x_zero_base_same_reg_as_noop() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Reg(x(0)),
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
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_add_w_zero_base_same_reg_as_self_mov_zero_ext() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Reg(x(0)),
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
fn lowers_sub_w_zero_imm_as_mov() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Sub {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm64(0),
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
    expected.extend_from_slice(&enc_mov_reg(0, 0, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_add_x_zero_base_imm_as_movz() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm(0x1234),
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
    expected.extend_from_slice(&enc_mov_wide(1, 0b10, 0, 0x1234, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_add_w_zero_base_neg_imm_as_movn() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm(-0x34),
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
    expected.extend_from_slice(&enc_mov_wide(0, 0b00, 0, 0x33, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_add_x_zero_base_neg_imm_as_movn() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm(-0x34),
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
    expected.extend_from_slice(&enc_mov_wide(1, 0b00, 0, 0x33, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_sub_w_zero_base_imm_as_movn() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Sub {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm(0x34),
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
    expected.extend_from_slice(&enc_mov_wide(0, 0b00, 0, 0x33, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_sub_x_zero_base_imm_as_movn() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Sub {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm(0x34),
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
    expected.extend_from_slice(&enc_mov_wide(1, 0b00, 0, 0x33, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_zero_base_addsub_register_sources() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Sub {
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
    expected.extend_from_slice(&enc_addsub_shift_regs(1, 1, 0, 0, 0, 0, 31, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);

    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Reg(x(1)),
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
    expected.extend_from_slice(&enc_addsub_shift_regs(1, 0, 1, 0, 0, 0, 31, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);

    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Sub {
            dst: VReg::virt(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Shifted {
                reg: x(1),
                shift: ShiftOp::Lsl,
                amount: 2,
            },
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
    expected.extend_from_slice(&enc_addsub_shift_regs(0, 1, 1, 0, 2, 31, 31, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);

    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Sub {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Shifted {
                reg: x(1),
                shift: ShiftOp::Ror,
                amount: 9,
            },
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
    expected.extend_from_slice(&enc_extract(1, 1, 1, 9).to_le_bytes());
    expected.extend_from_slice(&enc_addsub_shift_regs(1, 1, 0, 0, 0, 0, 31, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);

    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Extended {
                reg: x(1),
                extend: ExtendOp::Uxtw,
                shift: 2,
            },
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
    // 0 + uxtw(x1)<<2 == UBFIZ x0, x1, #2, #32 (no SP base).
    expected.extend_from_slice(&enc_bitfield_regs(1, 0b10, 62, 31, 1, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_adds_x_zero_base_zero_imm_as_adds_zero_regs() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: x(0),
            src1: VReg::Imm(0),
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
    expected.extend_from_slice(&enc_addsub_shift_regs(1, 0, 1, 0, 0, 0, 31, 31).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_subs_w_zero_base_masked_zero_imm_as_subs_zero_regs() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Sub {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm64(0x1_0000_0000),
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
    expected.extend_from_slice(&enc_addsub_shift_regs(0, 1, 1, 0, 0, 0, 31, 31).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_adds_x_zero_base_nonzero_imm_as_movz_adds_reg() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm(1),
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
    expected.extend_from_slice(&enc_mov_wide(1, 0b10, 0, 1, 0).to_le_bytes());
    expected.extend_from_slice(&enc_addsub_shift_regs(1, 0, 1, 0, 0, 0, 31, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_subs_w_zero_base_nonzero_imm_as_movz_subs_reg() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Sub {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm(1),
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
    expected.extend_from_slice(&enc_mov_wide(0, 0b10, 0, 1, 0).to_le_bytes());
    expected.extend_from_slice(&enc_addsub_shift_regs(0, 1, 1, 0, 0, 0, 31, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_adds_x_zero_base_positive_imm_without_destination_scratch_as_msr_nzcv_xzr() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: VReg::virt(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm(1),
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
    expected.extend_from_slice(&enc_msr_sysreg(31, 3, 4, 2, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_subs_w_zero_base_masked_neg_one_imm_without_destination_scratch_as_msr_nzcv_xzr() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Sub {
            dst: VReg::virt(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm64(0xffff_ffff),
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
    expected.extend_from_slice(&enc_msr_sysreg(31, 3, 4, 2, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn rejects_adds_zero_base_negative_imm_without_destination_scratch() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: VReg::virt(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm(-1),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    let err = lowerer.lower_function(&func).unwrap_err();
    assert!(matches!(err, LowerError::UnsupportedOp { .. }));
}
#[test]
fn lowers_add_w8_reg_as_add_uxtb() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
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
    expected.extend_from_slice(&enc_addsub_shift_regs(0, 0, 0, 0, 0, 0, 1, 2).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 7, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_add_w8_zero_base_reg_as_uxtb() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Reg(x(1)),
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
fn lowers_add_w16_zero_source_reg_as_uxth() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Reg(VReg::Imm(0)),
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
fn lowers_adds_w_imm_masked_neg_one_as_subs_one() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm64(0xffff_ffff),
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
    expected.extend_from_slice(&enc_addsub_imm_regs(0, 1, 1, 0, 1, 0, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_add_w16_imm_masked_neg_one_as_sub_uxth() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm64(0xffff),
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
    expected.extend_from_slice(&enc_addsub_imm_regs(0, 1, 0, 0, 1, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 15, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_add_w16_zero_base_imm_as_movz() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Add {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm(0x1234),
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
    expected.extend_from_slice(&enc_mov_wide(0, 0b10, 0, 0x1234, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_cmp_w_imm_masked_neg_one_as_cmn_one() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Cmp {
            src1: x(1),
            src2: SrcOperand::Imm64(0xffff_ffff),
            width: OpWidth::W32,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_addsub_imm_regs(0, 0, 1, 0, 1, 31, 1).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_cmp_x_zero_base_neg_one_imm_as_msr_nzcv_xzr() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Cmp {
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm(-1),
            width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_msr_sysreg(31, 3, 4, 2, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_cmp_w_zero_base_masked_neg_one_imm_as_msr_nzcv_xzr() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Cmp {
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm64(0xffff_ffff),
            width: OpWidth::W32,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&enc_msr_sysreg(31, 3, 4, 2, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_cmp_x_zero_base_positive_imm_as_subs_zr_one() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Cmp {
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm(1),
            width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let mut expected = Vec::new();
    // CMP 0, 1 sets NZCV = 0b1000; routed through the ccmp fallback
    // (subs xzr,xzr,xzr; ccmp ...) instead of `cmp sp, #1`, whose Rn = 31
    // is SP and would take the flags from SP - 1.
    expected.extend_from_slice(&enc_addsub_shift_regs(1, 1, 1, 0, 0, 31, 31, 31).to_le_bytes());
    expected.extend_from_slice(&0xfa5f_13e8u32.to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_sub_w16_large_imm_as_split_sub_uxth() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Sub {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Imm(0x1234),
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
    expected.extend_from_slice(&enc_addsub_imm_regs(0, 1, 0, 0, 0x234, 0, 1).to_le_bytes());
    expected.extend_from_slice(&enc_addsub_imm_regs(0, 1, 0, 1, 0x1, 0, 0).to_le_bytes());
    expected.extend_from_slice(&enc_bitfield_regs(0, 0b10, 0, 15, 0, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_sub_w8_zero_base_imm_as_movz_negated() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Sub {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm(0x34),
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
    expected.extend_from_slice(&enc_mov_wide(0, 0b10, 0, 0xcc, 0).to_le_bytes());
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn lowers_sub_w8_zero_source_reg_as_uxtb() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Sub {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Reg(VReg::Imm(0)),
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
