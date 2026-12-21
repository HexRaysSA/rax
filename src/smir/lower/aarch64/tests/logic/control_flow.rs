use super::*;

#[test]
fn guest_call_exit_mode_rejects_nonempty_arguments_and_non_guest_targets() {
    for (target, args) in [
        (CallTarget::GuestAddr(0x2000), vec![x(0)]),
        (CallTarget::Direct(FunctionId(9)), Vec::new()),
    ] {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        let continuation = builder.create_block(0x1004);
        builder.set_terminator(Terminator::Call {
            target,
            args,
            continuation,
        });
        builder.switch_to_block(continuation);
        builder.set_terminator(Terminator::Return { values: Vec::new() });
        let mut lowerer = Aarch64Lowerer::new();
        lowerer.set_guest_call_exits(true);
        assert!(matches!(
            lowerer.lower_function(&builder.finish()),
            Err(LowerError::UnsupportedOp { .. })
        ));
    }
}
#[test]
fn configured_direct_interworking_calls_record_pc_t_and_preserve_native_state() {
    for (thumb, target, link, expected_flags) in [
        (
            true,
            0x2345_6782_u64,
            0x1004_i64,
            A64_EXIT_VALID | A64_EXIT_AARCH32_T_VALID | A64_EXIT_AARCH32_T,
        ),
        (
            false,
            0x2345_6780,
            0x1005,
            A64_EXIT_VALID | A64_EXIT_AARCH32_T_VALID,
        ),
    ] {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        let continuation = builder.create_block(0x1004);
        builder.push_op(
            0x1000,
            OpKind::Mov {
                dst: x(14),
                src: SrcOperand::Imm(link),
                width: OpWidth::W32,
            },
        );
        builder.set_terminator(Terminator::Call {
            target: CallTarget::GuestAddrInterworking {
                addr: target,
                thumb,
            },
            args: Vec::new(),
            continuation,
        });
        builder.switch_to_block(continuation);
        builder.set_terminator(Terminator::Return { values: Vec::new() });
        let function = builder.finish();

        let mut disabled = Aarch64Lowerer::new();
        assert!(matches!(
            disabled.lower_function(&function),
            Err(LowerError::UnsupportedOp { .. })
        ));

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.set_guest_interworking_call_exits(true);
        lowerer.lower_function(&function).unwrap();
        let code = lowerer.finalize().unwrap();
        let state_base = 0x6000;
        let scratch = 0x9999_aaaa_bbbb_cccc;
        let old_nzcv = 0b1101;
        let (out, out_nzcv, sp, pc) = run_aarch64_code_with_memory(
            &code,
            &[(9, scratch), (14, 0xeeee_eeee), (28, state_base)],
            old_nzcv,
            state_base + u64::from(A64_GUEST_PC_OFFSET),
            u64::MAX,
            MemWidth::B8,
        );
        assert_eq!(pc, target);
        assert_eq!(out[9], scratch);
        assert_eq!(out[14], link as u64);
        assert_eq!(out[28], state_base);
        assert_eq!(out_nzcv, old_nzcv);
        assert_eq!(sp, 0x8000);
        let (_, _, _, flags) = run_aarch64_code_with_memory(
            &code,
            &[(9, scratch), (14, 0xeeee_eeee), (28, state_base)],
            old_nzcv,
            state_base + u64::from(A64_GUEST_EXIT_FLAGS_OFFSET),
            0,
            MemWidth::B8,
        );
        assert_eq!(flags, expected_flags as u64);
    }
}
#[test]
fn configured_direct_interworking_calls_reject_invalid_pc_or_arguments() {
    for (target, thumb, args) in [
        (0x2001, true, Vec::new()),
        (0x2002, false, Vec::new()),
        (u64::from(u32::MAX) + 1, true, Vec::new()),
        (0x2000, true, vec![x(0)]),
    ] {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        let continuation = builder.create_block(0x1004);
        builder.set_terminator(Terminator::Call {
            target: CallTarget::GuestAddrInterworking {
                addr: target,
                thumb,
            },
            args,
            continuation,
        });
        builder.switch_to_block(continuation);
        builder.set_terminator(Terminator::Return { values: Vec::new() });
        let mut lowerer = Aarch64Lowerer::new();
        lowerer.set_guest_interworking_call_exits(true);
        assert!(matches!(
            lowerer.lower_function(&builder.finish()),
            Err(LowerError::InvalidOperand { .. }) | Err(LowerError::UnsupportedOp { .. })
        ));
    }
}
#[test]
fn native_exit_edge_unconditional_records_pc_and_preserves_state() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    let source = builder.current_block();
    let target = builder.create_block(0x1004);
    builder.set_terminator(Terminator::Branch { target });
    builder.switch_to_block(target);
    builder.push_op(
        0x1004,
        OpKind::Mov {
            dst: x(0),
            src: SrcOperand::Imm(0x55),
            width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let resume_pc = 0x1234_5678_9abc_def0;
    let mut lowerer = Aarch64Lowerer::new();
    lowerer.set_native_exit_edges(HashMap::from([((source, target), resume_pc)]));
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let state_base = 0x6000;
    let state_pc = state_base + u64::from(A64_GUEST_PC_OFFSET);
    let prior_pc = 0x0fed_cba9_8765_4321;
    let x9 = 0x0909_0909_0909_0909;
    let x0 = 0x1111_2222_3333_4444;
    let old_nzcv = 0b1011;
    let (out, out_nzcv, sp, recorded_pc) = run_aarch64_code_with_memory(
        &code,
        &[(0, x0), (9, x9), (28, state_base)],
        old_nzcv,
        state_pc,
        prior_pc,
        MemWidth::B8,
    );

    assert_eq!(recorded_pc, resume_pc);
    assert_eq!(out[0], x0, "frontier target body must not execute");
    assert_eq!(out[9], x9, "native-exit scratch must be restored");
    assert_eq!(out[28], state_base, "guest-state pointer must be preserved");
    assert_eq!(out_nzcv, old_nzcv);
    assert_eq!(sp, 0x8000, "native-exit stack spill must balance");
}
#[test]
// Regression for issue #20: a register Switch must select the correct edge AND
// preserve guest NZCV (later blocks read native flags as architectural state).
// The old lowering compared each case with a flag-setting CMP (SUBS), corrupting
// live flags. Each case block writes a distinct value so we can confirm the edge
// taken; the seeded NZCV must be unchanged on every path.
#[test]
fn issue_20_register_switch_preserves_nzcv_and_branches() {
    fn run_switch(index: u64, nzcv_in: u8) -> (u64, u8) {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        let case0 = builder.create_block(4);
        let case1 = builder.create_block(8);
        let default = builder.create_block(12);
        builder.set_terminator(Terminator::Switch {
            index: x(1),
            targets: vec![case0, case1],
            default,
        });
        for (block, marker) in [(case0, 0xAAu64), (case1, 0xBB), (default, 0xCC)] {
            builder.switch_to_block(block);
            builder.push_op(
                0,
                OpKind::Mov {
                    dst: x(0),
                    src: SrcOperand::Imm(marker as i64),
                    width: OpWidth::W64,
                },
            );
            builder.set_terminator(Terminator::Return { values: vec![] });
        }
        let func = builder.finish();

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&func).unwrap();
        let code = lowerer.finalize().unwrap();
        let (out, out_nzcv, _) = run_aarch64_code(&code, &[(1, index)], nzcv_in);
        (out[0], out_nzcv)
    }

    let sentinel = 0b1011u8;
    assert_eq!(
        run_switch(0, sentinel),
        (0xAA, sentinel),
        "index 0 -> case 0"
    );
    assert_eq!(
        run_switch(1, sentinel),
        (0xBB, sentinel),
        "index 1 -> case 1"
    );
    assert_eq!(
        run_switch(5, sentinel),
        (0xCC, sentinel),
        "out-of-range -> default"
    );
}
#[test]
fn configured_aarch32_indirect_exit_records_w32_pc_t_state_and_preserves_host_state() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.set_terminator(Terminator::IndirectBranch {
        target: x(3),
        possible_targets: Vec::new(),
    });
    let mut lowerer = Aarch64Lowerer::new();
    lowerer.set_guest_indirect_exits(true);
    lowerer.lower_function(&builder.finish()).unwrap();
    let code = lowerer.finalize().unwrap();

    assert!(
        code.chunks_exact(4).all(|bytes| {
            let word = u32::from_le_bytes(bytes.try_into().unwrap());
            word & 0xffff_fc1f != 0xd61f_0000
        }),
        "AArch32 dispatcher exit must not contain BR Xn"
    );

    let state_base = 0x6000;
    let target = 0xdead_beef_1234_5679;
    let scratch_sentinel = 0x1616_1616_1616_1616;
    let old_nzcv = 0b1011;
    let (out, out_nzcv, sp, pc) = run_aarch64_code_with_memory(
        &code,
        &[(3, target), (16, scratch_sentinel), (28, state_base)],
        old_nzcv,
        state_base + u64::from(A64_GUEST_PC_OFFSET),
        u64::MAX,
        MemWidth::B8,
    );
    assert_eq!(pc, 0x1234_5678, "PC must use zero-extended W32 target & !1");
    assert_eq!(out[3], target);
    assert_eq!(out[16], scratch_sentinel);
    assert_eq!(out[28], state_base);
    assert_eq!(out_nzcv, old_nzcv);
    assert_eq!(sp, 0x8000);

    let (_, _, _, flags) = run_aarch64_code_with_memory(
        &code,
        &[(3, target), (16, scratch_sentinel), (28, state_base)],
        old_nzcv,
        state_base + u64::from(A64_GUEST_EXIT_FLAGS_OFFSET),
        0,
        MemWidth::B8,
    );
    assert_eq!(
        flags,
        (A64_EXIT_VALID | A64_EXIT_AARCH32_T_VALID | A64_EXIT_AARCH32_T) as u64
    );
}
#[test]
fn configured_register_blx_and_blx_lr_record_old_target_after_link_write() {
    for (target_reg, snapshot) in [(3_u8, None), (14, Some(VReg::virt(77)))] {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        let continuation = builder.create_block(0x1004);
        let target = if let Some(snapshot) = snapshot {
            builder.push_op(
                0x1000,
                OpKind::Mov {
                    dst: snapshot,
                    src: SrcOperand::Reg(x(14)),
                    width: OpWidth::W32,
                },
            );
            snapshot
        } else {
            x(target_reg)
        };
        builder.push_op(
            0x1000,
            OpKind::Mov {
                dst: x(14),
                src: SrcOperand::Imm(0x1004),
                width: OpWidth::W32,
            },
        );
        builder.set_terminator(Terminator::Call {
            target: CallTarget::IndirectInterworking(target),
            args: Vec::new(),
            continuation,
        });
        builder.switch_to_block(continuation);
        builder.set_terminator(Terminator::Return { values: Vec::new() });

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.set_guest_interworking_call_exits(true);
        lowerer.lower_function(&builder.finish()).unwrap();
        let code = lowerer.finalize().unwrap();
        assert!(code.chunks_exact(4).all(|bytes| {
            let word = u32::from_le_bytes(bytes.try_into().unwrap());
            let masked = word & 0xffff_fc1f;
            masked != 0xd61f_0000 && masked != 0xd63f_0000
        }));

        let state_base = 0x6000;
        let guest_target = 0xdead_beef_1234_5679;
        let scratch_sentinel = 0x1616_1616_1616_1616;
        let work_sentinel = 0x1717_1717_1717_1717;
        let initial = if target_reg == 14 {
            vec![
                (14, guest_target),
                (16, scratch_sentinel),
                (17, work_sentinel),
                (28, state_base),
            ]
        } else {
            vec![(3, guest_target), (14, 0xeeee_eeee), (28, state_base)]
        };
        let (out, out_nzcv, sp, pc) = run_aarch64_code_with_memory(
            &code,
            &initial,
            0b1010,
            state_base + u64::from(A64_GUEST_PC_OFFSET),
            u64::MAX,
            MemWidth::B8,
        );
        assert_eq!(pc, 0x1234_5678);
        assert_eq!(out[14], 0x1004);
        if target_reg == 14 {
            assert_eq!(out[16], scratch_sentinel);
            assert_eq!(out[17], work_sentinel);
        } else {
            assert_eq!(out[3], guest_target);
        }
        assert_eq!(out_nzcv, 0b1010);
        assert_eq!(sp, 0x8000);
        let (_, _, _, flags) = run_aarch64_code_with_memory(
            &code,
            &initial,
            0b1010,
            state_base + u64::from(A64_GUEST_EXIT_FLAGS_OFFSET),
            0,
            MemWidth::B8,
        );
        assert_eq!(
            flags,
            (A64_EXIT_VALID | A64_EXIT_AARCH32_T_VALID | A64_EXIT_AARCH32_T) as u64
        );
    }
}
#[test]
fn configured_register_blx_rejects_unsnapshotted_lr_and_malformed_virtual_target() {
    for (target, snapshot_op) in [
        (x(14), None),
        (x(15), None),
        (
            VReg::virt(77),
            Some(OpKind::Mov {
                dst: VReg::virt(77),
                src: SrcOperand::Reg(x(13)),
                width: OpWidth::W32,
            }),
        ),
    ] {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        let continuation = builder.create_block(0x1004);
        if let Some(op) = snapshot_op {
            builder.push_op(0x1000, op);
        }
        builder.push_op(
            0x1000,
            OpKind::Mov {
                dst: x(14),
                src: SrcOperand::Imm(0x1004),
                width: OpWidth::W32,
            },
        );
        builder.set_terminator(Terminator::Call {
            target: CallTarget::IndirectInterworking(target),
            args: Vec::new(),
            continuation,
        });
        builder.switch_to_block(continuation);
        builder.set_terminator(Terminator::Return { values: Vec::new() });
        let mut lowerer = Aarch64Lowerer::new();
        lowerer.set_guest_interworking_call_exits(true);
        assert!(matches!(
            lowerer.lower_function(&builder.finish()),
            Err(LowerError::UnsupportedOp { .. }) | Err(LowerError::InvalidRegister(_))
        ));
    }
}
#[test]
fn fuses_lifted_bfxil_imm_source_as_and_orr() {
    let extracted = VReg::virt(0);
    let mut builder = FunctionBuilder::new(FunctionId(0), 0);
    builder.push_op(
        0,
        OpKind::Bfx {
            dst: extracted,
            src: VReg::Imm(0x3c0),
            lsb: 4,
            width_bits: 8,
            sign_extend: false,
            op_width: OpWidth::W64,
        },
    );
    builder.push_op(
        0,
        OpKind::Bfi {
            dst: x(0),
            dst_in: x(1),
            src: extracted,
            lsb: 0,
            width_bits: 8,
            op_width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.lower_function(&func).unwrap();
    let code = lowerer.finalize().unwrap();

    let clear_mask = (!0xff_u64) & OpWidth::W64.mask();
    let (clear_n, clear_immr, clear_imms) =
        Aarch64Lowerer::logical_bitmask_imm(clear_mask as i64, OpWidth::W64).unwrap();
    let (insert_n, insert_immr, insert_imms) =
        Aarch64Lowerer::logical_bitmask_imm(0x3c, OpWidth::W64).unwrap();
    let mut expected = Vec::new();
    expected.extend_from_slice(
        &enc_logical_imm(1, 0b00, clear_n, clear_immr, clear_imms, 0, 1).to_le_bytes(),
    );
    expected.extend_from_slice(
        &enc_logical_imm(1, 0b01, insert_n, insert_immr, insert_imms, 0, 0).to_le_bytes(),
    );
    expected.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
    assert_eq!(code, expected);
}
#[test]
fn fuses_lifted_full_width_bfxil_as_mov_or_noop() {
    let bfxil_cases = [
        (x(0), x(1), x(0), 64, OpWidth::W64, vec![0xd65f_03c0u32]),
        (
            x(0),
            x(1),
            x(0),
            32,
            OpWidth::W32,
            vec![enc_mov_reg(0, 0, 0), 0xd65f_03c0u32],
        ),
        (
            x(0),
            x(0),
            x(1),
            64,
            OpWidth::W64,
            vec![enc_mov_reg(1, 0, 1), 0xd65f_03c0u32],
        ),
    ];

    for (dst, dst_in, src, width_bits, op_width, expected_words) in bfxil_cases {
        let extracted = VReg::virt(0);
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        builder.push_op(
            0,
            OpKind::Bfx {
                dst: extracted,
                src,
                lsb: 0,
                width_bits,
                sign_extend: false,
                op_width,
            },
        );
        builder.push_op(
            0,
            OpKind::Bfi {
                dst,
                dst_in,
                src: extracted,
                lsb: 0,
                width_bits,
                op_width,
            },
        );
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
fn lowers_rcl_rcr_register_counts_and_preserves_scratch_state() {
    assert_rotate_carry_lowering(
        "rcr_x_reg16",
        OpKind::Rcr {
            dst: x(0),
            src: x(1),
            amount: SrcOperand::Reg(x(2)),
            width: OpWidth::W64,
            flags: rotate_flags(),
        },
        0x1234_5678_9abc_def0,
        16,
        0b0100,
        OpWidth::W64,
        rotate_flags(),
        true,
        0,
        Some(2),
    );

    assert_rotate_carry_lowering(
        "rcl_w16_reg18_mod_period_and_count_aliases_dst",
        OpKind::Rcl {
            dst: x(2),
            src: x(1),
            amount: SrcOperand::Reg(x(2)),
            width: OpWidth::W16,
            flags: rotate_flags(),
        },
        0x8001,
        18,
        0b1110,
        OpWidth::W16,
        rotate_flags(),
        false,
        2,
        Some(2),
    );

    assert_rotate_carry_lowering(
        "rcr_w8_reg18_zero_effect_restores_flags",
        OpKind::Rcr {
            dst: x(0),
            src: x(1),
            amount: SrcOperand::Reg(x(2)),
            width: OpWidth::W8,
            flags: rotate_flags(),
        },
        0x5a,
        18,
        0b1011,
        OpWidth::W8,
        rotate_flags(),
        true,
        0,
        Some(2),
    );
}
#[test]
fn lowers_rcl_flags_none_as_value_only_and_restores_nzcv() {
    assert_rotate_carry_lowering(
        "rcl_w32_flags_none",
        OpKind::Rcl {
            dst: x(0),
            src: x(1),
            amount: SrcOperand::Imm(1),
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        },
        0x8000_0000,
        1,
        0b0011,
        OpWidth::W32,
        FlagUpdate::None,
        false,
        0,
        None,
    );
}
#[test]
fn lowers_crc32c_exact_encodings_widths_aliases_and_feature_gate() {
    let rax = x86(X86Reg::Rax);
    let rcx = x86(X86Reg::Rcx);
    let rdx = x86(X86Reg::Rdx);
    let rbx = x86(X86Reg::Rbx);
    for (width, dst, crc, data, expected) in [
        (OpWidth::W8, rax, rcx, rdx, 0x1ac2_5020),
        (OpWidth::W16, rbx, rdx, rcx, 0x1ac1_5443),
        (OpWidth::W32, rax, rax, rbx, 0x1ac3_5800),
        (OpWidth::W64, rcx, rdx, rcx, 0x9ac1_5c41),
    ] {
        let code = try_lower_ops_with_crc_feature(
            vec![OpKind::Crc32C {
                dst,
                crc,
                data,
                data_width: width,
            }],
            true,
        )
        .unwrap();
        assert_eq!(code_words(&code)[0], expected, "CRC32C {width:?}");
    }

    let op = OpKind::Crc32C {
        dst: rax,
        crc: rax,
        data: rbx,
        data_width: OpWidth::W64,
    };
    assert!(try_lower_ops_with_crc_feature(vec![op.clone()], false).is_err());
    assert!(
        try_lower_ops_with_crc_feature(
            vec![OpKind::Crc32C {
                dst: rax,
                crc: rax,
                data: rbx,
                data_width: OpWidth::W128,
            }],
            true,
        )
        .is_err()
    );
}
#[test]
fn lowers_crc32c_runtime_known_answers_zero_extension_and_flags() {
    let reference = |mut crc: u32, data: u64, width: OpWidth| {
        for byte in 0..(width.bits() / 8) {
            crc ^= ((data >> (byte * 8)) & 0xff) as u32;
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0x82f6_3b78 & 0_u32.wrapping_sub(crc & 1));
            }
        }
        u64::from(crc)
    };
    let rax = x86(X86Reg::Rax);
    let rbx = x86(X86Reg::Rbx);
    let cases = [
        (OpWidth::W8, u64::MAX, 0x31, 0x6f0a_661c),
        (OpWidth::W16, 0x1234_5678, 0xabcd, 0xaae3_2043),
        (OpWidth::W32, 0x89ab_cdef, 0x0123_4567, 0x796a_b9a9),
        (
            OpWidth::W64,
            0xffff_ffff_dead_beef,
            0x0123_4567_89ab_cdef,
            0x3ab0_1437,
        ),
    ];
    for (width, crc, data, expected) in cases {
        let code = try_lower_ops_with_crc_feature(
            vec![OpKind::Crc32C {
                dst: rax,
                crc: rax,
                data: rbx,
                data_width: width,
            }],
            true,
        )
        .unwrap();
        let old_nzcv = 0b1011;
        let (out, out_nzcv, sp) = run_aarch64_code(
            &code,
            &[
                (0, crc),
                (3, data),
                (16, 0x1616_1616_1616_1616),
                (17, 0x1717_1717_1717_1717),
            ],
            old_nzcv,
        );
        assert_eq!(out[0], expected, "CRC32C {width:?} result");
        assert_eq!(expected, reference(crc as u32, data, width));
        assert_eq!(out[3], data, "CRC32C {width:?} data source");
        assert_eq!(out[16], 0x1616_1616_1616_1616, "scratch x16");
        assert_eq!(out[17], 0x1717_1717_1717_1717, "scratch x17");
        assert_eq!(out_nzcv, old_nzcv, "CRC32C {width:?} NZCV");
        assert_eq!(sp, 0x8000, "CRC32C {width:?} stack");
    }

    for width in [OpWidth::W8, OpWidth::W64] {
        let value = 0xa5a5_5a5a_dead_beef;
        let code = try_lower_ops_with_crc_feature(
            vec![OpKind::Crc32C {
                dst: rax,
                crc: rax,
                data: rax,
                data_width: width,
            }],
            true,
        )
        .unwrap();
        let (out, out_nzcv, sp) = run_aarch64_code(&code, &[(0, value)], 0b0110);
        assert_eq!(out[0], reference(value as u32, value, width));
        assert_eq!(out_nzcv, 0b0110, "aliased CRC32C {width:?} NZCV");
        assert_eq!(sp, 0x8000, "aliased CRC32C {width:?} stack");
    }
}
