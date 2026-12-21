use super::*;

#[test]
fn compute_address_wraps_signed_offsets() {
    let interp = SmirInterpreter::new();
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    let fs_base = VReg::Arch(ArchReg::X86(X86Reg::FsBase));

    let mut ctx = SmirContext::new_x86_64();
    ctx.pc = i64::MIN as u64;
    ctx.write_vreg(rax, i64::MIN as u64);
    ctx.write_vreg(rbx, i64::MIN as u64);
    ctx.write_vreg(fs_base, i64::MIN as u64);

    assert_eq!(
        interp.compute_address(
            &ctx,
            &Address::BaseOffset {
                base: rax,
                offset: -1,
                disp_size: DispSize::Auto,
            },
        ),
        (i64::MIN as u64).wrapping_add((-1i64) as u64)
    );
    assert_eq!(
        interp.compute_address(
            &ctx,
            &Address::BaseIndexScale {
                base: Some(rax),
                index: rbx,
                scale: 8,
                disp: -1,
                disp_size: DispSize::Auto,
            },
        ),
        (i64::MIN as u64)
            .wrapping_add((i64::MIN as u64).wrapping_mul(8))
            .wrapping_add((-1i64) as u64)
    );
    assert_eq!(
        interp.compute_address(
            &ctx,
            &Address::PcRel {
                offset: -1,
                disp_size: DispSize::Auto,
                base: None,
            },
        ),
        (i64::MIN as u64).wrapping_add((-1i64) as u64)
    );
    assert_eq!(
        interp.compute_address(
            &ctx,
            &Address::SegmentRel {
                segment: fs_base,
                base: Some(rax),
                index: Some(rbx),
                scale: 8,
                disp: -1,
            },
        ),
        (i64::MIN as u64)
            .wrapping_add(i64::MIN as u64)
            .wrapping_add((i64::MIN as u64).wrapping_mul(8))
            .wrapping_add((-1i64) as u64)
    );
}
#[test]
fn gp_relative_address_wraps_negative_offsets() {
    let interp = SmirInterpreter::new();
    let mut ctx = SmirContext::new_hexagon();
    ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::Gp), 0);

    assert_eq!(
        interp.compute_address(&ctx, &Address::GpRel { offset: -1 }),
        u64::MAX
    );
}
#[test]
fn non_x86_divs_min_overflow_wraps_without_trap() {
    let quot = VReg::Virtual(VirtualId(1));
    let rem = VReg::Virtual(VirtualId(2));
    let src1 = VReg::Virtual(VirtualId(3));
    let src2 = VReg::Virtual(VirtualId(4));

    let mut ctx = SmirContext::new_aarch64();
    ctx.write_vreg(quot, 0x1111);
    ctx.write_vreg(rem, 0x2222);
    ctx.write_vreg(src1, i64::MIN as u64);
    ctx.write_vreg(src2, (-1i64) as u64);

    let interp = SmirInterpreter::new();
    let mut memory = FlatMemory::new(0x1000);
    interp
        .execute_op(
            &mut ctx,
            &mut memory,
            &SmirOp::new(
                OpId(0),
                0x1000,
                OpKind::DivS {
                    quot,
                    rem: Some(rem),
                    src1,
                    src2: SrcOperand::Reg(src2),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
            ),
        )
        .unwrap();

    assert!(ctx.exit_reason.is_none());
    assert_eq!(ctx.read_vreg(quot), i64::MIN as u64);
    assert_eq!(ctx.read_vreg(rem), 0);
}
#[test]
fn executes_direct_masked_vbmi_permute_operand_roles() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x1000);
    let interp = SmirInterpreter::new();

    let byte_table1 = (0x10u8..0x20).collect::<Vec<_>>();
    let byte_table2 = (0x80u8..0x90).collect::<Vec<_>>();
    let byte_indices = [0u8, 15, 16, 31, 1, 14, 17, 30, 2, 13, 18, 29, 3, 12, 19, 28];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = vec_from_bytes(&byte_indices);
        x86.xmm[2] = vec_from_bytes(&byte_table1);
        x86.xmm[3] = vec_from_bytes(&byte_table2);
        x86.k[2] = 0xA55A;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x8A, 0x75, 0xCB], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for (lane, selected) in byte_indices.iter().copied().enumerate() {
            let expected = if (0xA55Au64 & (1 << lane)) == 0 {
                0
            } else if selected < 16 {
                byte_table1[selected as usize]
            } else {
                byte_table2[(selected - 16) as usize]
            };
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane as u8, 8),
                u64::from(expected)
            );
        }
    }

    let word_table1 = (0..16).map(|lane| 0x1000u16 + lane).collect::<Vec<_>>();
    let word_table2 = (0..16).map(|lane| 0x8000u16 + lane).collect::<Vec<_>>();
    let word_indices = [0u16, 31, 1, 30, 2, 29, 3, 28, 4, 27, 5, 26, 6, 25, 7, 24];
    let to_bytes = |words: &[u16]| {
        words
            .iter()
            .copied()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>()
    };
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[4] = vec_from_bytes(&to_bytes(&word_table1));
        x86.xmm[5] = vec_from_bytes(&to_bytes(&word_indices));
        x86.xmm[6] = vec_from_bytes(&to_bytes(&word_table2));
        x86.k[3] = 0x5AA5;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0xD5, 0x2B, 0x7D, 0xE6], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for (lane, selected) in word_indices.iter().copied().enumerate() {
            let expected = if (0x5AA5u64 & (1 << lane)) == 0 {
                word_table1[lane]
            } else if selected < 16 {
                word_table1[selected as usize]
            } else {
                word_table2[(selected - 16) as usize]
            };
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[4], lane as u8, 16),
                u64::from(expected)
            );
        }
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [u64::MAX; 16];
        x86.xmm[2] = vec_from_bytes(&byte_indices);
        x86.xmm[3] = vec_from_bytes(&byte_table1);
        x86.k[2] = 0xA55A;
    }
    interp
        .execute_op(
            &mut ctx,
            &mut memory,
            &SmirOp::new(
                OpId(2),
                0x1000,
                OpKind::X86PermuteBytesWords {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
                    table1: VReg::Arch(ArchReg::X86(X86Reg::Xmm(3))),
                    table2: None,
                    indices: VReg::Arch(ArchReg::X86(X86Reg::Xmm(2))),
                    mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(2)))),
                    elem: VecElementType::I8,
                    width: VecWidth::V128,
                    overwrite_table: false,
                    zeroing: true,
                },
            ),
        )
        .unwrap();
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for (lane, selected) in byte_indices.iter().copied().enumerate() {
            let expected = if (0xA55Au64 & (1 << lane)) == 0 {
                0
            } else {
                byte_table1[(selected & 15) as usize]
            };
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane as u8, 8),
                u64::from(expected)
            );
        }
    }
}
#[test]
fn x86_unsigned_narrow_treats_high_bit_sources_as_unsigned() {
    let dst = VReg::Arch(ArchReg::X86(X86Reg::Xmm(1)));
    let src = VReg::Arch(ArchReg::X86(X86Reg::Xmm(2)));
    let mut source = [0u64; 16];
    for (lane, value) in [u32::MAX, 0, 255, 256].into_iter().enumerate() {
        SmirInterpreter::set_lane(&mut source, lane as u8, 32, u64::from(value));
    }
    let mut ctx = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = source;
    }
    let mut memory = FlatMemory::new(0x1000);
    SmirInterpreter::new()
        .execute_op(
            &mut ctx,
            &mut memory,
            &SmirOp::new(
                OpId(0),
                0x1000,
                OpKind::X86NarrowInt {
                    dst,
                    src,
                    mask: None,
                    src_elem: VecElementType::I32,
                    dst_elem: VecElementType::I8,
                    width: VecWidth::V128,
                    mode: X86NarrowMode::UnsignedSaturate,
                    zeroing: false,
                },
            ),
        )
        .unwrap();

    let result = if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        x86.xmm[1]
    } else {
        unreachable!()
    };
    assert_eq!(
        result[0].to_le_bytes()[..4],
        [0xFF, 0x00, 0xFF, 0xFF],
        "unsigned saturation maps 0xffffffff to 0xff, not 0"
    );
}
#[test]
fn smir_bit_scan_updates_only_zf_and_preserves_undefined_status_flags() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    const CF: u64 = 1 << 0;
    const PF: u64 = 1 << 2;
    const AF: u64 = 1 << 4;
    const ZF: u64 = 1 << 6;
    const SF: u64 = 1 << 7;
    const OF: u64 = 1 << 11;
    const STATUS: u64 = CF | PF | AF | ZF | SF | OF;
    let initial = 0x2 | STATUS;
    let zf_only = FlagUpdate::Specific(FlagSet::ZF);

    let (value, flags) = exec_x86_rax_op(
        OpKind::Bsf {
            dst: rax,
            src: rax,
            width: OpWidth::W64,
            flags: zf_only,
        },
        0x100,
        0,
        initial,
    );
    assert_eq!(value, 8);
    assert_eq!(flags & ZF, 0, "nonzero BSF clears ZF");
    assert_eq!(
        flags & (STATUS & !ZF),
        initial & (STATUS & !ZF),
        "BSF must retain deterministic values for undefined flags"
    );

    let (value, flags) = exec_x86_rax_op(
        OpKind::Bsr {
            dst: rax,
            src: rax,
            width: OpWidth::W32,
            flags: zf_only,
        },
        0,
        0,
        initial & !ZF,
    );
    assert_eq!(value, 0, "interpreter's deterministic zero-source result");
    assert_ne!(flags & ZF, 0, "zero BSR sets ZF");
    assert_eq!(
        flags & (STATUS & !ZF),
        initial & (STATUS & !ZF),
        "BSR must retain deterministic values for undefined flags"
    );

    let (_, flags) = exec_x86_rax_op(
        OpKind::Bsf {
            dst: rax,
            src: rax,
            width: OpWidth::W16,
            flags: FlagUpdate::None,
        },
        1,
        0,
        initial,
    );
    assert_eq!(
        flags, initial,
        "flag-suppressed generic BSF preserves RFLAGS"
    );
}
#[test]
fn smir_x86_bls_matches_result_and_partial_flag_contracts() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    const CF: u64 = 1 << 0;
    const PF: u64 = 1 << 2;
    const AF: u64 = 1 << 4;
    const ZF: u64 = 1 << 6;
    const SF: u64 = 1 << 7;
    const OF: u64 = 1 << 11;
    const STATUS: u64 = CF | PF | AF | ZF | SF | OF;
    let defined = FlagUpdate::Specific(
        FlagSet::CF
            .union(FlagSet::ZF)
            .union(FlagSet::SF)
            .union(FlagSet::OF),
    );
    let initial = 0x2 | PF | AF | ZF | OF;

    for (kind, source, width, expected, expected_defined) in [
        (X86BlsKind::Blsr, 0, OpWidth::W64, 0, CF | ZF),
        (
            X86BlsKind::Blsmsk,
            0,
            OpWidth::W32,
            u64::from(u32::MAX),
            CF | SF,
        ),
        (
            X86BlsKind::Blsi,
            0x8000_0000_0000_0000,
            OpWidth::W64,
            0x8000_0000_0000_0000,
            CF | SF,
        ),
    ] {
        let (value, got_flags) = exec_x86_rax_op(
            OpKind::X86Bls {
                dst: rax,
                src: rcx,
                width,
                kind,
                flags: defined,
            },
            0xAAAA,
            source,
            initial,
        );
        assert_eq!(value, expected, "{kind:?} result");
        assert_eq!(
            got_flags & (CF | ZF | SF | OF),
            expected_defined,
            "{kind:?} defined flags"
        );
        assert_eq!(
            got_flags & (PF | AF),
            initial & (PF | AF),
            "{kind:?} preserves undefined PF/AF"
        );
    }

    let (value, got_flags) = exec_x86_rax_op(
        OpKind::X86Bls {
            dst: rax,
            src: rax,
            width: OpWidth::W64,
            kind: X86BlsKind::Blsi,
            flags: FlagUpdate::None,
        },
        0x18,
        0,
        0x2 | STATUS,
    );
    assert_eq!(value, 0x8, "aliased APX NF BLSI result");
    assert_eq!(got_flags, 0x2 | STATUS, "APX NF BLSI preserves RFLAGS");
}
#[test]
fn smir_x86_rol_ror_preserve_of_for_raw_multi_counts() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let preserved = 0x2 | 0x4 | 0x10 | 0x40 | 0x80 | 0x800;

    // The masked count is 17 while the effective W16 rotation is 1. OF is
    // undefined and follows Rax's deterministic preserve policy.
    let (value, flags) = exec_x86_rax_op(
        OpKind::Rol {
            dst: rax,
            src: rax,
            amount: SrcOperand::Imm(17),
            width: OpWidth::W16,
            flags: FlagUpdate::All,
        },
        0x0001,
        0,
        preserved,
    );
    assert_eq!(value & 0xFFFF, 0x0002);
    assert_eq!(flags & 0x8D5, preserved & 0x8D5);

    let (value, flags) = exec_x86_rax_op(
        OpKind::Ror {
            dst: rax,
            src: rax,
            amount: SrcOperand::Imm(17),
            width: OpWidth::W16,
            flags: FlagUpdate::All,
        },
        0x0001,
        0,
        preserved,
    );
    assert_eq!(value & 0xFFFF, 0x8000);
    assert_eq!(flags & 0x8D5, (preserved | 0x1) & 0x8D5);
}
#[test]
fn smir_x86_rcl_rcr_match_rotate_through_carry_oracle_cases() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    let preserved = 0x2 | 0x4 | 0x10 | 0x40 | 0x80;

    // Legacy x86 rotate tests assert these same architectural cases:
    // RCL AL,1 with CF=1: 0x42 -> 0x85, CF=0, OF=1.
    let (value, flags) = exec_x86_rax_op(
        OpKind::Rcl {
            dst: rax,
            src: rax,
            amount: SrcOperand::Imm(1),
            width: OpWidth::W8,
            flags: FlagUpdate::All,
        },
        0x42,
        0,
        preserved | 0x1,
    );
    assert_eq!(value & 0xFF, 0x85);
    assert_eq!(flags & 0x8D5, (preserved | 0x800) & 0x8D5);

    // RCR AL,1 with CF=0: 0x81 -> 0x40, CF=1, OF=1.
    let (value, flags) = exec_x86_rax_op(
        OpKind::Rcr {
            dst: rax,
            src: rax,
            amount: SrcOperand::Imm(1),
            width: OpWidth::W8,
            flags: FlagUpdate::All,
        },
        0x81,
        0,
        preserved,
    );
    assert_eq!(value & 0xFF, 0x40);
    assert_eq!(flags & 0x8D5, (preserved | 0x1 | 0x800) & 0x8D5);

    // RCR AL,9 is a full 9-bit rotate-through-carry period: value and flags
    // are unchanged because the effective count is zero.
    let start_flags = preserved | 0x1 | 0x800;
    let (value, flags) = exec_x86_rax_op(
        OpKind::Rcr {
            dst: rax,
            src: rax,
            amount: SrcOperand::Imm(9),
            width: OpWidth::W8,
            flags: FlagUpdate::All,
        },
        0xA5,
        0,
        start_flags,
    );
    assert_eq!(value & 0xFF, 0xA5);
    assert_eq!(flags & 0x8D5, start_flags & 0x8D5);

    // Raw count 10 has effective count 1 for an 8-bit rotate through carry,
    // but OF is undefined and follows Rax's preserve policy because the raw
    // masked count is greater than one.
    let (value, flags) = exec_x86_rax_op(
        OpKind::Rcl {
            dst: rax,
            src: rax,
            amount: SrcOperand::Imm(10),
            width: OpWidth::W8,
            flags: FlagUpdate::All,
        },
        0x40,
        0,
        preserved,
    );
    assert_eq!(value & 0xFF, 0x80);
    assert_eq!(flags & 0x8D5, preserved & 0x8D5);

    let start_flags = preserved | 0x800;
    let (value, flags) = exec_x86_rax_op(
        OpKind::Rcr {
            dst: rax,
            src: rax,
            amount: SrcOperand::Imm(10),
            width: OpWidth::W8,
            flags: FlagUpdate::All,
        },
        0x01,
        0,
        start_flags,
    );
    assert_eq!(value & 0xFF, 0x00);
    assert_eq!(flags & 0x8D5, (start_flags | 0x1) & 0x8D5);

    // RCL RAX,32 and RCR RAX,CL mirror the legacy emulator's 64-bit cases.
    let (value, _) = exec_x86_rax_op(
        OpKind::Rcl {
            dst: rax,
            src: rax,
            amount: SrcOperand::Imm(32),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
        0x1234_5678_9ABC_DEF0,
        0,
        0x2,
    );
    assert_eq!(value, 0x9ABC_DEF0_091A_2B3C);

    let (value, _) = exec_x86_rax_op(
        OpKind::Rcr {
            dst: rax,
            src: rax,
            amount: SrcOperand::Reg(rcx),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
        0x1234_5678_9ABC_DEF0,
        16,
        0x2,
    );
    assert_eq!(value, 0xBDE0_1234_5678_9ABC);
}
#[test]
fn test_basic_arithmetic() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x1000);
    let mut interp = SmirInterpreter::new();

    // Build a simple function: v0 = 10 + 5
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    let v0 = builder.alloc_vreg();
    let v1 = builder.alloc_vreg();
    let v2 = builder.alloc_vreg();

    builder.push_op(
        0x1000,
        OpKind::Mov {
            dst: v0,
            src: SrcOperand::Imm(10),
            width: OpWidth::W64,
        },
    );

    builder.push_op(
        0x1004,
        OpKind::Mov {
            dst: v1,
            src: SrcOperand::Imm(5),
            width: OpWidth::W64,
        },
    );

    builder.push_op(
        0x1008,
        OpKind::Add {
            dst: v2,
            src1: v0,
            src2: SrcOperand::Reg(v1),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    );

    builder.set_terminator(Terminator::Trap {
        kind: TrapKind::Halt,
    });

    let func = builder.finish();
    let block = func.blocks[0].clone();

    interp.add_block(0x1000, block);
    ctx.pc = 0x1000;

    let exit = interp.run(&mut ctx, &mut memory);

    assert!(matches!(exit, ExitReason::Halt));
    assert_eq!(ctx.read_vreg(v2), 15);
}
#[test]
fn test_conditional_branch() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x1000);
    let mut interp = SmirInterpreter::new();

    // Build: if (1) goto taken else goto not_taken
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    let v_cond = builder.alloc_vreg();
    let v_result = builder.alloc_vreg();

    let taken = builder.create_block(0x1100);
    let not_taken = builder.create_block(0x1200);

    // Entry block
    builder.push_op(
        0x1000,
        OpKind::Mov {
            dst: v_cond,
            src: SrcOperand::Imm(1),
            width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::CondBranch {
        cond: v_cond,
        true_target: taken,
        false_target: not_taken,
    });

    // Taken block
    builder.switch_to_block(taken);
    builder.push_op(
        0x1100,
        OpKind::Mov {
            dst: v_result,
            src: SrcOperand::Imm(100),
            width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::Trap {
        kind: TrapKind::Halt,
    });

    // Not taken block
    builder.switch_to_block(not_taken);
    builder.push_op(
        0x1200,
        OpKind::Mov {
            dst: v_result,
            src: SrcOperand::Imm(200),
            width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::Trap {
        kind: TrapKind::Halt,
    });

    let func = builder.finish();

    for block in &func.blocks {
        interp.add_block(block.guest_pc, block.clone());
    }

    ctx.pc = 0x1000;
    let exit = interp.run(&mut ctx, &mut memory);

    assert!(matches!(exit, ExitReason::Halt));
    assert_eq!(ctx.read_vreg(v_result), 100);
}
