use super::*;

#[test]
fn test_add_immediate() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[1] = 100;

    let insn = make_insn(Mnemonic::ADD, 0xE2810032, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 150);
}

#[test]
fn t32_literal_load_uses_aligned_pc_plus_four_and_signed_u_offset() {
    for (raw, rt, address, value) in [
        (0xf8df_0123, 0, 0x1127, 0x1122_3344),
        (0xf85f_1123, 1, 0x0ee1, 0x5566_7788),
    ] {
        let mut cpu = make_cpu();
        cpu.regs[15] = 0x1002;
        cpu.cpsr.t = true;
        let mut mem = make_mem();
        mem.write_word(address, value).unwrap();
        let insn = rax_model_arm::decoder::ThumbDecoder::decode_32bit(raw).unwrap();
        let result = Executor::new(&mut cpu, &mut mem).execute(&insn);
        assert!(matches!(result, ExecResult::Continue), "{raw:#010x}");
        assert_eq!(cpu.regs[rt], value, "{raw:#010x}");
    }
}

#[test]
fn most_significant_multiply_preserves_result_bits_after_signed_overflow() {
    for (arm, thumb, rn, rm, ra, expected) in [
        (
            0xe750_3211,
            0xfb51_3002,
            i32::MIN,
            i32::MIN,
            i32::MAX,
            0xbfff_ffff,
        ),
        (
            0xe750_32d1,
            0xfb61_3002,
            i32::MIN,
            i32::MIN,
            i32::MIN,
            0x4000_0000,
        ),
        (
            0xe750_3211,
            0xfb51_3002,
            65_536,
            32_768,
            i32::MAX,
            0x7fff_ffff,
        ),
        (
            0xe750_3231,
            0xfb51_3012,
            65_536,
            32_768,
            i32::MAX,
            0x8000_0000,
        ),
        (
            0xe750_32f1,
            0xfb61_3012,
            -65_536,
            32_768,
            i32::MAX,
            0x8000_0000,
        ),
        (0xe750_f231, 0xfb51_f012, 65_536, 32_768, i32::MAX, 1),
    ] {
        for insn in [a32(arm), t32(thumb)] {
            let mut cpu = make_cpu();
            cpu.cpsr.t = insn.state.is_thumb();
            cpu.cpsr.q = true;
            cpu.cpsr.v = true;
            let saved_flags = cpu.cpsr.to_u32();
            cpu.regs[1..4].copy_from_slice(&[rn as u32, rm as u32, ra as u32]);
            let result = Executor::new(&mut cpu, &mut make_mem()).execute(&insn);
            completes(result);
            assert_eq!(cpu.regs[0], expected, "{:#010x}", insn.raw);
            assert_eq!(cpu.cpsr.to_u32(), saved_flags, "{:#010x}", insn.raw);
        }
    }
}

#[test]
fn ssat_32_returns_the_shifted_operand_without_saturating() {
    for (arm, thumb, operand, expected) in [
        (0xe6bf_0011, 0xf301_001f, 0x8000_0000, 0x8000_0000),
        (0xe6bf_0011, 0xf301_001f, 0x7fff_ffff, 0x7fff_ffff),
        (0xe6bf_0191, 0xf301_00df, 0x1000_0000, 0x8000_0000),
        (0xe6bf_01d1, 0xf321_00df, 0x8000_0000, 0xf000_0000),
    ] {
        for insn in [a32(arm), t32(thumb)] {
            for q in [false, true] {
                let mut cpu = make_cpu();
                cpu.cpsr.t = insn.state.is_thumb();
                cpu.cpsr.q = q;
                cpu.regs[1] = operand;
                let result = Executor::new(&mut cpu, &mut make_mem()).execute(&insn);
                completes(result);
                assert_eq!(cpu.regs[0], expected, "{:#010x}", insn.raw);
                assert_eq!(cpu.cpsr.q, q, "{:#010x}", insn.raw);
            }
        }
    }
}

#[test]
fn extend_byte_and_halfword_use_the_rotation_of_each_encoding() {
    for (arm, thumb16, thumb32, expected) in [
        (
            0xe6af_0071,
            0xb268,
            0xfa4f_f081,
            [0xffff_ff8f, 0xffff_ffab, 0x34, 0xffff_ff97],
        ),
        (
            0xe6bf_0071,
            0xb228,
            0xfa0f_f081,
            [0xffff_ab8f, 0x34ab, 0xffff_9734, 0xffff_8f97],
        ),
        (0xe6ef_0071, 0xb2e8, 0xfa5f_f081, [0x8f, 0xab, 0x34, 0x97]),
        (
            0xe6ff_0071,
            0xb2a8,
            0xfa1f_f081,
            [0xab8f, 0x34ab, 0x9734, 0x8f97],
        ),
    ] {
        let check = |insn: DecodedInsn, source: usize, expected| {
            let mut cpu = make_cpu();
            cpu.cpsr.t = insn.state.is_thumb();
            cpu.regs[source] = 0x9734_ab8f;
            let flags = cpu.cpsr.to_u32();
            completes(Executor::new(&mut cpu, &mut make_mem()).execute(&insn));
            assert_eq!(cpu.regs[0], expected, "{:#010x}", insn.raw);
            assert_eq!(cpu.cpsr.to_u32(), flags, "{:#010x}", insn.raw);
        };
        for (rotate, result) in expected.into_iter().enumerate() {
            check(a32(arm | (rotate as u32) << 10), 1, result);
            check(t32(thumb32 | (rotate as u32) << 4), 1, result);
        }
        let insn = rax_model_arm::decoder::ThumbDecoder::decode_16bit(thumb16).unwrap();
        check(insn, 5, expected[0]);
    }
}

#[test]
fn test_adds_sets_flags() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[1] = 0xFFFFFFFF;

    let insn = make_insn(Mnemonic::ADDS, 0xE2910001, true);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 0);
    assert!(cpu.cpsr.z);
    assert!(cpu.cpsr.c);
}

#[test]
fn test_sub_immediate() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[1] = 100;

    let insn = make_insn(Mnemonic::SUB, 0xE241001E, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 70);
}

#[test]
fn test_mov_immediate() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    let insn = make_insn(Mnemonic::MOV, 0xE3A000FF, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 0xFF);
}

#[test]
fn test_cmp_sets_flags() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[0] = 50;

    let insn = make_insn(Mnemonic::CMP, 0xE3500032, true);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert!(cpu.cpsr.z);
    assert!(cpu.cpsr.c);
}

#[test]
fn test_branch() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[15] = 0x1000;

    let insn = make_insn(Mnemonic::B, 0xEA000040, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    if let ExecResult::Branch(target) = result {
        assert_eq!(target, 0x1000 + 8 + 0x100);
    } else {
        panic!("Expected Branch result");
    }
}

#[test]
fn test_a32_blx_immediate_preserves_halfword_target() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[15] = 0xc016_0864;

    let insn = DecodedInsn::new(Mnemonic::BLX, ExecutionState::Aarch32, 0xfbff_fa91, 4)
        .with_operand(rax_model_arm::decoder::Operand::Label(-0x15ba));
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    if let ExecResult::Branch(target) = result {
        assert_eq!(target, 0xc015_f2b2);
        assert_eq!(cpu.regs[14], 0xc016_0868);
        assert!(cpu.cpsr.t);
    } else {
        panic!("Expected Branch result");
    }
}

#[test]
fn test_thumb_undefined_exception_lr_points_after_halfword() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[15] = 0x2000;
    cpu.cpsr.t = true;
    cpu.cpsr.mode = ProcessorMode::Supervisor as u8;
    let mut exec = Executor::new(&mut cpu, &mut mem);
    exec.take_exception(ExceptionType::UndefinedInstruction);

    assert_eq!(cpu.regs[14], 0x2002);
    assert_eq!(cpu.regs[15], 0x04);
    assert_eq!(cpu.cpsr.mode, ProcessorMode::Undefined as u8);
    assert!(!cpu.cpsr.t);
    assert_eq!(cpu.spsr_und.t, true);
}

#[test]
fn test_msr_cpsr_control_does_not_change_execution_state() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.cpsr.t = false;
    cpu.cpsr.mode = ProcessorMode::Irq as u8;
    cpu.regs_irq[0] = 0x2000;
    cpu.regs_svc[0] = 0x3000;
    cpu.regs[0] = (ProcessorMode::Supervisor as u32) | (1 << 7) | (1 << 6) | (1 << 5);

    let insn = DecodedInsn::new(Mnemonic::MSR, ExecutionState::Aarch32, 0xe121_07f0, 4);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.cpsr.mode, ProcessorMode::Supervisor as u8);
    assert!(cpu.cpsr.i);
    assert!(cpu.cpsr.f);
    assert!(!cpu.cpsr.t);
    assert_eq!(cpu.regs[13], 0x3000);
}

#[test]
fn test_user_mode_mcr_cp15_is_undefined_and_does_not_mutate_state() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.cpsr.mode = ProcessorMode::User as u8;
    cpu.regs[0] = 0xffff_ffff;
    let original_sctlr = cpu.cp15.sctlr.bits();

    let insn = make_insn(Mnemonic::MCR, cp15_transfer_raw(0, 1, 0, 0, 0), false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Undefined));
    assert_eq!(cpu.cp15.sctlr.bits(), original_sctlr);
}

#[test]
fn test_user_mode_mrc_cp15_is_undefined_and_does_not_expose_state() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.cpsr.mode = ProcessorMode::User as u8;
    cpu.cp15.ttbr0 = 0x1234_5000;
    cpu.regs[1] = 0xdead_beef;

    let insn = make_insn(Mnemonic::MRC, cp15_transfer_raw(1, 2, 0, 0, 0), false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Undefined));
    assert_eq!(cpu.regs[1], 0xdead_beef);
}

/// PL0's CP15 transfers: the thread ID registers (TPIDRURO read-only)
/// and, when SCTLR.CP15BEN is set, the barriers; never the MCR2/MRC2
/// forms, nor another coprocessor.
#[test]
fn pl0_cp15_reaches_only_the_thread_ids_and_enabled_barriers() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    cpu.cpsr.mode = ProcessorMode::User as u8;
    cpu.cp15.tpidruro = 0x1111_2222;
    cpu.regs[0] = 0x3333_4444;
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let mut run = |mnemonic, raw| exec.execute(&make_insn(mnemonic, raw, false));
    // MCR TPIDRURW, MRC it back; MRC TPIDRURO; MCR TPIDRURO is UNDEFINED.
    assert!(matches!(
        run(Mnemonic::MCR, cp15_transfer_raw(0, 13, 0, 0, 2)),
        ExecResult::Continue
    ));
    assert!(matches!(
        run(Mnemonic::MRC, cp15_transfer_raw(1, 13, 0, 0, 2)),
        ExecResult::Continue
    ));
    assert!(matches!(
        run(Mnemonic::MRC, cp15_transfer_raw(2, 13, 0, 0, 3)),
        ExecResult::Continue
    ));
    assert!(matches!(
        run(Mnemonic::MCR, cp15_transfer_raw(0, 13, 0, 0, 3)),
        ExecResult::Undefined
    ));
    // TPIDRPRW, another opc1, and MRC2 are UNDEFINED.
    for (mnemonic, raw) in [
        (Mnemonic::MRC, cp15_transfer_raw(3, 13, 0, 0, 4)),
        (Mnemonic::MRC, cp15_transfer_raw(3, 13, 1, 0, 3)),
        (
            Mnemonic::MRC,
            0xF000_0000 | cp15_transfer_raw(3, 13, 0, 0, 3),
        ),
    ] {
        assert!(
            matches!(run(mnemonic, raw), ExecResult::Undefined),
            "{raw:#010x}"
        );
    }
    // DMB, DSB, and ISB with SCTLR.CP15BEN clear.
    let barriers = [
        cp15_transfer_raw(0, 7, 0, 10, 5),
        cp15_transfer_raw(0, 7, 0, 10, 4),
        cp15_transfer_raw(0, 7, 0, 5, 4),
    ];
    for raw in barriers {
        assert!(
            matches!(run(Mnemonic::MCR, raw), ExecResult::Undefined),
            "{raw:#010x}"
        );
    }
    // Another coprocessor's transfer.
    let cp14 = (cp15_transfer_raw(3, 0, 0, 1, 0) & !(0xF << 8)) | (14 << 8);
    assert!(matches!(run(Mnemonic::MRC, cp14), ExecResult::Undefined));
    assert_eq!(cpu.cp15.tpidrurw, 0x3333_4444);
    assert_eq!(cpu.cp15.tpidruro, 0x1111_2222);
    assert_eq!(cpu.regs[1..4], [0x3333_4444, 0x1111_2222, 0]);

    // With SCTLR.CP15BEN set, the barriers execute.
    cpu.cp15.sctlr = crate::aarch32::system::cp15::Sctlr::from_bits(1 << 5);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    for raw in barriers {
        let result = exec.execute(&make_insn(Mnemonic::MCR, raw, false));
        assert!(matches!(result, ExecResult::Continue), "{raw:#010x}");
    }
}

/// MSR's byte mask selects GE[3:0] (bits 19:16) at any privilege
/// (`CPSRWriteByInstr`, `SPSRWriteByInstr`); at PL0 the mode and the
/// interrupt masks stay.
#[test]
fn msr_writes_ge_by_its_byte_mask() {
    // MSR CPSR_<mask>, r0; bit 22 selects the SPSR.
    let msr = |mask: u32| make_insn(Mnemonic::MSR, 0xE120_F000 | (mask << 16), false);
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    cpu.cpsr.mode = ProcessorMode::User as u8;
    // N, Z, C, V, GE = 0b1010; System mode with I, F, and E clear.
    cpu.regs[0] = 0xF00A_001F;
    let mut exec = Executor::new(&mut cpu, &mut mem);
    assert!(matches!(exec.execute(&msr(0b0100)), ExecResult::Continue));
    assert_eq!((exec.cpu.cpsr.ge, exec.cpu.cpsr.n), (0xA, false));
    // At PL0 only NZCVQ (31:27), GE (19:16), and E (9) are written.
    let before = exec.cpu.cpsr.to_u32();
    assert!(matches!(exec.execute(&msr(0b1111)), ExecResult::Continue));
    let written = 0xF80F_0200;
    assert_eq!(
        cpu.cpsr.to_u32(),
        (before & !written) | (0xF00A_001F & written)
    );
    assert_eq!(cpu.cpsr.mode, ProcessorMode::User as u8);

    cpu.cpsr.mode = ProcessorMode::Supervisor as u8;
    let mut spsr_g = msr(0b0100);
    spsr_g.raw |= 1 << 22;
    let result = Executor::new(&mut cpu, &mut mem).execute(&spsr_g);
    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.get_current_spsr().map(|s| s.ge), Some(0xA));
}

/// `SETEND` writes CPSR.E in every mode (`aarch32_SETEND_A`). ARMv8 disables
/// it with SCTLR.SED, and with HSCTLR.SED in Hyp mode, and ARMv5 has none.
#[test]
fn setend_selects_the_data_order_unless_it_is_disabled() {
    use crate::aarch32::system::cp15::Sctlr;
    use rax_core::guest::Aarch32Isa;
    use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
    use rax_model_arm::decoder::{Decoder, ThumbDecoder};

    let [v5, v6, v7] =
        [Aarch32Isa::V5TEJ, Aarch32Isa::V6K, Aarch32Isa::V7AVirt].map(Aarch32CoreProfile::for_isa);
    let v8 = Aarch32CoreProfile::cortex_a32_v8a32();
    let sed = Sctlr::from_bits(1 << 8);
    let clear = Sctlr::from_bits(0);
    let (user, hyp) = (ProcessorMode::User, ProcessorMode::Hyp);
    let supervisor = ProcessorMode::Supervisor;
    for (profile, mode, sctlr, hsctlr, exists) in [
        (v5, supervisor, clear, clear, false),
        (v6, user, clear, clear, true),
        // Bit 8 is SCTLR.S before ARMv7, and reserved in ARMv7.
        (v6, supervisor, sed, clear, true),
        (v7, supervisor, sed, clear, true),
        (v8, user, clear, sed, true),
        (v8, user, sed, clear, false),
        (v8, hyp, sed, clear, true),
        (v8, hyp, clear, sed, false),
    ] {
        for (word, thumb, big_endian) in [
            (0xf101_0200_u32, false, true),
            (0xf101_0000, false, false),
            (0xb658, true, true),
            (0xb650, true, false),
        ] {
            let mut cpu = make_cpu();
            cpu.configure_core_profile(profile);
            cpu.change_mode(mode);
            cpu.cpsr.t = thumb;
            cpu.cpsr.e = !big_endian;
            cpu.cp15.sctlr = sctlr;
            cpu.cp15.hsctlr = hsctlr;
            let insn = if thumb {
                ThumbDecoder::decode_16bit(word as u16).unwrap()
            } else {
                Decoder::new_arm().decode(&word.to_le_bytes()).unwrap()
            };
            assert_eq!(insn.mnemonic, Mnemonic::SETEND);
            let result = Executor::new(&mut cpu, &mut make_mem()).execute(&insn);
            let context = format!("{:?} {mode:?} {word:#x}: {result:?}", profile.isa);
            assert_eq!(matches!(result, ExecResult::Continue), exists, "{context}");
            assert_eq!(cpu.cpsr.e == big_endian, exists, "{context}");
        }
    }
}

/// Runs T16 halfwords as the instruction cycle does: the IT state advances
/// after each instruction in an IT block.
fn run_t16(cpu: &mut Armv7Cpu, mem: &mut FlatMemory, code: &[u16]) -> Vec<ExecResult> {
    code.iter()
        .map(|&hw| {
            let insn = rax_model_arm::decoder::ThumbDecoder::decode_16bit(hw).unwrap();
            let in_it = cpu.cpsr.in_it_block();
            let result = Executor::new(cpu, mem).execute(&insn);
            if in_it {
                cpu.cpsr.advance_it_state();
            }
            result
        })
        .collect()
}

/// Inside an IT block a 16-bit data-processing instruction leaves the flags
/// (`setflags = !InITBlock()`), so `itt eq; moveq; moveq` runs both; CMP
/// still sets them, and outside the block the same encodings do.
#[test]
fn t16_data_processing_in_an_it_block_leaves_the_flags() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    cpu.cpsr.t = true;
    cpu.cpsr.z = true;
    // itt eq; moveq r2, #1; moveq r3, #7
    let results = run_t16(&mut cpu, &mut mem, &[0xbf04, 0x2201, 0x2307]);
    assert!(results.iter().all(|r| matches!(r, ExecResult::Continue)));
    assert_eq!((cpu.regs[2], cpu.regs[3]), (1, 7));
    assert!(cpu.cpsr.z && !cpu.cpsr.in_it_block());
    // it eq; cmpeq r2, #2 (1 - 2: N, not Z or C); it ne; addne r4, r2, #1
    run_t16(&mut cpu, &mut mem, &[0xbf08, 0x2a02, 0xbf18, 0x1c54]);
    assert_eq!(cpu.regs[4], 2);
    assert_eq!((cpu.cpsr.n, cpu.cpsr.z, cpu.cpsr.c), (true, false, false));
    // movs r5, #0 outside a block.
    run_t16(&mut cpu, &mut mem, &[0x2500]);
    assert_eq!((cpu.cpsr.n, cpu.cpsr.z), (false, true));
}

/// SVC and BKPT immediates: A1's imm24 and imm12:imm4, T1's imm8
/// (`llvm-mc`: `svc #0x123456` = 0xef123456, `bkpt #0x1234` = 0xe1212374,
/// `svc #0x12` = 0xdf12, `bkpt #0x34` = 0xbe34).
#[test]
fn svc_and_bkpt_immediates_follow_the_instruction_set() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    let a32 = |raw| rax_model_arm::decoder::Aarch32Decoder::decode(raw).unwrap();
    let t16 = |hw| rax_model_arm::decoder::ThumbDecoder::decode_16bit(hw).unwrap();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    assert!(matches!(
        exec.execute(&a32(0xef12_3456)),
        ExecResult::Exception(ExceptionType::SupervisorCall(0x12_3456))
    ));
    assert!(matches!(
        exec.execute(&a32(0xe121_2374)),
        ExecResult::Exception(ExceptionType::Breakpoint(0x1234))
    ));
    assert!(matches!(
        exec.execute(&t16(0xdf12)),
        ExecResult::Exception(ExceptionType::SupervisorCall(0x12))
    ));
    assert!(matches!(
        exec.execute(&t16(0xbe34)),
        ExecResult::Exception(ExceptionType::Breakpoint(0x34))
    ));
}

/// ARMv8's LDA/STL and LDAEX/STLEX (one thread sees plain loads, stores,
/// and exclusives), and the natural alignment every exclusive and ordered
/// access requires whatever SCTLR.A says.
#[test]
fn acquire_release_and_exclusive_accesses_are_aligned() {
    let dec = |raw| rax_model_arm::decoder::Aarch32Decoder::decode(raw).unwrap();
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    mem.write_word(0x100, 0x8765_4321).unwrap();
    cpu.regs[1] = 0x100;
    cpu.regs[3] = 0x101;
    cpu.regs[5] = 0x102;
    let mut exec = Executor::new(&mut cpu, &mut mem);
    // lda r0, [r1]; ldab r2, [r3]; ldah r4, [r5]
    for raw in [0xe191_0c9f, 0xe1d3_2c9f, 0xe1f5_4c9f] {
        assert!(matches!(exec.execute(&dec(raw)), ExecResult::Continue));
    }
    assert_eq!(
        (exec.cpu.regs[0], exec.cpu.regs[2], exec.cpu.regs[4]),
        (0x8765_4321, 0x43, 0x8765)
    );
    // stlh r4, [r5]: the halfword at 0x102.
    exec.cpu.regs[4] = 0xAAAA_1234;
    assert!(matches!(
        exec.execute(&dec(0xe1e5_fc94)),
        ExecResult::Continue
    ));
    // ldaex r0, [r1]; stlex r9, r0, [r1]: the pair succeeds.
    assert!(matches!(
        exec.execute(&dec(0xe191_0e9f)),
        ExecResult::Continue
    ));
    assert!(matches!(
        exec.execute(&dec(0xe181_9e90)),
        ExecResult::Continue
    ));
    assert_eq!(exec.cpu.regs[9], 0);
    // Unaligned: lda r0, [r3]; stl r0, [r3]; ldrex r0, [r3]; strex r2,
    // r0, [r3]; ldah r4, [r3].
    for raw in [
        0xe193_0c9f,
        0xe183_fc90,
        0xe193_0f9f,
        0xe183_2f90,
        0xe1f3_4c9f,
    ] {
        assert_eq!(
            match exec.execute(&dec(raw)) {
                ExecResult::MemoryFault(e) => Some(e),
                _ => None,
            },
            Some(MemoryError::Unaligned(0x101)),
            "{raw:#010x}"
        );
    }
    assert_eq!(mem.read_word(0x100).unwrap(), 0x1234_4321);
}

/// VMRS and VMSR reach only FPSCR at PL0; FPSID, MVFR0-2, and FPEXC need
/// PL1.
#[test]
fn pl0_vmrs_and_vmsr_reach_only_fpscr() {
    let vmrs = |reg: u32, rt: u32| 0x0EF0_0A10 | (reg << 16) | (rt << 12);
    let vmsr = |reg: u32, rt: u32| 0x0EE0_0A10 | (reg << 16) | (rt << 12);
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    cpu.cpsr.mode = ProcessorMode::User as u8;
    cpu.vfp.fpexc = 0x4000_0000;
    cpu.regs[0] = 0x0300_0000;
    cpu.regs[5] = 0x5555_5555;
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let mut run = |mnemonic, raw| exec.execute(&make_insn(mnemonic, raw, false));
    assert!(matches!(
        run(Mnemonic::VMSR, vmsr(1, 0)),
        ExecResult::Continue
    ));
    assert!(matches!(
        run(Mnemonic::VMRS, vmrs(1, 1)),
        ExecResult::Continue
    ));
    for reg in [0, 5, 6, 7, 8] {
        assert!(
            matches!(run(Mnemonic::VMRS, vmrs(reg, 5)), ExecResult::Undefined),
            "{reg}"
        );
        assert!(
            matches!(run(Mnemonic::VMSR, vmsr(reg, 5)), ExecResult::Undefined),
            "{reg}"
        );
    }
    assert_eq!(cpu.regs[1], 0x0300_0000);
    assert_eq!((cpu.regs[5], cpu.vfp.fpexc), (0x5555_5555, 0x4000_0000));

    // PL1 still reads FPEXC and MVFR0.
    cpu.cpsr.mode = ProcessorMode::Supervisor as u8;
    let mut exec = Executor::new(&mut cpu, &mut mem);
    assert!(matches!(
        exec.execute(&make_insn(Mnemonic::VMRS, vmrs(8, 5), false)),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[5], 0x4000_0700);
}

#[test]
fn a32_arm11_vfp_id_reads_depend_on_mode_and_enable() {
    use rax_model_arm::decoder::{Aarch32Decoder, ThumbDecoder};

    for thumb in [false, true] {
        for user in [false, true] {
            for enabled in [false, true] {
                for cp_access in [0, 1, 3] {
                    for (reg, value) in [(0, 0x4141_20b5), (5, 0), (6, 0), (7, 0x1111_1111)] {
                        let mut cpu = make_cpu();
                        let mut mem = make_mem();
                        cpu.vfp.fpsid = 0x4101_20b5;
                        cpu.vfp.mvfr0 = 0x1111_1111;
                        cpu.vfp.mvfr1 = 0;
                        cpu.vfp.mvfr2 = 0;
                        cpu.vfp.fpexc = u32::from(enabled) << 30;
                        cpu.cp15.cpacr =
                            crate::aarch32::system::cp15::Cpacr::from_bits(cp_access * 0x0050_0000);
                        cpu.cpsr.mode = if user {
                            ProcessorMode::User
                        } else {
                            ProcessorMode::Supervisor
                        } as u8;
                        cpu.cpsr.t = thumb;
                        cpu.regs[2] = 0xdead_beef;
                        let word = 0xeef0_2a10 | (reg << 16);
                        let instruction = if thumb {
                            ThumbDecoder::decode_32bit(word)
                        } else {
                            Aarch32Decoder::decode(word)
                        }
                        .unwrap();
                        let outcome = Executor::new(&mut cpu, &mut mem).execute(&instruction);
                        let allowed = !thumb
                            && reg != 5
                            && cp_access != 0
                            && (!user || enabled && cp_access == 3);
                        assert_eq!(
                            matches!(outcome, ExecResult::Continue),
                            allowed,
                            "{:?}",
                            (thumb, user, enabled, cp_access, reg, outcome)
                        );
                        assert_eq!(cpu.regs[2], if allowed { value } else { 0xdead_beef });
                    }
                }
            }
        }
    }
}

#[test]
fn a32_arm11_coprocessor_controls_use_armv6_register_layouts() {
    use rax_model_arm::decoder::Aarch32Decoder;

    let mut cpu = make_cpu();
    let mut mem = make_mem();
    cpu.configure_arm11_vfp();
    cpu.regs[0] = u32::MAX;
    cpu.regs[3] = 0xffff_cc00;
    for raw in [
        0xee11_1f50, // MRC p15, 0, r1, c1, c0, 2 (reset CPACR)
        0xee01_0f50, // MCR p15, 0, r0, c1, c0, 2
        0xee11_2f50, // MRC p15, 0, r2, c1, c0, 2
        0xee01_3f51, // MCR p15, 0, r3, c1, c1, 2 (NSACR)
        0xee11_4f51, // MRC p15, 0, r4, c1, c1, 2
    ] {
        let instruction = Aarch32Decoder::decode(raw).unwrap();
        assert!(matches!(
            Executor::new(&mut cpu, &mut mem).execute(&instruction),
            ExecResult::Continue
        ));
    }
    assert_eq!(
        [cpu.regs[1], cpu.regs[2], cpu.regs[4]],
        [0, 0x00f0_0000, 0x0007_0c00]
    );
}

#[test]
fn test_privileged_mcr_mrc_cp15_still_access_state() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.cpsr.mode = ProcessorMode::Supervisor as u8;
    cpu.regs[0] = 0x1;

    let write_sctlr = make_insn(Mnemonic::MCR, cp15_transfer_raw(0, 1, 0, 0, 0), false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&write_sctlr);
    assert!(matches!(result, ExecResult::Continue));

    let read_sctlr = make_insn(Mnemonic::MRC, cp15_transfer_raw(1, 1, 0, 0, 0), false);
    let result = exec.execute(&read_sctlr);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[1], 0x1);
}

#[test]
fn test_user_mode_rfe_is_undefined_and_does_not_change_mode() {
    for mode in [ProcessorMode::User] {
        let mut cpu = make_cpu();
        let mut mem = make_mem();

        cpu.cpsr.mode = mode as u8;
        cpu.regs[0] = 0x200;
        mem.write_word(0x200, 0x1234_5678).unwrap();
        mem.write_word(0x204, ProcessorMode::Supervisor as u32)
            .unwrap();

        let insn = make_insn(Mnemonic::RFE, rfe_raw(0, false, true, true), false);
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let result = exec.execute(&insn);

        assert!(matches!(result, ExecResult::Undefined), "{mode:?}");
        assert_eq!(cpu.cpsr.mode, mode as u8, "{mode:?}");
        assert_eq!(cpu.regs[0], 0x200, "{mode:?}");
    }
}

#[test]
fn test_user_or_system_mode_srs_is_undefined_and_does_not_write_memory() {
    for mode in [ProcessorMode::User, ProcessorMode::System] {
        let mut cpu = make_cpu();
        let mut mem = make_mem();

        cpu.cpsr.mode = mode as u8;
        cpu.regs[14] = 0x1234_5678;
        cpu.regs_svc[0] = 0x200;
        mem.write_word(0x200, 0xfeed_face).unwrap();
        mem.write_word(0x204, 0xcafe_beef).unwrap();

        let insn = make_insn(
            Mnemonic::SRS,
            srs_raw(ProcessorMode::Supervisor, false, true, true),
            false,
        );
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let result = exec.execute(&insn);

        assert!(matches!(result, ExecResult::Undefined), "{mode:?}");
        assert_eq!(cpu.cpsr.mode, mode as u8, "{mode:?}");
        assert_eq!(cpu.regs_svc[0], 0x200, "{mode:?}");
        assert_eq!(mem.read_word(0x200).unwrap(), 0xfeed_face, "{mode:?}");
        assert_eq!(mem.read_word(0x204).unwrap(), 0xcafe_beef, "{mode:?}");
    }
}

#[test]
fn test_privileged_rfe_still_restores_cpsr_and_branches() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.cpsr.mode = ProcessorMode::Irq as u8;
    cpu.regs[0] = 0x200;
    mem.write_word(0x200, 0x1234_5678).unwrap();
    mem.write_word(0x204, ProcessorMode::Supervisor as u32)
        .unwrap();

    let insn = make_insn(Mnemonic::RFE, rfe_raw(0, false, true, true), false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Branch(0x1234_5678)));
    assert_eq!(cpu.cpsr.mode, ProcessorMode::Supervisor as u8);
    assert_eq!(cpu.regs[0], 0x208);
}

#[test]
fn test_fiq_stm_user_bank_stores_shared_high_registers() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.cpsr.mode = ProcessorMode::Fiq as u8;
    cpu.regs[8] = 0xf100_0008;
    cpu.regs[9] = 0xc006_163c;
    cpu.regs_usr_high[0] = 0x1111_2222;
    cpu.regs_usr_high[1] = 0x3333_4444;
    cpu.regs[13] = 0x200;

    // A32 STMDB sp!, {r8,r9}^, decoded as a PUSH alias.
    let insn = DecodedInsn::new(Mnemonic::PUSH, ExecutionState::Aarch32, 0xe96d_0300, 4);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[13], 0x1f8);
    assert_eq!(mem.read_word(0x1f8).unwrap(), 0x1111_2222);
    assert_eq!(mem.read_word(0x1fc).unwrap(), 0x3333_4444);
    assert_eq!(cpu.regs[8], 0xf100_0008);
    assert_eq!(cpu.regs[9], 0xc006_163c);
}

#[test]
fn test_fiq_ldm_user_bank_restores_shared_high_registers() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.cpsr.mode = ProcessorMode::Fiq as u8;
    cpu.regs[8] = 0xf100_0008;
    cpu.regs[9] = 0xc006_163c;
    cpu.regs_usr_high[0] = 0xaaaa_bbbb;
    cpu.regs_usr_high[1] = 0xcccc_dddd;
    cpu.regs[13] = 0x200;
    mem.write_word(0x200, 0x1111_2222).unwrap();
    mem.write_word(0x204, 0x3333_4444).unwrap();

    // A32 LDMIA sp!, {r8,r9}^, decoded as a POP alias.
    let insn = DecodedInsn::new(Mnemonic::POP, ExecutionState::Aarch32, 0xe8fd_0300, 4);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[13], 0x208);
    assert_eq!(cpu.regs_usr_high[0], 0x1111_2222);
    assert_eq!(cpu.regs_usr_high[1], 0x3333_4444);
    assert_eq!(cpu.regs[8], 0xf100_0008);
    assert_eq!(cpu.regs[9], 0xc006_163c);
}
