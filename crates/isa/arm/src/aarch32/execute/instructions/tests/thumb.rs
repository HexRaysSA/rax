use super::*;

#[test]
fn thumb_pc_reads_are_the_instruction_address_plus_four() {
    // ADD r0, pc and MOV r0, pc (T16) at 0x1002 read 0x1006.
    let t16 = |hw| rax_model_arm::decoder::ThumbDecoder::decode_16bit(hw).unwrap();
    for hw in [0x4478, 0x4678] {
        let mut cpu = thumb_cpu(0x1002);
        let mut mem = make_mem();
        completes(Executor::new(&mut cpu, &mut mem).execute(&t16(hw)));
        assert_eq!(cpu.regs[0], 0x1006, "{hw:#06x}");
    }
    // A32's MOV r0, pc at 0x1000 reads 0x1008.
    let mut cpu = make_cpu();
    cpu.regs[15] = 0x1000;
    let mut mem = make_mem();
    completes(Executor::new(&mut cpu, &mut mem).execute(&a32(0xe1a0_000f)));
    assert_eq!(cpu.regs[0], 0x1008);
}

/// T32 byte and halfword loads with Rt = 15 are PLD, PLDW, PLI and
/// unallocated hints (ARM DDI 0406C.d A6.3.8 and A6.3.9). They cannot abort
/// and do not write the PC.
#[test]
fn t32_loads_to_the_pc_of_less_than_a_word_are_hints() {
    for raw in [
        0xf891_f000, // PLD [r1]
        0xf811_f002, // PLD [r1, r2]
        0xf811_fc04, // PLD [r1, #-4]
        0xf89f_f008, // PLD [pc, #8]
        0xf8b1_f000, // PLDW [r1]
        0xf831_f002, // PLDW [r1, r2]
        0xf991_f000, // PLI [r1]
        0xf911_f002, // PLI [r1, r2]
        0xf9b1_f000, // unallocated hint
    ] {
        for base in [0x2001, 0xffff_f001] {
            let mut cpu = thumb_cpu(0x1000);
            cpu.cp15.sctlr.set_a(true);
            cpu.regs[1] = base;
            let before = cpu.regs;
            let mut mem = make_mem();
            completes(Executor::new(&mut cpu, &mut mem).execute(&t32(raw)));
            assert_eq!(cpu.regs, before, "{raw:#010x}");
        }
    }
}

#[test]
fn t32_vldr_literal_reads_from_the_aligned_pc_plus_four() {
    // VLDR d0, [pc, #8] at 0x1002: Align(0x1006, 4) + 8 = 0x100c.
    let mut cpu = thumb_cpu(0x1002);
    cpu.vfp.fpexc = 0x4000_0000;
    let mut mem = make_mem();
    mem.write_word(0x100c, 0x5566_7788).unwrap();
    mem.write_word(0x1010, 0x1122_3344).unwrap();
    completes(Executor::new(&mut cpu, &mut mem).execute(&t32(0xed9f_0b02)));
    assert_eq!(cpu.vfp.dregs[0], 0x1122_3344_5566_7788);
}

#[test]
fn t32_coprocessor_moves_reach_the_system_registers() {
    // MRC p15, 0, r0, c13, c0, 3 (TPIDRURO) and VMRS r0, FPSCR at PL0.
    let mut cpu = thumb_cpu(0x1000);
    cpu.cpsr.mode = ProcessorMode::User as u8;
    cpu.vfp.fpexc = 0x4000_0000;
    cpu.cp15.tpidruro = 0x1234_5678;
    let mut mem = make_mem();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    completes(exec.execute(&t32(0xee1d_0f70)));
    assert_eq!(exec.cpu.regs[0], 0x1234_5678);
    exec.cpu.vfp.fpscr = Fpscr::from_bits(0x0300_0000);
    completes(exec.execute(&t32(0xeef1_0a10)));
    assert_eq!(exec.cpu.regs[0], 0x0300_0000);
}

#[test]
fn t32_advanced_simd_reads_its_u_bit_from_bit_28() {
    // VMAX.S8 and VMAX.U8 d0, d1, d2 with lane 0 holding 0x80 and 0x01:
    // the signed maximum is 0x01, the unsigned one 0x80.
    for (raw, max) in [(0xef01_0602, 0x01), (0xff01_0602, 0x80)] {
        let mut cpu = thumb_cpu(0x1000);
        cpu.vfp.fpexc = 0x4000_0000;
        cpu.vfp.dregs[1] = 0x80;
        cpu.vfp.dregs[2] = 0x01;
        let mut mem = make_mem();
        completes(Executor::new(&mut cpu, &mut mem).execute(&t32(raw)));
        assert_eq!(cpu.vfp.dregs[0], max, "{raw:#010x}");
    }
}

#[test]
fn t32_exclusives_use_the_t32_register_layout() {
    let mut cpu = thumb_cpu(0x1000);
    cpu.regs[1] = 0x2000;
    let mut mem = make_mem();
    mem.write_word(0x2004, 0xaabb_ccdd).unwrap();
    let mut exec = Executor::new(&mut cpu, &mut mem);

    // LDREX r0, [r1, #4]; STREX r2, r0, [r1, #4] succeeds once.
    completes(exec.execute(&t32(0xe851_0f01)));
    assert_eq!(exec.cpu.regs[0], 0xaabb_ccdd);
    exec.cpu.regs[0] = 0x0102_0304;
    completes(exec.execute(&t32(0xe841_0201)));
    assert_eq!(exec.cpu.regs[2], 0);
    assert_eq!(exec.mem.read_word(0x2004).unwrap(), 0x0102_0304);
    exec.cpu.regs[0] = 0xdead_beef;
    completes(exec.execute(&t32(0xe841_0201)));
    assert_eq!(exec.cpu.regs[2], 1);
    assert_eq!(exec.mem.read_word(0x2004).unwrap(), 0x0102_0304);

    // LDREXB r0, [r1]; STREXB r3, r0, [r1]: Rt in 15:12, Rd in 3:0.
    exec.mem.write_word(0x2000, 0x0000_0077).unwrap();
    completes(exec.execute(&t32(0xe8d1_0f4f)));
    assert_eq!(exec.cpu.regs[0], 0x77);
    exec.cpu.regs[0] = 0x66;
    completes(exec.execute(&t32(0xe8c1_0f43)));
    assert_eq!(exec.cpu.regs[3], 0);
    assert_eq!(exec.mem.read_word(0x2000).unwrap(), 0x66);

    // LDREXD r2, r5, [r1]; STREXD r4, r2, r5, [r1]: any two registers.
    exec.mem.write_word(0x2000, 0x1111_1111).unwrap();
    exec.mem.write_word(0x2004, 0x2222_2222).unwrap();
    completes(exec.execute(&t32(0xe8d1_257f)));
    assert_eq!(
        (exec.cpu.regs[2], exec.cpu.regs[5]),
        (0x1111_1111, 0x2222_2222)
    );
    exec.cpu.regs[2] = 0x3333_3333;
    exec.cpu.regs[5] = 0x4444_4444;
    completes(exec.execute(&t32(0xe8c1_2574)));
    assert_eq!(exec.cpu.regs[4], 0);
    assert_eq!(exec.mem.read_word(0x2000).unwrap(), 0x3333_3333);
    assert_eq!(exec.mem.read_word(0x2004).unwrap(), 0x4444_4444);
    // LDREXD r2, r2, [r1]: Rt == Rt2 is UNPREDICTABLE, made UNDEFINED.
    assert!(matches!(
        exec.execute(&t32(0xe8d1_227f)),
        ExecResult::Undefined
    ));

    // STL r0, [r1] and LDA r0, [r1]: Rt in 15:12 for both.
    exec.cpu.regs[0] = 0x5555_5555;
    completes(exec.execute(&t32(0xe8c1_0faf)));
    assert_eq!(exec.mem.read_word(0x2000).unwrap(), 0x5555_5555);
    exec.cpu.regs[0] = 0;
    completes(exec.execute(&t32(0xe8d1_0faf)));
    assert_eq!(exec.cpu.regs[0], 0x5555_5555);

    // CLREX drops the reservation LDREX took.
    completes(exec.execute(&t32(0xe851_0f01)));
    completes(exec.execute(&t32(0xf3bf_8f2f)));
    completes(exec.execute(&t32(0xe841_0201)));
    assert_eq!(exec.cpu.regs[2], 1);
}

#[test]
fn t32_table_branches_index_from_the_pc_plus_four() {
    // TBB [pc, r0] at 0x1000: the table starts at 0x1004, and entry 1 (3)
    // branches to 0x1004 + 2 * 3.
    let mut cpu = thumb_cpu(0x1000);
    cpu.regs[0] = 1;
    let mut mem = make_mem();
    mem.write_byte(0x1005, 3).unwrap();
    let result = Executor::new(&mut cpu, &mut mem).execute(&t32(0xe8df_f000));
    assert!(matches!(result, ExecResult::Branch(0x100a)), "{result:?}");

    // TBH [r1, r2, lsl #1]: entry 2 (0x10) of the table at 0x2000.
    let mut cpu = thumb_cpu(0x1000);
    cpu.regs[1] = 0x2000;
    cpu.regs[2] = 2;
    mem.write_halfword(0x2004, 0x10).unwrap();
    let result = Executor::new(&mut cpu, &mut mem).execute(&t32(0xe8d1_f012));
    assert!(matches!(result, ExecResult::Branch(0x1024)), "{result:?}");
}

#[test]
fn t32_msr_and_mrs_move_the_apsr() {
    let mut cpu = thumb_cpu(0x1000);
    cpu.cpsr.mode = ProcessorMode::User as u8;
    cpu.regs[0] = 0xf800_0000;
    cpu.regs[1] = 0x000f_0000;
    let mut mem = make_mem();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    // MSR APSR_nzcvq, r0; MSR APSR_g, r1; MRS r2, APSR.
    completes(exec.execute(&t32(0xf380_8800)));
    completes(exec.execute(&t32(0xf381_8400)));
    completes(exec.execute(&t32(0xf3ef_8200)));
    let psr = &exec.cpu.cpsr;
    assert!(psr.n && psr.z && psr.c && psr.v && psr.q);
    assert_eq!(psr.ge, 0xf);
    assert_eq!(exec.cpu.regs[2] & 0xf80f_0000, 0xf80f_0000);
    assert_eq!(exec.cpu.regs[2] & 0x1f, ProcessorMode::User as u32);
}

/// The pseudocode of MRS masks the bits for IT, J, IL and T out of the CPSR.
#[test]
fn mrs_reads_the_execution_state_as_zero() {
    let mut cpu = thumb_cpu(0x1000);
    // All flags and masks, IL, and the last instruction of an IT block that
    // always runs.
    cpu.cpsr = Psr::from_u32(0xf81f_ebf3);
    let mut mem = make_mem();
    // MRS r2, CPSR.
    completes(Executor::new(&mut cpu, &mut mem).execute(&t32(0xf3ef_8200)));
    assert_eq!(cpu.regs[2], 0xf80f_03d3);
}

#[test]
fn hints_barriers_and_udf_execute_as_the_architecture_defines() {
    let mut cpu = thumb_cpu(0x1000);
    let mut mem = make_mem();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    // NOP.W, SEVL.W, CSDB, DBG #5, DMB ISH, DSB SY, ISB SY, SB (T32), and
    // A32's CSDB: the hints without an effect here execute as NOP.
    for raw in [
        0xf3af_8000,
        0xf3af_8005,
        0xf3af_8014,
        0xf3af_80f5,
        0xf3bf_8f5b,
        0xf3bf_8f4f,
        0xf3bf_8f6f,
        0xf3bf_8f70,
    ] {
        completes(exec.execute(&t32(raw)));
    }
    exec.cpu.cpsr.t = false;
    completes(exec.execute(&a32(0xe320_f014)));
    exec.cpu.cpsr.t = true;
    // WFE.W waits.
    assert!(matches!(exec.execute(&t32(0xf3af_8002)), ExecResult::Halt));
    // UDF.W #0.
    assert!(matches!(
        exec.execute(&t32(0xf7f0_a000)),
        ExecResult::Exception(ExceptionType::UndefinedInstruction)
    ));
}

#[test]
fn standalone_wfe_consumes_an_event_before_hcr_admission() {
    for thumb in [false, true] {
        let mut cpu = make_cpu();
        cpu.configure_fp_profile(rax_core::guest::Aarch32Isa::V7AVirt);
        cpu.set_nonsecure(true);
        cpu.cpsr.t = thumb;
        cpu.cp15.hcr = 1 << 14;
        let mut mem = make_mem();
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let (sev, wfe, wfi) = if thumb {
            (t32(0xf3af_8004), t32(0xf3af_8002), t32(0xf3af_8003))
        } else {
            (a32(0xe320_f004), a32(0xe320_f002), a32(0xe320_f003))
        };

        completes(exec.execute(&sev));
        completes(exec.execute_with_interrupt_wakeup(&wfi, true, false));
        completes(exec.execute(&wfe));
        let expected = if thumb { 0x0600_0001 } else { 0x07e0_0001 };
        assert!(matches!(
            exec.execute(&wfe),
            ExecResult::Exception(ExceptionType::HypervisorTrap {
                syndrome,
                undefined: false,
            }) if syndrome == expected
        ));
    }
}

#[test]
fn standalone_sevl_and_exception_return_signal_only_the_executing_pe() {
    use crate::aarch32::cpu::events::EventGroup;
    use rax_core::guest::Aarch32Isa;
    use std::sync::Arc;

    let group = Arc::new(EventGroup::default());
    let mut sender = make_cpu();
    let mut peer = make_cpu();
    for cpu in [&mut sender, &mut peer] {
        cpu.configure_fp_profile(Aarch32Isa::V8A32);
        cpu.join_event_group(&group);
    }
    let mut sender_mem = make_mem();
    let mut peer_mem = make_mem();
    let mut sender = Executor::new(&mut sender, &mut sender_mem);
    let mut peer = Executor::new(&mut peer, &mut peer_mem);
    let wfe = a32(0xe320_f002);

    completes(sender.execute(&a32(0xe320_f005))); // SEVL.
    assert!(matches!(peer.execute(&wfe), ExecResult::Halt));
    completes(sender.execute(&wfe));
    assert!(matches!(sender.execute(&wfe), ExecResult::Halt));

    sender.cpu.regs[14] = 0x200;
    sender.cpu.spsr_svc = sender.cpu.cpsr.clone();
    assert!(matches!(
        sender.execute(&a32(0xe1b0_f00e)), // MOVS PC, LR.
        ExecResult::Branch(0x200)
    ));
    assert!(matches!(peer.execute(&wfe), ExecResult::Halt));
    completes(sender.execute(&wfe));
}

#[test]
fn standalone_armv6t2_event_hints_are_nops() {
    for thumb in [false, true] {
        let mut cpu = make_cpu();
        cpu.configure_fp_profile(rax_core::guest::Aarch32Isa::V6T2);
        cpu.cpsr.t = thumb;
        let mut mem = make_mem();
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let (sev, wfe) = if thumb {
            (t32(0xf3af_8004), t32(0xf3af_8002))
        } else {
            (a32(0xe320_f004), a32(0xe320_f002))
        };
        completes(exec.execute(&wfe));
        completes(exec.execute(&sev));
        assert!(!exec.cpu.take_event());
    }
}

#[test]
fn t32_stmia_and_ldmdb_of_sp_move_it_their_own_way() {
    let mut cpu = thumb_cpu(0x1000);
    cpu.regs[13] = 0x3000;
    cpu.regs[4] = 0x4444;
    cpu.regs[5] = 0x5555;
    let mut mem = make_mem();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    // STMIA sp!, {r4, r5} stores upward from SP.
    completes(exec.execute(&t32(0xe8ad_0030)));
    assert_eq!(exec.mem.read_word(0x3000).unwrap(), 0x4444);
    assert_eq!(exec.mem.read_word(0x3004).unwrap(), 0x5555);
    assert_eq!(exec.cpu.regs[13], 0x3008);
    // LDMDB sp!, {r4, r5} loads them back from below it.
    exec.cpu.regs[4] = 0;
    exec.cpu.regs[5] = 0;
    completes(exec.execute(&t32(0xe93d_0030)));
    assert_eq!((exec.cpu.regs[4], exec.cpu.regs[5]), (0x4444, 0x5555));
    assert_eq!(exec.cpu.regs[13], 0x3000);
}

#[test]
fn thumb_adr_is_the_word_aligned_pc_plus_or_minus_its_offset() {
    // Encodings from LLVM 23.1.1: ADR r1, #24 (T1), ADR.W r0, #291 (ADDW
    // r0, pc), ADR.W r0, #-16 (SUBW r0, pc). At 0x1002 the base is
    // Align(0x1006, 4) = 0x1004; the flags are unchanged.
    let t16 = |hw| rax_model_arm::decoder::ThumbDecoder::decode_16bit(hw).unwrap();
    for (insn, rd, want) in [
        (t16(0xa106), 1, 0x1004 + 24),
        (t32(0xf20f_1023), 0, 0x1004 + 291),
        (t32(0xf2af_0010), 0, 0x1004 - 16),
    ] {
        let mut cpu = thumb_cpu(0x1002);
        cpu.regs[0] = 0x5555_0000;
        cpu.cpsr.n = true;
        cpu.cpsr.c = true;
        let mut mem = make_mem();
        completes(Executor::new(&mut cpu, &mut mem).execute(&insn));
        assert_eq!(cpu.regs[rd], want, "{:#010x}", insn.raw);
        let psr = &cpu.cpsr;
        assert!(psr.n && !psr.z && psr.c && !psr.v, "{:#010x}", insn.raw);
    }
}

#[test]
fn t32_ldrd_and_strd_use_the_encoded_second_register() {
    // Encodings from LLVM 23.1.1.
    let mut cpu = thumb_cpu(0x1000);
    cpu.regs[0] = 0x2000;
    cpu.regs[6] = 0x6666_6666;
    let mut mem = make_mem();
    mem.write_word(0x200c, 0x1111_1111).unwrap();
    mem.write_word(0x2010, 0x2222_2222).unwrap();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    // LDRD r5, r1, [r0, #12]: not Rt+1 (r6).
    completes(exec.execute(&t32(0xe9d0_5103)));
    assert_eq!(
        (exec.cpu.regs[5], exec.cpu.regs[1]),
        (0x1111_1111, 0x2222_2222)
    );
    assert_eq!(exec.cpu.regs[6], 0x6666_6666);
    // STRD r2, r7, [r3, #-8]!
    exec.cpu.regs[2] = 0xaaaa_aaaa;
    exec.cpu.regs[7] = 0xbbbb_bbbb;
    exec.cpu.regs[3] = 0x3008;
    completes(exec.execute(&t32(0xe963_2702)));
    assert_eq!(exec.mem.read_word(0x3000).unwrap(), 0xaaaa_aaaa);
    assert_eq!(exec.mem.read_word(0x3004).unwrap(), 0xbbbb_bbbb);
    assert_eq!(exec.cpu.regs[3], 0x3000);
    // LDRD r0, r1, [pc, #8] at 0x1012: Align(0x1016, 4) + 8 = 0x101c.
    exec.cpu.regs[15] = 0x1012;
    exec.mem.write_word(0x101c, 0x3333_3333).unwrap();
    exec.mem.write_word(0x1020, 0x4444_4444).unwrap();
    completes(exec.execute(&t32(0xe9df_0102)));
    assert_eq!(
        (exec.cpu.regs[0], exec.cpu.regs[1]),
        (0x3333_3333, 0x4444_4444)
    );
    // LDRD r2, r3, [r4], #16
    exec.cpu.regs[4] = 0x3000;
    completes(exec.execute(&t32(0xe8f4_2304)));
    assert_eq!(
        (exec.cpu.regs[2], exec.cpu.regs[3]),
        (0xaaaa_aaaa, 0xbbbb_bbbb)
    );
    assert_eq!(exec.cpu.regs[4], 0x3010);
}

#[test]
fn t32_halfword_products_accumulate_into_a_register_pair() {
    // Encodings from LLVM 23.1.1: smlal<x><y> r1, r2, r3, r4. The halfwords
    // are 0x7fff and -0x8000 in r3, and -2 and 2 in r4.
    for (raw, want) in [
        (0xfbc3_1284, 0x1_0000_0000 - 0xfffe), // SMLALBB
        (0xfbc3_1294, 0x1_0000_0000 + 0xfffe), // SMLALBT
        (0xfbc3_12a4, 0x1_0001_0000),          // SMLALTB
        (0xfbc3_12b4, 0xffff_0000u64),         // SMLALTT
    ] {
        let mut cpu = thumb_cpu(0x1000);
        cpu.regs[1] = 0;
        cpu.regs[2] = 1;
        cpu.regs[3] = 0x8000_7fff;
        cpu.regs[4] = 0x0002_fffe;
        let flags = cpu.cpsr.to_u32();
        let mut mem = make_mem();
        completes(Executor::new(&mut cpu, &mut mem).execute(&t32(raw)));
        let pair = u64::from(cpu.regs[2]) << 32 | u64::from(cpu.regs[1]);
        assert_eq!(pair, want, "{raw:#010x}");
        assert_eq!(cpu.cpsr.to_u32(), flags, "{raw:#010x}");
    }
}

/// The target of BLX (immediate) is a word address. Its encoding is UNDEFINED
/// with the H bit (`aarch32_BL_i_T2_A` in
/// `docs/architecture/arm/asl/arm_instrs.asl`).
#[test]
fn t32_blx_exists_only_for_word_addresses() {
    let run = |raw: u32| {
        let mut cpu = thumb_cpu(0x1002);
        let mut mem = make_mem();
        let result = Executor::new(&mut cpu, &mut mem).execute(&t32(raw));
        (result, cpu.regs[14], cpu.cpsr.t)
    };
    let (result, link, is_thumb) = run(0xf000_e802);
    assert!(matches!(result, ExecResult::Branch(0x1008)), "{result:?}");
    assert_eq!((link, is_thumb), (0x1007, false));
    let (result, link, is_thumb) = run(0xf000_e803);
    assert!(matches!(result, ExecResult::Undefined), "{result:?}");
    assert_eq!((link, is_thumb), (0, true));
}

#[test]
fn thumb_cps_masks_only_above_user_mode_and_bxj_is_bx() {
    let t16 = |hw| rax_model_arm::decoder::ThumbDecoder::decode_16bit(hw).unwrap();
    // CPSID if, then CPSIE i (T1): a NOP in User mode.
    let mut cpu = thumb_cpu(0x1000);
    cpu.cpsr.mode = ProcessorMode::User as u8;
    cpu.cpsr.i = false;
    cpu.cpsr.f = false;
    let mut mem = make_mem();
    completes(Executor::new(&mut cpu, &mut mem).execute(&t16(0xb673)));
    assert!(!cpu.cpsr.i && !cpu.cpsr.f);
    // In Supervisor mode CPSID if sets both masks and CPSIE i clears I.
    cpu.cpsr.mode = ProcessorMode::Supervisor as u8;
    completes(Executor::new(&mut cpu, &mut mem).execute(&t16(0xb673)));
    assert!(cpu.cpsr.i && cpu.cpsr.f && !cpu.cpsr.a);
    completes(Executor::new(&mut cpu, &mut mem).execute(&t16(0xb662)));
    assert!(!cpu.cpsr.i && cpu.cpsr.f);
    // BXJ r3 to an A32 address leaves Thumb state.
    cpu.regs[3] = 0x2000;
    let result = Executor::new(&mut cpu, &mut mem).execute(&t32(0xf3c3_8f00));
    assert!(matches!(result, ExecResult::Branch(0x2000)), "{result:?}");
    assert!(!cpu.cpsr.t);
}

#[test]
fn neon_alignment_qualifiers_fault_before_any_access() {
    // Encodings from LLVM 23.1.1 (llvm-mc -triple=armv7a); the alignment
    // each asks for is the ASL decode's (AArch32.CheckAlignment with
    // AccType_VEC: checked whatever SCTLR.A says).
    let run = |insn: &DecodedInsn, rn: usize, addr: u32| {
        let mut cpu = make_cpu();
        cpu.vfp.fpexc = 0x4000_0000;
        cpu.regs[rn] = addr;
        cpu.cpsr.t = insn.state.is_thumb();
        let mut mem = make_mem();
        let result = Executor::new(&mut cpu, &mut mem).execute(insn);
        (result, cpu.regs[rn], mem.read_word(addr & !3).unwrap())
    };
    for (raw, align, form) in [
        (0xf420_071f, 8, "vld1.8 {d0}, [r0:64]"),
        (0xf4a0_055f, 4, "vld2.16 {d0[1], d1[1]}, [r0:32]"),
        (0xf4a0_0fdf, 16, "vld4.32 {d0[]-d3[]}, [r0:128]"),
        (0xf420_041f, 8, "vld3.8 {d0-d2}, [r0:64]"),
        (0xf4a0_035f, 4, "vld4.8 {d0[2]-d3[2]}, [r0:32]"),
    ] {
        let insn = a32(raw);
        let bad = 0x2000 + align / 2;
        let (result, ..) = run(&insn, 0, bad);
        assert!(
            matches!(result, ExecResult::MemoryFault(MemoryError::Unaligned(a)) if a == bad),
            "{form}: {result:?}"
        );
        completes(run(&insn, 0, 0x2000 + align).0);
    }
    // No qualifier: an element at any address (MemU).
    completes(run(&a32(0xf420_070f), 0, 0x2004).0);
    completes(run(&a32(0xf420_078f), 0, 0x2002).0);
    // vst1.32 {d1}, [r2:64]!: neither the store nor the writeback happens.
    let (result, r2, word) = run(&a32(0xf402_179d), 2, 0x3004);
    assert!(matches!(
        result,
        ExecResult::MemoryFault(MemoryError::Unaligned(0x3004))
    ));
    assert_eq!((r2, word), (0x3004, 0));
    // The T32 encoding of vld1.8 {d0}, [r0:64].
    let (result, ..) = run(&t32(0xf920_071f), 0, 0x2004);
    assert!(matches!(
        result,
        ExecResult::MemoryFault(MemoryError::Unaligned(0x2004))
    ));
}

/// The elements of an access without an alignment qualifier are read and
/// written with MemU, which checks the alignment when SCTLR.A is set. VLD1.64
/// and VST1.64 check the one of 8 bytes (`aarch32_VLD1_m_A` in
/// `docs/architecture/arm/asl/arm_instrs.asl`).
#[test]
fn neon_elements_have_to_be_aligned_with_alignment_checks() {
    let run = |raw: u32, addr: u32, is_strict: bool| {
        let mut cpu = make_cpu();
        cpu.vfp.fpexc = 0x4000_0000;
        cpu.regs[0] = addr;
        cpu.cp15.sctlr.set_a(is_strict);
        let mut mem = make_mem();
        Executor::new(&mut cpu, &mut mem).execute(&a32(raw))
    };
    for (raw, size, form) in [
        (0xf420_070f, 1, "vld1.8 {d0}, [r0]"),
        (0xf420_074f, 2, "vld1.16 {d0}, [r0]"),
        (0xf420_078f, 4, "vld1.32 {d0}, [r0]"),
        (0xf420_07cf, 8, "vld1.64 {d0}, [r0]"),
        (0xf400_07cf, 8, "vst1.64 {d0}, [r0]"),
        (0xf400_088f, 4, "vst2.32 {d0, d1}, [r0]"),
        (0xf420_044f, 2, "vld3.16 {d0-d2}, [r0]"),
        (0xf4a0_080f, 4, "vld1.32 {d0[0]}, [r0]"),
        (0xf480_050f, 2, "vst2.16 {d0[0], d1[0]}, [r0]"),
        (0xf4a0_0e8f, 4, "vld3.32 {d0[]-d2[]}, [r0]"),
    ] {
        completes(run(raw, 0x2000 + size, true));
        completes(run(raw, 0x2000 + size / 2, false));
        let bad = 0x2001;
        match run(raw, bad, true) {
            ExecResult::MemoryFault(MemoryError::Unaligned(address)) => {
                assert!(size > 1 && address == bad, "{form}: {address:#x}");
            }
            result => {
                assert_eq!(size, 1, "{form}: {result:?}");
                completes(result);
            }
        }
        if size == 8 {
            let result = run(raw, 0x2004, true);
            assert!(
                matches!(
                    result,
                    ExecResult::MemoryFault(MemoryError::Unaligned(0x2004))
                ),
                "{form}: {result:?}"
            );
        }
    }
}
