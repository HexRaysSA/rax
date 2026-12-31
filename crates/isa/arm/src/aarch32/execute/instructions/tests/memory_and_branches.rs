use super::*;

#[test]
fn test_thumb_it_instruction_does_not_retire_its_own_state() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    let decoder = rax_model_arm::decoder::Decoder::new_thumb();
    let insn = decoder.decode(&0xbf08u16.to_le_bytes()).unwrap(); // it eq

    cpu.cpsr.t = true;
    let advance_it = cpu.cpsr.t && cpu.cpsr.in_it_block();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert!(!advance_it);
    assert!(cpu.cpsr.in_it_block());
    assert_eq!(cpu.cpsr.it_condition(), Condition::EQ as u8);
}

#[test]
fn test_thumb_it_false_predicate_skips_following_instruction() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    let decoder = rax_model_arm::decoder::Decoder::new_thumb();
    let insn = decoder.decode(&0x2001u16.to_le_bytes()).unwrap(); // movs r0, #1

    cpu.cpsr.t = true;
    cpu.cpsr.z = false;
    cpu.cpsr.set_it_state(Condition::EQ as u8, 0b1000);
    cpu.regs[0] = 0x55;

    let advance_it = cpu.cpsr.t && cpu.cpsr.in_it_block();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 0x55);
    assert!(advance_it);
    cpu.cpsr.advance_it_state();
    assert!(!cpu.cpsr.in_it_block());
}

#[test]
fn test_ldr_str() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    mem.write_word(0x100, 0xDEADBEEF).unwrap();

    cpu.regs[1] = 0x100;

    let insn = make_insn(Mnemonic::LDR, 0xE5910000, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 0xDEADBEEF);
}

#[test]
fn test_mul() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[1] = 7;
    cpu.regs[2] = 6;

    let insn = make_insn(Mnemonic::MUL, 0xE0000291, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 42);
}

#[test]
fn test_condition_ne() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.cpsr.z = true;
    cpu.regs[0] = 0;

    let mut insn = make_insn(Mnemonic::MOV, 0x13A00001, false);
    insn.cond = Some(Condition::NE);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 0);
}

#[test]
fn test_svc() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    let insn = make_insn(Mnemonic::SVC, 0xEF00007B, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    if let ExecResult::Exception(ExceptionType::SupervisorCall(imm)) = result {
        assert_eq!(imm, 123);
    } else {
        panic!("Expected SupervisorCall exception");
    }
}

#[test]
fn test_a64_noop_hints_continue() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    for (mnemonic, raw) in [
        (Mnemonic::DGH, 0xd503_20df),
        (Mnemonic::BTI, 0xd503_241f),
        (Mnemonic::WFET, 0xd503_1000),
        (Mnemonic::WFIT, 0xd503_1021),
    ] {
        let insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4);
        let result = Executor::new(&mut cpu, &mut mem).execute(&insn);
        assert!(matches!(result, ExecResult::Continue));
    }
}

#[test]
fn test_a64_barriers_continue() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    for (mnemonic, raw) in [
        (Mnemonic::DSB, 0xd503_3f9f),
        (Mnemonic::DMB, 0xd503_3fbf),
        (Mnemonic::ISB, 0xd503_3fdf),
        (Mnemonic::SB, 0xd503_30ff),
    ] {
        let insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4);
        let result = Executor::new(&mut cpu, &mut mem).execute(&insn);
        assert!(matches!(result, ExecResult::Continue));
    }
}

#[test]
fn test_ldrex_strex() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    mem.write_word(0x100, 0x12345678).unwrap();
    cpu.regs[1] = 0x100;
    cpu.regs[3] = 0xDEADBEEF; // Set this before creating executor

    // LDREX R0, [R1] followed by STREX R2, R3, [R1]
    // Must use same executor to maintain exclusive monitor state
    let ldrex = make_insn(Mnemonic::LDXR, 0xE1910F9F, false);
    let strex = make_insn(Mnemonic::STXR, 0xE1812F93, false);

    let mut exec = Executor::new(&mut cpu, &mut mem);

    // Execute LDREX
    let result = exec.execute(&ldrex);
    assert!(matches!(result, ExecResult::Continue));

    // Execute STREX - should succeed because LDREX was just done
    let result = exec.execute(&strex);
    assert!(matches!(result, ExecResult::Continue));

    // Drop executor to check cpu/mem state
    drop(exec);

    assert_eq!(cpu.regs[0], 0x12345678); // LDREX loaded value
    assert_eq!(cpu.regs[2], 0); // STREX success
    assert_eq!(mem.read_word(0x100).unwrap(), 0xDEADBEEF); // Memory updated
}

#[test]
fn test_strex_fails_without_ldrex() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    mem.write_word(0x100, 0x12345678).unwrap();
    cpu.regs[1] = 0x100;
    cpu.regs[3] = 0xDEADBEEF;

    // STREX without LDREX should fail
    let strex = make_insn(Mnemonic::STXR, 0xE1812F93, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&strex);
    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[2], 1); // Failure

    // Memory should be unchanged
    assert_eq!(mem.read_word(0x100).unwrap(), 0x12345678);
}

#[test]
fn test_sdiv_udiv() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[1] = 100;
    cpu.regs[2] = 7;

    // SDIV R0, R1, R2
    let sdiv = make_insn(Mnemonic::SDIV, 0xE710F211, false);
    {
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let result = exec.execute(&sdiv);
        assert!(matches!(result, ExecResult::Continue));
    }
    assert_eq!(cpu.regs[0], 14);

    // Test division by zero
    cpu.regs[2] = 0;
    {
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let result = exec.execute(&sdiv);
        assert!(matches!(result, ExecResult::Continue));
    }
    assert_eq!(cpu.regs[0], 0);
}

#[test]
fn test_exception_handling() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    cpu.regs[15] = 0x1000;

    let mut exec = Executor::new(&mut cpu, &mut mem);
    exec.take_exception(ExceptionType::SupervisorCall(0));

    // Should be in SVC mode
    assert_eq!(cpu.cpsr.mode, ProcessorMode::Supervisor as u8);
    // IRQ should be disabled
    assert!(cpu.cpsr.i);
    // Should be in ARM mode
    assert!(!cpu.cpsr.t);
    // PC should be at SVC vector
    assert_eq!(cpu.regs[15], 0x08);
}

#[test]
fn test_bfc_bfi() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[0] = 0xFFFFFFFF;

    // BFC R0, #4, #8 - clear bits 4-11
    let bfc = make_insn(Mnemonic::BFC, 0xE7CB021F, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&bfc);
    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 0xFFFFF00F);
}

#[test]
fn test_bitfield_full_width_bounds() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[0] = 0xFFFF_FFFF;
    let bfc = make_insn(Mnemonic::BFC, a32_bitfield_raw(0, 15, 0, 31), false);
    let result = Executor::new(&mut cpu, &mut mem).execute(&bfc);
    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 0);

    cpu.regs[0] = 0;
    cpu.regs[1] = 0x89AB_CDEF;
    let bfi = make_insn(Mnemonic::BFI, a32_bitfield_raw(0, 1, 0, 31), false);
    let result = Executor::new(&mut cpu, &mut mem).execute(&bfi);
    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 0x89AB_CDEF);

    cpu.regs[1] = 0x7654_3210;
    let ubfx = make_insn(Mnemonic::UBFX, a32_bitfield_raw(2, 1, 0, 31), false);
    let result = Executor::new(&mut cpu, &mut mem).execute(&ubfx);
    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[2], 0x7654_3210);

    cpu.regs[1] = 0x8000_0001;
    let sbfx = make_insn(Mnemonic::SBFX, a32_bitfield_raw(3, 1, 0, 31), false);
    let result = Executor::new(&mut cpu, &mut mem).execute(&sbfx);
    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[3], 0x8000_0001);
}

#[test]
fn test_bitfield_invalid_bounds_are_undefined() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[0] = 0xDEAD_BEEF;
    cpu.regs[1] = 0xFFFF_FFFF;
    let bfi = make_insn(Mnemonic::BFI, a32_bitfield_raw(0, 1, 8, 3), false);
    let result = Executor::new(&mut cpu, &mut mem).execute(&bfi);
    assert!(matches!(result, ExecResult::Undefined));
    assert_eq!(cpu.regs[0], 0xDEAD_BEEF);

    let ubfx = make_insn(Mnemonic::UBFX, a32_bitfield_raw(0, 1, 16, 31), false);
    let result = Executor::new(&mut cpu, &mut mem).execute(&ubfx);
    assert!(matches!(result, ExecResult::Undefined));
    assert_eq!(cpu.regs[0], 0xDEAD_BEEF);
}

/// The accesses the pseudocode makes with `MemA` (LDM/STM in every mode,
/// PUSH/POP of a list, LDRD/STRD, VLDR/VSTR, VLDM/VSTM) fault on an address
/// that is not word-aligned whatever SCTLR.A says, at the lowest address
/// accessed and before anything is written; a plain LDR is `MemU`, and
/// LDRD needs only word alignment.
#[test]
fn multi_word_accesses_need_word_alignment() {
    let a32 = |raw| rax_model_arm::decoder::Aarch32Decoder::decode(raw).unwrap();
    let t16 = |hw| rax_model_arm::decoder::ThumbDecoder::decode_16bit(hw).unwrap();
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    for a in (0x100..0x140).step_by(4) {
        mem.write_word(a, 0x1111_1111 * (a / 4 % 16)).unwrap();
    }
    cpu.regs[2] = 0x2222;
    cpu.regs[3] = 0x3333;
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let fault = |r: ExecResult| match r {
        ExecResult::MemoryFault(MemoryError::Unaligned(a)) => Some(a),
        _ => None,
    };
    // (instruction, base in r1, the fault address)
    for (raw, base, at) in [
        (0xE891_000C, 0x102, 0x102), // ldm r1, {r2, r3}
        (0xE8B1_000C, 0x102, 0x102), // ldm r1!, {r2, r3}
        (0xE931_000C, 0x10A, 0x102), // ldmdb r1!, {r2, r3}
        (0xE981_0004, 0x101, 0x105), // stmib r1, {r2}
        (0xE881_000C, 0x103, 0x103), // stm r1, {r2, r3}
        (0xE1C1_20D0, 0x102, 0x102), // ldrd r2, r3, [r1]
        (0xE1E1_20D8, 0x0FA, 0x102), // ldrd r2, r3, [r1, #8]!
        (0xE1C1_20F0, 0x102, 0x102), // strd r2, r3, [r1]
        (0xED91_0B00, 0x102, 0x102), // vldr d0, [r1]
        (0xED81_0B00, 0x102, 0x102), // vstr d0, [r1]
        (0xED91_0A00, 0x101, 0x101), // vldr s0, [r1]
        (0xEC91_0B02, 0x106, 0x106), // vldmia r1, {d0}
        (0xECA1_0B02, 0x106, 0x106), // vstmia r1!, {d0}
    ] {
        exec.cpu.regs[1] = base;
        assert_eq!(fault(exec.execute(&a32(raw))), Some(at), "{raw:#010x}");
        assert_eq!(exec.cpu.regs[1], base, "{raw:#010x}: no writeback");
        assert_eq!((exec.cpu.regs[2], exec.cpu.regs[3]), (0x2222, 0x3333));
    }
    // T16 PUSH and POP take the list's words from SP (POP {r0} too).
    exec.cpu.regs[13] = 0x122;
    assert_eq!(fault(exec.execute(&t16(0xB50C))), Some(0x116)); // push {r2, r3, lr}
    assert_eq!(fault(exec.execute(&t16(0xBC04))), Some(0x122)); // pop {r2}
    assert_eq!(exec.cpu.regs[13], 0x122);
    // Word-aligned LDRD, and a plain LDR anywhere.
    exec.cpu.regs[1] = 0x104;
    assert!(matches!(
        exec.execute(&a32(0xE1C1_20D0)),
        ExecResult::Continue
    ));
    assert_eq!(
        (exec.cpu.regs[2], exec.cpu.regs[3]),
        (0x1111_1111, 0x2222_2222)
    );
    exec.cpu.regs[1] = 0x101;
    assert!(matches!(
        exec.execute(&a32(0xE591_4000)),
        ExecResult::Continue
    ));
    assert_eq!(exec.cpu.regs[4], 0x1100_0000);
    assert!(mem.read_word(0x100).unwrap() == 0 && mem.read_word(0x104).unwrap() == 0x1111_1111);
}

/// A data abort restores the base, also if the instruction loads it. The kernel
/// maps the page and runs the instruction again. Another register that the
/// instruction loaded before the abort has its new value.
#[test]
fn a_faulting_load_of_several_registers_keeps_its_base() {
    const END: u32 = 0x1_0000;
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    cpu.cpsr.mode = ProcessorMode::Supervisor as u8;
    mem.write_word(END - 4, 0x5555_5555).unwrap();
    // ldm r1, {r1, r2}; ldmib r1, {r0, r1}; ldm r1, {r1, r2, pc};
    // ldm r1, {r1, r2}^; pop {r1, r2, sp}
    for (raw, base, loaded) in [
        (0xe891_0006, END - 4, None),
        (0xe991_0003, END - 8, Some(0usize)),
        (0xe891_8006, END - 4, None),
        (0xe8d1_0006, END - 4, None),
        (0xe8bd_2006, END - 4, Some(1)),
    ] {
        cpu.regs = std::array::from_fn(|register| 0x100 + register as u32);
        cpu.regs[1] = base;
        cpu.regs[13] = base;
        let mut expected = (cpu.regs, cpu.regs_usr);
        if let Some(register) = loaded {
            expected.0[register] = 0x5555_5555;
        }
        let result = Executor::new(&mut cpu, &mut mem).execute(&a32(raw));
        assert!(
            matches!(result, ExecResult::MemoryFault(_)),
            "{raw:#010x}: {result:?}"
        );
        assert_eq!((cpu.regs, cpu.regs_usr), expected, "{raw:#010x}");
    }
}

/// MRRC and MCRR (not LDC/STC): CNTPCT and CNTVCT (CNTPCT less CNTVOFF)
/// through MRRC, which PL0 reaches as CNTKCTL's PL0PCTEN and PL0VCTEN
/// allow, as it reaches CNTFRQ with either; CNTKCTL and MCRR need PL1; an
/// MRRC with Rt or Rt2 the PC, or both the same, is UNDEFINED.
#[test]
fn mrrc_reads_the_generic_counters_as_cntkctl_allows() {
    let dec = |raw| rax_model_arm::decoder::Aarch32Decoder::decode(raw).unwrap();
    assert_eq!(dec(0xEC51_0F1E).mnemonic, Mnemonic::MRRC);
    assert_eq!(dec(0xEC41_0F1E).mnemonic, Mnemonic::MCRR);
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    cpu.cpsr.mode = ProcessorMode::User as u8;
    cpu.cp15.cntpct = 0x1_2345_6789;
    cpu.cp15.cntvoff = 0x100;
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let (vct, pct) = (0xEC51_0F1E, 0xEC51_0F0E); // mrrc p15, {1, 0}, r0, r1, c14
    let (frq, kctl) = (0xEE1E_2F10, 0xEE1E_2F11); // mrc p15, 0, r2, c14, {c0, c1}, 0
    let undef = |r: ExecResult| matches!(r, ExecResult::Undefined);
    for raw in [vct, pct, frq, kctl] {
        assert!(
            undef(exec.execute(&dec(raw))),
            "{raw:#010x} without CNTKCTL"
        );
    }
    exec.cpu.cp15.cntkctl = 1 << 1; // PL0VCTEN, as Linux sets it
    assert!(matches!(exec.execute(&dec(vct)), ExecResult::Continue));
    assert_eq!((exec.cpu.regs[0], exec.cpu.regs[1]), (0x2345_6689, 1));
    assert!(matches!(exec.execute(&dec(frq)), ExecResult::Continue));
    assert_eq!(exec.cpu.regs[2], exec.cpu.cp15.cntfrq);
    for raw in [pct, kctl, 0xEC41_0F1E, 0xEC50_0F1E, 0xEC5F_0F1E] {
        assert!(undef(exec.execute(&dec(raw))), "{raw:#010x}");
    }
    exec.cpu.cp15.cntkctl = 1 << 0; // PL0PCTEN
    assert!(matches!(exec.execute(&dec(pct)), ExecResult::Continue));
    assert_eq!((exec.cpu.regs[0], exec.cpu.regs[1]), (0x2345_6789, 1));
    // PL1 reaches all of them, and writes CNTKCTL.
    exec.cpu.cpsr.mode = ProcessorMode::Supervisor as u8;
    exec.cpu.cp15.cntkctl = 0;
    exec.cpu.regs[3] = 3;
    assert!(matches!(
        exec.execute(&dec(0xEE0E_3F11)), // mcr p15, 0, r3, c14, c1, 0
        ExecResult::Continue
    ));
    assert!(matches!(exec.execute(&dec(kctl)), ExecResult::Continue));
    assert_eq!(exec.cpu.regs[2], 3);
    assert!(matches!(exec.execute(&dec(vct)), ExecResult::Continue));
    assert_eq!(exec.cpu.regs[0], 0x2345_6689);
}
