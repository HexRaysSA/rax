use super::*;

#[test]
fn test_legacy_exception_admission_in_hyp() {
    use rax_model_arm::decoder::Decoder;

    // Arm DDI 0406C.d section B1.3 enumerates the Hyp exceptions to
    // the ordinary privileged return and User-register transfer rules.
    let mut violations = Vec::new();
    for (name, thumb, raw) in [
        ("MOVS pc,lr", false, 0xe1b0_f00eu32),
        ("SUBS pc,lr,#4", false, 0xe25e_f004),
        ("RFEIA r0!", false, 0xf8b0_0a00),
        ("SRSIA sp!,#svc", false, 0xf8ed_0513),
        ("LDMIA r0,{r2,pc}^", false, 0xe8d0_8004),
        ("LDMIA sp!,{r2,pc}^", false, 0xe8fd_8004),
        ("LDMIA r0,{r2}^", false, 0xe8d0_0004),
        ("STMIA r0,{r2}^", false, 0xe8c0_0004),
        ("T32 SUBS pc,lr,#4", true, 0xf3de_8f04),
        ("T32 RFEIA r0!", true, 0xe9b0_c000),
        ("T32 SRSIA sp!,#svc", true, 0xe9ad_c013),
    ] {
        let decoder = if thumb {
            Decoder::new_thumb()
        } else {
            Decoder::new_arm()
        };
        let bytes = if thumb {
            raw.rotate_left(16).to_le_bytes()
        } else {
            raw.to_le_bytes()
        };
        let insn = match decoder.decode(&bytes) {
            Ok(insn) => insn,
            Err(error) => {
                violations.push(format!("{name}: decode {error:?}"));
                continue;
            }
        };
        // An aligned address detects loads, stores and writeback. An
        // unaligned address proves that instruction admission has priority.
        for base in [0x200, 0x201] {
            let mut cpu = make_cpu();
            let mut mem = make_mem();
            cpu.set_nonsecure(true);
            cpu.change_mode(ProcessorMode::Hyp);
            cpu.cpsr.t = thumb;
            cpu.spsr_hyp = Psr::from_u32(ProcessorMode::Supervisor as u32);
            cpu.regs[0] = base;
            cpu.regs[2] = 0xabcd_beef;
            cpu.regs[13] = base;
            cpu.regs[14] = 0x404;
            cpu.regs_svc[0] = base;
            let regs = cpu.regs;
            let cpsr = cpu.cpsr.to_u32();
            mem.write_word(0x200, 0x1234_5678).unwrap();
            mem.write_word(0x204, ProcessorMode::Supervisor as u32)
                .unwrap();

            let result = Executor::new(&mut cpu, &mut mem).execute(&insn);
            let unchanged = cpu.regs == regs
                && cpu.cpsr.to_u32() == cpsr
                && cpu.regs_svc[0] == base
                && mem.read_word(0x200).unwrap() == 0x1234_5678
                && mem.read_word(0x204).unwrap() == ProcessorMode::Supervisor as u32;
            if !matches!(
                result,
                ExecResult::Exception(ExceptionType::UndefinedInstruction)
            ) || !unchanged
            {
                violations.push(format!(
                    "{name}, {base:#x}: {result:?}, unchanged={unchanged}"
                ));
            }
        }
    }
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

#[test]
fn test_system_mode_can_execute_rfe() {
    use rax_model_arm::decoder::Decoder;

    for (decoder, bytes) in [
        (Decoder::new_arm(), [0x00, 0x0a, 0xb0, 0xf8]),
        (Decoder::new_thumb(), [0xb0, 0xe9, 0x00, 0xc0]),
    ] {
        let insn = decoder.decode(&bytes).unwrap();
        let mut cpu = make_cpu();
        let mut mem = make_mem();
        cpu.change_mode(ProcessorMode::System);
        cpu.cpsr.t = insn.state.is_thumb();
        cpu.regs[0] = 0x200;
        mem.write_word(0x200, 0x1234_5678).unwrap();
        mem.write_word(0x204, ProcessorMode::Supervisor as u32)
            .unwrap();
        let result = Executor::new(&mut cpu, &mut mem).execute(&insn);
        assert!(
            matches!(result, ExecResult::Branch(0x1234_5678)),
            "{result:?}"
        );
        assert_eq!(cpu.cpsr.mode, ProcessorMode::Supervisor as u8);
        assert!(!cpu.cpsr.t);
        assert_eq!(cpu.regs[0], 0x208);
    }
}

#[test]
fn armv8_exception_returns_restore_illegal_execution_status() {
    use rax_core::guest::Aarch32Isa;
    use rax_model_arm::decoder::Decoder;

    const SAVED_STATUS: u32 = 0xa805_01c0;
    const TARGET: u32 = 0x500;
    let mut mismatches = Vec::new();
    for (operation, raw, base, writeback) in [
        ("MOVS", 0xe1b0_f00eu32, 0, 0),
        ("LDMIA", 0xe8f2_8001, 2, 8),
        ("POP-form", 0xe8fd_8001, 13, 8),
        ("RFEIA", 0xf8b2_0a00, 2, 8),
        ("ERET", 0xe160_006e, 0, 0),
    ] {
        let decoded = Decoder::new_arm().decode(&raw.to_le_bytes()).unwrap();
        for (mode, legal) in [
            (0x13, true),
            (0x1f, true),
            (0x15, false),
            (0x16, false),
            (0x1a, false),
        ] {
            let mut cpu = make_cpu();
            cpu.configure_fp_profile(Aarch32Isa::V8A32);
            cpu.set_nonsecure(true);
            cpu.cp15.scr = 1;
            let saved = SAVED_STATUS | mode;
            cpu.spsr_svc = Psr::from_u32(saved);
            cpu.regs[base] = 0x200;
            cpu.regs[14] = TARGET;
            let mut memory = make_mem();
            if operation == "RFEIA" {
                memory.write_word(0x200, TARGET).unwrap();
                memory.write_word(0x204, saved).unwrap();
            } else {
                memory.write_word(0x200, 0x81).unwrap();
                memory.write_word(0x204, TARGET).unwrap();
            }
            let mut executor = Executor::new(&mut cpu, &mut memory);
            let outcome = executor.execute(&decoded);
            let expected = if legal {
                saved
            } else {
                SAVED_STATUS | (1 << 20) | 0x13
            };
            if !matches!(outcome, ExecResult::Branch(TARGET))
                || executor.cpu.cpsr.to_u32() != expected
                || executor.cpu.is_secure()
                || (writeback != 0
                    && executor.cpu.cpsr.mode == 0x13
                    && executor.cpu.regs[base] != 0x200 + writeback)
            {
                mismatches.push((
                    operation,
                    mode,
                    outcome,
                    executor.cpu.cpsr.to_u32(),
                    expected,
                ));
            }
            if !legal
                && ExceptionType::for_illegal_aarch32_state(executor.cpu)
                    != Some(ExceptionType::UndefinedInstruction)
            {
                mismatches.push((operation, mode, ExecResult::Undefined, 0, expected));
            }
        }
    }
    assert!(mismatches.is_empty(), "{mismatches:x?}");
}

#[test]
fn armv8_exception_returns_from_hyp_set_il_before_the_destination() {
    use rax_core::guest::Aarch32Isa;
    use rax_model_arm::decoder::Decoder;

    const FLAGS: u32 = 0xa805_01c0;
    const TARGET: u32 = 0x500;
    let eret = Decoder::new_arm()
        .decode(&0xe160_006eu32.to_le_bytes())
        .unwrap();
    let mov = Decoder::new_arm()
        .decode(&0xe3a0_0037u32.to_le_bytes())
        .unwrap();
    for (mode, tge, legal) in [
        (0x13, false, true),
        (0x1a, false, true),
        (0x15, false, false),
        (0x00, false, false),
        (0x16, false, false),
        (0x13, true, false),
    ] {
        let mut cpu = make_cpu();
        cpu.configure_fp_profile(Aarch32Isa::V8A32);
        cpu.cp15.scr = 1;
        cpu.set_nonsecure(true);
        cpu.change_mode(ProcessorMode::Hyp);
        cpu.cp15.hcr = u32::from(tge) << 27;
        cpu.cp15.elr_hyp = TARGET;
        cpu.spsr_hyp = Psr::from_u32(FLAGS | mode);
        let mut memory = make_mem();
        let mut executor = Executor::new(&mut cpu, &mut memory);
        executor.exclusive_monitor.address = Some(0x800);
        executor.exclusive_monitor.size = 4;
        assert!(matches!(
            executor.execute(&eret),
            ExecResult::Branch(TARGET)
        ));
        assert_eq!(executor.exclusive_monitor.address, None);
        let expected = if legal {
            FLAGS | mode
        } else {
            FLAGS | 0x0010_001a
        };
        assert_eq!(executor.cpu.cpsr.to_u32(), expected);
        assert!(!executor.cpu.is_secure());

        if legal {
            assert!(matches!(executor.execute(&mov), ExecResult::Continue));
            assert_eq!(executor.cpu.regs[0], 0x37);
        } else {
            assert!(matches!(
                executor.execute(&mov),
                ExecResult::Exception(ExceptionType::HypervisorTrap {
                    syndrome: 0x3a00_0000,
                    undefined: true,
                }),
            ));
            assert_eq!(executor.cpu.regs[0], 0);
        }
    }
}

#[test]
fn legacy_rfe_checks_destination_mode_before_writeback() {
    use rax_core::guest::Aarch32Isa;
    use rax_model_arm::decoder::Decoder;

    for thumb in [false, true] {
        let (decoder, bytes) = if thumb {
            (Decoder::new_thumb(), [0xb0, 0xe9, 0x00, 0xc0])
        } else {
            (Decoder::new_arm(), [0x00, 0x0a, 0xb0, 0xf8])
        };
        let instruction = decoder.decode(&bytes).unwrap();
        assert_eq!(instruction.mnemonic, Mnemonic::RFE);
        for (nonsecure, scr, nsacr, mode, permitted) in [
            (false, 0, 0, 0x12, true),
            (true, 1, 0, 0x11, true),
            (true, 1, 0, 0x13, true),
            (false, 0, 0, 0x15, false),
            (false, 0, 0, 0x1a, false),
            (true, 1, 0, 0x1a, false),
            (true, 1, 0, 0x16, false),
            (true, 1, 1 << 19, 0x11, false),
        ] {
            let mut cpu = make_cpu();
            cpu.configure_fp_profile(Aarch32Isa::V7AVirt);
            cpu.cpsr.t = thumb;
            cpu.set_nonsecure(nonsecure);
            cpu.cp15.scr = scr;
            cpu.cp15.nsacr = nsacr;
            cpu.regs[0] = 0x200;
            let before = cpu.cpsr.to_u32();
            let mut mem = make_mem();
            mem.write_word(0x200, 0x500).unwrap();
            mem.write_word(0x204, mode).unwrap();
            let result = Executor::new(&mut cpu, &mut mem).execute(&instruction);
            if permitted {
                assert!(matches!(result, ExecResult::Branch(0x500)), "{result:?}");
                assert_eq!(cpu.cpsr.mode, mode as u8);
                assert_eq!(cpu.regs[0], 0x208);
            } else {
                assert!(matches!(result, ExecResult::Undefined), "{result:?}");
                assert_eq!(cpu.cpsr.to_u32(), before);
                assert_eq!(cpu.regs[0], 0x200);
                assert_eq!(cpu.is_secure(), !nonsecure);
            }
        }
    }
}

#[test]
fn a32_banked_transfers_require_a_mode_with_an_spsr() {
    use rax_core::guest::Aarch32Isa;
    use rax_model_arm::decoder::Decoder;

    let decoder = Decoder::new_arm();
    let forbidden = [
        (0xe8f2_8001_u32, Mnemonic::LDMIA), // LDMIA r2!, {r0, pc}^
        (0xe8fd_8001, Mnemonic::POP),       // LDMIA sp!, {r0, pc}^
        (0xe8d2_0001, Mnemonic::LDMIA),     // LDMIA r2, {r0}^
        (0xe8c2_0001, Mnemonic::STMIA),     // STMIA r2, {r0}^
        (0xe96d_0001, Mnemonic::PUSH),      // STMDB sp!, {r0}^
        (0xe1b0_f00e, Mnemonic::MOVS),      // MOVS pc, lr
        (0xe25e_f004, Mnemonic::SUBS),      // SUBS pc, lr, #4
    ];
    for mode in [
        ProcessorMode::User,
        ProcessorMode::System,
        ProcessorMode::Hyp,
    ] {
        for (raw, expected_mnemonic) in forbidden {
            for (predicate, address) in [(14, 0x200), (14, 0x201), (0, 0x200)] {
                let raw = (raw & 0x0fff_ffff) | (predicate << 28);
                let insn = decoder.decode(&raw.to_le_bytes()).unwrap();
                assert_eq!(insn.mnemonic, expected_mnemonic);
                let mut cpu = make_cpu();
                cpu.configure_fp_profile(Aarch32Isa::V7AVirt);
                cpu.change_mode(mode);
                cpu.cpsr.z = false;
                cpu.regs[0] = 0x55;
                cpu.regs[2] = address;
                cpu.regs[13] = address;
                cpu.regs[14] = 0x500;
                let original = cpu.regs;
                let cpsr = cpu.cpsr.to_u32();
                let mut mem = make_mem();
                mem.write_word(0x1fc, 0x72).unwrap();
                mem.write_word(0x200, 0x73).unwrap();
                mem.write_word(0x204, 0x500).unwrap();
                let result = Executor::new(&mut cpu, &mut mem).execute(&insn);
                if predicate == 14 {
                    assert!(
                        matches!(
                            result,
                            ExecResult::Exception(ExceptionType::UndefinedInstruction)
                        ),
                        "{mode:?}, {raw:#010x}, address {address:#x} produced {result:?}",
                    );
                } else {
                    assert!(matches!(result, ExecResult::Continue), "{result:?}");
                }
                assert_eq!(cpu.regs, original);
                assert_eq!(cpu.cpsr.to_u32(), cpsr);
                assert_eq!(mem.read_word(0x1fc).unwrap(), 0x72);
                assert_eq!(mem.read_word(0x200).unwrap(), 0x73);
            }
        }
    }

    for (mode, raw) in [
        (ProcessorMode::Supervisor, 0xe8fd_8001_u32), // LDMIA sp!, {r0, pc}^
        (ProcessorMode::User, 0xe8bd_8001),           // POP {r0, pc}
        (ProcessorMode::System, 0xe8bd_8001),
        (ProcessorMode::Hyp, 0xe8bd_8001),
    ] {
        let insn = decoder.decode(&raw.to_le_bytes()).unwrap();
        let mut cpu = make_cpu();
        cpu.configure_fp_profile(Aarch32Isa::V7AVirt);
        cpu.change_mode(mode);
        cpu.spsr_svc.mode = ProcessorMode::Supervisor as u8;
        cpu.regs[13] = 0x200;
        let mut mem = make_mem();
        mem.write_word(0x200, 0x73).unwrap();
        mem.write_word(0x204, 0x500).unwrap();
        let result = Executor::new(&mut cpu, &mut mem).execute(&insn);
        assert!(matches!(result, ExecResult::Branch(0x500)), "{result:?}");
        assert_eq!(cpu.regs[0], 0x73);
        assert_eq!(cpu.regs[13], 0x208);
        assert_eq!(cpu.cpsr.mode, mode as u8);
    }
}

#[test]
fn armv8_thumb_returns_restore_only_admitted_it_state() {
    use crate::aarch32::system::cp15::Sctlr;
    use rax_core::guest::Aarch32Isa;
    use rax_model_arm::decoder::Decoder;

    const TARGET: u32 = 0x503;
    const FRAME: u32 = 0x200;
    let mut differences = Vec::new();
    for (hyp, code) in [
        (false, [0xb0, 0xe9, 0x00, 0xc0]), // RFEIA r0!
        (true, [0xde, 0xf3, 0x00, 0x8f]),  // ERET
    ] {
        let insn = Decoder::new_thumb().decode(&code).unwrap();
        assert_eq!(
            insn.mnemonic,
            if hyp { Mnemonic::ERET } else { Mnemonic::RFE }
        );
        let handler = if hyp {
            ProcessorMode::Hyp
        } else {
            ProcessorMode::Supervisor
        };
        for (itd, thumb, it, illegal, expected_it) in [
            (false, true, 0x0c, false, 0x0c),
            (true, true, 0x0c, false, 0),
            (true, true, 0x08, false, 0x08),
            (false, true, 0x10, false, 0),
            (false, false, 0x0c, false, 0),
            (false, true, 0x0c, true, 0),
        ] {
            let mut cpu = make_cpu();
            cpu.configure_fp_profile(Aarch32Isa::V8A32);
            cpu.set_nonsecure(true);
            cpu.cp15.scr = 1;
            cpu.change_mode(handler);
            cpu.cpsr.t = true;
            cpu.cp15.sctlr = Sctlr::from_bits(if itd != hyp { 1 << 7 } else { 0 });
            cpu.cp15.hsctlr = Sctlr::from_bits(if itd == hyp { 1 << 7 } else { 0 });
            let saved = Psr {
                mode: if illegal { 0x15 } else { handler as u8 },
                t: thumb,
                it_state: it,
                n: true,
                ..Psr::from_u32(0x13)
            };
            cpu.regs[0] = FRAME;
            cpu.cp15.elr_hyp = TARGET;
            cpu.spsr_hyp = saved.clone();
            let mut memory = make_mem();
            memory.write_word(FRAME, TARGET).unwrap();
            memory.write_word(FRAME + 4, saved.to_u32()).unwrap();
            let actual = Executor::new(&mut cpu, &mut memory).execute(&insn);
            let expected_thumb = thumb && !illegal;
            let expected_target = TARGET & if expected_thumb { !1 } else { !3 };
            if !matches!(actual, ExecResult::Branch(address) if address == expected_target)
                || cpu.cpsr.it_state != expected_it
                || cpu.cpsr.il != illegal
                || cpu.cpsr.t != expected_thumb
                || cpu.cpsr.mode != handler as u8
                || !cpu.cpsr.n
                || cpu.regs[0] != if hyp { FRAME } else { FRAME + 8 }
            {
                differences.push(format!(
                    "{:?} itd={itd} thumb={thumb} it={it:#x} illegal={illegal}: {actual:?}, saved={:#x}, cpsr={:#x}, r0={:#x}",
                    insn.mnemonic, saved.to_u32(), cpu.cpsr.to_u32(), cpu.regs[0]
                ));
            }
        }
    }
    assert!(differences.is_empty(), "{differences:#?}");
}

/// A call returns to the next instruction, and an undefined instruction to
/// itself or behind it with the state that it had.
#[test]
fn a_call_saves_the_it_state_of_the_next_instruction() {
    let exceptions = [
        (ExceptionType::SupervisorCall(0), true),
        (ExceptionType::HypervisorCall(0), true),
        (ExceptionType::UndefinedInstruction, false),
        (ExceptionType::Breakpoint(0), false),
        (ExceptionType::DataAbort(0), false),
        (ExceptionType::Irq, false),
    ];
    // ITTEE EQ with four, two and one instructions left.
    for (before, next) in [(0x07, 0x0e), (0x1c, 0x18), (0x18, 0)] {
        for (exception, is_call) in &exceptions {
            let mut cpu = make_cpu();
            cpu.cpsr.t = true;
            cpu.cpsr.it_state = before;
            let mut memory = make_mem();
            Executor::new(&mut cpu, &mut memory).take_exception(exception.clone());
            assert_eq!(cpu.cpsr.it_state, 0);
            let saved = cpu.get_current_spsr().unwrap().it_state;
            let expected = if *is_call { next } else { before };
            assert_eq!(saved, expected, "{exception:?} with {before:#x}");
        }
    }
}

/// AArch32.EnterMode and DDI 0406C.d Table B1-10 name the masks that an entry to
/// each mode sets. Every other mask keeps its value.
#[test]
fn an_exception_sets_the_masks_of_its_mode() {
    use rax_core::guest::Aarch32Isa;

    const A: u32 = 1 << 8;
    const I: u32 = 1 << 7;
    const F: u32 = 1 << 6;
    const SCR_FW: u32 = 1 << 4;
    const SCR_AW: u32 = 1 << 5;
    let entries = [
        (ExceptionType::UndefinedInstruction, I),
        (ExceptionType::FloatingPoint(1), I),
        (ExceptionType::SupervisorCall(0), I),
        (ExceptionType::PrefetchAbort(0), A | I),
        (ExceptionType::Breakpoint(0), A | I),
        (ExceptionType::DataAbort(0), A | I),
        (ExceptionType::Irq, A | I),
        (ExceptionType::Fiq, A | I | F),
        (ExceptionType::Reset, A | I | F),
    ];
    // The bits that an entry can set with the state in SCR.
    let cores = [
        (Aarch32Isa::V4T, false, 0, I | F),
        (Aarch32Isa::V5TE, false, 0, I | F),
        (Aarch32Isa::V6, false, 0, A | I | F),
        (Aarch32Isa::V6K, false, 0, A | I | F),
        (Aarch32Isa::V6K, true, 0, I),
        (Aarch32Isa::V7A, false, 0, A | I | F),
        (Aarch32Isa::V7A, true, 0, I),
        (Aarch32Isa::V7A, true, SCR_AW, A | I),
        (Aarch32Isa::V7A, true, SCR_FW, I | F),
        (Aarch32Isa::V7A, true, SCR_AW | SCR_FW, A | I | F),
        (Aarch32Isa::V7AVirt, true, 0, A | I | F),
        (Aarch32Isa::V8A32, false, 0, A | I | F),
        (Aarch32Isa::V8A32, true, 0, A | I | F),
    ];
    for (isa, nonsecure, scr, writable) in cores {
        for (exception, masks) in &entries {
            for before in [0, A, I, F, A | I | F] {
                let mut cpu = make_cpu();
                cpu.configure_fp_profile(isa);
                let implemented = cpu.core_profile().psr_implemented_mask() & (A | I | F);
                let before = before & implemented;
                cpu.cpsr = Psr::from_u32(before | ProcessorMode::System as u32);
                cpu.set_nonsecure(nonsecure);
                cpu.cp15.scr = scr | u32::from(nonsecure);
                let mut memory = make_mem();
                Executor::new(&mut cpu, &mut memory).take_exception(exception.clone());
                // A reset does not depend on SCR.
                let writable = match exception {
                    ExceptionType::Reset => implemented,
                    _ => writable,
                };
                let case = format!("{exception:?}, {isa:?}, {nonsecure}, {scr:#x}, {before:#x}");
                let after = cpu.cpsr.to_u32() & (A | I | F);
                assert_eq!(after, before | masks & writable, "{case}");
                assert_eq!(cpu.cpsr.mode, exception.target_mode() as u8, "{case}");
                let saved = cpu.get_current_spsr().unwrap().to_u32();
                assert_eq!(saved, before | ProcessorMode::System as u32, "{case}");
            }
        }
    }
}

/// An exception from Monitor mode to another mode than Hyp goes to Secure state.
#[test]
fn an_exception_in_monitor_mode_goes_to_secure_state() {
    use rax_core::guest::Aarch32Isa;

    for (exception, masks) in [
        (ExceptionType::UndefinedInstruction, 0x80),
        (ExceptionType::DataAbort(0), 0x180),
        (ExceptionType::Fiq, 0x1c0),
    ] {
        let mut cpu = make_cpu();
        cpu.configure_fp_profile(Aarch32Isa::V7A);
        cpu.cpsr = Psr::from_u32(ProcessorMode::Monitor as u32);
        cpu.set_nonsecure(true);
        cpu.cp15.scr = 1;
        let mut memory = make_mem();
        Executor::new(&mut cpu, &mut memory).take_exception(exception.clone());
        assert_eq!(cpu.cpsr.to_u32() & 0x1c0, masks, "{exception:?}");
        assert!(cpu.is_secure(), "{exception:?}");
        assert_eq!(cpu.cp15.scr & 1, 0, "{exception:?}");
    }
}

/// A saved status can have IT bits that no code has.
#[test]
fn a_return_to_a32_code_leaves_no_it_state() {
    for (thumb, it, expected) in [(false, 0x0c, 0), (true, 0x10, 0), (true, 0x0c, 0x0c)] {
        let saved = Psr {
            t: thumb,
            it_state: it,
            ..Psr::from_u32(ProcessorMode::User as u32)
        };
        let mut cpu = make_cpu();
        cpu.change_mode(ProcessorMode::Supervisor);
        cpu.cpsr.mode = ProcessorMode::Supervisor as u8;
        cpu.spsr_svc = saved.clone();
        let mut memory = make_mem();
        Executor::new(&mut cpu, &mut memory).exception_return();
        assert_eq!(cpu.cpsr.it_state, expected, "{saved:?}");
        assert_eq!(cpu.cpsr.t, thumb);
    }
}
