use super::*;

#[test]
fn armv7_d32dis_limits_scalar_operands_and_block_spans() {
    use rax_core::guest::Aarch32Isa;

    const CPACR_WRITE: u32 = 0xee01_3f50; // MCR p15,0,R3,c1,c0,2.
    const ACCESS: u32 = 0xc0f0_0000; // ASEDIS, D32DIS, full CP10/11 access.
    let cases = [
        (0xee3f_fb0f, false), // VADD.F64 D15,D15,D15.
        (0xee70_0b00, true),  // VADD.F64 D16,D0,D0.
        (0xee30_0b80, true),  // VADD.F64 D0,D16,D0.
        (0xee30_0b20, true),  // VADD.F64 D0,D0,D16.
        (0xeeb7_fb08, false), // VMOV.F64 D15,#1.5.
        (0xec42_1b30, true),  // VMOV D16,R1,R2.
        (0xec52_1b30, true),  // VMOV R1,R2,D16.
        (0xee20_1b90, true),  // VMOV.32 D16[1],R1.
        (0xedc0_0b00, true),  // VSTR D16,[R0].
        (0xecb0_fb02, false), // VLDMIA R0!,{D15}.
        (0xecb0_fb04, true),  // VLDMIA R0!,{D15-D16}.
        (0xeca0_fb04, true),  // VSTMIA R0!,{D15-D16}.
    ];
    let mut mismatches = Vec::new();
    for isa in [
        Aarch32Isa::V7A,
        Aarch32Isa::V7ALpae,
        Aarch32Isa::V7AVirt,
        Aarch32Isa::V8A32,
    ] {
        for thumb in [false, true] {
            for (raw, high_register) in cases {
                let mut cpu = make_cpu();
                cpu.configure_fp_profile(isa);
                cpu.cpsr.t = thumb;
                cpu.regs[0] = 0x200;
                cpu.regs[3] = ACCESS;
                cpu.vfp.dregs.fill(0x3ff0_0000_0000_0000);
                let mut mem = make_mem();
                let mut exec = Executor::new(&mut cpu, &mut mem);
                assert!(matches!(
                    exec.execute(&legacy_fp_instruction(CPACR_WRITE, thumb)),
                    ExecResult::Continue
                ));
                let before = (exec.cpu.regs, exec.cpu.vfp.dregs, exec.cpu.vfp.fpscr.bits());
                let result = exec.execute(&legacy_fp_instruction(raw, thumb));
                let restricted = high_register && isa != Aarch32Isa::V8A32;
                if restricted {
                    if !matches!(
                        result,
                        ExecResult::Undefined
                            | ExecResult::Exception(ExceptionType::UndefinedInstruction)
                    ) {
                        mismatches.push(format!("{isa:?}, Thumb={thumb}, {raw:08x}: {result:?}"));
                        continue;
                    }
                    assert_eq!(
                        (exec.cpu.regs, exec.cpu.vfp.dregs, exec.cpu.vfp.fpscr.bits()),
                        before
                    );
                    assert_eq!(exec.mem.read_word(0x200).unwrap(), 0);
                    assert_eq!(exec.mem.read_word(0x204).unwrap(), 0);
                } else {
                    assert!(
                        matches!(result, ExecResult::Continue),
                        "{isa:?}, Thumb={thumb}, {raw:08x}: {result:?}"
                    );
                }
            }
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

#[test]
fn armv7_d32dis_security_clamp_preserves_backing_and_bypasses_hyp() {
    use rax_core::guest::Aarch32Isa;

    const CPACR_WRITE: u32 = 0xee01_3f50;
    const CPACR_READ: u32 = 0xee11_4f50;
    const NSACR_WRITE: u32 = 0xee01_3f51;
    const NSACR_READ: u32 = 0xee11_4f51;
    const CP_PERMISSIONS: u32 = 0x00f0_0000;
    const NS_PERMISSIONS: u32 = (1 << 10) | (1 << 11);
    const D32DIS: u32 = 1 << 30;
    const NSD32DIS: u32 = 1 << 14;
    const NSASEDIS: u32 = 1 << 15;
    const VADD_D16: u32 = 0xee70_0b00;
    const VLDM_D15_D16: u32 = 0xecb0_fb04;

    for thumb in [false, true] {
        let mut cpu = make_cpu();
        cpu.configure_fp_profile(Aarch32Isa::V7AVirt);
        cpu.cpsr.t = thumb;
        let mut mem = make_mem();
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let write = |exec: &mut Executor<'_, FlatMemory>, raw, value| {
            exec.cpu.regs[3] = value;
            assert!(matches!(
                exec.execute(&legacy_fp_instruction(raw, thumb)),
                ExecResult::Continue
            ));
        };
        let read = |exec: &mut Executor<'_, FlatMemory>, raw| {
            assert!(matches!(
                exec.execute(&legacy_fp_instruction(raw, thumb)),
                ExecResult::Continue
            ));
            exec.cpu.regs[4]
        };
        let high = legacy_fp_instruction(VADD_D16, thumb);
        assert_eq!(read(&mut exec, CPACR_READ) & D32DIS, 0);
        assert_eq!(read(&mut exec, NSACR_READ) & NSD32DIS, 0);
        write(&mut exec, NSACR_WRITE, NS_PERMISSIONS | NSASEDIS | NSD32DIS);
        assert_eq!(
            read(&mut exec, NSACR_READ),
            NS_PERMISSIONS | NSASEDIS | NSD32DIS
        );
        assert!(matches!(exec.execute(&high), ExecResult::Continue)); // Secure.
        exec.cpu.set_nonsecure(true);
        assert_ne!(read(&mut exec, CPACR_READ) & D32DIS, 0);
        write(&mut exec, CPACR_WRITE, CP_PERMISSIONS); // Both disable bits are RAO/WI.
        assert_ne!(read(&mut exec, CPACR_READ) & D32DIS, 0);
        assert!(matches!(
            exec.execute(&high),
            ExecResult::Undefined | ExecResult::Exception(ExceptionType::UndefinedInstruction)
        ));

        exec.cpu.cp15.hcptr = (1 << 10) | (1 << 11);
        assert!(matches!(
            exec.execute(&high),
            ExecResult::FpAccessTrap { target_el: 2, .. }
        ));
        assert!(matches!(
            exec.execute(&legacy_fp_instruction(VLDM_D15_D16, thumb)),
            ExecResult::Undefined
        ));
        exec.cpu.cp15.hcptr = 0;

        exec.cpu.change_mode(ProcessorMode::Hyp);
        assert!(matches!(exec.execute(&high), ExecResult::Continue));
        exec.cpu.change_mode(ProcessorMode::Supervisor);
        exec.cpu.set_nonsecure(false);
        assert_eq!(read(&mut exec, CPACR_READ), CP_PERMISSIONS);
        assert!(matches!(exec.execute(&high), ExecResult::Continue));
    }

    for thumb in [false, true] {
        for (isa, bank, expected) in [
            (Aarch32Isa::V7AVirt, 1, true),
            (Aarch32Isa::V8A32, 1, false),
            (Aarch32Isa::V8A32, 2, false),
        ] {
            let mut cpu = make_cpu();
            cpu.configure_fp_profile(isa);
            cpu.cpsr.t = thumb;
            cpu.vfp.mvfr0 = (cpu.vfp.mvfr0 & !15) | bank;
            let mut mem = make_mem();
            let mut exec = Executor::new(&mut cpu, &mut mem);
            for (write, read, bit) in [
                (CPACR_WRITE, CPACR_READ, D32DIS),
                (NSACR_WRITE, NSACR_READ, NSD32DIS),
            ] {
                for value in [u32::MAX, 0] {
                    exec.cpu.regs[3] = value;
                    assert!(matches!(
                        exec.execute(&legacy_fp_instruction(write, thumb)),
                        ExecResult::Continue
                    ));
                    assert!(matches!(
                        exec.execute(&legacy_fp_instruction(read, thumb)),
                        ExecResult::Continue
                    ));
                    assert_eq!(
                        exec.cpu.regs[4] & bit != 0,
                        expected,
                        "{isa:?}, bank={bank}, Thumb={thumb}"
                    );
                }
            }
        }
    }
}

#[test]
fn guest_hyp_hvc_checks_security_privilege_encoding_and_nested_vector() {
    use rax_core::guest::Aarch32Isa;
    for thumb in [false, true] {
        let raw = if thumb { 0xf7ea_8529 } else { 0xe14a_5279 };
        let width = if thumb {
            ExecutionState::Thumb2
        } else {
            ExecutionState::Arm
        };
        let hvc = DecodedInsn::new(Mnemonic::HVC, width, raw, 4);
        for (mode, scr, nonsecure, isa) in [
            (ProcessorMode::Supervisor, 1, true, Aarch32Isa::V7AVirt),
            (ProcessorMode::Supervisor, 0x100, false, Aarch32Isa::V7AVirt),
            (ProcessorMode::User, 0x101, true, Aarch32Isa::V7AVirt),
            (ProcessorMode::Supervisor, 0x101, true, Aarch32Isa::V7A),
        ] {
            let mut cpu = make_cpu();
            cpu.configure_fp_profile(isa);
            cpu.change_mode(mode);
            cpu.cp15.scr = scr;
            cpu.set_nonsecure(nonsecure);
            cpu.cpsr.t = thumb;
            let mut mem = make_mem();
            assert!(
                matches!(
                    Executor::new(&mut cpu, &mut mem).execute(&hvc),
                    ExecResult::Exception(ExceptionType::UndefinedInstruction)
                ),
                "{mode:?} {scr:#x} {isa:?}"
            );
        }
        let mut cpu = make_cpu();
        cpu.configure_fp_profile(Aarch32Isa::V7AVirt);
        cpu.change_mode(ProcessorMode::Hyp);
        cpu.cp15.scr = 0x101;
        cpu.cp15.hvbar = 0x800;
        cpu.cpsr.t = thumb;
        cpu.regs[15] = 0x2000;
        let mut mem = make_mem();
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let invalid = if thumb {
            exec.cpu.cpsr.set_it_state(0, 8); // EQ fails, but HVC is unallocated in IT.
            hvc.clone()
        } else {
            DecodedInsn::new(Mnemonic::HVC, width, raw & 0x0fff_ffff, 4).with_cond(Condition::EQ)
        };
        assert!(matches!(
            exec.execute(&invalid),
            ExecResult::Exception(ExceptionType::UndefinedInstruction)
        ));
        exec.cpu.cpsr.it_state = 0;
        exec.exclusive_monitor.address = Some(0x100);
        let ExecResult::Exception(exc @ ExceptionType::HypervisorCall(0xa529)) = exec.execute(&hvc)
        else {
            panic!("expected a completed HVC in Hyp");
        };
        let saved = exec.cpu.cpsr.to_u32();
        exec.take_exception(exc);
        assert_eq!(exec.cpu.regs[15], 0x808);
        assert_eq!(exec.cpu.cp15.hsr, 0x4a00_a529);
        assert_eq!(exec.cpu.cp15.elr_hyp, 0x2004);
        assert_eq!(exec.cpu.spsr_hyp.to_u32(), saved);
        assert_eq!(exec.exclusive_monitor.address, None);
    }
}

#[test]
fn guest_hyp_mode_cannot_be_entered_or_left_with_cps_or_msr() {
    let mut cpu = make_cpu();
    cpu.configure_fp_profile(rax_core::guest::Aarch32Isa::V7AVirt);
    cpu.cp15.scr = 0x101;
    cpu.set_nonsecure(true);
    let mut mem = make_mem();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    for (source, target) in [
        (ProcessorMode::Supervisor, ProcessorMode::Hyp),
        (ProcessorMode::Hyp, ProcessorMode::Supervisor),
    ] {
        exec.cpu.change_mode(source);
        exec.cpu.regs[3] = target as u32;
        for insn in [
            make_insn(Mnemonic::CPS, 0xf102_0000 | target as u32, false),
            make_insn(Mnemonic::MSR, 0xe121_f003, false),
            DecodedInsn::new(
                Mnemonic::CPS,
                ExecutionState::Thumb2,
                0xf3af_8100 | target as u32,
                4,
            ),
            DecodedInsn::new(Mnemonic::MSR, ExecutionState::Thumb2, 0xf383_8100, 4),
        ] {
            let before = exec.cpu.cpsr.to_u32();
            assert!(matches!(exec.execute(&insn), ExecResult::Undefined));
            assert_eq!(exec.cpu.cpsr.to_u32(), before);
        }
    }
}
