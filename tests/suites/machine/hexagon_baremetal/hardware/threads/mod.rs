//! Single-thread Monitor control. WAIT is documented by the V62 PRM,
//! even though current LLVM requires V65 to assemble the mnemonic.
use super::*;

const STOP: u32 = 0x6464_c000;
const START: u32 = 0x6464_c020;
const NMI: u32 = 0x6464_c040;
const WAIT: u32 = 0x6444_c000;
const RESUME: u32 = 0x6444_c020;
const MOV: u32 = 0x7800_c025; // R5=#1
const EVB: u32 = 0x6701_c010;
const SSR: u32 = 0x6702_c006;
const SYSCFG: u32 = 0x6703_c012;
const EX: u32 = 1 << 17;
const IE: u32 = 1 << 18;
const SLEEP: u32 = 0x0001_0001;
const CORES: [HexagonIsa; 10] = {
    use HexagonIsa::*;
    [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69]
};

fn machine(words: &[u32], isa: HexagonIsa, ssr: u32, mask: u32) -> HexagonVcpu {
    let mut cpu =
        HexagonVcpu::new_hardware(0, image(words, Endianness::Little), isa, Endianness::Little);
    let mut r = HexagonRegisters::default();
    r.r[1] = 0x1000;
    r.r[2] = ssr;
    r.r[3] = 0x10;
    r.r[4] = mask;
    cpu.set_state(&CpuState::hexagon(r)).unwrap();
    cpu
}

fn step(cpu: &mut HexagonVcpu, level: Option<OptLevel>) -> Option<VcpuExit> {
    match level {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        Some(level) => {
            let misses = cpu.jit_stats().fallbacks;
            let result = cpu.step_jit(level).unwrap();
            if std::env::var_os("RAX_NO_JIT").is_none() {
                assert_eq!(cpu.jit_stats().fallbacks, misses);
            }
            result
        }
        _ => cpu.step_insn().unwrap(),
    }
}

fn engines() -> impl Iterator<Item = Option<OptLevel>> {
    std::iter::once(None).chain(LEVELS.map(Some))
}

#[test]
fn sleep_is_retired_once_and_fetch_resumes_only_after_wake() {
    for command in [WAIT, STOP] {
        for mask in [0, 1, 0xffff_fffe, u32::MAX] {
            for level in engines() {
                let mut cpu = machine(&[command, MOV], HexagonIsa::V68, EX, mask);
                assert!(matches!(step(&mut cpu, level), Some(VcpuExit::Hlt)));
                assert_eq!(
                    cpu.hardware().unwrap().read(17),
                    if command == WAIT { SLEEP } else { 0 }
                );
                assert_eq!(cpu.current_pc(), 4);
                assert_eq!(cpu.instruction_count(), 1);
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                if level.is_some() && std::env::var_os("RAX_NO_JIT").is_none() {
                    assert_eq!(cpu.jit_stats().native_packets, 1);
                }
                let saved = cpu.capture_backend_context().unwrap().unwrap();
                assert_eq!(&saved.data[..8], b"RAXHS007");
                let mut restored = machine(&[command, MOV], HexagonIsa::V68, 0, 0);
                restored
                    .restore_checkpoint_context(
                        &cpu.get_state().unwrap(),
                        &EmulatorState::default(),
                        Some(&saved),
                    )
                    .unwrap();
                for c in [&mut cpu, &mut restored] {
                    assert!(matches!(step(c, level), Some(VcpuExit::Hlt)));
                    assert!(matches!(c.run().unwrap(), VcpuExit::Hlt));
                    assert_eq!(
                        c.capture_backend_context().unwrap().unwrap().data,
                        saved.data
                    );
                    assert_eq!(c.instruction_count(), 1);
                    assert_eq!(regs(c).r[5], 0);
                    c.wake();
                    let exit = step(c, level);
                    if command == WAIT {
                        assert!(exit.is_none());
                        assert_eq!(c.current_pc(), 8);
                        assert_eq!(regs(c).r[5], 1);
                        assert_eq!(c.hardware().unwrap().read(17), 1);
                    } else {
                        assert!(matches!(exit, Some(VcpuExit::Hlt)));
                        assert_eq!(c.current_pc(), 4);
                        assert_eq!(c.hardware().unwrap().read(17), 0);
                    }
                }
            }
        }
    }
}

#[test]
fn startup_and_nmi_use_only_selected_threads_and_different_vectors() {
    for level in engines() {
        for command in [START, NMI, RESUME] {
            for mask in [0, 1, 0xffff_fffe, u32::MAX] {
                for status in [0x0040_1201, 0x0040_1201 | EX] {
                    let mut cpu = machine(&[EVB, SSR, command, MOV], HexagonIsa::V68, status, mask);
                    for _ in 0..3 {
                        assert!(step(&mut cpu, level).is_none());
                    }
                    let hw = cpu.hardware().unwrap();
                    let (pc, ssr, elr, diag) = match (command, mask & 1, status & EX) {
                        (START, 1, _) => (0x1000, 0, 0, 0),
                        (NMI, 1, 0) => (0x1004, (status & !255) | EX | 0x43, 16, 0x30),
                        (NMI, 1, _) => (0x1008, (status & !255) | EX | 3, 12, 0x43),
                        _ => (12, status, 0, 0),
                    };
                    assert_eq!(cpu.current_pc(), pc, "{command:x} {mask:x} {status:x}");
                    assert_eq!((hw.read(6), hw.read(3), hw.read(28)), (ssr, elr, diag));
                    assert_eq!(hw.read(17), 1);
                    assert_eq!(cpu.instruction_count(), 3);
                    assert_eq!(regs(&cpu).r[5], 0);
                }
            }
        }
    }
}

#[test]
fn thread_decode_revision_solo_and_privilege_checks_precede_any_effect() {
    for (i, isa) in CORES.into_iter().enumerate() {
        for command in [START, STOP, NMI, WAIT, RESUME] {
            let available = command != WAIT || i >= 4;
            for (status, companion, cause) in [
                (0x10000, false, if available { 0x1b } else { 0x15 }),
                (0x90000, false, if available { 0x1b } else { 0x15 }),
                (0, true, 0x15),
            ] {
                let word = if companion {
                    command & !0x8000
                } else {
                    command
                };
                let mut cpu = machine(&[SSR, word, MOV], isa, status, 1);
                for _ in 0..2 {
                    assert!(cpu.step_insn().unwrap().is_none());
                }
                let hw = cpu.hardware().unwrap();
                assert_eq!(hw.read(6) & 255, cause, "{word:x} {isa:?}");
                assert_eq!(hw.read(17), 1);
                assert_eq!(hw.read(3), 4);
                assert_eq!(cpu.instruction_count(), 1);
                assert_eq!(regs(&cpu).r[5], 0);
            }
            let mut cpu = machine(&[SSR, command | 0x3f1f], isa, 0, 0);
            assert!(cpu.step_insn().unwrap().is_none());
            let exit = cpu.step_insn().unwrap();
            if available {
                assert_eq!(cpu.instruction_count(), 2, "{isa:?} {command:x}");
                assert_eq!(
                    matches!(exit, Some(VcpuExit::Hlt)),
                    matches!(command, WAIT | STOP)
                );
            } else {
                assert_eq!(cpu.hardware().unwrap().read(6) & 255, 0x15);
            }
        }
    }
}

#[test]
fn wait_accepts_only_deliverable_lines_and_rte_does_not_restore_sleep() {
    for level in engines() {
        let mut cpu = machine(
            &[EVB, SSR, SYSCFG, 0x6706_c00a, WAIT, MOV],
            HexagonIsa::V68,
            IE,
            0,
        );
        let mut r = regs(&cpu);
        r.r[6] = 1 << 7;
        cpu.set_state(&CpuState::hexagon(r)).unwrap();
        for _ in 0..4 {
            assert!(step(&mut cpu, level).is_none());
        }
        assert!(matches!(step(&mut cpu, level), Some(VcpuExit::Hlt)));
        assert!(cpu.can_inject_interrupt());
        assert!(!cpu.inject_interrupt(7).unwrap());
        assert!(!cpu.post_hardware_interrupt(32));
        assert!(cpu.post_hardware_interrupt(7));
        assert!(matches!(step(&mut cpu, level), Some(VcpuExit::Hlt)));
        assert_eq!(cpu.hardware().unwrap().read(101), 1 << 7);
        assert!(cpu.inject_interrupt(31).unwrap());
        let saved = cpu.capture_backend_context().unwrap().unwrap();
        let mut restored = machine(
            &[EVB, SSR, SYSCFG, 0x6706_c00a, WAIT, MOV],
            HexagonIsa::V68,
            IE,
            0,
        );
        let ram = image(
            &[EVB, SSR, SYSCFG, 0x6706_c00a, WAIT, MOV],
            Endianness::Little,
        );
        let vector = 0x1000 + (16 + 31) * 4;
        ram.write_slice(&0x57e0_c000u32.to_le_bytes(), GuestAddress(vector))
            .unwrap();
        let mut with_rte = HexagonVcpu::new_hardware(0, ram, HexagonIsa::V68, Endianness::Little);
        for c in [&mut restored, &mut with_rte] {
            c.restore_checkpoint_context(
                &cpu.get_state().unwrap(),
                &EmulatorState::default(),
                Some(&saved),
            )
            .unwrap();
            assert!(step(c, level).is_none());
            assert_eq!(c.current_pc(), vector);
            let hw = c.hardware().unwrap();
            assert_eq!(hw.read(3), 20);
            assert_eq!(hw.read(6), IE | EX | 0xdf);
            assert_eq!(hw.read(17), 1);
            assert_eq!(hw.read(101), 1 << 7);
            assert_eq!(hw.read(102), 1 << 31);
            assert_eq!(c.instruction_count(), 5);
            assert!(!c.can_inject_interrupt());
        }
        assert!(step(&mut with_rte, level).is_none());
        assert_eq!(with_rte.current_pc(), 20);
        assert!(step(&mut with_rte, level).is_none());
        assert_eq!(regs(&with_rte).r[5], 1);
        assert_eq!(with_rte.instruction_count(), 7);
    }
}

#[test]
fn stop_requires_a_reset_and_a_waiting_nmi_keeps_the_resume_address() {
    for command in [STOP, WAIT] {
        let mut cpu = machine(
            &[EVB, SSR, SYSCFG, command, MOV],
            HexagonIsa::V68,
            IE | 0x425,
            0,
        );
        for _ in 0..3 {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        assert!(matches!(cpu.step_insn(), Ok(Some(VcpuExit::Hlt))));
        if command == STOP {
            assert!(!cpu.post_hardware_nmi());
            assert!(!cpu.can_inject_interrupt());
            assert!(!cpu.inject_interrupt(0).unwrap());
            assert!(!cpu.post_hardware_interrupt(2));
            assert_eq!(cpu.hardware().unwrap().read(17), 0);
            assert_eq!(cpu.current_pc(), 16);
        } else {
            assert!(cpu.post_hardware_nmi());
            assert_eq!(cpu.hardware().unwrap().read(3), 16);
            assert_eq!(cpu.hardware().unwrap().read(17), 1);
            assert_eq!(cpu.hardware().unwrap().read(6), IE | EX | 0x443);
            assert_eq!(cpu.current_pc(), 0x1004);
        }
        assert!(cpu.start_hardware_thread());
        let hw = cpu.hardware().unwrap();
        assert_eq!(hw.read(6), 0);
        assert_eq!(hw.read(17), 1);
        assert_eq!(cpu.current_pc(), 0x1000);
        assert_eq!(cpu.instruction_count(), 4);
    }
}

#[test]
fn thread_control_cannot_preempt_a_device_continuation() {
    let mut cpu = machine(&[0x9184_c005], HexagonIsa::V68, 0, 0xf000_0000);
    assert!(matches!(
        cpu.step_insn().unwrap(),
        Some(VcpuExit::MmioRead { .. })
    ));
    let before = cpu.capture_backend_context().unwrap().unwrap();
    assert!(!cpu.post_hardware_nmi());
    assert!(!cpu.post_hardware_interrupt(1));
    assert!(!cpu.start_hardware_thread());
    assert_eq!(
        cpu.capture_backend_context().unwrap().unwrap().data,
        before.data
    );
    cpu.complete_io_in(&123u32.to_le_bytes());
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(regs(&cpu).r[5], 123);
    assert_eq!(cpu.current_pc(), 4);
}

#[test]
fn rejected_idle_images_leave_the_destination_unchanged() {
    let mut cpu = machine(&[WAIT], HexagonIsa::V68, 0, 0);
    assert!(matches!(cpu.step_insn(), Ok(Some(VcpuExit::Hlt))));
    let saved = cpu.capture_backend_context().unwrap().unwrap();
    let mut target = machine(&[MOV], HexagonIsa::V68, 0, 0);
    let unchanged = target.capture_backend_context().unwrap().unwrap();
    // Twelve-byte header, device-prefix flag, fixed S register file.
    let mode = 13 + 17 * 4;
    assert_eq!(saved.data[mode..mode + 4], SLEEP.to_le_bytes());
    for (offset, bytes) in [
        (0, b"RAXHS006".to_vec()),
        (12, vec![1]),
        (mode, 1u32.to_le_bytes().to_vec()),
        (mode, 2u32.to_le_bytes().to_vec()),
        (mode, 0x10000u32.to_le_bytes().to_vec()),
        (mode, 0x30001u32.to_le_bytes().to_vec()),
        (13 + 6 * 4, 0x10000u32.to_le_bytes().to_vec()),
    ] {
        let mut bad = saved.clone();
        bad.data[offset..offset + bytes.len()].copy_from_slice(&bytes);
        assert!(
            target
                .restore_checkpoint_context(
                    &cpu.get_state().unwrap(),
                    &EmulatorState::default(),
                    Some(&bad)
                )
                .is_err(),
            "{offset} {bytes:x?}"
        );
        assert_eq!(
            target.capture_backend_context().unwrap().unwrap().data,
            unchanged.data
        );
    }
    let mut old = unchanged.clone();
    old.data[12 + 17 * 4..12 + 18 * 4].fill(0);
    assert!(
        target
            .restore_checkpoint_context(
                &target.get_state().unwrap(),
                &EmulatorState::default(),
                Some(&old)
            )
            .is_err()
    );
}

#[test]
fn smir_sleep_is_a_block_boundary_and_polling_uses_the_retained_pc() {
    for command in [WAIT, STOP] {
        for level in LEVELS {
            let isa = HexagonIsa::V68;
            let mut initial = HexagonRegisters::default();
            initial.r[1] = 0x1000;
            initial.r[2] = IE;
            initial.r[3] = 0x10;
            let mut ctx = context(&initial);
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                unreachable!()
            };
            h.hardware = Some(Box::new(HexagonHardware::new(isa)));
            let mut mem = FlatMemory::new(0x4000);
            let f = function_at(&[EVB, SSR, SYSCFG, command, MOV], level, isa, 0);
            let mut interpreter = SmirInterpreter::new();
            let result = interpreter.execute_block(&mut ctx, &mut mem, f.entry_block().unwrap());
            assert!(
                matches!(result, BlockResult::Exit(ExitReason::Halt)),
                "{result:?}"
            );
            assert_eq!((ctx.pc, ctx.insn_count), (16, 4));
            // No block may replace the idle PC, not even a different
            // translation cached by a previous invocation.
            let stale = function_at(&[MOV], level, isa, 0x444);
            let result =
                interpreter.execute_block(&mut ctx, &mut mem, stale.entry_block().unwrap());
            assert!(matches!(result, BlockResult::Exit(ExitReason::Halt)));
            assert_eq!((ctx.pc, ctx.insn_count), (16, 4));
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.r[5], 0);
            let hw = h.hardware.as_deref_mut().unwrap();
            assert_eq!(hw.post_interrupt(6), command == WAIT);
            if command == STOP {
                assert!(!hw.resume_thread());
                continue;
            }
            let result =
                interpreter.execute_block(&mut ctx, &mut mem, stale.entry_block().unwrap());
            assert!(
                matches!(result, BlockResult::Continue(0x1058)),
                "{result:?}"
            );
            assert_eq!((ctx.pc, ctx.insn_count), (0x1058, 4));
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            let hw = h.hardware.as_deref().unwrap();
            assert_eq!(hw.read(3), 16);
            assert_eq!(hw.read(17), 1);
            assert_eq!(hw.read(6), IE | EX | 0xc6);
        }
    }
}

#[test]
fn smir_start_preempts_fallthrough_and_wait_checks_the_running_revision() {
    for level in LEVELS {
        for (command, isa, target) in [
            (START, HexagonIsa::V69, 0x1000),
            (WAIT, HexagonIsa::V60, 0x1008),
        ] {
            let mut initial = HexagonRegisters::default();
            initial.r[1] = 0x1000;
            initial.r[4] = 1;
            let mut ctx = context(&initial);
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                unreachable!()
            };
            h.hardware = Some(Box::new(HexagonHardware::new(isa)));
            let mut mem = FlatMemory::new(0x4000);
            let f = function_at(&[EVB, SSR, command, MOV], level, HexagonIsa::V69, 0);
            let result =
                SmirInterpreter::new().execute_block(&mut ctx, &mut mem, f.entry_block().unwrap());
            assert!(
                matches!(result,BlockResult::Continue(pc) if pc==target),
                "{result:?}"
            );
            assert_eq!(ctx.insn_count, if command == START { 3 } else { 2 });
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.r[5], 0);
            let hw = h.hardware.as_deref().unwrap();
            assert_eq!(hw.read(17), 1);
            assert_eq!(hw.read(6), if command == START { 0 } else { EX | 0x15 });
        }
    }
}

mod core;
mod routing;
