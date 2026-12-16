//! Monitor entry and return. Vector offsets are words from EVB.
use super::*;

const ISA: HexagonIsa = HexagonIsa::V68;
const EVB: u32 = 0x800;
const RTE: u32 = 0x57e0_c000;
const IMM: u32 = 0x7800_c542;
const PREFIX: [u32; 2] = [0x6701_c010, 0x6702_c006]; // EVB=R1, SSR=R2

fn trap(supervisor: bool, imm: u8) -> u32 {
    (if supervisor { 0x5487_c000 } else { 0x5400_c000 })
        | (u32::from(imm / 8) << 8)
        | (u32::from(imm % 8) << 2)
}

fn boot(ssr: u32, code: &[u32]) -> (Arc<GuestMemoryMmap>, HexagonVcpu) {
    let words: Vec<_> = PREFIX.into_iter().chain(code.iter().copied()).collect();
    let mem = image(&words, Endianness::Little);
    let mut cpu = HexagonVcpu::new_hardware(0, mem.clone(), ISA, Endianness::Little);
    let mut initial = HexagonRegisters::default();
    initial.r[1] = EVB;
    initial.r[2] = ssr;
    initial.r[3] = 0x1000;
    initial.r[4] = 0xf000_0000;
    initial.r[7] = 0x1234_5678;
    cpu.set_state(&CpuState::hexagon(initial)).unwrap();
    for _ in PREFIX {
        assert!(cpu.step_insn().unwrap().is_none());
    }
    (mem, cpu)
}

#[test]
fn trap_immediates_are_not_exception_codes_and_rte_restores_privilege() {
    for ssr in [0x1200, 0x1_1200, 0x9_1200] {
        for supervisor in [false, true] {
            for number in 0..=u8::MAX {
                let (mem, mut cpu) = boot(ssr, &[trap(supervisor, number), IMM]);
                let handler = EVB + if supervisor { 36 } else { 32 };
                mem.write_slice(&RTE.to_le_bytes(), GuestAddress(handler.into()))
                    .unwrap();
                let mode = cpu.hardware().unwrap().privilege();
                assert!(cpu.step_insn().unwrap().is_none());
                let hw = cpu.hardware().unwrap();
                assert_eq!(hw.privilege(), HexagonPrivilege::Monitor);
                assert_eq!(hw.read(3), 12);
                assert_eq!(hw.read(6), ssr | 0x20000 | u32::from(number));
                assert_eq!(cpu.current_pc(), u64::from(handler));
                assert_eq!(regs(&cpu).r[7], 0x1234_5678);
                assert!(cpu.step_insn().unwrap().is_none());
                assert_eq!(cpu.current_pc(), 12);
                let hw = cpu.hardware().unwrap();
                assert_eq!(hw.privilege(), mode);
                assert_eq!(hw.read(6), ssr | u32::from(number));
                assert!(cpu.step_insn().unwrap().is_none());
                assert_eq!(regs(&cpu).r[2], 42);
                assert_eq!(cpu.instruction_count(), 5);
            }
        }
    }
}

#[test]
fn nested_trap_reports_double_exception_without_skipping_return_pc() {
    let (_, mut cpu) = boot(0x2_12ef, &[trap(true, 99)]);
    assert!(cpu.step_insn().unwrap().is_none());
    let hw = cpu.hardware().unwrap();
    assert_eq!(hw.read(3), 8);
    assert_eq!(hw.read(6), 0x2_1203);
    assert_eq!(hw.read(28), 99);
    assert_eq!(cpu.current_pc(), u64::from(EVB + 8));
    assert_eq!(cpu.instruction_count(), 2);
}

#[test]
fn rte_merges_with_a_suspended_load_only_at_retirement() {
    let (mem, mut cpu) = boot(0x1_1200, &[trap(false, 17), IMM]);
    for (offset, word) in [(0, RTE & !0x8000), (4, 0x9184_c006)] {
        mem.write_slice(
            &word.to_le_bytes(),
            GuestAddress((EVB + 32 + offset).into()),
        )
        .unwrap();
    }
    assert!(cpu.step_insn().unwrap().is_none());
    assert!(matches!(
        cpu.step_insn(),
        Ok(Some(VcpuExit::MmioRead {
            addr: 0xf000_0000,
            size: 4
        }))
    ));
    let state = cpu.get_state().unwrap();
    let saved = cpu.capture_backend_context().unwrap().unwrap();
    let mut restored = HexagonVcpu::new_hardware(0, mem, ISA, Endianness::Little);
    // The branch already issued. A different saved ELR cannot explain it.
    assert_eq!(&saved.data[..8], b"RAXHS002");
    let mut corrupt = saved.clone();
    corrupt.data[12 + 3 * 4..12 + 4 * 4].copy_from_slice(&16u32.to_le_bytes());
    assert!(
        restored
            .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&corrupt))
            .is_err()
    );
    assert_eq!(restored.current_pc(), 0);
    restored
        .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
        .unwrap();
    assert_eq!(
        restored.hardware().unwrap().privilege(),
        HexagonPrivilege::Monitor
    );
    restored.complete_io_in(&0xdead_beefu32.to_le_bytes());
    assert!(restored.step_insn().unwrap().is_none());
    assert_eq!(regs(&restored).r[6], 0xdead_beef);
    assert_eq!(restored.current_pc(), 12);
    assert_eq!(
        restored.hardware().unwrap().privilege(),
        HexagonPrivilege::User
    );
    assert_eq!(restored.instruction_count(), 4);
}

#[test]
fn rte_requires_monitor_before_memory_or_return_target_selection() {
    // PRM V69 p.337. The V68 system simulator branches to ELR even
    // when UM=1. Use the specified exception independently of that model.
    for ssr in [0x1_1200, 0x9_1200] {
        for words in [&[RTE][..], &[RTE & !0x8000, 0x9184_c006]] {
            for level in LEVELS {
                let (_, mut cpu) = boot(ssr, words);
                let mut ctx = context(&regs(&cpu));
                if let ArchRegState::Hexagon(h) = &mut ctx.arch_regs {
                    h.hardware = Some(Box::new(cpu.hardware().unwrap().clone()));
                }
                let f = function_at(words, level, ISA, 8);
                let result = SmirInterpreter::new().execute_block(
                    &mut ctx,
                    &mut FlatMemory::new(0x4000),
                    f.entry_block().unwrap(),
                );
                assert!(
                    matches!(result,BlockResult::Continue(to) if to==u64::from(EVB+8)),
                    "{result:?}"
                );
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                let step = cpu.step_jit(level);
                #[cfg(not(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                )))]
                let step = cpu.step_insn();
                assert!(matches!(step, Ok(None)), "{step:?}");
                let hw = cpu.hardware().unwrap();
                assert_eq!(hw.read(3), 8);
                assert_eq!(hw.read(6), ssr | 0x2_001b);
                assert_eq!(cpu.current_pc(), u64::from(EVB + 8));
                assert_eq!(cpu.instruction_count(), 2);
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.hardware.as_deref(), Some(hw));
                assert_eq!(h.r, regs(&cpu).r);
                assert_eq!(ctx.insn_count, 0);
            }
        }
    }
}

#[test]
fn rte_releases_only_tlb_lock_and_reads_old_elr() {
    let code = [
        0x6c20_c020, // tlblock
        0x6c20_c060, // k0lock
        0x6703_c003, // elr=r3
        0x6704_4003,
        RTE, // elr=r4 while returning to the old ELR
    ];
    for level in LEVELS {
        let (_, mut cpu) = boot(0x3_1200, &code);
        for _ in 0..3 {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        assert_eq!(cpu.hardware().unwrap().read(18) & 0x1800, 0x1800);
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let result = cpu.step_jit(level);
        #[cfg(not(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
        let result = cpu.step_insn();
        assert!(matches!(result, Ok(None)), "{result:?}");
        let hw = cpu.hardware().unwrap();
        assert_eq!(hw.read(18) & 0x1800, 0x1000);
        assert_eq!(hw.privilege(), HexagonPrivilege::User);
        assert_eq!(hw.read(3), 0xf000_0000);
        assert_eq!(cpu.current_pc(), 0x1000);
    }
}

#[test]
fn trap_clears_the_reservation_before_the_first_handler_packet() {
    // The handler tries to consume the pre-trap word reservation.
    use rax::smir::ir::memory::SmirMemory;
    const LL: u32 = 0x9203_c006; // R6=memw_locked(R3)
    const SC: u32 = 0xa0a3_c700; // memw_locked(R3,P0)=R7
    for level in LEVELS {
        for take_trap in [false, true] {
            let code = [
                LL,
                if take_trap {
                    trap(false, 0x44)
                } else {
                    0x7f00_c000
                },
                SC,
            ];
            let (mem, mut cpu) = boot(0x1_1200, &code);
            let mut ctx = context(&regs(&cpu));
            if let ArchRegState::Hexagon(h) = &mut ctx.arch_regs {
                h.hardware = Some(Box::new(cpu.hardware().unwrap().clone()));
            }
            mem.write_slice(&SC.to_le_bytes(), GuestAddress(u64::from(EVB + 32)))
                .unwrap();
            let mut ir = FlatMemory::new(0x4000);
            for word in code {
                let pc = cpu.current_pc();
                let f = function_at(&[word], level, ISA, pc);
                let result = SmirInterpreter::new().execute_block(
                    &mut ctx,
                    &mut ir,
                    f.entry_block().unwrap(),
                );
                assert!(
                    matches!(
                        result,
                        BlockResult::Exit(ExitReason::Halt) | BlockResult::Continue(_)
                    ),
                    "{result:?}"
                );
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                let step = cpu.step_jit(level);
                #[cfg(not(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                )))]
                let step = cpu.step_insn();
                assert!(matches!(step, Ok(None)), "{step:?}");
                assert_eq!(ctx.pc, cpu.current_pc());
            }
            let expected = if take_trap { 0 } else { 0x1234_5678u32 };
            let mut b = [0; 4];
            ir.read(0x1000, &mut b).unwrap();
            assert_eq!(u32::from_le_bytes(b), expected);
            mem.read_slice(&mut b, GuestAddress(0x1000)).unwrap();
            assert_eq!(u32::from_le_bytes(b), expected);
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(regs(&cpu).p[0], if take_trap { 0 } else { 0xff });
            assert_eq!(h.p[0], regs(&cpu).p[0]);
        }
    }
}

#[test]
fn floating_event_preserves_retired_result_and_reports_the_following_packet() {
    for level in LEVELS {
        let (_, mut cpu) = boot(0x1_1200, &[0xeb01_c200]);
        let mut input = regs(&cpu);
        input.r[1] = 0x3f80_0000;
        input.r[2] = 0x3380_0000;
        input.c[8] = 0x20c0_0000;
        cpu.set_state(&CpuState::hexagon(input.clone())).unwrap();
        let mut ctx = context(&input);
        if let ArchRegState::Hexagon(h) = &mut ctx.arch_regs {
            h.hardware = Some(Box::new(cpu.hardware().unwrap().clone()));
        }
        let f = function_at(&[0xeb01_c200], level, ISA, 8);
        let result = SmirInterpreter::new().execute_block(
            &mut ctx,
            &mut FlatMemory::new(0x4000),
            f.entry_block().unwrap(),
        );
        assert!(
            matches!(result,BlockResult::Continue(to) if to==u64::from(EVB+44)),
            "{result:?}"
        );
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let step = cpu.step_jit(level);
        #[cfg(not(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
        let step = cpu.step_insn();
        assert!(matches!(step, Ok(None)), "{step:?}");
        let hw = cpu.hardware().unwrap();
        assert_eq!(hw.read(3), 12);
        assert_eq!(hw.read(6), 0x3_12bf);
        assert_eq!(cpu.current_pc(), u64::from(EVB + 44));
        assert_eq!(cpu.instruction_count(), 3);
        assert_eq!(regs(&cpu).r[0], 0x3f80_0001);
        assert_eq!(regs(&cpu).usr(), 0x20c0_0020);
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.hardware.as_deref(), Some(hw));
        assert_eq!(h.r, regs(&cpu).r);
        assert_eq!(h.usr, regs(&cpu).usr());
        assert_eq!(ctx.insn_count, 1);
    }
}

#[test]
fn pending_output_keeps_the_old_mode_and_saved_elr_until_commit() {
    let (mem, mut cpu) = boot(0x9_1200, &[trap(true, 0x71), IMM]);
    for (offset, word) in [(0, RTE & !0x8000), (4, 0xa184_c700)] {
        mem.write_slice(
            &word.to_le_bytes(),
            GuestAddress((EVB + 36 + offset).into()),
        )
        .unwrap();
    }
    assert!(cpu.step_insn().unwrap().is_none());
    assert!(matches!(
        cpu.step_insn(),
        Ok(Some(VcpuExit::MmioWrite {
            addr: 0xf000_0000,
            ..
        }))
    ));
    assert_eq!(cpu.current_pc(), u64::from(EVB + 36));
    let state = cpu.get_state().unwrap();
    let saved = cpu.capture_backend_context().unwrap().unwrap();
    let mut resumed = HexagonVcpu::new_hardware(0, mem, ISA, Endianness::Little);
    let mut corrupt = saved.clone();
    corrupt.data[12 + 3 * 4..12 + 4 * 4].copy_from_slice(&16u32.to_le_bytes());
    assert!(
        resumed
            .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&corrupt))
            .is_err()
    );
    resumed
        .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
        .unwrap();
    assert_eq!(
        resumed.hardware().unwrap().privilege(),
        HexagonPrivilege::Monitor
    );
    assert!(resumed.step_insn().unwrap().is_none());
    assert_eq!(resumed.current_pc(), 12);
    assert_eq!(
        resumed.hardware().unwrap().privilege(),
        HexagonPrivilege::Guest
    );
    assert_eq!(resumed.instruction_count(), 4);
}

#[test]
fn misaligned_fetch_faults_before_packet_execution_without_translation() {
    for level in LEVELS {
        let (_, mut cpu) = boot(0x1200, &[IMM]);
        let mut initial = regs(&cpu);
        initial.set_pc(10);
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        let mut ctx = context(&initial);
        if let ArchRegState::Hexagon(h) = &mut ctx.arch_regs {
            h.hardware = Some(Box::new(cpu.hardware().unwrap().clone()));
        }
        // The public lifter rejects misaligned input before it sees the
        // bytes. Relocate a valid packet to exercise the runtime gate.
        let mut f = function_at(&[IMM], level, ISA, 8);
        for op in &mut f.blocks[0].ops {
            op.guest_pc = 10;
        }
        let result = SmirInterpreter::new().execute_block(
            &mut ctx,
            &mut FlatMemory::new(0x4000),
            f.entry_block().unwrap(),
        );
        assert!(
            matches!(result,BlockResult::Continue(to) if to==u64::from(EVB+8)),
            "{result:?}"
        );
        assert!(cpu.step_insn().unwrap().is_none());
        let hw = cpu.hardware().unwrap();
        assert_eq!(hw.read(3), 10);
        let saved = cpu.capture_backend_context().unwrap().unwrap();
        let state = cpu.get_state().unwrap();
        let mem = image(&[IMM], Endianness::Little);
        mem.write_slice(
            &0x6707_c003u32.to_le_bytes(),
            GuestAddress(u64::from(EVB + 8)),
        )
        .unwrap();
        let mut restored = HexagonVcpu::new_hardware(0, mem, ISA, Endianness::Little);
        restored
            .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
            .unwrap();
        assert_eq!(restored.hardware(), cpu.hardware());
        assert!(restored.step_insn().unwrap().is_none());
        assert_eq!(restored.hardware().unwrap().read(3), initial.r[7] & !3);
        assert_eq!(hw.read(6), 0x12_121e);
        assert_eq!(hw.read(4), 10);
        assert_eq!(cpu.current_pc(), u64::from(EVB + 8));
        assert_eq!(cpu.instruction_count(), 2);
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.hardware.as_deref(), Some(hw));
        assert_eq!(h.r, initial.r);
        assert_eq!(ctx.insn_count, 0);
    }
}
