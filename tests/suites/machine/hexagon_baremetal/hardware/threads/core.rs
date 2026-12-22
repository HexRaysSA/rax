//! Two schedulable contexts sharing exactly one Monitor core.
use super::*;
use rax::isa::hexagon::{HexagonCore, HexagonThreadState};

const ISA: HexagonIsa = HexagonIsa::V68;
const READ_MODE: u32 = 0x6e91_c005;
const READ_ID: u32 = 0x6e88_c006;
const WRITE_LOCAL: u32 = 0x6703_c000;
const READ_LOCAL: u32 = 0x6e80_c007;
const READ_EVB: u32 = 0x6e90_c008;

fn program() -> (Arc<GuestMemoryMmap>, HexagonRegisters) {
    let ram = image(
        &[
            EVB,
            WRITE_LOCAL,
            START,
            READ_MODE,
            RESUME,
            READ_MODE,
            READ_LOCAL,
        ],
        Endianness::Little,
    );
    for (i, w) in [READ_ID, READ_LOCAL, READ_EVB, WAIT, READ_MODE, STOP]
        .into_iter()
        .enumerate()
    {
        ram.write_slice(&w.to_le_bytes(), GuestAddress(0x100 + i as u64 * 4))
            .unwrap();
    }
    let mut r = HexagonRegisters::default();
    r.r[1] = 0x100;
    r.r[3] = 0x5678;
    r.r[4] = 2;
    (ram, r)
}

#[test]
fn start_wait_resume_and_stop_preserve_thread_identity_and_packet_counts() {
    for level in engines() {
        let (ram, initial) = program();
        let core = HexagonCore::new(ISA, 2).unwrap();
        let mut a = core.vcpu(0, ram.clone(), Endianness::Little).unwrap();
        let mut b = core.vcpu(1, ram, Endianness::Little).unwrap();
        a.set_state(&CpuState::hexagon(initial)).unwrap();
        assert_eq!(
            b.hardware().unwrap().thread_state(),
            HexagonThreadState::Stopped
        );
        assert!(matches!(step(&mut b, level), Some(VcpuExit::Hlt)));
        for _ in 0..3 {
            assert!(step(&mut a, level).is_none());
        }
        assert_eq!(a.hardware().unwrap().read(17), 3);
        assert_eq!(a.current_pc(), 12);
        for _ in 0..3 {
            assert!(step(&mut b, level).is_none());
        }
        assert_eq!(&regs(&b).r[6..9], &[1, 0, 0x100]);
        assert!(matches!(step(&mut b, level), Some(VcpuExit::Hlt)));
        assert_eq!(b.current_pc(), 0x110);
        assert!(step(&mut a, level).is_none());
        assert_eq!(regs(&a).r[5], 0x20003);
        assert!(step(&mut a, level).is_none());
        assert!(step(&mut b, level).is_none());
        assert_eq!(regs(&b).r[5], 3);
        assert!(matches!(step(&mut b, level), Some(VcpuExit::Hlt)));
        for _ in 0..2 {
            assert!(step(&mut a, level).is_none());
        }
        assert_eq!(regs(&a).r[5], 1);
        assert_eq!(regs(&a).r[7], 0x5678);
        assert_eq!((a.instruction_count(), b.instruction_count()), (7, 6));
    }
}

#[test]
fn smir_keeps_the_reset_frontier_and_private_state_through_peer_wakeup() {
    for level in LEVELS {
        let (ram, initial) = program();
        let core = HexagonCore::new(ISA, 2).unwrap();
        let mut threads = [context(&initial), context(&HexagonRegisters::default())];
        for (id, ctx) in threads.iter_mut().enumerate() {
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                unreachable!()
            };
            h.hardware = Some(core.hardware(id as u32).unwrap());
            h.core = Some(core.clone().into());
        }
        let mut mem = FlatMemory::new(0x4000);
        let mut interpreter = SmirInterpreter::new();
        for (index, id) in [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0]
            .into_iter()
            .enumerate()
        {
            let ctx = &mut threads[id];
            let pc = ctx.pc;
            let word = u32::from_le(ram.read_obj::<u32>(GuestAddress(pc)).unwrap());
            let f = function_at(&[word], level, ISA, pc);
            let result = interpreter.execute_block(ctx, &mut mem, f.entry_block().unwrap());
            if index == 3 {
                // The caller looked up PC=0 before START took effect.
                assert!(matches!(result, BlockResult::Continue(0x100)), "{result:?}");
                assert_eq!((ctx.pc, ctx.insn_count), (0x100, 0));
                continue;
            }
            assert!(
                matches!(result, BlockResult::Exit(ExitReason::Halt)),
                "{result:?}"
            );
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            match (id, pc) {
                (0, 12) => assert_eq!(h.r[5], 0x20003),
                (1, 0x110) => assert_eq!(h.r[5], 3),
                (0, 20) => assert_eq!(h.r[5], 1),
                _ => {}
            }
        }
        for (id, ctx) in threads.iter().enumerate() {
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(ctx.insn_count, [7, 6][id]);
            assert_eq!(h.r[7], [0x5678, 0][id]);
            if id == 1 {
                assert_eq!((h.r[6], h.r[8]), (1, 0x100));
            }
        }
    }
}

#[test]
fn high_thread_masks_latch_the_original_reset_vector_and_reject_invalid_ids() {
    for isa in CORES {
        let count = if matches!(isa, HexagonIsa::V68 | HexagonIsa::V69) {
            6
        } else {
            4
        };
        assert!(HexagonCore::new(isa, count + 1).is_err());
        assert!(HexagonCore::new(isa, 0).is_err());
        let core = HexagonCore::new(isa, count).unwrap();
        assert!(core.hardware(count.into()).is_err());
        let ram = image(&[EVB, START, 0x6702_c010, READ_MODE], Endianness::Little);
        for (pc, word) in [(0x100, READ_ID), (0x104, READ_EVB), (0x200, STOP)] {
            ram.write_slice(&word.to_le_bytes(), GuestAddress(pc))
                .unwrap();
        }
        let mut threads: Vec<_> = (0..count)
            .map(|id| {
                core.vcpu(id.into(), ram.clone(), Endianness::Little)
                    .unwrap()
            })
            .collect();
        let mut r = HexagonRegisters::default();
        r.r[1] = 0x100;
        r.r[2] = 0x200;
        let peers = 2 | (1 << (count - 1));
        r.r[4] = peers | 0xffff_ffc0;
        threads[0].set_state(&CpuState::hexagon(r)).unwrap();
        for _ in 0..4 {
            assert!(threads[0].step_insn().unwrap().is_none());
        }
        assert_eq!(regs(&threads[0]).r[5], peers | 1);
        for (id, cpu) in threads.iter_mut().enumerate().skip(1) {
            if peers & (1 << id) != 0 {
                assert!(cpu.step_insn().unwrap().is_none());
                assert!(cpu.step_insn().unwrap().is_none());
                assert_eq!(
                    (regs(cpu).r[6], regs(cpu).r[8]),
                    (id as u32, 0x200),
                    "{isa:?}"
                );
            } else {
                assert!(matches!(cpu.step_insn().unwrap(), Some(VcpuExit::Hlt)));
                assert_eq!(cpu.instruction_count(), 0);
            }
        }
    }
}

#[test]
fn host_thread_operations_use_the_shared_file_across_issues() {
    let ram = image(&[EVB, START, READ_MODE, READ_MODE], Endianness::Little);
    ram.write_slice(&WAIT.to_le_bytes(), GuestAddress(0x100))
        .unwrap();
    ram.write_slice(&STOP.to_le_bytes(), GuestAddress(0x104))
        .unwrap();
    let core = HexagonCore::new(ISA, 2).unwrap();
    let mut a = core.vcpu(0, ram.clone(), Endianness::Little).unwrap();
    let mut b = core.vcpu(1, ram, Endianness::Little).unwrap();
    let mut initial = HexagonRegisters::default();
    initial.r[1] = 0x100;
    initial.r[4] = 2;
    a.set_state(&CpuState::hexagon(initial)).unwrap();
    for _ in 0..2 {
        assert!(a.step_insn().unwrap().is_none());
    }
    assert!(matches!(b.step_insn().unwrap(), Some(VcpuExit::Hlt)));
    let sleeping = b.capture_backend_context().unwrap();
    let sleep_state = b.get_state().unwrap();
    b.wake();
    a.step_insn().unwrap();
    assert_eq!(regs(&a).r[5], 3);
    assert!(
        b.restore_checkpoint_context(&sleep_state, &EmulatorState::default(), sleeping.as_ref())
            .is_err()
    );
    assert!(matches!(b.step_insn().unwrap(), Some(VcpuExit::Hlt)));
    assert_eq!(b.instruction_count(), 2);
    assert!(!b.post_hardware_nmi());
    assert!(b.start_hardware_thread());
    assert_eq!(b.current_pc(), 0x100);
    assert!(b.post_hardware_interrupt(7));
    a.step_insn().unwrap();
    assert_eq!(regs(&a).r[5], 3);
    assert_eq!(a.hardware().unwrap().read(101), 1 << 7);
    assert!(matches!(b.step_insn().unwrap(), Some(VcpuExit::Hlt)));
    assert!(b.post_hardware_nmi());
    assert_eq!(b.current_pc(), 0x104);
    assert_eq!(b.hardware().unwrap().read(3), 0x104);
    let mut clocks = regs(&a);
    clocks.c[14] = 0x2345;
    clocks.c[31] = 7;
    a.update_state(&CpuState::hexagon(clocks)).unwrap();
    assert_eq!((regs(&b).c[14], regs(&b).c[31]), (0x2345, 7));
}

#[test]
fn shared_core_binds_distinct_threads_to_one_ram_and_endian() {
    let ram = image(&[STOP], Endianness::Little);
    let core = HexagonCore::new(ISA, 2).unwrap();
    let _a = core.vcpu(0, ram.clone(), Endianness::Little).unwrap();
    assert!(core.vcpu(0, ram.clone(), Endianness::Little).is_err());
    assert!(core.vcpu(1, ram.clone(), Endianness::Big).is_err());
    assert!(
        core.vcpu(1, image(&[STOP], Endianness::Little), Endianness::Little)
            .is_err()
    );
    let _b = core.vcpu(1, ram, Endianness::Little).unwrap();
}

#[test]
fn shared_jtlb_and_round_robin_locks_cannot_be_stolen_by_earlier_retries() {
    for level in engines() {
        for (lock, unlock, bit) in [
            (0x6c20_c020u32, 0x6c20_c040u32, 0x800),
            (0x6c20_c060, 0x6c20_c080, 0x1000),
        ] {
            let ram = image(
                &[lock, 0x6c04_c600, unlock, lock, unlock],
                Endianness::Little,
            );
            for (i, w) in [0x6c46_c008u32, unlock, lock, unlock]
                .into_iter()
                .enumerate()
            {
                ram.write_slice(&w.to_le_bytes(), GuestAddress(0x100 + i as u64 * 4))
                    .unwrap();
            }
            let core = HexagonCore::new(ISA, 3).unwrap();
            let [mut a, mut b, mut c] =
                [0, 1, 2].map(|id| core.vcpu(id, ram.clone(), Endianness::Little).unwrap());
            let mut initial = HexagonRegisters::default();
            initial.r[4..6].copy_from_slice(&[0x7400_0101, 0x8124_0000]);
            a.set_state(&CpuState::hexagon(initial)).unwrap();
            for _ in 0..2 {
                assert!(step(&mut a, level).is_none());
            }
            for peer in [&mut c, &mut b] {
                assert!(peer.start_hardware_thread());
                peer.set_current_pc(0x100).unwrap();
                assert!(step(peer, level).is_none());
                assert_eq!(&regs(peer).r[8..10], &[0x7400_0101, 0x8124_0000]);
                assert!(step(peer, level).is_none()); // Not the owner.
                assert_eq!(peer.hardware().unwrap().read(18) & bit, bit);
                assert!(matches!(step(peer, level), Some(VcpuExit::Hlt)));
                assert_eq!((peer.current_pc(), peer.instruction_count()), (0x108, 2));
            }
            assert!(step(&mut a, level).is_none()); // Release to thread 1.
            assert!(matches!(step(&mut c, level), Some(VcpuExit::Hlt)));
            assert!(matches!(step(&mut a, level), Some(VcpuExit::Hlt)));
            for owner in [&mut b, &mut c, &mut a] {
                assert!(step(owner, level).is_none());
                assert_eq!(owner.hardware().unwrap().read(18) & bit, bit);
                assert!(step(owner, level).is_none());
            }
            assert_eq!(a.hardware().unwrap().read(18) & bit, 0);
            assert_eq!(
                (
                    a.instruction_count(),
                    b.instruction_count(),
                    c.instruction_count()
                ),
                (5, 4, 4)
            );
        }
    }
}

#[test]
fn queued_miss_latches_the_fault_before_a_peer_can_fill_the_page() {
    const LOAD: u32 = 0x9183_c002; // R2=memw(R3)
    const LOCK: u32 = 0x6c20_c020;
    const UNLOCK: u32 = 0x6c20_c040;
    const RTE: u32 = 0x57e0_c000;
    // Map code, select EVB, enable translation, lock, start T1,
    // map its missing data page, then hand the lock to the miss handler.
    let words = [
        0x6c04_c000,
        EVB,
        SYSCFG,
        LOCK,
        0x646a_c020,
        0x6c06_c800,
        UNLOCK,
        LOCK,
    ];
    for level in engines() {
        let ram = image(&words, Endianness::Little);
        for (addr, word) in [(0x100, LOAD), (0x118, RTE), (0x2000, 0xdead_beef)] {
            ram.write_slice(&word.to_le_bytes(), GuestAddress(addr))
                .unwrap();
        }
        let core = HexagonCore::new(ISA, 2).unwrap();
        let shared = HexagonCore::new(ISA, 2).unwrap();
        let mut cpus = [0, 1].map(|id| core.vcpu(id, ram.clone(), Endianness::Little).unwrap());
        let mut init = HexagonRegisters::default();
        init.r[1] = 0x100;
        init.r[3] = 1;
        init.r[4..9].copy_from_slice(&[0xf700_0001, 0xc000_0000, 0xf700_0005, 0xc004_0000, 1]);
        init.r[10] = 2;
        let mut worker = HexagonRegisters::default();
        worker.r[3] = 0x4000_0000;
        let mut contexts = [context(&init), context(&worker)];
        for (id, r) in [init, worker].into_iter().enumerate() {
            cpus[id].set_state(&CpuState::hexagon(r)).unwrap();
            let ArchRegState::Hexagon(h) = &mut contexts[id].arch_regs else {
                unreachable!()
            };
            h.hardware = Some(shared.hardware(id as u32).unwrap());
            h.core = Some(shared.clone().into());
        }
        let mut mem = FlatMemory::new(0x4000);
        mem.load(0x2000, &0xdead_beefu32.to_le_bytes());
        let mut interpreter = SmirInterpreter::new();
        // The second T1 poll happens after T0 installed the missing PTE.
        for (tick, id) in [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0]
            .into_iter()
            .enumerate()
        {
            let cpu = &mut cpus[id];
            let pc = if tick == 5 { 0x100 } else { cpu.current_pc() };
            let word = u32::from_le(ram.read_obj::<u32>(GuestAddress(pc)).unwrap());
            let result = step(cpu, level);
            if matches!(tick, 5 | 7 | 9) {
                assert!(matches!(result, Some(VcpuExit::Hlt)), "{tick} {result:?}");
                assert_eq!(cpu.current_pc(), pc);
                cpu.capture_backend_context().unwrap();
            } else {
                assert!(result.is_none(), "{tick} {result:?}");
            }
            if tick == 10 {
                let hw = cpu.hardware().unwrap();
                assert_eq!((cpu.current_pc(), cpu.instruction_count()), (0x118, 0));
                assert_eq!(
                    (hw.read(3), hw.read(4), hw.read(6) & 255),
                    (0x100, 0x4000_0000, 0x70)
                );
                assert_eq!(hw.read(18) & 0x800, 0x800);
            }
            if let Some(level) = level {
                let ctx = &mut contexts[id];
                let f = crate::packet_memory::control_function_at(&[word], level, ISA, pc);
                let result = interpreter.execute_block(ctx, &mut mem, f.entry_block().unwrap());
                assert!(
                    matches!(
                        result,
                        BlockResult::Exit(ExitReason::Halt) | BlockResult::Continue(_)
                    ),
                    "{tick} {result:?}"
                );
                assert_eq!(
                    (ctx.pc, ctx.insn_count),
                    (cpu.current_pc(), cpu.instruction_count()),
                    "{tick} {level:?}"
                );
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.hardware.as_deref(), cpu.hardware(), "{tick}");
                assert_eq!(h.r, regs(cpu).r);
            }
        }
        assert_eq!(regs(&cpus[1]).r[2], 0xdead_beef);
        assert_eq!(
            (cpus[0].instruction_count(), cpus[1].instruction_count()),
            (8, 2)
        );
    }
}

#[test]
fn suspended_thread_keeps_old_system_inputs_across_peer_writes_reset_and_restore() {
    // EVB=R1, START(R10), enable PCYCLE, EVB=R2, START(R10).
    let ram = image(
        &[EVB, 0x646a_c020, SYSCFG, 0x6702_c010, 0x646a_c020],
        Endianness::Little,
    );
    for (pc, word) in [
        (0x100, 0x6e90_4008u32),
        (0x104, 0x9184_c002),
        (0x200, READ_ID),
    ] {
        ram.write_slice(&word.to_le_bytes(), GuestAddress(pc))
            .unwrap();
    }
    let core = HexagonCore::new(ISA, 2).unwrap();
    let mut a = core.vcpu(0, ram.clone(), Endianness::Little).unwrap();
    let mut b = core.vcpu(1, ram, Endianness::Little).unwrap();
    let mut start = HexagonRegisters::default();
    start.r[1] = 0x100;
    start.r[2] = 0x200;
    start.r[3] = 64;
    start.r[10] = 2;
    a.set_state(&CpuState::hexagon(start)).unwrap();
    let mut worker = HexagonRegisters::default();
    worker.r[4] = 0xf000_0000;
    b.set_state(&CpuState::hexagon(worker)).unwrap();
    for _ in 0..2 {
        assert!(a.step_insn().unwrap().is_none());
    }
    assert!(matches!(
        b.step_insn().unwrap(),
        Some(VcpuExit::MmioRead {
            addr: 0xf000_0000,
            size: 4
        })
    ));
    for _ in 0..3 {
        assert!(a.step_insn().unwrap().is_none());
    }
    assert_eq!(regs(&a).c[14], 6);
    assert_eq!(b.hardware_snapshot().unwrap().unwrap().read(16), 0x200);
    let saved = b.capture_backend_context().unwrap();
    let entry = b.get_state().unwrap();
    assert_eq!(regs(&b).c[14], 0);
    assert!(matches!(
        b.step_insn().unwrap(),
        Some(VcpuExit::MmioRead { .. })
    ));
    b.restore_checkpoint_context(&entry, &EmulatorState::default(), saved.as_ref())
        .unwrap();
    b.complete_io_in(&0x1122_3344u32.to_le_bytes());
    assert!(b.step_insn().unwrap().is_none());
    assert_eq!(b.current_pc(), 0x108);
    assert_eq!((regs(&b).r[8], regs(&b).r[2]), (0x100, 0x1122_3344));
    assert_eq!(b.hardware().unwrap().read(16), 0x200);
    assert!(b.step_insn().unwrap().is_none());
    assert_eq!(b.current_pc(), 0x204);
    assert_eq!(regs(&b).r[6], 1);
    assert_eq!(b.instruction_count(), 2);
}

#[cfg(feature = "debug")]
#[test]
fn reset_breakpoint_is_checked_at_the_new_vector_before_the_first_fetch() {
    let (ram, initial) = program();
    let core = HexagonCore::new(ISA, 2).unwrap();
    let mut primary = core.vcpu(0, ram.clone(), Endianness::Little).unwrap();
    let mut worker = core.vcpu(1, ram, Endianness::Little).unwrap();
    primary.set_state(&CpuState::hexagon(initial)).unwrap();
    worker.set_debug_breakpoint(0).unwrap();
    worker.set_debug_breakpoint(0x100).unwrap();
    assert!(matches!(worker.step_insn().unwrap(), Some(VcpuExit::Hlt)));
    for _ in 0..3 {
        assert!(primary.step_insn().unwrap().is_none());
    }
    assert!(matches!(
        worker.step_insn().unwrap(),
        Some(VcpuExit::GdbBreakpoint { addr: 0x100 })
    ));
    assert_eq!(worker.instruction_count(), 0);
    worker.clear_debug_breakpoint(0x100).unwrap();
    assert!(worker.step_insn().unwrap().is_none());
    assert_eq!((worker.current_pc(), regs(&worker).r[6]), (0x104, 1));
}
