//! V68 §§2.2.3 and 4.3.4. A USR write changes the visible register and
//! rounding mode immediately. Only the trap enable field waits for isync.
use super::packet_memory::{context, function_at, lifted, machine, regs};
use rax::config::{Endianness, HexagonIsa};
use rax::isa::hexagon::HexagonVcpu;
use rax::smir::ir::context::ArchRegState;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};
use rax::vm::snapshot::EmulatorState;
use rax::vm::vcpu::{CpuState, VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress};

const WRITE: u32 = 0x6224_c008; // usr=r4
const PAIR: u32 = 0x6324_c008; // c9:8=r5:4
const READ: u32 = 0x6a08_c006; // r6=usr
const ADD: u32 = 0xeb01_c200; // r0=sfadd(r1,r2)
const ISYNC: u32 = 0x57c0_c002;
const BARRIER: u32 = 0xa800_c000;
const LEVELS: [OptLevel; 3] = [OptLevel::O0, OptLevel::O1, OptLevel::O2];
const ROUND_UP: u32 = 3 << 22;
const INEXACT: u32 = 1 << 5;
const ENABLE: u32 = 1 << 29;

#[test]
fn enable_waits_for_isync_while_rounding_and_usr_reads_change_immediately() {
    // 1 + 2^-24 is a tie. Round up produces 0x3f800001 and FPINPF.
    for write in [WRITE, PAIR] {
        let words = [write, READ, BARRIER, ADD, ISYNC, ADD, READ];
        let (mut cpu, ram, mut before) = machine(write, 0x3f80_0000, 0x1000, Endianness::Little);
        before.r[2] = 0x3380_0000;
        before.r[4] = ENABLE | ROUND_UP;
        before.r[5] = 0x3000;
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        for (i, w) in words.iter().enumerate() {
            ram.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
                .unwrap();
        }
        for i in 0..5 {
            assert!(
                cpu.step_insn().unwrap().is_none(),
                "unexpected exit in packet {i}"
            );
            assert_eq!(regs(&cpu).pc(), 0x1004 + 4 * i);
            if i >= 3 {
                assert_eq!(regs(&cpu).r[0], 0x3f80_0001);
                assert_eq!(regs(&cpu).usr(), ENABLE | ROUND_UP | INEXACT);
            }
        }
        assert!(matches!(
            cpu.step_insn().unwrap(),
            Some(VcpuExit::Exception(0xbf))
        ));
        let after = regs(&cpu);
        assert_eq!(after.pc(), 0x1018);
        assert_eq!(after.r[6], ENABLE | ROUND_UP);
        assert_eq!(cpu.instruction_count(), 6);
        for level in LEVELS {
            let (ctx, _, result) = lifted(&words, &before, level);
            assert!(
                matches!(
                    result,
                    BlockResult::Exit(ExitReason::Interrupt { vector: 0xbf })
                ),
                "{level:?} {result:?}"
            );
            assert_eq!(ctx.pc, 0x1018);
            assert_eq!(ctx.insn_count, 6);
            let ArchRegState::Hexagon(h) = ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.usr, ENABLE | ROUND_UP | INEXACT);
            assert_eq!(h.r, after.r);
        }
    }
}

#[test]
fn disable_waits_for_sync_across_blocks_and_uses_live_sticky_flags() {
    // The old enable remains active even across two writes and a trap.
    // Synchronizing does not clear flag bits or raise an exception itself.
    let words = [WRITE, PAIR, ADD, ISYNC, ADD];
    for bit in 1..=5 {
        let sticky = 1 << bit;
        let (mut cpu, ram, mut before) = machine(WRITE, 0, 0x1000, Endianness::Little);
        before.c[8] = sticky << 24;
        before.r[4] = sticky;
        before.r[2] = 0;
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        for (i, w) in words.iter().enumerate() {
            ram.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
                .unwrap();
            let exit = cpu.step_insn().unwrap();
            assert!(
                matches!(
                    (i, &exit),
                    (2, Some(VcpuExit::Exception(0xbf))) | (0 | 1 | 3 | 4, None)
                ),
                "flag {bit} packet {i} {exit:?}"
            );
            assert_eq!(regs(&cpu).usr(), sticky);
        }
        for level in LEVELS {
            let mut ctx = context(&before);
            let mut memory = FlatMemory::new(0x4000);
            for (i, w) in words.iter().enumerate() {
                let func = function_at(&[*w], level, HexagonIsa::V68, ctx.pc);
                let result = SmirInterpreter::new().execute_block(
                    &mut ctx,
                    &mut memory,
                    func.entry_block().unwrap(),
                );
                assert!(
                    matches!(
                        (i, &result),
                        (2, BlockResult::Exit(ExitReason::Interrupt { vector: 0xbf }))
                            | (0 | 1 | 3 | 4, BlockResult::Exit(ExitReason::Halt))
                    ),
                    "flag {bit} packet {i} {level:?} {result:?}"
                );
                assert_eq!(ctx.pc, 0x1004 + 4 * i as u64);
            }
        }
    }
}

#[test]
fn checkpoint_retains_the_effective_mask_until_sync_on_flat_and_hvm_cpus() {
    for hvm in [false, true] {
        let (_, ram, mut before) = machine(WRITE, 0, 0x1000, Endianness::Little);
        let new_cpu = || {
            if hvm {
                HexagonVcpu::new_hvm(0, ram.clone(), HexagonIsa::V68, Endianness::Little)
            } else {
                HexagonVcpu::new(0, ram.clone(), HexagonIsa::V68, Endianness::Little)
            }
        };
        let mut cpu = new_cpu();
        before.r[2] = 0;
        before.r[4] = ENABLE | INEXACT;
        cpu.set_state(&CpuState::hexagon(before)).unwrap();
        for (i, w) in [WRITE, ADD, ISYNC, WRITE].into_iter().enumerate() {
            ram.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
                .unwrap();
        }
        assert!(cpu.step_insn().unwrap().is_none());
        let state = cpu.get_state().unwrap();
        let saved = cpu.capture_backend_context().unwrap().unwrap();
        let pending_tag = if hvm { b"RAXHM006" } else { b"RAXHX007" };
        assert_eq!(&saved.data[..8], pending_tag);
        assert_eq!(saved.data[8], 0);
        let mut restored = new_cpu();
        for bad in [None, Some(0x10), Some(0x20), Some(0xff)] {
            // 0x10 equals the programmed mask. Higher bits are reserved.
            let mut invalid = saved.clone();
            if let Some(value) = bad {
                invalid.data[8] = value;
            } else {
                invalid.data.truncate(8);
            }
            assert!(
                restored
                    .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&invalid))
                    .is_err()
            );
            assert_eq!(regs(&restored).pc(), 0);
            assert_eq!(restored.instruction_count(), 0);
        }
        restored
            .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
            .unwrap();
        assert!(restored.step_insn().unwrap().is_none());
        assert_eq!(regs(&restored).pc(), 0x1008);
        assert!(restored.step_insn().unwrap().is_none());
        assert_eq!(regs(&restored).usr(), ENABLE | INEXACT);
        assert!(restored.step_insn().unwrap().is_none());
        assert_eq!(restored.instruction_count(), 4);
        let synced = restored.capture_backend_context().unwrap().unwrap();
        assert_eq!(
            &synced.data[..8],
            if hvm { b"RAXHM005" } else { b"RAXHX006" }
        );
    }
}

#[test]
fn abandoned_usr_write_cannot_activate_a_pending_enable() {
    // Program FPINPE, then try to undo it in the same packet as an
    // unaligned load. The fault cancels both the USR change and its latch.
    let words = [WRITE, 0x6225_4008, 0x9183_c006, ADD];
    let (mut cpu, ram, mut before) = machine(WRITE, 0, 0x1000, Endianness::Little);
    before.r[2] = 0;
    before.r[3] = 0x2001;
    before.r[4] = ENABLE | INEXACT;
    before.r[5] = 0;
    for (i, w) in words.iter().enumerate() {
        ram.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
            .unwrap();
    }
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    assert!(cpu.step_insn().unwrap().is_none());
    assert!(matches!(
        cpu.step_insn(),
        Err(rax::error::Error::AlignmentFault { .. })
    ));
    assert_eq!(regs(&cpu).pc(), 0x1004);
    assert_eq!(regs(&cpu).usr(), ENABLE | INEXACT);
    cpu.set_current_pc(0x100c).unwrap();
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(cpu.instruction_count(), 2);
    for level in LEVELS {
        let (mut ctx, mut memory, exit) = lifted(&words, &before, level);
        assert!(
            matches!(exit, BlockResult::Exit(ExitReason::AlignmentFault { .. })),
            "{exit:?}"
        );
        assert_eq!(ctx.pc, 0x1004);
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.usr, ENABLE | INEXACT);
        assert_eq!(h.fp_trap_enables, Some(0));
        let next = function_at(&[ADD], level, HexagonIsa::V68, 0x100c);
        let result = SmirInterpreter::new().execute_block(
            &mut ctx,
            &mut memory,
            next.entry_block().unwrap(),
        );
        assert!(
            matches!(result, BlockResult::Exit(ExitReason::Halt)),
            "{result:?}"
        );
        assert_eq!(ctx.insn_count, 2);
    }
}

#[test]
fn mmio_suspension_retains_the_mask_of_the_last_retired_packet() {
    // The second USR write selects a different mask while the active
    // pre-isync mask is still zero. Its MMIO companion can suspend.
    for access in [0x9183_c006, 0xa183_c600] {
        let words = [WRITE, 0x6225_4008, access, ADD, ISYNC, ADD];
        let (mut cpu, ram, mut before) = machine(WRITE, 0, 0x1000, Endianness::Little);
        before.r[2] = 0;
        before.r[3] = 0xf000_0000;
        before.r[4] = ENABLE | INEXACT;
        before.r[5] = (1 << 25) | 2;
        for (i, w) in words.iter().enumerate() {
            ram.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
                .unwrap();
        }
        cpu.set_state(&CpuState::hexagon(before)).unwrap();
        assert!(cpu.step_insn().unwrap().is_none());
        let request = cpu.step_insn().unwrap().unwrap();
        assert_eq!(regs(&cpu).usr(), ENABLE | INEXACT);
        assert_eq!(cpu.instruction_count(), 1);
        let saved = cpu.capture_backend_context().unwrap().unwrap();
        let mut next = HexagonVcpu::new(0, ram, HexagonIsa::V68, Endianness::Little);
        next.restore_checkpoint_context(
            &cpu.get_state().unwrap(),
            &EmulatorState::default(),
            Some(&saved),
        )
        .unwrap();
        if access == 0x9183_c006 {
            assert!(matches!(request, VcpuExit::MmioRead { .. }));
            next.complete_io_in(&0x7654_3210u32.to_le_bytes());
        } else {
            assert!(matches!(request, VcpuExit::MmioWrite { .. }));
        }
        assert!(next.step_insn().unwrap().is_none());
        assert_eq!(regs(&next).usr(), (1 << 25) | 2);
        // No other register overlay is allowed to synchronize the mask.
        let mut overlay = regs(&next);
        overlay.r[7] = 7;
        next.update_state(&CpuState::hexagon(overlay)).unwrap();
        assert!(next.step_insn().unwrap().is_none());
        assert!(next.step_insn().unwrap().is_none());
        assert!(matches!(
            next.step_insn().unwrap(),
            Some(VcpuExit::Exception(0xbf))
        ));
        assert_eq!(regs(&next).pc(), 0x1018);
        assert_eq!(next.instruction_count(), 5);
    }
}

#[test]
fn every_effective_programmed_and_sticky_mask_combination() {
    // Exact zero addition leaves all five supplied flags undisturbed.
    let words = [WRITE, ADD, ISYNC, ADD];
    let (mut cpu, ram, mut before) = machine(words[0], 0, 0x1000, Endianness::Little);
    before.r[2] = 0;
    for (i, w) in words.iter().enumerate() {
        ram.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
            .unwrap();
    }
    let blocks = LEVELS.map(|level| {
        words
            .into_iter()
            .enumerate()
            .map(|(i, w)| function_at(&[w], level, HexagonIsa::V68, 0x1000 + 4 * i as u64))
            .collect::<Vec<_>>()
    });
    let mut memory = FlatMemory::new(0x4000);
    let mut n = 0;
    for old in 0..32u32 {
        for new in 0..32u32 {
            for sticky in 0..32u32 {
                before.c[8] = old << 25;
                before.r[4] = (new << 25) | (sticky << 1);
                let expected = [false, old & sticky != 0, false, new & sticky != 0];
                cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                for (i, traps) in expected.iter().copied().enumerate() {
                    let exit = cpu.step_insn().unwrap();
                    assert!(
                        matches!(
                            (exit, traps),
                            (None, false) | (Some(VcpuExit::Exception(0xbf)), true)
                        ),
                        "{i} {old} {new} {sticky}"
                    );
                    assert_eq!(regs(&cpu).usr(), before.r[4]);
                }
                for f in &blocks {
                    let mut ctx = context(&before);
                    for (i, traps) in expected.iter().copied().enumerate() {
                        let result = SmirInterpreter::new().execute_block(
                            &mut ctx,
                            &mut memory,
                            f[i].entry_block().unwrap(),
                        );
                        assert!(
                            matches!(
                                (result, traps),
                                (BlockResult::Exit(ExitReason::Halt), false)
                                    | (
                                        BlockResult::Exit(ExitReason::Interrupt { vector: 0xbf }),
                                        true
                                    )
                            ),
                            "{i} {old} {new} {sticky}"
                        );
                        assert_eq!(ctx.pc, 0x1004 + 4 * i as u64);
                    }
                }
                n += 1;
            }
        }
    }
    assert_eq!(n, 32768);
}
