//! V5x §2.3.9, V60/V61 Table 2-3 and V69 §§2.2.9 and 2.2.13.
//! Processor ticks at 600 MHz, thread packets at 100 MHz and Qtimer
//! ticks at 19.2 MHz. Use a wide elapsed-time reference throughout.
use super::packet_memory::{context, function_at, machine, regs};
use rax::config::{
    Endianness,
    HexagonIsa::{self, *},
};
use rax::isa::hexagon::{
    HexagonVcpu,
    decode::{DecodedInsn, decode},
};
use rax::smir::ir::context::ArchRegState;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};
use rax::vm::snapshot::EmulatorState;
use rax::vm::vcpu::{CpuState, HexagonRegisters, VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress};

const LEVELS: [OptLevel; 3] = [OptLevel::O0, OptLevel::O1, OptLevel::O2];
const PROFILES: [HexagonIsa; 10] = [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69];
const NOP: u32 = 0x7f00_c000;
const CYCLE: u32 = 0x680e_c008; // r9:8 = c15:14
const TIMER: u32 = 0x681e_c00a; // r11:10 = c31:30

fn pair(r: &[u32; 32], lo: usize) -> u64 {
    u64::from(r[lo]) | (u64::from(r[lo + 1]) << 32)
}

fn clocks(r: &HexagonRegisters) -> (u64, u64) {
    (pair(&r.c, 14), pair(&r.c, 30))
}

fn expected(isa: HexagonIsa, start: (u64, u64), packets: u64) -> (u64, u64) {
    let (cycle, timer) = start;
    let end = u128::from(cycle) + 6 * u128::from(packets);
    let elapsed = end * 19_200_000 / 600_000_000 - u128::from(cycle) * 19_200_000 / 600_000_000;
    match isa {
        V4 | V5 => start,
        V55 | V60 => (end as u64, timer),
        _ => (end as u64, timer.wrapping_add(elapsed as u64)),
    }
}

fn run(
    isa: HexagonIsa,
    endian: Endianness,
    words: &[u32],
    start: (u64, u64),
    permission: (Option<bool>, Option<bool>),
) -> HexagonRegisters {
    let (_, ram, mut before) = machine(words[0], 0x2000, 0x1000, endian);
    for (i, w) in words.iter().enumerate() {
        let bytes = match endian {
            Endianness::Little => w.to_le_bytes(),
            Endianness::Big => w.to_be_bytes(),
        };
        ram.write_slice(&bytes, GuestAddress(0x1000 + i as u64 * 4))
            .unwrap();
    }
    for (n, ticks) in [(14, start.0), (30, start.1)] {
        before.c[n] = ticks as u32;
        before.c[n + 1] = (ticks >> 32) as u32;
    }
    let mut cpu = HexagonVcpu::new(0, ram, isa, endian);
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    cpu.set_user_clock_access(permission.0, permission.1)
        .unwrap();
    let packets = words
        .iter()
        .filter(|w| matches!(**w >> 14 & 3, 0 | 3))
        .count() as u64;
    for n in 1..=packets {
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(clocks(&regs(&cpu)), expected(isa, start, n), "{isa:?} {n}");
    }
    let after = regs(&cpu);
    for level in LEVELS {
        let mut ctx = context(&before);
        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
            unreachable!()
        };
        h.clocks.user_upcycle = permission.0;
        h.clocks.user_utimer = permission.1;
        let f = function_at(words, level, isa, 0x1000);
        let exit = SmirInterpreter::new().execute_block(
            &mut ctx,
            &mut FlatMemory::new(0x4000),
            f.entry_block().unwrap(),
        );
        assert!(
            matches!(exit, BlockResult::Exit(ExitReason::Halt)),
            "{isa:?} {level:?} {exit:?}"
        );
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(ctx.insn_count, packets);
        assert_eq!((h.upcycle, h.utimer), expected(isa, start, packets));
        assert_eq!(h.r, after.r, "{isa:?} {level:?} {words:x?}");
    }
    after
}

#[test]
fn profile_gates_all_twelve_clock_transfers_and_progression() {
    for isa in PROFILES {
        for base in [14u32, 30] {
            let present = if base == 14 {
                !matches!(isa, V4 | V5)
            } else {
                !matches!(isa, V4 | V5 | V55 | V60)
            };
            for word in [
                0x6a00_c004 | (base << 16),
                0x6a00_c005 | ((base + 1) << 16),
                0x6800_c004 | (base << 16),
                0x6224_c000 | base,
                0x6225_c000 | (base + 1),
                0x6324_c000 | base,
            ] {
                assert_eq!(
                    !matches!(decode(word, None, isa).insn, DecodedInsn::Unknown(_)),
                    present,
                    "{isa:?} {word:x}"
                );
            }
        }
        let start = (u64::MAX - 2, u64::MAX);
        let mut words = vec![NOP & !0x8000, NOP];
        if !matches!(isa, V4 | V5) {
            words.push(CYCLE);
        }
        if !matches!(isa, V4 | V5 | V55 | V60) {
            words.push(TIMER);
        }
        for endian in [Endianness::Little, Endianness::Big] {
            let r = run(isa, endian, &words, start, (None, None));
            if words.len() >= 3 {
                assert_eq!(pair(&r.r, 8), 3);
            }
            if words.len() == 4 {
                assert_eq!(pair(&r.r, 10), 0);
            }
        }
    }
}

#[test]
fn clock_grants_are_independent_and_writes_never_change_time() {
    let start = (0x7654_3210_ffff_fffd, 0x89ab_cdef_ffff_ffff);
    for cycle in [None, Some(true), Some(false)] {
        for timer in [None, Some(true), Some(false)] {
            let words = [
                0x6322_c00e,
                0x6322_c01e,
                0x6222_c00e,
                0x6223_c00f,
                0x6222_c01e,
                0x6223_c01f,
                CYCLE,
                TIMER,
                0x6a0e_c004,
                0x6a0f_c005,
                0x6a1e_c006,
                0x6a1f_c007,
            ];
            let result = run(V68, Endianness::Little, &words, start, (cycle, timer));
            let c = |n| {
                if cycle == Some(false) {
                    0
                } else {
                    expected(V68, start, n).0
                }
            };
            let t = |n| {
                if timer == Some(false) {
                    0
                } else {
                    expected(V68, start, n).1
                }
            };
            assert_eq!(pair(&result.r, 8), c(6));
            assert_eq!(pair(&result.r, 10), t(7));
            assert_eq!(result.r[4], c(8) as u32);
            assert_eq!(result.r[5], (c(9) >> 32) as u32);
            assert_eq!(result.r[6], t(10) as u32);
            assert_eq!(result.r[7], (t(11) >> 32) as u32);
        }
    }
}

#[test]
fn packet_lengths_and_long_intervals_use_exact_fractional_ticks() {
    for seed in [0, u64::MAX - 11] {
        let start = (seed, u64::MAX - 19);
        let mut words = Vec::new();
        for n in 0..125 {
            words.extend(std::iter::repeat_n(NOP & !0x8000, n % 4));
            words.push(NOP);
        }
        words.extend([TIMER, CYCLE]);
        let r = run(V69, Endianness::Little, &words, start, (None, None));
        assert_eq!(pair(&r.r, 10), 4); // 750 processor cycles = 24 ticks
        assert_eq!(pair(&r.r, 8), seed.wrapping_add(756));
    }
}

#[test]
fn suspended_input_keeps_the_fractional_time_across_wrapped_clock_and_grants() {
    for hvm in [false, true] {
        let (_, ram, mut before) = machine(NOP, 0xf000_0000, 0x1000, Endianness::Little);
        for (i, word) in [0x6223_4012u32, 0x9181_c002, CYCLE, TIMER]
            .into_iter()
            .enumerate()
        {
            ram.write_obj(word.to_le(), GuestAddress(0x1004 + 4 * i as u64))
                .unwrap();
        }
        let new_cpu = || {
            if hvm {
                HexagonVcpu::new_hvm(0, ram.clone(), V68, Endianness::Little)
            } else {
                HexagonVcpu::new(0, ram.clone(), V68, Endianness::Little)
            }
        };
        let mut cpu = new_cpu();
        before.c[14] = u32::MAX - 2;
        before.c[15] = u32::MAX;
        before.c[30] = 99;
        before.c[8] = (1 << 10) | (1 << 11);
        before.c[18] = u32::MAX - 1;
        cpu.set_state(&CpuState::hexagon(before)).unwrap();
        cpu.set_user_clock_access(Some(false), Some(true)).unwrap();
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(clocks(&regs(&cpu)), (3, 99));
        assert!(matches!(
            cpu.step_insn(),
            Ok(Some(VcpuExit::MmioRead { size: 4, .. }))
        ));
        assert_eq!(clocks(&regs(&cpu)), (3, 99));
        assert!(cpu.set_user_clock_access(None, None).is_err());
        let saved = cpu.capture_backend_context().unwrap().unwrap();
        assert_eq!(
            &saved.data[..8],
            if hvm { b"RAXHM009" } else { b"RAXHX010" }
        );
        // 2^64 * 4 mod 125 = 89. Pending low word, synchronized FP.
        assert_eq!(&saved.data[8..12], &[9, 89, 2, 0xff]);
        let public = cpu.get_state().unwrap();
        let mut target = new_cpu();
        for (index, value) in [(8, 3), (8, 12), (8, 0x10), (9, 125), (10, 3), (11, 32)] {
            let mut bad = saved.clone();
            bad.data[index] = value;
            assert!(
                target
                    .restore_checkpoint_context(&public, &EmulatorState::default(), Some(&bad))
                    .is_err()
            );
            assert_eq!(target.current_pc(), 0);
            assert_eq!(target.instruction_count(), 0);
        }
        target
            .restore_checkpoint_context(&public, &EmulatorState::default(), Some(&saved))
            .unwrap();
        target.complete_io_in(&0x7654_3210u32.to_le_bytes());
        assert!(target.step_insn().unwrap().is_none());
        let r = regs(&target);
        assert_eq!(r.r[2], 0x7654_3210);
        assert_eq!(pair(&r.c, 18), 0x1_5566_7788);
        assert_eq!(clocks(&r), (9, 100)); // (9 * 4 + 89) / 125 = 1
        assert!(target.step_insn().unwrap().is_none());
        assert!(target.step_insn().unwrap().is_none());
        let r = regs(&target);
        assert_eq!(pair(&r.r, 8), if hvm { 9 } else { 0 });
        assert_eq!(pair(&r.r, 10), 100);
        assert_eq!(clocks(&r), (21, 100));
    }
}

#[test]
fn precise_fault_does_not_consume_a_thread_cycle() {
    let words = [CYCLE & !0x8000, 0x9181_c002];
    let (mut cpu, ram, mut before) = machine(words[0], 0x2001, 0x1000, Endianness::Little);
    ram.write_obj(words[1].to_le(), GuestAddress(0x1004))
        .unwrap();
    before.c[14] = 30;
    before.c[30] = 0xffff_ffff;
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    assert!(matches!(
        cpu.step_insn(),
        Err(rax::error::Error::AlignmentFault { .. })
    ));
    assert_eq!(clocks(&regs(&cpu)), (30, 0xffff_ffff));
    assert_eq!(regs(&cpu).r, before.r);
    for level in LEVELS {
        let f = function_at(&words, level, V68, 0x1000);
        let mut ctx = context(&before);
        let exit = SmirInterpreter::new().execute_block(
            &mut ctx,
            &mut FlatMemory::new(0x4000),
            f.entry_block().unwrap(),
        );
        assert!(matches!(
            exit,
            BlockResult::Exit(ExitReason::AlignmentFault { .. })
        ));
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!((h.upcycle, h.utimer), (30, 0xffff_ffff));
        assert_eq!(h.r, before.r);
    }
}
