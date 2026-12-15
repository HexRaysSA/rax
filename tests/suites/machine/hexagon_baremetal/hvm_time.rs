//! HVM §10.2, A.2.5/9 and Comet Linux v6.12 arch/hexagon/kernel/time.c.
//! Only the guest ABI is visible here. No host clock or test-side ticks.
use super::*;

const GET: u32 = 0x5480_c118;
const SET: u32 = 0x5480_c11c;
const WAIT: u32 = 0x5480_c200;
const INTOP: u32 = 0x5480_c014;
const STORE: u32 = 0xa184_c000;
const LOAD: u32 = 0x9184_c003;
const TIMER: u32 = 0xab00_0000;

impl Guest {
    fn timer_word(&mut self, offset: u32, data: u32) -> u32 {
        self.args(&[data, 0, 0, 0xfeed, TIMER + offset]);
        self.step(self.ctx.pc as u32 + 4, true).r[3]
    }
}

#[test]
fn guest_timestamp_carries_wraps_and_counts_packets_once() {
    for level in LEVELS {
        let mut g = Guest::new(
            level,
            &[(0x1000, &[GET, SET, GET, GET, 0x7f00_4000, 0x7f00_c000, GET])],
            0,
        );
        assert_eq!(&g.step(0x1004, true).r[..2], &[0, 0]);
        g.args(&[0xffff_fff4, 0xffff_ffff]);
        g.step(0x1008, true);
        g.restore_cpu();
        assert_eq!(&g.step(0x100c, true).r[..2], &[0xffff_fffa, u32::MAX]);
        assert_eq!(&g.step(0x1010, true).r[..2], &[0, 0]);
        g.step(0x1018, true);
        assert_eq!(&g.step(0x101c, true).r[..2], &[12, 0]);
    }
}

#[test]
fn timer_store_forwarding_rollback_and_precise_address() {
    for level in LEVELS {
        let mut g = Guest::new(
            level,
            &[
                (
                    0x1000,
                    &[SETVEC, 0xa184_4000, LOAD, 0xa184_4000, 0x9185_c003],
                ),
                (0x1808, &[GETREGS, LOAD, GET]),
            ],
            0,
        );
        g.step(0x1004, true);
        // A store followed by a load of ENABLE sees its masked value.
        g.args(&[u32::MAX, 0, 0, 0, TIMER + 8]);
        assert_eq!(g.step(0x100c, true).r[3], 3);
        g.args(&[0, 0, 0, 0xfeed, TIMER + 8, 0x9000]);
        g.step(0x1808, false);
        assert_eq!(&g.step(0x180c, true).r[..4], &[0x100c, 0x22, 0, 0x9000]);
        assert_eq!(g.timer_word(8, 0), 3);
        assert_eq!(&g.step(0x1814, true).r[..2], &[24, 0]);
    }
}

#[test]
fn linux_oneshot_wakes_at_exact_deadline_including_after_restore() {
    for level in LEVELS {
        let mut g = Guest::new(
            level,
            &[
                (
                    0x1000,
                    &[SETVEC, INTOP, STORE, STORE, STORE, STORE, SETIE, WAIT, GET],
                ),
                (0x181c, &[GETREGS, GET, STORE, LOAD, INTOP]),
            ],
            0,
        );
        g.step(0x1004, true);
        assert_eq!(g.intop(3, 3, 0), 0);
        g.timer_word(12, 1);
        g.timer_word(12, 0);
        g.timer_word(0, 15);
        g.timer_word(8, 1);
        g.args(&[1]);
        g.step(0x101c, true);
        g.sleep(true);
        g.restore_cpu();
        g.step(0x181c, false);
        assert_eq!(&g.step(0x1820, true).r[..4], &[0x1020, 0x4000_0003, 0, 0]);
        // 600,000,000 pcycles/s / 32,000 ticks/s * 15 ticks + vmgetregs.
        assert_eq!(&g.step(0x1824, true).r[..2], &[281_256, 0]);
        g.timer_word(8, 0);
        assert_eq!(g.timer_word(4, 0), 15);
        assert_eq!(g.intop(8, 3, 0), 2);
    }
}

#[test]
fn timer_rejects_nonword_reserved_and_locked_accesses() {
    for level in LEVELS {
        for (word, offset, cause) in [
            (0x9124_c003, 0, 0x22),
            (0xa104_c000, 0, 0x23),
            (0xa0c4_c000, 0, 0x23), // dczeroa(R4) cannot clear an I/O register bank
            (0x9204_c003, 0, 0x22),
            (0x9024_c008, 0, 0x22), // R8=membh(R4)
            (0x90a4_c008, 0, 0x22), // R9:8=memubh(R4), four bytes but not scalar I/O
            (0xa0a4_c008, 0, 0x23), // memw_rl(R4):at = R0
            (0xa0a4_c028, 0, 0x23), // memw_rl(R4):st = R0
            (0xa0e4_c008, 0, 0x23), // memd_rl(R4):at = R1:0
            (LOAD, 16, 0x22),
            (STORE, 0xffc, 0x23),
        ] {
            let mut g = Guest::new(level, &[(0x1000, &[SETVEC, word]), (0x1808, &[GETREGS])], 0);
            g.step(0x1004, true);
            g.args(&[0, 0, 0, 0, TIMER + offset]);
            g.step(0x1808, false);
            assert_eq!(
                &g.step(0x180c, true).r[..4],
                &[0x1004, cause, 0, TIMER + offset]
            );
        }
    }
}

#[test]
fn vector_device_access_enters_the_exception_handler_at_the_faulting_packet() {
    for level in LEVELS {
        for word in [0x2804_c000, 0x2824_c000, 0x2884_c000] {
            let mut g = Guest::new(level, &[(0x1000, &[SETVEC, word]), (0x1808, &[GETREGS])], 0);
            g.step(0x1004, true);
            g.args(&[0, 0, 0, 0, TIMER]);
            g.step(0x1808, false);
            let record = g.step(0x180c, true);
            assert_eq!(&record.r[..2], &[0x1004, 0x26]);
        }
    }
}

#[test]
fn timestamp_calls_are_guest_only() {
    for level in LEVELS {
        for word in [GET, SET] {
            let mut g = Guest::enter_user(level, &[word], &[GETREGS], &[]);
            let pc = g.ctx.pc as u32;
            g.step(0x1808, false);
            let r = g.step(0x180c, true);
            assert_eq!(&r.r[..2], &[pc, ENABLED_USER | 0x1b]);
        }
    }
}

#[test]
fn masked_irq_does_not_force_wake_and_settime_does_not_reset_phase() {
    for level in LEVELS {
        let mut g = Guest::new(
            level,
            &[(
                0x1000,
                &[STORE, STORE, INTOP, SET, WAIT, GET, LOAD, INTOP, INTOP],
            )],
            0,
        );
        g.timer_word(0, 2);
        g.timer_word(8, 3);
        assert_eq!(g.intop(3, 3, 0), 0);
        g.args(&[100, 1]);
        g.step(0x1010, true);
        g.sleep(true);
        // The source reaches tick 2 after 37500 cycles. vmsettime was
        // issued 18 cycles from reset. IE=0 wakes without claiming.
        let awake = g.step(0x1018, true);
        assert_eq!(&awake.r[..2], &[37_582, 1]);
        // Idle until 37,500 processor cycles, then retire GET in six.
        // 37,506 × 4 / 125 = 1,200 + 24/125 Qtimer ticks.
        assert_eq!(&awake.c[14..16], &[37_506, 0]);
        assert_eq!(&awake.c[30..32], &[1_200, 0]);
        assert_eq!(g.timer_word(4, 0), 0);
        assert_eq!(g.intop(8, 3, 0), 7);
        assert_eq!(g.intop(7, 0, 0), 3);

        let mut g = Guest::new(level, &[(0x1000, &[STORE, STORE, WAIT, GET])], 0);
        g.timer_word(0, 1);
        g.timer_word(8, 1);
        g.sleep(true);
        g.sleep(false);
        g.restore_cpu();
        g.sleep(false);
    }
}

#[test]
fn malformed_clock_never_replaces_live_time_or_controller() {
    let mut g = Guest::new(OptLevel::O0, &[(0x1000, &[SET, GET])], 0);
    g.args(&[456, 123]);
    g.step(0x1004, true);
    let state = g.cpu.get_state().unwrap();
    let raw = g.cpu.capture_backend_context().unwrap().unwrap();
    let n = raw.data.len();
    assert_eq!(&raw.data[n - 24..n - 20], &462u32.to_le_bytes());
    for (offset, bad) in [(4, 18_750u32), (4, u32::MAX), (8, 4)] {
        let mut corrupt = raw.clone();
        corrupt.data[n - offset..n - offset + 4].copy_from_slice(&bad.to_le_bytes());
        assert!(
            g.cpu
                .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&corrupt))
                .is_err()
        );
    }
    assert_eq!(&g.step(0x1008, true).r[..2], &[462, 123]);
}

#[test]
fn timer_memop_and_byte_order_use_the_translated_word_registers() {
    // The device is little endian even when the guest is big endian.
    const ADD: u32 = 0x3f44_c001; // memw(R4+#0) += #1
    let words = [STORE, ADD, LOAD];
    for endian in [Endianness::Little, Endianness::Big] {
        let mut r = HexagonRegisters::default();
        r.r[0] = 0x0100_0000;
        r.r[4] = TIMER + 8;
        r.set_pc(0x1000);
        let mut image = vec![0; 0x2000];
        for (i, word) in words.iter().enumerate() {
            let bytes = match endian {
                Endianness::Little => word.to_le_bytes(),
                Endianness::Big => word.to_be_bytes(),
            };
            image[0x1000 + i * 4..0x1004 + i * 4].copy_from_slice(&bytes);
        }
        let ram =
            Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), image.len())]).unwrap());
        ram.write_slice(&image, GuestAddress(0)).unwrap();
        let mut cpu = HexagonVcpu::new_hvm(0, ram, HexagonIsa::V68, endian);
        cpu.set_state(&CpuState::hexagon(r.clone())).unwrap();
        // LE stores 0 (mask 3), then adds 1. BE stores 1 on the bus,
        // then the low bit of its increment is discarded by the mask.
        let expected = if endian == Endianness::Little {
            1
        } else {
            0x0100_0000
        };
        for level in LEVELS {
            let mut ctx = context(&r);
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                unreachable!()
            };
            h.hvm = Some(HexagonHvm::new(endian));
            let mut mem = FlatMemory::new(image.len());
            mem.load(0, &image);
            let f = function_at(&words, level, HexagonIsa::V68, 0x1000);
            let result =
                SmirInterpreter::new().execute_block(&mut ctx, &mut mem, f.entry_block().unwrap());
            assert!(
                matches!(result, BlockResult::Exit(ExitReason::Halt)),
                "{result:?}"
            );
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.r[3], expected);
            assert_eq!(ctx.insn_count, 3);
        }
        for _ in words {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        assert_eq!(regs(&cpu).r[3], expected);
    }
}

#[test]
fn checkpoint_during_mmio_keeps_timer_store_and_counts_only_one_retirement() {
    let mut g = Guest::new(
        OptLevel::O0,
        &[(0x1000, &[0xa184_4000, 0x9185_c003, LOAD, GET])],
        0,
    );
    g.args(&[0x345, 0, 0, 0, TIMER, 0xf000_0000]);
    for _ in 0..2 {
        assert!(matches!(
            g.cpu.step_insn(),
            Ok(Some(VcpuExit::MmioRead {
                addr: 0xf000_0000,
                size: 4
            }))
        ));
        assert_eq!(g.cpu.instruction_count(), 0);
        g.restore_cpu();
    }
    g.cpu.complete_io_in(&77u32.to_le_bytes());
    assert!(g.cpu.step_insn().unwrap().is_none());
    assert_eq!(regs(&g.cpu).r[3], 77);
    assert!(g.cpu.step_insn().unwrap().is_none());
    assert_eq!(regs(&g.cpu).r[3], 0x345);
    assert!(g.cpu.step_insn().unwrap().is_none());
    assert_eq!(&regs(&g.cpu).r[..2], &[12, 0]);
}

#[test]
fn user_grants_survive_migration_and_guest_reads_remain_privileged() {
    const CYCLE: u32 = 0x680e_c008;
    const TIMER: u32 = 0x681e_c00a;
    for level in LEVELS {
        for cycle in [None, Some(false), Some(true)] {
            for timer in [None, Some(false), Some(true)] {
                let mut g =
                    Guest::enter_user(level, &[CYCLE, TIMER, TRAP], &[GETREGS], &[CYCLE, TIMER]);
                g.cpu.set_user_clock_access(cycle, timer).unwrap();
                let ArchRegState::Hexagon(h) = &mut g.ctx.arch_regs else {
                    unreachable!()
                };
                h.clocks.user_upcycle = cycle;
                h.clocks.user_utimer = timer;
                g.restore_cpu();
                // Nine entry packets, one with an extender, precede User.
                let a = g.step(0x1404, true);
                assert_eq!(&a.r[8..10], &[if cycle == Some(true) { 54 } else { 0 }, 0]);
                let b = g.step(0x1408, true);
                assert_eq!(&b.r[10..12], &[u32::from(timer == Some(true)), 0]);
                g.step(0x1814, true);
                assert_eq!(&g.step(0x1818, true).r[8..10], &[72, 0]);
                assert_eq!(&g.step(0x181c, true).r[10..12], &[2, 0]);
            }
        }
    }
}
