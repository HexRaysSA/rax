//! HVM §§5–6 and Appendix A. Comet exposes 32 first-level interrupts.
//! Test the actual trap ABI in both engines, including delivery with no
//! retired packet and a saved PC at the instruction following vmwait.
use super::*;

const INTOP: u32 = 0x5480_c014;
const WAIT: u32 = 0x5480_c200;
const NOP: u32 = 0x7f00_c000;
const FAIL: u32 = u32::MAX;

impl Guest {
    pub(super) fn intop(&mut self, op: u32, line: u32, target: u32) -> u32 {
        self.args(&[op, line, target]);
        self.step(self.ctx.pc as u32 + 4, true).r[0]
    }
}

#[test]
fn masked_posts_priority_claim_clear_and_affinity() {
    for level in LEVELS {
        let mut g = Guest::new(level, &[(0x1000, &[INTOP; 64])], 0);
        // STATUS returns pending, local, global in bits 0,1,2.
        for (op, line, target, expected) in [
            (0, FAIL, FAIL, 0),
            (7, 0, 0, FAIL),
            (6, 0, 0, FAIL),
            (8, 31, 0, 4),
            (9, 31, 0, 0),
            (8, 31, 0, 5),
            (7, 0, 0, FAIL),
            (5, 31, 1, FAIL),
            (8, 31, 0, 5),
            (5, 31, 0, 0),
            (7, 0, 0, 31),
            (8, 31, 0, 7),
            (3, 0, 0, 0),
            (9, 0, 0, 0),
            (7, 31, 0, 0),
            (2, 0, 0, 0),
            (7, 0, 0, 31),
            (8, 0, 0, 3),
            (1, 0, 0, 0),
            (6, 31, 0, 0),
            (8, 0, 0, 2),
            (7, 0, 0, 31),
            (4, 31, 0, 0),
            (7, 0, 0, FAIL),
            (3, 31, 0, 0),
            (10, 31, 0, 0),
            (8, 31, 0, 6),
            (7, 0, 0, FAIL),
            (11, 0, 0, FAIL),
        ] {
            assert_eq!(g.intop(op, line, target), expected, "{op} {line} {level:?}");
        }
        for line in [32, FAIL] {
            for op in [1, 2, 3, 4, 5, 8, 9, 10] {
                assert_eq!(g.intop(op, line, 0), FAIL, "{op} {line} {level:?}");
            }
        }
        assert_eq!(g.intop(8, 31, 0), 6);
        assert_eq!(g.intop(8, 0, 0), 2);
    }
}

#[test]
fn guest_posts_are_taken_between_packets_and_globen_rearms() {
    for level in LEVELS {
        let mut g = Guest::new(
            level,
            &[
                (
                    0x1000,
                    &[SETVEC, INTOP, INTOP, SETIE, NOP, INTOP, INTOP, INTOP, NOP],
                ),
                (0x181c, &[GETREGS, RTE]),
            ],
            0,
        );
        g.step(0x1004, true);
        assert_eq!(g.intop(3, 3, 0), 0);
        assert_eq!(g.intop(9, 3, 0), 0);
        g.args(&[1]);
        g.step(0x1010, true);
        g.step(0x181c, false);
        assert_eq!(&g.step(0x1820, true).r[..2], &[0x1010, 0x4000_0003]);
        g.step(0x1010, true);
        g.step(0x1014, true);
        assert_eq!(g.intop(9, 3, 0), 0);
        assert_eq!(g.intop(8, 3, 0), 3);
        assert_eq!(g.intop(1, 3, 0), 0);
        g.step(0x181c, false);
        assert_eq!(&g.step(0x1820, true).r[..2], &[0x1020, 0x4000_0003]);
    }
}

impl Guest {
    fn post(&mut self, line: u8) {
        assert!(self.cpu.post_hvm_interrupt(line));
        let ArchRegState::Hexagon(h) = &mut self.ctx.arch_regs else {
            unreachable!()
        };
        assert!(h.hvm.as_mut().unwrap().post_interrupt(line));
    }

    pub(super) fn sleep(&mut self, first: bool) {
        let pc = self.ctx.pc;
        let next = if first { pc + 4 } else { pc };
        let count = self.ctx.insn_count + u64::from(first);
        assert!(matches!(self.cpu.step_insn(), Ok(Some(VcpuExit::Hlt))));
        assert_eq!(self.cpu.current_pc(), next);
        assert_eq!(self.cpu.instruction_count(), count);
        let word = if first { WAIT } else { NOP };
        let f = function_at(&[word], self.level, HexagonIsa::V68, pc);
        let result = SmirInterpreter::new().execute_block(
            &mut self.ctx,
            &mut self.mem,
            f.entry_block().unwrap(),
        );
        assert!(
            matches!(result, BlockResult::Exit(ExitReason::Halt)),
            "{result:?}"
        );
        assert_eq!(self.ctx.pc, next);
        assert_eq!(self.ctx.insn_count, count);
    }
}

#[test]
fn wait_with_ie_clear_wakes_without_claiming_even_after_restore() {
    for level in LEVELS {
        let mut g = Guest::new(
            level,
            &[(0x1000, &[INTOP, WAIT, NOP, INTOP, WAIT, INTOP])],
            0,
        );
        assert_eq!(g.intop(3, 5, 0), 0);
        assert!(!g.cpu.can_inject_interrupt());
        assert!(!g.cpu.inject_interrupt(5).unwrap());
        assert!(!g.cpu.post_hvm_interrupt(32));
        g.sleep(true);
        assert!(g.cpu.can_inject_interrupt());
        g.post(4); // pending but masked
        g.sleep(false);
        g.restore_cpu();
        g.sleep(false);
        g.post(5);
        g.restore_cpu();
        assert_eq!(g.step(0x100c, true).r[0], 5);
        assert_eq!(g.intop(8, 5, 0), 7);
        // An already pending interrupt satisfies vmwait immediately.
        assert_eq!(g.step(0x1014, true).r[0], 5);
        assert_eq!(g.intop(8, 4, 0), 5);
    }
}

#[test]
fn wait_with_ie_set_records_the_next_pc_and_wakes_once() {
    for level in LEVELS {
        let mut g = Guest::new(
            level,
            &[
                (0x1000, &[SETVEC, INTOP, SETIE, WAIT, NOP, INTOP]),
                (0x181c, &[GETREGS, RTE]),
            ],
            0,
        );
        g.step(0x1004, true);
        assert_eq!(g.intop(3, 31, 0), 0);
        g.args(&[1]);
        g.step(0x100c, true);
        g.sleep(true);
        g.sleep(false);
        assert!(!g.cpu.inject_interrupt(0).unwrap());
        assert!(!g.cpu.inject_interrupt(32).unwrap());
        assert!(g.cpu.inject_interrupt(31).unwrap());
        let ArchRegState::Hexagon(h) = &mut g.ctx.arch_regs else {
            unreachable!()
        };
        assert!(h.hvm.as_mut().unwrap().post_interrupt(31));
        g.restore_cpu();
        assert_eq!(g.step(0x181c, false).r[0], 31);
        assert!(!g.cpu.can_inject_interrupt());
        assert_eq!(&g.step(0x1820, true).r[..2], &[0x1010, 0x4000_001f]);
        g.step(0x1010, true);
        g.step(0x1014, true);
        assert_eq!(g.intop(8, 31, 0), 2);
    }
}

#[test]
fn controller_and_wait_are_privileged() {
    for level in LEVELS {
        for word in [INTOP, WAIT] {
            let mut g = Guest::enter_user(level, &[word], &[GETREGS], &[]);
            assert_eq!(g.step(0x1808, false).r[29], 0x4000);
            let record = g.step(0x180c, true).r;
            assert_eq!(&record[..3], &[0x1400, ENABLED_USER | 0x1b, 0x5000]);
        }
    }
}

#[test]
fn interrupt_arriving_during_mmio_waits_for_the_original_packet_to_commit() {
    let mut g = Guest::new(
        OptLevel::O0,
        &[
            (0x1000, &[SETVEC, INTOP, SETIE, 0x9b84_c023, NOP]),
            (0x181c, &[GETREGS]),
        ],
        0,
    );
    g.step(0x1004, true);
    assert_eq!(g.intop(3, 3, 0), 0);
    g.args(&[1, 0, 0, 0, 0xf000_0000]);
    g.step(0x100c, true);
    let read = |cpu: &mut HexagonVcpu| {
        assert!(matches!(
            cpu.step_insn(),
            Ok(Some(VcpuExit::MmioRead {
                addr: 0xf000_0000,
                size: 4
            }))
        ));
        assert_eq!(cpu.current_pc(), 0x100c);
        assert_eq!(cpu.instruction_count(), 3);
    };
    read(&mut g.cpu);
    assert!(!g.cpu.can_inject_interrupt());
    assert!(g.cpu.post_hvm_interrupt(3));
    read(&mut g.cpu);
    g.restore_cpu();
    read(&mut g.cpu);
    g.cpu.complete_io_in(&0x7654_3210u32.to_le_bytes());
    assert!(g.cpu.step_insn().unwrap().is_none());
    assert_eq!(g.cpu.instruction_count(), 4);
    assert_eq!(g.cpu.current_pc(), 0x1010);
    assert_eq!(&regs(&g.cpu).r[3..5], &[0x7654_3210, 0xf000_0004]);
    assert!(g.cpu.step_insn().unwrap().is_none());
    assert_eq!(g.cpu.current_pc(), 0x181c);
    assert_eq!(g.cpu.instruction_count(), 4);
    assert!(g.cpu.step_insn().unwrap().is_none());
    assert_eq!(&regs(&g.cpu).r[..2], &[0x1010, 0x4000_0003]);
}

#[test]
fn user_interrupt_swaps_stacks_and_returns_to_the_unissued_packet() {
    for level in LEVELS {
        let mut g = Guest::new(
            level,
            &[
                (0x1000, &[SETVEC, INTOP, NEWMAP, SETREGS, RTE]),
                (0x1400, &[NOP]),
                (0x181c, &[GETREGS, RTE]),
            ],
            0x825,
        );
        g.step(0x1004, true);
        assert_eq!(g.intop(3, 5, 0), 0);
        g.args(&[0x2000, 1]);
        g.step(0x100c, true);
        g.args(&[0x1400, ENABLED_USER, 0x5000, 0x1234]);
        g.step(0x1010, true);
        assert_eq!(g.step(0x1400, true).r[29], 0x5000);
        g.post(5);
        assert_eq!(g.step(0x181c, false).r[29], 0x4000);
        let saved = g.step(0x1820, true).r;
        assert_eq!(&saved[..4], &[0x1400, ENABLED_USER | 5, 0x5000, 0x1234]);
        assert_eq!(g.step(0x1400, true).r[29], 0x5000);
        g.step(0x1404, true);
    }
}

#[test]
fn monitor_can_restart_waiting_cpu_without_manufacturing_an_irq() {
    let mut g = Guest::new(OptLevel::O0, &[(0x1000, &[WAIT, NOP])], 0);
    g.sleep(true);
    g.cpu.wake();
    assert!(g.cpu.step_insn().unwrap().is_none());
    assert_eq!(g.cpu.current_pc(), 0x1008);
    assert_eq!(g.cpu.instruction_count(), 2);
    assert_eq!(regs(&g.cpu).r[0], 0x1800);
}

#[test]
fn ordered_io_defers_an_interrupt_between_the_write_and_read() {
    // VMSETVEC, VMINTOP, VMSETIE, then { memw(r1)=r2; r24=memw(r4) }:mem_noshuf.
    let mut guest = Guest::new(
        OptLevel::O0,
        &[
            (
                0x1000,
                &[SETVEC, INTOP, SETIE, 0xa181_4200, 0x9184_c018, NOP],
            ),
            (0x181c, &[GETREGS]),
        ],
        0,
    );
    guest.step(0x1004, true);
    assert_eq!(guest.intop(3, 3, 0), 0);
    guest.args(&[1, 0xf000_0000, 0x7654_3210, 0, 0xf000_0004]);
    guest.step(0x100c, true);
    assert!(matches!(guest.cpu.step_insn().unwrap(),
        Some(VcpuExit::MmioWrite{addr:0xf000_0000,data}) if data == 0x7654_3210u32.to_le_bytes()));
    assert!(!guest.cpu.can_inject_interrupt());
    assert!(guest.cpu.post_hvm_interrupt(3));
    guest.restore_cpu();
    assert!(matches!(
        guest.cpu.step_insn().unwrap(),
        Some(VcpuExit::MmioRead {
            addr: 0xf000_0004,
            size: 4
        })
    ));
    assert_eq!(guest.cpu.instruction_count(), 3);
    assert_eq!(guest.cpu.current_pc(), 0x100c);
    guest.cpu.complete_io_in(&0x1122_3344u32.to_le_bytes());
    assert!(guest.cpu.step_insn().unwrap().is_none());
    assert_eq!(regs(&guest.cpu).r[24], 0x1122_3344);
    assert_eq!(guest.cpu.current_pc(), 0x1014);
    assert!(guest.cpu.step_insn().unwrap().is_none());
    assert_eq!(guest.cpu.current_pc(), 0x181c);
    assert_eq!(guest.cpu.instruction_count(), 4);
    assert!(guest.cpu.step_insn().unwrap().is_none());
    assert_eq!(&regs(&guest.cpu).r[..2], &[0x1014, 0x4000_0003]);
}
