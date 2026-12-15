//! V68 §§8.2 and 10.6 and the endloopN and loopN pseudocode.
//! Fixed instruction bytes assembled with LLVM 22 for V68.

use super::packet_jumps::verify;
use super::packet_memory::{lifted, machine, regs};
use rax::config::Endianness;
use rax::smir::ir::types::{ArchReg, HexagonReg};
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason};
use rax::vm::vcpu::{CpuState, HexagonRegisters, VCpu};
use vm_memory::{Bytes, GuestAddress};

fn seed(lc0: u32, lc1: u32, lpcfg: u32) -> HexagonRegisters {
    let mut before = HexagonRegisters::default();
    before.set_pc(0x1000);
    before.c[0..4].copy_from_slice(&[0x820, lc0, 0x444, lc1]);
    before.c[8] = 0xc0_0021 | (lpcfg << 8);
    before.r[1] = 0xffff_ffff;
    before.r[2] = 0x1234;
    before.r[5] = u32::MAX;
    before.p = [2, 5, 0xaa, 0x80];
    before
}

#[test]
fn setup_resets_only_the_selected_loop_and_pipeline_state() {
    for (word, id, count, pipeline) in [
        (0x6900_c00b, 0, 3, None),
        (0x6005_c008, 0, u32::MAX, None),
        (0x6920_c00a, 1, 2, None),
        (0x6025_c008, 1, u32::MAX, None),
        (0x69a0_c029, 0, 5, Some(1)),
        (0x60c5_c008, 0, u32::MAX, Some(2)),
        (0x69e0_c02b, 0, 7, Some(3)),
    ] {
        let before = seed(8, 9, 3);
        let mut expected = before.clone();
        expected.c[id * 2] = 0x1004;
        expected.c[id * 2 + 1] = count;
        if id == 0 {
            expected.c[8] = (before.c[8] & !0x300) | (pipeline.unwrap_or(0) << 8);
            if pipeline.is_some() {
                expected.p[3] = 0;
            }
        }
        let (mut cpu, _, _) = machine(word, 0, 0x1000, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        assert!(cpu.step_insn().unwrap().is_none());
        let after = regs(&cpu);
        assert_eq!(&after.c[..4], &expected.c[..4], "{word:08x}");
        assert_eq!(after.c[8], expected.c[8], "{word:08x}");
        assert_eq!(after.p, expected.p);
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let (after, _, result) = lifted(&[word], &before, level);
            assert!(matches!(result, BlockResult::Exit(ExitReason::Halt)));
            let read = |reg| after.read_arch_reg(ArchReg::Hexagon(reg)) as u32;
            assert_eq!(read(HexagonReg::Usr), expected.c[8]);
            assert_eq!(read(HexagonReg::P(3)), u32::from(expected.p[3]));
            assert_eq!(
                [
                    read(HexagonReg::Sa0),
                    read(HexagonReg::Lc0),
                    read(HexagonReg::Sa1),
                    read(HexagonReg::Lc1)
                ],
                expected.c[..4]
            );
        }
    }
}

#[test]
fn endloop_duplex_uses_unsigned_counts_loop_zero_priority_and_exact_lpcfg_drain() {
    for (words, inner, outer) in [
        (&[0x7f00_8000, 0x3111_3122][..], true, false),
        (&[0x7f00_4000, 0x7f00_8000, 0x3111_3122][..], false, true),
        (&[0x7f00_8000, 0x7f00_8000, 0x3111_3122][..], true, true),
    ] {
        for lc0 in [0, 1, 2, 0x8000_0000, u32::MAX] {
            for lc1 in [0, 1, 2, u32::MAX] {
                for cfg in 0..=3 {
                    let before = seed(lc0, lc1, cfg);
                    let mut expected = before.clone();
                    expected.r[1] = 0;
                    expected.r[2] = 0x1235;
                    if inner && cfg != 0 {
                        if cfg == 1 {
                            expected.p[3] = 0xff;
                        }
                        expected.c[8] -= 0x100;
                    }
                    let pc = if inner && lc0 > 1 {
                        expected.c[1] -= 1;
                        0x820
                    } else if outer && lc1 > 1 {
                        expected.c[3] -= 1;
                        0x444
                    } else {
                        0x1000 + words.len() as u64 * 4
                    };
                    verify(words, &before, &expected, pc);
                }
            }
        }
    }
}

#[test]
fn endloop_consumers_see_entry_predicate_count_and_status_even_on_the_last_iteration() {
    for count in [0, 1, 2] {
        let before = seed(count, 4, 1);
        for (words, dst, value) in [
            ([0x7e60_80a8, 0x7f00_c000], 8, 0),           // if (p3) r8=#5
            ([0x6a01_8009, 0x7f00_c000], 9, count),       // r9=lc0
            ([0x6a08_8008, 0x7f00_c000], 8, before.c[8]), // r8=usr
            ([0x0123_9159, 0x7800_c708], 8, 0x1234_5678), // extender marked endloop0
        ] {
            let mut expected = before.clone();
            expected.r[dst] = value;
            expected.c[8] -= 0x100;
            expected.p[3] = 0xff;
            let pc = if count > 1 {
                expected.c[1] -= 1;
                0x820
            } else {
                0x1008
            };
            verify(&words, &before, &expected, pc);
        }
    }
}

#[test]
fn fault_in_final_word_does_not_consume_loop_or_pipeline_state() {
    let words = [0x7f00_8000u32, 0x7f00_8000, 0x9181_c008];
    let (mut cpu, mem, _) = machine(words[0], 0, 0x1000, Endianness::Little);
    for (i, w) in words.iter().enumerate() {
        mem.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
            .unwrap();
    }
    let mut before = seed(2, 3, 1);
    before.r[1] = 0x2001;
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    assert!(matches!(
        cpu.step_insn(),
        Err(rax::error::Error::AlignmentFault { pc: 0x1000, .. })
    ));
    let out = regs(&cpu);
    assert_eq!(out.c, before.c);
    assert_eq!(out.p, before.p);
    assert_eq!(cpu.instruction_count(), 0);
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let (state, _, result) = lifted(&words, &before, level);
        assert!(matches!(
            result,
            BlockResult::Exit(ExitReason::AlignmentFault { pc: 0x1000, .. })
        ));
        let read = |reg| state.read_arch_reg(ArchReg::Hexagon(reg)) as u32;
        assert_eq!(read(HexagonReg::Usr), before.c[8]);
        assert_eq!(read(HexagonReg::Lc0), 2);
        assert_eq!(read(HexagonReg::Lc1), 3);
        assert_eq!(read(HexagonReg::P(3)), 0x80);
        assert_eq!(state.insn_count, 0);
    }
}

#[test]
fn loop_restrictions_reject_conflicts_and_allow_the_other_loops_control_registers() {
    // PRM §8.2.5. A control write may also precede the endloop1 marker.
    for words in [
        &[0x7f00_8000, 0x6224_c001u32][..],
        &[0x7f00_8000, 0x6224_c000],
        &[0x6224_4003, 0x7f00_8000, 0x7f00_c000],
        &[0x7f00_4000, 0x7f00_8000, 0x6224_c002],
        &[0x7f00_8000, 0x5c00_c008],
        &[0x5c00_4008, 0x7f00_8000, 0x7f00_c000],
        &[0x7f00_4000, 0x7f00_4000, 0x7f00_8000, 0x7f00_c000],
        // Three scalar words plus two duplex slots exceed the issue width.
        &[0x7f00_4000, 0x7f00_4000, 0x7f00_4000, 0x3111_3122],
    ] {
        let (mut cpu, mem, _) = machine(words[0], 0, 0x1000, Endianness::Little);
        for (i, w) in words.iter().enumerate() {
            mem.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
                .unwrap();
        }
        let before = seed(2, 3, 0);
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        assert!(cpu.step_insn().is_err(), "{words:08x?}");
        assert_eq!(cpu.instruction_count(), 0);
        assert_eq!(regs(&cpu).c, before.c);
        let options = rax::oracle::OracleOptions {
            isa: rax::oracle::OracleIsa::Hexagon,
            pc: 0x1000,
            ..Default::default()
        };
        let code: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let reply = rax::oracle::decode_to_json(&code, &options).unwrap();
        assert!(reply["smir"]["error"].is_string(), "{words:08x?}");
        assert!(reply["smir"].get("ops").is_none());
    }
    let mut before = seed(2, 3, 0);
    before.r[4] = 0x1234;
    let mut expected = before.clone();
    expected.c[3] = 0x1234;
    expected.c[1] = 1;
    verify(&[0x7f00_8000, 0x6224_c003], &before, &expected, 0x820);
    let mut expected = before.clone();
    expected.c[1] = 0x1234;
    expected.c[3] = 2;
    verify(
        &[0x6224_4001, 0x7f00_8000, 0x7f00_c000],
        &before,
        &expected,
        0x444,
    );
}
