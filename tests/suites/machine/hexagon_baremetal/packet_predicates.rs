//! V68 sections 3.3.1 and 6.1.3: old predicate reads and packet auto-AND.

use rax::config::{Endianness, HexagonIsa};
use rax::isa::hexagon::HexagonVcpu;
use rax::smir::ir::memory::SmirMemory;
use rax::smir::ir::types::{ArchReg, FunctionId, HexagonReg, SourceArch};
use rax::smir::ir::{FunctionBuilder, Terminator, TrapKind};
use rax::smir::optimize::{OptLevel, optimize_function};
use rax::smir::{
    BlockResult, ExitReason, FlatMemory, HexagonLifter, LiftContext, SmirContext, SmirInterpreter,
    SmirLifter,
};
use rax::vm::vcpu::{CpuState, HexagonRegisters, VCpu};
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

fn seed() -> HexagonRegisters {
    let mut regs = HexagonRegisters::default();
    regs.set_pc(0x1000);
    regs.r[1] = 1;
    regs.r[2] = 2;
    regs.r[3] = 1;
    regs.r[4] = 0xcccccccc;
    regs.r[5] = 0x2000;
    regs
}
fn direct(words: &[u32], regs: &HexagonRegisters) -> HexagonRegisters {
    let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
    for (i, word) in words.iter().enumerate() {
        mem.write_obj(word.to_le(), GuestAddress(0x1000 + i as u64 * 4))
            .unwrap();
    }
    mem.write_obj(0x12345678u32.to_le(), GuestAddress(0x2000))
        .unwrap();
    let mut cpu = HexagonVcpu::new(0, mem, HexagonIsa::V68, Endianness::Little);
    cpu.set_state(&CpuState::hexagon(regs.clone())).unwrap();
    let packets = words
        .iter()
        .filter(|word| matches!((*word >> 14) & 3, 0 | 3))
        .count();
    for _ in 0..packets {
        assert!(cpu.step_insn().unwrap().is_none());
    }
    let CpuState::Hexagon(state) = cpu.get_state().unwrap() else {
        unreachable!()
    };
    state.regs
}
fn lifted(words: &[u32], regs: &HexagonRegisters, level: OptLevel) -> SmirContext {
    lifted_inner(words, regs, level)
}

fn lifted_inner(words: &[u32], regs: &HexagonRegisters, level: OptLevel) -> SmirContext {
    let mut lifter = HexagonLifter::default_isa();
    let mut lift = LiftContext::new(SourceArch::Hexagon);
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    for (i, word) in words.iter().enumerate() {
        let result = lifter
            .lift_insn(0x1000 + i as u64 * 4, &word.to_le_bytes(), &mut lift)
            .unwrap();
        for op in result.ops {
            builder.push_op(op.guest_pc, op.kind);
        }
    }
    builder.set_terminator(Terminator::Trap {
        kind: TrapKind::Halt,
    });
    let mut function = builder.finish();
    optimize_function(&mut function, level);
    let mut context = SmirContext::new_hexagon();
    for n in 0..32 {
        context.write_arch_reg(
            ArchReg::Hexagon(HexagonReg::R(n)),
            regs.r[n as usize] as u64,
        );
    }
    for n in 0..4 {
        context.write_arch_reg(
            ArchReg::Hexagon(HexagonReg::P(n)),
            regs.p[n as usize] as u64,
        );
    }
    let mut memory = FlatMemory::new(0x4000);
    SmirMemory::write(&mut memory, 0x2000, &0x12345678u32.to_le_bytes()).unwrap();
    let result = SmirInterpreter::new().execute_block(
        &mut context,
        &mut memory,
        function.entry_block().unwrap(),
    );
    assert!(
        matches!(result, BlockResult::Exit(ExitReason::Halt)),
        "{level:?}: {result:?}"
    );
    context
}
fn compare_all(words: &[u32], regs: &HexagonRegisters, expected_predicate: u8, expected_r4: u32) {
    let result = direct(words, regs);
    assert_eq!(result.p[0], expected_predicate);
    assert_eq!(result.r[4], expected_r4);
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let result = lifted(words, regs, level);
        assert_eq!(
            result.read_arch_reg(ArchReg::Hexagon(HexagonReg::P(0))),
            expected_predicate as u64,
            "{level:?}"
        );
        assert_eq!(
            result.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(4))),
            expected_r4 as u64,
            "{level:?}"
        );
    }
}
#[test]
fn compare_writes_auto_and_without_including_the_old_predicate() {
    for pred in 0..4u8 {
        for (a, b, c) in [(1, 2, 1), (1, 1, 2), (1, 1, 1), (1, 2, 3)] {
            for previous in [0, 0xff] {
                let mut regs = seed();
                regs.r[1] = a;
                regs.r[2] = b;
                regs.r[3] = c;
                regs.p[pred as usize] = previous;
                let words = [0xf2014200 | pred as u32, 0xf201c300 | pred as u32];
                let expected = if a == b && a == c { 0xff } else { 0 };
                assert_eq!(direct(&words, &regs).p[pred as usize], expected);
                for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
                    assert_eq!(
                        lifted(&words, &regs, level)
                            .read_arch_reg(ArchReg::Hexagon(HexagonReg::P(pred))),
                        expected as u64
                    );
                }
            }
        }
    }
}
#[test]
fn ordinary_predicate_read_observes_the_old_packet_value() {
    let mut regs = seed();
    regs.p[0] = 0xff;
    compare_all(&[0xf2014200, 0x4185c004], &regs, 0, 0x12345678);
}
#[test]
fn dotnew_read_observes_the_new_value_instead_of_the_old_value() {
    let mut regs = seed();
    regs.r[2] = 1;
    regs.p[0] = 0;
    compare_all(&[0xf2014200, 0x4385c004], &regs, 0xff, 0x12345678);
}
#[test]
fn dotnew_aggregate_cancels_an_unmapped_load_after_false_then_true_compares() {
    let mut regs = seed();
    regs.p[0] = 0xff;
    regs.r[5] = 0x5000;
    compare_all(&[0xf2014200, 0xf2014300, 0x4385c004], &regs, 0, 0xcccccccc);
}
#[test]
fn predicate_register_transfers_auto_and_full_bytes() {
    let mut regs = seed();
    regs.p[0] = 0xff;
    regs.p[1] = 0xf0;
    regs.p[2] = 0x0f;
    compare_all(&[0x6b214100, 0x6b22c200], &regs, 0, 0xcccccccc);
}
#[test]
fn predicate_aggregation_resets_between_packets() {
    compare_all(&[0xf201c200, 0xf201c100], &seed(), 0xff, 0xcccccccc);
}

#[test]
fn conditional_alu_chooses_packet_old_or_forwarded_predicate() {
    let mut regs = seed();
    regs.r[6] = 4;
    regs.r[7] = 5;
    // LLVM V68: { P0=cmp.eq(R1,R2); if (P0[.new]) R4=add(R6,R7) }.
    for old in [0, 0x01, 0xfe, 0xff] {
        regs.p[0] = old;
        for equal in [false, true] {
            regs.r[2] = if equal { regs.r[1] } else { !regs.r[1] };
            let pred = if equal { 0xff } else { 0 };
            for (second, taken) in [(0xfb06_e704, equal), (0xfb06_c704, old & 1 != 0)] {
                compare_all(
                    &[0xf201_4200, second],
                    &regs,
                    pred,
                    if taken { 9 } else { regs.r[4] },
                );
            }
        }
    }
    // A canceled writer does not conflict with R4=#1, whether before
    // or after it. P0 initially opposes the forwarded predicate.
    regs.p[0] = 0xff;
    regs.r[2] = !regs.r[1];
    compare_all(&[0xf201_4200, 0x7800_4024, 0xfb06_e704], &regs, 0, 1);
    compare_all(&[0xf201_4200, 0xfb06_6704, 0x7800_c024], &regs, 0, 1);
    regs.p[0] = 0;
    regs.r[2] = regs.r[1];
    compare_all(&[0xf201_4200, 0x7800_4024, 0xfb06_e784], &regs, 0xff, 1);
    compare_all(&[0xf201_4200, 0x7800_4024, 0xfb06_c704], &regs, 0xff, 1);

    // Without a preceding producer, an ordinary predicate consumer remains
    // supported and observes its architectural input byte.
    regs.p[0] = 0xff;
    compare_all(&[0xfb06c704], &regs, 0xff, 9);
}

// LLVM 23, hexagonv68: a compare plus a compound compare/.new jump.
// Each row records the predicate, branch sense, and compound operand form.
const COMPOUND_PACKETS: [([u32; 2], u8, bool, bool); 8] = [
    ([0x75034000, 0x1401e210], 0, true, true),
    ([0x75034000, 0x1441e210], 0, false, true),
    ([0x75034001, 0x1401f210], 1, true, true),
    ([0x75034001, 0x1441f210], 1, false, true),
    ([0xf2014200, 0x1003e010], 0, true, false),
    ([0xf2014200, 0x1043e010], 0, false, false),
    ([0xf2014201, 0x1203e010], 1, true, false),
    ([0xf2014201, 0x1243e010], 1, false, false),
];

fn compound_seed(
    pred: u8,
    register_compare: bool,
    first: bool,
    second: bool,
    old: u8,
) -> HexagonRegisters {
    let mut regs = seed();
    let (register_result, immediate_result) = if register_compare {
        (second, first)
    } else {
        (first, second)
    };
    regs.r[2] = if register_result { 1 } else { 2 };
    regs.r[3] = if immediate_result { 0 } else { 1 };
    regs.p[pred as usize] = old;
    regs
}

#[test]
fn compound_compare_jump_uses_the_aggregate_new_predicate() {
    for (words, pred, sense, register_compare) in COMPOUND_PACKETS {
        for first in [false, true] {
            for second in [false, true] {
                for old in [0, 0xff] {
                    let regs = compound_seed(pred, register_compare, first, second, old);
                    let result = direct(&words, &regs);
                    assert_eq!(
                        result.p[pred as usize],
                        if first && second { 0xff } else { 0 }
                    );
                    assert_eq!(
                        result.pc(),
                        if (first && second) == sense {
                            0x1020
                        } else {
                            0x1008
                        },
                        "{words:x?}"
                    );
                }
            }
        }
    }
}

#[test]
fn lifted_compound_jump_condition_uses_the_aggregate_at_every_opt_level() {
    for (words, pred, sense, register_compare) in COMPOUND_PACKETS {
        for first in [false, true] {
            for second in [false, true] {
                for old in [0, 0xff] {
                    let regs = compound_seed(pred, register_compare, first, second, old);
                    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
                        let mut lifter = HexagonLifter::default_isa();
                        let mut context = LiftContext::new(SourceArch::Hexagon);
                        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
                        let mut condition = None;
                        for (index, word) in words.into_iter().enumerate() {
                            let lifted = lifter
                                .lift_insn(
                                    0x1000 + index as u64 * 4,
                                    &word.to_le_bytes(),
                                    &mut context,
                                )
                                .unwrap();
                            for op in lifted.ops {
                                builder.push_op(op.guest_pc, op.kind);
                            }
                            if let rax::smir::ControlFlow::CondBranchReg { cond, .. } =
                                lifted.control_flow
                            {
                                condition = Some(cond);
                            }
                        }
                        // Preserve the frontend's branch condition through optimization.
                        builder.push_op(
                            0x1004,
                            rax::smir::ir::ops::OpKind::Mov {
                                dst: rax::smir::ir::types::VReg::Arch(ArchReg::Hexagon(
                                    HexagonReg::R(30),
                                )),
                                src: rax::smir::ir::types::SrcOperand::Reg(
                                    condition.expect("branch condition"),
                                ),
                                width: rax::smir::ir::types::OpWidth::W32,
                            },
                        );
                        builder.set_terminator(Terminator::Trap {
                            kind: TrapKind::Halt,
                        });
                        let mut function = builder.finish();
                        optimize_function(&mut function, level);
                        let mut state = SmirContext::new_hexagon();
                        for n in 0..32 {
                            state.write_arch_reg(
                                ArchReg::Hexagon(HexagonReg::R(n)),
                                regs.r[n as usize] as u64,
                            );
                        }
                        for n in 0..4 {
                            state.write_arch_reg(
                                ArchReg::Hexagon(HexagonReg::P(n)),
                                regs.p[n as usize] as u64,
                            );
                        }
                        let result = SmirInterpreter::new().execute_block(
                            &mut state,
                            &mut FlatMemory::new(0),
                            function.entry_block().unwrap(),
                        );
                        assert!(matches!(result, BlockResult::Exit(ExitReason::Halt)));
                        assert_eq!(
                            state.read_arch_reg(ArchReg::Hexagon(HexagonReg::P(pred))),
                            if first && second { 0xff } else { 0 }
                        );
                        assert_eq!(
                            state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(30))),
                            u64::from((first && second) == sense),
                            "{words:x?} {level:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn mux_observes_entry_lsb_while_the_same_packet_clears_the_predicate() {
    // PRM §3.3.1. P0 = and(P0,!P0) always clears P0. The independent
    // mux still looks at the old low bit, including non-canonical bytes.
    for old in [0, 1, 0x7e, 0x81, 0xfe, 0xff] {
        let mut regs = seed();
        regs.r[22] = 0x7654_3210;
        regs.p[0] = old;
        let expected = if old & 1 == 0 { regs.r[22] } else { 0 };
        for words in [[0x6b60_4000, 0x7396_c004], [0x7396_4004, 0x6b60_c000]] {
            compare_all(&words, &regs, 0, expected);
        }
    }
}

#[test]
fn guarded_subtract_before_a_duplex_compare_and_return_uses_the_same_new_predicate() {
    // Linux v6.12 strcspn, from LLVM v68. The first instruction and
    // duplex return consume the same comparison, even though its producer
    // is encoded between them. The real input that found this was '#'.
    for old in [0, 1, 0x7e, 0xff] {
        for byte in [0, 0x23] {
            let mut r = seed();
            r.r[0] = 0xc03c_8a8f;
            r.r[6] = 0xc03c_8a97;
            r.r[5] = byte;
            r.r[31] = 0x1014;
            r.p[0] = old;
            let mut expected = r.clone();
            expected.p[0] = if byte == 0 { 0xff } else { 0 };
            if byte == 0 {
                expected.r[0] = 8;
            }
            super::packet_jumps::verify(
                &[0xfb20_6600, 0x5950_3fc6],
                &r,
                &expected,
                if byte == 0 { 0x1014 } else { 0x1008 },
            );
        }
    }
}

#[test]
fn new_load_considers_both_orders_of_the_compares_in_higher_slots() {
    let mut r = seed();
    // if (p0.new) r4=memw(r5), with P0 the AND of two comparisons.
    for old in [0, 0xff] {
        for a in [false, true] {
            for b in [false, true] {
                r.p[0] = old;
                r.r[2] = if a { 1 } else { 2 };
                r.r[3] = if b { 1 } else { 3 };
                r.r[5] = if a && b { 0x2000 } else { 0x5001 };
                for words in [
                    [0xf201_4200, 0xf201_4300, 0x4385_c004],
                    [0xf201_4300, 0xf201_4200, 0x4385_c004],
                ] {
                    compare_all(
                        &words,
                        &r,
                        if a && b { 0xff } else { 0 },
                        if a && b { 0x1234_5678 } else { r.r[4] },
                    );
                }
            }
        }
    }
}

#[test]
fn late_extender_and_complementary_guards_use_one_complete_packet_view() {
    for old in [0, 0xff] {
        for same in [false, true] {
            let mut r = seed();
            r.p[0] = old;
            r.r[1] = if same { 0x1234_5678 } else { 0x38 };
            r.r[2] = 0x1234_5678;
            r.r[6] = 10;
            r.r[7] = 20;
            let pred = if same { 0xff } else { 0 };
            // if (p0.new) add before p0=cmp.eq(r1,##0x12345678).
            compare_all(
                &[0xfb06_6704, 0x0123_5159, 0x7501_c700],
                &r,
                pred,
                if same { 30 } else { r.r[4] },
            );
            // Complementary guards write one destination, with their
            // common comparison last. Only one of the writers can issue.
            compare_all(
                &[0xfb06_6784, 0x7406_6024, 0xf201_c200],
                &r,
                pred,
                if same { 11 } else { 30 },
            );
        }
    }
}

#[test]
fn compound_jump_considers_a_later_auto_and_input() {
    for first in [false, true] {
        for second in [false, true] {
            let mut r = seed();
            r.r[1] = 1;
            r.r[2] = if first { 1 } else { 2 };
            r.r[3] = u32::from(!second);
            let mut expected = r.clone();
            expected.p[0] = if first && second { 0xff } else { 0 };
            // J4 p0=cmp.eq(r1,r2); if(p0.new) jump:t +0x10,
            // followed by p0=cmp.eq(r3,#0).
            super::packet_jumps::verify(
                &[0x1401_6208, 0x7503_c000],
                &r,
                &expected,
                if first && second { 0x1010 } else { 0x1008 },
            );
        }
    }
}
