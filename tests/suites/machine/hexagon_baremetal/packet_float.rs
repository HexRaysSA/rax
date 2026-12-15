//! Architectural FP vectors independent of the two execution engines.
use super::packet_memory::{lifted, machine, regs};
use rax::config::Endianness;
use rax::smir::ir::context::ArchRegState;
use rax::smir::ir::types::{ArchReg, HexagonReg};
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason};
use rax::vm::vcpu::{CpuState, VCpu};

fn check(word: u32, inputs: [u32; 4], usr: u32, dst: u8, value: u32, status: u32) {
    let (mut cpu, _, mut before) = machine(word, 0, 0x1000, Endianness::Little);
    before.r[..4].copy_from_slice(&inputs);
    before.c[8] = usr;
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    assert!(cpu.step_insn().unwrap().is_none());
    let after = regs(&cpu);
    let case = format!("word={word:08x}, inputs={inputs:08x?}, usr={usr:08x}");
    assert_eq!(after.r[dst as usize], value, "CPU {case}");
    assert_eq!(after.usr(), status, "CPU status {case}");
    assert_eq!(after.pc(), 0x1004);
    assert_eq!(cpu.instruction_count(), 1);
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let (state, _, result) = lifted(&[word], &before, level);
        assert!(
            matches!(result, BlockResult::Exit(ExitReason::Halt)),
            "{result:?}"
        );
        let got = state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(dst)));
        let ArchRegState::Hexagon(h) = &state.arch_regs else {
            unreachable!()
        };
        assert_eq!(got, u64::from(value), "{level:?} {case}");
        assert_eq!(h.usr, status, "{level:?} status {case}");
        assert_eq!(state.insn_count, 1);
    }
}

#[test]
fn library_fused_multiply_add_rounds_subnormal_ties_to_even_without_flags() {
    // V68 PRM p. 532. R1 +=/-= sfmpy(R2,R3):lib forces nearest-even
    // and cancels exceptions. Unit = 2^-149. Half of 1, 3 and 5 units
    // rounds to 0, 2 and 2. Half of 0x00ffffff units carries into normal.
    for (word, sign) in [(0xef02_c3c1, 0), (0xef02_c3e1, 0x8000_0000)] {
        for mode in 0..4 {
            let usr = (mode << 22) | 0x03;
            for (input, rounded) in [(1, 0), (3, 2), (5, 2), (0x00ff_ffff, 0x0080_0000)] {
                check(
                    word,
                    [0, 0, 0x3f00_0000, input],
                    usr,
                    1,
                    sign | rounded,
                    usr,
                );
            }
        }
    }
}

#[test]
fn dfmpylh_accumulates_in_rxx_and_preserves_every_other_register() {
    // V68 PRM p. 529. The low unsigned word of Rss multiplies the high
    // word's 20 fraction bits with an implicit one. The doubled product
    // fits 54 bits. Only the addition into Rxx can overflow 64 bits.
    for (ss, tt, acc, result) in [
        (0u32, 0x7fff_ffffu32, 123u64, 123u64),
        (1, 0, 0, 0x0020_0000),
        (u32::MAX, 0x000f_ffff, 0, 0x003f_fffd_ffc0_0002),
        (u32::MAX, u32::MAX, u64::MAX, 0x003f_fffd_ffc0_0001),
        (
            0x8000_0000,
            0xdead_beef,
            u64::MAX - 1,
            0x001d_beee_ffff_fffe,
        ),
        (
            0x8000_0001,
            0x7ff0_0000,
            i64::MAX as u64,
            0x8010_0000_001f_ffff,
        ),
    ] {
        for x in (0..32).step_by(2) {
            // Rxx += dfmpylh(R3:2,R5:4), including both operand overlaps.
            let word = 0xea02_c460 | x as u32;
            let (mut cpu, _, mut before) = machine(word, 0, 0x1000, Endianness::Little);
            before.r = std::array::from_fn(|i| 0xa5a5_0000 | i as u32);
            before.r[2] = ss;
            before.r[5] = tt;
            before.r[x] = acc as u32;
            before.r[x + 1] = (acc >> 32) as u32;
            before.c[8] = 0x00c0_003f;
            let mut expected = before.r;
            // Aliasing changes the effective source. Compute this case in
            // wider precision before truncating to the architectural pair.
            let value = if matches!(x, 2 | 4) {
                let fraction = 0x10_0000 + (before.r[5] % 0x10_0000);
                (u128::from(acc) + 2 * u128::from(before.r[2]) * u128::from(fraction)) as u64
            } else {
                result
            };
            expected[x] = value as u32;
            expected[x + 1] = (value >> 32) as u32;
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
            let after = regs(&cpu);
            assert_eq!(after.r, expected, "CPU word={word:08x}, acc={acc:016x}");
            assert_eq!(after.usr(), before.usr());
            assert_eq!(after.pc(), 0x1004);
            for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
                let (state, _, exit) = lifted(&[word], &before, level);
                assert!(
                    matches!(exit, BlockResult::Exit(ExitReason::Halt)),
                    "{exit:?}"
                );
                let ArchRegState::Hexagon(h) = &state.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.r, expected, "{level:?} word={word:08x}, acc={acc:016x}");
                assert_eq!(h.usr, before.usr());
                assert_eq!(state.insn_count, 1);
            }
        }
    }
}

#[test]
fn directed_rounding_ties_tiny_overflow_and_invalid() {
    // PRM V68 §§2.2.3 and 4.3.4. The table order is RN, RZ, RM, RP.
    // 2^-24 is half the spacing at 1.0, and the subnormal unit is 2^-149.
    const ADD: u32 = 0xeb01_c200;
    const MPY: u32 = 0xeb41_c200;
    const CVT: u32 = 0x8b81_c000;
    const CHOP: u32 = 0x8b81_c020;
    for mode in 0..4 {
        let usr = (mode << 22) | 0x05; // preserve integer overflow and FP divide-by-zero
        let up = u32::from(mode == 3);
        let down = u32::from(mode == 2);
        for (word, a, b, result, flags) in [
            (ADD, 0x3f80_0000, 0x3380_0000, 0x3f80_0000 + up, 0x20),
            (ADD, 0xbf80_0000, 0xb380_0000, 0xbf80_0000 + down, 0x20),
            (ADD, 0x3f80_0000, 0xbf80_0000, down << 31, 0),
            (ADD, 0x8000_0000, 0x8000_0000, 0x8000_0000, 0),
            (ADD, 0x7f80_0000, 0xff80_0000, u32::MAX, 0x02),
            (ADD, 0x7f80_0011, 0x3f80_0000, u32::MAX, 0x02),
            (ADD, 0xffc0_0001, 0x3f80_0000, u32::MAX, 0),
            (MPY, 1, 0x3f00_0000, up, 0x30),
            (MPY, 0x8000_0001, 0x3f00_0000, 0x8000_0000 | down, 0x30),
            (MPY, 2, 0x3f00_0000, 1, 0),
            (
                MPY,
                0x7f7f_ffff,
                0x4000_0000,
                0x7f7f_ffff + u32::from(mode == 0 || mode == 3),
                0x28,
            ),
            (
                MPY,
                0xff7f_ffff,
                0x4000_0000,
                0xff7f_ffff + u32::from(mode == 0 || mode == 2),
                0x28,
            ),
            (CVT, 0x3fc0_0000, 0, [2, 1, 1, 2][mode as usize], 0x20),
            (
                CVT,
                0xbfc0_0000,
                0,
                [-2i32, -1, -2, -1][mode as usize] as u32,
                0x20,
            ),
            (CHOP, 0xbfc0_0000, 0, u32::MAX, 0x20),
            (CVT, 0xcf00_0000, 0, 0x8000_0000, 0),
            (CVT, 0x4f00_0000, 0, 0x7fff_ffff, 0x02),
        ] {
            check(word, [0x5555_5555, a, b, 0], usr, 0, result, usr | flags);
        }
    }
}

#[test]
fn fp_status_and_destination_commit_together() {
    use super::packet_memory::assert_alignment;
    use rax::error::MemoryAccessKind;
    use vm_memory::{Bytes, GuestAddress};

    // { r0=sfadd(r1,r2); r3=sfmpy(r5,r6) } raises inexact and invalid.
    // Substitute r3=memw(r4) at an unaligned address to abort the packet.
    for (second, fault) in [(0xeb45_c603u32, false), (0x9184_c003, true)] {
        let words = [0xeb01_4200, second];
        let (mut cpu, memory, mut before) = machine(words[0], 0, 0x1000, Endianness::Little);
        memory
            .write_slice(&second.to_le_bytes(), GuestAddress(0x1004))
            .unwrap();
        before.c[8] = (3 << 22) | 5;
        before.r[..7].copy_from_slice(&[99, 0x3f80_0000, 0x3380_0000, 77, 0x2001, 0x7f80_0000, 0]);
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        let mut expected = before.r;
        if fault {
            assert_alignment(
                cpu.step_insn().unwrap_err(),
                0x1000,
                0x2001,
                4,
                MemoryAccessKind::Read,
            );
        } else {
            assert!(cpu.step_insn().unwrap().is_none());
            expected[0] = 0x3f80_0001;
            expected[3] = u32::MAX;
        }
        let status = before.usr() | if fault { 0 } else { 0x22 };
        let pc = if fault { 0x1000 } else { 0x1008 };
        let after = regs(&cpu);
        assert_eq!(after.r, expected);
        assert_eq!(after.usr(), status);
        assert_eq!(after.pc(), pc);
        assert_eq!(cpu.instruction_count(), u64::from(!fault));
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let (state, _, exit) = lifted(&words, &before, level);
            if fault {
                assert!(
                    matches!(
                        exit,
                        BlockResult::Exit(ExitReason::AlignmentFault {
                            pc: 0x1000,
                            address: 0x2001,
                            ..
                        })
                    ),
                    "{level:?} {exit:?}"
                );
                assert_eq!(state.pc, 0x1000);
            } else {
                assert!(
                    matches!(exit, BlockResult::Exit(ExitReason::Halt)),
                    "{level:?} {exit:?}"
                );
            }
            let ArchRegState::Hexagon(h) = &state.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.r, expected, "{level:?}");
            assert_eq!(h.usr, status, "{level:?}");
            assert_eq!(state.insn_count, u64::from(!fault), "{level:?}");
        }
    }
}

#[test]
fn dead_numeric_result_keeps_implicit_usr_effects() {
    use rax::smir::ir::ops::{HexFpOp, OpKind};
    use rax::smir::ir::types::{FunctionId, VReg};
    use rax::smir::ir::{FunctionBuilder, Terminator, TrapKind};
    use rax::smir::{FlatMemory, SmirContext, SmirInterpreter};

    let usr = VReg::Arch(ArchReg::Hexagon(HexagonReg::Usr));
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        let add = OpKind::HexFp {
            dst: VReg::virt(0),
            src1: VReg::imm(0x3f80_0000),
            src2: VReg::imm(0x3380_0000),
            op: HexFpOp::SfAdd,
        };
        assert!(add.source_vregs().contains(&usr));
        assert!(add.dests().contains(&usr));
        assert!(add.has_side_effects());
        assert!(!add.is_jit_safe());
        builder.push_op(0x1000, add);
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Halt,
        });
        let mut f = builder.finish();
        assert!(!f.entry_block().unwrap().ops[0].is_jit_safe());
        rax::smir::optimize::optimize_function(&mut f, level);
        let mut state = SmirContext::new_hexagon();
        let result = SmirInterpreter::new().execute_block(
            &mut state,
            &mut FlatMemory::new(0x100),
            f.entry_block().unwrap(),
        );
        assert!(
            matches!(result, BlockResult::Exit(ExitReason::Halt)),
            "{result:?}"
        );
        assert_eq!(
            state.read_arch_reg(ArchReg::Hexagon(HexagonReg::Usr)),
            0x20,
            "{level:?}"
        );
    }
}

#[test]
fn dfmpyhh_unfixed_subnormal_retains_the_directed_residual() {
    // R5:4 += dfmpyhh(R1:0,R3:2) without a preceding dfmpyfix.
    // V68 QEMU distinguishes zero from the residual of a subnormal input.
    let word = 0xea80_c264;
    for mode in 0..4 {
        for negative in [false, true] {
            let sign = u32::from(negative) << 31;
            let unit = u32::from(if negative { mode == 2 } else { mode == 3 });
            let (mut cpu, _, mut before) = machine(word, 0, 0x1000, Endianness::Little);
            before.r[..6].copy_from_slice(&[1, sign, 0, 0x3ff0_0000, 0, 0]);
            before.c[8] = (mode << 22) | 0x01;
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
            let after = regs(&cpu);
            assert_eq!(after.r[4..6], [unit, sign]);
            assert_eq!(after.usr(), before.usr() | 0x30);
            for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
                let (state, _, exit) = lifted(&[word], &before, level);
                assert!(
                    matches!(exit, BlockResult::Exit(ExitReason::Halt)),
                    "{exit:?}"
                );
                let ArchRegState::Hexagon(h) = &state.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.r[4..6], [unit, sign], "{level:?}");
                assert_eq!(h.usr, before.usr() | 0x30, "{level:?}");
            }
        }
    }
}
