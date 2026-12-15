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
