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
