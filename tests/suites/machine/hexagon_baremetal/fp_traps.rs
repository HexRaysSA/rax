//! V68 PRM §4.3.4 and Table 8-15. An enabled floating-point exception
//! is delivered at the next packet PC after all current effects retire.
use super::packet_memory::{lifted, machine, regs};
use rax::config::Endianness;
use rax::smir::ir::context::ArchRegState;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason};
use rax::vm::vcpu::{CpuState, VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress};

const ADD: u32 = 0xeb01_c200; // R0=sfadd(R1,R2)
const MPY: u32 = 0xeb41_c200; // R0=sfmpy(R1,R2)
const RECIP: u32 = 0xebe1_c280; // R0,P0=sfrecipa(R1,R2)
const NOP: u32 = 0x7f00_c000;
const LEVELS: [OptLevel; 3] = [OptLevel::O0, OptLevel::O1, OptLevel::O2];

fn verify(word: u32, a: u32, b: u32, usr: u32, flags: u32, trap: bool) {
    let (mut cpu, _, mut before) = machine(word, a, 0x1000, Endianness::Little);
    before.r[2] = b;
    before.c[8] = usr;
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    let exit = cpu.step_insn().unwrap();
    let case = format!("word={word:08x}, a={a:08x}, b={b:08x}, usr={usr:08x}");
    assert!(
        matches!(
            (trap, &exit),
            (true, Some(VcpuExit::Exception(0xbf))) | (false, None)
        ),
        "{case} {exit:?}"
    );
    let after = regs(&cpu);
    assert_eq!(after.pc(), 0x1004, "{case}");
    assert_eq!(after.usr(), usr | flags, "{case}");
    assert_eq!(cpu.instruction_count(), 1);
    for level in LEVELS {
        let (state, _, result) = lifted(&[word], &before, level);
        assert!(
            matches!(
                (trap, &result),
                (
                    true,
                    BlockResult::Exit(ExitReason::Interrupt { vector: 0xbf })
                ) | (false, BlockResult::Exit(ExitReason::Halt))
            ),
            "{level:?} {case} {result:?}"
        );
        let ArchRegState::Hexagon(h) = &state.arch_regs else {
            unreachable!()
        };
        assert_eq!(state.insn_count, 1);
        assert_eq!(state.pc, 0x1004);
        assert_eq!(h.usr, usr | flags, "{level:?} {case}");
        assert_eq!(h.r, after.r, "{level:?} {case}");
        assert_eq!(h.p, after.p, "{level:?} {case}");
    }
}

#[test]
fn trap_enables_match_each_new_sticky_independently() {
    for (word, a, b, flags) in [
        (ADD, 0x7f80_0000, 0xff80_0000, 0x02),
        (RECIP, 0x3f80_0000, 0, 0x04),
        (MPY, 0x7f7f_ffff, 0x4000_0000, 0x28),
        (MPY, 1, 0x3f00_0000, 0x30),
        (ADD, 0x3f80_0000, 0x3380_0000, 0x20),
    ] {
        for enables in 0..32 {
            verify(
                word,
                a,
                b,
                (enables << 25) | 1,
                flags,
                (enables << 1) & flags != 0,
            );
        }
    }
}

#[test]
fn existing_sticky_is_enough_only_in_fp_packets() {
    for index in 1..=5 {
        let usr = (1 << index) | (1 << (index + 24));
        for (word, fp) in [
            (ADD, true),
            (0x85e1_c501, true), // P1=sfclass(R1,#5)
            (0xef02_c3c1, true), // R1+=sfmpy(R2,R3):lib cancels new flags
            (NOP, false),
            (0x7800_c024, false), // R4=#1
        ] {
            verify(word, 0, 0, usr, 0, fp);
        }
    }
}

#[test]
fn trap_retires_memory_once_and_stops_before_the_next_packet() {
    // { R0=sfadd(R1,R2); memw(R4)=R3 } followed by { R4=#1 }.
    use rax::smir::ir::memory::SmirMemory;
    let words = [0xeb01_4200, 0xa184_c300, 0x7800_c024];
    let (mut cpu, memory, mut before) = machine(words[0], 0x3f80_0000, 0x1000, Endianness::Little);
    for i in 1..words.len() {
        memory
            .write_slice(&words[i].to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
            .unwrap();
    }
    before.r[2] = 0x3380_0000;
    before.r[4] = 0x2000;
    before.c[8] = 0x20c0_0000;
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    assert!(matches!(cpu.run().unwrap(), VcpuExit::Exception(0xbf)));
    let out = regs(&cpu);
    assert_eq!(out.pc(), 0x1008);
    assert_eq!(out.r[0], 0x3f80_0001);
    assert_eq!(out.r[4], 0x2000);
    assert_eq!(out.usr(), 0x20c0_0020);
    assert_eq!(cpu.instruction_count(), 1);
    let mut bytes = [0; 4];
    memory.read_slice(&mut bytes, GuestAddress(0x2000)).unwrap();
    assert_eq!(u32::from_le_bytes(bytes), before.r[3]);
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(regs(&cpu).r[4], 1);
    assert_eq!(cpu.instruction_count(), 2);
    for level in LEVELS {
        let (state, mut mem, result) = lifted(&words, &before, level);
        assert!(
            matches!(
                result,
                BlockResult::Exit(ExitReason::Interrupt { vector: 0xbf })
            ),
            "{level:?} {result:?}"
        );
        let ArchRegState::Hexagon(h) = &state.arch_regs else {
            unreachable!()
        };
        assert_eq!(state.insn_count, 1);
        assert_eq!(state.pc, 0x1008);
        assert_eq!(h.r, out.r);
        assert_eq!(h.usr, out.usr());
        let mut stored = [0; 4];
        mem.read(0x2000, &mut stored).unwrap();
        assert_eq!(stored, bytes);
    }
}

#[test]
fn post_commit_trap_pc_follows_packet_control_flow() {
    // LLVM V68 encodes the call first, and the other transfers last.
    for (words, predicate, next, call) in [
        ([0xeb01_4200, 0x5800_c008], 0, 0x1010, false),
        ([0xeb01_4200, 0x5c00_c008], 0, 0x1008, false),
        ([0xeb01_4200, 0x5c00_c008], 0xff, 0x1010, false),
        ([0x5a00_4008, ADD], 0, 0x1010, true),
    ] {
        let (_, _, mut before) = machine(words[0], 0x3f80_0000, 0x1000, Endianness::Little);
        before.r[2] = 0x3380_0000;
        before.r[31] = 0x4321;
        before.p[0] = predicate;
        before.c[8] = 0x2000_0000;
        let mut expected = before.clone();
        expected.c[8] |= 0x20;
        expected.r[0] = 0x3f80_0000;
        if call {
            expected.r[31] = 0x1008;
        }
        super::packet_jumps::verify_transfer(&words, &before, &expected, next, Some(0xbf));
    }
}

#[test]
fn precise_packet_fault_wins_over_enabled_fp_trap() {
    let words = [0xeb01_4200, 0x9184_c003u32];
    let (mut cpu, memory, mut before) = machine(words[0], 0x3f80_0000, 0x1000, Endianness::Little);
    memory
        .write_slice(&words[1].to_le_bytes(), GuestAddress(0x1004))
        .unwrap();
    before.r[2] = 0x3380_0000;
    before.r[4] = 0x2001;
    before.c[8] = 0x2000_0000;
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    super::packet_memory::assert_alignment(
        cpu.step_insn().unwrap_err(),
        0x1000,
        0x2001,
        4,
        rax::error::MemoryAccessKind::Read,
    );
    assert_eq!(cpu.instruction_count(), 0);
    assert_eq!(regs(&cpu).r, before.r);
    assert_eq!(regs(&cpu).usr(), before.usr());
    for level in LEVELS {
        let (state, _, exit) = lifted(&words, &before, level);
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
        let ArchRegState::Hexagon(h) = &state.arch_regs else {
            unreachable!()
        };
        assert_eq!(state.insn_count, 0);
        assert_eq!(state.pc, 0x1000);
        assert_eq!(h.r, before.r);
        assert_eq!(h.usr, before.usr());
    }
}
