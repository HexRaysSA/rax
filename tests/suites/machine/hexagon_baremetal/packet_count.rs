//! V69 §§2.2.3 and 2.2.12. All expectations below concern C19:18.
//! The emulator's instruction budget also charges packets that raise
//! a post-commit exception, unlike the architectural packet count.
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
const PCUME: u32 = 1 << 10;
const PCGME: u32 = 1 << 11;
const PCMME: u32 = 1 << 12;
const NOP: u32 = 0x7f00_c000;
const READ: u32 = 0x6812_c008; // r9:8 = c19:18
const WRITE_LO: u32 = 0x6223_c012; // c18 = r3
const WRITE_HI: u32 = 0x6223_c013;
const WRITE_PAIR: u32 = 0x6322_c012; // c19:18 = r3:2
const USR: u32 = 0x6224_c008;
const START: u64 = 0x1234_5678_ffff_ffff;

fn pair(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}
fn count(r: &HexagonRegisters) -> u64 {
    pair(r.c[18], r.c[19])
}

fn run(
    isa: HexagonIsa,
    words: &[u32],
    entry: u64,
    usr: u32,
    grant: Option<bool>,
    expected: u64,
) -> HexagonRegisters {
    let (_, ram, mut before) = machine(words[0], 0x2000, 0x1000, Endianness::Little);
    ram.write_slice(
        &words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>(),
        GuestAddress(0x1000),
    )
    .unwrap();
    before.c[18] = entry as u32;
    before.c[19] = (entry >> 32) as u32;
    before.c[8] = usr;
    before.r[3] = u32::MAX;
    before.r[4] = usr ^ PCUME;
    let mut cpu = HexagonVcpu::new(0, ram, isa, Endianness::Little);
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    cpu.set_user_packet_count_access(grant).unwrap();
    let packets = words
        .iter()
        .filter(|w| matches!(**w >> 14 & 3, 0 | 3))
        .count() as u64;
    for _ in 0..packets {
        assert!(cpu.step_insn().unwrap().is_none(), "{isa:?} {words:x?}");
    }
    let retired = regs(&cpu);
    assert_eq!(cpu.instruction_count(), packets);
    assert_eq!(
        count(&retired),
        expected,
        "{isa:?} {words:x?} usr={usr:x} {grant:?}"
    );
    for level in LEVELS {
        let f = function_at(words, level, isa, 0x1000);
        let mut ctx = context(&before);
        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
            unreachable!()
        };
        h.user_packet_count_access = grant;
        let result = SmirInterpreter::new().execute_block(
            &mut ctx,
            &mut FlatMemory::new(0x4000),
            f.entry_block().unwrap(),
        );
        assert!(
            matches!(result, BlockResult::Exit(ExitReason::Halt)),
            "{level:?} {result:?}"
        );
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(ctx.insn_count, packets);
        assert_eq!(h.packet_count, expected, "{isa:?} {words:x?} {level:?}");
        assert_eq!(h.r, retired.r, "{isa:?} {words:x?} {level:?}");
        assert_eq!(h.usr, retired.c[8]);
    }
    retired
}

#[test]
fn profile_gates_all_six_forms_and_legacy_commit_leaves_opaque_state_alone() {
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        let modern = !matches!(isa, V4 | V5 | V55 | V60);
        for word in [
            0x6a12_c006,
            0x6a13_c007,
            READ,
            WRITE_LO,
            WRITE_HI,
            WRITE_PAIR,
        ] {
            assert_eq!(
                !matches!(decode(word, None, isa).insn, DecodedInsn::Unknown(_)),
                modern,
                "{isa:?} {word:x}"
            );
        }
        run(isa, &[NOP], START, PCUME, None, START + u64::from(modern));
        if modern {
            let r = run(
                isa,
                &[READ, NOP, 0x6a12_c006, 0x6a13_c007],
                START,
                PCUME,
                None,
                START + 4,
            );
            assert_eq!(pair(r.r[8], r.r[9]), START);
            assert_eq!(pair(r.r[6], r.r[7]), START + 2);
        }
    }
}

#[test]
fn wrapping_count_and_each_half_write_use_packet_entry_inputs() {
    for enable in [0, PCUME, PCGME, PCMME, PCUME | PCGME | PCMME] {
        let on = enable & PCUME != 0;
        let advanced = if on { 0x1234_5679_0000_0000 } else { START };
        run(
            V68,
            &[NOP],
            u64::MAX,
            enable,
            None,
            if on { 0 } else { u64::MAX },
        );
        // R3 equals the original low word, even if the increment carries.
        run(
            V68,
            &[WRITE_LO],
            START,
            enable,
            None,
            advanced | 0xffff_ffff,
        );
        run(
            V68,
            &[WRITE_HI],
            START,
            enable,
            None,
            advanced | 0xffff_ffff_0000_0000,
        );
        run(
            V68,
            &[WRITE_PAIR],
            START,
            enable,
            None,
            0xffff_ffff_1122_3344,
        );
        // R3 is also overwritten in the same packet.
        let r = run(
            V68,
            &[WRITE_LO & !0x8000, 0x7800_c003],
            START,
            enable,
            None,
            advanced | 0xffff_ffff,
        );
        assert_eq!(r.r[3], 0);
        let r = run(V68, &[USR, READ], START, enable, None, START + 1);
        assert_eq!(pair(r.r[8], r.r[9]), advanced);
    }
}

#[test]
fn access_control_affects_visibility_and_writes_independently_of_counting() {
    for grant in [Some(false), Some(true), None] {
        let allowed = grant != Some(false);
        let value = if allowed {
            0xffff_ffff_1122_3344
        } else {
            START + 1
        };
        let r = run(
            V69,
            &[WRITE_PAIR, READ, 0x6a12_c006, 0x6a13_c007],
            START,
            PCUME,
            grant,
            value + 3,
        );
        assert_eq!(pair(r.r[8], r.r[9]), if allowed { value } else { 0 });
        assert_eq!(pair(r.r[6], r.r[7]), if allowed { value + 1 } else { 0 });
    }
}

#[test]
fn precise_fault_cancels_the_write_and_postcommit_exception_suppresses_only_the_increment() {
    for (committed, last) in [(false, 0x9181_c002u32), (true, 0xeb02_c306)] {
        let first = WRITE_LO & !0x8000;
        let (mut cpu, ram, mut before) = machine(first, 0x2001, 0x1000, Endianness::Little);
        before.c[8] = PCUME | (1 << 29) | (1 << 5);
        before.c[18] = u32::MAX;
        before.c[19] = 7;
        ram.write_slice(&last.to_le_bytes(), GuestAddress(0x1004))
            .unwrap();
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        let result = cpu.step_insn();
        assert!(
            matches!(
                (committed, &result),
                (false, Err(rax::error::Error::AlignmentFault { .. }))
                    | (true, Ok(Some(VcpuExit::Exception(0xbf))))
            ),
            "{result:?}"
        );
        let expected = if committed {
            0x7_5566_7788
        } else {
            0x7_ffff_ffff
        };
        assert_eq!(count(&regs(&cpu)), expected);
        assert_eq!(cpu.instruction_count(), u64::from(committed));
        for level in LEVELS {
            let f = function_at(&[first, last], level, V68, 0x1000);
            let mut ctx = context(&before);
            let result = SmirInterpreter::new().execute_block(
                &mut ctx,
                &mut FlatMemory::new(0x4000),
                f.entry_block().unwrap(),
            );
            assert!(
                matches!(
                    (committed, &result),
                    (false, BlockResult::Exit(ExitReason::AlignmentFault { .. }))
                        | (
                            true,
                            BlockResult::Exit(ExitReason::Interrupt { vector: 0xbf })
                        )
                ),
                "{level:?} {result:?}"
            );
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.packet_count, expected);
            assert_eq!(ctx.insn_count, u64::from(committed));
        }
    }
}

#[test]
fn suspended_writes_recover_original_halves_and_increment_exactly_once() {
    for hvm in [false, true] {
        for input in [true, false] {
            for grant in [None, Some(true), Some(false)] {
                for write in [WRITE_LO, WRITE_HI, WRITE_PAIR] {
                    let first = write & !0x8000;
                    let last = if input { 0x9181_c002u32 } else { 0xa181_c200 };
                    let (_, ram, mut before) =
                        machine(first, 0xf000_0000, 0x1000, Endianness::Little);
                    let new_cpu = || {
                        if hvm {
                            HexagonVcpu::new_hvm(0, ram.clone(), V68, Endianness::Little)
                        } else {
                            HexagonVcpu::new(0, ram.clone(), V68, Endianness::Little)
                        }
                    };
                    let mut cpu = new_cpu();
                    before.c[8] = PCUME | PCGME;
                    before.c[18] = u32::MAX;
                    before.c[19] = 7;
                    ram.write_slice(&last.to_le_bytes(), GuestAddress(0x1004))
                        .unwrap();
                    ram.write_slice(&READ.to_le_bytes(), GuestAddress(0x1008))
                        .unwrap();
                    cpu.set_state(&CpuState::hexagon(before)).unwrap();
                    cpu.set_user_packet_count_access(grant).unwrap();
                    let exit = cpu.step_insn().unwrap();
                    assert!(
                        matches!(
                            (input, &exit),
                            (
                                true,
                                Some(VcpuExit::MmioRead {
                                    addr: 0xf000_0000,
                                    size: 4
                                })
                            ) | (
                                false,
                                Some(VcpuExit::MmioWrite {
                                    addr: 0xf000_0000,
                                    ..
                                })
                            )
                        ),
                        "{exit:?}"
                    );
                    assert!(cpu.set_user_packet_count_access(None).is_err());
                    assert_eq!(cpu.instruction_count(), 0);
                    assert_eq!(count(&regs(&cpu)), 0x7_ffff_ffff);
                    let state = cpu.get_state().unwrap();
                    let saved = cpu.capture_backend_context().unwrap().unwrap();
                    assert_eq!(
                        &saved.data[..8],
                        if hvm { b"RAXHM008" } else { b"RAXHX009" }
                    );
                    assert_eq!(
                        saved.data[8],
                        match grant {
                            None => 2,
                            Some(false) => 6,
                            Some(true) => 10,
                        }
                    );
                    assert_eq!(saved.data[9], 0xff);
                    let mut next = new_cpu();
                    ram.write_slice(&NOP.to_le_bytes(), GuestAddress(0x1000))
                        .unwrap();
                    for mutation in 0..7 {
                        let mut bad = saved.clone();
                        match mutation {
                            0 => bad.data[8] |= 0x80,
                            1 => bad.data[8] |= 1,
                            2 => bad.data[8] &= !2,
                            3 => bad.data[8] |= 12,
                            4 => bad.data[9] = 32,
                            5 => {
                                let i = bad
                                    .data
                                    .windows(8)
                                    .position(|w| w == 0x7_ffff_ffffu64.to_le_bytes())
                                    .unwrap();
                                bad.data[i] ^= 1;
                            }
                            _ => {
                                let i = bad
                                    .data
                                    .windows(4)
                                    .position(|w| w == first.to_le_bytes())
                                    .unwrap();
                                bad.data[i..i + 4].copy_from_slice(&(NOP & !0x8000).to_le_bytes());
                            }
                        }
                        assert!(
                            next.restore_checkpoint_context(
                                &state,
                                &EmulatorState::default(),
                                Some(&bad)
                            )
                            .is_err(),
                            "mutation {mutation}"
                        );
                        assert_eq!(next.instruction_count(), 0);
                        assert_eq!(next.current_pc(), 0);
                    }
                    next.restore_checkpoint_context(
                        &state,
                        &EmulatorState::default(),
                        Some(&saved),
                    )
                    .unwrap();
                    if input {
                        assert!(matches!(
                            next.step_insn(),
                            Ok(Some(VcpuExit::MmioRead {
                                addr: 0xf000_0000,
                                size: 4
                            }))
                        ));
                        next.complete_io_in(&0x7654_3210u32.to_le_bytes());
                    }
                    assert_eq!(next.instruction_count(), 0);
                    assert!(next.step_insn().unwrap().is_none());
                    let allowed = hvm || grant != Some(false);
                    let expected = match (allowed, write) {
                        (false, _) => 0x8_0000_0000,
                        (true, WRITE_LO) => 0x8_5566_7788,
                        (true, WRITE_HI) => 0x5566_7788_0000_0000,
                        (true, WRITE_PAIR) => 0x5566_7788_1122_3344,
                        _ => unreachable!(),
                    };
                    assert_eq!(next.instruction_count(), 1);
                    assert_eq!(count(&regs(&next)), expected);
                    let idle = next.capture_backend_context().unwrap().unwrap();
                    let mut third = new_cpu();
                    third
                        .restore_checkpoint_context(
                            &next.get_state().unwrap(),
                            &EmulatorState::default(),
                            Some(&idle),
                        )
                        .unwrap();
                    assert!(third.step_insn().unwrap().is_none());
                    let r = regs(&third);
                    assert_eq!(pair(r.r[8], r.r[9]), if allowed { expected } else { 0 });
                    assert_eq!(count(&r), expected + 1);
                }
            }
        }
    }
}

#[test]
fn invalid_slot_combinations_are_rejected_before_io() {
    use rax::smir::ir::types::SourceArch;
    use rax::smir::{HexagonLifter, LiftContext, SmirLifter};
    for words in [
        [NOP & !0x8000, WRITE_LO],
        [WRITE_LO & !0x8000, WRITE_HI],
        [WRITE_LO & !0x8000, READ],
        [READ & !0x8000, USR],
        [0x9181_4002, WRITE_LO],
    ] {
        let (mut cpu, ram, before) = machine(words[0], 0xf000_0000, 0x1000, Endianness::Little);
        ram.write_slice(&words[1].to_le_bytes(), GuestAddress(0x1004))
            .unwrap();
        let result = cpu.step_insn();
        assert!(result.is_err(), "{words:x?} {result:?}");
        assert_eq!(regs(&cpu).r, before.r);
        assert_eq!(cpu.instruction_count(), 0);
        let mut lifter = HexagonLifter::new(V68);
        let mut ctx = LiftContext::new(SourceArch::Hexagon);
        lifter
            .lift_insn(0x1000, &words[0].to_le_bytes(), &mut ctx)
            .unwrap();
        assert!(
            lifter
                .lift_insn(0x1004, &words[1].to_le_bytes(), &mut ctx)
                .is_err(),
            "{words:x?}"
        );
    }
}
