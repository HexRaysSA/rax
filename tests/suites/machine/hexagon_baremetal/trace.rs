//! V69 pp.357 and 365. The ETM and DIAG ports receive packet-entry values.
use super::packet_memory::{context, function_at, machine, regs};
use rax::config::{
    Endianness,
    HexagonIsa::{self, *},
};
use rax::isa::hexagon::{
    HexagonTraceEvent as Event, HexagonTraceInstruction as Trace, HexagonTracePorts as Ports,
    HexagonVcpu, decode,
};
use rax::smir::ir::context::ArchRegState;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};
use rax::vm::snapshot::EmulatorState;
use rax::vm::vcpu::{CpuState, VCpu, VcpuExit};
use std::sync::mpsc::{Receiver, channel};
use vm_memory::{Bytes, GuestAddress};

const TRACE: u32 = 0x6242_c000; // trace(r2)
const DIAG: u32 = 0x6242_c020; // diag(r2)
const DIAG0: u32 = 0x6242_c440; // diag0(r3:2,r5:4)
const DIAG1: u32 = 0x6242_c460; // diag1(r3:2,r5:4)
const LEVELS: [OptLevel; 3] = [OptLevel::O0, OptLevel::O1, OptLevel::O2];

#[test]
fn disconnected_ports_leave_registers_untouched() {
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        for word in [TRACE, DIAG, DIAG0, DIAG1] {
            for endian in [Endianness::Little, Endianness::Big] {
                let (_, ram, before) = machine(word, 0x2000, 0x1000, endian);
                let mut cpu = HexagonVcpu::new(0, ram, isa, endian);
                cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                let result = cpu.step_insn();
                assert!(
                    matches!(result, Ok(None)),
                    "{isa:?} {word:#010x} {result:?}"
                );
                assert_eq!(regs(&cpu).r, before.r);
                assert_eq!(regs(&cpu).usr(), before.usr());
                assert_eq!(cpu.current_pc(), 0x1004);
                assert_eq!(cpu.instruction_count(), 1);
                for level in LEVELS {
                    let f = function_at(&[word], level, isa, 0x1000);
                    let mut state = context(&before);
                    let result = SmirInterpreter::new().execute_block(
                        &mut state,
                        &mut FlatMemory::new(0x4000),
                        f.entry_block().unwrap(),
                    );
                    assert!(
                        matches!(result, BlockResult::Exit(ExitReason::Halt)),
                        "{result:?}"
                    );
                    assert_eq!(state.insn_count, 1);
                    assert_eq!(state.pc, 0x1004);
                }
            }
        }
    }
}

#[test]
fn trace_rejects_non_arithmetic_companions_before_io() {
    for (first, last) in [
        (0x9181_c006, TRACE),
        (TRACE, 0x9181_c006),
        (TRACE, 0xeb02_c306),
        (TRACE, 0xa181_c200),
        (TRACE, 0x5800_c004),
        (DIAG, TRACE),
        (DIAG, DIAG1),
        (TRACE, DIAG),
        (0x6224_c008, DIAG),
        (DIAG, 0x6224_c008),
    ] {
        let (mut cpu, ram, entry) =
            machine(first & !0x8000, 0xf000_0000, 0x1000, Endianness::Little);
        ram.write_slice(&last.to_le_bytes(), GuestAddress(0x1004))
            .unwrap();
        let result = cpu.step_insn();
        assert!(
            matches!(&result,Err(error) if error.to_string().contains("invalid Hexagon packet")),
            "{first:08x} {last:08x} {result:?}"
        );
        assert_eq!(regs(&cpu).r, entry.r);
        assert_eq!(cpu.current_pc(), 0x1000);
        assert_eq!(cpu.instruction_count(), 0);
    }
}

fn ports(allow: bool) -> (Ports, Receiver<Event>, Receiver<Event>) {
    let (a, etm) = channel();
    let (b, diag) = channel();
    (
        Ports {
            etm: Some(a),
            diag: Some(b),
            etm_permitted: allow,
        },
        etm,
        diag,
    )
}

fn events(etm: &Receiver<Event>, diag: &Receiver<Event>, expected: Option<Event>) {
    let (a, b) = match expected {
        Some(e @ Event::Etm { .. }) => (vec![e], vec![]),
        Some(e) => (vec![], vec![e]),
        None => (vec![], vec![]),
    };
    assert_eq!(etm.try_iter().collect::<Vec<_>>(), a);
    assert_eq!(diag.try_iter().collect::<Vec<_>>(), b);
}

fn observe(isa: HexagonIsa, words: &[u32], allowed: bool, expected: Option<Event>) {
    let (_, ram, mut before) = machine(words[0], 0x2000, 0x1000, Endianness::Little);
    before.r[4] = 0x99aa_bbcc;
    before.r[5] = 0xddee_ff00;
    for (i, w) in words.iter().enumerate() {
        ram.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
            .unwrap();
    }
    let mut cpu = HexagonVcpu::new(0, ram, isa, Endianness::Little);
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    let (wires, etm, diag) = ports(allowed);
    cpu.set_trace_ports(wires);
    let step = cpu.step_insn();
    assert!(matches!(step, Ok(None)), "{words:08x?} {step:?}");
    assert_eq!(cpu.instruction_count(), 1);
    events(&etm, &diag, expected);
    for level in LEVELS {
        let f = function_at(words, level, isa, 0x1000);
        let b = f.entry_block().unwrap();
        let op = b
            .ops
            .iter()
            .find(|op| matches!(op.kind, rax::smir::OpKind::HexagonTrace(_)))
            .unwrap();
        assert!(!op.is_jit_safe() && !op.kind.is_jit_safe());
        assert!(op.kind.has_side_effects() && op.kind.dests().is_empty());
        assert_eq!(
            op.kind.source_vregs().len(),
            match expected {
                Some(Event::Diag0 { .. } | Event::Diag1 { .. }) => 4,
                _ => 1,
            }
        );
        let mut state = context(&before);
        let ArchRegState::Hexagon(h) = &mut state.arch_regs else {
            unreachable!()
        };
        let (wires, etm, diag) = ports(allowed);
        h.trace_ports = wires;
        let mut memory = FlatMemory::new(0x4000);
        rax::smir::ir::memory::SmirMemory::write(&mut memory, 0x2000, &[0xa5; 32]).unwrap();
        let result = SmirInterpreter::new().execute_block(&mut state, &mut memory, b);
        assert!(
            matches!(result, BlockResult::Exit(ExitReason::Halt)),
            "{words:08x?} {level:?} {result:?}"
        );
        assert_eq!(state.insn_count, 1);
        let ArchRegState::Hexagon(h) = state.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.r, regs(&cpu).r, "{words:08x?} {level:?}");
        events(&etm, &diag, expected);
    }
}

#[test]
fn revision_reuses_previously_ignored_etm_bits_and_permission_is_thread_local() {
    let pc = 0x1000;
    let value = 0x1122_3344;
    let first = 0x5566_7788_1122_3344;
    let second = 0xddee_ff00_99aa_bbcc;
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        let early = !matches!(isa, V67 | V68 | V69);
        for allowed in [true, false] {
            for (word, event) in [
                (TRACE, Event::Etm { pc, value }),
                (DIAG, Event::Diag { pc, value }),
                (DIAG0, Event::Diag0 { pc, first, second }),
                (DIAG1, Event::Diag1 { pc, first, second }),
            ] {
                let expected = if early || word == TRACE {
                    allowed.then_some(Event::Etm { pc, value })
                } else {
                    Some(event)
                };
                observe(isa, &[word], allowed, expected);
            }
        }
    }
}

#[test]
fn trace_reads_entry_operands_with_alu_duplex_load_and_pair_writeback() {
    let pc = 0x1000;
    let value = 0x1122_3344;
    for next in [0xb002_c022, 0x2800_2813, 0x8c02_c446] {
        observe(
            V69,
            &[TRACE & !0x8000, next],
            true,
            Some(Event::Etm { pc, value }),
        );
    }
    observe(
        V69,
        &[DIAG & !0x8000, 0x9181_c002],
        false,
        Some(Event::Diag { pc, value }),
    );
    observe(
        V69,
        &[DIAG0 & !0x8000, 0xf500_c102],
        false,
        Some(Event::Diag0 {
            pc,
            first: 0x5566_7788_1122_3344,
            second: 0xddee_ff00_99aa_bbcc,
        }),
    );
    observe(
        V69,
        &[DIAG1 & !0x8000, 0xf500_c102],
        false,
        Some(Event::Diag1 {
            pc,
            first: 0x5566_7788_1122_3344,
            second: 0xddee_ff00_99aa_bbcc,
        }),
    );
}

#[test]
fn reserved_subfunctions_and_odd_pairs_are_never_silently_truncated() {
    for s in 0..32u8 {
        for t in 0..32u8 {
            for selector in 0..8 {
                let word =
                    0x6240_c000 | (u32::from(s) << 16) | (u32::from(t) << 8) | (selector << 5);
                for isa in [V66, V67, V69] {
                    let actual = decode::decode(word, None, isa).insn;
                    let got = match actual {
                        decode::DecodedInsn::Trace(op) => Some(op),
                        decode::DecodedInsn::Unknown(_) => None,
                        _ => panic!("{word:08x}: {actual:?}"),
                    };
                    let expected = match selector {
                        _ if isa == V66 => Some(Trace::Etm(s)),
                        0 => Some(Trace::Etm(s)),
                        1 => Some(Trace::Diag(s)),
                        2 if (s | t) & 1 == 0 => Some(Trace::Diag0(s, t)),
                        3 if (s | t) & 1 == 0 => Some(Trace::Diag1(s, t)),
                        _ => None,
                    };
                    assert_eq!(got, expected, "{isa:?} {word:08x}");
                }
            }
        }
    }
}

#[test]
fn precise_fault_cancels_diag_but_post_commit_fp_trap_publishes_once() {
    for committed in [false, true] {
        let words = [
            DIAG & !0x8000,
            if committed {
                0xeb02_c306u32
            } else {
                0x9181_c002
            },
        ];
        let (mut cpu, ram, mut before) = machine(words[0], 0x2001, 0x1000, Endianness::Little);
        before.c[8] = (1 << 29) | (1 << 5);
        ram.write_slice(&words[1].to_le_bytes(), GuestAddress(0x1004))
            .unwrap();
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        let (wires, etm, diag) = ports(true);
        cpu.set_trace_ports(wires);
        let exit = cpu.step_insn();
        assert!(
            matches!(
                (committed, &exit),
                (false, Err(rax::error::Error::AlignmentFault { .. }))
                    | (true, Ok(Some(VcpuExit::Exception(0xbf))))
            ),
            "{exit:?}"
        );
        assert_eq!(cpu.instruction_count(), u64::from(committed));
        let expected = committed.then_some(Event::Diag {
            pc: 0x1000,
            value: 0x1122_3344,
        });
        events(&etm, &diag, expected);
        for level in LEVELS {
            let f = function_at(&words, level, V68, 0x1000);
            let mut state = context(&before);
            let ArchRegState::Hexagon(h) = &mut state.arch_regs else {
                unreachable!()
            };
            let (wires, etm, diag) = ports(true);
            h.trace_ports = wires;
            let result = SmirInterpreter::new().execute_block(
                &mut state,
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
            assert_eq!(state.insn_count, u64::from(committed));
            assert_eq!(state.pc, cpu.current_pc());
            events(&etm, &diag, expected);
        }
    }
}

#[test]
fn trace_state_is_local_to_each_retired_packet() {
    // Replace R2 with memory in the first packet. Each subsequent
    // observer must see that value, with no replay on the intervening NOP.
    let words = [DIAG & !0x8000, 0x9181_c002, 0x7f00_c000, TRACE, DIAG];
    let (mut cpu, ram, before) = machine(words[0], 0x2000, 0x1000, Endianness::Little);
    for (i, word) in words.iter().enumerate() {
        ram.write_slice(&word.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
            .unwrap();
    }
    let check = |etm: Receiver<Event>, diag: Receiver<Event>| {
        assert_eq!(
            etm.try_iter().collect::<Vec<_>>(),
            [Event::Etm {
                pc: 0x100c,
                value: 0xa5a5_a5a5
            }]
        );
        assert_eq!(
            diag.try_iter().collect::<Vec<_>>(),
            [
                Event::Diag {
                    pc: 0x1000,
                    value: 0x1122_3344
                },
                Event::Diag {
                    pc: 0x1010,
                    value: 0xa5a5_a5a5
                },
            ]
        );
    };
    let (wires, etm, diag) = ports(true);
    cpu.set_trace_ports(wires);
    for _ in 0..4 {
        assert!(cpu.step_insn().unwrap().is_none());
    }
    check(etm, diag);
    for level in LEVELS {
        let mut state = context(&before);
        let ArchRegState::Hexagon(h) = &mut state.arch_regs else {
            unreachable!()
        };
        let (wires, etm, diag) = ports(true);
        h.trace_ports = wires;
        let mut memory = FlatMemory::new(0x4000);
        rax::smir::ir::memory::SmirMemory::write(&mut memory, 0x2000, &[0xa5; 4]).unwrap();
        let f = function_at(&words, level, V68, 0x1000);
        let result =
            SmirInterpreter::new().execute_block(&mut state, &mut memory, f.entry_block().unwrap());
        assert!(
            matches!(result, BlockResult::Exit(ExitReason::Halt)),
            "{level:?} {result:?}"
        );
        assert_eq!(state.insn_count, 4);
        check(etm, diag);
    }
}

#[test]
fn suspended_diag_uses_the_retained_word_and_the_receiving_cpus_port() {
    for hvm in [false, true] {
        for changed in [false, true] {
            for input in [true, false] {
                let access = if input { 0x9181_c002u32 } else { 0xa181_c200 };
                let first = DIAG & !0x8000;
                let prefix = if changed { 0x6224_c008 } else { first }; // usr = r4
                let (_, ram, mut before) = machine(prefix, 0xf000_0000, 0x1000, Endianness::Little);
                before.r[4] = 1 << 29;
                let pc = if changed { 0x1004 } else { 0x1000 };
                ram.write_slice(&first.to_le_bytes(), GuestAddress(pc))
                    .unwrap();
                ram.write_slice(&access.to_le_bytes(), GuestAddress(pc + 4))
                    .unwrap();
                let new_cpu = || {
                    if hvm {
                        HexagonVcpu::new_hvm(0, ram.clone(), V68, Endianness::Little)
                    } else {
                        HexagonVcpu::new(0, ram.clone(), V68, Endianness::Little)
                    }
                };
                let mut cpu = new_cpu();
                cpu.set_state(&CpuState::hexagon(before)).unwrap();
                let (wires, etm, diag) = ports(true);
                cpu.set_trace_ports(wires);
                if changed {
                    assert!(cpu.step_insn().unwrap().is_none());
                }
                let request = cpu.step_insn().unwrap().unwrap();
                assert!(
                    matches!(
                        (input, &request),
                        (
                            true,
                            VcpuExit::MmioRead {
                                addr: 0xf000_0000,
                                size: 4
                            }
                        ) | (
                            false,
                            VcpuExit::MmioWrite {
                                addr: 0xf000_0000,
                                ..
                            }
                        )
                    ),
                    "{request:?}"
                );
                assert_eq!(cpu.instruction_count(), u64::from(changed));
                events(&etm, &diag, None);
                let state = cpu.get_state().unwrap();
                let saved = cpu.capture_backend_context().unwrap().unwrap();
                assert_eq!(
                    &saved.data[..8],
                    if hvm { b"RAXHM007" } else { b"RAXHX008" }
                );
                assert_eq!(saved.data[8], if changed { 0 } else { 0xff });
                let mut next = new_cpu();
                let (wires, to_etm, to_diag) = ports(true);
                next.set_trace_ports(wires);
                // Replace the instruction in RAM. The admitted instruction
                // remains authoritative through completion and migration.
                ram.write_slice(&TRACE.to_le_bytes(), GuestAddress(pc))
                    .unwrap();
                for mutation in 0..4 {
                    let mut bad = saved.clone();
                    match mutation {
                        0 => bad.data[8] = 0x20,
                        1 => {
                            bad.data.remove(8);
                        }
                        2 => {
                            bad.data.remove(8);
                            bad.data[..8].copy_from_slice(if hvm {
                                b"RAXHM005"
                            } else {
                                b"RAXHX006"
                            });
                        }
                        _ => {
                            let i = bad
                                .data
                                .windows(4)
                                .position(|w| w == first.to_le_bytes())
                                .unwrap();
                            bad.data[i..i + 4].copy_from_slice(&(TRACE & !0x8000).to_le_bytes());
                        }
                    }
                    assert!(
                        next.restore_checkpoint_context(
                            &state,
                            &EmulatorState::default(),
                            Some(&bad)
                        )
                        .is_err(),
                        "{hvm} {input} {changed} mutation {mutation}"
                    );
                    assert_eq!(next.instruction_count(), 0);
                    events(&to_etm, &to_diag, None);
                }
                next.restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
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
                events(&to_etm, &to_diag, None);
                assert!(next.step_insn().unwrap().is_none());
                events(
                    &to_etm,
                    &to_diag,
                    Some(Event::Diag {
                        pc: pc as u32,
                        value: 0x1122_3344,
                    }),
                );
                events(&etm, &diag, None);
                assert_eq!(next.current_pc(), pc + 8);
                assert_eq!(
                    regs(&next).r[2],
                    if input { 0x7654_3210 } else { 0x1122_3344 }
                );
                assert_eq!(next.instruction_count(), 1 + u64::from(changed));
                let idle = next.capture_backend_context().unwrap().unwrap();
                let expected = match (hvm, changed) {
                    (false, false) => b"RAXHX006",
                    (false, true) => b"RAXHX007",
                    (true, false) => b"RAXHM005",
                    (true, true) => b"RAXHM006",
                };
                assert_eq!(&idle.data[..8], expected);
            }
        }
    }
}

#[test]
fn two_normal_or_duplex_reads_survive_two_migrations_before_diag_retirement() {
    // LLVM 22, V68. Both packets load R2, then R25 (normal) or R6 (duplex).
    for (tail, last) in [
        (&[0x9181_4002u32, 0x9185_c019][..], 25),
        (&[0x0012_0056][..], 6),
    ] {
        let (mut cpu, ram, mut before) =
            machine(DIAG & !0x8000, 0xf000_0000, 0x1000, Endianness::Little);
        before.r[5] = 0xf000_0004;
        for (i, w) in tail.iter().enumerate() {
            ram.write_slice(&w.to_le_bytes(), GuestAddress(0x1004 + 4 * i as u64))
                .unwrap();
        }
        cpu.set_state(&CpuState::hexagon(before)).unwrap();
        let (wires, etm, diag) = ports(true);
        cpu.set_trace_ports(wires.clone());
        for (addr, reply) in [(0xf000_0000, 0x1234_5678u32), (0xf000_0004, 0xabcd_ef01)] {
            let exit = cpu.step_insn().unwrap().unwrap();
            assert!(
                matches!(exit,VcpuExit::MmioRead{addr:a,size:4} if addr==a),
                "{exit:?}"
            );
            let saved = cpu.capture_backend_context().unwrap().unwrap();
            assert_eq!(&saved.data[..8], b"RAXHX008");
            let mut next = HexagonVcpu::new(0, ram.clone(), V68, Endianness::Little);
            next.set_trace_ports(wires.clone());
            next.restore_checkpoint_context(
                &cpu.get_state().unwrap(),
                &EmulatorState::default(),
                Some(&saved),
            )
            .unwrap();
            next.complete_io_in(&reply.to_le_bytes());
            cpu = next;
            assert_eq!(cpu.instruction_count(), 0);
            events(&etm, &diag, None);
        }
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(regs(&cpu).r[2], 0x1234_5678);
        assert_eq!(regs(&cpu).r[last], 0xabcd_ef01);
        assert_eq!(cpu.instruction_count(), 1);
        events(
            &etm,
            &diag,
            Some(Event::Diag {
                pc: 0x1000,
                value: 0x1122_3344,
            }),
        );
    }
}
