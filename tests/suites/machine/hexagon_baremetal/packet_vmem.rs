//! V69 HVX §4.2, Load - immediate use, and byte-enabled stores.
use super::packet_memory::{context, function, machine, regs};
use rax::config::Endianness;
use rax::smir::ir::context::ArchRegState;
use rax::smir::ir::memory::SmirMemory;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};
use rax::vm::vcpu::{CpuState, VCpu};
use vm_memory::{Bytes, GuestAddress};

const ADD: u32 = 0x1c41_4002; // v2.w=vadd(v0.w,v1.w)
const INPUT: [u8; 128] = [0x33; 128];

#[test]
fn vector_load_modes_control_forwarding_and_writeback_independently() {
    for (load, forward, commit) in [
        (0x2901_c100u32, false, true),
        (0x2901_c120, true, true),
        (0x2901_c140, true, false),
    ] {
        // A single load occupies slot 0. Also exercise the same VMEM
        // forwarding in slot 1 with a simultaneous scalar load in slot 0.
        for words in [&[ADD, load][..], &[ADD, load & !0x8000, 0x9183_c004]] {
            let (mut cpu, mem, mut before) = machine(words[0], 0x207f, 0x1000, Endianness::Little);
            for (index, word) in words.iter().enumerate().skip(1) {
                mem.write_slice(&word.to_le_bytes(), GuestAddress(0x1000 + index as u64 * 4))
                    .unwrap();
            }
            mem.write_slice(&INPUT, GuestAddress(0x2000)).unwrap();
            before.r[3] = 0x2040;
            before.v[0].fill(0x1111_1111);
            before.v[1].fill(0x7777_7777);
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
            let mut reference = before.clone();
            reference.r[1] = 0x20ff;
            if words.len() == 3 {
                reference.r[4] = 0x3333_3333;
            }
            reference.v[2].fill(if forward { 0xaaaa_aaaa } else { 0x8888_8888 });
            if commit {
                reference.v[0].fill(0x3333_3333);
            }
            assert_eq!(regs(&cpu).r, reference.r);
            for (i, v) in reference.v.iter().enumerate() {
                assert_eq!(regs(&cpu).v[i], *v, "direct {words:x?} V{i}");
            }
            let ArchRegState::Hexagon(expected) = context(&reference).arch_regs else {
                unreachable!()
            };
            for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
                let f = function(words, level);
                let mut state = context(&before);
                let mut memory = FlatMemory::with_base(0x2000, 128);
                memory.load(0, &INPUT);
                let result = SmirInterpreter::new().execute_block(
                    &mut state,
                    &mut memory,
                    f.entry_block().unwrap(),
                );
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{result:?}"
                );
                let ArchRegState::Hexagon(actual) = state.arch_regs else {
                    unreachable!()
                };
                assert_eq!(actual.r, expected.r);
                for i in 0..32 {
                    assert_eq!(actual.v[i], expected.v[i], "{words:x?} {level:?} V{i}");
                }
            }
        }
    }
}

#[test]
fn vector_unaligned_crossing_rolls_back_base_destination_and_earlier_results() {
    // v2=vmemu(r1++#1) crosses RAM by just one byte.
    let words = [0x7800_4038u32, 0x2901_c1e2];
    let (mut cpu, mem, mut before) = machine(words[0], 0x3f81, 0x1000, Endianness::Little);
    mem.write_slice(&words[1].to_le_bytes(), GuestAddress(0x1004))
        .unwrap();
    before.v[2].fill(0x0123_4567);
    before.r[24] = 0x99;
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    assert!(cpu.step_insn().is_err());
    let after = regs(&cpu);
    assert_eq!(after.pc(), before.pc());
    assert_eq!(after.v, before.v);
    assert_eq!(after.r, before.r);
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let f = function(&words, level);
        let mut state = context(&before);
        let mut memory = FlatMemory::new(0x4000);
        let result =
            SmirInterpreter::new().execute_block(&mut state, &mut memory, f.entry_block().unwrap());
        assert!(
            matches!(
                result,
                BlockResult::Exit(ExitReason::MemoryFault {
                    addr: 0x4001,
                    write: false
                })
            ),
            "{result:?}"
        );
        assert_eq!(state.insn_count, 0);
        assert_eq!(state.pc, 0x1000);
        let ArchRegState::Hexagon(actual) = state.arch_regs else {
            unreachable!()
        };
        assert_eq!(actual.r, before.r);
        assert_eq!(actual.v[2], [0x0123_4567_0123_4567; 16]);
    }
}

#[test]
fn vector_byte_mask_requires_line_permission_but_updates_only_enabled_bytes() {
    // V69 §3.6. Even if every Q bit is zero, the entire VMEM line
    // must pass the store permission check. No byte may be read to merge.
    let word = 0x2981_c102;
    let (_, _, mut before) = machine(word, 0x2000, 0x1000, Endianness::Little);
    before.v[2].fill(0x4433_2211);
    for (len, bits, ok) in [
        (3, 0u32, false),
        (3, 5, false),
        (3, 9, false),
        (128, 0, true),
        (128, 5, true),
    ] {
        before.q[0] = [bits, 0, 0, 0];
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let f = function(&[word], level);
            let mut state = context(&before);
            let mut memory = FlatMemory::with_base(0x2000, len);
            memory.load(0, &vec![0x5a; len]);
            let result = SmirInterpreter::new().execute_block(
                &mut state,
                &mut memory,
                f.entry_block().unwrap(),
            );
            if ok {
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{result:?}"
                );
            } else {
                assert!(
                    matches!(
                        result,
                        BlockResult::Exit(ExitReason::MemoryFault { write: true, .. })
                    ),
                    "{result:?}"
                );
            }
            let ArchRegState::Hexagon(actual) = state.arch_regs else {
                unreachable!()
            };
            assert_eq!(actual.r[1], if ok { 0x2080 } else { 0x2000 });
            let mut bytes = [0; 3];
            memory.read(0x2000, &mut bytes).unwrap();
            assert_eq!(
                bytes,
                if ok && bits == 5 {
                    [0x11, 0x5a, 0x33]
                } else {
                    [0x5a; 3]
                }
            );
        }
    }
}

#[test]
fn vector_new_dual_and_reversed_results_select_encoded_member() {
    use super::packet_memory::function_for_isa;
    use rax::config::HexagonIsa;
    use rax::isa::hexagon::HexagonVcpu;

    // LLVM 22 V69 encodings. With Rt=1, deal and shuffle each swap the
    // even bytes of V1 and odd bytes of V2 (one network stage).
    for (op, x, y, low, high) in [
        (0x19e3_6142, 2, 1, 0x1323_1121, 0x1424_1222), // vdeal(v1,v2,r3)
        (0x19e3_6122, 2, 1, 0x1323_1121, 0x1424_1222), // vshuff(v1,v2,r3)
        (0x1c66_40a3, 3, 2, 0x1010_1010, 0x1212_1212), // v2:3.h=vadd(v1:0.h,v7:6.h)
    ] {
        for field in [2, 3] {
            let words = [op, 0x2824_c020 | field];
            let (_, mem, mut before) = machine(op, 0x2000, 0x1000, Endianness::Little);
            mem.write_slice(&words[1].to_le_bytes(), GuestAddress(0x1004))
                .unwrap();
            before.r[4] = 0x2000;
            before.r[3] = 1;
            before.v[0].fill(0x0909_0909);
            before.v[1].fill(0x1111_1111);
            if x == 2 {
                before.v[1].fill(0x1413_1211);
                before.v[2].fill(0x2423_2221);
            }
            before.v[6].fill(0x0707_0707);
            before.v[7].fill(0x0101_0101);
            let mut reference = before.clone();
            reference.v[x].fill(low);
            reference.v[y].fill(high);
            let expected: Vec<_> = reference.v[if field == 2 { x } else { y }]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            let mut cpu = HexagonVcpu::new(0, mem.clone(), HexagonIsa::V69, Endianness::Little);
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(regs(&cpu).v, reference.v, "direct {words:x?}");
            let mut stored = [0; 128];
            mem.read_slice(&mut stored, GuestAddress(0x2000)).unwrap();
            assert_eq!(stored.as_slice(), expected, "direct {words:x?}");
            let ArchRegState::Hexagon(want) = context(&reference).arch_regs else {
                unreachable!()
            };
            for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
                let f = function_for_isa(&words, level, HexagonIsa::V69);
                let mut state = context(&before);
                let mut memory = FlatMemory::with_base(0x2000, 128);
                let result = SmirInterpreter::new().execute_block(
                    &mut state,
                    &mut memory,
                    f.entry_block().unwrap(),
                );
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{words:x?} {level:?} {result:?}"
                );
                let ArchRegState::Hexagon(actual) = state.arch_regs else {
                    unreachable!()
                };
                assert_eq!(actual.v, want.v, "{words:x?} {level:?}");
                memory.read(0x2000, &mut stored).unwrap();
                assert_eq!(stored.as_slice(), expected, "{words:x?} {level:?}");
            }
        }
    }
}

#[test]
fn invalid_os_or_missing_vector_producer_rejects_before_any_packet_effect() {
    for words in [
        &[0x2824_c022u32][..],
        &[ADD, 0x2824_c020],
        &[ADD, 0x2824_c023],
        &[ADD, 0x2824_c024],
        &[0x7800_4038, 0x2824_c022],
        &[0x2804_4040, 0x2824_c022],
        // A canceled source must never reach an enabled .new store.
        &[0x2885_4040, 0x2824_c022], // P0 load, unconditional store
        &[0x2885_4080, 0x28a4_c06a], // P0.cur, !P0 store
        &[0x1a00_4100, 0x28a4_c842], // P0 move, P1 store
        &[0x1a63_4200, 0x28a4_c06a], // P0 combine, !P0 store
        &[ADD, 0x2824_4022, 0x7800_c038],
    ] {
        let (mut cpu, mem, mut before) = machine(words[0], 0x2000, 0x1000, Endianness::Little);
        for (i, word) in words.iter().enumerate() {
            mem.write_slice(&word.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
                .unwrap();
        }
        before.r[4] = 0x2000;
        before.v[0].fill(1);
        before.v[1].fill(2);
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        assert!(cpu.step_insn().is_err(), "{words:x?}");
        let after = regs(&cpu);
        assert_eq!(after.pc(), before.pc());
        assert_eq!(after.r, before.r);
        assert_eq!(after.v, before.v);
        let mut bytes = [0; 32];
        mem.read_slice(&mut bytes, GuestAddress(0x2000)).unwrap();
        assert_eq!(bytes, [0xa5; 32]);
    }
}

#[test]
fn masked_off_store_still_requires_write_permission_before_writeback() {
    for base in [0x4000, 0xf000_0000] {
        let (mut cpu, _, mut before) = machine(0x2981_c102, base, 0x1000, Endianness::Little);
        before.q[0] = [0; 4];
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        let result = cpu.step_insn();
        if base == 0xf000_0000 {
            assert!(matches!(
                result,
                Ok(Some(rax::vm::vcpu::VcpuExit::Exception(0x26)))
            ));
        } else {
            assert!(result.is_err(), "{result:?}");
        }
        assert_eq!(cpu.instruction_count(), 0);
        assert_eq!(regs(&cpu).r, before.r);
        assert_eq!(regs(&cpu).pc(), before.pc());
    }
}
