//! V69 HVX §2.1.1 and V73 HVX §2.1.1. The low-numbered operand field
//! selects the right-hand vector, even in a reversed pair like V30:31.
//! Use the printed operands to derive expectations independently of QEMU's
//! destination indexing and the order in which the interpreter writes lanes.
use super::packet_memory::{context, function_for_isa, machine, regs};
use rax::config::{Endianness, HexagonIsa};
use rax::isa::hexagon::HexagonVcpu;
use rax::smir::ir::context::ArchRegState;
use rax::smir::ir::types::SourceArch;
use rax::smir::optimize::OptLevel;
use rax::smir::{
    BlockResult, ExitReason, FlatMemory, HexagonLifter, LiftContext, SmirInterpreter, SmirLifter,
};
use rax::vm::vcpu::{CpuState, HexagonRegisters, VCpu};
use vm_memory::{Bytes, GuestAddress};

type Vectors = [[u32; 32]; 32];

fn initial() -> HexagonRegisters {
    let mut before = HexagonRegisters::default();
    before.set_pc(0x1000);
    before.v = std::array::from_fn(|r| {
        std::array::from_fn(|i| {
            ((1 + r as u32) * 0x07050301).wrapping_add((i as u32).wrapping_mul(0x19171513))
        })
    });
    before
}

fn bytes(a: [u32; 32], b: [u32; 32], op: fn(u8, u8) -> u8) -> [u32; 32] {
    std::array::from_fn(|i| {
        u32::from_le_bytes(std::array::from_fn(|j| {
            op(a[i].to_le_bytes()[j], b[i].to_le_bytes()[j])
        }))
    })
}

fn check(words: &[u32], packets: usize, expected: Vectors) {
    let before = initial();
    let mut reference = before.clone();
    reference.v = expected;
    check_vectors(words, packets, &before, &reference);
}

fn check_vectors(
    words: &[u32],
    packets: usize,
    before: &HexagonRegisters,
    expected: &HexagonRegisters,
) {
    let (_, mem, _) = machine(words[0], 0x2000, 0x1000, Endianness::Little);
    for (i, word) in words.iter().enumerate() {
        mem.write_slice(&word.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
            .unwrap();
    }
    let mut cpu = HexagonVcpu::new(0, mem, HexagonIsa::V69, Endianness::Little);
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    for _ in 0..packets {
        assert!(cpu.step_insn().unwrap().is_none());
    }
    let after = regs(&cpu);
    assert_eq!(after.pc(), 0x1000 + words.len() as u32 * 4);
    for (i, v) in expected.v.iter().enumerate() {
        assert_eq!(after.v[i], *v, "direct V{i}, {words:x?}");
    }
    assert_eq!(after.q, expected.q, "direct Q, {words:x?}");
    let ArchRegState::Hexagon(reference) = context(expected).arch_regs else {
        unreachable!()
    };
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let function = function_for_isa(words, level, HexagonIsa::V69);
        let mut state = context(before);
        let result = SmirInterpreter::new().execute_block(
            &mut state,
            &mut FlatMemory::new(0x4000),
            function.entry_block().unwrap(),
        );
        assert!(
            matches!(result, BlockResult::Exit(ExitReason::Halt)),
            "{level:?}: {result:?}"
        );
        let ArchRegState::Hexagon(actual) = state.arch_regs else {
            unreachable!()
        };
        assert_eq!(actual.q, reference.q, "{level:?} Q, {words:x?}");
        for i in 0..32 {
            assert_eq!(actual.v[i], reference.v[i], "{level:?} V{i}, {words:x?}");
        }
    }
}

#[test]
fn vector_predicate_reads_use_entry_bits_in_either_slot_order() {
    // V68 §3.3.1 and V69 HVX §2.2. LLVM 22 assembles both orders of
    // { Qd = vcmp.gt(V5.b,V5.b); V0 = vmux(Qd,V1,V2) }. The compare
    // clears Qd, but every byte selection uses its incoming bit.
    for q in 0..4 {
        let cmp = 0x1f85_4510 | q as u32;
        let mux = 0x1ee2_6100 | ((q as u32) << 5);
        for mask in [
            [0; 4],
            [u32::MAX; 4],
            [0x8000_0001, 0xaaaa_aaaa, 0x5555_5555, 0x7fff_fffe],
        ] {
            let mut before = initial();
            before.q = std::array::from_fn(|i| [0x1111_1111 << i; 4]);
            before.q[q] = mask;
            let mut after = before.clone();
            after.q[q] = [0; 4];
            after.v[0] = std::array::from_fn(|w| {
                u32::from_le_bytes(std::array::from_fn(|byte| {
                    let i = w * 4 + byte;
                    let select = (mask[i / 32] >> (i % 32)) & 1;
                    before.v[2 - select as usize][w].to_le_bytes()[byte]
                }))
            });
            for words in [[cmp, mux | 0x8000], [mux, cmp | 0x8000]] {
                check_vectors(&words, 1, &before, &after);
            }
        }
    }
}

#[test]
fn reversed_pairs_read_both_inputs_before_either_result() {
    // All eight operand orders, each end of the register file, and crossed
    // aliases between the two input pairs and the destination pair.
    let old = initial().v;
    for (dl, dh) in [(0, 1), (1, 0), (6, 7), (7, 6), (30, 31), (31, 30)] {
        for (ul, uh) in [(dl, dh), (dh, dl), (2, 3), (3, 2)] {
            for (vl, vh) in [(dl, dh), (dh, dl), (4, 5), (5, 4)] {
                let mut expected = old;
                expected[dl] = bytes(old[ul], old[vl], u8::wrapping_sub);
                expected[dh] = bytes(old[uh], old[vh], u8::wrapping_sub);
                // vsubb_dv: Vdd = Vuu - Vvv. LLVM V69 emits 0x1c80c160
                // for v1:0.b = vsub(v0:1.b,v1:0.b).
                let word = 0x1c80_c060 | dl as u32 | ((ul as u32) << 8) | ((vl as u32) << 16);
                check(&[word], 1, expected);
            }
        }
    }
}

#[test]
fn vcombine_swaps_overlapping_sources_in_both_orders() {
    let mut expected = initial().v;
    expected.swap(30, 31);
    // v31:30 = vcombine(v30,v31) and v30:31 = vcombine(v31,v30).
    for word in [0x1f5f_defe, 0x1f5e_dfff] {
        check(&[word], 1, expected);
    }
}

#[test]
fn ordinary_vector_reads_see_packet_entry_then_the_committed_value() {
    let old = initial().v;
    let mut expected = old;
    // { v0.b = vadd(v4.b,v5.b); v2.b = vsub(v0.b,v1.b) }
    expected[0] = bytes(old[4], old[5], u8::wrapping_add);
    expected[2] = bytes(old[0], old[1], u8::wrapping_sub);
    check(&[0x1fa5_44c0, 0x1c41_c0a2], 1, expected);
    expected[2] = bytes(expected[0], old[1], u8::wrapping_sub);
    check(&[0x1fa5_44c0, 0x1c41_c0a2, 0x1c41_c0a2], 2, expected);
}

#[test]
fn reversed_source_destination_and_offset_pairs_require_v69() {
    for isa in [
        HexagonIsa::V4,
        HexagonIsa::V5,
        HexagonIsa::V55,
        HexagonIsa::V60,
        HexagonIsa::V62,
        HexagonIsa::V65,
        HexagonIsa::V66,
        HexagonIsa::V67,
        HexagonIsa::V68,
    ] {
        for word in [
            0x1c64_c287u32,
            0x1c64_df9e,
            0x1c65_c286,
            0x1f5e_dfff,
            0x2f24_df42,
        ] {
            let (_, mem, _) = machine(word, 0x2000, 0x1000, Endianness::Little);
            let mut cpu = HexagonVcpu::new(0, mem, isa, Endianness::Little);
            let before = initial();
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            assert!(cpu.step_insn().is_err(), "{isa:?} {word:#x}");
            assert_eq!(regs(&cpu).v, before.v);
            assert_eq!(regs(&cpu).pc(), before.pc());
            let mut lifter = HexagonLifter::new(isa);
            assert!(
                lifter
                    .lift_insn(
                        0x1000,
                        &word.to_le_bytes(),
                        &mut LiftContext::new(SourceArch::Hexagon)
                    )
                    .is_err(),
                "{isa:?} {word:#x}"
            );
        }
    }
}

#[test]
fn temporary_assignments_feed_all_consumers_and_expire_at_packet_end() {
    // V69 HVX p. 69. V1.tmp = V5 alone, and V1:0.tmp = vcombine(V5,V4)
    // alone. Neither operation has any architectural register destination.
    let old = initial().v;
    check(&[0x1e01_c5c1], 1, old);
    check(&[0x1ea4_c5e0], 1, old);
    // V2.w = vadd(V0.w,V1.w) in the same packet in both encoded orders.
    let mut expected = old;
    expected[2] = std::array::from_fn(|i| old[0][i].wrapping_add(old[5][i]));
    check(&[0x1e01_45c1, 0x1c41_c002], 1, expected);
    check(&[0x1c41_4002, 0x1e01_c5c1], 1, expected);
    // A real write to the temporary's register still commits.
    let mut alias = old;
    alias[1] = expected[2];
    check(&[0x1e01_45c1, 0x1c41_c001], 1, alias);
    check(&[0x1c41_4001, 0x1e01_c5c1], 1, alias);
    expected[3] = std::array::from_fn(|i| old[0][i].wrapping_add(old[1][i]));
    check(&[0x1e01_45c1, 0x1c41_c002, 0x1c41_c003], 2, expected);
    // Two consumers, V2 = vor(V0,V1) and V3 = vxor(V1,V7).
    expected[2] = std::array::from_fn(|i| old[0][i] | old[5][i]);
    expected[3] = std::array::from_fn(|i| old[5][i] ^ old[7][i]);
    check(&[0x1e01_45c1, 0x1c21_40c2, 0x1c27_c1e3], 1, expected);
}

#[test]
fn temporary_pairs_capture_both_sources_before_renaming_either() {
    let old = initial().v;
    let mut expected = old;
    expected[2] = std::array::from_fn(|i| old[4][i].wrapping_add(old[5][i]));
    check(&[0x1ea4_45e0, 0x1c41_c002], 1, expected);
    check(&[0x1c41_4002, 0x1ea4_c5e0], 1, expected);
    // V1:0.tmp = vcombine(V0,V1), V2.w = vsub(V0.w,V1.w)
    expected[2] = std::array::from_fn(|i| old[1][i].wrapping_sub(old[0][i]));
    check(&[0x1ea1_40e0, 0x1c41_c0e2], 1, expected);
    // V30:31.tmp = vcombine(V31,V30), V2.w = vsub(V30.w,V31.w)
    expected[2] = std::array::from_fn(|i| old[31][i].wrapping_sub(old[30][i]));
    check(&[0x1ebe_5fff, 0x1c5f_dee2], 1, expected);
}

#[test]
fn temporary_destination_resource_is_exclusive_before_issue() {
    for words in [
        [0x1e01_45c1u32, 0x1e01_c7c3],
        [0x1ea4_45e0, 0x1e01_c7c3],
        [0x1e01_45c1, 0x2801_c042],
        [0x2801_4042, 0x1e01_c5c1],
    ] {
        let (_, mem, _) = machine(words[0], 0x2000, 0x1000, Endianness::Little);
        mem.write_slice(&words[1].to_le_bytes(), GuestAddress(0x1004))
            .unwrap();
        let mut cpu = HexagonVcpu::new(0, mem, HexagonIsa::V69, Endianness::Little);
        let before = initial();
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        assert!(cpu.step_insn().is_err(), "{words:x?}");
        assert_eq!(regs(&cpu).v, before.v);
        assert_eq!(regs(&cpu).pc(), before.pc());

        let mut lifter = HexagonLifter::new(HexagonIsa::V69);
        let mut ctx = LiftContext::new(SourceArch::Hexagon);
        lifter
            .lift_insn(0x1000, &words[0].to_le_bytes(), &mut ctx)
            .unwrap();
        assert!(
            lifter
                .lift_insn(0x1004, &words[1].to_le_bytes(), &mut ctx)
                .is_err()
        );
    }
}

#[test]
fn temporary_histogram_uses_the_single_input_without_replacing_bins() {
    // V69 HVX §4.5. Input bytes select a register and one of the eight
    // counters belonging to their 128-bit slice. Count into the old bins.
    let old = initial().v;
    let mut expected = old;
    for (word, input) in old[5].into_iter().enumerate() {
        for bucket in input.to_le_bytes() {
            let r = usize::from(bucket >> 3);
            let half = 8 * (word / 4) + usize::from(bucket & 7);
            let cell = &mut expected[r][half / 2];
            let shift = (half % 2) * 16;
            let incremented = ((*cell >> shift) as u16).wrapping_add(1);
            *cell = (*cell & !(0xffff << shift)) | (u32::from(incremented) << shift);
        }
    }
    for dst in [0, 1, 5, 31] {
        check(&[0x1e01_45c0 | dst, 0x1e00_e080], 1, expected);
        check(&[0x1e00_6080, 0x1e01_c5c0 | dst], 1, expected);
    }
}

#[test]
fn temporary_store_and_scatter_use_forwarded_data_and_offsets() {
    for (word, source, index) in [
        (0x2821_c001, 5, None),    // vmem(r1) = v1
        (0x2f21_c221, 5, Some(2)), // vscatter(r1,m0,v2.h).h = v1
        (0x2f21_c123, 3, Some(5)), // vscatter(r1,m0,v1.h).h = v3
    ] {
        let (_, mem, _) = machine(0x1e01_45c1, 0x2000, 0x1000, Endianness::Little);
        mem.write_slice(&u32::to_le_bytes(word), GuestAddress(0x1004))
            .unwrap();
        let mut cpu = HexagonVcpu::new(0, mem.clone(), HexagonIsa::V69, Endianness::Little);
        let mut before = initial();
        before.r[1] = 0x1800;
        before.c[6] = 0x7f;
        if let Some(reg) = index {
            before.v[reg] = std::array::from_fn(|i| {
                let offset = i as u32 * 4;
                offset | ((offset + 2) << 16)
            });
        }
        let expected: Vec<_> = before.v[source]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        assert!(cpu.step_insn().unwrap().is_none());
        let mut actual = [0; 128];
        mem.read_slice(&mut actual, GuestAddress(0x1800)).unwrap();
        assert_eq!(actual.as_slice(), expected, "word={word:08x}");
        assert_eq!(regs(&cpu).v, before.v);
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            use rax::smir::ir::memory::SmirMemory;
            let f = function_for_isa(&[0x1e01_45c1, word], level, HexagonIsa::V69);
            let mut state = context(&before);
            let mut ram = FlatMemory::with_base(0x1800, 128);
            let result = SmirInterpreter::new().execute_block(
                &mut state,
                &mut ram,
                f.entry_block().unwrap(),
            );
            assert!(
                matches!(result, BlockResult::Exit(ExitReason::Halt)),
                "{result:?}"
            );
            ram.read(0x1800, &mut actual).unwrap();
            assert_eq!(actual.as_slice(), expected, "{level:?} {word:08x}");
            let ArchRegState::Hexagon(after) = state.arch_regs else {
                unreachable!()
            };
            let ArchRegState::Hexagon(initial) = context(&before).arch_regs else {
                unreachable!()
            };
            assert_eq!(after.v, initial.v);
        }
    }
}

#[test]
fn temporary_histogram_is_register_only_and_requires_one_vector() {
    use rax::smir::OpKind;
    use rax::smir::ir::types::{ArchReg, HexagonReg, VReg};
    let f = function_for_isa(&[0x1e01_45df, 0x1e00_e080], OptLevel::O0, HexagonIsa::V69);
    let op = f
        .entry_block()
        .unwrap()
        .ops
        .iter()
        .find(|op| matches!(op.kind, OpKind::VHistReg { .. }))
        .unwrap();
    let file: Vec<_> = (0..32)
        .map(|i| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(i))))
        .collect();
    assert_eq!(op.kind.dests(), file);
    let sources = op.kind.source_vregs();
    assert!(file.iter().all(|v| sources.contains(v)));
    assert!(!op.kind.reads_memory() && !op.kind.writes_memory());
    assert!(!op.kind.is_jit_safe() && !op.is_jit_safe());

    for words in [
        &[0x1e00_e080u32][..],
        &[0x1ea4_45e0, 0x1e00_e080],
        &[0x2804_4020, 0x1e00_e080], // .cur does not supply a histogram
        &[0x1e00_6080, 0x2804_c020],
        &[0x1e00_6080, 0x1e00_6080, 0x2804_c040], // second histogram
        &[0x1e00_6080, 0x1c41_4002, 0x2804_c040], // no vector ALU resource
    ] {
        let (_, mem, _) = machine(words[0], 0x2000, 0x1000, Endianness::Little);
        for (i, w) in words.iter().enumerate() {
            mem.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
                .unwrap();
        }
        let mut cpu = HexagonVcpu::new(0, mem, HexagonIsa::V69, Endianness::Little);
        let before = initial();
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        assert!(cpu.step_insn().is_err());
        assert_eq!(regs(&cpu).v, before.v);
        assert_eq!(regs(&cpu).pc(), before.pc());
        let mut lifter = HexagonLifter::new(HexagonIsa::V69);
        let mut ctx = LiftContext::new(SourceArch::Hexagon);
        let (index, error) = words
            .iter()
            .enumerate()
            .find_map(|(i, word)| {
                lifter
                    .lift_insn(0x1000 + 4 * i as u64, &word.to_le_bytes(), &mut ctx)
                    .err()
                    .map(|error| (i, error))
            })
            .expect("invalid histogram packet");
        if words.len() == 3 {
            // The first histogram already occupies every compute unit.
            assert_eq!(index, 1);
            assert!(error.to_string().contains("HVX execution resources"));
        } else {
            assert_eq!(index + 1, words.len());
        }
    }
}
