//! V69 §§7.3–7.5. V68 pp.270,272,329 define the raw register operands.
//! Canonical words assembled with LLVM 22.1.8, illegal forms by field mutation.
use super::packet_memory::{context, function_at, machine, regs};
use rax::config::{
    Endianness,
    HexagonIsa::{self, *},
};
use rax::isa::hexagon::{HexagonHvm, HexagonVcpu, decode};
use rax::smir::ir::context::ArchRegState;
use rax::smir::ir::memory::SmirMemory;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, OpKind, SmirInterpreter};
use rax::vm::vcpu::{CpuState, HexagonRegisters, VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress};

const ALLOC: u32 = 0xa09d_c002; // allocframe(#16)
const FREE: u32 = 0x901e_c01e;
const KEY: u32 = 0x1234_5678;
const LINK: u32 = 0x7654_3210;
const FP: u32 = 0xaabb_ccdd;
const SAVED: u64 = 0x6460_6468_aabb_ccdd;
const ISAS: [HexagonIsa; 10] = [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69];
const LEVELS: [OptLevel; 3] = [OptLevel::O0, OptLevel::O1, OptLevel::O2];

#[test]
fn frame_controls_are_available_from_v62_and_legacy_frames_ignore_host_seeded_bits() {
    for isa in ISAS {
        let supported = matches!(isa, V62 | V65 | V66 | V67 | V68 | V69);
        for word in [
            0x6224_c011,
            0x6223_c010,
            0x6a10_c006,
            0x6a11_c007,
            0x6810_c008,
            0x6322_c010,
        ] {
            assert_eq!(
                !matches!(
                    decode::decode(word, None, isa).insn,
                    decode::DecodedInsn::Unknown(_)
                ),
                supported,
                "{isa:?} {word:08x}"
            );
        }
        let (_, ram, mut before) = machine(ALLOC, 0, 0x1000, Endianness::Little);
        before.r[29] = 0x2010;
        before.r[30] = FP;
        before.r[31] = LINK;
        before.c[17] = KEY;
        before.c[16] = if supported { 0x1ff8 } else { u32::MAX };
        let saved = if supported {
            SAVED
        } else {
            0x7654_3210_aabb_ccdd
        };
        let mut cpu = HexagonVcpu::new(0, ram.clone(), isa, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(regs(&cpu).r[29..], [0x1ff8, 0x2008, LINK]);
        assert_eq!(
            ram.read_obj::<u64>(GuestAddress(0x2008)).unwrap().to_le(),
            saved
        );
        for level in LEVELS {
            let f = function_at(&[ALLOC], level, isa, 0x1000);
            let block = f.entry_block().unwrap();
            let guards: Vec<_> = block
                .ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::HexagonCheckFrame { .. }))
                .collect();
            assert_eq!(guards.len(), usize::from(supported));
            if let Some(op) = guards.first() {
                assert!(!op.is_jit_safe() && !op.kind.is_jit_safe());
                assert!(op.kind.has_side_effects() && op.kind.dests().is_empty());
                assert_eq!(op.kind.source_vregs().len(), 2);
            }
            let mut state = context(&before);
            let mut memory = FlatMemory::new(0x4000);
            let result = SmirInterpreter::new().execute_block(&mut state, &mut memory, block);
            assert!(
                matches!(result, BlockResult::Exit(ExitReason::Halt)),
                "{result:?}"
            );
            let ArchRegState::Hexagon(h) = state.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.r, regs(&cpu).r, "{isa:?} {level:?}");
            let mut bytes = [0; 8];
            memory.read(0x2008, &mut bytes).unwrap();
            assert_eq!(u64::from_le_bytes(bytes), saved);
        }
    }
}

#[test]
fn pair_scalar_and_raw_transfers_keep_the_packet_entry_key() {
    // R3:2 -> C17:16, read the pair and both scalar halves. Allocate
    // using R20 while writing a different key, then restore using the
    // new key as another C17 transfer restores the previous one.
    let words = [
        0x6322_c010u32,
        0x6810_c008,
        0x6a10_c006,
        0x6a11_c007,
        0x6224_4011,
        0xa094_c002,
        0x6223_4011,
        0x901e_c00a,
    ];
    let (mut cpu, ram, mut before) = machine(words[0], 0, 0x1000, Endianness::Little);
    before.r[2] = 0x1ff8;
    before.r[3] = KEY;
    before.r[4] = 0xffff_ffff;
    before.r[20] = 0x2010;
    before.r[29] = 0x8888;
    before.r[30] = FP;
    before.r[31] = LINK;
    for (i, w) in words.iter().enumerate() {
        ram.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
            .unwrap();
    }
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    for _ in 0..5 {
        assert!(cpu.step_insn().unwrap().is_none());
    }
    assert_eq!(regs(&cpu).r[29], 0x8888);
    assert_eq!(regs(&cpu).r[20], 0x1ff8);
    assert!(cpu.step_insn().unwrap().is_none());
    let after = regs(&cpu);
    assert_eq!(after.r[6..10], [0x1ff8, KEY, 0x1ff8, KEY]);
    assert_eq!(after.r[10..12], [FP, 0x9b9f_9b97]);
    assert_eq!(after.r[29..], [0x2010, 0x2008, LINK]);
    assert_eq!(after.c[16..18], [0x1ff8, KEY]);
    assert_eq!(
        ram.read_obj::<u64>(GuestAddress(0x2008)).unwrap().to_le(),
        SAVED
    );
    for level in LEVELS {
        let (state, mut memory, exit) = super::packet_memory::lifted(&words, &before, level);
        assert!(
            matches!(exit, BlockResult::Exit(ExitReason::Halt)),
            "{level:?} {exit:?}"
        );
        assert_eq!(state.insn_count, 6);
        let ArchRegState::Hexagon(h) = state.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.r, after.r, "{level:?}");
        assert_eq!([h.frame_limit, h.frame_key], [0x1ff8, KEY]);
        let mut bytes = [0; 8];
        memory.read(0x2008, &mut bytes).unwrap();
        assert_eq!(u64::from_le_bytes(bytes), SAVED);
    }
}

#[test]
fn raw_and_duplex_returns_branch_to_the_unscrambled_link_and_can_be_cancelled() {
    // At 0x3000 both words are zero. With key ...7b the restored register
    // has both low bits set while the branch target is word-aligned.
    for enabled in [false, true] {
        let mut before = HexagonRegisters::default();
        before.set_pc(0x1000);
        before.c[17] = KEY | 3;
        before.r[1] = 0x3000;
        before.r[3] = if enabled { 0 } else { 1 };
        before.r[29] = 0x2000;
        before.r[30] = 0x3000;
        before.r[31] = LINK;
        before.p[0] = if enabled { 1 } else { 0xfe };
        for (words, low, taken, duplex, forward) in [
            (&[0x9601_c008u32][..], 8, true, false, false),
            (&[0x9601_d008][..], 8, enabled, false, false),
            (&[0xf203_4400, 0x9601_d808][..], 8, enabled, false, true),
            (&[0x4855_3f40][..], 30, true, true, false),
            (&[0x4855_3f44][..], 30, enabled, true, false),
            (&[0x4855_3f45][..], 30, !enabled, true, false),
        ] {
            let mut initial = before.clone();
            let mut expected = before.clone();
            if duplex {
                expected.r[5] = 5;
            }
            if forward {
                initial.p[0] = if enabled { 0 } else { 1 };
                expected.p[0] = if enabled { 0xff } else { 0 };
            }
            if taken {
                expected.r[low] = 0;
                expected.r[low + 1] = KEY | 3;
                expected.r[29] = 0x3008;
            }
            let target = if taken {
                u64::from(KEY)
            } else {
                0x1000 + 4 * words.len() as u64
            };
            super::packet_jumps::verify(words, &initial, &expected, target);
        }
    }
}

fn precise(words: &[u32], before: &HexagonRegisters, cause: u8) {
    let (mut cpu, ram, _) = machine(words[0], 0, 0x1000, Endianness::Little);
    for (i, w) in words.iter().enumerate() {
        ram.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
            .unwrap();
    }
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    let result = cpu.step_insn();
    match cause {
        0x21 => assert!(
            matches!(
                result,
                Err(rax::error::Error::AlignmentFault {
                    address: 0x2009,
                    ..
                })
            ),
            "{result:?}"
        ),
        n => assert!(
            matches!(result,Ok(Some(VcpuExit::Exception(v))) if n==v),
            "{words:08x?} {result:?}"
        ),
    }
    assert_eq!(cpu.current_pc(), 0x1000);
    assert_eq!(cpu.instruction_count(), 0);
    assert_eq!(regs(&cpu).r, before.r);
    assert_eq!(regs(&cpu).c, before.c);
    assert_eq!(regs(&cpu).p, before.p);
    let mut bytes = [0; 32];
    ram.read_slice(&mut bytes, GuestAddress(0x2000)).unwrap();
    assert_eq!(bytes, [0xa5; 32]);
    for level in LEVELS {
        let (state, mut memory, exit) = super::packet_memory::lifted(words, before, level);
        match cause {
            0x21 => assert!(
                matches!(exit, BlockResult::Exit(ExitReason::AlignmentFault { .. })),
                "{exit:?}"
            ),
            n => assert!(
                matches!(exit,BlockResult::Exit(ExitReason::Interrupt{vector}) if vector==n),
                "{words:08x?} {level:?} {exit:?}"
            ),
        }
        assert_eq!(state.pc, 0x1000);
        assert_eq!(state.insn_count, 0);
        let ArchRegState::Hexagon(h) = state.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.r, before.r);
        assert_eq!(h.p, before.p);
        assert_eq!([h.frame_limit, h.frame_key], [before.c[16], before.c[17]]);
        memory.read(0x2000, &mut bytes).unwrap();
        assert_eq!(bytes, [0xa5; 32]);
    }
}

#[test]
fn overflow_cancels_the_store_and_companions_after_higher_priority_checks() {
    let mut before = HexagonRegisters::default();
    before.set_pc(0x1000);
    before.r[29] = 0x2010;
    before.r[30] = FP;
    before.r[31] = LINK;
    before.c[17] = KEY;
    before.c[16] = 0x1ff9;
    for words in [&[ALLOC][..], &[0x6855_3c20][..], &[0x6223_4010, ALLOC][..]] {
        precise(words, &before, 0x27);
    }
    before.r[29] = 0x2011;
    precise(&[ALLOC], &before, 0x21);
    // Duplicate implicit/explicit GPR writes precede alignment, even
    // when the addresses are invalid. Predicated-off returns are inert.
    before.r[30] = 0x2009;
    before.r[1] = 0x2009;
    for word in [0xa09e_c002, 0x9001_c01c, 0x9601_c01c] {
        precise(&[word], &before, 0x1d);
    }
    before.p[0] = 1;
    precise(&[0x9601_d01c], &before, 0x1d);
    before.p[0] = 0;
    precise(&[0xf203_4400, 0x9601_d81c], &before, 0x1d);
    super::packet_jumps::verify(&[0x9601_d01c], &before, &before, 0x1004);
}

#[test]
fn bound_comparison_is_unsigned_and_uses_the_wrapped_candidate() {
    // EA = 0x2008; #0x3ff8 gives 0xffffe010. The low limit in
    // C16 must accept that unsigned address despite its sign bit.
    let word = 0xa09d_c7ff;
    let (mut cpu, _, mut before) = machine(word, 0, 0x1000, Endianness::Little);
    before.r[29] = 0x2010;
    before.c[16] = 0x8000_0000;
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(regs(&cpu).r[29], 0xffff_e010);
    for level in LEVELS {
        let (state, _, result) = super::packet_memory::lifted(&[word], &before, level);
        assert!(
            matches!(result, BlockResult::Exit(ExitReason::Halt)),
            "{result:?}"
        );
        let ArchRegState::Hexagon(h) = state.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.r[29], 0xffff_e010);
    }
    before.c[16] = 0xffff_e011;
    precise(&[word], &before, 0x27);
}

#[test]
fn duplex_frames_save_and_restore_one_guest_endian_doubleword() {
    for endian in [Endianness::Little, Endianness::Big] {
        let encode = |w: u32| match endian {
            Endianness::Little => w.to_le_bytes(),
            Endianness::Big => w.to_be_bytes(),
        };
        let expected = match endian {
            Endianness::Little => SAVED.to_le_bytes(),
            Endianness::Big => SAVED.to_be_bytes(),
        };
        for words in [[ALLOC, FREE], [0x6855_3c20, 0x4855_3f00]] {
            let (_, ram, mut before) = machine(words[0], 0, 0x1000, endian);
            ram.write_slice(&encode(words[1]), GuestAddress(0x1004))
                .unwrap();
            before.r[29] = 0x2010;
            before.r[30] = FP;
            before.r[31] = LINK;
            before.c[17] = KEY;
            let mut cpu = HexagonVcpu::new_hvm(0, ram.clone(), V68, endian);
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(regs(&cpu).r[29..], [0x1ff8, 0x2008, LINK]);
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(regs(&cpu).r[29..], [0x2010, FP, LINK]);
            let mut bytes = [0; 8];
            ram.read_slice(&mut bytes, GuestAddress(0x2008)).unwrap();
            assert_eq!(bytes, expected);
            for level in LEVELS {
                let f = function_at(&words, level, V68, 0x1000);
                let mut state = context(&before);
                let ArchRegState::Hexagon(h) = &mut state.arch_regs else {
                    unreachable!()
                };
                h.hvm = Some(HexagonHvm::new(endian));
                let mut memory = FlatMemory::new(0x4000);
                let result = SmirInterpreter::new().execute_block(
                    &mut state,
                    &mut memory,
                    f.entry_block().unwrap(),
                );
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{words:08x?} {level:?} {result:?}"
                );
                let ArchRegState::Hexagon(h) = state.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.r, regs(&cpu).r, "{endian:?} {level:?}");
                memory.read(0x2008, &mut bytes).unwrap();
                assert_eq!(bytes, expected);
            }
        }
    }
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[path = "jit_frames.rs"]
mod native;
