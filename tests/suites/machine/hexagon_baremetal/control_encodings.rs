//! Control aliases and reserved encodings. V5x §2.3, V69 Table 2-2,
//! §10.1 and §11.2. The tables and format diagram have different scopes.
//! Derive the register inventory from the revision's register chapter.
use super::packet_memory::{context, function_at, machine, regs};
use rax::config::{
    Endianness,
    HexagonIsa::{self, *},
};
use rax::isa::hexagon::{
    HexagonVcpu,
    decode::{DecodedInsn, decode},
};
use rax::smir::ir::{context::ArchRegState, types::SourceArch};
use rax::smir::optimize::OptLevel;
use rax::smir::{
    BlockResult, ExitReason, FlatMemory, HexagonLifter, LiftContext, SmirInterpreter, SmirLifter,
};
use rax::vm::vcpu::{CpuState, VCpu};
use vm_memory::{Bytes, GuestAddress};

const PROFILES: [HexagonIsa; 10] = [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69];

#[test]
fn every_control_and_gpr_field_is_checked_on_both_transfer_directions() {
    for isa in PROFILES {
        for c in 0..32_u32 {
            let present = match c {
                0..=13 => true, // C5 has opaque storage, including in C5:4.
                14..=15 => !matches!(isa, V4 | V5),
                16..=19 | 30..=31 => !matches!(isa, V4 | V5 | V55 | V60),
                _ => false,
            };
            for r in 0..32_u32 {
                for (word, pair) in [
                    (0x6a00_c000 | (c << 16) | r, false),
                    (0x6220_c000 | (r << 16) | c, false),
                    (0x6800_c000 | (c << 16) | r, true),
                    (0x6320_c000 | (r << 16) | c, true),
                ] {
                    let allowed = present && (!pair || (r | c) & 1 == 0);
                    let decoded = decode(word, None, isa);
                    assert_eq!(decoded.opcode.is_some(), allowed, "{isa:?} {word:08x}");
                    assert_eq!(
                        !matches!(decoded.insn, DecodedInsn::Unknown(_)),
                        allowed,
                        "{isa:?} {word:08x}"
                    );
                }
            }
        }
    }
}

fn rejected(word: u32) {
    for endian in [Endianness::Little, Endianness::Big] {
        // The earlier load would start an MMIO transaction if packet
        // validation happened after issue. No such exit is permitted.
        let (mut cpu, ram, mut before) = machine(0x9181_4002, 0xf000_0000, 0x1000, endian);
        before.c[20..30].fill(0x55aa_33cc);
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        let bytes = match endian {
            Endianness::Little => word.to_le_bytes(),
            Endianness::Big => word.to_be_bytes(),
        };
        ram.write_slice(&bytes, GuestAddress(0x1004)).unwrap();
        assert!(cpu.step_insn().is_err(), "{endian:?} {word:08x}");
        let after = regs(&cpu);
        assert_eq!(after.r, before.r);
        assert_eq!(after.c, before.c);
        assert_eq!(after.p, before.p);
        assert_eq!(cpu.instruction_count(), 0);
    }
    let mut lifter = HexagonLifter::new(V68);
    let mut ctx = LiftContext::new(SourceArch::Hexagon);
    assert!(
        lifter
            .lift_insn(0x1000, &word.to_le_bytes(), &mut ctx)
            .is_err(),
        "{word:08x}"
    );
}

#[test]
fn reserved_control_fields_fail_before_issue() {
    for c in 20..30 {
        rejected(0x6a00_c006 | (c << 16));
        rejected(0x6226_c000 | c);
        rejected(0x6800_c006 | (c << 16));
        rejected(0x6326_c000 | c);
    }
    for base in [0x6a00_c006, 0x6226_c000, 0x6800_c006, 0x6326_c000] {
        for bit in 5..=13 {
            rejected(base | (1 << bit));
        }
    }
    for word in [0x6800_c01f, 0x681f_c006, 0x6326_c01f, 0x633f_c000] {
        rejected(word);
    }
}

#[test]
fn opaque_c5_aliases_only_the_high_word_of_the_predicate_pair() {
    // Read C5, set C5, read C5:4, set C5:4, then read both aliases.
    let words: [u32; 6] = [
        0x6a05_c008,
        0x6222_c005,
        0x6804_c004,
        0x6320_c004,
        0x6a05_c006,
        0x6a04_c007,
    ];
    for isa in PROFILES {
        let (_, ram, mut before) = machine(words[0], 0xffff_8001, 0x1000, Endianness::Little);
        for (n, w) in words.iter().enumerate() {
            ram.write_obj(w.to_le(), GuestAddress(0x1000 + 4 * n as u64))
                .unwrap();
        }
        let mut cpu = HexagonVcpu::new(0, ram, isa, Endianness::Little);
        before.c[5] = 0x1234_5678;
        before.p = [0xa5, 0xff, 0x01, 0xfe];
        before.r[0] = 0x8000_7f81;
        before.r[2] = 0x89ab_cdef;
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        for _ in words {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        let after = regs(&cpu);
        assert_eq!(
            &after.r[4..9],
            &[
                0xfe01_ffa5,
                0x89ab_cdef,
                0xffff_8001,
                0x8000_7f81,
                0x1234_5678
            ]
        );
        assert_eq!(after.p, [0x81, 0x7f, 0x00, 0x80]);
        assert_eq!(after.c[5], 0xffff_8001);
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let f = function_at(&words, level, isa, 0x1000);
            let mut ctx = context(&before);
            let exit = SmirInterpreter::new().execute_block(
                &mut ctx,
                &mut FlatMemory::new(0x100),
                f.entry_block().unwrap(),
            );
            assert!(
                matches!(exit, BlockResult::Exit(ExitReason::Halt)),
                "{isa:?} {level:?} {exit:?}"
            );
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.r, after.r);
            assert_eq!(h.p, after.p);
            assert_eq!(h.c5, after.c[5]);
            assert_eq!(ctx.insn_count, 6);
        }
    }
}
