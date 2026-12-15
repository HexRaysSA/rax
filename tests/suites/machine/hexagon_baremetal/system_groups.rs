//! V69 §§2.2.3, 3.3.4, Table 10-6 and the revision-specific barrier notes.
//! The manual leaves invalid grouping undefined. RAX rejects it before issue.
use super::packet_memory::{machine, regs};
use rax::config::{
    Endianness,
    HexagonIsa::{self, *},
};
use rax::isa::hexagon::HexagonVcpu;
use rax::smir::ir::types::SourceArch;
use rax::smir::{HexagonLifter, LiftContext, SmirLifter};
use rax::vm::vcpu::{CpuState, VCpu};
use vm_memory::{Bytes, GuestAddress};

const ADD: u32 = 0xf305_c406; // r6=add(r5,r4)
const ASL: u32 = 0x8c02_c446; // r6=asl(r2,#4)
const FP: u32 = 0xeb02_c306; // r6=sfadd(r2,r3)
const STORE: u32 = 0xa181_c200; // memw(r1)=r2
const LOAD: u32 = 0x9181_c006; // r6=memw(r1)

fn check(isa: HexagonIsa, packet: &[u32], legal: bool) {
    // All literals carry parse 11. Clear bit 15 on every non-final word.
    let mut words = packet.to_vec();
    for word in &mut words[..packet.len() - 1] {
        *word &= !0x8000;
    }
    let label = format!("{isa:?} {words:08x?}");
    for endian in [Endianness::Little, Endianness::Big] {
        // Even a first-word load or store to an MMIO address must be silent
        // when a later word invalidates the packet.
        for address in [0x2000, 0x8000] {
            if legal && address != 0x2000 {
                continue;
            }
            let (_, mem, mut before) = machine(words[0], address, 0x1000, endian);
            for (i, word) in words.iter().enumerate().skip(1) {
                let bytes = match endian {
                    Endianness::Little => word.to_le_bytes(),
                    Endianness::Big => word.to_be_bytes(),
                };
                mem.write_slice(&bytes, GuestAddress(0x1000 + 4 * i as u64))
                    .unwrap();
            }
            before.r[4] = 0x0040_0000;
            before.r[5] = 0x2008;
            let mut cpu = HexagonVcpu::new(0, mem.clone(), isa, endian);
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            let step = cpu.step_insn();
            let after = regs(&cpu);
            if legal {
                assert!(matches!(step, Ok(None)), "{label} {step:?}");
                assert_eq!(cpu.instruction_count(), 1, "{label}");
                assert_eq!(after.pc(), 0x1000 + 4 * words.len() as u32, "{label}");
                if packet.contains(&ADD) {
                    assert_eq!(after.r[6], 0x0040_2008, "{label}");
                }
            } else {
                assert!(
                    step.is_err_and(|e| e.to_string().contains("invalid Hexagon packet")),
                    "{label} {endian:?} {address:#x}"
                );
                assert_eq!(cpu.instruction_count(), 0, "{label}");
                assert_eq!(after.c, before.c, "{label}");
                assert_eq!(after.r, before.r, "{label}");
                assert_eq!(after.p, before.p, "{label}");
                let mut bytes = [0; 32];
                mem.read_slice(&mut bytes, GuestAddress(0x2000)).unwrap();
                assert_eq!(bytes, [0xa5; 32], "{label}");
            }
        }
    }
    let mut lifter = HexagonLifter::new(isa);
    let mut ctx = LiftContext::new(SourceArch::Hexagon);
    let lifted = words.iter().enumerate().try_for_each(|(i, word)| {
        lifter
            .lift_insn(0x1000 + 4 * i as u64, &word.to_le_bytes(), &mut ctx)
            .map(|_| ())
    });
    assert_eq!(lifted.is_ok(), legal, "{label} {lifted:?}");
}

#[test]
fn solo_instructions_exclude_companions_in_either_order_and_extenders() {
    // pause, isync, icinva, syncht, release, store-release word/doubleword.
    for solo in [
        0x5440_c100,
        0x57c0_c002,
        0x56c1_c000,
        0xa840_c000,
        0xa0e1_c00c,
        0xa0e1_c02c,
        0xa0a1_c228,
        0xa0a1_c208,
        0xa0e1_c228,
        0xa0e1_c208,
    ] {
        check(V69, &[solo], true);
        for prefix in [ADD, STORE, LOAD, 0x0002_cd15] {
            check(V69, &[prefix, solo], false);
        }
        check(V69, &[solo, ADD], false);
    }
}

#[test]
fn barrier_is_solo_from_v65() {
    const BARRIER: u32 = 0xa800_c000;
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        let early = matches!(isa, V4 | V5 | V55 | V60 | V62);
        check(isa, &[BARRIER], true);
        check(isa, &[ADD, BARRIER], early);
        check(isa, &[ASL, BARRIER], early);
        check(isa, &[STORE, BARRIER], false);
        check(isa, &[BARRIER, ADD], false);
    }
}

#[test]
fn prefetch_and_locked_allow_only_alu32_and_non_fp_xtype() {
    for last in [0xa601_c200, 0xa681_c200, 0x9201_c004] {
        for first in [ADD, ASL, 0xd600_c006, 0xe8a2_c466] {
            check(V68, &[first, last], true);
        }
        for first in [FP, LOAD, STORE, 0x0002_cd15] {
            check(V68, &[first, last], false);
        }
        check(V68, &[last, ADD], false);
        check(V68, &[0xf307_c806, 0xf30b_cc0a, 0xd30a_cce8, last], false);
        check(V68, &[0xf307_c806, 0xf30b_cc0a, 0xf30f_d00e, last], true);
    }
}

#[test]
fn cache_line_ops_reserve_slot_zero_and_restrict_slot_one() {
    for last in [0xa001_c000, 0xa021_c000, 0xa041_c000, 0xa0c1_c000] {
        for first in [ADD, ASL, FP] {
            check(V69, &[first, last], true);
        }
        for first in [LOAD, STORE, 0x0002_cd15] {
            check(V69, &[first, last], false);
        }
        check(V69, &[last, ADD], false);
        check(V69, &[0xf307_c806, 0xf30b_cc0a, 0xd30a_cce8, last], false);
        check(V69, &[0xf307_c806, 0xf30b_cc0a, 0xf30f_d00e, last], true);
    }
}

#[test]
fn load_acquire_uses_slot_zero_but_allows_slot_one_memory() {
    for aq in [0x9201_c800, 0x9201_d800] {
        for first in [ADD, 0x9185_c006, 0xa185_c200] {
            check(V68, &[first, aq], true);
        }
        check(V68, &[aq, ADD], false);
        check(V68, &[0x0002_cd15, aq], false);
    }
}

#[test]
fn usr_writes_exclude_fp_in_either_order_including_control_pairs() {
    for transfer in [0x6224_c008, 0x6324_c008] {
        check(V68, &[transfer, FP], false);
        check(V68, &[FP, transfer], false);
        for companion in [ADD, 0xd600_c006, 0xe8a2_c466] {
            check(V68, &[transfer, companion], true);
        }
    }
    check(V68, &[0x6a08_c007, FP], true); // r7=usr
}

#[test]
fn whole_usr_writes_exclude_field_writers_before_any_access() {
    const SAT: u32 = 0xf643_c702; // r2=add(r3,r7):sat
    for transfer in [0x6224_c008, 0x6324_c008] {
        // OVF, loop0 and sp1loop0. A non-saturating input does not make
        // the grouping legal. Check an earlier load to RAM or MMIO too.
        for companion in [SAT, 0x6900_c003, 0x69a0_c003] {
            check(V69, &[transfer, companion], false);
            check(V69, &[companion, transfer], false);
            check(V69, &[LOAD, transfer, companion], false);
        }
    }
    check(V69, &[0x6a08_c007, SAT], true);
    check(V69, &[0xf643_c706, SAT], true);
}
