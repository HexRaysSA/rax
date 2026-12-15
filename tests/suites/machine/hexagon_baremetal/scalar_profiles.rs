//! First scalar instruction revisions. Sample words were assembled for
//! each CPU with LLVM 7.1.0 (V4–V55) and 22.1.8 (V60+, including +audio).

use super::packet_memory::{machine, regs};
use rax::config::{Endianness, HexagonIsa};
use rax::isa::hexagon::{HexagonVcpu, decode};
use rax::smir::ir::types::SourceArch;
use rax::smir::{HexagonLifter, LiftContext, SmirLifter};
use rax::vm::vcpu::{CpuState, VCpu};
use vm_memory::{Bytes, GuestAddress};

const PROFILES: [(HexagonIsa, u16); 10] = {
    use HexagonIsa::*;
    [
        (V4, 4),
        (V5, 5),
        (V55, 55),
        (V60, 60),
        (V62, 62),
        (V65, 65),
        (V66, 66),
        (V67, 67),
        (V68, 68),
        (V69, 69),
    ]
};

#[test]
fn scalar_revision_boundaries_agree_across_decode_execute_and_lift() {
    for (first, word) in [
        (4, 0xf301_c200u32), // r0=add(r1,r2)
        (5, 0x8862_c060),    // r0=popcount(r3:2)
        (5, 0xeb01_c200),    // r0=sfadd(r1,r2)
        (55, 0xeaa2_c420),   // r1:0,p1=vacsh(r3:2,r5:4)
        (60, 0x8c01_c360),   // r0=rol(r1,#3)
        (62, 0xeae4_c220),   // r1:0,p1=vminub(r3:2,r5:4)
        (65, 0xd202_e421),   // p1=!any8(vcmpb.eq(r3:2,r5:4))
        (66, 0xe802_c460),   // r1:0=dfadd(r3:2,r5:4)
        (67, 0xe8a2_c460),   // r1:0=dfmpyll(r3:2,r5:4)
        (67, 0x88c1_c5a0),   // r0=clip(r1,#5)
        (68, 0x9201_c800),   // r0=memw_aq(r1)
        (73, 0x52df_c000),   // jumprh r31
        (73, 0x50df_c000),   // callrh r31
    ] {
        for (isa, version) in PROFILES {
            let enabled = version >= first;
            let name = format!("{isa:?} {word:#010x}");
            assert_eq!(
                decode::decode(word, None, isa).opcode.is_some(),
                enabled,
                "{name}"
            );
            let (_, mem, before) = machine(word, 0x2000, 0x1000, Endianness::Little);
            let mut cpu = HexagonVcpu::new(0, mem, isa, Endianness::Little);
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            let step = cpu.step_insn();
            let after = regs(&cpu);
            if enabled {
                assert!(matches!(step, Ok(None)), "{name}: {step:?}");
                assert_eq!(after.pc(), 0x1004, "{name}");
                assert_eq!(cpu.instruction_count(), 1);
            } else {
                let reason = step.unwrap_err().to_string();
                assert!(
                    reason.contains(&format!("requires V{first}")),
                    "{name}: {reason}"
                );
                assert_eq!(after.pc(), before.pc());
                assert_eq!(after.r, before.r);
                assert_eq!(after.p, before.p);
                assert_eq!(after.c, before.c);
                assert_eq!(cpu.instruction_count(), 0);
            }
            let lifted = HexagonLifter::new(isa).lift_insn(
                0x1000,
                &word.to_le_bytes(),
                &mut LiftContext::new(SourceArch::Hexagon),
            );
            assert_eq!(lifted.is_ok(), enabled, "{name} {lifted:?}");
        }
    }
}

#[test]
fn unavailable_scalar_word_rejects_before_earlier_io_or_ram_publication() {
    // { r0=sfadd(r1,r2); memw(r1)=r2 }. Reverse the binary issue order
    // to check that profile rejection also precedes an unmapped store.
    for address in [0x2000, 0x8000] {
        for endian in [Endianness::Little, Endianness::Big] {
            let (_, mem, before) = machine(0xa181_4200, address, 0x1000, endian);
            let word = 0xeb01_c200u32;
            let bytes = match endian {
                Endianness::Little => word.to_le_bytes(),
                Endianness::Big => word.to_be_bytes(),
            };
            mem.write_slice(&bytes, GuestAddress(0x1004)).unwrap();
            let mut cpu = HexagonVcpu::new(0, mem.clone(), HexagonIsa::V4, endian);
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            let message = cpu.step_insn().unwrap_err().to_string();
            assert!(message.contains("requires V5"), "{message}");
            assert_eq!(cpu.instruction_count(), 0);
            let after = regs(&cpu);
            assert_eq!(after.r, before.r);
            assert_eq!(after.c, before.c);
            let mut bytes = [0; 32];
            mem.read_slice(&mut bytes, GuestAddress(0x2000)).unwrap();
            assert_eq!(bytes, [0xa5; 32]);
        }
    }
}

#[test]
fn unavailable_word_delivers_the_hvm_invalid_instruction_at_packet_start() {
    // HVM Table 5-3 and V68 Table 8-15. An unavailable second word must
    // save the packet PC, roll back R4 and leave the packet unretired.
    for (isa, unavailable) in [
        (HexagonIsa::V4, 0xeb01_c200u32), // sfadd
        (HexagonIsa::V65, 0xe802_c460),   // dfadd
        (HexagonIsa::V69, 0x50df_c000),   // callrh
        (HexagonIsa::V69, 0x6a14_c006),   // reserved C20
        (HexagonIsa::V68, 0x6320_c01c),   // reserved C29:28
        (HexagonIsa::V68, 0x681f_c006),   // odd control pair
        (HexagonIsa::V5, 0x6220_c020),    // reserved bit in Cd=Rs
    ] {
        let (_, mem, mut before) = machine(0x5480_c008, 0, 0x1000, Endianness::Little);
        before.r[0] = 0x1800;
        before.r[4] = 0x4455_6677;
        for (addr, word) in [
            (0x1004, 0x7800_4024), // r4=#1
            (0x1008, unavailable),
            (0x1808, 0x5480_c218), // vmgetregs
        ] {
            mem.write_slice(&word.to_le_bytes(), GuestAddress(addr))
                .unwrap();
        }
        let mut cpu = HexagonVcpu::new_hvm(0, mem, isa, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        for next in [0x1004, 0x1808, 0x180c] {
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(cpu.current_pc(), next);
            assert_eq!(regs(&cpu).r[4], before.r[4]);
        }
        assert_eq!(&regs(&cpu).r[..2], &[0x1004, 0x15]);
        assert_eq!(cpu.instruction_count(), 2);
    }
}

#[test]
fn old_predicate_jump_bit_never_changes_the_target_or_condition() {
    // V5x pp.239 and 248 mark bit 12 unused for these forms. V60+
    // assigns it a direction prediction. Neither changes the result.
    for (isa, _) in PROFILES {
        for p2 in [0, 1, 0xfe, 0xff] {
            for hint in [0, 1 << 12] {
                for (opcode, sense, target) in [
                    (0x5c00_c208u32, true, 0x1010),
                    (0x5c20_c208, false, 0x1010),
                    (0x535f_c200, true, 0x1040),
                    (0x537f_c200, false, 0x1040),
                ] {
                    let word = opcode | hint;
                    let (_, mem, mut before) = machine(word, 0, 0x1000, Endianness::Little);
                    before.p[2] = p2;
                    before.r[31] = 0x1040;
                    let mut cpu = HexagonVcpu::new(0, mem, isa, Endianness::Little);
                    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                    assert!(cpu.step_insn().unwrap().is_none());
                    let take = sense == (p2 & 1 != 0);
                    assert_eq!(
                        cpu.current_pc(),
                        if take { target } else { 0x1004 },
                        "{isa:?} {word:#x}"
                    );
                    assert_eq!(regs(&cpu).r, before.r);
                }
            }
        }
    }
}
