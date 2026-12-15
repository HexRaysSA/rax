//! V69 §§10.3 and 10.9. Only one ordinary or high duplex operand can
//! consume a prefix. Reject a bad packet before any data access or write.
use super::packet_memory::{machine, regs};
use rax::config::{
    Endianness,
    HexagonIsa::{self, *},
};
use rax::isa::hexagon::{HexagonVcpu, decode};
use rax::smir::ir::types::SourceArch;
use rax::smir::{HexagonLifter, LiftContext, SmirLifter};
use rax::vm::vcpu::{CpuState, VCpu};
use vm_memory::{Bytes, GuestAddress};

const PROFILES: [HexagonIsa; 10] = [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69];

fn reject(isa: HexagonIsa, words: &[u32]) {
    for endian in [Endianness::Little, Endianness::Big] {
        let (_, ram, mut initial) = machine(words[0], 0xf000_0000, 0x1000, endian);
        initial.r[4] = 0x1234_5678;
        for (i, w) in words.iter().enumerate() {
            let bytes = match endian {
                Endianness::Little => w.to_le_bytes(),
                Endianness::Big => w.to_be_bytes(),
            };
            ram.write_slice(&bytes, GuestAddress(0x1000 + 4 * i as u64))
                .unwrap();
        }
        let mut cpu = HexagonVcpu::new(0, ram, isa, endian);
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        let err = cpu.step_insn().expect_err(&format!("{isa:?} {words:08x?}"));
        let error = err.to_string();
        assert!(
            error.contains("extender") || error.contains("invalid Hexagon packet"),
            "{words:08x?} {error}"
        );
        let after = regs(&cpu);
        assert_eq!(cpu.instruction_count(), 0);
        assert_eq!(after.r, initial.r);
        assert_eq!(after.c, initial.c);
        assert_eq!(after.p, initial.p);
    }
    let mut lifter = HexagonLifter::new(isa);
    let mut ctx = LiftContext::new(SourceArch::Hexagon);
    let result = words.iter().enumerate().try_for_each(|(i, word)| {
        lifter
            .lift_insn(0x1000 + i as u64 * 4, &word.to_le_bytes(), &mut ctx)
            .map(|_| ())
    });
    let text = result.unwrap_err().to_string();
    assert!(
        text.contains("extender") || text.contains("guest transfer"),
        "{isa:?} {words:08x?} {text}"
    );
}

#[test]
fn no_terminal_doubled_or_unclaimed_prefix() {
    for isa in PROFILES {
        if matches!(isa, V66 | V67 | V68 | V69) {
            reject(isa, &[0x0000_4001, 0x8d00_e401]); // mask(#4,#0) has two unextendable fields
        }
        for words in [
            &[0x0000_c000][..],                       // terminal immext
            &[0x7800_4024, 0x0000_c007],              // valid earlier assignment
            &[0x0000_4001, 0x0000_4002, 0x7800_c024], // two prefixes
            &[0x0000_4001, 0x7f00_c000],              // nop
            &[0x9181_4004, 0x0000_4001, 0x7f00_c000], // earlier device read must never issue
            &[0x0000_4001, 0x6200_c000],              // G4 transfer
        ] {
            reject(isa, words);
        }
    }
}

#[test]
fn required_base_addresses_cannot_silently_use_six_bits() {
    for isa in PROFILES {
        for word in [
            0x9f01_e782, // conditional absolute, predicate off
            0x9b80_d102, // absolute-set
            0x9d83_f182, // absolute plus scaled register
        ] {
            reject(isa, &[0x7800_4024, word]);
            assert!(decode::decode(word, None, isa).opcode.is_none());
            assert!(decode::decode(word, Some(0), isa).used_ext);
        }
    }
}

#[test]
fn overlapping_base_bits_never_override_extender_data() {
    // Linked binaries can retain high base bits. The prefix wins.
    // The modifier bit here is set in the base and clear in the prefix.
    for isa in PROFILES {
        for (word, register, expected) in [
            (0x7800_c800u32, 0, 0x1234_5600u32),
            (0xb000_c800, 0, 0x1234_5605),
            (0x2401_2812, 1, 0x1234_5625), // high duplex add
        ] {
            let (_, ram, mut initial) = machine(0x0123_5158, 37, 0x1000, Endianness::Little);
            initial.r[0] = 5;
            ram.write_obj(word.to_le(), GuestAddress(0x1004)).unwrap();
            let mut cpu = HexagonVcpu::new(0, ram, isa, Endianness::Little);
            cpu.set_state(&CpuState::hexagon(initial)).unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(regs(&cpu).r[register], expected, "{isa:?} {word:#x}");
        }
    }
}

#[test]
fn register_condition_branches_have_fixed_13_bit_displacements() {
    for isa in PROFILES {
        for kind in [0x6101_c006, 0x6141_c006, 0x6181_c006, 0x61c1_c006] {
            for hint in [0, 0x1000] {
                let word = kind | hint;
                assert!(matches!(
                    decode::decode(word, None, isa).insn,
                    decode::DecodedInsn::JumpRegZero { .. }
                ));
                reject(isa, &[0x0000_4001, word]);
            }
        }
    }
}

#[test]
fn prefixes_follow_the_encoded_packet_across_retries_and_pc_wrap() {
    use rax::smir::ir::ops::{OpKind, SmirOp};
    use rax::smir::ir::types::SrcOperand;
    use rax::smir::lift::LiftError;
    fn immediate(ops: &[SmirOp]) -> u32 {
        ops.iter()
            .find_map(|op| match op.kind {
                OpKind::Mov {
                    src: SrcOperand::Imm(n),
                    ..
                } => Some(n as u32),
                _ => None,
            })
            .expect("immediate assignment")
    }

    let prefix = 0x0123_5159u32.to_le_bytes();
    let assign = 0x7800_c708u32.to_le_bytes(); // r8 = #0x38
    for isa in PROFILES {
        let mut lifter = HexagonLifter::new(isa);
        let mut ctx = LiftContext::new(SourceArch::Hexagon);
        lifter.lift_insn(0x1000, &prefix, &mut ctx).unwrap();
        let err = lifter.lift_insn(0x1008, &assign, &mut ctx).unwrap_err();
        assert!(err.to_string().contains("nonadjacent constant extender"));
        assert!(ctx.extended_imm.is_none());
        ctx.set_extended_imm(0x03ff_ffff);
        let single = lifter.lift_insn(0x1008, &assign, &mut ctx).unwrap();
        assert_eq!(immediate(&single.ops), 0x38);

        lifter.lift_insn(0xffff_fffc, &prefix, &mut ctx).unwrap();
        assert!(matches!(
            lifter.lift_insn(0, &assign[..3], &mut ctx),
            Err(LiftError::Incomplete {
                have: 3,
                need: 4,
                ..
            })
        ));
        let mut retry = LiftContext::new(SourceArch::Hexagon);
        retry.set_extended_imm(0);
        let extended = lifter.lift_insn(0, &assign, &mut retry).unwrap();
        assert_eq!(immediate(&extended.ops), 0x1234_5678);
        assert!(retry.extended_imm.is_none());
        let next = lifter.lift_insn(4, &assign, &mut ctx).unwrap();
        assert_eq!(immediate(&next.ops), 0x38);
    }
}
