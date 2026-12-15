//! V68 PRM §§3.3.5, 6.1.5 and Table 8-15. It is the number of enabled
//! writes to a GPR that matters, even when both would write identical bits.
use super::packet_memory::{lifted, machine, regs};
use rax::config::Endianness;
use rax::smir::ir::context::ArchRegState;
use rax::smir::ir::memory::SmirMemory;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason};
use rax::vm::vcpu::{CpuState, VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress};

const LEVELS: [OptLevel; 3] = [OptLevel::O0, OptLevel::O1, OptLevel::O2];

fn verify(words: &[u32], p2: u8, p3: u8, expected: Option<u32>) {
    verify_at(words, p2, p3, 0x2000, expected);
}

fn verify_at(words: &[u32], p2: u8, p3: u8, address: u32, expected: Option<u32>) {
    let (mut cpu, memory, mut before) = machine(words[0], 0x2000, 0x1000, Endianness::Little);
    for (i, word) in words.iter().enumerate() {
        memory
            .write_slice(&word.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
            .unwrap();
    }
    before.r[2] = 0x2000;
    before.r[3] = 99;
    before.r[4] = address;
    before.p = [0x55, 0xaa, p2, p3];
    before.c[8] = 0x00c0_0021;
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    let exit = cpu.step_insn().unwrap();
    let case = format!("{words:08x?} p2={p2:#x} p3={p3:#x}");
    let retired = u64::from(expected.is_some());
    let pc = 0x1000 + retired * 4 * words.len() as u64;
    let mut r = before.r;
    if let Some(value) = expected {
        assert!(exit.is_none(), "{case} {exit:?}");
        r[3] = value;
    } else {
        assert!(
            matches!(exit, Some(VcpuExit::Exception(0x1d))),
            "{case} {exit:?}"
        );
    }
    let out = regs(&cpu);
    assert_eq!(cpu.current_pc(), pc, "CPU {case}");
    assert_eq!(cpu.instruction_count(), retired, "CPU {case}");
    assert_eq!(out.r, r, "CPU {case}");
    assert_eq!(out.p, before.p, "CPU {case}");
    assert_eq!(out.usr(), before.usr(), "CPU {case}");
    let mut bytes = [0; 8];
    memory.read_slice(&mut bytes, GuestAddress(0x2000)).unwrap();
    assert_eq!(bytes, [0xa5; 8], "CPU {case}");
    for level in LEVELS {
        let (state, mut mem, result) = lifted(words, &before, level);
        assert!(
            matches!(
                (expected, &result),
                (Some(_), BlockResult::Exit(ExitReason::Halt))
                    | (
                        None,
                        BlockResult::Exit(ExitReason::Interrupt { vector: 0x1d })
                    )
            ),
            "{level:?} {case} {result:?}"
        );
        let ArchRegState::Hexagon(h) = &state.arch_regs else {
            unreachable!()
        };
        assert_eq!(state.insn_count, retired, "{level:?} {case}");
        assert_eq!(state.pc, pc, "{level:?} {case}");
        assert_eq!(h.r, r, "{level:?} {case}");
        assert_eq!(h.p, before.p, "{level:?} {case}");
        assert_eq!(h.usr, before.usr(), "{level:?} {case}");
        mem.read(0x2000, &mut bytes).unwrap();
        assert_eq!(bytes, [0xa5; 8], "{level:?} {case}");
    }
}

#[test]
fn enabled_general_writes_conflict_even_when_the_values_match() {
    for words in [
        &[0x7800_4024, 0x7800_c044][..], // R4=#1, R4=#2
        &[0x7800_4024, 0x7800_c024],     // identical values
        &[0x2845_2855],                  // duplex R5=#4, R5=#5
        &[0x7800_40e3, 0xf505_c602],     // high half of R3:2
        &[0x7800_4022, 0xf505_c602],     // low half of R3:2
        &[0x7800_4101, 0x9b81_c028],     // post-increment R1
        &[0x5a00_4008, 0x7800_c0ff],     // call link and R31=#7
        &[0x7800_40ff, 0x5a00_c008],     // opposite issue order
        // A forwarded P1 is true despite an even packet-entry byte. Claim
        // R4 only at issue, in both orders relative to the constant write.
        &[0xf201_4201, 0x7800_4024, 0xfb06_e724],
        &[0xf201_4201, 0xfb06_6724, 0x7800_c024],
        &[0x7800_4083, 0x7800_40e3, 0xa184_c200], // provisional store
        &[0xf201_4200, 0x7800_4083, 0x7800_c0e3], // provisional predicate
    ] {
        verify(words, 0, 0, None);
    }
}

#[test]
fn conditional_writes_follow_the_two_predicates_in_section_6_1_5() {
    // { if (P2) R3=#4; if (P3) R3=#7 }, also with a load as the second writer.
    for p2 in [0, 1, 0xfe, 0xff] {
        for p3 in [0, 1, 0xfe, 0xff] {
            for (second, value) in [(0x7e60_c0e3, 7), (0x4184_d803, 0xa5a5_a5a5)] {
                let expected = match (p2 & 1, p3 & 1) {
                    (0, 0) => Some(99),
                    (1, 0) => Some(4),
                    (0, 1) => Some(value),
                    _ => None,
                };
                verify(&[0x7e40_4083, second], p2, p3, expected);
            }
        }
        let active = p2 & 1 != 0;
        verify(
            &[0x7e40_4083, 0x7ec0_c0e3],
            p2,
            0,
            Some(if active { 4 } else { 7 }),
        );
        verify(&[0x7e40_4083, 0x7800_c0e3], p2, 0, (!active).then_some(7));
        verify(&[0x7800_40e3, 0x7e40_c083], p2, 0, (!active).then_some(7));
    }
}

#[test]
fn overlapping_load_rejects_before_requesting_device_input_or_raising_alignment_faults() {
    for address in [0xf000_0000, 0x2001] {
        for words in [
            [0x7800_4083, 0x9184_c003], // constant; load
            [0xf505_4602, 0x9184_c003], // high half of an ALU pair; load
            [0x9181_4003, 0x9184_c003], // second load may access a device
            [0x9184_4003, 0x9181_c003], // two loads
            [0x7e40_4083, 0x4184_d803], // constant if P2; load if P3
            [0x7ec0_4083, 0x9184_c003], // constant if !P2; load
        ] {
            let p2 = if words[0] == 0x7ec0_4083 { 0xfe } else { 0xff };
            verify_at(&words, p2, 1, address, None);
        }
    }
}

#[test]
fn load_result_cannot_overwrite_its_own_address_update() {
    // V69 §§3.3.5, 6.1.5, Table 8-15. LLVM rejects these overlaps,
    // so use raw words to exercise the architectural exception.
    for words in [
        &[0x9b84_c024][..],          // R4=memw(R4++#4)
        &[0x9bc4_c024],              // R5:4=memd(R4++#8)
        &[0x9bc5_c024],              // R5:4=memd(R5++#8)
        &[0x9d84_c004],              // M0 post-increment
        &[0x9f44_c004],              // bit-reversed
        &[0x9984_c024],              // circular immediate
        &[0x9984_c204],              // circular register
        &[0x9a84_c024],              // FIFO
        &[0x9ae4_c024],              // unpack
        &[0x0000_4000, 0x9b84_d024], // absolute-set R4
        &[0x0000_4000, 0x9a85_d024], // absolute-set FIFO high half
        &[0x0000_4000, 0x9aa5_d024], // absolute-set unpack high half
        &[0x0000_4000, 0x9a80_d000], // R1:0=memb_fifo(R0=##0)
        &[0xf201_4202, 0x9b84_f424], // P2.new enables both writes
    ] {
        for address in [0x2000, 0x2001, 0xf000_0000] {
            verify_at(words, 0xfe, 0, address, None);
        }
    }
    for (word, active) in [(0x9b84_e424, 1), (0x9b84_ec24, 0)] {
        verify_at(&[word], active, 0, 0xf000_0000, None);
        verify_at(&[word], active ^ 1, 0, 0x2001, Some(99));
    }
}
