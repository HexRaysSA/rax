//! A memory access that faults leaves the registers and the memory of its
//! instruction unchanged. Registers have to keep their values, because a fault
//! restores the state before the instruction (Intel SDM Vol. 3A, 7.5). Memory
//! keeps its contents by the choice that `vector_memory` describes.

use rax_state::snapshot::Registers;
use vm_memory::{Bytes, GuestAddress};

use super::lifted::tests::{cpu, raises};

/// End of the memory of the test CPU.
const END: u64 = 0x1_0000;
/// Bytes in front of [`END`] that a test compares.
const AREA: usize = 0x80;
/// Address of the first instruction, and the bytes between two of them.
const CODE: u64 = 0x8000;
const SLOT: usize = 16;
/// Instructions that share one CPU and its memory.
const SHARED: usize = 0x700;
/// Bytes of the operand in front of the end of the memory.
const PRESENT: [u64; 10] = [1, 4, 8, 12, 16, 24, 32, 40, 48, 60];
const ALL_MASKED: u32 = 0x1F80;
const UNDEFINED: u8 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Encoding {
    Legacy,
    Vex,
    Evex,
}

/// Whether an instruction may complete in parts, or is none of the vector
/// instructions.
fn is_exempt(encoding: Encoding, map: u8, opcode: u8) -> bool {
    match (encoding, map) {
        // The other opcodes behind 0F have no vector operand, or save and
        // restore an area piece by piece.
        (Encoding::Legacy, 1) => !matches!(
            opcode,
            0x10..=0x17 | 0x28..=0x2F | 0x50..=0x7F | 0xC2 | 0xC4..=0xC6 | 0xD0..=0xFE
        ),
        // Gather and scatter record the completed elements in the mask.
        (Encoding::Vex, 2) => matches!(opcode, 0x90..=0x93),
        (Encoding::Evex, 2) => {
            matches!(opcode, 0x90..=0x93 | 0xA0..=0xA3 | 0xC6 | 0xC7)
        }
        _ => false,
    }
}

/// Legacy and VEX instructions with the memory operand `[rbx]`, two values of
/// ModRM.reg, and an immediate operand.
fn legacy_and_vex_instructions(instructions: &mut Vec<Vec<u8>>) {
    for index in 0..4 * 256 * 2 * 8 * 3 {
        let prefix = (index & 3) as u8;
        let opcode = (index >> 2) as u8;
        let wide = (index >> 10 & 1) as u8;
        let reg = (index >> 11 & 7) as u8;
        let map = (index >> 14) as u8 + 1;
        // Opcodes whose ModRM.reg field extends the opcode need every value.
        if reg > 1 && !(map == 1 && matches!(opcode, 0x71..=0x73)) {
            continue;
        }
        let modrm = reg << 3 | 3;

        if !is_exempt(Encoding::Legacy, map, opcode) {
            let mut insn: Vec<u8> = Vec::new();
            insn.extend([None, Some(0x66), Some(0xF3), Some(0xF2)][usize::from(prefix)]);
            insn.extend([0x40 | wide << 3, 0x0F]);
            insn.extend([None, None, Some(0x38), Some(0x3A)][usize::from(map)]);
            insn.extend([opcode, modrm, 0x01]);
            instructions.push(insn);
        }
        if is_exempt(Encoding::Vex, map, opcode) {
            continue;
        }
        for length in 0..2 {
            for vvvv in [0xF, 0xD] {
                instructions.push(vec![
                    0xC4,
                    0xE0 | map,
                    wide << 7 | vvvv << 3 | length << 2 | prefix,
                    opcode,
                    modrm,
                    0x01,
                ]);
            }
        }
    }
}

/// EVEX instructions with the memory operand `[rbx]`, without a mask and with
/// all elements selected by a mask, and an immediate operand.
fn evex_instructions(instructions: &mut Vec<Vec<u8>>) {
    for index in 0..4 * 256 * 2 * 2 * 2 * 5 * 3 {
        let prefix = (index & 3) as u8;
        let opcode = (index >> 2) as u8;
        let wide = (index >> 10 & 1) as u8;
        let mask = (index >> 11 & 1) as u8;
        let vvvv = [0xF, 0xD][index >> 12 & 1];
        let map = [1, 2, 3, 5, 6][(index >> 13) % 5];
        let length = ((index >> 13) / 5) as u8;
        if is_exempt(Encoding::Evex, map, opcode) {
            continue;
        }
        instructions.push(vec![
            0x62,
            0xF0 | map,
            wide << 7 | vvvv << 3 | 4 | prefix,
            length << 5 | 8 | mask,
            opcode,
            0x0B,
            0x01,
        ]);
    }
}

/// Registers with different contents.
fn initial_registers() -> Registers {
    let mut registers = Registers {
        rax: 0x1111,
        rcx: 0x2222,
        rdx: 0x3333,
        rsp: 0x7000,
        ..Registers::default()
    };
    for register in 0..3 {
        let value = |word: u64| 0x8182_8384_8586_8788 ^ word << 40 ^ register as u64;
        registers.xmm[register] = [value(1), value(2)];
        registers.ymm_high[register] = [value(3), value(4)];
        registers.zmm_high[register] = [value(5), value(6), value(7), value(8)];
        registers.mm[register] = value(9);
    }
    registers.k[1] = u64::MAX;
    registers
}

/// The registers that the instructions of the test use.
fn contents(registers: &Registers) -> impl PartialEq + use<> {
    let general = [
        registers.rax,
        registers.rbx,
        registers.rcx,
        registers.rdx,
        registers.rsi,
        registers.rdi,
        registers.rsp,
        registers.rip,
        registers.rflags,
    ];
    let vectors = (registers.xmm, registers.ymm_high, registers.zmm_high);
    (general, vectors, registers.k, registers.mm)
}

/// MOVDDUP to an XMM register reads one quadword. The longer forms read as many
/// bytes as their registers have (Intel SDM Vol. 2B, MOVDDUP).
#[test]
fn movddup_to_an_xmm_register_reads_64_bits() {
    // The operand is [rbx].
    for (insn, length) in [
        (&[0xF2, 0x0F, 0x12, 0x0B][..], 8),
        (&[0xC5, 0xFB, 0x12, 0x0B], 8),
        (&[0xC5, 0xFF, 0x12, 0x0B], 32),
        (&[0x62, 0xF1, 0xFF, 0x08, 0x12, 0x0B], 8),
        (&[0x62, 0xF1, 0xFF, 0x28, 0x12, 0x0B], 32),
        (&[0x62, 0xF1, 0xFF, 0x48, 0x12, 0x0B], 64),
    ] {
        for (present, completes) in [(length, true), (length - 1, false)] {
            let (mut cpu, memory) = cpu(insn);
            let value = 0x0102_0304_0506_0708u64;
            let start = GuestAddress(END - length);
            memory.write_obj(value, start).unwrap();
            cpu.regs.rbx = END - present;
            let label = format!("{insn:02x?} {present} bytes");
            assert_eq!(cpu.step().is_ok(), completes, "{label}");
            if completes {
                assert_eq!(cpu.regs.xmm[1], [value; 2], "{label}");
            }
        }
    }
}

#[test]
fn a_faulting_access_changes_nothing() {
    let mut instructions = Vec::new();
    legacy_and_vex_instructions(&mut instructions);
    evex_instructions(&mut instructions);

    let area = GuestAddress(END - AREA as u64);
    let initial = initial_registers();
    let mut faults = 0;
    let mut failures = Vec::new();
    for shared in instructions.chunks(SHARED) {
        let (mut cpu, memory) = cpu(&[]);
        for (index, insn) in shared.iter().enumerate() {
            let code = CODE + (index * SLOT) as u64;
            memory.write_slice(insn, GuestAddress(code)).unwrap();
            for present in PRESENT {
                cpu.regs = initial.clone();
                cpu.regs.rip = code;
                cpu.regs.rbx = END - present;
                cpu.regs.rdi = END - present;
                cpu.mxcsr = ALL_MASKED;
                memory.write_slice(&[0x5A; AREA], area).unwrap();
                let before = contents(&cpu.regs);

                let result = cpu.step().map(|_| ());
                if result.is_ok() {
                    continue;
                }
                let mut bytes = [0; AREA];
                memory.read_slice(&mut bytes, area).unwrap();
                if contents(&cpu.regs) != before || cpu.mxcsr != ALL_MASKED {
                    failures.push(format!("{insn:02x?} changes registers, {present} bytes"));
                    break;
                }
                if bytes != [0x5A; AREA] {
                    failures.push(format!("{insn:02x?} changes memory, {present} bytes"));
                    break;
                }
                // The address of an undefined instruction does not matter.
                if raises(&result, UNDEFINED) {
                    break;
                }
                faults += 1;
            }
        }
    }
    assert!(failures.is_empty(), "{} {failures:#?}", failures.len());
    assert!(faults > 10_000, "{faults}");
}
