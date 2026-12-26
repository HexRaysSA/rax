//! Shifts and constants that the optimizer moves into the instruction behind
//! them.

use rax_model_riscv::{Isa, Op, Xlen, decode};

use super::asm::{addi, lui, sw};
use super::regions::compare;
use super::{DATA, config};

const VALUES: [u64; 6] = [
    0,
    1,
    0x8000_0000,
    0x7fff_ffff_ffff_ffff,
    0xffff_ffff_8765_4321,
    0x0123_4567_89ab_cdef,
];

/// `funct3` and `funct7` of ADD, SUB, XOR, OR, AND, XNOR, ORN and ANDN.
const READERS: [(u32, u32); 8] = [
    (0, 0),
    (0, 0x20),
    (4, 0),
    (6, 0),
    (7, 0),
    (4, 0x20),
    (6, 0x20),
    (7, 0x20),
];

fn register_word(word: u32, (funct3, funct7): (u32, u32), rd: u32, rs1: u32, rs2: u32) -> u32 {
    0x33 | word << 3 | rd << 7 | funct3 << 12 | rs1 << 15 | rs2 << 20 | funct7 << 25
}

/// SLLI, SRLI or SRAI, or their word forms.
fn shift_word(word: u32, funct3: u32, arithmetic: u32, rd: u32, rs1: u32, amount: u32) -> u32 {
    let funct7 = arithmetic << 30;
    0x13 | word << 3 | rd << 7 | funct3 << 12 | rs1 << 15 | amount << 20 | funct7
}

#[test]
fn shifts_in_front_of_their_only_reader_match_direct_execution() {
    let isa = Isa::rv64gc();
    for xlen in [Xlen::Rv64, Xlen::Rv32] {
        let config = config(xlen, isa);
        let is_legal = |word: &u32| decode(*word, xlen, &isa).op != Op::Illegal;
        for word in [0, 1] {
            for (funct3, arithmetic) in [(1, 0), (5, 0), (5, 1)] {
                for amount in [1, 2, 3, 4, 7, 16, 31, 32, 48, 63] {
                    let mut program = Vec::new();
                    for reader in READERS {
                        for reader_word in [0, 1] {
                            // The shifted register, its source and the operands
                            // of the reader.
                            for (shifted, source, left, right) in
                                [(7, 5, 6, 7), (7, 5, 7, 6), (5, 5, 6, 5), (5, 5, 5, 6)]
                            {
                                let sequence = [
                                    shift_word(word, funct3, arithmetic, shifted, source, amount),
                                    register_word(reader_word, reader, 8, left, right),
                                    // The shifted value ends, and the result
                                    // goes into a sum and to memory.
                                    addi(shifted, 6, 0x123),
                                    register_word(0, (0, 0), 9, 9, 8),
                                    sw(9, 1, 0),
                                    addi(5, 10, 0),
                                ];
                                if sequence.iter().all(is_legal) {
                                    program.extend(sequence);
                                }
                            }
                        }
                    }
                    if program.is_empty() {
                        continue;
                    }
                    let budget = program.len() as u64;
                    for (position, &first) in VALUES.iter().enumerate() {
                        let second = VALUES[(position + 2) % VALUES.len()];
                        compare(config, &program, budget, |cpu| {
                            cpu.set_x(1, DATA);
                            cpu.set_x(5, first);
                            cpu.set_x(6, second);
                            cpu.set_x(10, first);
                        });
                    }
                }
            }
        }
    }
}

#[test]
fn constants_in_two_steps_match_direct_execution() {
    let isa = Isa::rv64gc();
    for xlen in [Xlen::Rv64, Xlen::Rv32] {
        let config = config(xlen, isa);
        for high in [0x1000, 0x1234_5000, 0x7fff_f000, 0x8000_0000, 0xffff_f000] {
            for low in [0, 1, 0x7ff, -1, -0x800] {
                let addiw = addi(5, 5, low) | 1 << 3;
                let mut program = vec![lui(5, high), addi(5, 5, low), sw(5, 1, 0)];
                program.extend([lui(6, high), addi(7, 6, low), addi(6, 0, 1), sw(7, 1, 8)]);
                if xlen == Xlen::Rv64 {
                    program.extend([lui(5, high), addiw, sw(5, 1, 16)]);
                }
                let budget = program.len() as u64;
                compare(config, &program, budget, |cpu| cpu.set_x(1, DATA));
            }
        }
    }
}
