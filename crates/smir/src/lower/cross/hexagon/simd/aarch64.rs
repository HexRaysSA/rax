//! AdvSIMD code of a kernel. X0 holds the frame, X16 and X17 are scratch.
use super::{Instruction, Op};
use crate::lower::CodeBuffer;

/// V8 to V15 keep values of the caller. V31 is scratch.
pub(super) const REGISTERS: [u8; 23] = [
    0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
];
const SCRATCH: u32 = 31;
const FRAME: u32 = 0;
const X16: u32 = 16;
const X17: u32 = 17;
/// Set for unsigned lanes and for the second operation of a pair.
const U: u32 = 1 << 29;

/// Encoding of a lane width in bits.
fn size(bits: u8) -> u32 {
    (bits / 8).trailing_zeros() << 22
}

fn unsigned(signed: bool) -> u32 {
    if signed { 0 } else { U }
}

/// Advanced SIMD three same, 128 bits.
fn same(opcode: u32, bits: u8) -> u32 {
    0x4e20_0400 | size(bits) | opcode << 11
}

/// Advanced SIMD two-register miscellaneous, 128 bits.
fn unary(opcode: u32, bits: u8) -> u32 {
    0x4e20_0800 | size(bits) | opcode << 12
}

/// Advanced SIMD permute, 128 bits.
fn permute(opcode: u32, bits: u8) -> u32 {
    0x4e00_0800 | size(bits) | opcode << 12
}

// The destination of these holds the mask, the second or the first input.
const BSL: u32 = 0x6e60_1c00;
const BIT: u32 = 0x6ea0_1c00;
const BIF: u32 = 0x6ee0_1c00;

struct Emitter<'a>(&'a mut CodeBuffer);

impl Emitter<'_> {
    fn word(&mut self, word: u32) {
        self.0.emit_u32(word);
    }

    fn two(&mut self, base: u32, d: u32, n: u32) {
        self.word(base | n << 5 | d);
    }

    fn three(&mut self, base: u32, d: u32, n: u32, m: u32) {
        self.word(base | m << 16 | n << 5 | d);
    }

    fn copy(&mut self, d: u32, n: u32) {
        self.three(0x4ea0_1c00, d, n, n); // ORR
    }

    fn constant(&mut self, register: u32, value: u64) {
        let mut first = true;
        for part in 0..4 {
            let half = (value >> (16 * part)) as u32 & 0xffff;
            if half != 0 || (part == 3 && first) {
                let base = if first { 0xd280_0000 } else { 0xf280_0000 };
                self.word(base | part << 21 | half << 5 | register);
                first = false;
            }
        }
    }

    /// Copy the low bits of a general register to every lane.
    fn duplicate(&mut self, bits: u8, d: u32, register: u32) {
        self.word(0x4e00_0c00 | u32::from(bits / 8) << 16 | register << 5 | d);
    }

    fn cell(&mut self, base: u32, register: u32, cell: usize) {
        self.word(base | (cell as u32) << 10 | FRAME << 5 | register);
    }

    fn select(&mut self, d: u32, mask: u32, yes: u32, no: u32) {
        if d == no {
            self.three(BIT, d, yes, mask);
        } else if d == yes {
            self.three(BIF, d, no, mask);
        } else {
            if d != mask {
                self.copy(d, mask);
            }
            self.three(BSL, d, yes, no);
        }
    }

    fn instruction(&mut self, instruction: &Instruction) {
        let d = u32::from(instruction.to);
        let [n, m, k] = instruction.from.map(u32::from);
        match instruction.op {
            Op::Load(cell) => {
                debug_assert!(cell.is_multiple_of(2));
                self.cell(0x3dc0_0000, d, cell / 2);
            }
            Op::Store(cell) => {
                debug_assert!(cell.is_multiple_of(2));
                self.cell(0x3d80_0000, n, cell / 2);
            }
            Op::Window { cell, start } => {
                self.cell(0xf940_0000, X16, start);
                self.word(0x9100_0000 | (cell as u32 % 512 * 8) << 10 | X16 << 5 | X16); // ADD
                self.word(0x9140_0000 | (cell as u32 / 512) << 10 | X16 << 5 | X16);
                self.word(0x3ce0_6800 | X16 << 16 | FRAME << 5 | d); // LDR Qd,[X0,X16]
            }
            Op::Splat(bits, cell) => {
                self.cell(0xf940_0000, X16, cell);
                self.duplicate(bits, d, X16);
            }
            Op::Repeat { bits, cell, byte } => {
                self.cell(0xf940_0000, X16, cell);
                if byte != 0 {
                    // LSR X16,X16,#(8 * byte)
                    self.two(0xd340_fc00 | u32::from(byte * 8) << 16, X16, X16);
                }
                self.duplicate(bits, d, X16);
            }
            Op::Fill(8, value) => {
                let value = value as u32 & 0xff;
                self.word(0x4f00_e400 | (value >> 5) << 16 | (value & 31) << 5 | d); // MOVI
            }
            Op::Fill(bits, value) => {
                self.constant(X16, value);
                self.duplicate(bits, d, X16);
            }
            Op::Table(bytes) => {
                let value = u128::from_le_bytes(bytes);
                self.constant(X16, value as u64);
                self.constant(X17, (value >> 64) as u64);
                self.word(0x9e67_0000 | X16 << 5 | d); // FMOV Dd,X16
                self.word(0x4e18_1c00 | X17 << 5 | d); // INS Vd.D[1],X17
            }
            Op::And => self.three(0x4e20_1c00, d, n, m),
            Op::Clear => self.three(0x4e60_1c00, d, n, m), // BIC
            Op::Or => self.three(0x4ea0_1c00, d, n, m),
            Op::Xor => self.three(0x6e20_1c00, d, n, m),
            Op::Select => self.select(d, n, m, k),
            Op::Add(bits) => self.three(same(0b10000, bits), d, n, m),
            Op::Sub(bits) => self.three(same(0b10000, bits) | U, d, n, m),
            Op::AddSat(bits, signed) => {
                self.three(same(0b00001, bits) | unsigned(signed), d, n, m);
            }
            Op::SubSat(bits, signed) => {
                self.three(same(0b00101, bits) | unsigned(signed), d, n, m);
            }
            Op::Mul(bits) => self.three(same(0b10011, bits), d, n, m),
            Op::Max(bits, signed) => self.three(same(0b01100, bits) | unsigned(signed), d, n, m),
            Op::Min(bits, signed) => self.three(same(0b01101, bits) | unsigned(signed), d, n, m),
            Op::Average {
                bits,
                signed,
                round,
            } => {
                let opcode = if round { 0b00010 } else { 0b00000 };
                self.three(same(opcode, bits) | unsigned(signed), d, n, m);
            }
            Op::HalvingSub(bits, signed) => {
                self.three(same(0b00100, bits) | unsigned(signed), d, n, m);
            }
            Op::Difference(bits, signed) => {
                self.three(same(0b01110, bits) | unsigned(signed), d, n, m);
            }
            Op::Equal(bits) => self.three(same(0b10001, bits) | U, d, n, m),
            Op::Greater(bits, signed) => {
                self.three(same(0b00110, bits) | unsigned(signed), d, n, m);
            }
            Op::Abs(bits) => self.two(unary(0b01011, bits), d, n),
            Op::CountZeros(bits) => self.two(unary(0b00100, bits) | U, d, n),
            Op::CountSigns(bits) => self.two(unary(0b00100, bits), d, n),
            Op::CountOnes => self.two(unary(0b00101, 8), d, n),
            Op::ShiftLeft(bits, count) => {
                let field = u32::from(bits + count) << 16;
                self.two(0x4f00_5400 | field, d, n);
            }
            Op::ShiftRight(bits, count, signed) => {
                let field = (2 * u32::from(bits) - u32::from(count)) << 16;
                self.two(0x4f00_0400 | unsigned(signed) | field, d, n);
            }
            Op::LeftLanes(bits, signed) => {
                self.three(same(0b01000, bits) | unsigned(signed), d, n, m);
            }
            Op::Even(bits) => self.three(permute(0b001, bits), d, n, m),
            Op::EvenPairs(bits) => self.three(permute(0b010, bits), d, n, m),
            Op::ZipLow(bits) => self.three(permute(0b011, bits), d, n, m),
            Op::Odd(bits) => self.three(permute(0b101, bits), d, n, m),
            Op::OddPairs(bits) => self.three(permute(0b110, bits), d, n, m),
            Op::ZipHigh(bits) => self.three(permute(0b111, bits), d, n, m),
            Op::Shuffle => self.three(0x4e00_0000, d, n, m), // TBL
            Op::Extract(first) => {
                self.three(0x6e00_0000 | u32::from(first) << 11, d, n, m);
            }
            Op::Products { bits, signed, high } => {
                // SMULL and SMULL2, or UMULL and UMULL2
                let base = 0x0e20_c000 | size(bits) | u32::from(high) << 30 | unsigned(signed);
                self.three(base, d, n, m);
            }
            Op::DoubledProducts { round } => {
                self.three(same(0b10110, 16) | if round { U } else { 0 }, d, n, m);
            }
            Op::PairSums(bits, signed) => {
                self.two(unary(0b00010, bits) | unsigned(signed), d, n);
            }
            Op::PackSat { bits, signed } => {
                // SQXTN or SQXTUN, with the second operand in the high half.
                let base = if signed { 0x0e21_4800 } else { 0x2e21_2800 } | size(bits);
                let low = if d == m { SCRATCH } else { d };
                self.two(base, low, n);
                self.two(base | 1 << 30, low, m);
                if low != d {
                    self.copy(d, low);
                }
            }
            Op::FloatAdd => self.three(0x4e20_d400, d, n, m), // FADD Vd.4S
            Op::FloatSub => self.three(0x4ea0_d400, d, n, m), // FSUB Vd.4S
            Op::FloatMul => self.three(0x6e20_dc00, d, n, m), // FMUL Vd.4S
            Op::FloatWiden => self.two(0x0e21_7800, d, n),    // FCVTL Vd.4S,Vn.4H
            Op::FloatNarrow => self.two(0x0e21_6800, d, n),   // FCVTN Vd.4H,Vn.4S
            Op::FloatFromWords => self.two(0x4e21_d800, d, n), // SCVTF Vd.4S
            Op::FloatToWords => self.two(0x4e21_a800, d, n),  // FCVTNS Vd.4S
            Op::LeftBy(_)
            | Op::RightBy(..)
            | Op::RightLanes(..)
            | Op::BlendOdd
            | Op::EvenProducts(_)
            | Op::MulAdd
            | Op::HighProducts(_)
            | Op::RoundedProducts => unreachable!("the builder replaces these operations"),
        }
    }
}

pub(super) fn emit(code: &mut CodeBuffer, instructions: &[Instruction], wide: bool) {
    debug_assert!(!wide);
    let mut emitter = Emitter(code);
    for instruction in instructions {
        emitter.instruction(instruction);
    }
}
