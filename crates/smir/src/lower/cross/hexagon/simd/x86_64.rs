//! AVX2 code of a kernel. RDI holds the frame, RAX is scratch. Narrow
//! kernels use the 128-bit forms of the same instructions.
use super::{Instruction, Op};
use crate::lower::CodeBuffer;

/// The System V convention has no vector registers that a leaf must keep.
pub(super) const REGISTERS: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Opcode map and mandatory prefix of a VEX instruction.
#[derive(Clone, Copy)]
struct Form {
    map: u8,
    prefix: u8,
    opcode: u8,
}

/// 0F
const fn plain(opcode: u8) -> Form {
    Form {
        map: 1,
        prefix: 0,
        opcode,
    }
}

/// 66 0F
const fn first(opcode: u8) -> Form {
    Form {
        map: 1,
        prefix: 1,
        opcode,
    }
}

/// 66 0F 38
const fn second(opcode: u8) -> Form {
    Form {
        map: 2,
        prefix: 1,
        opcode,
    }
}

/// 66 0F 3A
const fn third(opcode: u8) -> Form {
    Form {
        map: 3,
        prefix: 1,
        opcode,
    }
}

const LOAD: Form = Form {
    map: 1,
    prefix: 2,
    opcode: 0x6f,
};
const STORE: Form = Form {
    map: 1,
    prefix: 2,
    opcode: 0x7f,
};

/// Second operand of an instruction.
#[derive(Clone, Copy)]
enum Rm {
    Register(u8),
    /// Displacement from RDI.
    Frame(i32),
}

struct Emitter<'a> {
    code: &'a mut CodeBuffer,
    wide: bool,
}

fn lane(bits: u8) -> usize {
    (bits / 8).trailing_zeros() as usize
}

impl Emitter<'_> {
    fn instruction(&mut self, form: Form, w: bool, wide: bool, reg: u8, v: u8, rm: Rm) {
        let high = matches!(rm, Rm::Register(register) if register >= 8);
        self.code.emit_u8(0xc4);
        self.code
            .emit_u8(u8::from(reg < 8) << 7 | 1 << 6 | u8::from(!high) << 5 | form.map);
        self.code
            .emit_u8(u8::from(w) << 7 | (!v & 15) << 3 | u8::from(wide) << 2 | form.prefix);
        self.code.emit_u8(form.opcode);
        match rm {
            Rm::Register(register) => self.code.emit_u8(0xc0 | (reg & 7) << 3 | register & 7),
            Rm::Frame(displacement) => {
                self.code.emit_u8(0x80 | (reg & 7) << 3 | 7);
                self.code.emit_u32(displacement as u32);
            }
        }
    }

    fn three(&mut self, form: Form, d: u8, a: u8, b: u8) {
        self.instruction(form, false, self.wide, d, a, Rm::Register(b));
    }

    fn two(&mut self, form: Form, d: u8, a: u8) {
        self.three(form, d, 0, a);
    }

    fn immediate(&mut self, form: Form, d: u8, a: u8, b: u8, value: u8) {
        self.three(form, d, a, b);
        self.code.emit_u8(value);
    }

    /// Shift by a constant. The extension selects the kind of shift.
    fn shift(&mut self, opcode: u8, extension: u8, d: u8, a: u8, count: u8) {
        let form = first(opcode);
        self.instruction(form, false, self.wide, extension, d, Rm::Register(a));
        self.code.emit_u8(count);
    }

    fn general(&mut self, value: u64) {
        if let Ok(value) = u32::try_from(value) {
            self.code.emit_u8(0xb8); // MOV EAX,imm32
            self.code.emit_u32(value);
        } else {
            self.code.emit_bytes(&[0x48, 0xb8]); // MOV RAX,imm64
            self.code.emit_bytes(&value.to_le_bytes());
        }
    }

    /// Copy RAX to the low half of a register.
    fn from_general(&mut self, d: u8) {
        self.instruction(first(0x6e), true, false, d, 0, Rm::Register(0));
    }

    fn broadcast(&mut self, bits: u8, d: u8, from: Rm) {
        let opcode = [0x78, 0x79, 0x58, 0x59][lane(bits)];
        self.instruction(second(opcode), false, self.wide, d, 0, from);
    }

    fn fill(&mut self, bits: u8, d: u8, value: u64) {
        let ones = if bits == 64 {
            u64::MAX
        } else {
            (1 << bits) - 1
        };
        if value & ones == 0 {
            self.three(first(0xef), d, d, d); // VPXOR
        } else if value & ones == ones {
            self.three(first(0x76), d, d, d); // VPCMPEQD
        } else {
            self.general(value & ones);
            self.from_general(d);
            self.broadcast(bits, d, Rm::Register(d));
        }
    }

    fn table(&mut self, d: u8, bytes: [u8; 16]) {
        let value = u128::from_le_bytes(bytes);
        self.general(value as u64);
        self.from_general(d);
        self.general((value >> 64) as u64);
        self.instruction(third(0x22), true, false, d, d, Rm::Register(0)); // VPINSRQ
        self.code.emit_u8(1);
        if self.wide {
            self.instruction(third(0x38), false, true, d, d, Rm::Register(d));
            self.code.emit_u8(1); // VINSERTI128
        }
    }

    fn operation(&mut self, instruction: &Instruction) {
        let d = instruction.to;
        let [a, b, c] = instruction.from;
        let at = |cell: usize| Rm::Frame((cell * 8) as i32);
        match instruction.op {
            Op::Load(cell) => self.instruction(LOAD, false, self.wide, d, 0, at(cell)),
            Op::Store(cell) => self.instruction(STORE, false, self.wide, a, 0, at(cell)),
            Op::Window { cell, start } => {
                debug_assert!(!self.wide);
                self.code.emit_bytes(&[0x48, 0x8b, 0x87]); // MOV RAX,[RDI+disp32]
                self.code.emit_u32((start * 8) as u32);
                // VMOVDQU xmm,[RDI+RAX+disp32]
                self.code
                    .emit_bytes(&[0xc4, u8::from(d < 8) << 7 | 0x61, 0x7a, 0x6f]);
                self.code.emit_bytes(&[0x84 | (d & 7) << 3, 0x07]);
                self.code.emit_u32((cell * 8) as u32);
            }
            Op::Splat(bits, cell) => self.broadcast(bits, d, at(cell)),
            Op::Repeat { bits, cell, byte } => {
                self.broadcast(bits, d, Rm::Frame((cell * 8 + usize::from(byte)) as i32));
            }
            Op::Fill(bits, value) => self.fill(bits, d, value),
            Op::Table(bytes) => self.table(d, bytes),
            Op::And => self.three(first(0xdb), d, a, b),
            Op::Clear => self.three(first(0xdf), d, b, a),
            Op::Or => self.three(first(0xeb), d, a, b),
            Op::Xor => self.three(first(0xef), d, a, b),
            Op::Select => self.immediate(third(0x4c), d, c, b, a << 4), // VPBLENDVB
            Op::Add(bits) => {
                let opcode = [0xfc, 0xfd, 0xfe, 0xd4][lane(bits)];
                self.three(first(opcode), d, a, b);
            }
            Op::Sub(bits) => {
                let opcode = [0xf8, 0xf9, 0xfa, 0xfb][lane(bits)];
                self.three(first(opcode), d, a, b);
            }
            Op::AddSat(bits, signed) => {
                let base = if signed { 0xec } else { 0xdc };
                self.three(first(base + lane(bits) as u8), d, a, b);
            }
            Op::SubSat(bits, signed) => {
                let base = if signed { 0xe8 } else { 0xd8 };
                self.three(first(base + lane(bits) as u8), d, a, b);
            }
            Op::Mul(16) => self.three(first(0xd5), d, a, b),
            Op::Mul(32) => self.three(second(0x40), d, a, b),
            Op::Min(bits, signed) => {
                let form = match (bits, signed) {
                    (8, false) => first(0xda),
                    (16, true) => first(0xea),
                    (8, true) => second(0x38),
                    (16, false) => second(0x3a),
                    (_, true) => second(0x39),
                    (_, false) => second(0x3b),
                };
                self.three(form, d, a, b);
            }
            Op::Max(bits, signed) => {
                let form = match (bits, signed) {
                    (8, false) => first(0xde),
                    (16, true) => first(0xee),
                    (8, true) => second(0x3c),
                    (16, false) => second(0x3e),
                    (_, true) => second(0x3d),
                    (_, false) => second(0x3f),
                };
                self.three(form, d, a, b);
            }
            Op::Average {
                bits,
                signed: false,
                round: true,
            } => {
                let opcode = if bits == 8 { 0xe0 } else { 0xe3 };
                self.three(first(opcode), d, a, b);
            }
            Op::Equal(64) => self.three(second(0x29), d, a, b),
            Op::Equal(bits) => self.three(first(0x74 + lane(bits) as u8), d, a, b),
            Op::Greater(64, true) => self.three(second(0x37), d, a, b),
            Op::Greater(bits, true) => self.three(first(0x64 + lane(bits) as u8), d, a, b),
            Op::Abs(bits) => self.two(second(0x1c + lane(bits) as u8), d, a),
            Op::ShiftLeft(bits, count) => {
                self.shift(0x70 + lane(bits) as u8, 6, d, a, count);
            }
            Op::ShiftRight(bits, count, signed) => {
                let extension = if signed { 4 } else { 2 };
                self.shift(0x70 + lane(bits) as u8, extension, d, a, count);
            }
            Op::LeftBy(bits) => self.three(first(0xf0 + lane(bits) as u8), d, a, b),
            Op::RightBy(bits, signed) => {
                let base = if signed { 0xe0 } else { 0xd0 };
                self.three(first(base + lane(bits) as u8), d, a, b);
            }
            Op::LeftLanes(bits, _) => {
                let form = second(0x47);
                self.instruction(form, bits == 64, self.wide, d, a, Rm::Register(b));
            }
            Op::RightLanes(bits, signed) => {
                let form = second(if signed { 0x46 } else { 0x45 });
                self.instruction(form, bits == 64, self.wide, d, a, Rm::Register(b));
            }
            Op::ZipLow(bits) => {
                let opcode = [0x60, 0x61, 0x62, 0x6c][lane(bits)];
                self.three(first(opcode), d, a, b);
            }
            Op::ZipHigh(bits) => {
                let opcode = [0x68, 0x69, 0x6a, 0x6d][lane(bits)];
                self.three(first(opcode), d, a, b);
            }
            Op::Even(32) => self.words(d, a, b, 0x88),
            Op::Odd(32) => self.words(d, a, b, 0xdd),
            Op::BlendOdd => self.immediate(third(0x0e), d, a, b, 0xaa), // VPBLENDW
            Op::Shuffle => self.three(second(0x00), d, a, b),
            Op::Extract(first_byte) => {
                self.immediate(third(0x0f), d, b, a, first_byte); // VPALIGNR
            }
            Op::EvenProducts(signed) => {
                let form = if signed { second(0x28) } else { first(0xf4) };
                self.three(form, d, a, b);
            }
            Op::MulAdd => self.three(first(0xf5), d, a, b),
            Op::HighProducts(signed) => {
                self.three(first(if signed { 0xe5 } else { 0xe4 }), d, a, b);
            }
            Op::RoundedProducts => self.three(second(0x0b), d, a, b),
            Op::PackSat { bits, signed } => {
                let form = match (bits, signed) {
                    (8, true) => first(0x63),
                    (8, false) => first(0x67),
                    (_, true) => first(0x6b),
                    (_, false) => second(0x2b),
                };
                self.three(form, d, a, b);
            }
            Op::FloatAdd => self.three(plain(0x58), d, a, b),
            Op::FloatSub => self.three(plain(0x5c), d, a, b),
            Op::FloatMul => self.three(plain(0x59), d, a, b),
            Op::FloatWiden => {
                self.three(second(0x2b), d, a, a); // VPACKUSDW
                if self.wide {
                    // VPERMQ, the low quarters of both halves
                    self.instruction(third(0x00), true, true, d, 0, Rm::Register(d));
                    self.code.emit_u8(0x08);
                }
                self.two(second(0x13), d, d); // VCVTPH2PS
            }
            Op::FloatNarrow => {
                // VCVTPS2PH, whose destination is the second operand
                self.instruction(third(0x1d), false, self.wide, a, 0, Rm::Register(d));
                self.code.emit_u8(0);
                self.two(second(0x33), d, d); // VPMOVZXWD
            }
            Op::FloatFromWords => self.two(plain(0x5b), d, a),
            Op::FloatToWords => self.two(first(0x5b), d, a),
            Op::CountOnes
            | Op::Mul(_)
            | Op::Average { .. }
            | Op::HalvingSub(..)
            | Op::Difference(..)
            | Op::Greater(_, false)
            | Op::CountZeros(_)
            | Op::CountSigns(_)
            | Op::Even(_)
            | Op::Odd(_)
            | Op::EvenPairs(_)
            | Op::OddPairs(_)
            | Op::Products { .. }
            | Op::DoubledProducts { .. }
            | Op::PairSums(..) => unreachable!("the builder replaces these operations"),
        }
    }

    /// VSHUFPS, two words of each operand.
    fn words(&mut self, d: u8, a: u8, b: u8, selection: u8) {
        let form = Form {
            map: 1,
            prefix: 0,
            opcode: 0xc6,
        };
        self.immediate(form, d, a, b, selection);
    }
}

pub(super) fn emit(code: &mut CodeBuffer, instructions: &[Instruction], wide: bool) {
    let mut emitter = Emitter { code, wide };
    for instruction in instructions {
        emitter.operation(instruction);
    }
    if wide {
        // The caller may use the legacy encodings of the XMM registers.
        emitter.code.emit_bytes(&[0xc5, 0xf8, 0x77]); // VZEROUPPER
    }
}
