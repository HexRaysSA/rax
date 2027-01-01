//! AVX2, AVX-512 and SSE4.2 code of a kernel. RDI holds the frame, RAX and the
//! mask register K1 are scratch. Blocks of 128 bits use the short forms of the
//! AVX2 instructions, or their legacy forms on a host without AVX2.
use super::{Guest, Hosts, Instruction, Machine, Op, Place};
use crate::lower::CodeBuffer;
use encoding::{
    FRAME, Form, LOAD, REPEAT_WORD, Rm, STORE, evex, first, legacy, plain, second, third, vex,
};

mod encoding;
mod long;

/// The System V convention has no vector registers that a leaf must keep.
pub(super) const REGISTERS: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

struct Emitter<'a> {
    code: &'a mut CodeBuffer,
    machine: Machine,
    /// Frame cells of a block.
    size: usize,
    hosts: Hosts<'a>,
    /// Whether SSE lacks an instruction.
    is_incomplete: bool,
}

fn lane(bits: u8) -> usize {
    (bits / 8).trailing_zeros() as usize
}

/// Address of a frame cell.
fn at(cell: usize) -> Rm {
    Rm::Memory(FRAME, (cell * 8) as i32)
}

/// The operand of an operation on blocks of so many cells that can come from
/// the frame. SSE instructions would need aligned blocks.
pub(super) fn memory_operand(op: Op, size: usize, machine: Machine) -> Option<usize> {
    if machine == Machine::Sse {
        return None;
    }
    if size == 8
        && let Some(special) = long::memory_operand(op)
    {
        return special;
    }
    match op {
        Op::Clear
        | Op::Abs(_)
        | Op::Exchange(_)
        | Op::Deal
        | Op::Extract(_)
        | Op::FloatFromWords
        | Op::FloatToWords => Some(0),
        Op::Select
        | Op::LeftLanes(..)
        | Op::RightLanes(..)
        | Op::Sub(_)
        | Op::SubSat(..)
        | Op::Greater(..)
        | Op::ZipLow(_)
        | Op::ZipHigh(_)
        | Op::Even(_)
        | Op::Odd(_)
        | Op::Parts(_)
        | Op::BlendOdd
        | Op::Shuffle
        | Op::PackSat { .. }
        | Op::FloatAdd
        | Op::FloatSub
        | Op::FloatMul => Some(1),
        op => commutes(op).then_some(1),
    }
}

/// The operand whose register an SSE instruction overwrites with the result, unless it
/// has only one or can take either of two.
pub(super) fn overwritten_operand(op: Op, machine: Machine) -> Option<usize> {
    if machine != Machine::Sse || commutes(op) {
        return None;
    }
    match op {
        Op::Clear | Op::Extract(_) | Op::FirstWord => Some(1),
        Op::Sub(_)
        | Op::SubSat(..)
        | Op::Greater(..)
        | Op::ShiftLeft(..)
        | Op::ShiftRight(..)
        | Op::LeftBy(_)
        | Op::RightBy(..)
        | Op::ZipLow(_)
        | Op::ZipHigh(_)
        | Op::Even(_)
        | Op::Odd(_)
        | Op::BlendOdd
        | Op::Shuffle
        | Op::PackSat { .. }
        | Op::FloatAdd
        | Op::FloatSub
        | Op::FloatMul => Some(0),
        _ => None,
    }
}

/// Whether the first two operands can change their places.
pub(super) fn commutes(op: Op) -> bool {
    matches!(
        op,
        Op::And
            | Op::Or
            | Op::Xor
            | Op::Add(_)
            | Op::AddSat(..)
            | Op::Mul(_)
            | Op::Min(..)
            | Op::Max(..)
            | Op::Average { .. }
            | Op::Equal(_)
            | Op::Common(_)
            | Op::EvenProducts(_)
            | Op::MulAdd
            | Op::HighProducts(_)
            | Op::RoundedProducts
    )
}

impl Emitter<'_> {
    fn instruction(&mut self, form: Form, reg: u8, v: u8, rm: Rm) {
        self.encode(form, reg, v, rm, None);
    }

    fn immediate(&mut self, form: Form, reg: u8, v: u8, rm: Rm, value: u8) {
        self.encode(form, reg, v, rm, Some(value));
    }

    fn encode(&mut self, form: Form, reg: u8, v: u8, rm: Rm, value: Option<u8>) {
        if self.size == 2 {
            return self.short(form, reg, v, rm, value);
        }
        if self.size == 8 {
            evex(self.code, form, 0, reg, v, rm, 64);
        } else {
            vex(self.code, form, true, reg, v, rm);
        }
        if let Some(value) = value {
            self.code.emit_u8(value);
        }
    }

    /// An instruction with registers of 128 bits.
    fn short(&mut self, form: Form, reg: u8, v: u8, rm: Rm, value: Option<u8>) {
        if self.machine == Machine::Sse {
            self.is_incomplete |= legacy(self.code, form, reg, v, rm, value).is_none();
            return;
        }
        vex(self.code, form, false, reg, v, rm);
        if let Some(value) = value {
            self.code.emit_u8(value);
        }
    }

    /// Shift by a constant. The extension selects the kind of shift.
    fn shift(&mut self, bits: u8, extension: u8, d: u8, a: u8, count: u8) {
        let form = first(0x70 + lane(bits) as u8);
        self.immediate(form, extension, d, Rm::Register(a), count);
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
        self.short(first(0x6e).with_w(), d, 0, Rm::Register(0), None);
    }

    /// The lowest lane of `d` in all lanes, without another register.
    fn repeat_lowest(&mut self, bits: u8, d: u8) {
        let same = Rm::Register(d);
        if bits == 8 {
            self.instruction(first(0x60), d, d, same); // PUNPCKLBW
        }
        if bits <= 16 {
            // PSHUFLW and PUNPCKLQDQ
            self.immediate(REPEAT_WORD, d, 0, same, 0);
            self.instruction(first(0x6c), d, d, same);
        } else {
            let order = if bits == 32 { 0x00 } else { 0x44 };
            self.immediate(first(0x70), d, 0, same, order); // PSHUFD
        }
    }

    fn broadcast(&mut self, bits: u8, d: u8, from: Rm) {
        if self.machine == Machine::Sse {
            if !matches!(from, Rm::Register(register) if register == d) {
                // MOVD or MOVQ. A lane is in a cell of the frame, or in a line of them.
                let load = first(0x6e);
                let load = if bits == 64 { load.with_w() } else { load };
                self.instruction(load, d, 0, from);
            }
            return self.repeat_lowest(bits, d);
        }
        let form = second([0x78, 0x79, 0x58, 0x59][lane(bits)]).long_w(bits == 64);
        if self.size == 8 {
            evex(self.code, form, 0, d, 0, from, i32::from(bits / 8));
        } else {
            self.instruction(form, d, 0, from);
        }
    }

    /// The same 128 bits in all parts, with VBROADCASTI128 or VBROADCASTI32X4.
    fn broadcast_part(&mut self, d: u8, from: Rm) {
        let form = second(0x5a);
        match self.size {
            2 => self.instruction(LOAD, d, 0, from),
            4 => vex(self.code, form, true, d, 0, from),
            _ => evex(self.code, form, 0, d, 0, from, 16),
        }
    }

    /// Address in the frame with a byte offset from the cell `start`.
    fn window(&mut self, cell: usize, start: usize) -> Rm {
        self.code.emit_bytes(&[0x48, 0x8b, 0x87]); // MOV RAX,[RDI+disp32]
        self.code.emit_u32((start * 8) as u32);
        Rm::Indexed((cell * 8) as i32)
    }

    fn fill(&mut self, bits: u8, d: u8, value: u64) {
        let ones = u64::MAX >> (64 - bits);
        if value & ones == 0 {
            self.instruction(first(0xef), d, d, Rm::Register(d)); // VPXOR
        } else if value & ones == ones {
            self.instruction(first(0x76), d, d, Rm::Register(d)); // VPCMPEQD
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
        // VPINSRQ
        self.short(third(0x22).with_w(), d, d, Rm::Register(0), Some(1));
        let same = Rm::Register(d);
        match self.size {
            2 => {}
            4 => self.immediate(third(0x38), d, d, same, 1), // VINSERTI128
            _ => self.immediate(third(0x43), d, d, same, 0), // VSHUFI32X4
        }
    }

    fn operand(&self, instruction: &Instruction, index: usize) -> Rm {
        match instruction.from[index] {
            Place::Register(register) => Rm::Register(register),
            Place::Cell(cell) => at(cell),
        }
    }

    fn guest(&self, guest: Guest) -> Rm {
        let base = self.hosts.register(guest.host);
        Rm::Memory(base, i32::from(guest.cell) * 8)
    }

    fn operation(&mut self, instruction: &Instruction) {
        if self.size == 8 && self.long_operation(instruction) {
            return;
        }
        let d = instruction.to;
        let [a, b, c] = instruction.registers();
        // The operands that can be in the frame.
        let unary = self.operand(instruction, 0);
        let binary = self.operand(instruction, 1);
        match instruction.op {
            Op::Fetch(from) => self.instruction(LOAD, d, 0, self.guest(from)),
            Op::Write(to) => self.instruction(STORE, a, 0, self.guest(to)),
            Op::Load(cell) => self.instruction(LOAD, d, 0, at(cell)),
            Op::Store(cell) => self.instruction(STORE, a, 0, at(cell)),
            Op::Window { cell, start } => {
                let from = self.window(cell, start);
                self.instruction(LOAD, d, 0, from);
            }
            Op::LoadPart(cell) => self.broadcast_part(d, at(cell)),
            Op::WindowPart { cell, start } => {
                let from = self.window(cell, start);
                self.broadcast_part(d, from);
            }
            Op::LoadExtended { bits, signed, cell } => {
                // VPMOVSXBW, VPMOVSXWD, VPMOVSXDQ, or VPMOVZX for unsigned lanes
                let opcode = [0x20, 0x23, 0x25][lane(bits)] | u8::from(!signed) << 4;
                if self.size == 8 {
                    evex(self.code, second(opcode), 0, d, 0, at(cell), 32);
                } else {
                    self.instruction(second(opcode), d, 0, at(cell));
                }
            }
            Op::Splat(bits, cell) => self.broadcast(bits, d, at(cell)),
            Op::Repeat { bits, cell, byte } => {
                let place = (cell * 8 + usize::from(byte)) as i32;
                self.broadcast(bits, d, Rm::Memory(FRAME, place));
            }
            Op::Fill(bits, value) => self.fill(bits, d, value),
            Op::Table(bytes) => self.table(d, bytes),
            Op::And => self.instruction(first(0xdb), d, a, binary),
            Op::Clear => self.instruction(first(0xdf), d, b, unary),
            Op::Or => self.instruction(first(0xeb), d, a, binary),
            Op::Xor => self.instruction(first(0xef), d, a, binary),
            Op::Select => self.immediate(third(0x4c), d, c, binary, a << 4), // VPBLENDVB
            Op::Add(bits) => {
                let opcode = [0xfc, 0xfd, 0xfe, 0xd4][lane(bits)];
                self.instruction(first(opcode).long_w(bits == 64), d, a, binary);
            }
            Op::Sub(bits) => {
                let opcode = [0xf8, 0xf9, 0xfa, 0xfb][lane(bits)];
                self.instruction(first(opcode).long_w(bits == 64), d, a, binary);
            }
            Op::AddSat(bits, signed) => {
                let base = if signed { 0xec } else { 0xdc };
                self.instruction(first(base + lane(bits) as u8), d, a, binary);
            }
            Op::SubSat(bits, signed) => {
                let base = if signed { 0xe8 } else { 0xd8 };
                self.instruction(first(base + lane(bits) as u8), d, a, binary);
            }
            Op::Mul(16) => self.instruction(first(0xd5), d, a, binary),
            Op::Mul(32) => self.instruction(second(0x40), d, a, binary),
            Op::Min(bits, signed) => {
                let form = match (bits, signed) {
                    (8, false) => first(0xda),
                    (16, true) => first(0xea),
                    (8, true) => second(0x38),
                    (16, false) => second(0x3a),
                    (_, true) => second(0x39),
                    (_, false) => second(0x3b),
                };
                self.instruction(form, d, a, binary);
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
                self.instruction(form, d, a, binary);
            }
            Op::Average {
                bits,
                signed: false,
                round: true,
            } => {
                let opcode = if bits == 8 { 0xe0 } else { 0xe3 };
                self.instruction(first(opcode), d, a, binary);
            }
            Op::Equal(64) => self.instruction(second(0x29), d, a, binary),
            Op::Equal(bits) => self.instruction(first(0x74 + lane(bits) as u8), d, a, binary),
            Op::Greater(64, true) => self.instruction(second(0x37), d, a, binary),
            Op::Greater(bits, true) => {
                self.instruction(first(0x64 + lane(bits) as u8), d, a, binary);
            }
            Op::Abs(bits) => self.instruction(second(0x1c + lane(bits) as u8), d, 0, unary),
            Op::ShiftLeft(bits, count) => self.shift(bits, 6, d, a, count),
            Op::ShiftRight(bits, count, signed) => {
                self.shift(bits, if signed { 4 } else { 2 }, d, a, count);
            }
            Op::LeftBy(bits) => {
                let form = first(0xf0 + lane(bits) as u8).long_w(bits == 64);
                self.instruction(form, d, a, Rm::Register(b));
            }
            Op::RightBy(bits, signed) => {
                let base = if signed { 0xe0 } else { 0xd0 };
                let form = first(base + lane(bits) as u8).long_w(bits == 64);
                self.instruction(form, d, a, Rm::Register(b));
            }
            Op::LeftLanes(bits, _) => self.shift_lanes(0x47, bits, d, a, binary),
            Op::RightLanes(bits, signed) => {
                self.shift_lanes(if signed { 0x46 } else { 0x45 }, bits, d, a, binary);
            }
            Op::ZipLow(bits) => {
                let opcode = [0x60, 0x61, 0x62, 0x6c][lane(bits)];
                self.instruction(first(opcode).long_w(bits == 64), d, a, binary);
            }
            Op::ZipHigh(bits) => {
                let opcode = [0x68, 0x69, 0x6a, 0x6d][lane(bits)];
                self.instruction(first(opcode).long_w(bits == 64), d, a, binary);
            }
            // VSHUFPS, two words of each operand
            Op::Even(32) => self.immediate(plain(0xc6), d, a, binary, 0x88),
            Op::Odd(32) => self.immediate(plain(0xc6), d, a, binary, 0xdd),
            Op::BlendOdd => self.immediate(third(0x0e), d, a, binary, 0xaa), // VPBLENDW
            // VPSHUFD and VPERMQ
            Op::Exchange(32) => self.immediate(first(0x70), d, 0, unary, 0xb1),
            Op::Exchange(64) => self.immediate(first(0x70), d, 0, unary, 0x4e),
            Op::Exchange(128) => self.immediate(third(0x00).with_w(), d, 0, unary, 0x4e),
            Op::Deal => self.immediate(third(0x00).with_w(), d, 0, unary, 0xd8),
            Op::Parts([low, high, ..]) => {
                self.immediate(third(0x46), d, a, binary, low | high << 4); // VPERM2I128
            }
            Op::FirstWord => self.immediate(third(0x02), d, b, unary, 1), // VPBLENDD
            Op::Shuffle => self.instruction(second(0x00), d, a, binary),
            Op::Extract(first_byte) => {
                self.immediate(third(0x0f), d, b, unary, first_byte); // VPALIGNR
            }
            Op::EvenProducts(signed) => {
                let form = if signed { second(0x28) } else { first(0xf4) };
                self.instruction(form.long_w(true), d, a, binary);
            }
            Op::MulAdd => self.instruction(first(0xf5), d, a, binary),
            Op::HighProducts(signed) => {
                self.instruction(first(if signed { 0xe5 } else { 0xe4 }), d, a, binary);
            }
            Op::RoundedProducts => self.instruction(second(0x0b), d, a, binary),
            Op::PackSat { bits, signed } => {
                let form = match (bits, signed) {
                    (8, true) => first(0x63),
                    (8, false) => first(0x67),
                    (_, true) => first(0x6b),
                    (_, false) => second(0x2b),
                };
                self.instruction(form, d, a, binary);
            }
            Op::FloatAdd => self.instruction(plain(0x58), d, a, binary),
            Op::FloatSub => self.instruction(plain(0x5c), d, a, binary),
            Op::FloatMul => self.instruction(plain(0x59), d, a, binary),
            Op::FloatWiden => {
                self.instruction(second(0x2b), d, a, Rm::Register(a)); // VPACKUSDW
                if self.size == 4 {
                    // VPERMQ, the low quarters of both halves
                    self.immediate(third(0x00).with_w(), d, 0, Rm::Register(d), 0x08);
                }
                self.instruction(second(0x13), d, 0, Rm::Register(d)); // VCVTPH2PS
            }
            Op::FloatNarrow => {
                // VCVTPS2PH, whose destination is the second operand
                self.immediate(third(0x1d), a, 0, Rm::Register(d), 0);
                self.instruction(second(0x33), d, 0, Rm::Register(d)); // VPMOVZXWD
            }
            Op::FloatFromWords => self.instruction(plain(0x5b), d, 0, unary),
            Op::FloatToWords => self.instruction(first(0x5b), d, 0, unary),
            Op::CountOnes
            | Op::Accumulate(_)
            | Op::Common(_)
            | Op::Exchange(_)
            | Op::Permute
            | Op::Numbers(_)
            | Op::Extend { .. }
            | Op::Narrow { .. }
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

    fn shift_lanes(&mut self, opcode: u8, bits: u8, d: u8, a: u8, counts: Rm) {
        let form = second(opcode);
        let form = if bits == 64 { form.with_w() } else { form };
        self.instruction(form, d, a, counts);
    }
}

/// Emit the instructions. `None` if the host lacks one of them.
pub(super) fn emit(
    code: &mut CodeBuffer,
    instructions: &[Instruction],
    (machine, size): (Machine, usize),
    hosts: Hosts,
) -> Option<()> {
    let mut emitter = Emitter {
        code,
        machine,
        size,
        hosts,
        is_incomplete: false,
    };
    for instruction in instructions {
        emitter.operation(instruction);
    }
    if size > 2 {
        // The caller may use the legacy encodings of the XMM registers.
        emitter.code.emit_bytes(&[0xc5, 0xf8, 0x77]); // VZEROUPPER
    }
    (!emitter.is_incomplete).then_some(())
}
