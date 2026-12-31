//! Operations on blocks of 512 bits whose instructions differ from those of
//! AVX2. Comparisons yield bits in the mask register K1.
use super::encoding::{Form, Rm, evex, first, plain, repeated, second, third, vex};
use super::{Emitter, lane};
use crate::lower::cross::hexagon::simd::{Instruction, Op, Place};

/// Bytes of a block.
const BLOCK: i32 = 64;
const MASK: u8 = 1;

/// VPTERNLOGD
const TERNARY: Form = third(0x25);

/// Whether VSHUFI64X2 can bring the parts into this order. It takes two of
/// them from each operand.
fn is_shuffle(order: [u8; 4]) -> bool {
    order[..2].iter().all(|&part| part < 4) && order[2..].iter().all(|&part| part >= 4)
}

/// The operand that can come from the frame, if the operation has a special
/// instruction for long blocks.
pub(super) fn memory_operand(op: Op) -> Option<Option<usize>> {
    match op {
        Op::Parts(order) => Some(Some(usize::from(is_shuffle(order)))),
        Op::ShiftLeft(..) | Op::ShiftRight(..) | Op::CountZeros(_) => Some(Some(0)),
        Op::Common(_) | Op::Permute => Some(Some(1)),
        Op::Exchange(256) => Some(None),
        _ => None,
    }
}

impl Emitter<'_> {
    fn long(&mut self, form: Form, reg: u8, v: u8, rm: Rm) {
        evex(self.code, form, 0, reg, v, rm, BLOCK);
    }

    fn long_immediate(&mut self, form: Form, reg: u8, v: u8, rm: Rm, value: u8) {
        self.long(form, reg, v, rm);
        self.code.emit_u8(value);
    }

    /// The same bytes in every lane.
    pub(super) fn long_fill(&mut self, bits: u8, d: u8, value: u64) {
        let ones = u64::MAX >> (64 - bits);
        if value & ones == 0 {
            // VPXOR, which clears the whole register.
            vex(self.code, first(0xef), false, d, d, Rm::Register(d));
        } else if value & ones == ones {
            self.long_immediate(TERNARY, d, d, Rm::Register(d), 0xff);
        } else {
            self.general(value & ones);
            // VPBROADCASTB, VPBROADCASTW, VPBROADCASTD or VPBROADCASTQ
            let opcode = [0x7a, 0x7b, 0x7c, 0x7c][lane(bits)];
            self.long(second(opcode).long_w(bits == 64), d, 0, Rm::Register(0));
        }
    }

    /// A comparison, whose result is in the mask register.
    fn compare(&mut self, form: Form, bits: u8, d: u8, a: u8, b: Rm, predicate: Option<u8>) {
        self.long(form, MASK, a, b);
        if let Some(predicate) = predicate {
            self.code.emit_u8(predicate);
        }
        // VPMOVM2B, VPMOVM2W, VPMOVM2D or VPMOVM2Q
        let opcode = if bits < 32 { 0x28 } else { 0x38 };
        let form = repeated(opcode).long_w(matches!(bits, 16 | 64));
        self.long(form, d, 0, Rm::Register(MASK));
    }

    /// VPTERNLOGD, which also reads its destination.
    fn long_select(&mut self, instruction: &Instruction) {
        let d = instruction.to;
        let [mask, yes, no] = instruction.registers();
        let value = self.operand(instruction, 1);
        let (first_source, second_source, function) = if d == no {
            (mask, value, 0xb8)
        } else if d == yes && matches!(instruction.from[1], Place::Register(_)) {
            (mask, Rm::Register(no), 0xe2)
        } else {
            if d != mask {
                self.long(first(0x6f), d, 0, Rm::Register(mask)); // VMOVDQA32
            }
            (no, value, 0xac)
        };
        self.long_immediate(TERNARY, d, first_source, second_source, function);
    }

    /// Emit an operation with a special instruction. False if the one of AVX2
    /// has a longer form.
    pub(super) fn long_operation(&mut self, instruction: &Instruction) -> bool {
        let d = instruction.to;
        let [a, b, _] = instruction.registers();
        let unary = self.operand(instruction, 0);
        let binary = self.operand(instruction, 1);
        match instruction.op {
            Op::Fill(bits, value) => self.long_fill(bits, d, value),
            Op::Select => self.long_select(instruction),
            Op::Equal(64) => self.compare(second(0x29).long_w(true), 64, d, a, binary, None),
            Op::Equal(bits) => {
                let form = first(0x74 + lane(bits) as u8);
                self.compare(form, bits, d, a, binary, None);
            }
            Op::Greater(64, true) => {
                self.compare(second(0x37).long_w(true), 64, d, a, binary, None);
            }
            Op::Greater(bits, true) => {
                let form = first(0x64 + lane(bits) as u8);
                self.compare(form, bits, d, a, binary, None);
            }
            Op::Greater(bits, false) => {
                // VPCMPUB, VPCMPUW, VPCMPUD or VPCMPUQ with "not less or equal"
                let opcode = if bits < 32 { 0x3e } else { 0x1e };
                let form = third(opcode).long_w(matches!(bits, 16 | 64));
                self.compare(form, bits, d, a, binary, Some(6));
            }
            Op::Common(bits) => {
                // VPTESTMB, VPTESTMW, VPTESTMD or VPTESTMQ
                let opcode = if bits < 32 { 0x26 } else { 0x27 };
                let form = second(opcode).long_w(matches!(bits, 16 | 64));
                self.compare(form, bits, d, a, binary, None);
            }
            Op::ShiftRight(64, count, true) => {
                self.long_immediate(first(0x72).long_w(true), 4, d, unary, count);
            }
            Op::ShiftLeft(bits, count) => {
                let form = first(0x70 + lane(bits) as u8).long_w(bits == 64);
                self.long_immediate(form, 6, d, unary, count);
            }
            Op::ShiftRight(bits, count, signed) => {
                let form = first(0x70 + lane(bits) as u8).long_w(bits == 64);
                self.long_immediate(form, if signed { 4 } else { 2 }, d, unary, count);
            }
            Op::RightBy(64, true) => {
                self.long(first(0xe2).long_w(true), d, a, Rm::Register(b));
            }
            Op::LeftLanes(16, _) => self.long(second(0x12).with_w(), d, a, binary),
            Op::RightLanes(16, signed) => {
                let opcode = if signed { 0x11 } else { 0x10 };
                self.long(second(opcode).with_w(), d, a, binary);
            }
            Op::CountZeros(32) => self.long(second(0x44), d, 0, unary),
            Op::Exchange(256) => self.shuffle_parts(d, a, Rm::Register(a), [2, 3, 0, 1]),
            Op::Parts(order) if is_shuffle(order) => self.shuffle_parts(d, a, binary, order),
            Op::Parts(order) => {
                debug_assert!((0..4).all(|n| order[n] == order[0] + n as u8));
                // VALIGNQ, whose second operand has the low half
                self.long_immediate(third(0x03).with_w(), d, b, unary, 2 * order[0]);
            }
            Op::Permute => self.long(second(0x36).with_w(), d, a, binary), // VPERMQ
            Op::Numbers(lanes) => {
                self.general(u64::from_le_bytes(lanes));
                self.from_general(d);
                self.long(second(0x32), d, 0, Rm::Register(d)); // VPMOVZXBQ
            }
            Op::FirstWord => {
                self.general(1);
                vex(self.code, plain(0x92), false, MASK, 0, Rm::Register(0)); // KMOVW
                // VPBLENDMD
                evex(self.code, second(0x64), MASK, d, b, Rm::Register(a), BLOCK);
            }
            Op::FloatWiden => {
                self.long(repeated(0x33), a, 0, Rm::Register(d)); // VPMOVDW
                self.long(second(0x13), d, 0, Rm::Register(d)); // VCVTPH2PS
            }
            Op::FloatNarrow => {
                // VCVTPS2PH, whose destination is the second operand
                self.long_immediate(third(0x1d), a, 0, Rm::Register(d), 0);
                self.long(second(0x33), d, 0, Rm::Register(d)); // VPMOVZXWD
            }
            _ => return false,
        }
        true
    }

    /// VSHUFI64X2. The numbers of the parts count within an operand.
    fn shuffle_parts(&mut self, d: u8, a: u8, b: Rm, order: [u8; 4]) {
        let fields = order.iter().rev();
        let selection = fields.fold(0, |fields, part| fields << 2 | part & 3);
        self.long_immediate(third(0x43).with_w(), d, a, b, selection);
    }
}
