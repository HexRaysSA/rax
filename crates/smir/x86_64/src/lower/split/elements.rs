//! Operations on vectors of floating-point elements as integers and as numbers.

use super::emit::{
    Operand, Split, VMOVDQU_LOAD, VPAND, VPANDN, VPBLENDVB, VPOR, VPXOR, Vex, compare_equal,
    constant, dwords, vex, vex_w1,
};
use crate::LowerError;

/// Encoding of the numbers in elements of two, four or eight bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Format {
    pub(super) bytes: u32,
}

pub(super) const HALF_PRECISION: Format = Format { bytes: 2 };
pub(super) const SINGLE_PRECISION: Format = Format { bytes: 4 };

impl Format {
    pub(super) fn fraction_bits(self) -> u32 {
        match self.bytes {
            2 => 10,
            4 => 23,
            _ => 52,
        }
    }

    pub(super) fn bias(self) -> i32 {
        match self.bytes {
            2 => 15,
            4 => 127,
            _ => 1023,
        }
    }

    pub(super) fn sign(self) -> u64 {
        1 << (8 * self.bytes - 1)
    }

    /// All bits except the sign.
    pub(super) fn magnitude(self) -> u64 {
        self.sign() - 1
    }

    pub(super) fn fraction(self) -> u64 {
        (1 << self.fraction_bits()) - 1
    }

    /// Positive infinity, which has all bits of the exponent and no other.
    pub(super) fn infinity(self) -> u64 {
        self.magnitude() & !self.fraction()
    }

    /// Bit that distinguishes quiet NaNs.
    pub(super) fn quiet(self) -> u64 {
        1 << (self.fraction_bits() - 1)
    }

    /// The number 2^`exponent`, which must be normal.
    pub(super) fn power(self, exponent: i32) -> u64 {
        ((self.bias() + exponent) as u64) << self.fraction_bits()
    }

    pub(super) fn one(self) -> u64 {
        self.power(0)
    }
}

/// A vector shape with the instructions for its elements.
pub(super) struct Elements<'s, 'a> {
    pub(super) split: &'s mut Split<'a>,
    pub(super) format: Format,
    /// Whether the vectors have 256 bits.
    pub(super) long: bool,
}

impl<'a> Elements<'_, 'a> {
    pub(super) fn temporary(&mut self) -> Result<u8, LowerError> {
        self.split.temporary()
    }

    /// Run `body` and release the temporaries that it allocates.
    pub(super) fn scoped<T>(
        &mut self,
        body: impl FnOnce(&mut Elements<'_, 'a>) -> Result<T, LowerError>,
    ) -> Result<T, LowerError> {
        let Self {
            split,
            format,
            long,
        } = self;
        let (format, long) = (*format, *long);
        split.scoped(|split| {
            body(&mut Elements {
                split,
                format,
                long,
            })
        })
    }

    /// The same bits in every element.
    pub(super) fn repeated(&self, bits: u64) -> Operand {
        constant(self.format.bytes, |_| bits)
    }

    pub(super) fn op(&mut self, insn: Vex, target: u8, first: u8, second: Operand) {
        self.split.op(insn, self.long, target, first, second, None);
    }

    pub(super) fn op_imm(
        &mut self,
        insn: Vex,
        target: u8,
        first: u8,
        second: Operand,
        immediate: u8,
    ) {
        self.split
            .op(insn, self.long, target, first, second, Some(immediate));
    }

    pub(super) fn set(&mut self, target: u8, value: Operand) {
        self.op(VMOVDQU_LOAD, target, 0, value);
    }

    pub(super) fn and(&mut self, target: u8, first: u8, second: Operand) {
        self.op(VPAND, target, first, second);
    }

    /// `second` without the bits of `first`.
    pub(super) fn clear(&mut self, target: u8, first: u8, second: Operand) {
        self.op(VPANDN, target, first, second);
    }

    pub(super) fn or(&mut self, target: u8, first: u8, second: Operand) {
        self.op(VPOR, target, first, second);
    }

    pub(super) fn xor(&mut self, target: u8, first: u8, second: Operand) {
        self.op(VPXOR, target, first, second);
    }

    /// All ones where the elements have the same bits.
    pub(super) fn equal(&mut self, target: u8, first: u8, second: Operand) {
        self.op(compare_equal(self.format.bytes), target, first, second);
    }

    /// All ones where `first` is the greater signed integer.
    pub(super) fn greater(&mut self, target: u8, first: u8, second: Operand) {
        let insn = match self.format.bytes {
            2 => vex(1, 1, 0x65),
            4 => vex(1, 1, 0x66),
            _ => vex(2, 1, 0x37),
        };
        self.op(insn, target, first, second);
    }

    /// `value` where `mask` is set, or else `other`.
    pub(super) fn select(&mut self, target: u8, mask: u8, value: Operand, other: u8) {
        self.op_imm(VPBLENDVB, target, other, value, Split::field(mask));
    }

    /// Add integers with 32 bits, or with 16 for elements of two bytes.
    pub(super) fn add(&mut self, target: u8, first: u8, second: Operand) {
        let opcode = if self.format.bytes == 2 { 0xFD } else { 0xFE };
        self.op(vex(1, 1, opcode), target, first, second);
    }

    pub(super) fn subtract(&mut self, target: u8, first: u8, second: Operand) {
        let opcode = if self.format.bytes == 2 { 0xF9 } else { 0xFA };
        self.op(vex(1, 1, opcode), target, first, second);
    }

    /// Shift of the elements by an immediate. The opcode extension selects the
    /// direction.
    fn shift(&mut self, extension: u8, target: u8, value: u8, count: u32) {
        let opcode = match self.format.bytes {
            2 => 0x71,
            4 => 0x72,
            _ => 0x73,
        };
        let value = Operand::Register(value);
        self.op_imm(vex(1, 1, opcode), extension, target, value, count as u8);
    }

    pub(super) fn shift_left(&mut self, target: u8, value: u8, count: u32) {
        self.shift(6, target, value, count);
    }

    pub(super) fn shift_right(&mut self, target: u8, value: u8, count: u32) {
        self.shift(2, target, value, count);
    }

    /// All ones where the sign bit of `value` is set. The target is another
    /// register.
    pub(super) fn negative(&mut self, target: u8, value: u8) {
        debug_assert_ne!(target, value);
        if self.format.bytes == 8 {
            self.xor(target, target, Operand::Register(target));
            self.greater(target, target, Operand::Register(value));
        } else {
            self.shift(4, target, value, 8 * self.format.bytes - 1);
        }
    }

    /// All ones where `value` is a NaN.
    pub(super) fn nan(&mut self, target: u8, value: u8) {
        self.and(target, value, self.repeated(self.format.magnitude()));
        self.greater(target, target, self.repeated(self.format.infinity()));
    }

    /// Floating-point instruction with this opcode in the first map.
    pub(super) fn float(&mut self, opcode: u8, target: u8, first: u8, second: Operand) {
        let pp = u8::from(self.format.bytes == 8);
        self.op(vex(1, pp, opcode), target, first, second);
    }

    /// `VROUNDPS` or `VROUNDPD`.
    pub(super) fn round(&mut self, target: u8, value: Operand, immediate: u8) {
        let opcode = 0x08 | u8::from(self.format.bytes == 8);
        self.op_imm(vex(3, 1, opcode), target, 0, value, immediate);
    }

    /// Convert the integers in the low 32 bits of the elements to numbers.
    pub(super) fn number_from_integer(&mut self, target: u8, value: u8) {
        const VPSHUFD: Vex = vex(1, 1, 0x70);
        const VPERMQ: Vex = vex_w1(3, 1, 0x00);
        let source = Operand::Register(value);
        if self.format.bytes == 4 {
            self.op(vex(1, 0, 0x5B), target, 0, source); // vcvtdq2ps
            return;
        }
        let packed = Operand::Register(target);
        self.op_imm(VPSHUFD, target, 0, source, 0x08);
        if self.long {
            self.op_imm(VPERMQ, target, 0, packed, 0x08);
        }
        self.op(vex(1, 2, 0xE6), target, 0, packed); // vcvtdq2pd
    }

    /// All ones in every element if `bit` of MXCSR is set.
    pub(super) fn control_bit(&mut self, target: u8, bit: u32) {
        const SHIFT: Vex = vex(1, 1, 0x72);
        self.split.move_stack(-16);
        self.split.store_mxcsr(Operand::Stack(0));
        self.op(super::emit::broadcast(4), target, 0, Operand::Stack(0));
        self.split.move_stack(16);
        let value = Operand::Register(target);
        self.op_imm(SHIFT, 6, target, value, (31 - bit) as u8); // vpslld
        self.op_imm(SHIFT, 4, target, value, 31); // vpsrad
    }

    /// Run `body` with all exceptions masked and record those of its exceptions
    /// that are in `reported`. The other ones are lost. `changed` are the bits of
    /// MXCSR that take their value from `control` in the body.
    pub(super) fn reporting<T>(
        &mut self,
        reported: u32,
        changed: u32,
        control: u32,
        body: impl FnOnce(&mut Elements<'_, 'a>) -> Result<T, LowerError>,
    ) -> Result<T, LowerError> {
        const FLAGS: u32 = 0x3F;
        const MASKS: u32 = 0x1F80;
        const VMOVD_LOAD: Vex = vex(1, 1, 0x6E);
        const VMOVD_STORE: Vex = vex(1, 1, 0x7E);
        let (guest, own) = (Operand::Stack(0), Operand::Stack(4));
        self.split.move_stack(-16);
        self.split.store_mxcsr(guest);
        self.split.scoped(|split| {
            let value = split.temporary()?;
            split.op(VMOVD_LOAD, false, value, 0, guest, None);
            let kept = dwords(!(FLAGS | changed));
            split.op(VPAND, false, value, value, kept, None);
            let added = dwords(MASKS | control);
            split.op(VPOR, false, value, value, added, None);
            split.op(VMOVD_STORE, false, value, 0, own, None);
            Ok(())
        })?;
        self.split.load_mxcsr(own);
        let result = self.scoped(body)?;
        if reported != 0 {
            self.split.store_mxcsr(own);
            self.split.scoped(|split| {
                let value = split.temporary()?;
                split.op(VMOVD_LOAD, false, value, 0, own, None);
                split.op(VPAND, false, value, value, dwords(reported), None);
                split.op(VPOR, false, value, value, guest, None);
                split.op(VMOVD_STORE, false, value, 0, guest, None);
                Ok(())
            })?;
        }
        self.split.load_mxcsr(guest);
        self.split.move_stack(16);
        Ok(result)
    }
}
