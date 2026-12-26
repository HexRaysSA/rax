//! Integer instructions without a VEX form, composed from AVX2 instructions.

use super::emit::{
    Operand, Split, VPAND, VPANDN, VPBLENDVB, VPOR, VPSHUFB, VPXOR, Vex, compare_equal, constant,
    dwords, memory_operand, qwords, sign_bits, vex, vex_w1,
};
use super::encoding::Evex;
use super::lanes::byte_order;
use crate::LowerError;

/// Signed `VPCMPGT` for elements of the given size.
pub(super) fn compare_greater(element: u32) -> Vex {
    match element {
        1 => vex(1, 1, 0x64),
        2 => vex(1, 1, 0x65),
        4 => vex(1, 1, 0x66),
        _ => vex(2, 1, 0x37),
    }
}

const VPSUBQ: Vex = vex(1, 1, 0xFB);
const VPADDQ: Vex = vex(1, 1, 0xD4);
const VPADDB: Vex = vex(1, 1, 0xFC);
const VPMULUDQ: Vex = vex(1, 1, 0xF4);
const VPSRLW_XMM: Vex = vex(1, 1, 0xD1);
const VPBLENDW: Vex = vex(3, 1, 0x0E);
const VPADDD: Vex = vex(1, 1, 0xFE);
const VPMADDWD: Vex = vex(1, 1, 0xF5);
/// `VPSRLW`, `VPSRAW` and `VPSLLW` by an immediate.
const VPSHIFTW: Vex = vex(1, 1, 0x71);
pub(super) const VBLENDVPS: Vex = vex(3, 1, 0x4A);

/// Direction of a shift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shift {
    Left,
    Right,
    Arithmetic,
}

/// Count operand of a shift.
#[derive(Clone, Copy, Debug)]
enum Count {
    Immediate(u8),
    /// Low quadword, for all elements.
    Shared(Operand),
    /// One count per element.
    Variable(Operand),
}

/// Operation that the halves compute independently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Integer {
    ShiftVariableWords,
    ArithmeticShiftQuadwords,
    Rotate,
    MinimumMaximumQuadwords,
    AbsoluteQuadwords,
    MultiplyQuadwords,
    PopulationCount(u32),
    LeadingZeros,
    FunnelShift(u32),
    /// `VPDPBUSD`, `VPDPBUSDS`, `VPDPWSSD`.
    DotProduct {
        bytes: bool,
        saturate: bool,
    },
}

/// Integer operation of `insn`.
pub(super) fn integer(insn: &Evex) -> Option<Integer> {
    Some(match (insn.map, insn.pp, insn.opcode) {
        (2, 1, 0x10..=0x12) if insn.w => Integer::ShiftVariableWords,
        (1, 1, 0xE2) | (2, 1, 0x46) if insn.w => Integer::ArithmeticShiftQuadwords,
        (1, 1, 0x72) if insn.w && insn.extension == 4 => Integer::ArithmeticShiftQuadwords,
        (1, 1, 0x72) if insn.extension < 2 => Integer::Rotate,
        (2, 1, 0x14 | 0x15) => Integer::Rotate,
        (2, 1, 0x39 | 0x3B | 0x3D | 0x3F) if insn.w => Integer::MinimumMaximumQuadwords,
        (2, 1, 0x1F) => Integer::AbsoluteQuadwords,
        (2, 1, 0x40) if insn.w => Integer::MultiplyQuadwords,
        (2, 1, 0x54) => Integer::PopulationCount(insn.wide_element() / 4),
        (2, 1, 0x55) => Integer::PopulationCount(insn.wide_element()),
        (2, 1, 0x44) => Integer::LeadingZeros,
        (2 | 3, 1, 0x70 | 0x72) if insn.w => Integer::FunnelShift(2),
        (2 | 3, 1, 0x71 | 0x73) => Integer::FunnelShift(insn.wide_element()),
        (2, 1, 0x50..=0x52) if !insn.w => Integer::DotProduct {
            bytes: insn.opcode != 0x52,
            saturate: insn.opcode == 0x51,
        },
        _ => return None,
    })
}

impl Integer {
    /// Bytes per element of the writemask.
    fn element(self, insn: &Evex) -> u32 {
        match self {
            Self::ShiftVariableWords => 2,
            Self::ArithmeticShiftQuadwords
            | Self::MinimumMaximumQuadwords
            | Self::AbsoluteQuadwords
            | Self::MultiplyQuadwords => 8,
            Self::Rotate | Self::LeadingZeros => insn.wide_element(),
            Self::DotProduct { .. } => 4,
            Self::PopulationCount(element) | Self::FunnelShift(element) => element,
        }
    }

    /// Bytes of the memory operand.
    pub(super) fn memory_bytes(self, insn: &Evex) -> u32 {
        if insn.map == 1 && insn.opcode == 0xE2 {
            16
        } else if insn.b {
            self.element(insn)
        } else {
            insn.vector_bytes()
        }
    }
}

impl Split<'_> {
    pub(super) fn integer_operation(&mut self, operation: Integer) -> Result<(), LowerError> {
        let element = operation.element(&self.insn);
        let insn = self.insn;
        match operation {
            Integer::ArithmeticShiftQuadwords if insn.map == 1 && insn.opcode == 0xE2 => {
                let count = self.shared_count()?;
                self.each_half(element, |split, half| {
                    let source = split.first(half);
                    let source = split.load(source)?;
                    split.shift(Shift::Arithmetic, element, source, Count::Shared(count))
                })
            }
            // Immediate forms write the register in V'vvvv.
            Integer::ArithmeticShiftQuadwords | Integer::Rotate if insn.map == 1 => {
                let source = self.second(element)?;
                self.insn.reg = insn.source;
                self.each_half(element, |split, half| {
                    let source = split.load(source[half])?;
                    let count = Count::Immediate(insn.immediate);
                    match (operation, insn.extension) {
                        (Integer::Rotate, 0) => split.rotate(false, element, source, count),
                        (Integer::Rotate, _) => split.rotate(true, element, source, count),
                        _ => split.shift(Shift::Arithmetic, element, source, count),
                    }
                })
            }
            _ => {
                let second = self.second(element)?;
                self.each_half(element, |split, half| {
                    split.integer_half(operation, element, half, second[half])
                })
            }
        }
    }

    /// Count register that no half of the destination overwrites.
    pub(super) fn shared_count(&mut self) -> Result<Operand, LowerError> {
        if self.insn.memory {
            return Ok(memory_operand(0));
        }
        let count = self.half(self.insn.rm, 0);
        if self.halves() == 2 && self.insn.rm == self.insn.reg {
            let copy = self.temporary()?;
            self.op(super::emit::VMOVDQU_LOAD, false, copy, 0, count, None);
            return Ok(Operand::Register(copy));
        }
        Ok(count)
    }

    fn integer_half(
        &mut self,
        operation: Integer,
        element: u32,
        half: usize,
        second: Operand,
    ) -> Result<u8, LowerError> {
        let insn = self.insn;
        match operation {
            Integer::ShiftVariableWords => {
                let source = self.first(half);
                let source = self.load(source)?;
                let shift = match insn.opcode {
                    0x10 => Shift::Right,
                    0x11 => Shift::Arithmetic,
                    _ => Shift::Left,
                };
                self.shift(shift, 2, source, Count::Variable(second))
            }
            Integer::ArithmeticShiftQuadwords => {
                let source = self.first(half);
                let source = self.load(source)?;
                self.shift(Shift::Arithmetic, 8, source, Count::Variable(second))
            }
            Integer::Rotate => {
                let source = self.first(half);
                let source = self.load(source)?;
                let left = insn.opcode == 0x15;
                self.rotate(left, element, source, Count::Variable(second))
            }
            Integer::MinimumMaximumQuadwords => {
                let first = self.first(half);
                let first = self.load(first)?;
                let second = self.load(second)?;
                let unsigned = matches!(insn.opcode, 0x3B | 0x3F);
                let greater = self.greater(8, unsigned, first, second)?;
                let (first, second) = (Operand::Register(first), Operand::Register(second));
                let (kept, chosen) = if insn.opcode < 0x3C {
                    (first, second)
                } else {
                    (second, first)
                };
                let kept = self.load(kept)?;
                let value = self.temporary()?;
                self.half_op_imm(VPBLENDVB, value, kept, chosen, greater << 4);
                Ok(value)
            }
            Integer::AbsoluteQuadwords => {
                let signs = self.signs(second, 8)?;
                let value = self.temporary()?;
                self.half_op(VPXOR, value, signs, second);
                self.half_op(VPSUBQ, value, value, Operand::Register(signs));
                Ok(value)
            }
            Integer::MultiplyQuadwords => {
                let first = self.first(half);
                let first = self.load(first)?;
                let second = self.load(second)?;
                // Cross products of the high and low doublewords.
                let cross = self.shift(Shift::Right, 8, first, Count::Immediate(32))?;
                self.half_op(VPMULUDQ, cross, cross, Operand::Register(second));
                let other = self.shift(Shift::Right, 8, second, Count::Immediate(32))?;
                self.half_op(VPMULUDQ, other, other, Operand::Register(first));
                self.half_op(VPADDQ, cross, cross, Operand::Register(other));
                let cross = self.shift(Shift::Left, 8, cross, Count::Immediate(32))?;
                let value = self.temporary()?;
                self.half_op(VPMULUDQ, value, first, Operand::Register(second));
                self.half_op(VPADDQ, value, value, Operand::Register(cross));
                Ok(value)
            }
            Integer::PopulationCount(_) => {
                let source = self.load(second)?;
                self.population_count(element, source)
            }
            Integer::LeadingZeros => {
                // Set every bit below the leading one and count the others.
                let filled = self.temporary()?;
                self.half_op(super::emit::VMOVDQU_LOAD, filled, 0, second);
                let mut distance = 1;
                while distance < 8 * element {
                    self.scoped(|split| {
                        let count = Count::Immediate(distance as u8);
                        let moved = split.shift(Shift::Right, element, filled, count)?;
                        split.half_op(VPOR, filled, filled, Operand::Register(moved));
                        Ok(())
                    })?;
                    distance *= 2;
                }
                self.half_op(VPXOR, filled, filled, dwords(u32::MAX));
                self.population_count(element, filled)
            }
            Integer::FunnelShift(_) => self.funnel_shift(element, half, second),
            Integer::DotProduct { bytes, saturate } => {
                let first = self.first(half);
                let first = self.load(first)?;
                let second = self.load(second)?;
                let sum = if bytes {
                    self.byte_products(first, second)?
                } else {
                    let sum = self.temporary()?;
                    self.half_op(VPMADDWD, sum, first, Operand::Register(second));
                    sum
                };
                let old = self.half(insn.reg, half);
                self.accumulate(sum, old, saturate)
            }
        }
    }

    /// Sum of the four products of unsigned bytes in `first` and signed bytes
    /// in `second`, per doubleword.
    fn byte_products(&mut self, first: u8, second: u8) -> Result<u8, LowerError> {
        // Words hold the even and the odd bytes, extended by their sign.
        let sum = self.temporary()?;
        let bytes = self.temporary()?;
        self.half_op(VPAND, sum, first, constant(2, |_| 0x00FF));
        self.half_op_imm(VPSHIFTW, 6, bytes, Operand::Register(second), 8); // vpsllw
        self.half_op_imm(VPSHIFTW, 4, bytes, Operand::Register(bytes), 8); // vpsraw
        self.half_op(VPMADDWD, sum, sum, Operand::Register(bytes));
        let odd = self.temporary()?;
        self.half_op_imm(VPSHIFTW, 2, odd, Operand::Register(first), 8); // vpsrlw
        self.half_op_imm(VPSHIFTW, 4, bytes, Operand::Register(second), 8);
        self.half_op(VPMADDWD, odd, odd, Operand::Register(bytes));
        self.half_op(VPADDD, sum, sum, Operand::Register(odd));
        Ok(sum)
    }

    /// Add doublewords, with signed saturation if requested.
    fn accumulate(&mut self, sum: u8, old: Operand, saturate: bool) -> Result<u8, LowerError> {
        let value = self.temporary()?;
        self.half_op(VPADDD, value, sum, old);
        if !saturate {
            return Ok(value);
        }
        let old = self.load(old)?;
        // An overflow gives a result whose sign differs from both operands.
        let overflow = self.temporary()?;
        let other = self.temporary()?;
        self.half_op(VPXOR, overflow, value, Operand::Register(sum));
        self.half_op(VPXOR, other, value, Operand::Register(old));
        self.half_op(VPAND, overflow, overflow, Operand::Register(other));
        // The limit has the sign of the operands.
        self.half_op_imm(vex(1, 1, 0x72), 4, other, Operand::Register(old), 31); // vpsrad
        self.half_op(VPXOR, other, other, dwords(0x7FFF_FFFF));
        let limit = Operand::Register(other);
        self.half_op_imm(VBLENDVPS, value, value, limit, overflow << 4);
        Ok(value)
    }

    /// `first > second`. The registers may hold unsigned elements.
    pub(super) fn greater(
        &mut self,
        element: u32,
        unsigned: bool,
        first: u8,
        second: u8,
    ) -> Result<u8, LowerError> {
        let value = self.temporary()?;
        if unsigned {
            let biased = self.temporary()?;
            self.half_op(VPXOR, value, first, sign_bits(element));
            self.half_op(VPXOR, biased, second, sign_bits(element));
            self.half_op(
                compare_greater(element),
                value,
                value,
                Operand::Register(biased),
            );
        } else {
            self.half_op(
                compare_greater(element),
                value,
                first,
                Operand::Register(second),
            );
        }
        Ok(value)
    }

    fn shift(
        &mut self,
        shift: Shift,
        element: u32,
        source: u8,
        count: Count,
    ) -> Result<u8, LowerError> {
        if shift == Shift::Arithmetic && (element == 8 || matches!(count, Count::Variable(_))) {
            // A negative value is the complement of a non-negative one, for
            // which the logical shift is exact at every count.
            let signs = self.signs(Operand::Register(source), element)?;
            let value = self.temporary()?;
            self.half_op(VPXOR, value, source, Operand::Register(signs));
            let value = self.shift(Shift::Right, element, value, count)?;
            self.half_op(VPXOR, value, value, Operand::Register(signs));
            return Ok(value);
        }
        if element == 2 && matches!(count, Count::Variable(_)) {
            let Count::Variable(count) = count else {
                unreachable!("checked above");
            };
            return self.shift_variable_words(shift, source, count);
        }
        let value = self.temporary()?;
        match count {
            Count::Immediate(count) => {
                let group = match element {
                    2 => 0x71,
                    4 => 0x72,
                    _ => 0x73,
                };
                let operation = match shift {
                    Shift::Right => 2,
                    Shift::Arithmetic => 4,
                    Shift::Left => 6,
                };
                let source = Operand::Register(source);
                self.half_op_imm(vex(1, 1, group), operation, value, source, count);
            }
            Count::Shared(count) => {
                let base = match shift {
                    Shift::Right => VPSRLW_XMM.opcode,
                    Shift::Arithmetic => 0xE1,
                    Shift::Left => 0xF1,
                };
                let insn = vex(1, 1, base + element.trailing_zeros() as u8 - 1);
                self.half_op(insn, value, source, count);
            }
            Count::Variable(count) => {
                let opcode = if shift == Shift::Left { 0x47 } else { 0x45 };
                let insn = if element == 8 {
                    vex_w1(2, 1, opcode)
                } else {
                    vex(2, 1, opcode)
                };
                self.half_op(insn, value, source, count);
            }
        }
        Ok(value)
    }

    /// Logical shift of words by one count each, through doublewords. Counts
    /// above 15 clear the word.
    fn shift_variable_words(
        &mut self,
        shift: Shift,
        source: u8,
        count: Operand,
    ) -> Result<u8, LowerError> {
        let count = self.load(count)?;
        let (low, high) = (dwords(0xFFFF), dwords(0xFFFF_0000));
        let even = self.temporary()?;
        let counts = self.temporary()?;
        self.half_op(VPAND, even, source, low);
        self.half_op(VPAND, counts, count, low);
        let even = self.shift(shift, 4, even, Count::Variable(Operand::Register(counts)))?;
        let odd = self.temporary()?;
        self.half_op(VPAND, odd, source, high);
        let source = Operand::Register(count);
        self.half_op_imm(vex(1, 1, 0x72), 2, counts, source, 16); // vpsrld
        let odd = self.shift(shift, 4, odd, Count::Variable(Operand::Register(counts)))?;
        self.half_op_imm(VPBLENDW, even, even, Operand::Register(odd), 0xAA);
        Ok(even)
    }

    fn rotate(
        &mut self,
        left: bool,
        element: u32,
        source: u8,
        count: Count,
    ) -> Result<u8, LowerError> {
        let bits = 8 * element;
        let (forward, backward) = match count {
            Count::Immediate(count) => {
                let count = u32::from(count) % bits;
                if count == 0 {
                    return self.copy(source);
                }
                (
                    Count::Immediate(count as u8),
                    Count::Immediate((bits - count) as u8),
                )
            }
            Count::Variable(count) => {
                let forward = self.temporary()?;
                let bound = self.temporary()?;
                let modulus = constant(element, |_| u64::from(bits - 1));
                self.half_op(super::emit::VMOVDQU_LOAD, bound, 0, modulus);
                self.half_op(VPAND, forward, bound, count);
                // A count of zero gives the full width, which clears the
                // second part.
                let backward = self.temporary()?;
                let width = constant(element, |_| u64::from(bits));
                self.half_op(super::emit::VMOVDQU_LOAD, backward, 0, width);
                let subtract = if element == 8 {
                    VPSUBQ
                } else {
                    vex(1, 1, 0xFA)
                };
                self.half_op(subtract, backward, backward, Operand::Register(forward));
                (
                    Count::Variable(Operand::Register(forward)),
                    Count::Variable(Operand::Register(backward)),
                )
            }
            Count::Shared(_) => unreachable!("rotates have no shared count"),
        };
        let (first, second) = if left {
            (Shift::Left, Shift::Right)
        } else {
            (Shift::Right, Shift::Left)
        };
        let value = self.shift(first, element, source, forward)?;
        let rest = self.shift(second, element, source, backward)?;
        self.half_op(VPOR, value, value, Operand::Register(rest));
        Ok(value)
    }

    /// `VPSHLD`, `VPSHRD` and their variable forms.
    fn funnel_shift(
        &mut self,
        element: u32,
        half: usize,
        second: Operand,
    ) -> Result<u8, LowerError> {
        let insn = self.insn;
        let bits = 8 * element;
        let left = insn.opcode < 0x72;
        // The variable form shifts the destination, and `r/m` holds counts.
        let (kept, filler, count) = if insn.map == 2 {
            let old = self.half(insn.reg, half);
            (old, self.first(half), Some(second))
        } else {
            (self.first(half), second, None)
        };
        let kept = self.load(kept)?;
        let filler = self.load(filler)?;
        let (forward, backward) = match count {
            None => {
                let count = u32::from(insn.immediate) % bits;
                if count == 0 {
                    return self.copy(kept);
                }
                (
                    Count::Immediate(count as u8),
                    Count::Immediate((bits - count) as u8),
                )
            }
            Some(count) => {
                let modulus = constant(element, |_| u64::from(bits - 1));
                let width = constant(element, |_| u64::from(bits));
                let forward = self.temporary()?;
                self.half_op(super::emit::VMOVDQU_LOAD, forward, 0, modulus);
                self.half_op(VPAND, forward, forward, count);
                let backward = self.temporary()?;
                self.half_op(super::emit::VMOVDQU_LOAD, backward, 0, width);
                let subtract = match element {
                    2 => vex(1, 1, 0xF9),
                    4 => vex(1, 1, 0xFA),
                    _ => VPSUBQ,
                };
                self.half_op(subtract, backward, backward, Operand::Register(forward));
                (
                    Count::Variable(Operand::Register(forward)),
                    Count::Variable(Operand::Register(backward)),
                )
            }
        };
        let (first, second) = if left {
            (Shift::Left, Shift::Right)
        } else {
            (Shift::Right, Shift::Left)
        };
        // A shift of words by variable counts takes several temporaries.
        let value = self.temporary()?;
        self.scoped(|split| {
            let part = split.shift(first, element, kept, forward)?;
            split.half_op(super::emit::VMOVDQU_LOAD, value, 0, Operand::Register(part));
            Ok(())
        })?;
        self.scoped(|split| {
            let part = split.shift(second, element, filler, backward)?;
            split.half_op(VPOR, value, value, Operand::Register(part));
            Ok(())
        })?;
        Ok(value)
    }

    /// Number of one bits per element.
    fn population_count(&mut self, element: u32, source: u8) -> Result<u8, LowerError> {
        let counts = byte_order(|lane| lane.count_ones() as u8);
        let nibbles = constant(1, |_| 0x0F);
        let high = self.shift(Shift::Right, 2, source, Count::Immediate(4))?;
        self.half_op(VPAND, high, high, nibbles);
        let low = self.temporary()?;
        self.half_op(VPAND, low, source, nibbles);
        let table = self.temporary()?;
        self.half_op(super::emit::VMOVDQU_LOAD, table, 0, counts);
        self.half_op(VPSHUFB, low, table, Operand::Register(low));
        self.half_op(VPSHUFB, high, table, Operand::Register(high));
        self.half_op(VPADDB, low, low, Operand::Register(high));
        if element == 8 {
            self.half_op(VPXOR, high, high, Operand::Register(high));
            self.half_op(vex(1, 1, 0xF6), low, low, Operand::Register(high)); // vpsadbw
        } else if element > 1 {
            // vpmaddubsw and vpmaddwd with ones add neighbours.
            self.half_op(vex(2, 1, 0x04), low, low, constant(1, |_| 1));
            if element == 4 {
                self.half_op(vex(1, 1, 0xF5), low, low, constant(2, |_| 1));
            }
        }
        Ok(low)
    }

    /// Elements in which `first & second` is zero.
    pub(super) fn is_zero(
        &mut self,
        element: u32,
        first: u8,
        second: Operand,
    ) -> Result<u8, LowerError> {
        let value = self.temporary()?;
        let zero = self.temporary()?;
        self.half_op(VPAND, value, first, second);
        self.half_op(VPXOR, zero, zero, Operand::Register(zero));
        self.half_op(
            compare_equal(element),
            value,
            value,
            Operand::Register(zero),
        );
        Ok(value)
    }

    /// Complement of `value`, limited to the elements in `mask`.
    pub(super) fn complement(&mut self, value: u8, mask: Option<u8>) {
        match mask {
            Some(mask) => self.half_op(VPANDN, value, value, Operand::Register(mask)),
            None => self.half_op(VPXOR, value, value, qwords(u64::MAX)),
        }
    }
}
