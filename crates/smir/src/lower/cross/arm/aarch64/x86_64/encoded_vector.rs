//! Integer and bitwise vector instructions that keep their A64 encoding.

use crate::ir::types::{OpWidth, VecElementType};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

use super::asm::*;
use super::encoded_instruction::Word;
use super::vector::splat;
use super::vector_integer::{add, subtract};
use super::vector_shift::VectorShift;
use super::vector_wide::{Accumulate, wide};
use super::{ACC, Aarch64X86_64Lowerer, HostFeatures};

/// How an instruction combines a constant with its destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ConstantUse {
    Replace,
    Or,
    /// Clear the bits that the constant has.
    Clear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VectorInstruction {
    /// `MOVI`, `MVNI`, `ORR`, `BIC` and `FMOV` with an immediate operand.
    Constant { value: u128, usage: ConstantUse },
    /// `DUP` of one element to a scalar.
    Scalar { elem: VecElementType, lane: u8 },
    /// `INS` of element `from` as element `to`.
    Insert {
        elem: VecElementType,
        to: u8,
        from: u8,
    },
    /// `EXT`: the bytes from `offset` on of both sources.
    Extract { offset: u8 },
    /// `SLI` and `SRI`. A count of the element size inserts nothing.
    ShiftInsert {
        left: bool,
        elem: VecElementType,
        amount: u8,
        scalar: bool,
    },
    /// `MUL`, `MLA` and `MLS` by element.
    Multiply {
        elem: VecElementType,
        accumulate: Accumulate,
    },
    /// `SMULL`, `SMLAL`, `SMLSL` and the unsigned ones by element.
    MultiplyLong {
        elem: VecElementType,
        signed: bool,
        accumulate: Accumulate,
    },
    /// `SQDMULL`, `SQDMLAL` and `SQDMLSL` by element.
    MultiplyDoubling {
        elem: VecElementType,
        accumulate: Accumulate,
        scalar: bool,
    },
    /// `SDOT`, `UDOT`, `USDOT` and `SUDOT`.
    DotProduct {
        /// Whether the bytes of the first and the second operand are signed.
        signed: [bool; 2],
        by_element: bool,
    },
    /// `FABS` and `FNEG` of halfwords, which only change signs.
    HalfSign { negate: bool },
}

/// The integer element of `8 << size` bits.
pub(super) fn element(size: u32) -> VecElementType {
    match size {
        0 => VecElementType::I8,
        1 => VecElementType::I16,
        2 => VecElementType::I32,
        _ => VecElementType::I64,
    }
}

/// `VFPExpandImm` of Arm DDI 0487 for a sign, `exponent` exponent bits and
/// `fraction` fraction bits.
fn expand_float(immediate: u64, exponent: u32, fraction: u32) -> u64 {
    let sign = immediate >> 7;
    let bit6 = immediate >> 6 & 1;
    let copies = exponent - 3;
    let high = sign << (copies + 1) | (bit6 ^ 1) << copies | bit6 * ((1 << copies) - 1);
    // The low bits of the immediate are two of the exponent and four of the
    // fraction.
    high << (fraction + 2) | (immediate & 0x3f) << (fraction - 4)
}

/// `AdvSIMDExpandImm` of Arm DDI 0487 and what the instruction does with it.
fn decode_constant(word: Word) -> Option<VectorInstruction> {
    if !word.matches(0x9ff8_0400, 0x0f00_0400) {
        return None;
    }
    let immediate = u64::from(word.field(16, 3) << 5 | word.field(5, 5));
    let mode = word.field(12, 4);
    let inverts = word.bit(29);
    let full = word.bit(30);
    if word.bit(11) {
        // FMOV of halfwords.
        let half = splat(expand_float(immediate, 5, 10), 2);
        return (mode == 0b1111 && !inverts).then(|| constant(word, half, ConstantUse::Replace));
    }
    let shift = 8 * (mode >> 1 & 3);
    let (value, usage) = match mode {
        0b0000..=0b0111 => (splat(immediate << shift, 4), mode & 1 != 0),
        0b1000..=0b1011 => (splat(immediate << (shift & 8), 2), mode & 1 != 0),
        0b1100 => (splat(immediate << 8 | 0xff, 4), false),
        0b1101 => (splat(immediate << 16 | 0xffff, 4), false),
        0b1110 if inverts => {
            let bytes = (0..8).filter(|bit| immediate >> bit & 1 != 0);
            let value = bytes.fold(0, |value, bit| value | 0xffu64 << (8 * bit));
            return Some(constant(word, splat(value, 8), ConstantUse::Replace));
        }
        0b1110 => (splat(immediate, 1), false),
        _ if inverts => {
            let value = splat(expand_float(immediate, 11, 52), 8);
            return full.then(|| constant(word, value, ConstantUse::Replace));
        }
        _ => (splat(expand_float(immediate, 8, 23), 4), false),
    };
    Some(match (usage, inverts) {
        (false, false) => constant(word, value, ConstantUse::Replace),
        (false, true) => constant(word, !value, ConstantUse::Replace),
        (true, false) => constant(word, value, ConstantUse::Or),
        (true, true) => constant(word, value, ConstantUse::Clear),
    })
}

fn constant(word: Word, value: u128, usage: ConstantUse) -> VectorInstruction {
    let value = if word.bit(30) {
        value
    } else {
        value & u128::from(u64::MAX)
    };
    VectorInstruction::Constant { value, usage }
}

/// Copies of elements, `EXT`, and shifts that insert.
fn decode_movement(word: Word) -> Option<VectorInstruction> {
    let selector = word.field(16, 5);
    let size = selector.trailing_zeros();
    let lane = (selector >> 1 >> size.min(4)) as u8;
    if word.matches(0xffe0_fc00, 0x5e00_0400) && size < 4 {
        return Some(VectorInstruction::Scalar {
            elem: element(size),
            lane,
        });
    }
    if word.matches(0xffe0_8400, 0x6e00_0400) && size < 4 {
        return Some(VectorInstruction::Insert {
            elem: element(size),
            to: lane,
            from: (word.field(11, 4) >> size) as u8,
        });
    }
    if word.matches(0xbfe0_8400, 0x2e00_0000) {
        let offset = word.field(11, 4) as u8;
        return (usize::from(offset) < word.vector_bytes())
            .then_some(VectorInstruction::Extract { offset });
    }
    let scalar = word.matches(0xdf80_0000, 0x5f00_0000);
    let is_shift = scalar || word.matches(0x9f80_0000, 0x0f00_0000);
    let left = match word.0 & 0x2000_fc00 {
        0x2000_5400 => true,
        0x2000_4400 => false,
        _ => return None,
    };
    let count = word.field(16, 7);
    if !is_shift || count < 8 {
        return None;
    }
    let size = 28 - count.leading_zeros();
    let bits = 8 << size;
    let allocated = if scalar {
        size == 3
    } else {
        size < 3 || word.bit(30)
    };
    allocated.then(|| VectorInstruction::ShiftInsert {
        left,
        elem: element(size),
        amount: if left { count - bits } else { 2 * bits - count } as u8,
        scalar,
    })
}

/// Multiplications with one element of the second operand, and dot products.
fn decode_multiplication(word: Word) -> Option<VectorInstruction> {
    use Accumulate::{Add, Replace, Subtract};
    let signed = !word.bit(29);
    // SDOT, UDOT and USDOT of vectors.
    if word.matches(0x9fe0_fc00, 0x0e80_9400) || word.matches(0xbfe0_fc00, 0x0e80_9c00) {
        let mixed = word.bit(11);
        return Some(VectorInstruction::DotProduct {
            signed: [signed && !mixed, signed],
            by_element: false,
        });
    }
    let scalar = word.matches(0xdf00_0400, 0x5f00_0000);
    if !scalar && !word.matches(0x9f00_0400, 0x0f00_0000) {
        return None;
    }
    let size = word.field(22, 2);
    let opcode = word.field(12, 4);
    let dot = |signed| VectorInstruction::DotProduct {
        signed,
        by_element: true,
    };
    if !scalar {
        match (opcode, size, signed) {
            (0b1110, 2, _) => return Some(dot([signed; 2])),
            // SUDOT and USDOT.
            (0b1111, 0, true) => return Some(dot([true, false])),
            (0b1111, 2, true) => return Some(dot([false, true])),
            _ => {}
        }
    }
    if !matches!(size, 1 | 2) {
        return None;
    }
    let elem = element(size);
    let long = |accumulate| VectorInstruction::MultiplyLong {
        elem,
        signed,
        accumulate,
    };
    let doubling = |accumulate| VectorInstruction::MultiplyDoubling {
        elem,
        accumulate,
        scalar,
    };
    let multiply = |accumulate| VectorInstruction::Multiply { elem, accumulate };
    Some(match (opcode, signed, scalar) {
        (0b1000, true, false) => multiply(Replace),
        (0b0000, false, false) => multiply(Add),
        (0b0100, false, false) => multiply(Subtract),
        (0b1010, _, false) => long(Replace),
        (0b0010, _, false) => long(Add),
        (0b0110, _, false) => long(Subtract),
        (0b1011, true, _) => doubling(Replace),
        (0b0011, true, _) => doubling(Add),
        (0b0111, true, _) => doubling(Subtract),
        _ => return None,
    })
}

impl VectorInstruction {
    pub(super) fn decode(word: Word) -> Option<Self> {
        // FABS and FNEG of halfwords.
        if word.matches(0x9fff_fc00, 0x0ef8_f800) {
            return Some(Self::HalfSign {
                negate: word.bit(29),
            });
        }
        // FMOV of a scalar with an immediate operand.
        if word.matches(0xff20_1fe0, 0x1e20_1000) {
            let (exponent, fraction) = match word.field(22, 2) {
                0 => (8, 23),
                1 => (11, 52),
                3 => (5, 10),
                _ => return None,
            };
            let value = expand_float(word.field(13, 8).into(), exponent, fraction);
            return Some(Self::Constant {
                value: value.into(),
                usage: ConstantUse::Replace,
            });
        }
        decode_constant(word)
            .or_else(|| decode_movement(word))
            .or_else(|| decode_multiplication(word))
    }

    pub(super) fn is_inline(&self, host: &HostFeatures) -> bool {
        match self {
            Self::Multiply { elem, .. } => host.sse42 || elem.bytes() == 2,
            Self::MultiplyLong { .. } | Self::MultiplyDoubling { .. } => host.sse42,
            _ => true,
        }
    }
}

impl Aarch64X86_64Lowerer {
    /// Returns the jumps for results that need the CPU.
    pub(super) fn lower_encoded_vector(
        &mut self,
        word: Word,
        instruction: VectorInstruction,
    ) -> Result<Vec<usize>, LowerError> {
        let dst = word.vd();
        let mut bytes = word.vector_bytes();
        let mut slow = Vec::new();
        match instruction {
            VectorInstruction::Constant { value, usage } => {
                if usage == ConstantUse::Replace {
                    let work = self.dst_vector(dst, X2);
                    self.load_constant(work, value);
                    self.write_vector(dst, work)?;
                    return Ok(slow);
                }
                let combine = if usage == ConstantUse::Or { POR } else { PANDN };
                let old = self.read_vector(dst, X0)?;
                self.load_constant(X1, value);
                self.vector_op(combine, X2, X1, old);
            }
            VectorInstruction::Scalar { elem, lane } => {
                let source = self.read_vector(word.vn(), X0)?;
                self.emit_splat_lane(X2, source, elem, lane);
                bytes = elem.bytes() as usize;
            }
            VectorInstruction::Insert { elem, to, from } => {
                self.emit_insert(word, elem, to, from)?;
                bytes = 16;
            }
            VectorInstruction::Extract { offset } => {
                let first = self.read_vector(word.vn(), X0)?;
                let second = self.read_vector(word.vm(), X1)?;
                if bytes == 8 {
                    self.vector_op(PUNPCKLQDQ, X2, first, second);
                    self.vector_shift_imm(PSRLDQ, X2, offset);
                } else if self.host.sse42 {
                    self.vector_op_imm(PALIGNR, X2, second, first, offset);
                } else {
                    self.copy_vector(X2, first);
                    self.vector_shift_imm(PSRLDQ, X2, offset);
                    self.copy_vector(X3, second);
                    self.vector_shift_imm(PSLLDQ, X3, 16 - offset);
                    self.sse(POR, X2, X3);
                }
            }
            VectorInstruction::ShiftInsert {
                left,
                elem,
                amount,
                scalar,
            } => {
                if scalar {
                    bytes = 8;
                }
                self.emit_shift_insert(word, left, elem, amount)?;
            }
            VectorInstruction::Multiply { elem, accumulate } => {
                self.load_indexed_element(word, elem)?;
                let first = self.read_vector(word.vn(), X0)?;
                let multiply = if elem.bytes() == 2 { PMULLW } else { PMULLD };
                self.vector_op(multiply, X2, first, X1);
                self.emit_accumulate(word, elem, accumulate)?;
            }
            VectorInstruction::MultiplyLong {
                elem,
                signed,
                accumulate,
            } => {
                self.load_indexed_element(word, elem)?;
                let first = self.read_vector(word.vn(), X0)?;
                self.emit_long_multiply(first, X1, elem, signed, word.bit(30));
                self.emit_accumulate(word, wide(elem), accumulate)?;
                bytes = 16;
            }
            VectorInstruction::MultiplyDoubling {
                elem,
                accumulate,
                scalar,
            } => {
                let result = wide(elem);
                bytes = if scalar { result.bytes() as usize } else { 16 };
                self.load_indexed_element(word, elem)?;
                let first = self.read_vector(word.vn(), X0)?;
                let upper = !scalar && word.bit(30);
                self.emit_long_multiply(first, X1, elem, true, upper);
                slow = self.emit_doubling_accumulate(dst, result, accumulate, bytes)?;
            }
            VectorInstruction::DotProduct { signed, by_element } => {
                if by_element {
                    self.load_indexed_element(word, VecElementType::I32)?;
                } else {
                    self.load_vector(word.vm(), X1)?;
                }
                let first = self.read_vector(word.vn(), X0)?;
                self.emit_dot_product(first, X1, signed);
                self.emit_accumulate(word, VecElementType::I32, Accumulate::Add)?;
            }
            VectorInstruction::HalfSign { negate } => {
                let source = self.read_vector(word.vn(), X0)?;
                let (op, mask) = if negate {
                    (PXOR, 0x8000)
                } else {
                    (PAND, 0x7fff)
                };
                self.load_constant(X1, splat(mask, 2));
                self.vector_op(op, X2, source, X1);
            }
        }
        self.write_extent(dst, X2, bytes)?;
        Ok(slow)
    }

    /// Set each element of `X1` to the selected element of the second operand.
    pub(super) fn load_indexed_element(
        &mut self,
        word: Word,
        elem: VecElementType,
    ) -> Result<(), LowerError> {
        let Some((register, lane)) = word.indexed_element(elem.bytes()) else {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 instruction {:#010x}", word.0),
            });
        };
        let source = self.read_vector(register, X1)?;
        self.emit_splat_lane(X1, source, elem, lane);
        Ok(())
    }

    /// Combine the elements of `X2` with those of the destination.
    fn emit_accumulate(
        &mut self,
        word: Word,
        elem: VecElementType,
        accumulate: Accumulate,
    ) -> Result<(), LowerError> {
        if accumulate == Accumulate::Replace {
            return Ok(());
        }
        let old = self.read_vector(word.vd(), X3)?;
        if accumulate == Accumulate::Add {
            self.sse(add(elem), X2, old);
        } else {
            self.vector_op(subtract(elem), X2, old, X2);
        }
        Ok(())
    }

    /// Set `X2` to the destination with one replaced element.
    fn emit_insert(
        &mut self,
        word: Word,
        elem: VecElementType,
        to: u8,
        from: u8,
    ) -> Result<(), LowerError> {
        let bytes = elem.bytes();
        let source = self.read_vector(word.vn(), X0)?;
        if bytes == 8 {
            let old = self.read_vector(word.vd(), X1)?;
            if to == 0 {
                self.vector_op_imm(SHUFPD, X2, source, old, from | 0b10);
            } else {
                self.vector_op_imm(SHUFPD, X2, old, source, from << 1);
            }
            return Ok(());
        }
        if bytes == 4 && self.host.sse42 {
            self.load_vector(word.vd(), X2)?;
            self.sse_imm(INSERTPS, X2, source, from << 6 | to << 4);
            return Ok(());
        }
        self.emit_extract_element(ACC, source, bytes, from);
        if bytes == 2 || self.host.sse42 {
            self.load_vector(word.vd(), X2)?;
            self.emit_insert_element(X2, ACC, bytes, to);
            return Ok(());
        }
        let block = Self::frame_mem(self.call_block());
        let old = self.read_vector(word.vd(), X2)?;
        self.store_vector128(block, old);
        let width = if bytes == 1 {
            OpWidth::W8
        } else {
            OpWidth::W32
        };
        let offset = i32::from(to) * bytes as i32;
        self.asm()
            .emit_mov_mr(block.base, block.disp + offset, ACC, width);
        self.load_vector128(X2, block);
        Ok(())
    }

    /// Set `X2` to the shifted source, with bits of the destination where the
    /// shift would leave zeros.
    fn emit_shift_insert(
        &mut self,
        word: Word,
        left: bool,
        elem: VecElementType,
        amount: u8,
    ) -> Result<(), LowerError> {
        let bits = 8 * elem.bytes();
        let ones = u64::MAX >> (64 - bits);
        let (shift, inserted) = if left {
            (VectorShift::Left, ones << amount & ones)
        } else {
            let inserted = ones.checked_shr(u32::from(amount)).unwrap_or(0);
            (VectorShift::Right { signed: false }, inserted)
        };
        if u32::from(amount) < bits {
            self.load_vector(word.vn(), X2)?;
            self.emit_shift_elements(shift, X2, elem, amount);
        } else {
            self.zero_vector(X2);
        }
        let old = self.read_vector(word.vd(), X0)?;
        self.load_constant(X3, !splat(inserted, elem.bytes()));
        self.sse(PAND, X3, old);
        self.sse(POR, X2, X3);
        Ok(())
    }

    /// Set `X2` to the sums of four products of bytes each. Uses `X3` and `X4`.
    pub(super) fn emit_dot_product(&mut self, first: PhysReg, second: PhysReg, signed: [bool; 2]) {
        for (odd, sum, other) in [(false, X2, X3), (true, X3, X4)] {
            for (register, source, signed) in [(sum, first, signed[0]), (other, second, signed[1])]
            {
                // Extend the even or the odd bytes to halfwords.
                self.copy_vector(register, source);
                if !odd {
                    self.vector_shift_imm(PSLLW_IMM, register, 8);
                }
                let extend = if signed { PSRAW_IMM } else { PSRLW_IMM };
                self.vector_shift_imm(extend, register, 8);
            }
            self.sse(PMADDWD, sum, other);
        }
        self.sse(PADDD, X2, X3);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(word: u32) -> (u128, ConstantUse) {
        match VectorInstruction::decode(Word(word)) {
            Some(VectorInstruction::Constant { value, usage }) => (value, usage),
            other => panic!("{word:#010x}: {other:?}"),
        }
    }

    #[test]
    fn constants_follow_the_encoding() {
        use ConstantUse::{Clear, Or, Replace};
        for (word, expected) in [
            // movi v0.2s, #0x12, lsl #16
            (0x0f00_4640, (0x0012_0000_0012_0000, Replace)),
            // movi v0.8h, #0x12, lsl #8
            (0x4f00_a640, (splat(0x1200, 2), Replace)),
            // mvni v0.4s, #0x80, msl #8
            (0x6f04_c400, (splat(0xffff_7f00, 4), Replace)),
            // movi v0.2d, #0xff0000000000ff00
            (0x6f04_e440, (splat(0xff00_0000_0000_ff00, 8), Replace)),
            // orr v0.4s, #1, lsl #24
            (0x4f00_7420, (splat(0x0100_0000, 4), Or)),
            // bic v0.8h, #1
            (0x6f00_9420, (splat(1, 2), Clear)),
            // fmov v0.4s, #-1.0
            (0x4f07_f600, (splat((-1f32).to_bits().into(), 4), Replace)),
            // fmov v0.2d, #0.5
            (0x6f03_f400, (splat(0.5f64.to_bits(), 8), Replace)),
            // fmov v0.2s, #2.0
            (0x0f00_f400, (0x4000_0000_4000_0000, Replace)),
            // fmov v0.8h, #1.0
            (0x4f03_fe00, (splat(0x3c00, 2), Replace)),
            // fmov s1, #2.0, fmov d2, #1.0 and fmov h1, #-1.0
            (0x1e20_1001, (u128::from(2f32.to_bits()), Replace)),
            (0x1e6e_1002, (u128::from(1f64.to_bits()), Replace)),
            (0x1efe_1001, (0xbc00, Replace)),
        ] {
            assert_eq!(value(word), expected, "{word:#010x}");
        }
        // The doubleword FMOV needs the full register.
        assert_eq!(VectorInstruction::decode(Word(0x2f03_f400)), None);
    }

    #[test]
    fn shifts_and_lanes_follow_the_encoding() {
        use VecElementType::{I8, I16, I64};
        for (word, expected) in [
            // sli v20.8h, v4.8h, #1
            (
                0x6f11_5494,
                Some(VectorInstruction::ShiftInsert {
                    left: true,
                    elem: I16,
                    amount: 1,
                    scalar: false,
                }),
            ),
            // sri d8, d8, #37
            (
                0x7f5b_4508,
                Some(VectorInstruction::ShiftInsert {
                    left: false,
                    elem: I64,
                    amount: 37,
                    scalar: true,
                }),
            ),
            // sli with doublewords in half a register
            (0x2f41_5494, None),
            // mov b7, v26.b[12]
            (
                0x5e19_0747,
                Some(VectorInstruction::Scalar { elem: I8, lane: 12 }),
            ),
            // mov v9.h[7], v12.h[7]
            (
                0x6e1e_7589,
                Some(VectorInstruction::Insert {
                    elem: I16,
                    to: 7,
                    from: 7,
                }),
            ),
            // ext v0.8b, v1.8b, v2.8b, #9
            (0x2e02_4820, None),
        ] {
            let decoded = VectorInstruction::decode(Word(word));
            assert_eq!(decoded, expected, "{word:#010x}");
        }
    }
}
