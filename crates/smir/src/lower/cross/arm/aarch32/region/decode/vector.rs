//! Advanced SIMD data processing.
//!
//! The classes and field names are those of the A32 encodings. A form that
//! the architecture leaves undefined has no operation here, so the helper
//! takes its exception.

use super::super::simd::SimdOp;
use super::super::vector::{
    Constant, Crypto, Float, FloatUnary, Integer, Logic, Long, Permute, Shift, Unary, Vector,
};
use super::Decoder;
use rax_model_arm::decoder::{Aarch32Decoder, Mnemonic};

/// Turns `on` into the element of a pair of signed and unsigned operations.
fn by_sign<T: Copy>(unsigned: bool, pair: (T, T)) -> T {
    if unsigned { pair.1 } else { pair.0 }
}

impl Decoder<'_> {
    /// Data processing on vectors. The caller has turned a T32 instruction
    /// into its A32 equivalent.
    pub(super) fn vector_operation(&self) -> Option<SimdOp> {
        if !self.config.fp.simd {
            return None;
        }
        self.crypto()
            .or_else(|| self.multiply_accumulate_long())
            .or_else(|| self.complex_numbers())
            .or_else(|| self.byte_products())
            .or_else(|| self.brain_products())
            .or_else(|| {
                if self.raw >> 25 != 0b1111_001 {
                    return None;
                }
                match (self.bit(23), self.bit(4)) {
                    (false, _) => self.three_same(),
                    (true, true) if self.field(19, 3) == 0 && !self.bit(7) => {
                        self.modified_immediate()
                    }
                    (true, true) => self.shift_immediate(),
                    (true, false) if self.field(20, 2) != 3 => {
                        if self.bit(6) {
                            self.three_with_scalar()
                        } else {
                            self.three_different()
                        }
                    }
                    (true, false) if !self.bit(24) => self.extract(),
                    (true, false) => match self.field(10, 2) {
                        0 | 1 => self.two_registers(),
                        2 => self.table_lookup(),
                        _ => self.duplicate_lane(),
                    },
                }
            })
            .map(SimdOp::Vector)
    }

    fn vector_d(&self) -> u8 {
        (self.field(22, 1) << 4 | self.field(12, 4)) as u8
    }

    fn vector_n(&self) -> u8 {
        (self.field(7, 1) << 4 | self.field(16, 4)) as u8
    }

    fn vector_m(&self) -> u8 {
        (self.field(5, 1) << 4 | self.field(0, 4)) as u8
    }

    /// The Q bit of the classes that have it in bit 6. `None` if a quadword
    /// operand names an odd register.
    fn quad(&self, registers: &[u8]) -> Option<bool> {
        let quad = self.bit(6);
        (!quad || are_even(registers)).then_some(quad)
    }

    /// Three registers of the same length.
    fn three_same(&self) -> Option<Vector> {
        let (d, n, m) = (self.vector_d(), self.vector_n(), self.vector_m());
        let quad = self.quad(&[d, n, m])?;
        let unsigned = self.bit(24);
        let opcode = self.field(8, 4);
        let second = self.bit(4);
        if (opcode, second) == (0b0001, true) {
            let op = match (unsigned, self.field(20, 2)) {
                (false, 0) => Logic::And,
                (false, 1) => Logic::Bic,
                (false, 2) => Logic::Orr,
                (false, _) => Logic::Orn,
                (true, 0) => Logic::Eor,
                (true, 1) => Logic::Bsl,
                (true, 2) => Logic::Bit,
                (true, _) => Logic::Bif,
            };
            return Some(Vector::Logic { op, quad, d, n, m });
        }
        let size = self.field(20, 2) as u8;
        if second && unsigned && matches!(opcode, 0b1011 | 0b1100) {
            return matches!(size, 1 | 2).then_some(Vector::RoundingAccumulate {
                subtract: opcode == 0b1100,
                size,
                quad,
                d,
                n,
                m,
                lane: None,
            });
        }
        if opcode >= 0b1100 {
            return self.three_same_float(quad, d, n, m);
        }
        let is_shift = matches!(opcode, 0b0100 | 0b0101);
        let has_doublewords =
            is_shift || matches!((opcode, second), (0b0000 | 0b0010, true) | (0b1000, false));
        if size == 3 && !has_doublewords {
            return None;
        }
        let op = match (opcode, second) {
            (0b0000, false) => by_sign(unsigned, (Integer::Shadd, Integer::Uhadd)),
            (0b0000, true) => by_sign(unsigned, (Integer::Sqadd, Integer::Uqadd)),
            (0b0001, _) => by_sign(unsigned, (Integer::Srhadd, Integer::Urhadd)),
            (0b0010, false) => by_sign(unsigned, (Integer::Shsub, Integer::Uhsub)),
            (0b0010, true) => by_sign(unsigned, (Integer::Sqsub, Integer::Uqsub)),
            (0b0011, false) => by_sign(unsigned, (Integer::Cmgt, Integer::Cmhi)),
            (0b0011, true) => by_sign(unsigned, (Integer::Cmge, Integer::Cmhs)),
            (0b0100, false) => by_sign(unsigned, (Integer::Sshl, Integer::Ushl)),
            (0b0100, true) => by_sign(unsigned, (Integer::Sqshl, Integer::Uqshl)),
            (0b0101, false) => by_sign(unsigned, (Integer::Srshl, Integer::Urshl)),
            (0b0101, true) => by_sign(unsigned, (Integer::Sqrshl, Integer::Uqrshl)),
            (0b0110, false) => by_sign(unsigned, (Integer::Smax, Integer::Umax)),
            (0b0110, true) => by_sign(unsigned, (Integer::Smin, Integer::Umin)),
            (0b0111, false) => by_sign(unsigned, (Integer::Sabd, Integer::Uabd)),
            (0b0111, true) => by_sign(unsigned, (Integer::Saba, Integer::Uaba)),
            (0b1000, false) => by_sign(unsigned, (Integer::Add, Integer::Sub)),
            (0b1000, true) => by_sign(unsigned, (Integer::Cmtst, Integer::Cmeq)),
            (0b1001, false) => by_sign(unsigned, (Integer::Mla, Integer::Mls)),
            (0b1001, true) if !unsigned => Integer::Mul,
            (0b1001, true) if size == 0 => Integer::Pmul,
            (0b1010, false) if !quad => by_sign(unsigned, (Integer::Smaxp, Integer::Umaxp)),
            (0b1010, true) if !quad => by_sign(unsigned, (Integer::Sminp, Integer::Uminp)),
            (0b1011, false) if size != 0 => {
                by_sign(unsigned, (Integer::Sqdmulh, Integer::Sqrdmulh))
            }
            (0b1011, true) if !unsigned && !quad => Integer::Addp,
            _ => return None,
        };
        // The register that holds the shift distances is Vn.
        let (n, m) = if is_shift { (m, n) } else { (n, m) };
        Some(Vector::Integer {
            op,
            size,
            quad,
            d,
            n,
            m,
            lane: None,
        })
    }

    /// The floating-point part of the three-register class. Bit 20 selects
    /// half precision and bit 21 the second operation of a pair.
    fn three_same_float(&self, quad: bool, d: u8, n: u8, m: u8) -> Option<Vector> {
        let size = if self.bit(20) { 1 } else { 2 };
        let accumulates =
            self.field(8, 4) == 0b1101 && self.bit(4) && !self.bit(24) && !self.in_undefined_half();
        if accumulates {
            return Some(Vector::MultiplyAccumulate {
                subtract: self.bit(21),
                size,
                quad,
                d,
                n,
                m,
                lane: None,
            });
        }
        let selectors = (self.field(8, 4), self.bit(4), self.bit(24), self.bit(21));
        if let (0b1111, true, false, square_root) = selectors
            && !self.in_undefined_half()
        {
            return Some(Vector::Step {
                square_root,
                size,
                quad,
                d,
                n,
                m,
            });
        }
        let op = match selectors {
            (0b1100, true, false, false) => Float::Fmla,
            (0b1100, true, false, true) => Float::Fmls,
            (0b1101, false, false, false) => Float::Fadd,
            (0b1101, false, false, true) => Float::Fsub,
            (0b1101, false, true, false) if !quad => Float::Faddp,
            (0b1101, false, true, true) => Float::Fabd,
            (0b1101, true, true, false) => Float::Fmul,
            (0b1110, false, false, false) => Float::Fcmeq,
            (0b1110, false, true, false) => Float::Fcmge,
            (0b1110, false, true, true) => Float::Fcmgt,
            (0b1110, true, true, false) => Float::Facge,
            (0b1110, true, true, true) => Float::Facgt,
            (0b1111, false, false, false) => Float::Fmax,
            (0b1111, false, false, true) => Float::Fmin,
            (0b1111, false, true, false) if !quad => Float::Fmaxp,
            (0b1111, false, true, true) if !quad => Float::Fminp,
            (0b1111, true, true, false) => Float::Fmaxnm,
            (0b1111, true, true, true) => Float::Fminnm,
            _ => return None,
        };
        if self.in_undefined_half() {
            return None;
        }
        Some(Vector::Float {
            op,
            size,
            quad,
            d,
            n,
            m,
            lane: None,
        })
    }

    /// Whether this is a half-precision instruction in an IT block, which
    /// the architecture does not define.
    fn in_undefined_half(&self) -> bool {
        self.in_it && self.bit(20)
    }

    /// Three registers of different lengths.
    fn three_different(&self) -> Option<Vector> {
        let (d, n, m) = (self.vector_d(), self.vector_n(), self.vector_m());
        let size = self.field(20, 2) as u8;
        let unsigned = self.bit(24);
        let op = match self.field(8, 4) {
            0b0000 => by_sign(unsigned, (Long::Saddl, Long::Uaddl)),
            0b0001 => by_sign(unsigned, (Long::Saddw, Long::Uaddw)),
            0b0010 => by_sign(unsigned, (Long::Ssubl, Long::Usubl)),
            0b0011 => by_sign(unsigned, (Long::Ssubw, Long::Usubw)),
            0b0100 => by_sign(unsigned, (Long::Addhn, Long::Raddhn)),
            0b0101 => by_sign(unsigned, (Long::Sabal, Long::Uabal)),
            0b0110 => by_sign(unsigned, (Long::Subhn, Long::Rsubhn)),
            0b0111 => by_sign(unsigned, (Long::Sabdl, Long::Uabdl)),
            0b1000 => by_sign(unsigned, (Long::Smlal, Long::Umlal)),
            0b1010 => by_sign(unsigned, (Long::Smlsl, Long::Umlsl)),
            0b1100 => by_sign(unsigned, (Long::Smull, Long::Umull)),
            0b1001 if !unsigned && size != 0 => Long::Sqdmlal,
            0b1011 if !unsigned && size != 0 => Long::Sqdmlsl,
            0b1101 if !unsigned && size != 0 => Long::Sqdmull,
            0b1110 if !unsigned && size == 0 => Long::Pmull,
            _ => return None,
        };
        let quadwords_are_even = if op.narrows() {
            are_even(&[n, m])
        } else {
            are_even(&[d]) && (!op.is_wide() || are_even(&[n]))
        };
        quadwords_are_even.then_some(Vector::Long {
            op,
            size,
            d,
            n,
            m,
            lane: None,
        })
    }

    /// Two registers and an element of a third one.
    fn three_with_scalar(&self) -> Option<Vector> {
        let (d, n) = (self.vector_d(), self.vector_n());
        let size = self.field(20, 2) as u8;
        let (m, lane) = match size {
            1 => (
                self.field(0, 3) as u8,
                self.field(5, 1) << 1 | self.field(3, 1),
            ),
            2 => (self.field(0, 4) as u8, self.field(5, 1)),
            _ => return None,
        };
        let lane = Some(lane as u8);
        // The bit that selects quadwords, or unsigned elements in the
        // lengthening forms.
        let selector = self.bit(24);
        let opcode = self.field(8, 4);
        let long = match opcode {
            0b0010 => Some(by_sign(selector, (Long::Smlal, Long::Umlal))),
            0b0110 => Some(by_sign(selector, (Long::Smlsl, Long::Umlsl))),
            0b1010 => Some(by_sign(selector, (Long::Smull, Long::Umull))),
            0b0011 if !selector => Some(Long::Sqdmlal),
            0b0111 if !selector => Some(Long::Sqdmlsl),
            0b1011 if !selector => Some(Long::Sqdmull),
            _ => None,
        };
        if let Some(op) = long {
            return are_even(&[d]).then_some(Vector::Long {
                op,
                size,
                d,
                n,
                m,
                lane,
            });
        }
        let quad = selector;
        if quad && !are_even(&[d, n]) {
            return None;
        }
        let integer = |op: Integer| Vector::Integer {
            op,
            size,
            quad,
            d,
            n,
            m,
            lane,
        };
        let is_undefined_float = self.in_it && size == 1;
        Some(match opcode {
            0b0000 => integer(Integer::Mla),
            0b0100 => integer(Integer::Mls),
            0b1000 => integer(Integer::Mul),
            0b1100 => integer(Integer::Sqdmulh),
            0b1101 => integer(Integer::Sqrdmulh),
            0b1110 | 0b1111 => Vector::RoundingAccumulate {
                subtract: opcode == 0b1111,
                size,
                quad,
                d,
                n,
                m,
                lane,
            },
            0b0001 | 0b0101 if !is_undefined_float => Vector::MultiplyAccumulate {
                subtract: opcode == 0b0101,
                size,
                quad,
                d,
                n,
                m,
                lane,
            },
            0b1001 if !is_undefined_float => Vector::Float {
                op: Float::Fmul,
                size,
                quad,
                d,
                n,
                m,
                lane,
            },
            _ => return None,
        })
    }

    /// VFMAL and VFMSL. The operands of the doubleword form are S registers.
    fn multiply_accumulate_long(&self) -> Option<Vector> {
        if !matches!(self.insn.mnemonic, Mnemonic::VFMAL | Mnemonic::VFMLS) || self.in_it {
            return None;
        }
        let d = self.vector_d();
        let quad = self.quad(&[d])?;
        let word = |number: u32, extra: u32| {
            if quad {
                ((extra << 4 | number) * 2) as u8
            } else {
                (number << 1 | extra) as u8
            }
        };
        let n = word(self.field(16, 4), self.field(7, 1));
        let has_vector_operand = self.raw >> 24 == 0b1111_1100;
        let (subtract, m, lane) = if has_vector_operand {
            let m = word(self.field(0, 4), self.field(5, 1));
            (self.bit(23), m, None)
        } else if quad {
            let lane = self.field(5, 1) << 1 | self.field(3, 1);
            (self.bit(20), word(self.field(0, 3), 0), Some(lane as u8))
        } else {
            let m = word(self.field(0, 3), self.field(5, 1));
            (self.bit(20), m, Some(self.field(3, 1) as u8))
        };
        Some(Vector::MultiplyAccumulateLong {
            subtract,
            quad,
            d,
            n,
            m,
            lane,
        })
    }

    /// Two registers and miscellaneous operations.
    fn two_registers(&self) -> Option<Vector> {
        let (d, m) = (self.vector_d(), self.vector_m());
        let size = self.field(18, 2) as u8;
        let opcode = self.field(7, 4);
        match self.field(16, 2) {
            0b00 => self.reversals_and_counts(size, opcode, d, m),
            0b01 => self.zero_comparisons(size, opcode, d, m),
            0b10 => self.permutes_and_narrowing(size, opcode, d, m),
            _ => self.estimates_and_conversions(size, opcode, d, m),
        }
    }

    fn reversals_and_counts(&self, size: u8, opcode: u32, d: u8, m: u8) -> Option<Vector> {
        let (op, sizes) = match opcode {
            0b0000 => (Unary::Rev64, 3),
            0b0001 => (Unary::Rev32, 2),
            0b0010 => (Unary::Rev16, 1),
            0b0100 => (Unary::Saddlp, 3),
            0b0101 => (Unary::Uaddlp, 3),
            0b1000 => (Unary::Cls, 3),
            0b1001 => (Unary::Clz, 3),
            0b1010 => (Unary::Cnt, 1),
            0b1011 => (Unary::Not, 1),
            0b1100 => (Unary::Sadalp, 3),
            0b1101 => (Unary::Uadalp, 3),
            0b1110 => (Unary::Sqabs, 3),
            0b1111 => (Unary::Sqneg, 3),
            _ => return None,
        };
        (size < sizes).then_some(Vector::Unary {
            op,
            size,
            quad: self.quad(&[d, m])?,
            d,
            m,
        })
    }

    fn zero_comparisons(&self, size: u8, opcode: u32, d: u8, m: u8) -> Option<Vector> {
        let quad = self.quad(&[d, m])?;
        let is_float = opcode >> 3 != 0;
        if is_float {
            if size == 0 || size == 3 || size == 1 && self.in_it {
                return None;
            }
            let op = match opcode & 7 {
                0b000 => FloatUnary::FcmgtZero,
                0b001 => FloatUnary::FcmgeZero,
                0b010 => FloatUnary::FcmeqZero,
                0b011 => FloatUnary::FcmleZero,
                0b100 => FloatUnary::FcmltZero,
                0b110 => FloatUnary::Fabs,
                0b111 => FloatUnary::Fneg,
                _ => return None,
            };
            return Some(Vector::FloatUnary {
                op,
                size,
                quad,
                d,
                m,
            });
        }
        let op = match opcode {
            0b000 => Unary::CmgtZero,
            0b001 => Unary::CmgeZero,
            0b010 => Unary::CmeqZero,
            0b011 => Unary::CmleZero,
            0b100 => Unary::CmltZero,
            0b110 => Unary::Abs,
            0b111 => Unary::Neg,
            _ => return None,
        };
        (size != 3).then_some(Vector::Unary {
            op,
            size,
            quad,
            d,
            m,
        })
    }

    fn permutes_and_narrowing(&self, size: u8, opcode: u32, d: u8, m: u8) -> Option<Vector> {
        let second = self.bit(6);
        let permute = |op: Permute, quad: bool| Vector::Permute {
            // The architecture leaves the result unknown if the registers
            // are the same. The interpreter keeps the value.
            op: if d == m { Permute::Swap } else { op },
            size,
            quad,
            d,
            m,
        };
        let unary = |op: Unary, quad: bool| Vector::Unary {
            op,
            size,
            quad,
            d,
            m,
        };
        let float = |op: FloatUnary, quad: bool, size: u8| Vector::FloatUnary {
            op,
            size,
            quad,
            d,
            m,
        };
        match opcode {
            0b0000 if size == 0 => Some(permute(Permute::Swap, self.quad(&[d, m])?)),
            0b0001 if size != 3 => Some(permute(Permute::Transpose, self.quad(&[d, m])?)),
            0b0010 | 0b0011 if size < 2 || size == 2 && second => {
                let op = if opcode == 0b0010 {
                    Permute::Unzip
                } else {
                    Permute::Zip
                };
                Some(permute(op, self.quad(&[d, m])?))
            }
            0b0100 | 0b0101 if size != 3 && are_even(&[m]) => {
                let op = match (opcode, second) {
                    (0b0100, false) => Unary::Xtn,
                    (0b0100, true) => Unary::Sqxtun,
                    (_, false) => Unary::Sqxtn,
                    (_, true) => Unary::Uqxtn,
                };
                Some(unary(op, false))
            }
            0b0110 if !second && size != 3 && are_even(&[d]) => Some(unary(Unary::Shll, true)),
            0b1000 | 0b1001 | 0b1010 | 0b1011 | 0b1101 | 0b1111
                if size == 2 || size == 1 && !self.in_it =>
            {
                let op = match opcode {
                    0b1000 => FloatUnary::Frintn,
                    0b1001 => FloatUnary::Frintx,
                    0b1010 => FloatUnary::Frinta,
                    0b1011 => FloatUnary::Frintz,
                    0b1101 => FloatUnary::Frintm,
                    _ => FloatUnary::Frintp,
                };
                Some(float(op, self.quad(&[d, m])?, size))
            }
            0b1100 if !second && size == 1 && are_even(&[m]) => {
                Some(float(FloatUnary::Fcvtn, false, 2))
            }
            0b1100 if second && size == 1 && are_even(&[m]) => {
                Some(float(FloatUnary::Bfcvtn, false, 2))
            }
            0b1110 if !second && size == 1 && are_even(&[d]) => {
                Some(float(FloatUnary::Fcvtl, true, 2))
            }
            _ => None,
        }
    }

    fn estimates_and_conversions(&self, size: u8, opcode: u32, d: u8, m: u8) -> Option<Vector> {
        let op = match opcode {
            0b0000 => FloatUnary::Fcvtas,
            0b0001 => FloatUnary::Fcvtau,
            0b0010 => FloatUnary::Fcvtns,
            0b0011 => FloatUnary::Fcvtnu,
            0b0100 => FloatUnary::Fcvtps,
            0b0101 => FloatUnary::Fcvtpu,
            0b0110 => FloatUnary::Fcvtms,
            0b0111 => FloatUnary::Fcvtmu,
            0b1000 if size == 2 => FloatUnary::Urecpe,
            0b1001 if size == 2 => FloatUnary::Ursqrte,
            0b1010 => FloatUnary::Frecpe,
            0b1011 => FloatUnary::Frsqrte,
            0b1100 => FloatUnary::Scvtf,
            0b1101 => FloatUnary::Ucvtf,
            0b1110 => FloatUnary::Fcvtzs,
            0b1111 => FloatUnary::Fcvtzu,
            _ => return None,
        };
        let is_defined = size == 2 || size == 1 && !self.in_it;
        is_defined.then_some(Vector::FloatUnary {
            op,
            size,
            quad: self.quad(&[d, m])?,
            d,
            m,
        })
    }

    /// Two registers and a shift amount. L:imm6 has the layout of the A64
    /// field immh:immb.
    fn shift_immediate(&self) -> Option<Vector> {
        let (d, m) = (self.vector_d(), self.vector_m());
        let immediate = (self.field(7, 1) << 6 | self.field(16, 6)) as u8;
        let unsigned = self.bit(24);
        let opcode = self.field(8, 4);
        if opcode >= 0b1100 {
            return self.vector_fixed(d, m);
        }
        let second = self.bit(6);
        if opcode < 0b1000 {
            let op = match opcode {
                0b0000 => by_sign(unsigned, (Shift::Sshr, Shift::Ushr)),
                0b0001 => by_sign(unsigned, (Shift::Ssra, Shift::Usra)),
                0b0010 => by_sign(unsigned, (Shift::Srshr, Shift::Urshr)),
                0b0011 => by_sign(unsigned, (Shift::Srsra, Shift::Ursra)),
                0b0100 if unsigned => Shift::Sri,
                0b0101 => by_sign(unsigned, (Shift::Shl, Shift::Sli)),
                0b0110 if unsigned => Shift::Sqshlu,
                0b0111 => by_sign(unsigned, (Shift::Sqshl, Shift::Uqshl)),
                _ => return None,
            };
            return Some(Vector::Shift {
                op,
                immediate,
                quad: self.quad(&[d, m])?,
                d,
                m,
            });
        }
        if immediate >= 64 {
            return None;
        }
        let op = match (opcode, second) {
            (0b1000, false) => by_sign(unsigned, (Shift::Shrn, Shift::Sqshrun)),
            (0b1000, true) => by_sign(unsigned, (Shift::Rshrn, Shift::Sqrshrun)),
            (0b1001, false) => by_sign(unsigned, (Shift::Sqshrn, Shift::Uqshrn)),
            (0b1001, true) => by_sign(unsigned, (Shift::Sqrshrn, Shift::Uqrshrn)),
            (0b1010, false) => by_sign(unsigned, (Shift::Sshll, Shift::Ushll)),
            _ => return None,
        };
        let wide = if op.lengthens() { d } else { m };
        are_even(&[wide]).then_some(Vector::Shift {
            op,
            immediate,
            quad: op.lengthens(),
            d,
            m,
        })
    }

    /// Conversions between fixed point and floating point.
    fn vector_fixed(&self, d: u8, m: u8) -> Option<Vector> {
        let fields = Aarch32Decoder::vector_fixed_fields(self.raw)?;
        let fraction = fields.fractional_bits;
        if fields.mnemonic == Mnemonic::UNDEFINED || fields.fp_bits == 16 && self.in_it {
            return None;
        }
        let unsigned = !fields.signed;
        Some(Vector::Shift {
            op: if fields.to_fixed {
                by_sign(unsigned, (Shift::Fcvtzs, Shift::Fcvtzu))
            } else {
                by_sign(unsigned, (Shift::Scvtf, Shift::Ucvtf))
            },
            immediate: (fields.fp_bits * 2 - fraction) as u8,
            quad: self.quad(&[d, m])?,
            d,
            m,
        })
    }

    /// VEXT.
    fn extract(&self) -> Option<Vector> {
        let (d, n, m) = (self.vector_d(), self.vector_n(), self.vector_m());
        let quad = self.quad(&[d, n, m])?;
        let byte = self.field(8, 4) as u8;
        (quad || byte < 8).then_some(Vector::Extract {
            byte,
            quad,
            d,
            n,
            m,
        })
    }

    /// VTBL and VTBX.
    fn table_lookup(&self) -> Option<Vector> {
        let n = self.vector_n();
        let registers = self.field(8, 2) as u8 + 1;
        (n + registers <= 32).then_some(Vector::Table {
            registers,
            keeps: self.bit(6),
            d: self.vector_d(),
            n,
            m: self.vector_m(),
        })
    }

    /// VDUP of an element.
    fn duplicate_lane(&self) -> Option<Vector> {
        if self.field(7, 3) != 0 {
            return None;
        }
        let d = self.vector_d();
        let selector = self.field(16, 4) as u8;
        let size = selector.trailing_zeros() as u8;
        if size > 2 {
            return None;
        }
        Some(Vector::Duplicate {
            size,
            lane: selector >> (size + 1),
            quad: self.quad(&[d])?,
            d,
            m: self.vector_m(),
        })
    }

    /// VMOV, VMVN, VORR and VBIC with a constant.
    fn modified_immediate(&self) -> Option<Vector> {
        let d = self.vector_d();
        let quad = self.quad(&[d])?;
        let mode = self.field(8, 4);
        let inverts = self.bit(5);
        let low = u64::from(self.field(24, 1) << 7 | self.field(16, 3) << 4 | self.field(0, 4));
        let words = |word: u64| word << 32 | word;
        let halves = |half: u64| words(half << 16 | half);
        let value = match mode {
            0..=7 => words(low << (mode / 2 * 8)),
            8..=11 => halves(low << (mode / 2 % 2 * 8)),
            12 => words(low << 8 | 0xff),
            13 => words(low << 16 | 0xffff),
            14 if !inverts => halves(low << 8 | low),
            14 => (0..8)
                .filter(|byte| low >> byte & 1 != 0)
                .fold(0, |mask, byte| mask | 0xff << (byte * 8)),
            _ if !inverts => {
                let exponent = if low & 0x40 != 0 {
                    0x3e00_0000
                } else {
                    0x4000_0000
                };
                words((low & 0x80) << 24 | exponent | (low & 0x3f) << 19)
            }
            _ => return None,
        };
        let (op, value) = if mode < 12 && mode % 2 != 0 {
            if inverts {
                (Constant::And, !value)
            } else {
                (Constant::Or, value)
            }
        } else if inverts && mode != 14 {
            (Constant::Move, !value)
        } else {
            (Constant::Move, value)
        };
        Some(Vector::Constant { op, value, quad, d })
    }

    /// AES, SHA-1, SHA-256 and the 64-bit polynomial multiply.
    fn crypto(&self) -> Option<Vector> {
        let fields = Aarch32Decoder::crypto_fields(self.raw)?.ok()?;
        let op = match fields.mnemonic {
            Mnemonic::AESE => Crypto::Aese,
            Mnemonic::AESD => Crypto::Aesd,
            Mnemonic::AESMC => Crypto::Aesmc,
            Mnemonic::AESIMC => Crypto::Aesimc,
            Mnemonic::SHA1C => Crypto::Sha1c,
            Mnemonic::SHA1P => Crypto::Sha1p,
            Mnemonic::SHA1M => Crypto::Sha1m,
            Mnemonic::SHA1H => Crypto::Sha1h,
            Mnemonic::SHA1SU0 => Crypto::Sha1su0,
            Mnemonic::SHA1SU1 => Crypto::Sha1su1,
            Mnemonic::SHA256H => Crypto::Sha256h,
            Mnemonic::SHA256H2 => Crypto::Sha256h2,
            Mnemonic::SHA256SU0 => Crypto::Sha256su0,
            Mnemonic::SHA256SU1 => Crypto::Sha256su1,
            Mnemonic::VMULL_P64 => Crypto::Pmull64,
            _ => return None,
        };
        Some(Vector::Crypto {
            op,
            d: fields.d,
            n: fields.n,
            m: fields.m,
        })
    }
}

/// Whether all register numbers can start a quadword.
fn are_even(registers: &[u8]) -> bool {
    registers.iter().all(|register| register % 2 == 0)
}
