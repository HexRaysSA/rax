//! Floating-point instructions.
//!
//! The host has the FPCR and the FPSR of the guest while it runs native code.
//! An inactive element must not raise an exception, so its operands are replaced
//! by values that raise none: zeros, and 1.0 as a divisor.

use super::builder::*;
use super::*;
use crate::aarch64::execute::math::{FPCR_AH, FPCR_NEP};

/// The Advanced SIMD opcodes for halfwords and for words. That for doublewords
/// is the one for words with bit 22 set.
#[derive(Clone, Copy)]
pub(super) struct Forms {
    half: u32,
    single: u32,
}

const fn forms(half: u32, single: u32) -> Forms {
    Forms { half, single }
}

impl Forms {
    pub(super) fn single(self) -> u32 {
        self.single
    }

    /// `None` for BF16, which has the element size 0.
    pub(super) fn sized(self, size: u32) -> Option<u32> {
        match size {
            0 => None,
            1 => Some(self.half),
            _ => Some(self.single | (size & 1) << 22),
        }
    }
}

const FADD: Forms = forms(0x4e40_1400, 0x4e20_d400);
const FSUB: Forms = forms(0x4ec0_1400, 0x4ea0_d400);
pub(super) const FMUL: Forms = forms(0x6e40_1c00, 0x6e20_dc00);
const FMULX: Forms = forms(0x4e40_1c00, 0x4e20_dc00);
const FDIV: Forms = forms(0x6e40_3c00, 0x6e20_fc00);
const FABD: Forms = forms(0x6ec0_1400, 0x6ea0_d400);
const FMAXNM: Forms = forms(0x4e40_0400, 0x4e20_c400);
const FMINNM: Forms = forms(0x4ec0_0400, 0x4ea0_c400);
const FMAX: Forms = forms(0x4e40_3400, 0x4e20_f400);
const FMIN: Forms = forms(0x4ec0_3400, 0x4ea0_f400);
pub(super) const FMLA: Forms = forms(0x4e40_0c00, 0x4e20_cc00);
const FMLS: Forms = forms(0x4ec0_0c00, 0x4ea0_cc00);
const FNEG: Forms = forms(0x6ef8_f800, 0x6ea0_f800);
const FCMEQ: Forms = forms(0x4e40_2400, 0x4e20_e400);
const FCMGE: Forms = forms(0x6e40_2400, 0x6e20_e400);
const FCMGT: Forms = forms(0x6ec0_2400, 0x6ea0_e400);
const FACGE: Forms = forms(0x6e40_2c00, 0x6e20_ec00);
const FACGT: Forms = forms(0x6ec0_2c00, 0x6ea0_ec00);

/// Bit 29 of a conversion, for unsigned integers.
const UNSIGNED: u32 = 1 << 29;

/// The bits of zero or a power of two for elements of `1 << size` bytes.
pub(super) fn number(size: u32, value: f64) -> u64 {
    match size {
        1 if value == 0.0 => 0,
        // Only the bias of the exponent differs from that of a double.
        1 => ((value.to_bits() >> 52) - (1023 - 15)) << 10,
        2 => u64::from((value as f32).to_bits()),
        _ => value.to_bits(),
    }
}

/// The sign bit of an element of `1 << size` bytes.
pub(super) fn sign_bit(size: u32) -> u64 {
    1 << ((8 << size) - 1)
}

impl Builder {
    /// Major opcodes 0x64 and 0x65.
    pub(super) fn floating_point(&mut self) -> Option<()> {
        if self.word >> 24 == 0x64 {
            return if self.field(21, 1) != 0 {
                self.indexed_or_widening()
            } else {
                self.complex_or_pairwise()
            };
        }
        if self.field(21, 1) != 0 {
            return self.fused();
        }
        match self.field(13, 3) {
            0b001 if self.field(19, 2) == 0b10 => self.compare_with_zero(),
            0b001 => self.floating_reduction(),
            0b010 | 0b011 | 0b110 | 0b111 => self.floating_comparison(),
            0b100 => match self.zm() {
                0b01001 => self.scale(),
                0b10000..=0b10111 => self.trigonometric_accumulate(),
                _ => self.predicated_floating_binary(),
            },
            0b101 if self.field(19, 5) == 0b00011 => self.binary_exponent(),
            0b101 => self.predicated_floating_unary(),
            _ if self.field(10, 3) == 0b011 => self.trigonometric_square(),
            _ => None,
        }
    }

    /// `rn` with zeros in the inactive elements.
    pub(super) fn active(&mut self, rn: u32, mask: u32) -> u32 {
        self.binary(AND, rn, mask)
    }

    fn predicated_floating_binary(&mut self) -> Option<()> {
        let size = self.size();
        let (a, b) = (self.zd(), self.zn());
        let operation = self.zm();
        if size == 0 {
            return None;
        }
        let (forms, immediates) = match operation & 0b111 {
            0b000 => (FADD, [0.5, 1.0]),
            0b001 | 0b011 => (FSUB, [0.5, 1.0]),
            0b010 => (FMUL, [0.5, 2.0]),
            0b100 => (FMAXNM, [0.0, 1.0]),
            0b101 => (FMINNM, [0.0, 1.0]),
            0b110 => (FMAX, [0.0, 1.0]),
            _ => (FMIN, [0.0, 1.0]),
        };
        let mask = self.mask(size);
        if operation >= 0b11000 {
            let value = immediates[self.field(5, 1) as usize];
            let constant = self.constant(splat(size, number(size, value)));
            let active = self.active(a, mask);
            // The other operand of an inactive element is a normal number, with
            // which zero raises no exception.
            let (n, m) = if operation & 0b111 == 0b011 {
                (constant, active)
            } else {
                (active, constant)
            };
            let result = self.binary(forms.sized(size)?, n, m);
            self.merge_with(result, mask);
            return Some(());
        }

        let (forms, reversed) = match operation {
            0b00011 => (FSUB, true),
            0b00000..=0b00111 => (forms, false),
            0b01000 => (FABD, false),
            0b01010 => (FMULX, false),
            0b01100 => (FDIV, true),
            0b01101 => (FDIV, false),
            _ => return None,
        };
        let (n, m) = if reversed { (b, a) } else { (a, b) };
        let first = self.active(n, mask);
        let second = if operation >= 0b01100 {
            let one = self.constant(splat(size, number(size, 1.0)));
            self.three(BIT, one, m, mask);
            one
        } else {
            self.active(m, mask)
        };
        self.three(forms.sized(size)?, first, first, second);
        self.merge_with(first, mask);
        Some(())
    }

    fn fused(&mut self) -> Option<()> {
        let size = self.size();
        let negate = FNEG.sized(size)?;
        let (zd, zn, zm) = (self.zd(), self.zn(), self.zm());
        // FMLA to FNMLS have the addend in Zda, FMAD to FNMSB in the field of Zm.
        let (addend, first, second) = if self.field(15, 1) == 0 {
            (zd, zn, zm)
        } else {
            (zm, zd, zn)
        };
        let negates_addend = self.field(14, 1) != 0;
        let negates_product = negates_addend != (self.field(13, 1) != 0);
        let mask = self.mask(size);
        let result = self.active(addend, mask);
        if negates_addend {
            self.two(negate, result, result);
        }
        let first = self.active(first, mask);
        let second = self.active(second, mask);
        let forms = if negates_product { FMLS } else { FMLA };
        self.accumulate(forms.sized(size)?, result, first, second);
        self.merge_with(result, mask);
        Some(())
    }

    /// `opcode` whose destination is an operand too.
    pub(super) fn accumulate(&mut self, opcode: u32, rd: u32, rn: u32, rm: u32) {
        self.reads(rd);
        self.three(opcode, rd, rn, rm);
    }

    fn floating_comparison(&mut self) -> Option<()> {
        let size = self.size();
        let equal = FCMEQ.sized(size)?;
        let (forms, inverted) = match (self.field(13, 3), self.field(4, 1) != 0) {
            (0b010, false) => (FCMGE, false),
            (0b010, true) => (FCMGT, false),
            (0b011, not_equal) => (FCMEQ, not_equal),
            (0b110, false) => (FCMEQ, true),
            (0b110, true) => (FACGE, false),
            (0b111, true) => (FACGT, false),
            _ => return None,
        };
        let is_unordered = self.field(13, 3) == 0b110 && self.field(4, 1) == 0;
        let mask = self.mask(size);
        let first = self.active(self.zn(), mask);
        let second = self.active(self.zm(), mask);
        if is_unordered {
            // Only a NaN does not equal itself.
            self.three(equal, first, first, first);
            self.three(equal, second, second, second);
            self.three(AND, first, first, second);
        } else {
            self.three(forms.sized(size)?, first, first, second);
        }
        self.set_predicate(size, first, self.pg(), inverted);
        Some(())
    }

    fn compare_with_zero(&mut self) -> Option<()> {
        const EQUAL: Forms = forms(0x4ef8_d800, 0x4ea0_d800);
        const GREATER: Forms = forms(0x4ef8_c800, 0x4ea0_c800);
        const GREATER_OR_EQUAL: Forms = forms(0x6ef8_c800, 0x6ea0_c800);
        const LESS: Forms = forms(0x4ef8_e800, 0x4ea0_e800);
        const LESS_OR_EQUAL: Forms = forms(0x6ef8_d800, 0x6ea0_d800);
        let size = self.size();
        let (forms, inverted) = match (self.field(16, 3), self.field(4, 1)) {
            (0b000, 0) => (GREATER_OR_EQUAL, false),
            (0b000, _) => (GREATER, false),
            (0b001, 0) => (LESS, false),
            (0b001, _) => (LESS_OR_EQUAL, false),
            (0b010, 0) => (EQUAL, false),
            (0b011, 0) => (EQUAL, true),
            _ => return None,
        };
        let opcode = forms.sized(size)?;
        let mask = self.mask(size);
        let results = self.active(self.zn(), mask);
        self.two(opcode, results, results);
        self.set_predicate(size, results, self.pg(), inverted);
        Some(())
    }

    fn floating_reduction(&mut self) -> Option<()> {
        const FADDP: Forms = forms(0x6e40_1400, 0x6e20_d400);
        const FADDP_SCALAR: Forms = forms(0x5e30_d800, 0x7e30_d800);
        const FMOV: Forms = forms(0x1ee0_4000, 0x1e20_4000);
        /// The reductions of four or eight elements, and those of two
        /// doublewords.
        const EXTREMA: [(u32, u32, u32); 4] = [
            (0x4e30_c800, 0x6e30_c800, 0x7e70_c800), // FMAXNMV and FMAXNMP
            (0x4eb0_c800, 0x6eb0_c800, 0x7ef0_c800), // FMINNMV and FMINNMP
            (0x4e30_f800, 0x6e30_f800, 0x7e70_f800), // FMAXV and FMAXP
            (0x4eb0_f800, 0x6eb0_f800, 0x7ef0_f800), // FMINV and FMINP
        ];
        let size = self.size();
        let (zd, zn) = (self.zd(), self.zn());
        let add_scalar = FADDP_SCALAR.sized(size)?;
        let operation = self.zm();
        match operation {
            0b00000 => {
                let mask = self.mask(size);
                let active = self.active(zn, mask);
                for _ in size..3 {
                    self.three(FADDP.sized(size)?, active, active, active);
                }
                self.two(add_scalar, zd, active);
            }
            0b00100..=0b00111 => {
                let infinity = [0, 0x7c00, 0x7f80_0000, 0x7ff0_0000_0000_0000][size as usize];
                let default_nan = infinity | infinity >> 1 & !infinity;
                // An inactive element does not change the result.
                let inactive = match operation & 3 {
                    0b00 | 0b01 => default_nan,
                    0b10 => infinity | sign_bit(size),
                    _ => infinity,
                };
                let mask = self.mask(size);
                let inactive = self.constant(splat(size, inactive));
                self.three(BSL, mask, zn, inactive);
                let (half, single, double) = EXTREMA[operation as usize & 3];
                self.two([half, single, double][size as usize - 1], zd, mask);
            }
            // FADDA, which adds the active elements in their order.
            0b11000 => {
                const FADD_SCALAR: Forms = forms(0x1ee0_2800, 0x1e20_2800);
                const TBZ: u32 = 0x3600_0000;
                const SKIP_ONE: u32 = 2 << 5;
                let add = FADD_SCALAR.sized(size)?;
                let sum = self.unary(FMOV.sized(size)?, zd);
                let element = self.temporary();
                self.load_predicate(G0, self.pg());
                for index in 0..16 >> size {
                    self.element_to_scalar(size, element, zn, index);
                    let active = index << size;
                    self.general(TBZ | active << 19 | SKIP_ONE | G0, RD);
                    self.three(add, sum, sum, element);
                }
                self.two(FMOV.sized(size)?, zd, sum);
            }
            _ => return None,
        }
        Some(())
    }

    fn predicated_floating_unary(&mut self) -> Option<()> {
        const FRINTN: Forms = forms(0x4e79_8800, 0x4e21_8800);
        const FRINTP: Forms = forms(0x4ef9_8800, 0x4ea1_8800);
        const FRINTM: Forms = forms(0x4e79_9800, 0x4e21_9800);
        const FRINTZ: Forms = forms(0x4ef9_9800, 0x4ea1_9800);
        const FRINTA: Forms = forms(0x6e79_8800, 0x6e21_8800);
        const FRINTX: Forms = forms(0x6e79_9800, 0x6e21_9800);
        const FRINTI: Forms = forms(0x6ef9_9800, 0x6ea1_9800);
        const FSQRT: Forms = forms(0x6ef9_f800, 0x6ea1_f800);
        const FRECPX_SCALAR: Forms = forms(0x5ef9_f800, 0x5ea1_f800);
        let size = self.size();
        let operation = self.zm();
        let forms = match operation {
            0b00000 => FRINTN,
            0b00001 => FRINTP,
            0b00010 => FRINTM,
            0b00011 => FRINTZ,
            0b00100 => FRINTA,
            0b00110 => FRINTX,
            0b00111 => FRINTI,
            0b01101 => FSQRT,
            0b01100 => FRECPX_SCALAR,
            _ => return self.conversion(),
        };
        let opcode = forms.sized(size)?;
        let mask = self.mask(size);
        let source = self.active(self.zn(), mask);
        let result = if operation == 0b01100 {
            self.scalar_elements(size, opcode, source)
        } else {
            self.unary(opcode, source)
        };
        self.merge_with(result, mask);
        Some(())
    }

    /// Apply a scalar instruction to the lowest bits of the elements of
    /// `1 << size` bytes. Its results are extended with zeros.
    fn scalar_elements(&mut self, size: u32, opcode: u32, rn: u32) -> u32 {
        let result = self.temporary();
        let element = self.temporary();
        let other = if self.alternates(FPCR_NEP) {
            self.temporary()
        } else {
            element
        };
        for index in 0..16 >> size {
            self.element_to_scalar(size, element, rn, index);
            let register = if index == 0 { result } else { other };
            self.scalar_result(register, |builder| builder.two(opcode, register, element));
            if index != 0 {
                self.insert(size, result, index, register, 0);
            }
        }
        result
    }

    /// `FCVT`, `BFCVT`, `FCVTX`, `SCVTF`, `UCVTF`, `FCVTZS` and `FCVTZU`.
    fn conversion(&mut self) -> Option<()> {
        // The size of the elements that the predicate is about.
        let container = match self.field(16, 8) {
            0b01_010010 | 0b01_010011 | 0b01_011010 | 0b01_011011 => 1,
            0b10_001000..=0b10_001010 => 2,
            0b01_010100 | 0b01_010101 | 0b01_011100 | 0b01_011101 => 2,
            0b10_010100 | 0b10_010101 | 0b10_011100 | 0b10_011101 => 2,
            _ => 3,
        };
        self.require_ieee_halves();
        let mask = self.mask(container);
        let source = self.active(self.zn(), mask);
        let result = self.converted(source)?;
        self.merge_with(result, mask);
        Some(())
    }

    fn converted(&mut self, source: u32) -> Option<u32> {
        const FCVT_HALF_TO_DOUBLE: u32 = 0x1ee2_c000;
        const FCVT_DOUBLE_TO_HALF: u32 = 0x1e63_c000;
        const SCVTF: Forms = forms(0x4e79_d800, 0x4e21_d800);
        const FCVTZS: Forms = forms(0x4ef9_b800, 0x4ea1_b800);
        let u = self.field(16, 1) << 29;
        let unsigned = u != 0;
        Some(match self.field(16, 8) {
            0b10_001000 => self.narrowed(1, FCVTN, source),
            0b10_001001 => self.widened(1, UZP1, source),
            0b10_001010 => self.narrowed(1, BFCVTN, source),
            0b11_001000 => self.scalar_elements(3, FCVT_DOUBLE_TO_HALF, source),
            0b11_001001 => self.scalar_elements(3, FCVT_HALF_TO_DOUBLE, source),
            0b11_001010 => self.narrowed(2, FCVTN | 1 << 22, source),
            0b11_001011 => self.widened(2, UZP1, source),
            0b00_001010 => self.narrowed(2, FCVTXN, source),

            0b01_010010 | 0b01_010011 => self.unary(SCVTF.half | u, source),
            0b10_010100 | 0b10_010101 => self.unary(SCVTF.single | u, source),
            0b11_010110 | 0b11_010111 => self.unary(SCVTF.sized(3)? | u, source),
            // Words in doublewords, which are exact numbers.
            0b11_010000 | 0b11_010001 => {
                let right = if unsigned { USHR } else { SSHR };
                let result = self.temporary();
                self.shift_left(SHL, 3, result, source, 32);
                self.shift_right(right, 3, result, result, 32);
                self.two(SCVTF.sized(3)? | u, result, result);
                result
            }
            // Rounding once needs the scalar instructions.
            0b01_010100 | 0b01_010101 => self.from_integers(2, 0x1ee2_0000, source),
            0b01_010110 | 0b01_010111 => self.from_integers(3, 0x9ee2_0000, source),
            0b11_010100 | 0b11_010101 => self.from_integers(3, 0x9e22_0000, source),

            0b01_011010 | 0b01_011011 => self.unary(FCVTZS.half | u, source),
            0b10_011100 | 0b10_011101 => self.unary(FCVTZS.single | u, source),
            0b11_011110 | 0b11_011111 => self.unary(FCVTZS.sized(3)? | u, source),
            // A conversion to integers does not report a denormal operand with AH,
            // but one to doubles does.
            0b11_011100 | 0b11_011101 if self.alternates(FPCR_AH) => {
                self.to_integers(3, 0x9e38_0000, source)
            }
            0b11_011100 | 0b11_011101 => {
                let wide = self.widened(2, UZP1, source);
                self.two(FCVTZS.sized(3)? | u, wide, wide);
                wide
            }
            0b01_011100 | 0b01_011101 => self.to_integers(2, 0x1ef8_0000, source),
            0b01_011110 | 0b01_011111 => self.to_integers(3, 0x9ef8_0000, source),
            0b11_011000 | 0b11_011001 => self.to_integers(3, 0x1e78_0000, source),
            _ => return None,
        })
    }

    /// Convert elements of twice `1 << size` bytes to the lower halves of the
    /// results, whose upper halves are zeros.
    fn narrowed(&mut self, size: u32, opcode: u32, rn: u32) -> u32 {
        const USHLL: u32 = 0x2f00_a400;
        let result = self.unary(opcode, rn);
        self.shift_left(USHLL, size, result, result, 0);
        result
    }

    /// Convert the even or odd elements of `1 << size` bytes, which `select`
    /// takes, to the next larger format.
    fn widened(&mut self, size: u32, select: u32, rn: u32) -> u32 {
        const FCVTL: u32 = 0x0e21_7800;
        let result = self.binary(select | size << 22, rn, rn);
        self.two(FCVTL | (size - 1) << 22, result, result);
        result
    }

    /// `opcode` is `SCVTF` of a general-purpose register. `UCVTF` has bit 16 set.
    fn from_integers(&mut self, size: u32, opcode: u32, rn: u32) -> u32 {
        let opcode = opcode | self.field(16, 1) << 16;
        let result = self.temporary();
        let element = self.temporary();
        for index in 0..16 >> size {
            let register = if index == 0 { result } else { element };
            self.element_to_general(size, G0, rn, index);
            self.scalar_result(register, |builder| {
                builder.writes(register);
                builder.vector_word(opcode | G0 << 5 | register, RN);
            });
            if index != 0 {
                self.insert(size, result, index, element, 0);
            }
        }
        result
    }

    /// `opcode` is `FCVTZS` to a general-purpose register. `FCVTZU` has bit 16
    /// set. Smaller integers are extended to the elements of `1 << size` bytes.
    fn to_integers(&mut self, size: u32, opcode: u32, rn: u32) -> u32 {
        const SXTW: u32 = 0x9340_7c00;
        let unsigned = self.field(16, 1);
        let opcode = opcode | unsigned << 16;
        let extends = size == 3 && opcode >> 31 == 0 && unsigned == 0;
        let result = self.temporary();
        let element = self.temporary();
        for index in 0..16 >> size {
            self.element_to_scalar(size, element, rn, index);
            self.vector_word(opcode | element << 5 | G0, RD);
            if extends {
                self.general(SXTW | G0 << 5 | G0, RD | RN);
            }
            if index == 0 {
                self.general_to_vector(size == 3, result, G0);
            } else {
                self.general_to_element(size, result, index, G0);
            }
        }
        result
    }

    /// Major opcode 0x64 with bit 21 clear.
    fn complex_or_pairwise(&mut self) -> Option<()> {
        const FCADD: u32 = 0x6e00_e400;
        /// FMAXNMP, FMINNMP, FMAXP and FMINP.
        const EXTREMA: [Forms; 4] = [FMAXNM, FMINNM, FMAX, FMIN];
        let size = self.size();
        let sized = size << 22;
        let (zd, zn) = (self.zd(), self.zn());
        let operation = self.zm();
        if self.field(15, 1) == 0 {
            return self.complex_accumulate();
        }
        match (self.field(13, 2), operation) {
            (0b00, 0b00000 | 0b00001) if size != 0 => {
                // Each sum has the other element of the pair in Zm.
                let mask = self.mask(size);
                let other = self.swap_pairs(size, mask);
                let first = self.active(zd, mask);
                let second = self.active(zn, other);
                let rotation = (operation & 1) << 12;
                self.three(FCADD | rotation | sized, first, first, second);
                self.merge_with(first, mask);
            }
            (0b00, 0b10000 | 0b10100..=0b10111) => {
                let forms = if operation == 0b10000 {
                    FADD
                } else {
                    EXTREMA[operation as usize & 3]
                };
                let opcode = forms.sized(size)?;
                let mask = self.mask(size);
                let first = self.binary(TRN1 | sized, zd, zn);
                let second = self.binary(TRN2 | sized, zd, zn);
                self.three(AND, first, first, mask);
                self.three(AND, second, second, mask);
                self.three(opcode, first, first, second);
                self.merge_with(first, mask);
            }
            (0b01, _) => return self.convert_odd_elements(),
            _ => return None,
        }
        Some(())
    }

    /// `FCMLA` (vectors).
    fn complex_accumulate(&mut self) -> Option<()> {
        let size = self.size();
        let sized = size << 22;
        let opcode = FMLA.sized(size)?;
        let (zd, zn, zm) = (self.zd(), self.zn(), self.zm());
        let rotation = self.field(13, 2);
        let takes_imaginary = rotation & 1 != 0;
        let (n, m) = if takes_imaginary {
            let swapped = self.swap_pairs(size, zm);
            (self.binary(TRN2 | sized, zn, zn), swapped)
        } else {
            (self.binary(TRN1 | sized, zn, zn), zm)
        };
        // Real results subtract with rotations by 90 and 180 degrees, imaginary
        // ones with 180 and 270 degrees.
        let negative = [matches!(rotation, 1 | 2), rotation >= 2];
        let selected = |value: u64| {
            elements(size, |index| {
                u64::from(negative[index as usize & 1]) * value
            })
        };
        // With AH, a NaN keeps its sign.
        let keeps_nans = self.alternates(FPCR_AH) && rotation != 0;
        let mask = self.mask(size);
        let factor = if keeps_nans {
            let negated = self.unary(FNEG.sized(size)?, m);
            let negative = self.constant(selected(u64::MAX));
            self.three(BSL, negative, negated, m);
            negative
        } else {
            let signs = self.constant(selected(sign_bit(size)));
            self.binary(EOR, m, signs)
        };
        self.three(AND, factor, factor, mask);
        self.three(AND, n, n, mask);
        let result = self.active(zd, mask);
        self.accumulate(opcode, result, n, factor);
        self.merge_with(result, mask);
        Some(())
    }

    /// `FCVTNT`, `FCVTXNT` and `BFCVTNT`, which write the odd elements, and
    /// `FCVTLT`, which reads them.
    fn convert_odd_elements(&mut self) -> Option<()> {
        const SHLL: u32 = 0x2e21_3800;
        let operation = self.field(16, 8);
        let (container, narrow) = match operation {
            0b10_001000 => (2, FCVTN),
            0b10_001010 => (2, BFCVTN),
            0b11_001010 => (3, FCVTN | 1 << 22),
            0b00_001010 => (3, FCVTXN),
            0b10_001001 => (2, 0),
            0b11_001011 => (3, 0),
            _ => return None,
        };
        self.require_ieee_halves();
        let size = container - 1;
        let mask = self.mask(container);
        let source = self.active(self.zn(), mask);
        if narrow == 0 {
            let result = self.widened(size, UZP2, source);
            self.merge_with(result, mask);
            return Some(());
        }
        let result = self.unary(narrow, source);
        // Move the results to the odd elements, and select these.
        self.two(SHLL | size << 22, result, result);
        self.shift_left(SHL, container, mask, mask, 8 << size);
        self.merge_with(result, mask);
        Some(())
    }

    /// Major opcode 0x64 with bit 21 set. `sve.rs` has the products with one
    /// element.
    fn indexed_or_widening(&mut self) -> Option<()> {
        const FMLAL: u32 = 0x4e20_ec00;
        const FMLSL: u32 = 0x4ea0_ec00;
        const BFMLALB: u32 = 0x2ec0_fc00;
        const BFMLALT: u32 = 0x6ec0_fc00;
        const BFDOT: u32 = 0x6e40_fc00;
        const BFMMLA: u32 = 0x6e40_ec00;
        let size = self.size();
        let (zd, zn, zm) = (self.zd(), self.zn(), self.zm());
        // An element of 16 bits.
        let half = |builder: &mut Self| {
            let index = builder.field(19, 2) << 1 | builder.field(11, 1);
            builder.duplicate(1, builder.field(16, 3), index)
        };
        match (size, self.field(10, 6)) {
            (0b10 | 0b11, 0b000100..=0b000111) => self.complex_accumulate_element(size),
            (0b10, 0b100000 | 0b100001 | 0b101000 | 0b101001) => {
                let opcode = if self.field(13, 1) != 0 { FMLSL } else { FMLAL };
                self.accumulate_long(opcode, zm);
            }
            (0b10, operation @ 0b010000..=0b011111) if operation & 0b000100 == 0 => {
                let opcode = if self.field(13, 1) != 0 { FMLSL } else { FMLAL };
                let factor = half(self);
                self.accumulate_long(opcode, factor);
            }
            (0b11, 0b100000) => self.accumulate(BFMLALB, zd, zn, zm),
            (0b11, 0b100001) => self.accumulate(BFMLALT, zd, zn, zm),
            (0b11, operation @ 0b010000..=0b010011) => {
                let factor = half(self);
                let odd = operation & 1 != 0;
                self.accumulate(if odd { BFMLALT } else { BFMLALB }, zd, zn, factor);
            }
            (0b01, 0b100000) => self.accumulate(BFDOT, zd, zn, zm),
            (0b01, 0b010000) => {
                let factor = self.duplicate(2, self.field(16, 3), self.field(19, 2));
                self.accumulate(BFDOT, zd, zn, factor);
            }
            (0b01, 0b111001) => self.accumulate(BFMMLA, zd, zn, zm),
            (0b10, 0b111001) => self.multiply_matrices(),
            _ => return None,
        }
        Some(())
    }

    /// `FCMLA` with one pair of elements.
    fn complex_accumulate_element(&mut self, size: u32) {
        const FCMLA: u32 = 0x6e00_c400;
        let rotation = self.field(10, 2) << 11;
        // Bits [23:22] are one more than the element size.
        let size = size - 1;
        let pair = if size == 1 {
            self.duplicate(2, self.field(16, 3), self.field(19, 2))
        } else {
            self.duplicate(3, self.field(16, 4), self.field(20, 1))
        };
        let opcode = FCMLA | rotation | size << 22;
        self.accumulate(opcode, self.zd(), self.zn(), pair);
    }

    /// `opcode` with the even or odd halfwords of Zn and `factor`, as bit 10
    /// says.
    fn accumulate_long(&mut self, opcode: u32, factor: u32) {
        let select = if self.field(10, 1) != 0 { UZP2 } else { UZP1 };
        let zn = self.zn();
        let first = self.binary(select | 1 << 22, zn, zn);
        let second = self.binary(select | 1 << 22, factor, factor);
        self.accumulate(opcode, self.zd(), first, second);
    }

    /// `FMMLA` of words: products of 2 by 2 matrices, which are not fused.
    fn multiply_matrices(&mut self) {
        const FADDP: u32 = 0x6e20_d400;
        let (zd, zn, zm) = (self.zd(), self.zn(), self.zm());
        let rows = [0, 1].map(|index| {
            let row = self.duplicate(3, zn, index);
            self.three(FMUL.single, row, row, zm);
            row
        });
        self.three(FADDP, rows[0], rows[0], rows[1]);
        self.three(FADD.single, zd, zd, rows[0]);
    }
}

const FCVTN: u32 = 0x0e21_6800;
const BFCVTN: u32 = 0x0ea1_6800;
const FCVTXN: u32 = 0x2e61_6800;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_have_the_format_of_their_elements() {
        for (value, expected) in [
            (0.0, [0, 0, 0]),
            (0.5, [0x3800, 0x3f00_0000, 0x3fe0_0000_0000_0000]),
            (1.0, [0x3c00, 0x3f80_0000, 0x3ff0_0000_0000_0000]),
            (2.0, [0x4000, 0x4000_0000, 0x4000_0000_0000_0000]),
        ] {
            assert_eq!(
                [1, 2, 3].map(|size| number(size, value)),
                expected,
                "{value}"
            );
        }
    }
}
