//! Dot products and accumulations: FEAT_DotProd, FEAT_I8MM, FEAT_RDM, FEAT_FHM and the
//! part of FEAT_BF16 with exact products.

use super::{ADD, ADDP, BIT, EXT, Expansion, MOVI_ZERO, ORR, Q, RD, RM, RN, splat};

const UNSIGNED: u32 = 1 << 29;

/// `SMULL` of bytes, and `SXTL` of bytes to halves.
const SMULL_BYTES: u32 = 0x0e20_c000;
const SXTL_BYTES: u32 = 0x0f08_a400;
/// `SADDLP` of eight halves.
const SADDLP_HALVES: u32 = 0x4e60_2800;
const MUL_HALVES: u32 = 0x4e60_9c00;
const WORDS: u32 = 2 << 22;

/// Whether the elements of the first and of the second factor are unsigned.
#[derive(Clone, Copy)]
struct Signs {
    first: bool,
    second: bool,
}

impl Expansion {
    /// `SDOT`, `UDOT`, `USDOT` and `SUDOT`, then `SMMLA`, `UMMLA` and `USMMLA`.
    pub(super) fn dot_product(&mut self) -> Option<()> {
        let word = self.word;
        let [rd, rn, rm] = [RD, RN, RM].map(|low| self.register(low));
        let is_unsigned = word & UNSIGNED != 0;
        let same = Signs {
            first: is_unsigned,
            second: is_unsigned,
        };
        let mixed = Signs {
            first: true,
            second: false,
        };
        let by_element = |expansion: &mut Self| {
            let index = expansion.field(11, 1) << 1 | expansion.field(21, 1);
            expansion.duplicate(32, rm, index)
        };
        let (signs, second) = if word & 0xdfe0_fc00 == 0x4e80_a400 {
            return self.matrix_product(same);
        } else if word & 0xffe0_fc00 == 0x4e80_ac00 {
            return self.matrix_product(mixed);
        } else if word & 0x9fe0_fc00 == 0x0e80_9400 {
            (same, rm)
        } else if word & 0x9fc0_f400 == 0x0f80_e000 {
            (same, by_element(self)?)
        } else if word & 0xbfe0_fc00 == 0x0e80_9c00 {
            (mixed, rm)
        } else if word & 0xbf40_f400 == 0x0f00_f000 {
            // USDOT has the bit that SUDOT does not have.
            let is_first_unsigned = self.field(23, 1) != 0;
            let signs = Signs {
                first: is_first_unsigned,
                second: !is_first_unsigned,
            };
            (signs, by_element(self)?)
        } else {
            return None;
        };

        let q = word & Q;
        let low = self.pairs_of_products(rn, second, signs, false)?;
        let high = if q != 0 {
            self.pairs_of_products(rn, second, signs, true)?
        } else {
            low
        };
        self.binary_in(ADDP | WORDS, low, low, high);
        self.binary_in(ADD & !Q | q | WORDS, rd, rd, low);
        Some(())
    }

    /// The sums of two neighboring products of the low or the `high` bytes.
    fn pairs_of_products(&mut self, rn: u32, rm: u32, signs: Signs, high: bool) -> Option<u32> {
        let q = if high { Q } else { 0 };
        let sign = |is_unsigned| if is_unsigned { UNSIGNED } else { 0 };
        if signs.first == signs.second {
            let products = self.binary(SMULL_BYTES | sign(signs.first) | q, rn, rm)?;
            self.unary_in(SADDLP_HALVES | sign(signs.first), products, products);
            return Some(products);
        }
        // A product of a signed and an unsigned byte is a signed half.
        let first = self.unary(SXTL_BYTES | sign(signs.first) | q, rn)?;
        let second = self.unary(SXTL_BYTES | sign(signs.second) | q, rm)?;
        self.binary_in(MUL_HALVES, first, first, second);
        self.unary_in(SADDLP_HALVES, first, first);
        self.release(&[second]);
        Some(first)
    }

    /// The products of two rows of `Vn` and two columns of `Vm`, of eight bytes each.
    fn matrix_product(&mut self, signs: Signs) -> Option<()> {
        let [rd, rn, rm] = [RD, RN, RM].map(|low| self.register(low));
        let mut sum = |rm, high| self.pairs_of_products(rn, rm, signs, high);
        let first_row = sum(rm, false)?;
        let second_row = sum(rm, true)?;
        let exchanged = self.extract(rm, rm, 8)?;
        let first_row_second_column = self.pairs_of_products(rn, exchanged, signs, false)?;
        let second_row_first_column = self.pairs_of_products(rn, exchanged, signs, true)?;
        let add_pairs = ADDP | WORDS;
        self.binary_in(add_pairs, first_row, first_row, first_row_second_column);
        self.binary_in(add_pairs, second_row, second_row_first_column, second_row);
        self.binary_in(add_pairs, first_row, first_row, second_row);
        self.binary_in(ADD | WORDS, rd, rd, first_row);
        Some(())
    }

    /// `SQRDMLAH` and `SQRDMLSH`. The exact sum of twice the product and the shifted
    /// accumulator has one bit more than a double element, so everything is halved.
    pub(super) fn doubling_accumulation(&mut self) -> Option<()> {
        const SSHLL: u32 = 0x0f00_a400;
        const SMLAL: u32 = 0x0e20_8000;
        /// The bit that makes `SMLSL` of `SMLAL`.
        const SUBTRACTS: u32 = 1 << 13;
        const SQRSHRN: u32 = 0x0f00_9c00;
        let word = self.word;
        let [rd, rn, rm] = [RD, RN, RM].map(|low| self.register(low));
        let bits = 8 << self.field(22, 2);
        let is_scalar = self.field(28, 1) != 0 && self.field(30, 1) != 0;
        let is_by_element = self.field(24, 1) != 0;
        let (second, subtracts) = if is_by_element {
            let (high, low) = (self.field(11, 1), self.field(20, 2));
            let (register, index) = if bits == 16 {
                (rm & 15, high << 2 | low)
            } else {
                (rm, high << 1 | low >> 1)
            };
            (
                self.duplicate(bits, register, index)?,
                self.field(13, 1) != 0,
            )
        } else {
            (rm, self.field(11, 1) != 0)
        };
        // Elements that do not count must not set FPSR.QC.
        let (addend, first, second) = if is_scalar {
            let addend = self.isolate(bits, rd, 0)?;
            (
                addend,
                self.isolate(bits, rn, 0)?,
                self.isolate(bits, second, 0)?,
            )
        } else {
            (rd, rn, second)
        };

        let size = self.field(22, 2) << 22;
        let product = SMLAL | size | if subtracts { SUBTRACTS } else { 0 };
        let halves: &[u32] = if !is_scalar && word & Q != 0 {
            &[0, Q]
        } else {
            &[0]
        };
        let mut sums = Vec::with_capacity(halves.len());
        for q in halves {
            let sum = self.temporary()?;
            self.shift_left_in(SSHLL | q, bits, sum, addend, bits - 1);
            self.binary_in(product | q, sum, first, second);
            sums.push(sum);
        }
        for (sum, q) in sums.into_iter().zip(halves) {
            self.shift_right_in(SQRSHRN | q, bits, rd, sum, bits - 1);
        }
        Some(())
    }

    /// `FMLAL` and `FMLSL` of halves, then `BFMLALB` and `BFMLALT`: accumulations of
    /// exact products in single precision.
    pub(super) fn long_accumulation(&mut self) -> Option<()> {
        const FCVTL_HALVES: u32 = 0x0e21_7800;
        const FMLA_SINGLES: u32 = 0x4e20_cc00;
        const FCMEQ_SINGLES: u32 = 0x4e20_e400;
        const TRN1_HALVES: u32 = 0x4e40_2800;
        const TRN2_HALVES: u32 = 0x4e40_6800;
        /// `CMHI` of words.
        const CMHI_WORDS: u32 = super::CMHI | WORDS;
        let word = self.word;
        let [rd, rn, rm] = [RD, RN, RM].map(|low| self.register(low));
        let is_by_element = self.field(24, 1) != 0;
        let element = |expansion: &mut Self| {
            let index = expansion.field(11, 1) << 2 | expansion.field(20, 2);
            expansion.duplicate(16, rm & 15, index)
        };
        let is_brain_float = if is_by_element {
            word & 0xbfc0_f400 == 0x0fc0_f000
        } else {
            word & 0xbfe0_fc00 == 0x2ec0_fc00
        };
        if is_brain_float {
            // Such a number is the upper half of a single, also a signaling NaN.
            let second = if is_by_element { element(self)? } else { rm };
            let is_top = word & Q != 0;
            let transpose = if is_top { TRN2_HALVES } else { TRN1_HALVES };
            let zero = self.temporary()?;
            self.emit(MOVI_ZERO | zero);
            let first = self.binary(transpose, zero, rn)?;
            self.binary_in(transpose, zero, zero, second);
            self.binary_in(FMLA_SINGLES, rd, first, zero);
            return Some(());
        }

        let is_half = |class: [(u32, u32); 4]| class.iter().any(|&(m, v)| word & m == v);
        let known = is_half([
            (0xbf60_fc00, 0x0e20_ec00),
            (0xbf60_fc00, 0x2e20_cc00),
            (0xbfc0_b400, 0x0f80_0000),
            (0xbfc0_b400, 0x2f80_8000),
        ]);
        if !known {
            return None;
        }
        let q = word & Q;
        let is_upper = word & UNSIGNED != 0;
        let subtracts = if is_by_element {
            self.field(14, 1) != 0
        } else {
            self.field(23, 1) != 0
        };
        // The part of four or of two halves that the instruction takes.
        let part = |expansion: &mut Self, register: u32| match (is_upper, q != 0) {
            (false, true) => Some(register),
            (true, true) => expansion.binary(EXT | 8 << 11, register, register),
            // The conversion of the other halves must not set FPSR.IOC.
            (_, false) => expansion.isolate(32, register, u32::from(is_upper)),
        };
        let mut first = part(self, rn)?;
        let second = if is_by_element {
            element(self)?
        } else {
            part(self, rm)?
        };
        if subtracts {
            const MOVI_SIGNS: u32 = 0x4f04_a400;
            let signs = self.temporary()?;
            self.emit(MOVI_SIGNS | signs);
            self.binary_in(super::EOR, signs, signs, first);
            first = signs;
        }
        // The conversions make signaling NaNs quiet, but the first one has to be the
        // result, unless the accumulator is one. It takes the place of the accumulator,
        // and of the first factor, whose product must not be that of infinity and zero.
        let limits = self.signaling_limits()?;
        let in_first = self.signaling(first, limits)?;
        let any = self.signaling(second, limits)?;
        self.release(&limits);
        let signaling = self.copy(second)?;
        self.binary_in(BIT, signaling, first, in_first);
        self.binary_in(ORR, any, any, in_first);
        self.release(&[in_first]);
        let factor = self.copy(first)?;
        self.binary_in(BIT, factor, signaling, any);
        for register in [factor, signaling] {
            self.unary_in(FCVTL_HALVES, register, register);
        }
        // A mask of halves becomes one of singles.
        const SXTL_HALVES: u32 = 0x0f10_a400;
        self.unary_in(SXTL_HALVES, any, any);
        let wide = self.unary(FCVTL_HALVES, second)?;
        // Signaling singles are above 0xff000000 and below 0xff800000 without a sign.
        let addend = self.copy(rd)?;
        let doubled = self.temporary()?;
        self.binary_in(ADD | WORDS, doubled, rd, rd);
        let limit = self.constant(splat(32, 0x00ff_ffff))?;
        self.binary_in(ADD | WORDS, doubled, doubled, limit);
        self.constant_in(limit, splat(32, 0x007f_ffff));
        self.binary_in(CMHI_WORDS, doubled, limit, doubled);
        self.binary_in(super::BIC, any, any, doubled);
        self.binary_in(BIT, addend, signaling, any);
        // A denormal accumulator sets FPSR.IDC even if the result is another NaN.
        self.binary_in(FCMEQ_SINGLES & !Q | q, any, rd, rd);
        self.binary_in(FMLA_SINGLES & !Q | q, addend, factor, wide);
        self.binary_in(ORR & !Q | q, rd, addend, addend);
        Some(())
    }
}
