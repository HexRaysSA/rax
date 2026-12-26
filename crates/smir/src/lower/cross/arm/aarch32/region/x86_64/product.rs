//! Advanced SIMD operations of the optional extensions that add up products,
//! and the arrangement of the operands of complex arithmetic.

use super::super::vector::{Complex, Float, Product, Vector};
use super::asm::Reg;
use super::sse::{Packed, PackedShift};
use super::vector::{
    ADD, FIRST, OLD, OTHER, RESULT, SECOND, SUB, UNPACK_HIGH, UNPACK_LOW, WORK, repeat, sized,
};
use super::{Emitter, Label};

const WORD: u8 = 2;
/// Selectors of a shuffle of words.
const SWAP_WORDS: u8 = 0b10_11_00_01;
const SWAP_DOUBLEWORDS: u8 = 0b01_00_11_10;
const EVEN_WORDS: u8 = 0b10_10_00_00;
const ODD_WORDS: u8 = 0b11_11_01_01;

/// The products of the first elements of each group of a rounding
/// accumulation, and after them those of the second.
const PRODUCTS: [Reg; 2] = [8, 9];
/// The accumulated sums that belong to [`PRODUCTS`].
const SUMS: [Reg; 2] = [10, 11];
const ROUNDING: Reg = 12;

/// Whether the operation adds products of bytes.
pub(super) fn is_integer(op: Product) -> bool {
    !matches!(
        op,
        Product::Bfdot | Product::Bfmmla | Product::Bfmlalb | Product::Bfmlalt
    )
}

/// The selector of a shuffle of elements that copies the part of each complex
/// number of `n` that VCMLA multiplies to the place of the other part.
pub(super) fn multiplied_parts(op: Complex) -> u8 {
    if op.quarters() % 2 == 0 {
        EVEN_WORDS
    } else {
        ODD_WORDS
    }
}

/// Whether the bytes of the operands of a sum of products are signed.
#[derive(Clone, Copy)]
struct Signs {
    first: bool,
    second: bool,
}

impl Emitter {
    /// Adds the doubled products of [`FIRST`] and [`SECOND`] to [`OLD`], or
    /// subtracts them. Leaves the rounded and saturated upper halves in
    /// [`RESULT`] and sets QC.
    pub(super) fn rounding_accumulate(&mut self, subtract: bool, size: u8) {
        self.lose_copies();
        if size == WORD {
            self.accumulate_words(subtract);
        } else {
            self.accumulate_halfwords(subtract);
        }
    }

    /// The sums are halved, because then they fit a lane of 32 bits.
    fn accumulate_halfwords(&mut self, subtract: bool) {
        const HALFWORD: u8 = 1;
        let [low, high] = PRODUCTS;
        self.asm.mov_xmm(low, FIRST);
        self.asm.packed(Packed::MultiplyLowWords, low, SECOND);
        self.asm
            .packed(Packed::MultiplyHighSignedWords, FIRST, SECOND);
        self.asm.mov_xmm(high, low);
        self.asm.packed(sized(UNPACK_LOW, HALFWORD), low, FIRST);
        self.asm.packed(sized(UNPACK_HIGH, HALFWORD), high, FIRST);
        // The accumulator moves to the upper halfword of each lane.
        for (sum, unpack) in SUMS.into_iter().zip([UNPACK_LOW, UNPACK_HIGH]) {
            self.asm.packed(Packed::Xor, sum, sum);
            self.asm.packed(sized(unpack, HALFWORD), sum, OLD);
            self.asm
                .packed_shift(PackedShift::RightSignedDwords, sum, 1);
        }
        self.constant(ROUNDING, repeat(WORD, 1 << 14));
        self.accumulate(subtract, WORD);
        for sum in SUMS {
            self.asm
                .packed_shift(PackedShift::RightSignedDwords, sum, 15);
        }
        let [low, high] = SUMS;
        self.asm.mov_xmm(RESULT, low);
        self.asm.packed(Packed::PackSignedDwords, RESULT, high);
        // A result that does not extend to the sum has saturated.
        for (extended, unpack) in [(WORK, UNPACK_LOW), (OTHER, UNPACK_HIGH)] {
            self.asm.packed(sized(unpack, HALFWORD), extended, RESULT);
            self.asm
                .packed_shift(PackedShift::RightSignedDwords, extended, 16);
        }
        self.asm.packed(Packed::Xor, WORK, low);
        self.asm.packed(Packed::Xor, OTHER, high);
        self.asm.packed(Packed::Or, WORK, OTHER);
        self.saturated_if_any(WORK);
    }

    /// The sums are halved, because then they fit a lane of 64 bits.
    fn accumulate_words(&mut self, subtract: bool) {
        const DOUBLEWORD: u8 = 3;
        let [even, odd] = PRODUCTS;
        self.asm.mov_xmm(even, FIRST);
        self.asm.packed(Packed::MultiplySignedDwords, even, SECOND);
        self.asm.packed_shift(PackedShift::RightQwords, FIRST, 32);
        self.asm.packed_shift(PackedShift::RightQwords, SECOND, 32);
        self.asm.mov_xmm(odd, FIRST);
        self.asm.packed(Packed::MultiplySignedDwords, odd, SECOND);
        let [even, odd] = SUMS;
        self.asm.mov_xmm(even, OLD);
        self.asm.mov_xmm(odd, OLD);
        self.asm.packed_shift(PackedShift::RightQwords, odd, 32);
        self.constant(ROUNDING, 1 << 30);
        for sum in SUMS {
            // Twice the product with 2^30 has the accumulator at bit 31.
            self.asm.packed(Packed::MultiplySignedDwords, sum, ROUNDING);
            self.asm.packed(sized(ADD, DOUBLEWORD), sum, sum);
        }
        self.accumulate(subtract, DOUBLEWORD);
        // Bits 63 and 62 of a sum differ if its double overflows.
        self.join_upper_words(OTHER);
        for sum in SUMS {
            self.asm.packed(sized(ADD, DOUBLEWORD), sum, sum);
        }
        self.join_upper_words(RESULT);
        self.asm.mov_xmm(WORK, OTHER);
        self.asm.packed(Packed::Xor, WORK, RESULT);
        self.sign_mask(WORK, WORK, WORD);
        // The limit has the sign of the sum.
        self.sign_mask(OTHER, OTHER, WORD);
        self.constant(FIRST, repeat(WORD, 0x7fff_ffff));
        self.asm.packed(Packed::Xor, OTHER, FIRST);
        self.replace_saturated();
    }

    /// Writes the upper words of the quadwords in [`SUMS`] to the places of
    /// their elements. Uses [`WORK`].
    fn join_upper_words(&mut self, target: Reg) {
        let [even, odd] = SUMS;
        self.asm.mov_xmm(target, even);
        self.asm.packed_shift(PackedShift::RightQwords, target, 32);
        self.asm.mov_xmm(WORK, odd);
        self.asm.packed_shift(PackedShift::RightQwords, WORK, 32);
        self.asm.packed_shift(PackedShift::LeftQwords, WORK, 32);
        self.asm.packed(Packed::Or, target, WORK);
    }

    /// Adds [`PRODUCTS`] and [`ROUNDING`] to [`SUMS`].
    fn accumulate(&mut self, subtract: bool, size: u8) {
        let combine = sized(if subtract { SUB } else { ADD }, size);
        for (sum, product) in SUMS.into_iter().zip(PRODUCTS) {
            self.asm.packed(combine, sum, product);
            self.asm.packed(sized(ADD, size), sum, ROUNDING);
        }
    }

    /// Adds sums of byte products of [`FIRST`] and [`SECOND`] to [`OLD`] and
    /// leaves the result in [`RESULT`].
    pub(super) fn byte_products(&mut self, op: Product) {
        let signs = Signs {
            first: matches!(op, Product::Sdot | Product::Sudot | Product::Smmla),
            second: !matches!(op, Product::Udot | Product::Sudot | Product::Ummla),
        };
        self.dot(RESULT, signs);
        if matches!(op, Product::Smmla | Product::Ummla | Product::Usmmla) {
            // The sums of the rows with the same number, then those of
            // different ones.
            self.lose_copies();
            let [same, different] = SUMS;
            self.asm.mov_xmm(same, RESULT);
            self.asm.shuffle_words_32(SECOND, SECOND, SWAP_DOUBLEWORDS);
            self.dot(different, signs);
            for sums in SUMS {
                self.asm.shuffle_words_32(WORK, sums, SWAP_WORDS);
                self.asm.packed(Packed::AddDwords, sums, WORK);
            }
            // Each doubleword now has two copies of one sum.
            self.asm.mov_xmm(RESULT, same);
            self.asm.packed(sized(UNPACK_LOW, WORD), RESULT, different);
            self.asm.packed(sized(UNPACK_HIGH, WORD), different, same);
            self.asm.packed(Packed::UnpackLowQwords, RESULT, different);
        }
        self.asm.packed(Packed::AddDwords, RESULT, OLD);
    }

    /// Writes the sums of the four byte products of each word to `target`.
    fn dot(&mut self, target: Reg, signs: Signs) {
        self.extend_bytes(target, FIRST, false, signs.first);
        self.extend_bytes(WORK, SECOND, false, signs.second);
        self.asm.packed(Packed::MultiplyAddWords, target, WORK);
        self.extend_bytes(WORK, FIRST, true, signs.first);
        self.extend_bytes(OTHER, SECOND, true, signs.second);
        self.asm.packed(Packed::MultiplyAddWords, WORK, OTHER);
        self.asm.packed(Packed::AddDwords, target, WORK);
    }

    /// Extends the even or the odd bytes to halfwords.
    fn extend_bytes(&mut self, target: Reg, source: Reg, odd: bool, signed: bool) {
        self.asm.mov_xmm(target, source);
        if !odd {
            self.asm.packed_shift(PackedShift::LeftWords, target, 8);
        }
        let shift = if signed {
            PackedShift::RightSignedWords
        } else {
            PackedShift::RightWords
        };
        self.asm.packed_shift(shift, target, 8);
    }

    /// Turns the complex numbers of [`SECOND`] by the angle of `op`, and
    /// selects the parts of [`FIRST`] that multiply them. Returns the
    /// operation on the elements that gives the result.
    pub(super) fn arrange_complex(&mut self, op: Complex) -> Float {
        let quarters = op.quarters();
        if quarters % 2 == 1 {
            self.asm.shuffle_words_32(SECOND, SECOND, SWAP_WORDS);
        }
        // The signs of the real and the imaginary parts.
        const REAL: u64 = 1 << 31;
        const IMAGINARY: u64 = 1 << 63;
        let signs = match quarters {
            0 => 0,
            1 => REAL,
            2 => REAL | IMAGINARY,
            _ => IMAGINARY,
        };
        if signs != 0 {
            self.constant(WORK, signs);
            self.asm.packed(Packed::Xor, SECOND, WORK);
        }
        if !op.accumulates() {
            return Float::Fadd;
        }
        self.asm
            .shuffle_words_32(FIRST, FIRST, multiplied_parts(op));
        Float::Fmla
    }

    /// Emits VCADD and VCMLA of single precision.
    pub(super) fn complex(&mut self, vector: &Vector, special: Label) {
        let Vector::Complex {
            op,
            quad,
            d,
            n,
            m,
            lane,
            ..
        } = *vector
        else {
            unreachable!("{vector:?} is not an operation on complex numbers");
        };
        self.load_vector(FIRST, n, quad);
        // One number fills a doubleword.
        self.load_vector(SECOND, m, quad && lane.is_none());
        if quad && lane.is_some() {
            self.asm.packed(Packed::UnpackLowQwords, SECOND, SECOND);
        }
        let element = self.arrange_complex(op);
        if op.accumulates() {
            self.load_vector(RESULT, d, quad);
        }
        self.float_binary(element, special);
        self.store_vector(d, RESULT, quad);
    }

    /// Emits the BF16 forms of VFMAB and VFMAT.
    pub(super) fn brain_accumulate(&mut self, vector: &Vector, special: Label) {
        let Vector::Product {
            op,
            quad,
            d,
            n,
            m,
            lane,
        } = *vector
        else {
            unreachable!("{vector:?} is not a sum of products");
        };
        let odd = op == Product::Bfmlalt;
        self.load_vector(FIRST, n, quad);
        self.load_operand(SECOND, m, 1, quad, lane);
        // A BF16 number is the upper half of a single.
        for operand in [FIRST, SECOND] {
            if odd {
                self.asm.packed_shift(PackedShift::RightDwords, operand, 16);
            }
            self.asm.packed_shift(PackedShift::LeftDwords, operand, 16);
        }
        self.load_vector(RESULT, d, quad);
        self.float_binary(Float::Fmla, special);
        self.store_vector(d, RESULT, quad);
    }
}
