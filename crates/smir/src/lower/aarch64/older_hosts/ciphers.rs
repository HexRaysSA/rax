//! Cryptographic instructions: AES, the carry-less product of doublewords, SHA-1, SHA-256,
//! SHA-512 and the operations of SHA-3.

use super::{
    ADD, AND, BIC, BSL, EOR, EXT, Expansion, MOVI_ZERO, RA, RD, RM, RN, SHL, SLI, SRI, USHR, splat,
};

const WORDS: u32 = 2 << 22;
const DOUBLEWORDS: u32 = 3 << 22;
/// `REV32` of halves: exchanges the halves of each word.
const REV32_HALVES: u32 = 0x6e60_0800;
const ZIP1_WORDS: u32 = 0x4e80_3800;
const ZIP1_DOUBLEWORDS: u32 = 0x4ec0_3800;
const ZIP2_DOUBLEWORDS: u32 = 0x4ec0_7800;

/// The functions of three words in SHA-1 and SHA-256.
#[derive(Clone, Copy, Debug)]
enum Mixing {
    Choice,
    Parity,
    Majority,
}

/// The S-box of AES, FIPS 197, figure 7.
const SUBSTITUTION: [u8; 256] = substitution();

/// The inverse of [`SUBSTITUTION`], FIPS 197, figure 14.
const INVERSE_SUBSTITUTION: [u8; 256] = {
    let mut inverse = [0; 256];
    let mut index = 0;
    while index < 256 {
        inverse[SUBSTITUTION[index] as usize] = index as u8;
        index += 1;
    }
    inverse
};

/// FIPS 197, section 5.1.1: the inverse in GF(2^8), then an affine map.
const fn substitution() -> [u8; 256] {
    let mut result = [0; 256];
    // `power` runs through all elements as powers of 3, and `inverse` through theirs.
    let (mut power, mut inverse) = (1u8, 1u8);
    loop {
        power = power ^ double(power);
        // Division by 3 is a multiplication with 0xf6.
        inverse ^= inverse << 1;
        inverse ^= inverse << 2;
        inverse ^= inverse << 4;
        if inverse & 0x80 != 0 {
            inverse ^= 9;
        }
        let rotated = inverse
            ^ inverse.rotate_left(1)
            ^ inverse.rotate_left(2)
            ^ inverse.rotate_left(3)
            ^ inverse.rotate_left(4);
        result[power as usize] = rotated ^ 0x63;
        if power == 1 {
            break;
        }
    }
    result[0] = 0x63;
    result
}

/// `value` times x in GF(2^8).
const fn double(value: u8) -> u8 {
    value << 1 ^ if value & 0x80 != 0 { 0x1b } else { 0 }
}

/// The indexes that make the rows of the state rotate, FIPS 197, sections 5.1.2 and
/// 5.3.1.
fn shifted_rows(is_inverse: bool) -> u128 {
    let bytes = std::array::from_fn(|position| {
        let (row, column) = (position % 4, position / 4);
        let source = if is_inverse {
            column + 4 - row
        } else {
            column + row
        };
        (4 * (source % 4) + row) as u8
    });
    u128::from_le_bytes(bytes)
}

impl Expansion {
    /// An instruction for cryptography.
    pub(super) fn cipher(&mut self) -> Option<()> {
        let word = self.word;
        let [rd, rn, rm, ra] = [RD, RN, RM, RA].map(|low| self.register(low));
        match word & 0xffff_fc00 {
            0x4e28_4800 => return self.substitute(false),
            0x4e28_5800 => return self.substitute(true),
            0x4e28_6800 => return self.mix_columns(rn),
            0x4e28_7800 => return self.unmix_columns(),
            0x5e28_0800 => {
                // SHA1H rotates a word to the left by 30.
                let source = self.isolate(32, rn, 0)?;
                let rotated = self.rotated(32, source, 2)?;
                self.isolate_in(32, rd, rotated, 0);
                return Some(());
            }
            0x5e28_1800 => return self.sha1_schedule(),
            0x5e28_2800 => {
                // SHA256SU0.
                let next = self.extract(rd, rn, 4)?;
                let mixed = self.mixed(32, next, [7, 18], 3)?;
                self.binary_in(ADD | WORDS, rd, rd, mixed);
                return Some(());
            }
            0xcec0_8000 => {
                // SHA512SU0.
                let next = self.extract(rd, rn, 8)?;
                let mixed = self.mixed(64, next, [1, 8], 7)?;
                self.binary_in(ADD | DOUBLEWORDS, rd, rd, mixed);
                return Some(());
            }
            _ => {}
        }
        match word & 0xffe0_fc00 {
            0x5e00_0000 => self.sha1_rounds(Mixing::Choice)?,
            0x5e00_1000 => self.sha1_rounds(Mixing::Parity)?,
            0x5e00_2000 => self.sha1_rounds(Mixing::Majority)?,
            0x5e00_4000 => self.sha256_rounds([rn, rd], false)?,
            0x5e00_5000 => self.sha256_rounds([rd, rn], true)?,
            0x5e00_3000 => {
                // SHA1SU0.
                let next = self.extract(rd, rn, 8)?;
                self.binary_in(EOR, next, next, rd);
                self.binary_in(EOR, rd, next, rm);
            }
            0x5e00_6000 => self.sha256_schedule()?,
            0xce60_8000 => self.sha512_rounds()?,
            0xce60_8400 => self.sha512_other_rounds()?,
            0xce60_8800 => {
                // SHA512SU1.
                let mixed = self.mixed(64, rn, [19, 61], 6)?;
                self.binary_in(ADD | DOUBLEWORDS, mixed, mixed, rm);
                self.binary_in(ADD | DOUBLEWORDS, rd, rd, mixed);
            }
            0xce60_8c00 => {
                // RAX1.
                let rotated = self.rotated(64, rm, 63)?;
                self.binary_in(EOR, rd, rotated, rn);
            }
            0x0ee0_e000 => self.polynomial_product(rn, rm)?,
            0x4ee0_e000 => {
                let first = self.isolate(64, rn, 1)?;
                let second = self.isolate(64, rm, 1)?;
                self.polynomial_product(first, second)?;
            }
            _ => match word & 0xffe0_8000 {
                // EOR3 and BCAX.
                0xce00_0000 => {
                    let sum = self.binary(EOR, rm, ra)?;
                    self.binary_in(EOR, rd, sum, rn);
                }
                0xce20_0000 => {
                    let kept = self.binary(BIC, rm, ra)?;
                    self.binary_in(EOR, rd, kept, rn);
                }
                _ if word & 0xffe0_0000 == 0xce80_0000 => {
                    // XAR.
                    let amount = self.field(10, 6);
                    let sum = self.binary(EOR, rn, rm)?;
                    let rotated = if amount == 0 {
                        sum
                    } else {
                        self.rotated(64, sum, amount)?
                    };
                    self.binary_in(super::ORR, rd, rotated, rotated);
                }
                _ => return None,
            },
        }
        Some(())
    }

    /// The sum of `rn` rotated right by both `rotations` and shifted right by `shift`.
    fn mixed(&mut self, bits: u32, rn: u32, rotations: [u32; 2], shift: u32) -> Option<u32> {
        let first = self.rotated(bits, rn, rotations[0])?;
        let second = self.rotated(bits, rn, rotations[1])?;
        self.binary_in(EOR, first, first, second);
        self.shift_right_in(USHR, bits, second, rn, shift);
        self.binary_in(EOR, first, first, second);
        self.release(&[second]);
        Some(first)
    }

    /// The sum of the doublewords of `rn` rotated right by three amounts.
    fn three_rotations(&mut self, rn: u32, rotations: [u32; 3]) -> Option<u32> {
        let [first, second, third] = rotations.map(|amount| self.rotated(64, rn, amount));
        let (first, second, third) = (first?, second?, third?);
        self.binary_in(EOR, first, first, second);
        self.binary_in(EOR, first, first, third);
        self.release(&[second, third]);
        Some(first)
    }

    /// `AESE` and `AESD`: add the key, exchange bytes and look each of them up.
    fn substitute(&mut self, is_inverse: bool) -> Option<()> {
        const TBL: u32 = 0x4e00_0000;
        const TBL_FOUR: u32 = 0x4e00_6000;
        const TBX_FOUR: u32 = 0x4e00_7000;
        const SUB_BYTES: u32 = 0x6e20_8400;
        let [rd, rn] = [RD, RN].map(|low| self.register(low));
        let table = if is_inverse {
            &INVERSE_SUBSTITUTION
        } else {
            &SUBSTITUTION
        };
        let state = self.binary(EOR, rd, rn)?;
        let rows = self.constant(shifted_rows(is_inverse))?;
        self.binary_in(TBL, state, state, rows);
        // A quarter of the table is in four registers. An index outside of it keeps
        // the byte, or gives zero for the first quarter.
        let quarter = rows;
        self.constant_in(quarter, splat(8, 64));
        let first = self.table()?;
        for (index, bytes) in table.chunks_exact(64).enumerate() {
            for (offset, row) in (0..).zip(bytes.chunks_exact(16)) {
                let row = u128::from_le_bytes(row.try_into().ok()?);
                self.constant_in(first + offset, row);
            }
            if index == 0 {
                self.binary_in(TBL_FOUR, rd, first, state);
            } else {
                self.binary_in(SUB_BYTES, state, state, quarter);
                self.binary_in(TBX_FOUR, rd, first, state);
            }
        }
        Some(())
    }

    /// Each byte of `rn` times x in GF(2^8).
    fn doubled(&mut self, rn: u32) -> Option<u32> {
        const CMLT_ZERO: u32 = 0x4e20_a800;
        const MOVI_BYTES: u32 = 0x4f00_e400;
        /// The immediate 0x1b in its two fields.
        const POLYNOMIAL: u32 = 0b1_1011 << 5;
        let reduction = self.unary(CMLT_ZERO, rn)?;
        let polynomial = self.temporary()?;
        self.emit(MOVI_BYTES | POLYNOMIAL | polynomial);
        self.binary_in(AND, reduction, reduction, polynomial);
        self.shift_left_in(SHL, 8, polynomial, rn, 1);
        self.binary_in(EOR, reduction, reduction, polynomial);
        self.release(&[polynomial]);
        Some(reduction)
    }

    /// `AESMC` of `rn`. With the sum t of a byte and the next one of its column, the
    /// result is 2 t, the next byte and the t after the next one.
    fn mix_columns(&mut self, rn: u32) -> Option<()> {
        let next = self.rotated(32, rn, 8)?;
        let sum = self.binary(EOR, rn, next)?;
        let doubled = self.doubled(sum)?;
        self.unary_in(REV32_HALVES, sum, sum);
        self.binary_in(EOR, doubled, doubled, next);
        self.binary_in(EOR, self.register(RD), doubled, sum);
        Some(())
    }

    /// `AESIMC`: `AESMC` after the addition of 4 times the sum of a byte and the one
    /// two places after it.
    fn unmix_columns(&mut self) -> Option<()> {
        let rn = self.register(RN);
        let exchanged = self.unary(REV32_HALVES, rn)?;
        self.binary_in(EOR, exchanged, exchanged, rn);
        let doubled = self.doubled(exchanged)?;
        let fourfold = self.doubled(doubled)?;
        self.binary_in(EOR, fourfold, fourfold, rn);
        self.release(&[exchanged, doubled]);
        self.mix_columns(fourfold)
    }

    /// `SHA1SU1`: the last word also depends on the first result.
    fn sha1_schedule(&mut self) -> Option<()> {
        let [rd, rn] = [RD, RN].map(|low| self.register(low));
        let zero = self.temporary()?;
        self.emit(MOVI_ZERO | zero);
        let sum = self.extract(rn, zero, 4)?;
        self.binary_in(EOR, sum, sum, rd);
        let first = self.extract(zero, sum, 4)?;
        let again = self.rotated(32, first, 30)?;
        let rotated = self.rotated(32, sum, 31)?;
        self.binary_in(EOR, rd, rotated, again);
        Some(())
    }

    /// Word `index` of `rn` in the lowest element. The others have no meaning.
    fn lowest_word(&mut self, rn: u32, index: u32) -> Option<u32> {
        if index == 0 {
            Some(rn)
        } else {
            self.extract(rn, rn, 4 * index)
        }
    }

    /// `SHA1C`, `SHA1P` and `SHA1M`: four rounds, FIPS 180-4, section 6.1.2. `Vd` has the
    /// words A to D, `Vn` has E and `Vm` the next words of the schedule with their
    /// constant. Each variable is the lowest word of a register.
    fn sha1_rounds(&mut self, mixing: Mixing) -> Option<()> {
        let [rd, rn, rm] = [RD, RN, RM].map(|low| self.register(low));
        let (mut a, mut e) = (rd, rn);
        let mut b = self.lowest_word(rd, 1)?;
        let mut c = self.lowest_word(rd, 2)?;
        let mut d = self.lowest_word(rd, 3)?;
        for round in 0..4 {
            let sum = self.rotated(32, a, 27)?;
            let mixed = self.mixed_words(mixing, [b, c, d])?;
            self.binary_in(ADD | WORDS, sum, sum, mixed);
            self.binary_in(ADD | WORDS, sum, sum, e);
            self.release(&[mixed, e]);
            let word = self.lowest_word(rm, round)?;
            self.binary_in(ADD | WORDS, sum, sum, word);
            self.release(&[word]);
            let rotated = self.rotated(32, b, 2)?;
            self.release(&[b]);
            (a, b, c, d, e) = (sum, a, rotated, c, d);
        }
        let first = self.binary(ZIP1_WORDS, a, b)?;
        let second = self.binary(ZIP1_WORDS, c, d)?;
        self.combine(rd, first, second);
        Some(())
    }

    /// A function of three variables, FIPS 180-4, section 4.1.
    fn mixed_words(&mut self, mixing: Mixing, [x, y, z]: [u32; 3]) -> Option<u32> {
        let result = match mixing {
            Mixing::Choice => {
                let result = self.copy(x)?;
                self.binary_in(BSL, result, y, z);
                result
            }
            Mixing::Parity => {
                let result = self.binary(EOR, x, y)?;
                self.binary_in(EOR, result, result, z);
                result
            }
            Mixing::Majority => {
                // Where two of them differ, the third one decides.
                let result = self.binary(EOR, x, y)?;
                self.binary_in(BSL, result, z, y);
                result
            }
        };
        Some(result)
    }

    /// Four rounds of SHA-256, FIPS 180-4, section 6.2.2, with the words E to H and A to D
    /// in `state` and the next words of the schedule with their constants in `Vm`. `Vd`
    /// becomes the new words A to D for `SHA256H`, or E to H for `SHA256H2`, which has
    /// `returns_second` set.
    ///
    /// Each register with variables has one of E to H as its lowest word, and the one of
    /// A to D at the same place as the lower word of the other doubleword. So both halves
    /// of a round take the same instructions. The other words have no meaning.
    fn sha256_rounds(&mut self, state: [u32; 2], returns_second: bool) -> Option<()> {
        /// The amounts to the right of Sigma1 and Sigma0.
        const ROTATIONS: [[u8; 2]; 3] = [[6, 2], [11, 13], [25, 22]];
        /// `TRN1` of words, `USHL` of doublewords and `INS` of the lower doubleword.
        const TRN1_WORDS: u32 = 0x4e80_2800;
        const USHL_DOUBLEWORDS: u32 = 0x6ee0_4400;
        const INS_LOWER_DOUBLEWORD: u32 = 0x6e08_0400;
        const DUP_WORD: u32 = 0x4e04_0400;
        let [rd, rm] = [RD, RM].map(|low| self.register(low));
        let [second, first] = state;
        let mut e_a = self.binary(ZIP1_DOUBLEWORDS, second, first)?;
        let mut g_c = self.binary(ZIP2_DOUBLEWORDS, second, first)?;
        let mut f_b = self.temporary()?;
        self.shift_right_in(USHR, 64, f_b, e_a, 32);
        let mut h_d = self.temporary()?;
        self.shift_right_in(USHR, 64, h_d, g_c, 32);
        let mut rotations = Vec::with_capacity(ROTATIONS.len());
        for [lower, upper] in ROTATIONS {
            // A negative count shifts to the right.
            let count = |amount: u8| u128::from(amount.wrapping_neg());
            rotations.push(self.constant(count(upper) << 64 | count(lower))?);
        }

        for round in 0..4 {
            // The lower word of a shifted doubleword with two copies is rotated.
            let copies = self.binary(TRN1_WORDS, e_a, e_a)?;
            let sums = self.binary(USHL_DOUBLEWORDS, copies, rotations[0])?;
            let rotated = self.binary(USHL_DOUBLEWORDS, copies, rotations[1])?;
            self.binary_in(EOR, sums, sums, rotated);
            self.binary_in(USHL_DOUBLEWORDS, rotated, copies, rotations[2]);
            self.binary_in(EOR, sums, sums, rotated);
            self.release(&[copies, rotated]);

            // The choice of E, F and G with the majority of A, B and C.
            let choice = self.mixed_words(Mixing::Choice, [e_a, f_b, g_c])?;
            let mixed = self.mixed_words(Mixing::Majority, [e_a, f_b, g_c])?;
            self.unary_in(INS_LOWER_DOUBLEWORD, mixed, choice);
            self.binary_in(ADD | WORDS, sums, sums, mixed);
            self.release(&[choice, mixed]);

            // D and the sum for the new A, to which the sum for the new E belongs as well.
            let next = self.binary(ZIP2_DOUBLEWORDS, h_d, sums)?;
            self.binary_in(ADD | WORDS, h_d, h_d, sums);
            self.release(&[sums]);
            let word = self.lowest_word(rm, round)?;
            self.binary_in(ADD | WORDS, h_d, h_d, word);
            self.release(&[word]);
            self.unary_in(DUP_WORD, h_d, h_d);
            self.binary_in(ADD | WORDS, next, next, h_d);
            self.release(&[h_d]);
            (e_a, f_b, g_c, h_d) = (next, e_a, f_b, g_c);
        }
        let low = self.binary(TRN1_WORDS, e_a, f_b)?;
        let high = self.binary(TRN1_WORDS, g_c, h_d)?;
        let words = if returns_second {
            ZIP1_DOUBLEWORDS
        } else {
            ZIP2_DOUBLEWORDS
        };
        self.binary_in(words, rd, low, high);
        Some(())
    }

    /// `SHA256SU1`: the two upper words depend on the two lower results.
    fn sha256_schedule(&mut self) -> Option<()> {
        const ROTATIONS: [u32; 2] = [17, 19];
        let [rd, rn, rm] = [RD, RN, RM].map(|low| self.register(low));
        let sum = self.extract(rn, rm, 4)?;
        self.binary_in(ADD | WORDS, sum, sum, rd);
        let last = self.isolate(64, rm, 1)?;
        let low = self.mixed(32, last, ROTATIONS, 10)?;
        self.binary_in(ADD | WORDS, sum, sum, low);
        self.isolate_in(64, last, sum, 0);
        let high = self.mixed(32, last, ROTATIONS, 10)?;
        self.emit(MOVI_ZERO | last);
        self.binary_in(EXT | 8 << 11, high, last, high);
        self.binary_in(ADD | WORDS, rd, sum, high);
        Some(())
    }

    /// `SHA512H`: two times the sum of a word, the function Sigma1 and the choice, with
    /// the upper doublewords first.
    fn sha512_rounds(&mut self) -> Option<()> {
        const SIGMA: [u32; 3] = [14, 18, 41];
        let [rd, rn, rm] = [RD, RN, RM].map(|low| self.register(low));
        let e = self.isolate(64, rm, 1)?;
        let f = self.isolate(64, rn, 0)?;
        let g = self.isolate(64, rn, 1)?;
        let next = self.isolate(64, rd, 1)?;
        let sigma = self.three_rotations(e, SIGMA)?;
        self.binary_in(ADD | DOUBLEWORDS, next, next, sigma);
        self.release(&[sigma]);
        let choice = self.copy(e)?;
        self.binary_in(BSL, choice, f, g);
        self.binary_in(ADD | DOUBLEWORDS, next, next, choice);
        // The upper half of the result is `next`. The other round takes its sum.
        self.isolate_in(64, g, rm, 0);
        self.binary_in(ADD | DOUBLEWORDS, g, g, next);
        let sigma = self.three_rotations(g, SIGMA)?;
        self.binary_in(BSL, g, e, f);
        self.binary_in(ADD | DOUBLEWORDS, g, g, sigma);
        self.binary_in(ADD | DOUBLEWORDS, g, g, rd);
        self.combine(rd, g, next);
        Some(())
    }

    /// `SHA512H2`: two times the sum of a word, the function Sigma0 and the majority.
    fn sha512_other_rounds(&mut self) -> Option<()> {
        const SIGMA: [u32; 3] = [28, 34, 39];
        let [rd, rn, rm] = [RD, RN, RM].map(|low| self.register(low));
        let b = self.isolate(64, rm, 0)?;
        let c = self.isolate(64, rm, 1)?;
        let a = self.isolate(64, rn, 0)?;
        let next = self.isolate(64, rd, 1)?;
        let sigma = self.three_rotations(b, SIGMA)?;
        self.binary_in(ADD | DOUBLEWORDS, next, next, sigma);
        self.release(&[sigma]);
        self.add_majority(next, [a, c, b])?;
        let sigma = self.three_rotations(next, SIGMA)?;
        self.binary_in(ADD | DOUBLEWORDS, sigma, sigma, rd);
        self.add_majority(sigma, [next, b, c])?;
        self.combine(rd, sigma, next);
        Some(())
    }

    /// Add the bits that most of the three `operands` have to `sum`.
    fn add_majority(&mut self, sum: u32, operands: [u32; 3]) -> Option<()> {
        let [first, second, third] = operands;
        // Where two of them differ, the third one decides.
        let differs = self.binary(EOR, first, second)?;
        self.binary_in(BSL, differs, third, first);
        self.binary_in(ADD | DOUBLEWORDS, sum, sum, differs);
        self.release(&[differs]);
        Some(())
    }

    /// The low doublewords of `low` and `high` in `rd`.
    fn combine(&mut self, rd: u32, low: u32, high: u32) {
        self.binary_in(ZIP1_DOUBLEWORDS, rd, low, high);
    }

    /// `PMULL` of the low doublewords of `rn` and `rm`.
    ///
    /// `PMULL` of bytes multiplies the bytes at the same place. For the products of the
    /// bytes i and i + k, one operand is rotated by k bytes, for each k from 0 to 4 and
    /// for both operands. A product of the bytes i and j belongs i + j bytes above the
    /// lowest one. In a vector for k, it is at 2 i, so it moves up by k bytes, or, if
    /// i + k is above 7, also down by 8 bytes.
    fn polynomial_product(&mut self, rn: u32, rm: u32) -> Option<()> {
        const PMULL_BYTES: u32 = 0x0e20_e000;
        /// `EXT` of vectors of 8 bytes.
        const EXT_LOW: u32 = 0x2e00_0000;
        let zero = self.temporary()?;
        self.emit(MOVI_ZERO | zero);
        let product = self.binary(PMULL_BYTES, rn, rm)?;
        for distance in 1..=4 {
            let rotation = EXT_LOW | distance << 11;
            let rotated = self.binary(rotation, rm, rm)?;
            let sum = self.binary(PMULL_BYTES, rn, rotated)?;
            if distance < 4 {
                self.binary_in(rotation, rotated, rn, rn);
                self.binary_in(PMULL_BYTES, rotated, rotated, rm);
                self.binary_in(EOR, sum, sum, rotated);
            }
            // The products of the last `distance` bytes.
            self.constant_in(rotated, !0 << (128 - 16 * distance));
            self.binary_in(AND, rotated, sum, rotated);
            self.binary_in(EOR, sum, sum, rotated);
            self.binary_in(EXT | 8 << 11, rotated, rotated, zero);
            self.binary_in(EOR, sum, sum, rotated);
            self.binary_in(EXT | (16 - distance) << 11, sum, zero, sum);
            self.binary_in(EOR, product, product, sum);
            self.release(&[rotated, sum]);
        }
        self.binary_in(super::ORR, self.register(RD), product, product);
        Some(())
    }
}

const _: () = {
    // Figure 7 of FIPS 197 has these entries at 0x01, 0x53 and 0xff.
    assert!(SUBSTITUTION[0x01] == 0x7c && SUBSTITUTION[0x53] == 0xed);
    assert!(SUBSTITUTION[0xff] == 0x16 && INVERSE_SUBSTITUTION[0x63] == 0);
    assert!(SLI & 0xff00_0000 == SRI & 0xff00_0000);
};
