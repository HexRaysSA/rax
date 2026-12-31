//! Floating-point operands and results that compiled programs rarely produce:
//! NaNs, infinities, zeros, numbers at the ends of a format, registers that are
//! not NaN-boxed and numbers out of the range of an integer. Generated code has
//! to compute them with the flags of direct execution and without a call.

use std::cell::Cell;

use rax_model_riscv::Isa;
use rax_model_riscv::float::{F16, F32, F64, Fmt, RoundingMode, sf_div, sf_mul};

use super::inline::{M1, M2, MF2, OPFVF, OPFVV, check_unless, fill, op_v, set_type};
use super::walker::{Random, State};

/// Binary interchange format by the base-2 logarithm of its size in bytes.
#[derive(Clone, Copy, Debug)]
struct Format {
    sew: u64,
    /// `fmt` field of a scalar instruction.
    field: u32,
}

const H: Format = Format { sew: 1, field: 2 };
const S: Format = Format { sew: 2, field: 0 };
const D: Format = Format { sew: 3, field: 1 };

impl Format {
    fn bits(self) -> u32 {
        8 << self.sew
    }

    /// Explicit bits of the significand.
    fn significand(self) -> u32 {
        [10, 23, 52][self.sew as usize - 1]
    }

    fn sign(self) -> u64 {
        1 << (self.bits() - 1)
    }

    fn least_normal(self) -> u64 {
        1 << self.significand()
    }

    fn infinity(self) -> u64 {
        self.sign() - self.least_normal()
    }

    fn one(self) -> u64 {
        self.infinity() >> 1 & !(self.least_normal() - 1)
    }

    /// `2^exponent * (1 + fraction)` with the highest bits of `fraction`.
    fn number(self, exponent: i64, fraction: u64) -> u64 {
        let one = (self.one() >> self.significand()) as i64;
        ((one + exponent) as u64) << self.significand() | fraction >> (64 - self.significand())
    }

    /// [`Self::number`] also below the normal range, where the number has fewer
    /// digits.
    fn small_number(self, exponent: i64, fraction: u64) -> u64 {
        let least = 2 - (1 << (self.bits() - self.significand() - 2));
        if exponent >= least {
            return self.number(exponent, fraction);
        }
        let digits = self.least_normal() | fraction >> (64 - self.significand());
        digits.checked_shr((least - exponent) as u32).unwrap_or(0)
    }

    /// Number of a random class.
    fn special(self, random: &mut Random) -> u64 {
        let quiet = self.least_normal() >> 1;
        let exponents = self.infinity() >> self.significand();
        let magnitudes = [
            0,
            1,
            self.least_normal() - 1,
            self.least_normal(),
            self.least_normal() + 1,
            random.below(self.least_normal()),
            self.one(),
            self.one() + 1,
            self.one() - 1,
            self.one() | quiet,
            self.infinity() - 1,
            self.infinity(),
            self.infinity() | quiet,
            self.infinity() | quiet | 5,
            self.infinity() | 1,
            (1 + random.below(exponents - 1)) << self.significand()
                | random.below(self.least_normal()),
        ];
        let magnitude = magnitudes[random.below(magnitudes.len() as u64) as usize];
        magnitude | self.sign() * random.below(2)
    }

    /// Number next to the range of an integer type or with a fraction.
    fn near_integer_range(self, random: &mut Random) -> u64 {
        let most = [15, 65, 65][self.sew as usize - 1];
        let limits = [7, 8, 15, 16, 31, 32, 63, 64];
        let exponent = limits[random.below(8) as usize].min(most);
        let limit = self.number(exponent, 0);
        let step = random.below(3);
        let small = self.number(random.below(4) as i64 - 2, random.below(4) << 62);
        let magnitudes = [
            limit,
            limit + step,
            limit - step,
            // Half below and above the largest integer.
            self.number(exponent - 1, u64::MAX << random.below(64)),
            small,
            small,
        ];
        magnitudes[random.below(6) as usize] | self.sign() * random.below(2)
    }

    fn boxed(self, number: u64) -> u64 {
        match self.bits() {
            64 => number,
            bits => u64::MAX << bits | number,
        }
    }

    /// A NaN-boxed number, or in one of eight cases other contents.
    fn register(self, random: &mut Random, number: u64) -> u64 {
        if random.one_in(8) {
            return random.next();
        }
        self.boxed(number)
    }

    /// [`Self::register`] with contents that are either the number or not
    /// NaN-boxed.
    fn boxed_or_nan(self, random: &mut Random, number: u64) -> u64 {
        match self.bits() {
            64 => number,
            _ => self.register(random, number),
        }
    }

    fn model(self) -> Fmt {
        [F16, F32, F64][self.sew as usize - 1]
    }
}

/// Flags and one of the four modes that a host has too.
fn random_fcsr(random: &mut Random) -> u32 {
    (random.below(4) << 5 | random.below(32)) as u32
}

/// Rounds of random states for each word.
const ROUNDS: usize = 6;

fn check_scalar(word: u32, change: impl FnMut(&mut Random, &mut State)) {
    check_unless(Isa::rv64gc(), word, ROUNDS, change, |_| false);
}

/// `op` = bits 31:27, `rs2` = the second register or a selector.
fn scalar_word(op: u32, format: Format, rs2: u32, rm: u32) -> u32 {
    op << 27 | format.field << 25 | rs2 << 20 | 11 << 15 | rm << 12 | 10 << 7 | 0x53
}

/// Opcodes of the fused operations: `fmadd`, `fmsub`, `fnmsub` and `fnmadd`.
const FUSED: [u32; 4] = [0x43, 0x47, 0x4b, 0x4f];

/// `f10` = `f11 * f12 + f13` with the signs of `opcode`.
fn fused_word(opcode: u32, format: Format, rm: u32) -> u32 {
    13 << 27 | format.field << 25 | 12 << 20 | 11 << 15 | rm << 12 | 10 << 7 | opcode
}

fn special_operands(format: Format) -> impl FnMut(&mut Random, &mut State) {
    move |random, state| {
        state.fcsr = random_fcsr(random);
        for register in 11..14 {
            let number = format.special(random);
            state.f[register] = format.register(random, number);
        }
    }
}

/// Dynamic rounding mode.
const DYNAMIC: u32 = 7;

#[test]
fn special_scalars_are_inline() {
    for format in [H, S, D] {
        let mut words = Vec::new();
        // Sums, products and quotients.
        for op in 0..4 {
            words.push(scalar_word(op, format, 12, DYNAMIC));
        }
        words.push(scalar_word(0b01011, format, 0, DYNAMIC));
        // Signs, extrema with both treatments of NaNs, and comparisons.
        for form in 0..3 {
            words.push(scalar_word(0b00100, format, 12, form));
        }
        for form in 0..4 {
            words.push(scalar_word(0b00101, format, 12, form));
        }
        for form in [0, 1, 2, 4, 5] {
            words.push(scalar_word(0b10100, format, 12, form));
        }
        // fround and froundnx
        for selector in [4, 5] {
            words.push(scalar_word(0b01000, format, selector, DYNAMIC));
        }
        words.extend(FUSED.map(|opcode| fused_word(opcode, format, DYNAMIC)));
        for word in words {
            check_scalar(word, special_operands(format));
        }
    }
}

/// Copies, negations and absolute values are sign injections with two equal
/// operands. The destination is also one of the operands in some forms.
#[test]
fn signs_of_equal_and_overwritten_operands_are_inline() {
    for format in [H, S, D] {
        for form in 0..3 {
            for (rd, rs1, rs2) in [(10, 11, 11), (11, 11, 11), (11, 11, 12), (12, 11, 12)] {
                let word = 0b00100 << 27 | format.field << 25 | rs2 << 20 | rs1 << 15;
                let word = word | form << 12 | rd << 7 | 0x53;
                check_scalar(word, special_operands(format));
            }
        }
    }
}

/// To nearest, ties away from zero.
const AWAY: u32 = 4;

/// Instruction that rounds in a mode that the host does not use, with the
/// formats of its result and its operands.
struct OtherMode {
    word: u32,
    to: Format,
    from: Format,
    /// The operand of a square root is positive.
    is_root: bool,
    /// The instruction does not name the mode, which is [`AWAY`] in `frm`.
    is_dynamic: bool,
}

impl OtherMode {
    /// Flags and a mode that the instruction does not use, unless it is the one
    /// that it names.
    fn fcsr(&self, random: &mut Random) -> u32 {
        let frm = match random.below(3) {
            _ if self.is_dynamic => AWAY,
            0 => random.below(5) as u32,
            _ => 0,
        };
        frm << 5 | random.below(32) as u32
    }
}

/// Every instruction that rounds to a format, with each rounding mode that it can
/// name and with the one in `frm`.
fn other_modes() -> Vec<OtherMode> {
    let mut result = Vec::new();
    for rm in [0, 1, 2, 3, AWAY, DYNAMIC] {
        let mut add = |word, to, from, is_root| {
            result.push(OtherMode {
                word,
                to,
                from,
                is_root,
                is_dynamic: rm == DYNAMIC,
            });
        };
        for format in [H, S, D] {
            for op in 0..4 {
                let word = scalar_word(op, format, 12, rm);
                add(word, format, format, false);
            }
            let root = scalar_word(0b01011, format, 0, rm);
            add(root, format, format, true);
            for opcode in FUSED {
                add(fused_word(opcode, format, rm), format, format, false);
            }
        }
        for (to, from) in [(S, D), (H, D), (H, S)] {
            let word = scalar_word(0b01000, to, from.field, rm);
            add(word, to, from, false);
        }
    }
    result
}

/// Number near 1 for an operation with a result of format `to`. These produce
/// exact results, zeros, results in the middle of two numbers, powers of two and
/// others.
fn ordinary_number(from: Format, to: Format, random: &mut Random) -> u64 {
    let digits = u64::from(to.significand());
    // Few digits after the first one, or few around the last one.
    let fraction = match random.below(6) {
        0 => 0,
        1 => random.below(8) << 61,
        2 => random.below(8) << (63 - digits),
        3 => (random.below(4) << 62) | (random.below(8) << (63 - digits)),
        4 => u64::MAX << (62 - digits + random.below(4)),
        _ => random.next(),
    };
    // A sum depends on the last digits of both operands up to this distance.
    let spread = if to.sew == 1 { 6 } else { 30 };
    let exponent = match random.below(4) {
        0 => 0,
        1 => random.below(3) as i64 - 1,
        2 => digits as i64 - 1 + random.below(4) as i64,
        _ => random.below(2 * spread) as i64 - spread as i64,
    };
    from.number(exponent, fraction) | from.sign() * random.below(2)
}

/// Results that are too small for the normal range or too large for the format,
/// by more than their last digit.
#[test]
fn results_out_of_the_normal_range_round_in_another_mode_inline() {
    for instruction in other_modes() {
        let OtherMode { word, to, from, .. } = instruction;
        if instruction.is_root || to.sew == 3 {
            continue;
        }
        let largest = 1 << (to.bits() - to.significand() - 2);
        let is_fused = word & 0x7f != 0x53;
        let operation = if is_fused { None } else { Some(word >> 27) };
        let change = |random: &mut Random, state: &mut State| {
            state.fcsr = instruction.fcsr(random);
            // Terms and rounding change the exponent by less than 3.
            let digits = i64::from(to.significand());
            let is_small = random.one_in(2);
            let exponent = if is_small {
                2 - largest - 4 - random.below(digits as u64 + 4) as i64
            } else {
                largest + 3 + random.below(8) as i64
            };
            let step = random.below(3) as i64;
            let [first, second, third] = match operation {
                // Sums are only out of range if both terms are nearly.
                Some(0 | 1) if is_small => [exponent, exponent - 1, 0],
                Some(0 | 1) => [largest - 1; 3],
                Some(3) if is_small => {
                    let divisor = largest - 1 - step;
                    [exponent + divisor, divisor, 0]
                }
                Some(3) => [largest - 1, largest - 1 - exponent, 0],
                Some(2) | None => {
                    let factor = exponent / 2 + step - 1;
                    [exponent - factor, factor, exponent.min(largest - 1)]
                }
                Some(_) => [exponent; 3],
            };
            let is_sum = matches!(operation, Some(0 | 1)) && !is_small;
            let sign = from.sign() * random.below(2);
            for (register, exponent) in (11..).zip([first, second, third]) {
                let fraction = match random.below(3) {
                    0 => random.below(4) << 62,
                    _ => random.next(),
                } | u64::from(is_sum) << 63;
                let mut number = from.small_number(exponent, fraction);
                number |= if is_sum {
                    // Both terms have one sign after a subtraction.
                    let is_inverted = register == 12 && operation == Some(1);
                    sign ^ from.sign() * u64::from(is_inverted)
                } else {
                    from.sign() * random.below(2)
                };
                state.f[register] = from.boxed(number);
            }
        };
        check_unless(Isa::rv64gc(), word, 4 * ROUNDS, change, |_| false);
    }
}

#[test]
fn ordinary_numbers_round_in_another_mode_inline() {
    /// Rounds of random states for each word.
    const MORE_ROUNDS: usize = 40;
    for instruction in other_modes() {
        let OtherMode { to, from, .. } = instruction;
        let change = |random: &mut Random, state: &mut State| {
            state.fcsr = instruction.fcsr(random);
            for register in 11..14 {
                let mut number = ordinary_number(from, to, random);
                if instruction.is_root {
                    number &= !from.sign();
                } else if register == 12 && random.one_in(8) {
                    // The sum or the difference is 0.
                    number = state.f[11] ^ from.sign() * random.below(2);
                }
                state.f[register] = from.boxed(number);
            }
        };
        check_unless(Isa::rv64gc(), instruction.word, MORE_ROUNDS, change, |_| {
            false
        });
    }
}

/// Operands that make the result of most operations exact. A sum of zero has the
/// sign that depends on the mode.
#[test]
fn zeros_infinities_and_nans_round_in_another_mode_inline() {
    for instruction in other_modes() {
        let OtherMode { to, from, .. } = instruction;
        let quiet = from.least_normal() >> 1;
        let change = |random: &mut Random, state: &mut State| {
            state.fcsr = instruction.fcsr(random);
            let first = 11 + random.below(3) as usize;
            for register in 11..14 {
                let magnitudes = [
                    0,
                    0,
                    0,
                    from.infinity(),
                    from.infinity() | quiet,
                    from.infinity() | 1,
                ];
                let number = if register == first || random.one_in(2) {
                    magnitudes[random.below(6) as usize] | from.sign() * random.below(2)
                } else {
                    ordinary_number(from, to, random)
                };
                state.f[register] = from.boxed_or_nan(random, number);
            }
        };
        check_unless(Isa::rv64gc(), instruction.word, 8 * ROUNDS, change, |_| {
            false
        });
    }
}

/// Integers of every length, most of which the format of the result cannot hold.
#[test]
fn integers_round_in_another_mode_inline() {
    for format in [H, S, D] {
        for (integer, rm) in (0..4).flat_map(|n| [1, 2, 3, AWAY, DYNAMIC].map(|rm| (n, rm))) {
            let word = scalar_word(0b11010, format, integer, rm);
            let change = |random: &mut Random, state: &mut State| {
                state.fcsr = random.below(32) as u32;
                if rm == DYNAMIC || random.one_in(4) {
                    state.fcsr |= AWAY << 5;
                } else if random.one_in(3) {
                    state.fcsr |= (random.below(4) as u32) << 5;
                }
                let digits = 1 + random.below(64);
                let magnitude = random.next() >> (64 - digits);
                // Half of the last place, and next to it.
                let half = (1u64 << (digits - 1)) >> (format.significand() + 1);
                let magnitude = match random.below(3) {
                    0 => magnitude,
                    _ => (magnitude & !(2 * half).wrapping_sub(1) | half)
                        .wrapping_add(random.below(3))
                        .wrapping_sub(1),
                };
                state.x[11] = if integer & 1 == 0 && random.one_in(2) {
                    magnitude.wrapping_neg()
                } else {
                    magnitude
                };
            };
            check_unless(Isa::rv64gc(), word, 4 * ROUNDS, change, |_| false);
        }
    }
}

/// The result replaces an operand, or operands are the same register. Generated
/// code needs the operands again after it has the first result.
#[test]
fn results_replace_operands_in_another_mode() {
    /// The registers of the result and the operands.
    const REGISTERS: [[u32; 4]; 6] = [
        [11, 11, 12, 13],
        [12, 11, 12, 13],
        [13, 11, 12, 13],
        [10, 11, 11, 11],
        [11, 11, 11, 11],
        [12, 13, 12, 12],
    ];
    for instruction in other_modes() {
        let OtherMode { word, to, from, .. } = instruction;
        let is_fused = word & 0x7f != 0x53;
        let has_second = is_fused || word >> 27 < 4;
        for [rd, rs1, rs2, rs3] in REGISTERS {
            let mut word = word & !(31 << 15 | 31 << 7) | rs1 << 15 | rd << 7;
            if has_second {
                word = word & !(31 << 20) | rs2 << 20;
            }
            if is_fused {
                word = word & !(31 << 27) | rs3 << 27;
            }
            let change = |random: &mut Random, state: &mut State| {
                state.fcsr = instruction.fcsr(random);
                for register in 11..14 {
                    let number = match random.below(4) {
                        0 => from.special(random),
                        _ => ordinary_number(from, to, random),
                    };
                    let is_positive = instruction.is_root && !random.one_in(8);
                    let mask = if is_positive { from.sign() } else { 0 };
                    state.f[register] = from.boxed(number & !mask);
                }
            };
            check_unless(Isa::rv64gc(), word, ROUNDS, change, |_| false);
        }
    }
}

/// Operands for which an error or a result can leave the normal range.
#[test]
fn special_numbers_round_in_another_mode_inline() {
    for instruction in other_modes() {
        let OtherMode { word, from, .. } = instruction;
        let change = |random: &mut Random, state: &mut State| {
            state.fcsr = if random.one_in(2) {
                instruction.fcsr(random)
            } else {
                random_fcsr(random)
            };
            for register in 11..14 {
                let number = if random.one_in(2) {
                    from.special(random)
                } else {
                    let bias = from.one() >> from.significand();
                    let distance = random.below(bias - 1) as i64;
                    let exponent = [distance, -distance][random.below(2) as usize];
                    from.number(exponent, random.next()) | from.sign() * random.below(2)
                };
                state.f[register] = from.register(random, number);
            }
        };
        check_unless(Isa::rv64gc(), word, 16 * ROUNDS, change, |_| false);
    }
}

/// The exact result is the smallest normal number plus or less a product that is
/// too small for the sum in binary64. Only the flags tell that it underflows.
#[test]
fn fused_results_next_to_the_smallest_normal_number_underflow() {
    for format in [H, S, D] {
        let bias = format.one() >> format.significand();
        for (opcode, rm) in FUSED
            .into_iter()
            .flat_map(|opcode| (0..5).map(move |rm| (opcode, rm)))
        {
            let change = |random: &mut Random, state: &mut State| {
                state.fcsr = random_fcsr(random);
                for register in 11..14 {
                    let exponent = (bias / 2 + random.below(bias / 2)) as i64;
                    let magnitude = match register {
                        13 => format.least_normal(),
                        _ => format.number(-exponent, random.next()),
                    };
                    let number = magnitude | format.sign() * random.below(2);
                    state.f[register] = format.boxed(number);
                }
            };
            let word = fused_word(opcode, format, rm);
            check_unless(Isa::rv64gc(), word, ROUNDS, change, |_| false);
        }
    }
}

/// The rounding mode of the instruction and the one in `fcsr` differ, and only
/// the first one decides about the result. Zeros keep their sign.
#[test]
fn special_numbers_round_to_integral_values_inline() {
    for format in [H, S, D] {
        for (selector, rm) in [4, 5]
            .into_iter()
            .flat_map(|s| (0..5).map(move |rm| (s, rm)))
        {
            let word = scalar_word(0b01000, format, selector, rm);
            check_scalar(word, |random, state| {
                state.fcsr = random_fcsr(random);
                let number = match random.below(3) {
                    0 => format.special(random),
                    1 => format.sign() * random.below(2),
                    _ => format.near_integer_range(random),
                };
                state.f[11] = format.register(random, number);
            });
        }
    }
}

#[test]
fn special_numbers_convert_between_formats_inline() {
    for (to, from) in [(H, S), (H, D), (S, H), (S, D), (D, H), (D, S)] {
        let word = scalar_word(0b01000, to, from.field, DYNAMIC);
        check_scalar(word, special_operands(from));
    }
}

#[test]
fn numbers_out_of_range_convert_to_integers_inline() {
    for format in [H, S, D] {
        for integer in 0..4 {
            for rm in [0, 1, 2, 3, 4, DYNAMIC] {
                let word = scalar_word(0b11000, format, integer, rm);
                check_scalar(word, |random, state| {
                    state.fcsr = random_fcsr(random);
                    let number = if random.one_in(3) {
                        format.special(random)
                    } else {
                        format.near_integer_range(random)
                    };
                    state.f[11] = format.register(random, number);
                });
            }
        }
    }
    // fcvtmod.w.d
    let modular = scalar_word(0b11000, D, 8, 1);
    check_scalar(modular, |random, state| {
        state.fcsr = random_fcsr(random);
        state.f[11] = match random.below(3) {
            0 => D.special(random),
            1 => D.near_integer_range(random),
            _ => D.number(random.below(90) as i64 - 2, random.next()),
        } | D.sign() * random.below(2);
    });
}

/// Register group of the destination of [`op_v`].
const DESTINATION: u8 = 24;

/// Vector instruction with special numbers in every operand. The elements have
/// the size `narrow`, and some operands or results have twice that size.
fn check_vector(word: u32, narrow: Format, lmul: u64, convert: bool) {
    let wide = [S, D, D][narrow.sew as usize - 1];
    let change = |random: &mut Random, state: &mut State| {
        set_type(random, state, narrow.sew, lmul);
        state.fcsr = random_fcsr(random);
        // Some states have the same number everywhere, so that every kind of
        // number occurs without the others.
        let format = if random.one_in(3) { wide } else { narrow };
        let repeated = random.one_in(3).then(|| format.special(random));
        fill(state, format.sew, || match repeated {
            Some(number) => number,
            None if convert && random.one_in(2) => format.near_integer_range(random),
            None => format.special(random),
        });
        let scalar = narrow.special(random);
        state.f[16] = narrow.register(random, scalar);
        match random.below(3) {
            0 => state.v[0].fill(0),
            _ => state.v[0].fill_with(|| random.next() as u8),
        }
    };
    check_unless(Isa::rv64gc(), word, ROUNDS, change, |_| false);
}

fn check_vector_forms(narrow: Format, funct6: u32, funct3: u32, second: u32, convert: bool) {
    for lmul in [MF2, M1, M2] {
        if lmul == MF2 && narrow.sew == 3 {
            continue;
        }
        for unmasked in [false, true] {
            let word = op_v(funct6, funct3, unmasked, second);
            check_vector(word, narrow, lmul, convert);
        }
    }
}

#[test]
fn special_vector_elements_are_inline() {
    // Sums, products, quotients and fused operations.
    let arithmetic = [
        0b000000, 0b000010, 0b100000, 0b100100, 0b101000, 0b101001, 0b101010, 0b101011, 0b101100,
        0b101101, 0b101110, 0b101111,
    ];
    // Extrema, signs and comparisons.
    let selections = [
        0b000100, 0b000110, 0b001000, 0b001001, 0b001010, 0b011000, 0b011001, 0b011011, 0b011100,
    ];
    // Slides, reversed operands and the comparisons without a vector form.
    let scalar_only = [0b001110, 0b001111, 0b011101, 0b011111, 0b100001, 0b100111];
    let reductions = [0b000001, 0b000011, 0b000101, 0b000111];
    for format in [H, S, D] {
        for funct6 in arithmetic.into_iter().chain(selections) {
            check_vector_forms(format, funct6, OPFVV, 16, false);
            check_vector_forms(format, funct6, OPFVF, 16, false);
        }
        for funct6 in scalar_only {
            check_vector_forms(format, funct6, OPFVF, 16, false);
        }
        for funct6 in reductions {
            check_vector_forms(format, funct6, OPFVV, 16, false);
        }
        // The square root, and the estimates of 1/sqrt(x) and 1/x.
        for form in [0, 0b00100, 0b00101] {
            check_vector_forms(format, 0b010011, OPFVV, form, false);
        }
        // vfmerge.vfm, vfmv.v.f and vfmv.s.f
        let merge = op_v(0b010111, OPFVF, false, 16);
        let splat = op_v(0b010111, OPFVF, true, 16) & !(31 << 20);
        let element = op_v(0b010000, OPFVF, true, 16) & !(31 << 20);
        for word in [merge, splat, element] {
            check_vector(word, format, M2, false);
        }
    }
}

#[test]
fn special_widening_vector_elements_are_inline() {
    let widening = [
        0b110000, 0b110010, 0b110100, 0b110110, 0b111000, 0b111100, 0b111101, 0b111110, 0b111111,
    ];
    let reductions = [0b110001, 0b110011];
    // To and from the format of twice the size, the last one rounds to odd.
    let conversions = [0b01100, 0b10100];
    for format in [H, S] {
        for funct6 in widening {
            check_vector_forms(format, funct6, OPFVV, 16, false);
            check_vector_forms(format, funct6, OPFVF, 16, false);
        }
        for funct6 in reductions {
            check_vector_forms(format, funct6, OPFVV, 16, false);
        }
        for conversion in conversions {
            check_vector_forms(format, 0b010010, OPFVV, conversion, false);
        }
    }
    check_vector_forms(S, 0b010010, OPFVV, 0b10101, false);
}

/// Vector instruction without a mask and the formats of `vs2` and `vd`. Integers
/// have the size of the format.
struct Rounding {
    word: u32,
    source: Format,
    to: Format,
    converts_integers: bool,
}

/// Every vector instruction that rounds, for elements of the size `narrow`.
fn rounding_vector_words(narrow: Format) -> Vec<Rounding> {
    let wide = [S, D, D][narrow.sew as usize - 1];
    let mut result = Vec::new();
    let mut add = |funct6, funct3, second, source, to| {
        result.push(Rounding {
            word: op_v(funct6, funct3, true, second),
            source,
            to,
            converts_integers: funct6 == 0b010010 && second & 2 != 0,
        });
    };
    let arithmetic = [
        0b000000, 0b000010, 0b100000, 0b100100, 0b101000, 0b101001, 0b101010, 0b101011, 0b101100,
        0b101101, 0b101110, 0b101111,
    ];
    for funct6 in arithmetic {
        add(funct6, OPFVV, 16, narrow, narrow);
        add(funct6, OPFVF, 16, narrow, narrow);
    }
    // vfrdiv and vfrsub
    for funct6 in [0b100001, 0b100111] {
        add(funct6, OPFVF, 16, narrow, narrow);
    }
    // vfredusum, vfredosum and vfsqrt
    add(0b000001, OPFVV, 16, narrow, narrow);
    add(0b000011, OPFVV, 16, narrow, narrow);
    add(0b010011, OPFVV, 0, narrow, narrow);
    for conversion in [0b00010, 0b00011] {
        add(0b010010, OPFVV, conversion, narrow, narrow);
    }
    if narrow.sew == wide.sew {
        return result;
    }
    // Both kinds of widening sums, products and fused operations.
    let same = [
        0b110000, 0b110010, 0b111000, 0b111100, 0b111101, 0b111110, 0b111111,
    ];
    for (funct6, source) in same
        .map(|funct6| (funct6, narrow))
        .into_iter()
        .chain([(0b110100, wide), (0b110110, wide)])
    {
        add(funct6, OPFVV, 16, source, wide);
        add(funct6, OPFVF, 16, source, wide);
    }
    add(0b110001, OPFVV, 16, narrow, wide);
    add(0b110011, OPFVV, 16, narrow, wide);
    for conversion in [0b10010, 0b10011, 0b10100] {
        add(0b010010, OPFVV, conversion, wide, narrow);
    }
    result
}

/// `frm` rounds ties away from zero, so generated code computes one element
/// after the other.
#[test]
fn vector_elements_round_ties_away_inline() {
    /// Registers of `vs2`, `vs1` and `vd` in the words of [`op_v`].
    const GROUPS: [usize; 3] = [8, 16, DESTINATION as usize];
    for narrow in [H, S, D] {
        for rounding in rounding_vector_words(narrow) {
            let Rounding {
                word, source, to, ..
            } = rounding;
            let widens_sum = matches!(word >> 26, 0b110001 | 0b110011);
            let change = |random: &mut Random, state: &mut State| {
                let lmul =
                    [M1, M2, MF2][random.below(if narrow.sew == 3 { 2 } else { 3 }) as usize];
                set_type(random, state, narrow.sew, lmul);
                state.fcsr = AWAY << 5 | random.below(32) as u32;
                let scalar = ordinary_number(narrow, to, random);
                state.f[16] = narrow.boxed_or_nan(random, scalar);
                let formats = [source, if widens_sum { to } else { narrow }, to];
                for (group, format) in GROUPS.into_iter().zip(formats) {
                    for lane in state.v[group..group + 8]
                        .iter_mut()
                        .flat_map(|register| register.chunks_exact_mut(1 << format.sew))
                    {
                        let number = if rounding.converts_integers && group == GROUPS[0] {
                            random.next() >> random.below(64)
                        } else if random.one_in(8) {
                            [0, format.infinity()][random.below(2) as usize]
                        } else {
                            ordinary_number(format, to, random)
                        };
                        let number = number ^ format.sign() * random.below(2);
                        lane.copy_from_slice(&number.to_le_bytes()[..lane.len()]);
                    }
                }
                state.v[0].fill_with(|| random.next() as u8);
            };
            for word in [word, word & !(1 << 25)] {
                check_unless(Isa::rv64gc(), word, 2 * ROUNDS, change, |_| false);
            }
        }
    }
}

/// The result replaces an operand where that is legal, and the instruction can
/// begin at a later element.
#[test]
fn vector_results_replace_operands_with_ties_away() {
    const UNMASKED: u32 = 1 << 25;
    for narrow in [H, S, D] {
        for rounding in rounding_vector_words(narrow) {
            let Rounding {
                word, source, to, ..
            } = rounding;
            let is_sum = matches!(word >> 26, 0b000001 | 0b000011 | 0b110001 | 0b110011);
            let has_vector_second = word >> 12 & 7 == OPFVV && word >> 26 != 0b010010;
            let has_vector_second = has_vector_second && word >> 26 != 0b010011;
            let is_wide = to.sew > narrow.sew;
            // The registers of vd, vs2 and vs1. A narrow source can be the upper
            // half of a wide result, and a narrow result the lower half of a wide
            // source. An instruction cannot read a register as two sizes of
            // elements, and a fused operation reads vd.
            let registers: &[[u32; 3]] = if is_sum && is_wide {
                &[[8, 8, 16], [16, 8, 16]]
            } else if is_sum {
                &[[8, 8, 16], [16, 8, 16], [9, 8, 9], [8, 8, 8]]
            } else if is_wide && word >> 26 >= 0b111100 {
                &[[8, 16, 16]]
            } else if is_wide && source.sew == narrow.sew {
                &[[8, 10, 16], [8, 16, 10], [8, 10, 10]]
            } else if is_wide {
                &[[8, 8, 16], [8, 16, 10]]
            } else {
                &[[8, 8, 16], [16, 8, 16], [8, 8, 8], [24, 8, 8]]
            };
            for &[vd, vs2, vs1] in registers {
                let mut word = word & !(31 << 20 | 31 << 7) | vs2 << 20 | vd << 7;
                if has_vector_second {
                    word = word & !(31 << 15) | vs1 << 15;
                } else if vs1 != 16 && vs1 != vs2 {
                    continue;
                }
                // Generated code assumes that an instruction begins at element 0.
                let begins_later = Cell::new(false);
                let change = |random: &mut Random, state: &mut State| {
                    set_type(random, state, narrow.sew, M2);
                    state.fcsr = AWAY << 5 | random.below(32) as u32;
                    if !is_sum && random.one_in(2) {
                        state.vstart = random.below(state.vl);
                    }
                    begins_later.set(state.vstart != 0);
                    let special = 1 + random.below(16);
                    let mut number = |format: Format, random: &mut Random| {
                        if random.one_in(special) {
                            format.special(random)
                        } else {
                            ordinary_number(format, to, random)
                        }
                    };
                    let scalar = number(narrow, random);
                    state.f[16] = narrow.boxed_or_nan(random, scalar);
                    let format = if random.one_in(2) { source } else { narrow };
                    for lane in (state.v.iter_mut())
                        .flat_map(|register| register.chunks_exact_mut(1 << format.sew))
                    {
                        let bytes = number(format, random).to_le_bytes();
                        lane.copy_from_slice(&bytes[..lane.len()]);
                    }
                    state.v[0].fill_with(|| random.next() as u8);
                };
                for word in [word | UNMASKED, word & !UNMASKED] {
                    check_unless(Isa::rv64gc(), word, 1, change, |_| begins_later.get());
                }
            }
        }
    }
}

/// Numbers whose estimate is subnormal, overflows or is next to that. An
/// estimate of an arbitrary number is rarely one of these.
#[test]
fn estimates_at_the_ends_of_a_format_are_inline() {
    for format in [H, S, D] {
        let bias = format.one() >> format.significand();
        // Biased exponents of numbers whose reciprocals are at the ends of the
        // normal range.
        let first = 2 * bias - 3;
        for (form, unmasked) in [(0b00100, true), (0b00101, true), (0b00101, false)] {
            let word = op_v(0b010011, OPFVV, unmasked, form);
            let change = |random: &mut Random, state: &mut State| {
                set_type(random, state, format.sew, M2);
                state.fcsr = random_fcsr(random);
                fill(state, format.sew, || {
                    let tiny = format.least_normal() >> random.below(5);
                    let magnitude = match random.below(4) {
                        0 => (first + random.below(4)) << format.significand() | random.below(tiny),
                        1 => tiny,
                        2 => tiny + 1,
                        _ => random.below(2 * tiny),
                    };
                    let is_negative = form == 0b00101 && random.one_in(2);
                    magnitude | if is_negative { format.sign() } else { 0 }
                });
            };
            check_unless(Isa::rv64gc(), word, 2 * ROUNDS, change, |_| false);
        }
    }
}

/// Numbers that `vfncvt.rod.f.f.w` rounds to subnormal numbers of binary16 or
/// that are too large for it.
#[test]
fn special_numbers_round_to_odd_binary16_numbers_inline() {
    for unmasked in [false, true] {
        let word = op_v(0b010010, OPFVV, unmasked, 0b10101);
        let change = |random: &mut Random, state: &mut State| {
            set_type(random, state, H.sew, M2);
            state.fcsr = random_fcsr(random);
            fill(state, S.sew, || {
                if random.one_in(4) {
                    return S.special(random);
                }
                let exponents = [-26 + random.below(13) as i64, 14 + random.below(3) as i64];
                let exponent = exponents[random.below(2) as usize];
                let digits = [0, u64::MAX, random.next()][random.below(3) as usize];
                let below = [0, 1, 0x1000, 0x1fff][random.below(4) as usize];
                S.number(exponent, digits) & !0x1fff | below | S.sign() * random.below(2)
            });
        };
        check_unless(Isa::rv64gc(), word, 4 * ROUNDS, change, |_| false);
    }
}

/// How two numbers make a result next to the smallest normal number.
#[derive(Clone, Copy)]
enum Pair {
    Product,
    /// The second number divides the first one.
    Quotient,
}

impl Pair {
    /// Two numbers whose exact result is at most a few units away from the
    /// smallest normal number, on either side of it. The host reports an
    /// underflow for some of these that RISC-V does not have, or the reverse.
    fn random(self, format: Format, random: &mut Random) -> [u64; 2] {
        let mut flags = 0;
        let half_range = (format.one() >> format.significand()) as i64 / 2;
        let exponent = random.below(half_range as u64) as i64;
        let second = match self {
            Pair::Product => format.number(-exponent, random.next()),
            Pair::Quotient => format.number(exponent, random.next()),
        };
        let combine = match self {
            Pair::Product => sf_div,
            Pair::Quotient => sf_mul,
        };
        let first = combine(
            format.model(),
            format.least_normal(),
            second,
            RoundingMode::Rne,
            &mut flags,
        );
        let first = first - 1 + random.below(3);
        let sign = |random: &mut Random| format.sign() * random.below(2);
        [first | sign(random), second | sign(random)]
    }
}

/// Flags without a recorded underflow, which would make a decision about a new
/// one unnecessary, and a mode that every host has.
fn fcsr_without_underflow(random: &mut Random) -> u32 {
    random_fcsr(random) & !2
}

/// The host decides about an underflow before or after it rounds. RISC-V decides
/// after that, as if the exponent were not bounded.
#[test]
fn results_next_to_the_smallest_normal_number_are_inline() {
    for format in [H, S, D] {
        for (pair, op) in [(Pair::Product, 0b00010), (Pair::Quotient, 0b00011)] {
            let word = scalar_word(op, format, 12, DYNAMIC);
            let change = |random: &mut Random, state: &mut State| {
                state.fcsr = fcsr_without_underflow(random);
                let [first, second] = pair.random(format, random);
                state.f[11] = format.boxed(first);
                state.f[12] = format.boxed(second);
            };
            check_unless(Isa::rv64gc(), word, 8 * ROUNDS, change, |_| false);
        }
        for opcode in FUSED {
            let word = fused_word(opcode, format, DYNAMIC);
            let change = |random: &mut Random, state: &mut State| {
                state.fcsr = fcsr_without_underflow(random);
                let [first, second] = Pair::Product.random(format, random);
                state.f[11] = format.boxed(first);
                state.f[12] = format.boxed(second);
                let addend = random.below(3) | format.sign() * random.below(2);
                state.f[13] = format.boxed(addend);
            };
            check_unless(Isa::rv64gc(), word, 8 * ROUNDS, change, |_| false);
        }
    }
}

#[test]
fn conversions_to_the_smallest_normal_number_are_inline() {
    for (to, from) in [(S, D), (H, D), (H, S)] {
        let exponent = 1 - (to.one() >> to.significand()) as i64;
        let number = move |random: &mut Random| {
            // All digits that the narrow format has are set below the smallest
            // normal number, so that the rest decides.
            let digits = u64::MAX << (64 - to.significand() - 1);
            let rest = random.next() >> (to.significand() + 1);
            let below = from.number(exponent - 1, digits | rest);
            let above = from.number(exponent, rest);
            let magnitude = if random.one_in(4) { above } else { below };
            magnitude | from.sign() * random.below(2)
        };
        let scalar = scalar_word(0b01000, to, from.field, DYNAMIC);
        let change = |random: &mut Random, state: &mut State| {
            state.fcsr = fcsr_without_underflow(random);
            state.f[11] = from.boxed(number(random));
        };
        check_unless(Isa::rv64gc(), scalar, 8 * ROUNDS, change, |_| false);
        if from.sew != to.sew + 1 {
            continue;
        }
        for (conversion, unmasked) in [(0b10100, true), (0b10100, false), (0b10101, true)] {
            let word = op_v(0b010010, OPFVV, unmasked, conversion);
            let change = |random: &mut Random, state: &mut State| {
                set_type(random, state, to.sew, M2);
                state.fcsr = fcsr_without_underflow(random);
                fill(state, from.sew, || number(random));
            };
            check_unless(Isa::rv64gc(), word, 2 * ROUNDS, change, |_| false);
        }
    }
}

#[test]
fn elements_next_to_the_smallest_normal_number_are_inline() {
    // The register groups of the two factors or of the dividend and the divisor,
    // and of the number that a fused operation adds.
    let forms = [
        (Pair::Product, 0b100100, [8, 16, 24]),
        (Pair::Quotient, 0b100000, [8, 16, 24]),
        // vfmacc, vfnmsac and vfmadd
        (Pair::Product, 0b101100, [8, 16, 24]),
        (Pair::Product, 0b101111, [8, 16, 24]),
        (Pair::Product, 0b101000, [24, 16, 8]),
    ];
    for format in [H, S, D] {
        for (pair, funct6, groups) in forms {
            for (lmul, unmasked) in [(M1, true), (M2, true), (M2, false)] {
                let word = op_v(funct6, OPFVV, unmasked, 16);
                let change = |random: &mut Random, state: &mut State| {
                    set_type(random, state, format.sew, lmul);
                    state.fcsr = fcsr_without_underflow(random);
                    state.v[0].fill_with(|| random.next() as u8);
                    // Groups without a result below the normal range, and
                    // others with exact ones there.
                    let kinds = 1 + random.below(8);
                    let size = 1 << format.sew;
                    for register in 0..2 {
                        for lane in (0..state.v[0].len()).step_by(size) {
                            let numbers = element_operands(pair, format, kinds, random);
                            for (group, number) in groups.into_iter().zip(numbers) {
                                state.v[group + register][lane..lane + size]
                                    .copy_from_slice(&number.to_le_bytes()[..size]);
                            }
                        }
                    }
                };
                check_unless(Isa::rv64gc(), word, 4 * ROUNDS, change, |_| false);
            }
        }
    }
}

/// Two numbers for `pair` and one that a fused operation adds to the product, of
/// one of the first `kinds` kinds.
fn element_operands(pair: Pair, format: Format, kinds: u64, random: &mut Random) -> [u64; 3] {
    let least = format.least_normal();
    let half = match pair {
        Pair::Product => format.number(-1, 0),
        Pair::Quotient => format.number(1, 0),
    };
    match (random.below(kinds), pair) {
        (3, _) => [format.one(), format.one(), 0],
        // Exact results in and below the normal range.
        (4, _) => [least, half, 0],
        (5, _) => [least, format.one(), 0],
        // The largest number cannot be doubled.
        (6, Pair::Product) => [format.infinity() - 1, 0, least],
        // An inexact result below the normal range.
        (7, _) => [least + 1, half, 0],
        _ => {
            let [first, second] = pair.random(format, random);
            [first, second, 0]
        }
    }
}

#[test]
fn special_vector_elements_convert_to_integers_inline() {
    // Signed and unsigned, in the mode of `fcsr` and towards zero.
    for form in [0b00000, 0b00001, 0b00110, 0b00111] {
        for format in [H, S, D] {
            check_vector_forms(format, 0b010010, OPFVV, form, true);
        }
        for format in [H, S] {
            // To integers of twice and of half the size of an element.
            check_vector_forms(format, 0b010010, OPFVV, 0b01000 | form, true);
            check_vector_forms(format, 0b010010, OPFVV, 0b10000 | form, true);
        }
    }
}
