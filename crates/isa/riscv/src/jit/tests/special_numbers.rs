//! Floating-point operands and results that compiled programs rarely produce:
//! NaNs, infinities, zeros, numbers at the ends of a format, registers that are
//! not NaN-boxed and numbers out of the range of an integer. Generated code has
//! to compute them with the flags of direct execution and without a call.
//!
//! One result needs the runtime: the smallest normal number. Tininess is
//! detected after rounding, and the hosts do not tell whether rounding to the
//! precision of the format was enough to raise the exact result to it.

use rax_model_riscv::Isa;

use super::inline::{M1, M2, MF2, OPFVF, OPFVV, check_unless, fill, op_v, set_type};
use super::walker::{Random, State};
use crate::cpu::RiscVCpu;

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

    /// A NaN-boxed number, or in one of eight cases other contents.
    fn register(self, random: &mut Random, number: u64) -> u64 {
        if random.one_in(8) {
            return random.next();
        }
        match self.bits() {
            64 => number,
            bits => u64::MAX << bits | number,
        }
    }

    fn is_least_normal(self, value: u64) -> bool {
        let mask = self.sign() - 1;
        value & mask == self.least_normal()
    }
}

/// Flags and one of the four modes that a host has too.
fn random_fcsr(random: &mut Random) -> u32 {
    (random.below(4) << 5 | random.below(32)) as u32
}

/// Rounds of random states for each word.
const ROUNDS: usize = 6;

fn check_scalar(word: u32, result: Format, mut change: impl FnMut(&mut Random, &mut State)) {
    let exempt = |cpu: &RiscVCpu| result.is_least_normal(cpu.f(10));
    check_unless(Isa::rv64gc(), word, ROUNDS, &mut change, exempt);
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
            check_scalar(word, format, special_operands(format));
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
                check_scalar(word, format, special_operands(format));
            }
        }
    }
}

/// Instruction that names a rounding mode, with the formats of its result and
/// its operands.
struct NamedMode {
    word: u32,
    to: Format,
    from: Format,
    /// The operand of a square root is positive.
    is_root: bool,
    /// Generated code has a form for ordinary numbers.
    is_inline: bool,
}

/// Every instruction that rounds to a format, in the rounding modes other than
/// the default one.
fn named_modes() -> Vec<NamedMode> {
    /// To nearest, ties away from zero.
    const AWAY: u32 = 4;
    let mut result = Vec::new();
    for rm in 1..=AWAY {
        let mut add = |word, to, from, is_root, is_inline| {
            result.push(NamedMode {
                word,
                to,
                from,
                is_root,
                is_inline,
            });
        };
        for format in [H, S, D] {
            for op in 0..4 {
                let word = scalar_word(op, format, 12, rm);
                add(word, format, format, false, true);
            }
            let root = scalar_word(0b01011, format, 0, rm);
            add(root, format, format, true, true);
            for opcode in FUSED {
                let word = fused_word(opcode, format, rm);
                add(word, format, format, false, format.sew < 3 && rm != AWAY);
            }
        }
        for (to, from) in [(S, D), (H, D), (H, S)] {
            let word = scalar_word(0b01000, to, from.field, rm);
            add(word, to, from, false, true);
        }
    }
    result
}

/// The operands produce exact results, zeros, results in the middle of two
/// numbers, powers of two and others. `frm` selects the default mode.
#[test]
fn ordinary_numbers_round_in_a_named_mode_inline() {
    /// Rounds of random states for each word.
    const MORE_ROUNDS: usize = 40;
    let operand = |from: Format, to: Format, random: &mut Random| {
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
    };
    for instruction in named_modes() {
        let NamedMode { to, from, .. } = instruction;
        let change = |random: &mut Random, state: &mut State| {
            state.fcsr = random.below(32) as u32;
            for register in 11..14 {
                let mut number = operand(from, to, random);
                if instruction.is_root {
                    number &= !from.sign();
                } else if register == 12 && random.one_in(8) {
                    // The sum or the difference is 0.
                    number = state.f[11] ^ from.sign() * random.below(2);
                }
                state.f[register] = match from.bits() {
                    64 => number,
                    bits => u64::MAX << bits | number,
                };
            }
        };
        // Results that are not computed in binary64 have to be in the middle of
        // the normal range.
        let may_call = |cpu: &RiscVCpu| {
            let exponent = (cpu.f(10) & (to.sign() - 1)) >> to.significand();
            let most = to.infinity() >> to.significand();
            !instruction.is_inline || to.sew < 3 && !(1..most - 1).contains(&exponent)
        };
        check_unless(
            Isa::rv64gc(),
            instruction.word,
            MORE_ROUNDS,
            change,
            may_call,
        );
    }
}

/// Operands for which an error or a result can leave the normal range.
/// Generated code may leave these to the runtime.
#[test]
fn special_numbers_round_in_a_named_mode() {
    for NamedMode { word, from, .. } in named_modes() {
        let change = |random: &mut Random, state: &mut State| {
            state.fcsr = random_fcsr(random);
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
        check_unless(Isa::rv64gc(), word, 4 * ROUNDS, change, |_| true);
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
                    state.f[register] = match format.bits() {
                        64 => number,
                        bits => u64::MAX << bits | number,
                    };
                }
            };
            let word = fused_word(opcode, format, rm);
            check_unless(Isa::rv64gc(), word, ROUNDS, change, |_| true);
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
            check_scalar(word, format, |random, state| {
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
        check_scalar(word, to, special_operands(from));
    }
}

#[test]
fn numbers_out_of_range_convert_to_integers_inline() {
    for format in [H, S, D] {
        for integer in 0..4 {
            for rm in [0, 1, 2, 3, 4, DYNAMIC] {
                let word = scalar_word(0b11000, format, integer, rm);
                check_scalar(word, D, |random, state| {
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
    check_scalar(modular, D, |random, state| {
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
    let exempt = |cpu: &RiscVCpu| {
        (DESTINATION..DESTINATION + 8).any(|register| {
            let bytes = cpu.vreg(register);
            [narrow, wide].into_iter().any(|format| {
                bytes.chunks_exact(1 << format.sew).any(|lane| {
                    let mut value = [0; 8];
                    value[..lane.len()].copy_from_slice(lane);
                    format.is_least_normal(u64::from_le_bytes(value))
                })
            })
        })
    };
    let mut change = |random: &mut Random, state: &mut State| {
        set_type(random, state, narrow.sew, lmul);
        state.fcsr = random_fcsr(random);
        // Some states have the same number everywhere, so that every kind of
        // number occurs without the others.
        let format = if random.one_in(3) { wide } else { narrow };
        let repeated = random.one_in(3).then(|| format.special(random));
        // The smallest normal number needs no operand that contains it.
        fill(state, format.sew, || {
            let number = match repeated {
                Some(number) => number,
                None if convert && random.one_in(2) => format.near_integer_range(random),
                None => format.special(random),
            };
            if format.is_least_normal(number) {
                number + 1
            } else {
                number
            }
        });
        let scalar = narrow.special(random);
        state.f[16] = narrow.register(random, scalar);
        match random.below(3) {
            0 => state.v[0].fill(0),
            _ => state.v[0].fill_with(|| random.next() as u8),
        }
    };
    check_unless(Isa::rv64gc(), word, ROUNDS, &mut change, exempt);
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
/// that are too large for it. Generated code may leave these to the runtime.
#[test]
fn special_numbers_round_to_odd_binary16_numbers() {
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
        check_unless(Isa::rv64gc(), word, 4 * ROUNDS, change, |_| true);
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
