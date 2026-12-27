//! Conversions to integers, and arithmetic next to the limits of a format
//! compared with the definitions of IEEE 754.

use super::*;

fn ftoi8(value: f32, signed: bool, mode: RoundingMode) -> (u64, u32) {
    let mut flags = 0;
    let result = ftoi(value, signed, 8, mode, &mut flags);
    (result, flags)
}

#[test]
fn ftoi8_rounding_saturation_and_flags_are_exact() {
    assert_eq!(ftoi8(1.5, false, RoundingMode::Rne), (2, fflags::NX));
    assert_eq!(ftoi8(2.5, false, RoundingMode::Rne), (2, fflags::NX));
    assert_eq!(
        ftoi8(-1.5, true, RoundingMode::Rne),
        ((-2i8) as u64, fflags::NX)
    );
    assert_eq!(ftoi8(1.9, false, RoundingMode::Rtz), (1, fflags::NX));
    assert_eq!(
        ftoi8(-1.1, true, RoundingMode::Rdn),
        ((-2i8) as u64, fflags::NX)
    );
    assert_eq!(ftoi8(1.1, false, RoundingMode::Rup), (2, fflags::NX));

    assert_eq!(ftoi8(-128.0, true, RoundingMode::Rne), (i8::MIN as u64, 0));
    assert_eq!(ftoi8(127.0, true, RoundingMode::Rne), (i8::MAX as u64, 0));
    assert_eq!(
        ftoi8(-129.0, true, RoundingMode::Rne),
        (i8::MIN as u64, fflags::NV)
    );
    assert_eq!(
        ftoi8(128.0, true, RoundingMode::Rne),
        (i8::MAX as u64, fflags::NV)
    );
    assert_eq!(ftoi8(255.0, false, RoundingMode::Rne), (u8::MAX as u64, 0));
    assert_eq!(
        ftoi8(256.0, false, RoundingMode::Rne),
        (u8::MAX as u64, fflags::NV)
    );
    assert_eq!(ftoi8(-1.0, false, RoundingMode::Rne), (0, fflags::NV));

    assert_eq!(
        ftoi8(f32::NAN, true, RoundingMode::Rne),
        (i8::MAX as u64, fflags::NV)
    );
    assert_eq!(
        ftoi8(f32::NAN, false, RoundingMode::Rne),
        (u8::MAX as u64, fflags::NV)
    );
    assert_eq!(
        ftoi8(f32::INFINITY, true, RoundingMode::Rne),
        (i8::MAX as u64, fflags::NV)
    );
    assert_eq!(
        ftoi8(f32::NEG_INFINITY, true, RoundingMode::Rne),
        (i8::MIN as u64, fflags::NV)
    );
}

#[test]
fn bits_u64_copy_respects_bits_width() {
    // `Sf` is sealed, so `Bits` is always u32 (f32) or u64 (f64). The
    // byte-copy helpers must move exactly the `Bits` size and never spill
    // past it; a u32 `Bits` must not absorb the high 32 bits of a u64.
    let x32: u32 = 0x1234_5678;
    assert_eq!(bits_to_u64::<f32>(x32), x32 as u64);
    assert_eq!(u64_to_bits::<f32>(x32 as u64), x32);
    // High word must be dropped, not written past the 4-byte destination.
    assert_eq!(u64_to_bits::<f32>(0xFFFF_FFFF_1234_5678), 0x1234_5678u32);

    let x64: u64 = 0x0123_4567_89AB_CDEF;
    assert_eq!(bits_to_u64::<f64>(x64), x64);
    assert_eq!(u64_to_bits::<f64>(x64), x64);
}

const MODES: [RoundingMode; 5] = [
    RoundingMode::Rne,
    RoundingMode::Rtz,
    RoundingMode::Rdn,
    RoundingMode::Rup,
    RoundingMode::Rmm,
];

/// A binary interchange format with the parameters that IEEE 754 names.
struct Format {
    fmt: Fmt,
    precision: u32,
    emax: i32,
}

const FORMATS: [Format; 3] = [
    Format {
        fmt: F16,
        precision: 11,
        emax: 15,
    },
    Format {
        fmt: F32,
        precision: 24,
        emax: 127,
    },
    Format {
        fmt: F64,
        precision: 53,
        emax: 1023,
    },
];

fn length(value: u128) -> u32 {
    128 - value.leading_zeros()
}

/// `value` rounded to a multiple of `1 << position`.
fn rounded(value: u128, position: u32, negative: bool, mode: RoundingMode) -> u128 {
    let quantum = 1u128 << position;
    let rest = value % quantum;
    let below = value - rest;
    let is_odd = below >> position & 1 != 0;
    let away_from_zero = match mode {
        RoundingMode::Rne => 2 * rest > quantum || 2 * rest == quantum && is_odd,
        RoundingMode::Rmm => rest != 0 && 2 * rest >= quantum,
        RoundingMode::Rdn => rest != 0 && negative,
        RoundingMode::Rup => rest != 0 && !negative,
        RoundingMode::Rtz | RoundingMode::Dyn => false,
    };
    below + if away_from_zero { quantum } else { 0 }
}

impl Format {
    fn emin(&self) -> i32 {
        1 - self.emax
    }

    /// Encode `significand * 2^exponent`, which the format represents.
    fn encode(&self, significand: u128, exponent: i32, negative: bool) -> u64 {
        let fraction_bits = self.precision - 1;
        let width = if self.precision == 11 {
            16
        } else if self.precision == 24 {
            32
        } else {
            64
        };
        let sign = u64::from(negative) << (width - 1);
        if significand == 0 {
            return sign;
        }
        let leading = length(significand) as i32 - 1 + exponent;
        // Exponent of the last bit of the encoded fraction.
        let last = leading.max(self.emin()) - fraction_bits as i32;
        let fraction = if last > exponent {
            let excess = last - exponent;
            assert_eq!(significand % (1 << excess), 0);
            significand >> excess
        } else {
            significand << (exponent - last)
        } as u64;
        let field = if leading < self.emin() {
            0
        } else {
            (leading + self.emax) as u64
        };
        sign | field << fraction_bits | fraction & ((1 << fraction_bits) - 1)
    }

    /// The result and the flags of an operation with the exact magnitude
    /// `value * 2^exponent` (sections 7.4 and 7.5, tininess after rounding).
    fn by_definition(
        &self,
        value: u128,
        exponent: i32,
        negative: bool,
        mode: RoundingMode,
    ) -> (u64, u32) {
        let position = length(value).saturating_sub(self.precision);
        let unbounded = rounded(value, position, negative, mode);
        let leading = length(unbounded) as i32 - 1 + exponent;
        if leading > self.emax {
            let is_infinite = match mode {
                RoundingMode::Rne | RoundingMode::Rmm => true,
                RoundingMode::Rdn => negative,
                RoundingMode::Rup => !negative,
                RoundingMode::Rtz | RoundingMode::Dyn => false,
            };
            let largest = self.encode(
                (1 << self.precision) - 1,
                self.emax + 1 - self.precision as i32,
                negative,
            );
            // Infinity follows the largest number.
            let result = largest + u64::from(is_infinite);
            return (result, fflags::OF | fflags::NX);
        }
        let least = self.emin() + 1 - self.precision as i32;
        let position = position.max((least - exponent).max(0) as u32);
        let delivered = rounded(value, position, negative, mode);
        let flags = if delivered == value {
            0
        } else if leading < self.emin() {
            fflags::UF | fflags::NX
        } else {
            fflags::NX
        };
        (self.encode(delivered, exponent, negative), flags)
    }
}

/// Counts the results at a limit of the format by whether they raised the flag
/// of that limit, so that a test shows it covers both sides.
#[derive(Default)]
struct Sides([u32; 2]);

impl Sides {
    fn count(&mut self, flags: u32, flag: u32) {
        if flags & fflags::NX != 0 {
            self.0[usize::from(flags & flag != 0)] += 1;
        }
    }

    fn check(&self) {
        assert!(self.0.iter().all(|&count| count > 20), "{:?}", self.0);
    }
}

fn check(what: &str, expected: (u64, u32), actual: impl Fn(&mut u32) -> u64) {
    let mut flags = 0;
    let result = actual(&mut flags);
    assert_eq!(
        (result, flags),
        expected,
        "{what}: {result:#x} with flags {flags:#x}, not {:#x} with {:#x}",
        expected.0,
        expected.1
    );
}

#[test]
fn products_and_quotients_next_to_the_limits_follow_ieee_754() {
    let mut underflows = Sides::default();
    let mut overflows = Sides::default();
    for format in &FORMATS {
        let (fmt, precision) = (format.fmt, format.precision as i32);
        let half = 1u128 << (precision - 1);
        for (limit, flag) in [(format.emin(), fflags::UF), (format.emax + 1, fflags::OF)] {
            for case in 0..16 * 8 * 2 * 5usize {
                let (i, j) = ((case % 16) as u128, (case / 16 % 8) as u128);
                let negative = case / 128 % 2 != 0;
                let mode = MODES[case / 256];
                // The product of the significands is near 2^(2p - 1).
                let (first, second) = (2 * half - i, half + j);
                let exponent = limit - 2 * precision + 1;
                let exponents = (exponent.div_euclid(2), exponent - exponent.div_euclid(2));
                let x = format.encode(first, exponents.0, negative);
                let y = format.encode(second, exponents.1, false);
                let what = format!("{x:#x} * {y:#x} {mode:?}");
                let expected = format.by_definition(first * second, exponent, negative, mode);
                check(&what, expected, |flags| sf_mul(fmt, x, y, mode, flags));
                let zero = format.encode(0, 0, negative);
                check(&what, expected, |flags| {
                    sf_fma(fmt, x, y, zero, mode, flags)
                });
                if flag == fflags::UF {
                    underflows.count(expected.1, flag);
                } else {
                    overflows.count(expected.1, flag);
                }

                // The quotient of the significands is near 1. The last bit of
                // its magnitude stands for the remainder.
                const SCALE: i32 = 64;
                let (dividend, divisor) = (2 * half - 1 - i, 2 * half - 1 - j);
                let scaled = dividend << SCALE;
                let quotient = 2 * (scaled / divisor) + u128::from(scaled % divisor != 0);
                let x = format.encode(dividend, limit / 2 + 1 - precision, negative);
                let y = format.encode(divisor, limit / 2 - limit + 1 - precision, false);
                let what = format!("{x:#x} / {y:#x} {mode:?}");
                let expected = format.by_definition(quotient, limit - SCALE - 1, negative, mode);
                check(&what, expected, |flags| sf_div(fmt, x, y, mode, flags));
            }
        }
    }
    underflows.check();
    overflows.check();
}

#[test]
fn sums_next_to_the_largest_number_follow_ieee_754() {
    let mut overflows = Sides::default();
    for format in &FORMATS {
        let (fmt, precision) = (format.fmt, format.precision as i32);
        let one = format.encode(1, 0, false);
        // The eighth part of the distance between the largest numbers.
        let exponent = format.emax + 1 - precision - 3;
        for case in 0..4 * 20 * 2 * 5usize {
            let (below, eighths) = ((case % 4) as u128, (case / 4 % 20) as u128);
            let negative = case / 80 % 2 != 0;
            let mode = MODES[case / 160];
            let first = (1u128 << precision) - 1 - below;
            let x = format.encode(first, exponent + 3, negative);
            let y = format.encode(eighths, exponent, negative);
            let minus_y = format.encode(eighths, exponent, !negative);
            let expected = format.by_definition(8 * first + eighths, exponent, negative, mode);
            overflows.count(expected.1, fflags::OF);
            let what = format!("{x:#x} + {y:#x} {mode:?}");
            check(&what, expected, |flags| sf_add(fmt, x, y, mode, flags));
            check(&what, expected, |flags| {
                sf_sub(fmt, x, minus_y, mode, flags)
            });
            check(&what, expected, |flags| sf_fma(fmt, x, one, y, mode, flags));
            match precision {
                24 => {
                    let [x, y, minus_y] = [x, y, minus_y].map(|bits| f32::from_bits(bits as u32));
                    for (a, b) in [(x, y), (y, x)] {
                        check(&what, expected, |flags| {
                            add(a, b, mode, flags).to_bits().into()
                        });
                    }
                    check(&what, expected, |flags| {
                        sub(x, minus_y, mode, flags).to_bits().into()
                    });
                }
                53 => {
                    let [x, y, minus_y] = [x, y, minus_y].map(f64::from_bits);
                    for (a, b) in [(x, y), (y, x)] {
                        check(&what, expected, |flags| add(a, b, mode, flags).to_bits());
                    }
                    check(&what, expected, |flags| {
                        sub(x, minus_y, mode, flags).to_bits()
                    });
                }
                _ => {}
            }
        }
    }
    overflows.check();
}

/// The largest numbers less others of a slightly smaller exponent. The rounded
/// difference and the smaller number can add up to more than the largest number.
#[test]
fn differences_from_the_largest_number_follow_ieee_754() {
    for format in &FORMATS {
        let (fmt, precision) = (format.fmt, format.precision as i32);
        let half = 1u128 << (precision - 1);
        for case in 0..4 * 3 * 24 * 2 * 5usize {
            let (below, places) = ((case % 4) as u128, case / 4 % 3 + 1);
            let step = (case / 12 % 24) as u128;
            let significand = [half, half + half / 2, 2 * half - 8][(step / 8) as usize] + step % 8;
            let negative = case / 288 % 2 != 0;
            let mode = MODES[case / 576];
            let first = 2 * half - 1 - below;
            let exponent = format.emax + 1 - precision - places as i32;
            let x = format.encode(first, exponent + places as i32, negative);
            let y = format.encode(significand, exponent, !negative);
            let difference = (first << places) - significand;
            let expected = format.by_definition(difference, exponent, negative, mode);
            let what = format!("{x:#x} + {y:#x} {mode:?}");
            check(&what, expected, |flags| sf_add(fmt, x, y, mode, flags));
            format.check_host_sum(&what, expected, [x, y], mode);
        }
    }
}

struct Random(u64);

impl Random {
    fn below(&mut self, bound: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) % bound
    }

    fn range(&mut self, low: i32, high: i32) -> i32 {
        low + self.below((high - low + 1) as u64) as i32
    }
}

/// `significand * 2^exponent`
#[derive(Clone, Copy)]
struct Number {
    significand: u128,
    exponent: i32,
    negative: bool,
}

impl Number {
    /// `self + other`, or `None` for 0 and if 128 bits are too few.
    fn plus(self, other: Self) -> Option<Self> {
        let exponent = self.exponent.min(other.exponent);
        let [first, second] = [self, other].map(|number| {
            let distance = (number.exponent - exponent) as u32;
            let is_small = length(number.significand) + distance < 127;
            is_small.then(|| {
                let magnitude = (number.significand << distance) as i128;
                if number.negative {
                    -magnitude
                } else {
                    magnitude
                }
            })
        });
        let sum = first? + second?;
        (sum != 0).then(|| Self {
            significand: sum.unsigned_abs(),
            exponent,
            negative: sum < 0,
        })
    }

    fn times(self, other: Self) -> Self {
        Self {
            significand: self.significand * other.significand,
            exponent: self.exponent + other.exponent,
            negative: self.negative != other.negative,
        }
    }

    /// The quotient, whose last bit stands for the remainder.
    fn over(self, other: Self) -> Self {
        let places = 117 - length(self.significand);
        let dividend = self.significand << places;
        let has_rest = dividend % other.significand != 0;
        Self {
            significand: 2 * (dividend / other.significand) + u128::from(has_rest),
            exponent: self.exponent - places as i32 - other.exponent - 1,
            negative: self.negative != other.negative,
        }
    }

    /// The square root of the magnitude, whose last bit stands for the rest.
    fn root(self) -> Self {
        let mut places = 126 - length(self.significand) as i32;
        places -= (self.exponent - places).rem_euclid(2);
        let radicand = self.significand << places;
        let root = radicand.isqrt();
        Self {
            significand: 2 * root + u128::from(root * root != radicand),
            exponent: (self.exponent - places) / 2 - 1,
            negative: false,
        }
    }
}

impl Format {
    /// Exponent of the smallest number.
    fn least(&self) -> i32 {
        self.emin() + 1 - self.precision as i32
    }

    /// A number from `2^leading` to `2^(leading + 1)`, often with a short
    /// significand or one of ones, or the nearest one if there is none.
    fn number(&self, random: &mut Random, leading: i32) -> Number {
        let leading = leading.clamp(self.least(), self.emax);
        let available = (leading - self.least() + 1).min(self.precision as i32);
        let places = random.range(0, available - 1);
        let top = 1u128 << places;
        let below_top = match random.below(4) {
            0 => top - 1,
            1 => 1,
            _ => u128::from(random.below(u64::MAX)),
        };
        Number {
            significand: top | below_top & (top - 1),
            exponent: leading - places,
            negative: random.below(2) != 0,
        }
    }

    fn bits(&self, number: Number) -> u64 {
        self.encode(number.significand, number.exponent, number.negative)
    }

    fn deliver(&self, exact: Number, mode: RoundingMode) -> (u64, u32) {
        self.by_definition(exact.significand, exact.exponent, exact.negative, mode)
    }

    /// Check [`add`] for both orders of the operands in a format of the host.
    fn check_host_sum(
        &self,
        what: &str,
        expected: (u64, u32),
        [x, y]: [u64; 2],
        mode: RoundingMode,
    ) {
        for operands in [[x, y], [y, x]] {
            match self.precision {
                24 => check(what, expected, |flags| {
                    let [a, b] = operands.map(|bits| f32::from_bits(bits as u32));
                    add(a, b, mode, flags).to_bits().into()
                }),
                53 => check(what, expected, |flags| {
                    let [a, b] = operands.map(f64::from_bits);
                    add(a, b, mode, flags).to_bits()
                }),
                _ => {}
            }
        }
    }
}

/// The exact results fit into 128 bits. A third of them each are near the
/// smallest numbers, near 1 and near the largest ones.
#[test]
fn random_operations_follow_ieee_754_in_every_mode() {
    let mut random = Random(0x5eed_0f10);
    for format in &FORMATS {
        let (fmt, precision) = (format.fmt, format.precision as i32);
        // Results by flags, so that the test shows what it covers.
        let mut results = [0u32; 32];
        let mut fused = 0;
        for case in 0..60_000usize {
            let mode = MODES[case % MODES.len()];
            let target = match random.below(3) {
                0 => random.range(format.least() - 1, format.emin() + 2),
                1 => random.range(-4, 4),
                _ => random.range(format.emax - 2, format.emax + 1),
            };
            let half = target.div_euclid(2) + random.range(-3, 3);
            let distance = random.range(-precision - 3, precision + 3);

            let x = format.number(&mut random, target);
            let y = format.number(&mut random, target + distance);
            if let Some(sum) = x.plus(y) {
                let expected = format.deliver(sum, mode);
                let [x, y] = [x, y].map(|number| format.bits(number));
                let what = format!("{x:#x} + {y:#x} {mode:?}");
                check(&what, expected, |flags| sf_add(fmt, x, y, mode, flags));
                format.check_host_sum(&what, expected, [x, y], mode);
            }

            let x = format.number(&mut random, half);
            let y = format.number(&mut random, target - half);
            let product = x.times(y);
            let expected = format.deliver(product, mode);
            results[expected.1 as usize] += 1;
            let [a, b] = [x, y].map(|number| format.bits(number));
            let what = format!("{a:#x} * {b:#x} {mode:?}");
            check(&what, expected, |flags| sf_mul(fmt, a, b, mode, flags));

            let z = format.number(&mut random, target + distance);
            if let Some(sum) = product.plus(z) {
                let expected = format.deliver(sum, mode);
                let c = format.bits(z);
                let what = format!("{a:#x} * {b:#x} + {c:#x} {mode:?}");
                check(&what, expected, |flags| sf_fma(fmt, a, b, c, mode, flags));
                fused += 1;
            }

            let y = format.number(&mut random, half - target);
            let expected = format.deliver(x.over(y), mode);
            let b = format.bits(y);
            let what = format!("{a:#x} / {b:#x} {mode:?}");
            check(&what, expected, |flags| sf_div(fmt, a, b, mode, flags));

            let square = format.number(&mut random, target);
            let square = Number {
                negative: false,
                ..square
            };
            let expected = format.deliver(square.root(), mode);
            let a = format.bits(square);
            let what = format!("sqrt {a:#x} {mode:?}");
            check(&what, expected, |flags| sf_sqrt(fmt, a, mode, flags));
        }
        for flags in [
            0,
            fflags::NX,
            fflags::NX | fflags::UF,
            fflags::NX | fflags::OF,
        ] {
            assert!(results[flags as usize] > 500, "{results:?}");
        }
        assert!(fused > 20_000, "{fused}");
    }
}

#[test]
fn narrowed_numbers_next_to_the_limits_follow_ieee_754() {
    let mut underflows = Sides::default();
    let mut overflows = Sides::default();
    for (narrow, wide) in [(0, 1), (0, 2), (1, 2)] {
        let (format, source) = (&FORMATS[narrow], &FORMATS[wide]);
        let precision = format.precision as i32;
        for case in 0..40 * 2 * 5usize {
            let eighths = (case % 40) as u128;
            let negative = case / 40 % 2 != 0;
            let mode = MODES[case / 80];
            for (value, exponent, flag) in [
                // From the smallest normal number down, in eighths of the
                // distance between subnormal numbers.
                (
                    (8u128 << (precision - 1)) - eighths,
                    format.emin() + 1 - precision - 3,
                    fflags::UF,
                ),
                // From the second largest number up.
                (
                    8 * ((1u128 << precision) - 2) + eighths,
                    format.emax + 1 - precision - 3,
                    fflags::OF,
                ),
            ] {
                let x = source.encode(value, exponent, negative);
                let expected = format.by_definition(value, exponent, negative, mode);
                let what = format!("{x:#x} to {precision} bits {mode:?}");
                check(&what, expected, |flags| {
                    fcvt_round(source.fmt, format.fmt, x, mode, flags)
                });
                if (narrow, wide) == (1, 2) {
                    check(&what, expected, |flags| {
                        f64_to_f32(f64::from_bits(x), mode, flags).into()
                    });
                }
                if flag == fflags::UF {
                    underflows.count(expected.1, flag);
                } else {
                    overflows.count(expected.1, flag);
                }
            }
        }
    }
    underflows.check();
    overflows.check();
}
