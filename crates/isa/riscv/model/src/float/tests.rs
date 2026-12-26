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
