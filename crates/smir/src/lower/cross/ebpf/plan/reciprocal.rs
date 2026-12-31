//! Divisions by constants as multiplications.
//!
//! Let `m = floor(2^k / d) + 1` for a divisor `d`, so that `m * d = 2^k + e`
//! with `0 < e <= d`. Then `n * m / 2^k = n / d + n * e / (d * 2^k)`. For a
//! dividend `0 <= n < 2^b` and `e <= 2^(k - b)`, the last term is less than
//! `1 / d`, so both sides have the same integer part.
//!
//! For `-2^b <= n < 0`, the last term is at least `-1 / d` and less than zero.
//! Rounding down then gives one less than the quotient, which is rounded
//! towards zero.

use super::{Value, Width};

/// How the quotient of a dividend `n` comes out of a product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lower::cross::ebpf) enum Reciprocal {
    /// `n * multiplier >> shift` for a zero-extended `n` of 32 bits. The
    /// product has at most 64 bits.
    Low { multiplier: u32, shift: u32 },
    /// The upper half of `(n >> before) * multiplier`, shifted by `after`.
    High {
        before: u32,
        multiplier: u64,
        after: u32,
    },
    /// The multiplier has another bit above the 64 stored ones. With `h` as
    /// the upper half of `n * multiplier`, the quotient is
    /// `h + n >> after + 1`. The sum has up to 65 bits; half of it is
    /// `(n - h >> 1) + h`.
    Wide { multiplier: u64, after: u32 },
    /// `n * multiplier >> shift` for a sign-extended `n` of 32 bits, plus one
    /// if that is negative.
    SignedLow { multiplier: u32, shift: u32 },
    /// The upper half of `n * multiplier`, shifted by `after`, plus one if
    /// that is negative. The multiplier has no sign: a signed product of
    /// 64-bit operands lacks `n << 64` if its highest bit is set.
    SignedHigh { multiplier: u64, after: u32 },
}

/// A division by a constant without a shorter operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lower::cross::ebpf) struct ConstantDivision {
    /// For the quotient by `magnitude`.
    pub reciprocal: Reciprocal,
    /// The divisor without its sign. The remainder does not depend on that.
    pub magnitude: u64,
    /// Whether the quotient by the divisor has the opposite sign.
    pub is_negative: bool,
}

impl ConstantDivision {
    /// The division by `divisor`, unless that is no constant, a power of two
    /// without a sign, or a special case: zero, and one with either sign.
    pub fn new(signed: bool, divisor: Value, width: Width) -> Option<Self> {
        let Value::Constant(divisor) = divisor else {
            return None;
        };
        let divisor = width.truncate(divisor);
        let is_negative = signed && divisor >> (width.bits() - 1) != 0;
        let magnitude = if is_negative {
            width.truncate(divisor.wrapping_neg())
        } else {
            divisor
        };
        if magnitude < 2 || (!signed && magnitude.is_power_of_two()) {
            return None;
        }
        let reciprocal = match (signed, width) {
            (false, Width::W32) => Reciprocal::of_word(magnitude),
            (false, Width::W64) => Reciprocal::of_doubleword(magnitude),
            (true, _) => Reciprocal::of_signed(magnitude, width),
        };
        Some(Self {
            reciprocal,
            magnitude,
            is_negative,
        })
    }
}

/// `m` for `k = exponent`, which is less than 128, or 128 for a divisor that
/// is not a power of two.
fn multiplier(divisor: u64, exponent: u32) -> u128 {
    // One less than 2^128 has the same quotient.
    let power = 1u128.checked_shl(exponent).unwrap_or(u128::MAX);
    power / u128::from(divisor) + 1
}

/// Whether `multiplier` is exact for dividends of `bits` bits.
fn is_exact(divisor: u64, multiplier: u128, exponent: u32, bits: u32) -> bool {
    let excess = multiplier * u128::from(divisor) - (1 << exponent);
    excess <= 1 << (exponent - bits)
}

impl Reciprocal {
    fn of_word(divisor: u64) -> Self {
        for shift in 32..64 {
            let multiplier = multiplier(divisor, shift);
            let Ok(short) = u32::try_from(multiplier) else {
                break;
            };
            if is_exact(divisor, multiplier, shift, 32) {
                return Self::Low {
                    multiplier: short,
                    shift,
                };
            }
        }
        // `e` is less than 2^32.
        Self::High {
            before: 0,
            multiplier: multiplier(divisor, 64) as u64,
            after: 0,
        }
    }

    fn of_doubleword(divisor: u64) -> Self {
        // A multiplier of 64 bits for dividends of `bits` bits, and the shift
        // of the upper half.
        let short = |divisor: u64, bits: u32| {
            (0..64).find_map(|after| {
                let multiplier = multiplier(divisor, 64 + after);
                let short = u64::try_from(multiplier).ok()?;
                is_exact(divisor, multiplier, 64 + after, bits).then_some((short, after))
            })
        };
        // An even divisor leaves the dividend shorter.
        for before in [0, divisor.trailing_zeros()] {
            if let Some((multiplier, after)) = short(divisor >> before, 64 - before) {
                return Self::High {
                    before,
                    multiplier,
                    after,
                };
            }
        }
        let bits = 64 - divisor.leading_zeros();
        Self::Wide {
            // Without the highest one of the 65 bits.
            multiplier: multiplier(divisor, 64 + bits) as u64,
            after: bits - 1,
        }
    }

    /// The magnitude of a dividend has one bit less, or is the power of two
    /// above. `k` is less than `2 * bits` when `m` becomes exact, and `m` still
    /// fits.
    fn of_signed(divisor: u64, width: Width) -> Self {
        let bits = width.bits();
        let mut exponent = bits;
        while !is_exact(divisor, multiplier(divisor, exponent), exponent, bits - 1) {
            exponent += 1;
        }
        let multiplier = multiplier(divisor, exponent);
        match width {
            Width::W32 => Self::SignedLow {
                multiplier: multiplier as u32,
                shift: exponent,
            },
            Width::W64 => Self::SignedHigh {
                multiplier: multiplier as u64,
                after: exponent - 64,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn upper_half(a: u64, b: u64) -> u64 {
        ((u128::from(a) * u128::from(b)) >> 64) as u64
    }

    /// What the emitters compute, with the overflow checks of a test.
    fn quotient(reciprocal: Reciprocal, dividend: u64) -> u64 {
        match reciprocal {
            Reciprocal::Low { multiplier, shift } => {
                dividend.checked_mul(u64::from(multiplier)).unwrap() >> shift
            }
            Reciprocal::High {
                before,
                multiplier,
                after,
            } => upper_half(dividend >> before, multiplier) >> after,
            Reciprocal::Wide { multiplier, after } => {
                let half = upper_half(dividend, multiplier);
                (((dividend - half) >> 1) + half) >> after
            }
            Reciprocal::SignedLow { multiplier, shift } => {
                let dividend = i64::from(dividend as u32 as i32);
                let product = dividend.checked_mul(i64::from(multiplier)).unwrap();
                let quotient = product >> shift;
                u64::from((quotient + i64::from(quotient < 0)) as u32)
            }
            Reciprocal::SignedHigh { multiplier, after } => {
                let product = i128::from(dividend as i64) * i128::from(multiplier);
                let quotient = (product >> 64) as i64 >> after;
                (quotient + i64::from(quotient < 0)) as u64
            }
        }
    }

    fn divisors(width: Width) -> Vec<u64> {
        let largest = width.truncate(u64::MAX);
        let mut divisors: Vec<u64> = (0..2000).collect();
        divisors.extend((0..2000).map(|distance| largest - distance));
        for bit in 2..width.bits() {
            let power = 1u64 << bit;
            divisors.extend([-3, -1, 0, 1, 3].map(|distance| power.wrapping_add_signed(distance)));
            // Patterns with many different excesses.
            divisors.extend([3, 5, 0xffff_ffff].map(|factor| (largest / factor) >> bit));
        }
        divisors
    }

    /// Multiples of `divisor` up to `largest` and their neighbors. The error
    /// grows with the dividend, and it matters most right below a multiple.
    fn dividends(divisor: u64, largest: u64) -> Vec<u64> {
        let last = largest / divisor;
        let mut dividends = vec![largest];
        for multiple in [0, 1, 2, last / 3, last / 2, last.saturating_sub(1), last] {
            let multiple = multiple.min(last) * divisor;
            dividends.extend([-1, 0, 1].map(|distance| multiple.saturating_add_signed(distance)));
        }
        dividends.retain(|dividend| *dividend <= largest);
        dividends
    }

    #[test]
    fn unsigned_quotients() {
        let mut kinds = [0; 4];
        for width in [Width::W32, Width::W64] {
            for divisor in divisors(width) {
                let constant = Value::Constant(divisor);
                let Some(division) = ConstantDivision::new(false, constant, width) else {
                    assert!(divisor == 0 || divisor.is_power_of_two(), "{divisor}");
                    continue;
                };
                assert_eq!(division.magnitude, divisor);
                assert!(!division.is_negative);
                kinds[match division.reciprocal {
                    Reciprocal::Low { .. } => 0,
                    Reciprocal::High { before: 0, .. } => 1,
                    Reciprocal::High { .. } => 2,
                    Reciprocal::Wide { .. } => 3,
                    signed => panic!("{divisor}: {signed:?}"),
                }] += 1;
                for dividend in dividends(divisor, width.truncate(u64::MAX)) {
                    let found = quotient(division.reciprocal, dividend);
                    let expected = dividend / divisor;
                    assert_eq!(found, expected, "{dividend} / {divisor} {width:?}");
                }
            }
        }
        assert!(kinds.iter().all(|&count| count > 100), "{kinds:?}");
    }

    #[test]
    fn signed_quotients() {
        for width in [Width::W32, Width::W64] {
            let extend = |value: u64| match width {
                Width::W32 => i64::from(value as u32 as i32),
                Width::W64 => value as i64,
            };
            for divisor in divisors(width) {
                let constant = Value::Constant(divisor);
                let value = extend(divisor);
                let Some(division) = ConstantDivision::new(true, constant, width) else {
                    assert!((-1..=1).contains(&value), "{value}");
                    continue;
                };
                assert_eq!(division.magnitude, value.unsigned_abs());
                assert_eq!(division.is_negative, value < 0);
                // The least dividend has no counterpart above zero.
                let least = 1 << (width.bits() - 1);
                for magnitude in dividends(division.magnitude, least) {
                    for dividend in [magnitude, width.truncate(magnitude.wrapping_neg())] {
                        let found = quotient(division.reciprocal, dividend);
                        let expected =
                            i128::from(extend(dividend)) / i128::from(division.magnitude);
                        let expected = width.truncate(expected as u64);
                        assert_eq!(found, expected, "{dividend} / {value} {width:?}");
                    }
                }
            }
        }
    }
}
