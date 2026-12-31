//! Operands for which the controls that the host lacks change nothing.
//!
//! FIZ only matters for denormal operands. AH matters for them as well, for
//! results that are NaNs, for the sign of a NaN and for results next to the smallest
//! normal number, see `FPUnpackBase()` and `FPRoundBase()` in
//! `docs/specifications/arm/pauth/shared_pseudocode-2025-12.xml`. The ranges here
//! leave such operands and results out. They are wide enough for the numbers that
//! programs compute with.

use crate::aarch64::execute::math::{FPCR_AH, FPCR_DN, FPCR_FIZ, FPCR_FZ, FPCR_FZ16, FPCR_NEP};

/// FPCR of the guest. Native code is compiled for one value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Controls(pub(super) u32);

impl Controls {
    fn has(self, bits: u32) -> bool {
        self.0 & bits != 0
    }

    pub(super) fn has_alternate_handling(self) -> bool {
        self.has(FPCR_AH)
    }

    pub(super) fn keeps_elements(self) -> bool {
        self.has(FPCR_NEP)
    }

    pub(super) fn rounds_to_nearest(self) -> bool {
        self.0 >> 22 & 3 == 0
    }

    fn has_default_nans(self) -> bool {
        self.has(FPCR_DN)
    }

    /// Whether denormal results of `format` become zero.
    pub(super) fn flushes(self, format: Format) -> bool {
        self.has(if format == Format::Half {
            FPCR_FZ16
        } else {
            FPCR_FZ
        })
    }

    /// Whether denormal operands of `format` are no ordinary numbers. Those of half
    /// precision only follow FZ16. With that, some results depend on AH.
    fn excludes_denormals(self, format: Format) -> bool {
        match format {
            Format::Half => self.has_alternate_handling() && self.flushes(format),
            _ => self.has(FPCR_FIZ | FPCR_AH),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Format {
    Half,
    Brain,
    Single,
    Double,
}

impl Format {
    /// The format of elements of `1 << size` bytes.
    pub(super) fn of(size: u32) -> Self {
        match size {
            1 => Self::Half,
            2 => Self::Single,
            _ => Self::Double,
        }
    }

    /// The binary logarithm of the bytes of an element.
    pub(super) fn size(self) -> u32 {
        match self {
            Self::Half | Self::Brain => 1,
            Self::Single => 2,
            Self::Double => 3,
        }
    }

    pub(super) fn fraction_bits(self) -> u32 {
        match self {
            Self::Half => 10,
            Self::Brain => 7,
            Self::Single => 23,
            Self::Double => 52,
        }
    }

    fn bias(self) -> i32 {
        match self {
            Self::Half => 15,
            Self::Brain | Self::Single => 127,
            Self::Double => 1023,
        }
    }

    /// The exponent of the smallest normal number.
    pub(super) fn least_exponent(self) -> i32 {
        1 - self.bias()
    }

    /// 2 to the power of `exponent`, which a normal number has.
    pub(super) fn power(self, exponent: i32) -> u64 {
        ((exponent + self.bias()) as u64) << self.fraction_bits()
    }

    pub(super) fn infinity(self) -> u64 {
        ((2 * self.bias() + 1) as u64) << self.fraction_bits()
    }

    /// Every bit but the sign.
    pub(super) fn magnitude(self) -> u64 {
        (1 << ((8 << self.size()) - 1)) - 1
    }
}

/// The operands that native code computes with, which start at `low` and end with
/// `high`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Range {
    pub(super) low: u64,
    pub(super) high: u64,
    /// Whether zero is in the range although `low` is a larger number.
    pub(super) zero: bool,
    /// Whether `zero` includes the negative one.
    pub(super) negative_zero: bool,
    /// Whether the limits are for the numbers without their signs.
    pub(super) negative: bool,
}

/// What an instruction does with an operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Role {
    /// Adds it to another number.
    Term,
    /// Adds it to a product of BF16 numbers. With AH, denormal sums are zero
    /// without FZ as well.
    FlushedTerm,
    /// Adds up to 16 of them.
    RepeatedTerm,
    /// Multiplies two numbers.
    Factor,
    /// Adds the exact product of two of them to a [`Self::Term`].
    FusedFactor,
    /// As [`Self::FusedFactor`], where the sum is longer.
    LongFactor,
    /// Adds two rounded products of them to a [`Self::Term`].
    MatrixFactor,
    /// `BFDOT` and `BFMMLA`, which add two or four products of them to a
    /// [`Self::ProductSum`].
    PairedFactor,
    ProductSum,
    Dividend,
    Divisor,
    Radicand,
    /// `FMAX` and `FMIN`, which differ for zeros of different signs.
    Maximum,
    /// `FMAXNM`, `FMINNM` and `FRECPX`.
    Selected,
    /// A comparison or a conversion to an integer.
    Compared,
    /// Rounds it to an integral value, or converts it to a longer format.
    Rounded,
    /// Converts it to a shorter format.
    Narrowed(Format),
    Reciprocal,
    ReciprocalRoot,
    /// One of the two numbers that `FRECPS` or `FRSQRTS` multiplies.
    StepFactor,
    /// Changes its sign or clears it.
    Signed,
    /// Multiplies it by a power of two, which is the other operand.
    Scaled,
    Distance,
}

impl Role {
    /// The operands for which FIZ and AH change neither the result nor the
    /// exceptions, or `None` if they never do.
    pub(super) fn range(self, format: Format, controls: Controls) -> Option<Range> {
        let excludes_denormals = controls.excludes_denormals(format);
        let least = format.least_exponent();
        let fraction = format.fraction_bits() as i32;
        let all = Range {
            low: if excludes_denormals {
                format.power(least)
            } else {
                0
            },
            high: format.magnitude(),
            zero: true,
            negative_zero: true,
            negative: true,
        };
        // These instructions always flush denormal numbers and raise no exceptions. AH
        // only gives a NaN another sign. Finite products and a finite sum never make
        // one: the sum becomes an infinity at most, and all further terms are finite.
        if matches!(self, Self::PairedFactor | Self::ProductSum) {
            let high = match self {
                Self::PairedFactor => format.power(-least / 2 - 1),
                _ => format.infinity() - 1,
            };
            let range = Range {
                low: 0,
                high,
                ..all
            };
            return controls.has_alternate_handling().then_some(range);
        }
        let is_all = |range: &Range| range.low == 0 && range.high == format.magnitude();
        // The next sum has the last one or a product as an operand.
        let has_steps = matches!(self, Self::RepeatedTerm | Self::MatrixFactor)
            && controls.has(FPCR_FIZ)
            && format != Format::Half;
        let follows_alternates = controls.has_alternate_handling() || has_steps;
        if self == Self::Compared || !follows_alternates {
            let depends = format != Format::Half && !matches!(self, Self::Signed | Self::Distance);
            return Some(all).filter(|range| depends && !is_all(range));
        }

        let flushes =
            controls.flushes(format) || format == Format::Brain || self == Self::FlushedTerm;
        let finite = Range {
            high: format.infinity() - 1,
            ..all
        };
        let number = Range {
            high: format.infinity(),
            ..all
        };
        let from = |exponent: i32| Range {
            low: format.power(exponent),
            ..finite
        };
        let range = match self {
            // A denormal sum is exact. FZ would flush it, so then every number is a
            // multiple of the smallest normal one.
            Self::Term | Self::FlushedTerm if flushes => from(least + fraction),
            Self::Term | Self::FlushedTerm => finite,
            // No sum is denormal, unless it can be one of halves.
            Self::RepeatedTerm => Range {
                high: format.power(-least - 4),
                ..if flushes || format != Format::Half {
                    from(least + fraction)
                } else {
                    finite
                }
            },
            Self::Factor => from(least / 2),
            // The product is a multiple of the smallest denormal number, or of the
            // smallest normal one.
            Self::FusedFactor if flushes => from((least + 2 * fraction + 1).div_euclid(2)),
            Self::FusedFactor => from((least + fraction + 1).div_euclid(2)),
            // A product of halves is a multiple of 2 to the power of -48.
            Self::LongFactor => finite,
            Self::MatrixFactor => Range {
                high: format.power(-least / 2 - 2),
                ..from((least + 2 * fraction + 1).div_euclid(2))
            },
            Self::Dividend => from(least / 2),
            Self::Divisor => Range {
                low: format.power(least),
                high: format.power(-least / 2) - 1,
                zero: false,
                ..all
            },
            Self::Radicand => Range {
                negative_zero: false,
                negative: false,
                ..number
            },
            Self::Maximum => Range {
                negative_zero: false,
                ..number
            },
            Self::Selected => number,
            Self::Rounded if controls.has_default_nans() => number,
            Self::Rounded => return Some(all).filter(|range| !is_all(range)),
            // The result is a normal number.
            Self::Narrowed(result) => Range {
                low: format.power(result.least_exponent()),
                ..number
            },
            Self::Reciprocal => Range {
                low: format.power(least),
                // The estimate for a larger number is denormal.
                high: if format == Format::Half && !flushes {
                    finite.high
                } else {
                    format.power(-least) - 1
                },
                zero: false,
                ..all
            },
            Self::ReciprocalRoot => Range {
                low: format.power(least),
                zero: false,
                negative_zero: false,
                negative: false,
                ..finite
            },
            Self::StepFactor => finite,
            Self::Signed => Range { low: 0, ..number },
            Self::Scaled => Range {
                low: format.power(least / 2),
                high: format.power(-least / 2),
                ..all
            },
            // An integer, for which the scaled number stays normal.
            Self::Distance => {
                let limit = (-least / 2) as u64;
                Range {
                    low: limit.wrapping_neg() & (format.magnitude() << 1 | 1),
                    high: limit,
                    zero: false,
                    negative_zero: false,
                    negative: false,
                }
            }
            // They have their ranges above.
            Self::Compared | Self::PairedFactor | Self::ProductSum => return None,
        };
        Some(range)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AH: Controls = Controls(FPCR_AH);
    const AH_FZ: Controls = Controls(FPCR_AH | FPCR_FZ);

    fn low(role: Role, controls: Controls) -> f32 {
        let range = role.range(Format::Single, controls).unwrap();
        f32::from_bits(range.low as u32)
    }

    /// The smallest results are multiples of the last bit of the smallest product.
    #[test]
    fn products_of_the_smallest_numbers_are_exact_or_normal() {
        const LEAST_NORMAL: f64 = 1.175_494_350_822_287_5e-38; // 2^-126
        const LEAST: f64 = LEAST_NORMAL / 8_388_608.0; // 2^-149
        for (controls, limit) in [(AH, LEAST), (AH_FZ, LEAST_NORMAL)] {
            let factor = f64::from(low(Role::FusedFactor, controls));
            let last_bit = factor * factor / (1u64 << 46) as f64;
            assert!((limit..4.0 * limit).contains(&last_bit), "{controls:?}");
        }
        let factor = f64::from(low(Role::Factor, AH_FZ));
        assert_eq!(factor * factor, LEAST_NORMAL);
        let term = f64::from(low(Role::Term, AH_FZ));
        assert_eq!(term / 8_388_608.0, LEAST_NORMAL);
        assert_eq!(f64::from(low(Role::Term, AH)), LEAST_NORMAL);
    }

    /// The largest numbers in the ranges give an infinity, but no NaN.
    #[test]
    fn sums_of_paired_products_are_no_nans() {
        let range = |role: Role, format| role.range(format, AH).unwrap();
        let factor = range(Role::PairedFactor, Format::Brain);
        let sum = range(Role::ProductSum, Format::Single);
        assert_eq!((factor.low, sum.low), (0, 0));
        assert_eq!(sum.high, u64::from(f32::MAX.to_bits()));
        let factor = f32::from_bits((factor.high as u32) << 16);
        let products = factor * factor + factor * factor;
        assert!(products.is_finite());
        let sum = f32::from_bits(sum.high as u32);
        assert!(!(sum + products + -products).is_nan());
        for controls in [FPCR_FIZ, FPCR_NEP, FPCR_FIZ | FPCR_FZ] {
            let range = Role::PairedFactor.range(Format::Brain, Controls(controls));
            assert_eq!(range, None, "{controls:#x}");
        }
    }

    #[test]
    fn the_smallest_quotient_is_normal() {
        let divisor = Role::Divisor.range(Format::Single, AH).unwrap();
        let largest = f32::from_bits(divisor.high as u32);
        assert!(low(Role::Dividend, AH) / largest >= f32::MIN_POSITIVE);
        assert!(!divisor.zero);
    }

    #[test]
    fn halves_depend_on_few_controls() {
        const FIZ: Controls = Controls(FPCR_FIZ);
        for role in [Role::Term, Role::Factor, Role::Compared, Role::Rounded] {
            assert_eq!(role.range(Format::Half, FIZ), None, "{role:?}");
            let single = role.range(Format::Single, FIZ).unwrap();
            assert_eq!(single.low, u64::from(f32::MIN_POSITIVE.to_bits()));
            assert_eq!(single.high, u64::from(u32::MAX >> 1), "{role:?}");
        }
        let factor = Role::Factor.range(Format::Half, AH).unwrap();
        assert_eq!(factor.low, 0x2000); // 2^-7
        let term = Role::Term.range(Format::Half, AH).unwrap();
        assert_eq!((term.low, term.high), (0, 0x7bff));
        let flushed = Controls(FPCR_AH | FPCR_FZ16);
        let term = Role::Term.range(Format::Half, flushed).unwrap();
        assert_eq!(term.low, 0x2c00); // 2^-4
    }
}
