//! Floating-point operations on ordinary numbers with the arithmetic of the host.
//!
//! A number is ordinary if it is zero or normal. An operation with ordinary
//! operands and an ordinary result raises at most the precision exception, and
//! its result does not depend on MXCSR.DAZ and MXCSR.FTZ (Intel SDM Vol. 1,
//! sections 11.5.2 and 11.5.3). The functions here round to nearest. They return
//! `false`, and leave the output unspecified, if a lane does not meet these
//! conditions. The caller then evaluates the instruction with the full rules.
//!
//! With `exact` set they also return `false` unless every result is known to be
//! exact, so that the instruction does not raise the precision exception either.
//!
//! The functions expect the default floating-point environment of Rust: round to
//! nearest, without flushing subnormal numbers.

use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Neg, Sub};

mod format;

pub use format::{Format, Half, Narrowing, first_elements, from_elements};

/// A 512-bit register. Bit 0 is the lowest bit of the first element.
pub type Vector = [u64; 8];

/// Element of a [`Vector`].
pub trait Element: Copy {
    /// All elements of a vector.
    type Lanes: Copy + AsRef<[Self]> + AsMut<[Self]>;

    /// A value for elements that must not raise an exception.
    const ONE: Self;

    fn unpack(vector: &Vector) -> Self::Lanes;
    fn pack(lanes: &Self::Lanes) -> Vector;
}

macro_rules! element {
    ($element:ident, $lanes:literal, $one:literal) => {
        impl Element for $element {
            type Lanes = [Self; $lanes];

            const ONE: Self = $one;

            #[inline(always)]
            fn unpack(vector: &Vector) -> Self::Lanes {
                // SAFETY: both arrays have 64 bytes, and every bit pattern is a
                // value of the element.
                let lanes = unsafe { std::mem::transmute::<Vector, Self::Lanes>(*vector) };
                in_order_of_significance(lanes)
            }

            #[inline(always)]
            fn pack(lanes: &Self::Lanes) -> Vector {
                let lanes = in_order_of_significance(*lanes);
                // SAFETY: both arrays have 64 bytes, and every bit pattern is a
                // value of `u64`.
                unsafe { std::mem::transmute::<Self::Lanes, Vector>(lanes) }
            }
        }
    };
}

/// Convert between the order of elements in the memory of the host and the order
/// of elements in a register. Both are the same on a little-endian host.
#[inline(always)]
fn in_order_of_significance<T, const LANES: usize>(mut lanes: [T; LANES]) -> [T; LANES] {
    if cfg!(target_endian = "big") {
        lanes.chunks_exact_mut(LANES / 8).for_each(<[T]>::reverse);
    }
    lanes
}

element!(f32, 16, 1.0);
element!(f64, 8, 1.0);
element!(i16, 32, 1);
element!(u16, 32, 1);
element!(i32, 16, 1);
element!(u32, 16, 1);
element!(i64, 8, 1);
element!(u64, 8, 1);

/// Binary32 or binary64.
pub trait Real:
    Element
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    const ZERO: Self;
    /// The smallest normal number.
    const SMALLEST: Self;
    /// The largest finite number.
    const LARGEST: Self;
    /// Two to the power of `emin + 2 * p + 2`, for `p` bits of precision. The
    /// difference between a product or sum and its rounded value has no more
    /// than `p` bits, all above the smallest subnormal number, if the magnitude
    /// is not below this limit.
    const MEASURABLE: Self;

    fn magnitude(self) -> Self;
    fn square_root(self) -> Self;
    /// `self * factor + addend` with one rounding.
    fn fused(self, factor: Self, addend: Self) -> Self;
    fn rounded(self, rounding: Rounding) -> Self;
}

/// Rounding to an integral value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    /// To nearest, ties to even.
    Nearest,
    Down,
    Up,
    Truncate,
}

/// Operation with two operands per lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arithmetic {
    Add,
    Subtract,
    Multiply,
    Divide,
    /// The square root of the second operand.
    SquareRoot,
    /// The second operand if both are zeros.
    Minimum,
    Maximum,
}

macro_rules! real {
    ($float:ident, $measurable:literal) => {
        impl Real for $float {
            const ZERO: Self = 0.0;
            const SMALLEST: Self = Self::MIN_POSITIVE;
            const LARGEST: Self = Self::MAX;
            const MEASURABLE: Self = Self::from_bits($measurable);

            #[inline(always)]
            fn magnitude(self) -> Self {
                self.abs()
            }

            #[inline(always)]
            fn square_root(self) -> Self {
                self.sqrt()
            }

            #[inline(always)]
            fn fused(self, factor: Self, addend: Self) -> Self {
                self.mul_add(factor, addend)
            }

            #[inline(always)]
            fn rounded(self, rounding: Rounding) -> Self {
                match rounding {
                    Rounding::Nearest => self.round_ties_even(),
                    Rounding::Down => self.floor(),
                    Rounding::Up => self.ceil(),
                    Rounding::Truncate => self.trunc(),
                }
            }
        }
    };
}

// 2^(-126 + 2 * 24 + 2) and 2^(-1022 + 2 * 53 + 2).
real!(f32, 0x1980_0000);
real!(f64, 0x06D0_0000_0000_0000);

#[inline(always)]
fn is_ordinary<T: Real>(value: T) -> bool {
    let magnitude = value.magnitude();
    ((magnitude >= T::SMALLEST) & (magnitude <= T::LARGEST)) | (value == T::ZERO)
}

/// Whether a rounded result is normal and was not tiny before the rounding.
#[inline(always)]
fn is_normal_result<T: Real>(value: T) -> bool {
    let magnitude = value.magnitude();
    (magnitude > T::SMALLEST) & (magnitude <= T::LARGEST)
}

/// `first + second - sum` for the rounded `sum` (Knuth's TwoSum).
#[inline(always)]
fn sum_error<T: Real>(first: T, second: T, sum: T) -> T {
    let second_part = sum - first;
    let first_part = sum - second_part;
    (first - first_part) + (second - second_part)
}

/// Apply `operation` to every lane. It returns the result and whether the lane
/// meets the conditions.
#[inline(always)]
fn for_lanes<T: Real, const LANES: usize>(
    first: &[T; LANES],
    second: &[T; LANES],
    output: &mut [T; LANES],
    operation: impl Fn(T, T) -> (T, bool),
) -> bool {
    let mut is_ordinary = true;
    for ((&first, &second), output) in first.iter().zip(second).zip(output) {
        let (result, lane_is_ordinary) = operation(first, second);
        *output = result;
        is_ordinary &= lane_is_ordinary;
    }
    is_ordinary
}

#[inline(always)]
fn add<T: Real>(first: T, second: T, exact: bool) -> (T, bool) {
    let sum = first + second;
    // A sum of normal numbers is zero only without an error.
    let mut accepted =
        is_ordinary(first) & is_ordinary(second) & (is_normal_result(sum) | (sum == T::ZERO));
    if exact {
        accepted &= sum_error(first, second, sum) == T::ZERO;
    }
    (sum, accepted)
}

#[inline(always)]
fn multiply<T: Real>(first: T, second: T, exact: bool) -> (T, bool) {
    let product = first * second;
    let is_zero = (first == T::ZERO) | (second == T::ZERO);
    let mut accepted =
        is_ordinary(first) & is_ordinary(second) & (is_normal_result(product) | is_zero);
    if exact {
        let error = first.fused(second, -product);
        accepted &= is_zero | ((product.magnitude() >= T::MEASURABLE) & (error == T::ZERO));
    }
    (product, accepted)
}

#[inline(always)]
fn divide<T: Real>(dividend: T, divisor: T, exact: bool) -> (T, bool) {
    let quotient = dividend / divisor;
    let is_zero = dividend == T::ZERO;
    let mut accepted = is_ordinary(dividend)
        & is_ordinary(divisor)
        & (divisor != T::ZERO)
        & (is_normal_result(quotient) | is_zero);
    if exact {
        let remainder = quotient.fused(-divisor, dividend);
        accepted &= is_zero | ((dividend.magnitude() >= T::MEASURABLE) & (remainder == T::ZERO));
    }
    (quotient, accepted)
}

#[inline(always)]
fn square_root<T: Real>(operand: T, exact: bool) -> (T, bool) {
    let root = operand.square_root();
    let mut accepted = is_ordinary(operand) & (operand >= T::ZERO);
    if exact {
        let remainder = root.fused(root, -operand);
        accepted &= (operand == T::ZERO) | ((operand >= T::MEASURABLE) & (remainder == T::ZERO));
    }
    (root, accepted)
}

/// Whether `value` is ordinary or infinite, so that it compares without an
/// exception.
#[inline(always)]
fn is_comparable<T: Real>(value: T) -> bool {
    (value.magnitude() >= T::SMALLEST) | (value == T::ZERO)
}

/// The relation of two numbers that compare without an exception.
#[inline]
pub fn relation<T: Real>(first: T, second: T) -> Option<Ordering> {
    (is_comparable(first) && is_comparable(second))
        .then(|| first.partial_cmp(&second))
        .flatten()
}

/// Apply `operation` to the lanes of `first` and `second`.
pub fn arithmetic<T: Real, const LANES: usize>(
    operation: Arithmetic,
    first: &[T; LANES],
    second: &[T; LANES],
    exact: bool,
    output: &mut [T; LANES],
) -> bool {
    match (operation, exact) {
        (Arithmetic::Add, false) => for_lanes(first, second, output, |a, b| add(a, b, false)),
        (Arithmetic::Add, true) => for_lanes(first, second, output, |a, b| add(a, b, true)),
        (Arithmetic::Subtract, false) => for_lanes(first, second, output, |a, b| add(a, -b, false)),
        (Arithmetic::Subtract, true) => for_lanes(first, second, output, |a, b| add(a, -b, true)),
        (Arithmetic::Multiply, false) => {
            for_lanes(first, second, output, |a, b| multiply(a, b, false))
        }
        (Arithmetic::Multiply, true) => {
            for_lanes(first, second, output, |a, b| multiply(a, b, true))
        }
        (Arithmetic::Divide, false) => for_lanes(first, second, output, |a, b| divide(a, b, false)),
        (Arithmetic::Divide, true) => for_lanes(first, second, output, |a, b| divide(a, b, true)),
        (Arithmetic::SquareRoot, false) => {
            for_lanes(first, second, output, |_, b| square_root(b, false))
        }
        (Arithmetic::SquareRoot, true) => {
            for_lanes(first, second, output, |_, b| square_root(b, true))
        }
        (Arithmetic::Minimum, _) => for_lanes(first, second, output, |a, b| {
            (
                if a < b { a } else { b },
                is_comparable(a) & is_comparable(b),
            )
        }),
        (Arithmetic::Maximum, _) => for_lanes(first, second, output, |a, b| {
            (
                if a > b { a } else { b },
                is_comparable(a) & is_comparable(b),
            )
        }),
    }
}

#[inline(always)]
fn fused<T: Real>(first: T, second: T, addend: T, exact: bool) -> (T, bool) {
    let result = first.fused(second, addend);
    let product_is_zero = (first == T::ZERO) | (second == T::ZERO);
    // The lowest bit of a sum that cancels an addend of this size is above the
    // smallest subnormal number, so that a zero is no underflow.
    let zero_is_exact = product_is_zero | (addend.magnitude() >= T::MEASURABLE);
    let mut accepted = is_ordinary(first)
        & is_ordinary(second)
        & is_ordinary(addend)
        & (is_normal_result(result) | ((result == T::ZERO) & zero_is_exact));
    if exact {
        let product = first * second;
        let product_error = first.fused(second, -product);
        let sum = product + addend;
        accepted &= (product_is_zero | (product.magnitude() >= T::MEASURABLE))
            & (product_error == T::ZERO)
            & (sum_error(product, addend, sum) == T::ZERO);
    }
    (result, accepted)
}

/// `first * second + addend` with one rounding.
pub fn multiply_add<T: Real, const LANES: usize>(
    first: &[T; LANES],
    second: &[T; LANES],
    addend: &[T; LANES],
    exact: bool,
    output: &mut [T; LANES],
) -> bool {
    #[inline(always)]
    fn lanes<T: Real, const LANES: usize>(
        first: &[T; LANES],
        second: &[T; LANES],
        addend: &[T; LANES],
        exact: bool,
        output: &mut [T; LANES],
    ) -> bool {
        let mut is_ordinary = true;
        let operands = first.iter().zip(second).zip(addend);
        for (((&first, &second), &addend), output) in operands.zip(output) {
            let (result, accepted) = fused(first, second, addend, exact);
            *output = result;
            is_ordinary &= accepted;
        }
        is_ordinary
    }
    if exact {
        lanes(first, second, addend, true, output)
    } else {
        lanes(first, second, addend, false, output)
    }
}

/// Lanes for which a comparison predicate holds.
///
/// Ordered operands decide a predicate by their relation alone. Bit 4 of the
/// predicate of VCMP only selects which NaNs raise the invalid exception (Intel
/// SDM Vol. 2A, table 3-1).
pub fn compare<T: Real, const LANES: usize>(
    first: &[T; LANES],
    second: &[T; LANES],
    predicate: u8,
) -> Option<u32> {
    const LESS: u8 = 1;
    const EQUAL: u8 = 2;
    const GREATER: u8 = 4;
    let accepted_relations = match predicate & 0xF {
        0x0 | 0x8 => EQUAL,
        0x1 | 0x9 => LESS,
        0x2 | 0xA => LESS | EQUAL,
        0x3 | 0xB => 0,
        0x4 | 0xC => LESS | GREATER,
        0x5 | 0xD => EQUAL | GREATER,
        0x6 | 0xE => GREATER,
        _ => LESS | EQUAL | GREATER,
    };
    let accepts = |relation| accepted_relations & relation != 0;
    let (less, equal, greater) = (accepts(LESS), accepts(EQUAL), accepts(GREATER));
    let mut is_ordered = true;
    let mut lanes = 0;
    for (lane, (&first, &second)) in first.iter().zip(second).enumerate() {
        is_ordered &= is_comparable(first) & is_comparable(second);
        let holds =
            (less & (first < second)) | (equal & (first == second)) | (greater & (first > second));
        lanes |= u32::from(holds) << lane;
    }
    is_ordered.then_some(lanes)
}

/// Round to integral values.
pub fn round<T: Real, const LANES: usize>(
    source: &[T; LANES],
    rounding: Rounding,
    exact: bool,
    output: &mut [T; LANES],
) -> bool {
    #[inline(always)]
    fn lanes<T: Real, const LANES: usize>(
        source: &[T; LANES],
        output: &mut [T; LANES],
        exact: bool,
        round: impl Fn(T) -> T,
    ) -> bool {
        for_lanes(source, source, output, |value, _| {
            let rounded = round(value);
            (rounded, is_ordinary(value) & (!exact | (rounded == value)))
        })
    }
    match rounding {
        Rounding::Nearest => lanes(source, output, exact, |v| v.rounded(Rounding::Nearest)),
        Rounding::Down => lanes(source, output, exact, |v| v.rounded(Rounding::Down)),
        Rounding::Up => lanes(source, output, exact, |v| v.rounded(Rounding::Up)),
        Rounding::Truncate => lanes(source, output, exact, |v| v.rounded(Rounding::Truncate)),
    }
}

/// Whether all numbers are ordinary.
pub fn are_ordinary<T: Real>(numbers: &[T]) -> bool {
    numbers
        .iter()
        .fold(true, |accepted, &number| accepted & is_ordinary(number))
}

/// Convert binary32 to binary64. The result is always exact.
pub fn widen<const LANES: usize>(source: &[f32; LANES], output: &mut [f64; LANES]) -> bool {
    let mut accepted = true;
    for (&source, output) in source.iter().zip(output) {
        *output = f64::from(source);
        accepted &= is_ordinary(source);
    }
    accepted
}

/// Convert binary64 to binary32.
pub fn narrow<const LANES: usize>(
    source: &[f64; LANES],
    exact: bool,
    output: &mut [f32; LANES],
) -> bool {
    let mut accepted = true;
    for (&source, output) in source.iter().zip(output) {
        let result = source as f32;
        *output = result;
        accepted &= is_ordinary(source)
            & (is_normal_result(result) | (source == 0.0))
            & (!exact | (f64::from(result) == source));
    }
    accepted
}

/// Integer with a conversion from and to [`Real`] numbers.
pub trait Integer<T>: Element {
    /// The nearest number.
    fn to_real(self) -> T;
    /// Whether the nearest number is equal.
    fn is_exact(self) -> bool;
    /// The integer equal to the integral `value`, or `None` outside the range.
    fn from_integral(value: T) -> (Self, bool);
}

macro_rules! integer {
    ($integer:ident, $float:ident, $end:literal) => {
        impl Integer<$float> for $integer {
            #[inline(always)]
            fn to_real(self) -> $float {
                self as $float
            }

            #[inline(always)]
            fn is_exact(self) -> bool {
                let magnitude = self.unsigned_abs_value();
                let width = $integer::BITS as i32
                    - magnitude.leading_zeros() as i32
                    - magnitude.trailing_zeros() as i32;
                width <= $float::MANTISSA_DIGITS as i32
            }

            #[inline(always)]
            fn from_integral(value: $float) -> (Self, bool) {
                // The lowest integer is a power of two or zero.
                let start = $integer::MIN as $float;
                (value as $integer, (value >= start) & (value < $end))
            }
        }
    };
}

trait UnsignedAbs {
    type Magnitude;
    fn unsigned_abs_value(self) -> Self::Magnitude;
}

macro_rules! unsigned_abs {
    ($($integer:ident => $magnitude:ident, |$value:ident| $body:expr;)*) => {$(
        impl UnsignedAbs for $integer {
            type Magnitude = $magnitude;

            #[inline(always)]
            fn unsigned_abs_value(self) -> $magnitude {
                let $value = self;
                $body
            }
        }
    )*};
}

unsigned_abs! {
    i16 => u16, |value| value.unsigned_abs();
    i32 => u32, |value| value.unsigned_abs();
    i64 => u64, |value| value.unsigned_abs();
    u16 => u16, |value| value;
    u32 => u32, |value| value;
    u64 => u64, |value| value;
}

integer!(i16, f32, 32_768.0);
integer!(i16, f64, 32_768.0);
integer!(u16, f32, 65_536.0);
integer!(u16, f64, 65_536.0);
integer!(i32, f32, 2_147_483_648.0);
integer!(i32, f64, 2_147_483_648.0);
integer!(u32, f32, 4_294_967_296.0);
integer!(u32, f64, 4_294_967_296.0);
integer!(i64, f32, 9_223_372_036_854_775_808.0);
integer!(i64, f64, 9_223_372_036_854_775_808.0);
integer!(u64, f32, 18_446_744_073_709_551_616.0);
integer!(u64, f64, 18_446_744_073_709_551_616.0);

/// Convert integers to the nearest numbers.
pub fn from_integers<T: Real, I: Integer<T>, const LANES: usize>(
    source: &[I; LANES],
    exact: bool,
    output: &mut [T; LANES],
) -> bool {
    let mut is_equal = true;
    for (&source, output) in source.iter().zip(output) {
        *output = source.to_real();
        is_equal &= !exact || source.is_exact();
    }
    is_equal
}

/// Convert to integers with truncation or rounding to nearest. A result outside
/// the range of the integers is not accepted.
pub fn to_integers<T: Real, I: Integer<T>, const LANES: usize>(
    source: &[T; LANES],
    truncate: bool,
    exact: bool,
    output: &mut [I; LANES],
) -> bool {
    #[inline(always)]
    fn lanes<T: Real, I: Integer<T>, const LANES: usize>(
        source: &[T; LANES],
        exact: bool,
        output: &mut [I; LANES],
        rounding: Rounding,
    ) -> bool {
        let mut accepted = true;
        for (&source, output) in source.iter().zip(output) {
            let integral = source.rounded(rounding);
            let (value, is_in_range) = I::from_integral(integral);
            *output = value;
            accepted &= is_ordinary(source) & is_in_range & (!exact | (integral == source));
        }
        accepted
    }
    if truncate {
        lanes(source, exact, output, Rounding::Truncate)
    } else {
        lanes(source, exact, output, Rounding::Nearest)
    }
}

#[cfg(test)]
mod tests;
