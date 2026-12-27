//! Formats of the numbers in a vector.

use super::{Element, Real, Vector};

/// How the elements of a vector represent the numbers of an operation.
pub trait Format {
    /// The number that the host computes with.
    type Number: Real;

    /// Bytes of an element.
    const BYTES: usize;

    /// The first elements of `vector`.
    fn load<const LANES: usize>(vector: &Vector) -> [Self::Number; LANES];

    /// A vector that begins with `numbers` in this format. Its other elements
    /// are zero. Returns `None` if an element would not be ordinary or if
    /// `narrowing` does not permit it.
    fn store<const LANES: usize>(
        numbers: &[Self::Number; LANES],
        narrowing: Narrowing,
    ) -> Option<Vector>;
}

/// Conversion of a result to the format of its element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Narrowing {
    /// The element is equal to the number.
    Exact,
    /// The element is the nearest one, and the even one if the number is in the
    /// middle between two elements.
    Nearest,
    /// Like [`Nearest`](Self::Nearest), but the number is not in such a middle.
    /// It could be the rounded value of a result beside it.
    Unambiguous,
}

/// The first elements of `vector`, which has at least `LANES` of them.
#[inline(always)]
pub fn first_elements<T: Element, const LANES: usize>(vector: &Vector) -> [T; LANES] {
    T::unpack(vector)
        .as_ref()
        .first_chunk()
        .copied()
        .unwrap_or([T::ONE; LANES])
}

/// A vector that begins with `elements`. The others are zero.
#[inline(always)]
pub fn from_elements<T: Element, const LANES: usize>(elements: &[T; LANES]) -> Vector {
    let mut lanes = T::unpack(&[0; 8]);
    if let Some(first) = lanes.as_mut().first_chunk_mut() {
        *first = *elements;
    }
    T::pack(&lanes)
}

macro_rules! native_format {
    ($float:ident) => {
        impl Format for $float {
            type Number = Self;

            const BYTES: usize = size_of::<Self>();

            #[inline(always)]
            fn load<const LANES: usize>(vector: &Vector) -> [Self; LANES] {
                first_elements(vector)
            }

            #[inline(always)]
            fn store<const LANES: usize>(
                numbers: &[Self; LANES],
                _narrowing: Narrowing,
            ) -> Option<Vector> {
                Some(from_elements(numbers))
            }
        }
    };
}

native_format!(f32);
native_format!(f64);

/// Binary16, for which the host computes in binary32.
///
/// A result is then rounded twice. Rounding to binary32 keeps the order of
/// numbers, and binary32 contains the middle between any two neighbors in
/// binary16. A rounded result that is not such a middle is therefore on the
/// same side of every middle as the exact one, and the second rounding gives
/// the correct element. A middle is the exact result of an addition,
/// subtraction, multiplication, division or square root, because the exact
/// results beside it are farther away than binary32 rounds. A fused
/// multiply-add does not have this property.
pub struct Half;

/// Bits of the fraction that binary16 does not have.
const DROPPED: u32 = 0x1FFF;
/// The value of [`DROPPED`] bits in the middle between two binary16 numbers.
const MIDDLE: u32 = 0x1000;
/// Difference between the exponent biases of the formats, at the position of the
/// exponent in binary32.
const BIAS: u32 = (127 - 15) << 23;

impl Format for Half {
    type Number = f32;

    const BYTES: usize = 2;

    #[inline(always)]
    fn load<const LANES: usize>(vector: &Vector) -> [f32; LANES] {
        first_elements::<u16, LANES>(vector).map(widen)
    }

    #[inline(always)]
    fn store<const LANES: usize>(numbers: &[f32; LANES], narrowing: Narrowing) -> Option<Vector> {
        let mut elements = [0u16; LANES];
        let mut accepted = true;
        for (element, &number) in elements.iter_mut().zip(numbers) {
            let (bits, is_ordinary) = narrow(number, narrowing);
            *element = bits;
            accepted &= is_ordinary;
        }
        accepted.then(|| from_elements(&elements))
    }
}

/// The value of a binary16 element. A subnormal number becomes a NaN, because
/// it would be a normal number in binary32. Neither of them is ordinary.
#[inline(always)]
pub(super) fn widen(element: u16) -> f32 {
    let sign = u32::from(element & 0x8000) << 16;
    let magnitude = u32::from(element & 0x7FFF);
    let widened = if magnitude == 0 {
        0
    } else if magnitude < 0x0400 {
        f32::NAN.to_bits()
    } else if magnitude < 0x7C00 {
        (magnitude << 13) + BIAS
    } else {
        // Infinity or a NaN, with the highest exponent in both formats.
        (magnitude << 13) + 2 * BIAS
    };
    f32::from_bits(sign | widened)
}

/// The element nearest to `number`, and whether [`Format::store`] accepts it.
#[inline(always)]
pub(super) fn narrow(number: f32, narrowing: Narrowing) -> (u16, bool) {
    /// The smallest normal number, 2^-14.
    const SMALLEST: f32 = f32::from_bits(0x3880_0000);
    /// The middle between the largest number and 2^16, which rounds to infinity.
    const END: f32 = 65_520.0;

    let bits = number.to_bits();
    let sign = (bits >> 16) as u16 & 0x8000;
    let magnitude = bits & 0x7FFF_FFFF;
    let is_zero = magnitude == 0;
    // The addend carries into the last place above the middle, and in the middle
    // if the last place is odd.
    let last_place = magnitude >> 13 & 1;
    let addend = MIDDLE - 1 + last_place;
    let rounded = (magnitude.wrapping_sub(BIAS).wrapping_add(addend) >> 13) as u16;
    // A number that is tiny before the rounding is below the smallest one.
    let is_normal = (number.abs() > SMALLEST) & (number.abs() < END);
    let dropped = magnitude & DROPPED;
    let is_known = match narrowing {
        Narrowing::Exact => dropped == 0,
        Narrowing::Nearest => true,
        Narrowing::Unambiguous => dropped != MIDDLE,
    };
    (
        sign | if is_zero { 0 } else { rounded },
        is_zero | (is_normal & is_known),
    )
}
