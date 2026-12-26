//! Conditions under which an operation counts as ordinary. The tests of the
//! interpreter compare the values with an evaluation in integer arithmetic.

use super::*;
use crate::simd::f16c;

const STEP: f64 = f64::EPSILON;
const SUBNORMAL: f64 = f64::MIN_POSITIVE / 2.0;

fn evaluate(operation: Arithmetic, first: f64, second: f64, exact: bool) -> Option<f64> {
    let mut output = [0.0];
    arithmetic(operation, &[first], &[second], exact, &mut output).then_some(output[0])
}

fn fuse(first: f64, second: f64, addend: f64, exact: bool) -> Option<f64> {
    let mut output = [0.0];
    multiply_add(&[first], &[second], &[addend], exact, &mut output).then_some(output[0])
}

#[test]
fn vectors_keep_the_order_of_their_elements() {
    let vector: Vector = std::array::from_fn(|word| 0x0101_0101_0101_0101 * (word as u64 + 1));
    let singles = f32::unpack(&vector);
    assert_eq!(singles[0].to_bits(), 0x0101_0101);
    assert_eq!(singles[15].to_bits(), 0x0808_0808);
    assert_eq!(f32::pack(&singles), vector);
    assert_eq!(f64::pack(&f64::unpack(&vector)), vector);

    let vector = [1, 0x3F80_0000_0000_0000, 0, 0, 0, 0, 0, 0];
    assert_eq!(f32::unpack(&vector)[3], 1.0);
    let vector = [u64::MAX - 1, 5, 0, 0, 0, 0, 0, 0];
    assert_eq!(i32::unpack(&vector)[..4], [-2, -1, 5, 0]);
    assert_eq!(i32::pack(&i32::unpack(&vector)), vector);
}

/// Compare with the conversions in integer arithmetic.
#[test]
fn half_elements_have_their_value_or_are_not_ordinary() {
    for element in 0..=u16::MAX {
        let number = format::widen(element);
        let (expected, _) = f16c::widen(element);
        let is_subnormal = element & 0x7C00 == 0 && element & 0x03FF != 0;
        if is_subnormal || f32::from_bits(expected).is_nan() {
            assert!(number.is_nan(), "{element:#x}");
            continue;
        }
        assert_eq!(number.to_bits(), expected, "{element:#x}");
        // The smallest normal number can be the rounded value of a tiny one.
        let is_accepted = number.is_finite() && element & 0x7FFF != 0x0400;
        let (stored, accepted) = format::narrow(number, Narrowing::Exact);
        assert_eq!(accepted, is_accepted, "{element:#x}");
        assert!(!accepted || stored == element, "{element:#x}");
    }
}

#[test]
fn half_results_are_rounded_once() {
    use Narrowing::{Exact, Nearest, Unambiguous};
    const FLAGS: u32 = 0x3F;
    const PRECISION: u32 = 1 << 5;
    let mut accepted = 0;
    // All exponents and signs, with fractions around each kind of boundary.
    for upper in 0..1 << 14 {
        for lower in [0, 1, 0x0FFF, 0x1000, 0x1001, 0x1FFF, 0x2FFF, 0x3000, 0x3001] {
            let bits = upper << 18 | lower;
            let expected = f16c::narrow(bits, 0, 0x1F80);
            for narrowing in [Exact, Nearest, Unambiguous] {
                let (element, is_ordinary) = format::narrow(f32::from_bits(bits), narrowing);
                if !is_ordinary {
                    continue;
                }
                accepted += 1;
                assert_eq!(element, expected.bits, "{bits:#x}");
                let raised = expected.status & FLAGS;
                assert_eq!(raised & !PRECISION, 0, "{bits:#x}");
                assert!(narrowing != Exact || raised == 0, "{bits:#x}");
            }
        }
    }
    assert!(accepted > 10_000, "{accepted}");

    // The middles behind an even and behind an odd element.
    let middles = [(0x3F80_1000, 0x3C00), (0x3F80_3000, 0x3C02)];
    for (bits, element) in middles {
        let middle = f32::from_bits(bits);
        assert_eq!(format::narrow(middle, Nearest), (element, true));
        assert!(!format::narrow(middle, Unambiguous).1);
        assert!(!format::narrow(middle, Exact).1);
    }
    assert!(!format::narrow(65_520.0, Nearest).1);
    assert_eq!(format::narrow(65_519.0, Nearest), (0x7BFF, true));

    let vector = Half::store(&[1.0, -2.0, 0.0, -0.0], Exact).unwrap();
    assert_eq!(vector, [0x8000_0000_C000_3C00, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(Half::load(&vector), [1.0, -2.0, 0.0, -0.0]);
    assert_eq!(Half::store(&[1.0, f32::NAN], Nearest), None);
}

/// The reason why these results may round to an even element in the middle
/// between two. All significands occur; larger distances between the exponents
/// of a sum leave the smaller operand below the middle.
#[test]
fn half_operations_reach_a_middle_only_with_the_exact_result() {
    let is_middle = |number: f32| number.to_bits() & 0x1FFF == 0x1000;
    let significand = |element: u16| format::widen(0x3C00 | element);
    let (mut products, mut sums) = (0, 0);
    for first in (0..1 << 10).map(significand) {
        for second in (0..1 << 10).map(significand) {
            // Binary32 has enough bits for every product.
            let product = first * second;
            assert_eq!(f64::from(product), f64::from(first) * f64::from(second));
            products += u32::from(is_middle(product));

            // An exact quotient with one bit more than an element would need a
            // longer dividend. The same applies to a root.
            assert!(!is_middle(first / second), "{first} / {second}");
            for exponent in 0..16 {
                let larger = first * (1u32 << exponent) as f32;
                for sum in [(larger, second), (larger, -second)] {
                    let rounded = sum.0 + sum.1;
                    if is_middle(rounded) {
                        let exact = f64::from(sum.0) + f64::from(sum.1);
                        assert_eq!(f64::from(rounded), exact, "{sum:?}");
                        sums += 1;
                    }
                }
            }
        }
        for square in [first, 2.0 * first] {
            assert!(!is_middle(square.sqrt()), "{square}");
        }
    }
    assert!(products > 0 && sums > 0, "{products} {sums}");
}

#[test]
fn relations_exclude_operands_that_raise_an_exception() {
    assert_eq!(relation(1.0f32, 2.0), Some(Ordering::Less));
    assert_eq!(relation(0.0f64, -0.0), Some(Ordering::Equal));
    assert_eq!(relation(f64::INFINITY, 1.0), Some(Ordering::Greater));
    assert_eq!(relation(f32::NAN, 1.0), None);
    assert_eq!(relation(1.0, SUBNORMAL), None);
}

#[test]
fn operands_and_results_must_be_ordinary() {
    use Arithmetic::*;
    let special = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        SUBNORMAL,
        -SUBNORMAL,
    ];
    for operation in [Add, Subtract, Multiply, Divide] {
        for value in special {
            assert_eq!(evaluate(operation, value, 1.0, false), None);
            assert_eq!(evaluate(operation, 1.0, value, false), None);
        }
        assert!(evaluate(operation, 2.0, 1.0, true).is_some());
    }
    for value in special {
        assert_eq!(evaluate(SquareRoot, 0.0, value, false), None);
        assert_eq!(fuse(value, 1.0, 1.0, false), None);
        assert_eq!(fuse(1.0, value, 1.0, false), None);
        assert_eq!(fuse(1.0, 1.0, value, false), None);
    }
    // Overflow, division by zero and the invalid operations.
    assert_eq!(evaluate(Add, f64::MAX, f64::MAX, false), None);
    assert_eq!(evaluate(Multiply, 1e200, 1e200, false), None);
    assert_eq!(evaluate(Divide, 1.0, 0.0, false), None);
    assert_eq!(evaluate(Divide, 0.0, 0.0, false), None);
    assert_eq!(evaluate(SquareRoot, 0.0, -1.0, false), None);
    // Tiny results, also those that round to zero or to a normal number.
    let smallest = f64::MIN_POSITIVE;
    assert_eq!(evaluate(Multiply, smallest, 0.5, false), None);
    assert_eq!(evaluate(Multiply, smallest, smallest, false), None);
    assert_eq!(evaluate(Multiply, smallest, 1.0 - STEP / 2.0, false), None);
    assert_eq!(evaluate(Subtract, smallest * 1.5, smallest, false), None);
    assert_eq!(evaluate(Divide, smallest, 4.0, false), None);
    assert_eq!(fuse(smallest, smallest, 0.0, false), None);
    let small = smallest * 1.5;
    assert_eq!(fuse(small, 1.0 + STEP, -small, false), None);
}

#[test]
fn zeros_keep_their_sign() {
    use Arithmetic::*;
    let is_negative_zero = |value: Option<f64>| value.map(f64::to_bits) == Some(1 << 63);
    let is_positive_zero = |value: Option<f64>| value.map(f64::to_bits) == Some(0);
    assert!(is_positive_zero(evaluate(Add, 0.0, -0.0, true)));
    assert!(is_negative_zero(evaluate(Add, -0.0, -0.0, true)));
    assert!(is_negative_zero(evaluate(Subtract, -0.0, 0.0, true)));
    assert!(is_positive_zero(evaluate(Subtract, 3.5, 3.5, true)));
    assert!(is_negative_zero(evaluate(Multiply, -2.0, 0.0, true)));
    assert!(is_negative_zero(evaluate(Divide, 0.0, -2.0, true)));
    assert!(is_negative_zero(evaluate(SquareRoot, 1.0, -0.0, true)));
    assert!(is_positive_zero(fuse(2.0, 3.0, -6.0, true)));
    assert!(is_negative_zero(fuse(-2.0, 0.0, -0.0, true)));
    // The second operand of equal zeros.
    assert!(is_negative_zero(evaluate(Minimum, 0.0, -0.0, true)));
    assert!(is_positive_zero(evaluate(Maximum, -0.0, 0.0, true)));
    assert!(is_negative_zero(evaluate(Maximum, 0.0, -0.0, true)));
}

#[test]
fn inexact_results_are_accepted_only_on_request() {
    use Arithmetic::*;
    for (operation, first, second) in [
        (Add, 1.0, STEP / 4.0),
        (Subtract, 1.0, 1e-300),
        (Multiply, 1.0 + STEP, 1.0 + STEP),
        (Divide, 1.0, 3.0),
        (SquareRoot, 0.0, 2.0),
    ] {
        assert!(evaluate(operation, first, second, false).is_some());
        assert_eq!(evaluate(operation, first, second, true), None);
    }
    for (operation, first, second, result) in [
        (Add, 3.0, 0.25, 3.25),
        (Subtract, 1.0, STEP / 2.0, 1.0 - STEP / 2.0),
        (Multiply, 1e10, 3.0, 3e10),
        (Divide, 7.0, 8.0, 0.875),
        (SquareRoot, 0.0, 2.25, 1.5),
    ] {
        assert_eq!(evaluate(operation, first, second, true), Some(result));
    }
    // The error of a small product can be too small for a number.
    let small = 2f64.powi(-500) * (1.0 + STEP);
    assert!(evaluate(Multiply, small, small, false).is_some());
    assert_eq!(evaluate(Multiply, small, small, true), None);

    // An error of the product, of the sum, and of both that cancel out.
    assert_eq!(fuse(1.0 + STEP, 1.0 + STEP, 1.0, true), None);
    assert_eq!(fuse(1.0, 1.0, STEP / 4.0, true), None);
    assert_eq!(fuse(3.0, 5.0, -7.0, true), Some(8.0));
    assert!(fuse(1.0 + STEP, 1.0 + STEP, 1.0, false).is_some());
}

#[test]
fn predicates_depend_on_the_relation() {
    let first = [1.0f32, 2.0, 3.0, f32::NEG_INFINITY];
    let second = [2.0f32, 2.0, 2.0, 0.0];
    // EQ, LT, LE, UNORD, NEQ, NLT, NLE, ORD and the negated forms.
    let expected = [
        0b0010, 0b1001, 0b1011, 0, 0b1101, 0b0110, 0b0100, 0b1111, 0b0010, 0b1001, 0b1011, 0,
        0b1101, 0b0110, 0b0100, 0b1111,
    ];
    for (predicate, lanes) in expected.into_iter().enumerate() {
        for signaling in [0, 0x10] {
            let predicate = predicate as u8 | signaling;
            assert_eq!(compare(&first, &second, predicate), Some(lanes));
        }
    }
    assert_eq!(compare(&[f32::NAN], &[0.0], 0), None);
    assert_eq!(compare(&[0.0], &[f32::from_bits(1)], 0), None);
}

#[test]
fn conversions_report_range_and_precision() {
    let mut integers = [0i32];
    let mut convert = |value: f64, truncate: bool, exact: bool| {
        to_integers(&[value], truncate, exact, &mut integers).then_some(integers[0])
    };
    assert_eq!(convert(2.5, false, false), Some(2));
    assert_eq!(convert(3.5, false, false), Some(4));
    assert_eq!(convert(-3.9, true, false), Some(-3));
    assert_eq!(convert(-3.9, true, true), None);
    assert_eq!(convert(-2_147_483_648.0, true, true), Some(i32::MIN));
    assert_eq!(convert(2_147_483_647.0, false, true), Some(i32::MAX));
    assert_eq!(convert(2_147_483_647.5, false, false), None);
    assert_eq!(convert(-2_147_483_649.0, true, false), None);
    assert_eq!(convert(f64::NAN, true, false), None);

    let mut unsigned = [0u64];
    assert!(to_integers(&[-0.75f32], true, false, &mut unsigned));
    assert_eq!(unsigned, [0]);
    assert!(!to_integers(&[-0.75f32], false, false, &mut unsigned));
    assert!(!to_integers(&[2f32.powi(64)], false, false, &mut unsigned));

    let mut single = [0f32];
    for (value, is_exact) in [(0, true), (1 << 24, true), ((1 << 24) + 1, false)] {
        assert_eq!(from_integers(&[value], true, &mut single), is_exact);
        assert!(from_integers(&[-value], false, &mut single));
        assert_eq!(single, [-value as f32]);
    }
    assert!(!from_integers(&[i32::MAX], true, &mut single));
    assert!(from_integers(&[i64::MIN], true, &mut single));
    assert!(!from_integers(&[u64::MAX], true, &mut single));

    assert!(narrow(&[1.5], true, &mut single));
    assert!(!narrow(&[1.0 + STEP], true, &mut single));
    assert!(narrow(&[1.0 + STEP], false, &mut single));
    assert!(!narrow(&[1e300], false, &mut single));
    assert!(!narrow(&[1e-40], false, &mut single));
    assert!(narrow(&[-0.0], true, &mut single));
    assert_eq!(single[0].to_bits(), 1 << 31);

    let mut double = [0f64];
    assert!(widen(&[0.1f32], &mut double));
    assert!(!widen(&[f32::from_bits(1)], &mut double));
}

#[test]
fn integral_values_keep_the_sign_of_zero() {
    let mut output = [0f32; 4];
    let source = [-0.25f32, 0.5, 1.5, -7.0];
    for (rounding, expected) in [
        (Rounding::Nearest, [-0.0f32, 0.0, 2.0, -7.0]),
        (Rounding::Down, [-1.0, 0.0, 1.0, -7.0]),
        (Rounding::Up, [-0.0, 1.0, 2.0, -7.0]),
        (Rounding::Truncate, [-0.0, 0.0, 1.0, -7.0]),
    ] {
        assert!(round(&source, rounding, false, &mut output));
        assert_eq!(output.map(f32::to_bits), expected.map(f32::to_bits));
        assert!(!round(&source, rounding, true, &mut output));
        let mut integral = [0f32];
        assert!(round(&[-7.0], rounding, true, &mut integral));
        assert_eq!(integral, [-7.0]);
    }
}
