//! Pairs of adjacent operations that one host operation performs.

use super::*;

/// Combine two adjacent operations. `Some(None)` keeps `first` and drops
/// `second`.
pub(super) fn join(first: Operation, second: Operation) -> Option<Option<Operation>> {
    // A 32-bit move or extension of a value whose upper half is clear.
    match second {
        Operation::Move {
            dst,
            src,
            width: Width::W32,
        }
        | Operation::Extend {
            dst,
            src,
            from: 32,
            signed: false,
            ..
        } if dst.is(src) && first.clears_upper_half(dst) => return Some(None),
        _ => {}
    }

    // Shifting up and down by the same amount extends the low bits.
    if let (
        Operation::Shift {
            op: Shift::Left,
            dst,
            a,
            amount: Value::Constant(up),
            width: Width::W64,
        },
        Operation::Shift {
            op,
            dst: second_dst,
            a: shifted,
            amount: Value::Constant(down),
            width: Width::W64,
        },
    ) = (first, second)
        && op != Shift::Left
        && up == down
        && matches!(up, 32 | 48 | 56)
        && dst.is(shifted)
        && dst == second_dst
    {
        return Some(Some(Operation::Extend {
            dst,
            src: a,
            from: 64 - up as u32,
            signed: op == Shift::RightArithmetic,
            width: Width::W64,
        }));
    }

    // A move into the register that the next operation reads and replaces.
    let Operation::Move {
        dst: copy,
        src,
        width: copied,
    } = first
    else {
        return None;
    };
    if second.pure_destination() != Some(copy) {
        return None;
    }
    let mut joined = second;
    let (first_operand, other, width): (&mut Value, Option<Value>, Width) = match &mut joined {
        Operation::Binary { a, b, width, .. } => (a, Some(*b), *width),
        Operation::Shift {
            a, amount, width, ..
        } => (a, Some(*amount), *width),
        Operation::MultiplyHigh { a, b, .. } => (a, Some(*b), Width::W64),
        Operation::Divide { a, b, width, .. } => (a, Some(*b), *width),
        Operation::ByteSwap { src, bits, .. } => {
            let width = if *bits <= 32 { Width::W32 } else { Width::W64 };
            (src, None, width)
        }
        Operation::Extend { src, .. } => (src, None, Width::W32),
        _ => return None,
    };
    // A 64-bit reader sees the cleared upper half of a 32-bit copy.
    let compatible = copied == Width::W64 || width == Width::W32;
    let reads_copy_again = other.is_some_and(|other| copy.is(other));
    if !copy.is(*first_operand) || reads_copy_again || !compatible {
        return None;
    }
    if matches!(src, Value::Constant(_)) {
        return None;
    }
    *first_operand = src;
    Some(Some(joined))
}

/// `second` with what `first` tells about its operand: the reversal of the
/// bytes that a load has zero-extended has no others to clear.
pub(super) fn specialize(first: Operation, mut second: Operation) -> Operation {
    if let (
        Operation::Load { dst, access, .. },
        Operation::ByteSwap {
            src,
            bits,
            is_extended,
            ..
        },
    ) = (first, &mut second)
        && dst.is(*src)
    {
        *is_extended = !access.signed && 8 * access.bytes <= *bits;
    }
    second
}
