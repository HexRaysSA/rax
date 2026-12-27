//! Scalar floating point of a region. The code of an operation uses the
//! registers of the host and checks that no operand and no result is special.
//! The other cases continue behind the packets of the region, which first
//! settles zeros and then calls `evaluate`. Region code runs with the default
//! floating point environment of Rust: it rounds to the nearest value, keeps
//! subnormals and masks all traps.
use super::super::float::{FloatOp, Kind, evaluate};
use super::machine::{Label, Phys};
use super::{FLOAT, FLOAT_FLAGS};
use rax_model_hexagon::fp::{DOUBLE, SINGLE, USR_FPINPF};

#[cfg(any(test, target_arch = "aarch64"))]
mod aarch64;
#[cfg(test)]
mod tests;
#[cfg(any(test, target_arch = "x86_64"))]
mod x86_64;

/// One operation in the code. It keeps every register but the scratch
/// registers of the host and the destination.
#[derive(Clone, Copy, Debug)]
pub(super) struct FloatCode {
    pub(super) op: FloatOp,
    /// An operation with fewer operands repeats the first one.
    pub(super) operands: [Phys; 3],
    /// `STATUS` of USR for an operation that rounds.
    pub(super) status: Option<Phys>,
    /// The result is in the scratch register, but can be special.
    pub(super) special: Label,
    /// `evaluate` has to compute the result.
    pub(super) slow: Label,
    /// The result in the scratch register is final.
    pub(super) done: Label,
}

/// Fraction bits of a format, and the largest exponent field of a value that
/// is not special.
fn format(double: bool) -> (u32, u32) {
    let format = if double { DOUBLE } else { SINGLE };
    (format.fraction, 2 * format.bias as u32)
}

/// The smallest exponent field of an operand that may not have an integer of
/// this type. Both hosts convert to signed integers of 64 bits.
fn first_large_exponent(double: bool, signed: bool, wide: bool, chop: bool) -> u32 {
    let bias = if double { DOUBLE.bias } else { SINGLE.bias } as u32;
    if wide {
        return bias + 63;
    }
    // A double can round up to the next power of two. A single of this size
    // has no fraction.
    bias + 32 - u32::from(signed) - u32::from(double && !chop)
}

/// How an operation can have a zero that is no reason to call `evaluate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Zero {
    /// Every other result needs `evaluate`.
    Never,
    /// A sum is zero only if it is exact.
    Always,
    /// The first operands, one of which has to be zero as well. The result is
    /// too small for the format otherwise.
    Operands(usize),
}

fn zero(op: FloatOp) -> Zero {
    match op.shape() {
        (Kind::Add | Kind::Subtract, _) => Zero::Always,
        (Kind::Multiply, _) => Zero::Operands(2),
        // A library instruction keeps the sign of a zero accumulator.
        (Kind::Fused { .. }, _) if !op.library() => Zero::Operands(2),
        (Kind::Resize, true) => Zero::Operands(1),
        _ => Zero::Never,
    }
}
