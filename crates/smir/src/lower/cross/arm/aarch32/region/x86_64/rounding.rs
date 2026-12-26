//! Rounding of floating-point numbers to integral values.

use super::super::scalar::Rounding;
use super::Emitter;
use super::asm::{Reg, Rm};
use super::sse::{FloatOp, Format, Packed, PackedShift};

/// What the rounding with ties away from zero adds to the truncated number.
const ADDEND: Reg = 8;
const LIMIT: Reg = 9;

/// The immediate of ROUNDSS for a direction that the host has.
fn round_control(rounding: Rounding, raises_inexact: bool) -> u8 {
    let mode = match rounding {
        Rounding::Nearest | Rounding::TiesAway => 0,
        Rounding::MinusInfinity => 1,
        Rounding::PlusInfinity => 2,
        Rounding::Zero => 3,
    };
    mode | u8::from(!raises_inexact) << 3
}

impl Emitter {
    /// Rounds the numbers in `source` into `xmm`, another register. With
    /// `exact`, a different result raises the inexact exception.
    ///
    /// The operand must be finite for [`Rounding::TiesAway`], which uses RAX.
    pub(super) fn round_to_integral(
        &mut self,
        format: Format,
        xmm: Reg,
        source: Reg,
        rounding: Rounding,
        exact: bool,
    ) {
        if rounding != Rounding::TiesAway {
            let control = round_control(rounding, exact);
            self.asm.round(format, xmm, source, control);
            return;
        }
        self.lose_copies();
        let control = round_control(Rounding::Zero, exact);
        self.asm.round(format, xmm, source, control);
        // The part that truncation removed is exact and less than 1.
        self.asm.mov_xmm(ADDEND, source);
        self.asm
            .float(FloatOp::Subtract, format, ADDEND, Rm::Reg(xmm));
        // Twice its bits have no sign and compare as integers. The upper word
        // of a double decides.
        let one = if format == Format::Double {
            self.asm.packed(Packed::AddQwords, ADDEND, ADDEND);
            self.broadcast(LIMIT, 0x7fbf_ffff);
            self.asm.packed(Packed::CompareGreaterDwords, ADDEND, LIMIT);
            self.asm.shuffle_words_32(ADDEND, ADDEND, 0b11_11_01_01);
            1f64.to_bits()
        } else {
            self.asm.packed(Packed::AddDwords, ADDEND, ADDEND);
            self.broadcast(LIMIT, 0x7dff_ffff);
            self.asm.packed(Packed::CompareGreaterDwords, ADDEND, LIMIT);
            u64::from(1f32.to_bits()) << 32 | u64::from(1f32.to_bits())
        };
        // Add 1 with the sign of the operand, or a zero with that sign.
        self.constant(LIMIT, one);
        self.asm.packed(Packed::And, ADDEND, LIMIT);
        self.asm.packed(Packed::CompareEqualDwords, LIMIT, LIMIT);
        let sign = if format == Format::Double {
            (PackedShift::LeftQwords, 63)
        } else {
            (PackedShift::LeftDwords, 31)
        };
        self.asm.packed_shift(sign.0, LIMIT, sign.1);
        self.asm.packed(Packed::And, LIMIT, source);
        self.asm.packed(Packed::Or, ADDEND, LIMIT);
        self.asm.float(FloatOp::Add, format, xmm, Rm::Reg(ADDEND));
    }
}
