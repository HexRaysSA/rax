//! Half-precision arithmetic under the rounding, flushing and NaN controls of FPCR.

use super::*;

/// Guest-controlled half arithmetic.
pub(in crate::aarch64::execute) fn sve_fp16_binop_with_fpcr(
    kind: FpKind,
    x: u16,
    y: u16,
    fpcr: u32,
) -> u16 {
    let result = half_binop_with_operand_nan(kind, x, y, fpcr);
    fp_binop_default_nan(kind, 2, result.into(), fpcr) as u16
}

/// The result with the NaN of an operand if FPCR.DN is clear.
fn half_binop_with_operand_nan(kind: FpKind, x: u16, y: u16, fpcr: u32) -> u16 {
    if alternate::is_alternate(fpcr) {
        let (result, _) = alternate::three_same(2, kind, [x.into(), y.into(), 0], fpcr);
        return result as u16;
    }
    if let Some((result, _)) = super::fp::controlled_half_binary(kind, x, y, fpcr) {
        return result;
    }

    use FpKind::*;
    let (x, y) = if fpcr & FPCR_FZ16 != 0 {
        (
            fp16_flush_input_with_fpcr(x, fpcr),
            fp16_flush_input_with_fpcr(y, fpcr),
        )
    } else {
        (x, y)
    };
    if (fpcr >> 22) & 0x3 == 0 || fp16_is_nan(x) || fp16_is_nan(y) {
        return sve_fp16_binop(kind, x, y);
    }
    let finite_pair = !fp16_is_inf(x) && !fp16_is_inf(y);
    let exact = match kind {
        Add | Addp if finite_pair => fp16_to_f64(x) + fp16_to_f64(y),
        Sub if finite_pair => fp16_to_f64(x) - fp16_to_f64(y),
        Mul if finite_pair => fp16_to_f64(x) * fp16_to_f64(y),
        Div if finite_pair && !fp16_is_zero(y) => fp16_to_f64(x) / fp16_to_f64(y),
        Abd if finite_pair => (fp16_to_f64(x) - fp16_to_f64(y)).abs(),
        _ => return sve_fp16_binop(kind, x, y),
    };
    if exact == 0.0
        && matches!(kind, Add | Addp | Sub)
        && fp_addsub_cancelled_zero_rounds_negative(
            x as u64,
            y as u64,
            matches!(kind, Sub),
            16,
            fpcr,
        )
    {
        return 0x8000;
    }
    f64_to_fp16_bits_with_fpcr(exact, fpcr)
}
