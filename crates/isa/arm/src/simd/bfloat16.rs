//! Shared BF16 conversions and dot products for Arm processors.

pub fn f32_to_bf16_round(x: u32, rmode: u32) -> u16 {
    if (x & 0x7F80_0000) == 0x7F80_0000 {
        // Inf or NaN.
        if (x & 0x007F_FFFF) != 0 {
            return ((x >> 16) as u16) | 0x0040;
        }
        return (x >> 16) as u16;
    }

    let high = (x >> 16) as u16;
    let low = x & 0xFFFF;
    let sign = (x >> 31) & 1;
    let increment = match rmode & 0x3 {
        0 => low > 0x8000 || (low == 0x8000 && (high & 1) != 0), // nearest-even
        1 => sign == 0 && low != 0,                              // +Inf
        2 => sign != 0 && low != 0,                              // -Inf
        _ => false,                                              // zero
    };
    high.wrapping_add(increment as u16)
}

/// One f32 multiply for the EBF==0 BF16 dot path: flush-to-zero inputs, exact
/// product in f64 (the widened bf16 operands have <=8-bit significands so the
/// product is exact), round-to-odd-INF to f32, flush-to-zero result. Mirrors
/// qemu float32_mul under the is_ebf(EBF=0) float_status.
pub fn bf_f32_mul(a: u32, b: u32) -> u32 {
    let af = f32::from_bits(ftz_f32_bits(a)) as f64;
    let bf = f32::from_bits(ftz_f32_bits(b)) as f64;
    ftz_f32_bits(round_odd_inf_f64_to_f32(af * bf))
}

/// One f32 add for the EBF==0 BF16 dot path: flush-to-zero inputs, EXACT sum via
/// 2Sum, round-to-odd at f64, then round-to-odd-INF to f32, flush-to-zero
/// result. The 2Sum + f64 round-to-odd captures the sticky bit even when the
/// operands differ by more than f64 precision (where a plain f64 add would lose
/// it), so the final f32 round-to-odd is exact. Mirrors qemu float32_add.
pub fn bf_f32_add(a: u32, b: u32) -> u32 {
    let af = f32::from_bits(ftz_f32_bits(a)) as f64;
    let bf = f32::from_bits(ftz_f32_bits(b)) as f64;
    let hi = af + bf;
    if hi.is_nan() {
        return 0x7FC0_0000;
    }
    if hi.is_infinite() {
        return round_odd_inf_f64_to_f32(hi);
    }
    // Knuth 2Sum: lo is the exact rounding error, hi + lo == af + bf exactly.
    let bb = hi - af;
    let lo = (af - (hi - bb)) + (bf - bb);
    let v64 = if lo == 0.0 {
        hi
    } else if hi.to_bits() & 1 == 1 {
        hi // hi already has an odd mantissa LSB
    } else {
        nextafter_f64(hi, lo > 0.0)
    };
    ftz_f32_bits(round_odd_inf_f64_to_f32(v64))
}

/// BFloat16 2-way dot product accumulate (FPCR.EBF==0), the qemu-user default.
/// Mirrors qemu bfdotadd: two products and two adds, each an f32 op under the
/// round-to-odd-INF / flush-to-zero / default-NaN float_status. `e1`/`e2` are
/// the 32-bit source slots (two bf16 each); `sum_bits` is the f32 accumulator.
pub fn bfdotadd_ebf0(sum_bits: u32, e1: u32, e2: u32) -> u32 {
    let t1 = bf_f32_mul(e1 << 16, e2 << 16);
    let t2 = bf_f32_mul(e1 & 0xFFFF_0000, e2 & 0xFFFF_0000);
    let t = bf_f32_add(t1, t2);
    bf_f32_add(sum_bits, t)
}

/// Round an f64 to f32 with round-to-odd (Von Neumann): truncate toward zero,
/// and if any bits were discarded force the result mantissa LSB to 1. Used for
/// the unrounded BF16 dot-product accumulation (FPCR.EBF==0). The f64 input is
/// assumed to be the exact value (callers keep the exponent span small enough
/// that the f64 sum is exact).
pub fn round_odd_f64_to_f32(x: f64) -> u32 {
    if x.is_nan() {
        // FPConvertNaN (FPCR.DN=0): preserve sign and the top 23 fraction bits,
        // forcing the quiet bit (an sNaN is quieted, signalling InvalidOp which
        // the oracle does not compare). FCVTX/FCVTXNT are NOT default-NaN ops.
        let b = x.to_bits();
        let sign = ((b >> 63) as u32) << 31;
        let frac = ((b >> 29) as u32 & 0x7F_FFFF) | 0x40_0000;
        return sign | 0x7F80_0000 | frac;
    }
    let sign = ((x.is_sign_negative()) as u32) << 31;
    let a = x.abs();
    if a == 0.0 {
        return sign;
    }
    if a.is_infinite() {
        return sign | 0x7F80_0000;
    }
    let bits = a.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i64 - 1023; // unbiased, `a` is normal f64
    let mant = bits & 0x000F_FFFF_FFFF_FFFF; // 52-bit fraction
    if exp > 127 {
        return sign | 0x7F7F_FFFF; // round-to-odd never overflows to Inf
    }
    if exp >= -126 {
        // Normal f32: keep the top 23 fraction bits, OR in sticky for round-odd.
        let frac = (mant >> 29) as u32;
        let dropped = mant & ((1u64 << 29) - 1);
        let f = if dropped != 0 { frac | 1 } else { frac };
        let e = (exp + 127) as u32;
        return sign | (e << 23) | f;
    }
    // Subnormal f32: value = 1.mant * 2^exp, exp <= -127.
    let sig = (1u64 << 52) | mant;
    let shift = (-(exp + 97)) as u32; // value * 2^149 == sig >> shift
    if shift >= 64 {
        return sign | 1; // tiny nonzero -> smallest subnormal under round-odd
    }
    let frac = (sig >> shift) as u32 & 0x7F_FFFF;
    let dropped = sig & ((1u64 << shift) - 1);
    let f = if dropped != 0 { frac | 1 } else { frac };
    sign | f
}

/// Round an f64 to f32 with round-to-odd-INF (the BF16 dot-product rounding,
/// FPCR.EBF==0): like `round_odd_f64_to_f32` but overflow rounds to infinity
/// (not the max finite), and any NaN collapses to the default NaN 0x7FC00000
/// (default-NaN mode is forced for these instructions). The f64 input is the
/// exact value to round (the add path pre-rounds to odd at f64 precision so the
/// final f32 round-to-odd is double-rounding-safe).
pub fn round_odd_inf_f64_to_f32(x: f64) -> u32 {
    if x.is_nan() {
        return 0x7FC0_0000; // default NaN
    }
    let sign = (x.is_sign_negative() as u32) << 31;
    let a = x.abs();
    if a == 0.0 {
        return sign;
    }
    if a.is_infinite() {
        return sign | 0x7F80_0000;
    }
    let bits = a.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i64 - 1023;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp > 127 {
        return sign | 0x7F80_0000; // round-to-odd-INF: overflow -> infinity
    }
    if exp >= -126 {
        let frac = (mant >> 29) as u32;
        let dropped = mant & ((1u64 << 29) - 1);
        let f = if dropped != 0 { frac | 1 } else { frac };
        let e = (exp + 127) as u32;
        return sign | (e << 23) | f;
    }
    // Subnormal f32: value = 1.mant * 2^exp, exp <= -127.
    let sig = (1u64 << 52) | mant;
    let shift = (-(exp + 97)) as u32;
    if shift >= 64 {
        return sign | 1;
    }
    let frac = (sig >> shift) as u32 & 0x7F_FFFF;
    let dropped = sig & ((1u64 << shift) - 1);
    let f = if dropped != 0 { frac | 1 } else { frac };
    sign | f
}

/// Flush an f32 denormal (raw bits) to a sign-preserving zero, per FPCR.FZ /
/// FZ-of-inputs. Used by the EBF==0 BF16 dot path. Inf/NaN pass through.
#[inline]
pub fn ftz_f32_bits(bits: u32) -> u32 {
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    if exp == 0 && mant != 0 {
        bits & 0x8000_0000
    } else {
        bits
    }
}

/// Move a finite, nonzero f64 one ULP toward +inf (`up`) or -inf.
#[inline]
pub fn nextafter_f64(x: f64, up: bool) -> f64 {
    let bits = x.to_bits();
    let neg = (bits >> 63) == 1;
    let nb = if up == !neg { bits + 1 } else { bits - 1 };
    f64::from_bits(nb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halfway_values_follow_the_selected_rounding_direction() {
        for (input, expected) in [
            (0x3f80_8000, [0x3f80, 0x3f81, 0x3f80, 0x3f80]),
            (0xbf81_8000, [0xbf82, 0xbf81, 0xbf82, 0xbf81]),
        ] {
            for (mode, bits) in expected.into_iter().enumerate() {
                assert_eq!(f32_to_bf16_round(input, mode as u32), bits);
            }
        }
    }

    #[test]
    fn dot_product_accumulates_both_bfloat_lanes() {
        // 5 + (1 * 3) + (2 * 4) = 16, exactly representable at every step.
        let result = bfdotadd_ebf0(5.0_f32.to_bits(), 0x4000_3f80, 0x4080_4040);

        assert_eq!(result, 16.0_f32.to_bits());
    }
}
