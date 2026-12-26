use super::*;

/// scalbn for f32: x * 2^n, correctly rounded (musl port, avoids double rounding).
pub(crate) fn scalbn_f32(x: f32, mut n: i32) -> f32 {
    let mut y = x;
    if n > 127 {
        y *= f32::from_bits(0x7F00_0000); // 2^127
        n -= 127;
        if n > 127 {
            y *= f32::from_bits(0x7F00_0000);
            n -= 127;
            if n > 127 {
                n = 127;
            }
        }
    } else if n < -126 {
        y *= f32::from_bits(0x0080_0000) * f32::from_bits(0x4B80_0000); // 2^-126 * 2^24
        n += 126 - 24;
        if n < -126 {
            y *= f32::from_bits(0x0080_0000) * f32::from_bits(0x4B80_0000);
            n += 126 - 24;
            if n < -126 {
                n = -126;
            }
        }
    }
    y * f32::from_bits(((0x7F + n) as u32) << 23)
}

/// scalbn for f64 (musl port).
pub(crate) fn scalbn_f64(x: f64, mut n: i64) -> f64 {
    let mut y = x;
    if n > 1023 {
        y *= f64::from_bits(0x7FE0_0000_0000_0000); // 2^1023
        n -= 1023;
        if n > 1023 {
            y *= f64::from_bits(0x7FE0_0000_0000_0000);
            n -= 1023;
            if n > 1023 {
                n = 1023;
            }
        }
    } else if n < -1022 {
        y *= f64::from_bits(0x0010_0000_0000_0000) * f64::from_bits(0x4340_0000_0000_0000); // 2^-1022*2^53
        n += 1022 - 53;
        if n < -1022 {
            y *= f64::from_bits(0x0010_0000_0000_0000) * f64::from_bits(0x4340_0000_0000_0000);
            n += 1022 - 53;
            if n < -1022 {
                n = -1022;
            }
        }
    }
    y * f64::from_bits(((0x3FF + n) as u64) << 52)
}

pub(crate) fn fp16_fscale_with_fpcr(x: u16, n: i64, fpcr: u32) -> u16 {
    if let Some(nan) = fp16_nan2(x, x) {
        return fp_default_nan_with_fpcr(2, nan.into(), fpcr) as u16;
    }
    let xf = fp16_to_f64(x);
    let scaled = xf * exp2_f64(n.clamp(-1023, 1023) as i32);
    let nearest = fp16_round(scaled);
    if (fpcr >> 22) & 0x3 == 0 || fp16_is_zero(x) || fp16_is_inf(x) {
        return nearest;
    }
    if fp16_is_inf(nearest) {
        let huge = if x & 0x8000 != 0 { -f64::MAX } else { f64::MAX };
        return f64_to_fp16_bits_with_fpcr(huge, fpcr);
    }
    if fp16_is_zero(nearest) && !fp16_is_zero(x) {
        return match (fpcr >> 22) & 0x3 {
            1 if x & 0x8000 == 0 => 0x0001,
            2 if x & 0x8000 != 0 => 0x8001,
            _ => nearest,
        };
    }
    f64_to_fp16_bits_with_fpcr(scaled, fpcr)
}

pub(crate) fn fp32_fscale_with_fpcr(x: u32, n: i64, fpcr: u32) -> u32 {
    let nearest = scalbn_f32(
        f32::from_bits(x),
        n.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
    )
    .to_bits();
    if (fpcr >> 22) & 0x3 == 0 || !fp32_is_finite(x) || fp32_is_zero(x) {
        return nearest;
    }
    if fp32_is_inf(nearest) {
        let huge = if x >> 31 != 0 { -f64::MAX } else { f64::MAX };
        return f64_to_f32_bits_with_fpcr(huge, fpcr);
    }
    if fp32_is_zero(nearest) {
        return match (fpcr >> 22) & 0x3 {
            1 if x >> 31 == 0 => 0x0000_0001,
            2 if x >> 31 != 0 => 0x8000_0001,
            _ => nearest,
        };
    }
    let scaled = (f32::from_bits(x) as f64) * exp2_f64(n.clamp(-1023, 1023) as i32);
    if scaled.is_infinite() {
        let huge = if x >> 31 != 0 { -f64::MAX } else { f64::MAX };
        f64_to_f32_bits_with_fpcr(huge, fpcr)
    } else {
        f64_to_f32_bits_with_fpcr(scaled, fpcr)
    }
}

pub(crate) fn fp64_fscale_with_fpcr(x: u64, n: i64, fpcr: u32) -> u64 {
    let nearest = scalbn_f64(f64::from_bits(x), n).to_bits();
    if (fpcr >> 22) & 0x3 == 0 || !fp64_is_finite(x) || fp64_is_zero(x) {
        return nearest;
    }
    if fp64_is_inf(nearest) {
        let cmp = if x >> 63 != 0 {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Less
        };
        return fp64_adjust_nearest_with_fpcr(nearest, cmp, x >> 63 != 0, fpcr);
    }
    if fp64_is_zero(nearest) && n < -4096 {
        return match (fpcr >> 22) & 0x3 {
            1 if x >> 63 == 0 => 0x0000_0000_0000_0001,
            2 if x >> 63 != 0 => 0x8000_0000_0000_0001,
            _ => nearest,
        };
    }
    let Some((mant, exp)) = fp64_signed_mant_exp(x) else {
        return nearest;
    };
    let Some(exp) = (exp as i64)
        .checked_add(n)
        .and_then(|e| i32::try_from(e).ok())
    else {
        return if n < 0 {
            match (fpcr >> 22) & 0x3 {
                1 if x >> 63 == 0 => 0x0000_0000_0000_0001,
                2 if x >> 63 != 0 => 0x8000_0000_0000_0001,
                _ => nearest,
            }
        } else {
            let cmp = if x >> 63 != 0 {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Less
            };
            fp64_adjust_nearest_with_fpcr(nearest, cmp, x >> 63 != 0, fpcr)
        };
    };
    let Some((cmp, exact_negative)) = fp64_exact_cmp_to_nearest(&[(mant, exp)], nearest) else {
        return nearest;
    };
    fp64_adjust_nearest_with_fpcr(nearest, cmp, exact_negative, fpcr)
}

/// 2^n as an f64, exact for |n| <= 1023.
pub(crate) fn exp2_f64(n: i32) -> f64 {
    f64::from_bits(((0x3FF + n) as u64) << 52)
}
// ---- Software half-precision (IEEE binary16) for AdvSIMD FP16 ----
//
// All operations follow the Arm ASL with the default FPCR (round-to-nearest
// even, no flush-to-zero, DN=0 so input NaNs propagate quieted). Arithmetic is
// evaluated in f64 — exact for binary16 add/sub/mul and the fused step/estimate
// forms — then rounded once to binary16 with `fp16_round`.

#[inline]
/// ARM FPConvertNaN (FPCR.DN=0): convert a NaN between FP precisions, preserving
/// the sign, quieting, and aligning the payload to the MSB of the destination
/// mantissa. `prec` is the byte width: 2=f16(10-bit mantissa), 4=f32(23), 8=f64(52).
pub(crate) fn fp_convert_nan(src: u64, src_prec: usize, dst_prec: usize) -> u64 {
    let fields = |p: usize| -> (u32, u32) {
        match p {
            2 => (10, 5),
            4 => (23, 8),
            _ => (52, 11),
        }
    };
    let (sm, se) = fields(src_prec);
    let (dm, de) = fields(dst_prec);
    let sign = (src >> (sm + se)) & 1;
    let payload = src & ((1u64 << sm) - 1);
    let aligned = if dm >= sm {
        payload << (dm - sm)
    } else {
        payload >> (sm - dm)
    };
    let quiet = 1u64 << (dm - 1);
    let exp_all = (1u64 << de) - 1;
    (sign << (dm + de)) | (exp_all << dm) | quiet | aligned
}

pub(crate) fn fp32_next_up_bits(bits: u32) -> u32 {
    let x = f32::from_bits(bits);
    if x.is_nan() || bits == 0x7f80_0000 {
        return bits;
    }
    if bits == 0x8000_0000 {
        return 1;
    }
    if (bits >> 31) != 0 {
        bits - 1
    } else {
        bits + 1
    }
}

pub(crate) fn fp32_next_down_bits(bits: u32) -> u32 {
    let x = f32::from_bits(bits);
    if x.is_nan() || bits == 0xff80_0000 {
        return bits;
    }
    if bits == 0 {
        return 0x8000_0001;
    }
    if (bits >> 31) != 0 {
        bits + 1
    } else {
        bits - 1
    }
}

pub(crate) fn fp64_next_up_bits(bits: u64) -> u64 {
    let x = f64::from_bits(bits);
    if x.is_nan() || bits == 0x7ff0_0000_0000_0000 {
        return bits;
    }
    if bits == 0xfff0_0000_0000_0000 {
        return 0xffef_ffff_ffff_ffff;
    }
    if bits == 0x8000_0000_0000_0000 {
        return 1;
    }
    if (bits >> 63) != 0 {
        bits - 1
    } else {
        bits + 1
    }
}

pub(crate) fn fp64_next_down_bits(bits: u64) -> u64 {
    let x = f64::from_bits(bits);
    if x.is_nan() || bits == 0xfff0_0000_0000_0000 {
        return bits;
    }
    if bits == 0x7ff0_0000_0000_0000 {
        return 0x7fef_ffff_ffff_ffff;
    }
    if bits == 0 {
        return 0x8000_0000_0000_0001;
    }
    if (bits >> 63) != 0 {
        bits + 1
    } else {
        bits - 1
    }
}

pub(crate) fn fp16_next_up_bits(bits: u16) -> u16 {
    if ((bits & 0x7c00) == 0x7c00 && (bits & 0x03ff) != 0) || bits == 0x7c00 {
        return bits;
    }
    if bits == 0x8000 {
        return 1;
    }
    if (bits >> 15) != 0 {
        bits - 1
    } else {
        bits + 1
    }
}

pub(crate) fn fp16_next_down_bits(bits: u16) -> u16 {
    if ((bits & 0x7c00) == 0x7c00 && (bits & 0x03ff) != 0) || bits == 0xfc00 {
        return bits;
    }
    if bits == 0 {
        return 0x8001;
    }
    if (bits >> 15) != 0 {
        bits + 1
    } else {
        bits - 1
    }
}

pub(crate) fn f64_to_f32_bits_with_fpcr(x: f64, fpcr: u32) -> u32 {
    if x.is_nan() {
        return fp_convert_nan(x.to_bits(), 8, 4) as u32;
    }
    let bits = (x as f32).to_bits();
    if x.is_infinite() {
        return bits;
    }
    let rounded = f32::from_bits(bits) as f64;
    if rounded == x {
        return bits;
    }
    match (fpcr >> 22) & 0x3 {
        0 => bits,
        1 => {
            if rounded < x {
                fp32_next_up_bits(bits)
            } else {
                bits
            }
        }
        2 => {
            if rounded > x {
                fp32_next_down_bits(bits)
            } else {
                bits
            }
        }
        _ => {
            if (x.is_sign_positive() && rounded > x) || (x.is_sign_negative() && rounded < x) {
                if x.is_sign_positive() {
                    fp32_next_down_bits(bits)
                } else {
                    fp32_next_up_bits(bits)
                }
            } else {
                bits
            }
        }
    }
}

pub(crate) fn f64_to_fp16_bits_with_fpcr(x: f64, fpcr: u32) -> u16 {
    if x.is_nan() {
        return fp_convert_nan(x.to_bits(), 8, 2) as u16;
    }
    let bits = fp16_round(x);
    if x.is_infinite() {
        return bits;
    }
    let rounded = fp16_to_f64(bits);
    if rounded == x {
        return bits;
    }
    match (fpcr >> 22) & 0x3 {
        0 => bits,
        1 => {
            if rounded < x {
                fp16_next_up_bits(bits)
            } else {
                bits
            }
        }
        2 => {
            if rounded > x {
                fp16_next_down_bits(bits)
            } else {
                bits
            }
        }
        _ => {
            if (x.is_sign_positive() && rounded > x) || (x.is_sign_negative() && rounded < x) {
                if x.is_sign_positive() {
                    fp16_next_down_bits(bits)
                } else {
                    fp16_next_up_bits(bits)
                }
            } else {
                bits
            }
        }
    }
}
