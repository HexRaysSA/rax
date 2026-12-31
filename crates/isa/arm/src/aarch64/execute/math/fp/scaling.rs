use super::*;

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
