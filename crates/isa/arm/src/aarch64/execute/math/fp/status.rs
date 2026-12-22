use super::*;

pub(crate) fn fp_status_fma(esize: usize, addend: u64, op1: u64, op2: u64, result: u64) -> u32 {
    if fp_is_snan_bits(esize, addend) || fp_is_snan_bits(esize, op1) || fp_is_snan_bits(esize, op2)
    {
        return FPSR_IOC;
    }

    if fp_invalid_fma_default_nan(esize, addend, op1, op2) {
        return FPSR_IOC;
    }

    if fp_is_finite_bits(esize, addend)
        && fp_is_finite_bits(esize, op1)
        && fp_is_finite_bits(esize, op2)
    {
        if esize == 8 {
            if fp64_is_zero(op1) || fp64_is_zero(op2) {
                return 0;
            }
            if fp64_is_inf(result) {
                return FPSR_OFC | FPSR_IXC;
            }
            if fp64_is_zero(addend) {
                if fp64_mul_exact_result(op1, op2, result) {
                    return 0;
                }
                let underflow = fp64_is_tiny(result) || fp64_is_zero(result);
                return FPSR_IXC | if underflow { FPSR_UFC } else { 0 };
            }
            if fp64_fma_exact(addend, op1, op2, result) {
                return 0;
            } else {
                let underflow = fp64_is_tiny(result) || fp64_is_zero(result);
                return FPSR_IXC | if underflow { FPSR_UFC } else { 0 };
            }
        }
        let exact =
            sve_fp_to_f64(esize, addend) + sve_fp_to_f64(esize, op1) * sve_fp_to_f64(esize, op2);
        let status = fp_status_from_exact_f64(esize, exact, result);
        if status == 0
            && matches!(esize, 2 | 4)
            && !fp_is_zero_bits(esize, op1)
            && !fp_is_zero_bits(esize, op2)
            && fp_value_eq_bits(esize, result, addend)
        {
            fp_status_assume_inexact(esize, result)
        } else if status == 0
            && matches!(esize, 2 | 4)
            && !fp_is_zero_bits(esize, addend)
            && !fp_is_zero_bits(esize, op1)
            && !fp_is_zero_bits(esize, op2)
            && fp_value_eq_bits(esize, result, fp_mul_bits_for_status(esize, op1, op2))
        {
            fp_status_assume_inexact(esize, result)
        } else {
            status
        }
    } else {
        0
    }
}

/// Whether one factor is an infinity and the other a zero. FPMulAdd then returns
/// the default NaN, even if the addend is a quiet NaN.
pub(crate) fn fp_is_invalid_product(esize: usize, op1: u64, op2: u64) -> bool {
    (fp_is_zero_bits(esize, op1) && fp_is_inf_bits(esize, op2))
        || (fp_is_inf_bits(esize, op1) && fp_is_zero_bits(esize, op2))
}

pub(crate) fn fp_invalid_fma_default_nan(esize: usize, addend: u64, op1: u64, op2: u64) -> bool {
    // A NaN factor propagates instead.
    let infinite_product = (fp_is_inf_bits(esize, op1) && !fp_is_nan_bits(esize, op2))
        || (fp_is_inf_bits(esize, op2) && !fp_is_nan_bits(esize, op1));
    let invalid_sum = fp_is_inf_bits(esize, addend)
        && infinite_product
        && (fp_sign_bit(esize, addend) != (fp_sign_bit(esize, op1) ^ fp_sign_bit(esize, op2)));
    fp_is_invalid_product(esize, op1, op2) || invalid_sum
}

pub(crate) fn fp_status_mulx(esize: usize, a: u64, b: u64, result: u64) -> u32 {
    if fp_is_snan_bits(esize, a) || fp_is_snan_bits(esize, b) {
        return FPSR_IOC;
    }
    if !fp_is_finite_bits(esize, a) || !fp_is_finite_bits(esize, b) {
        return 0;
    }
    if esize == 8 {
        if fp64_is_inf(result) {
            return FPSR_OFC | FPSR_IXC;
        }
        if fp64_mul_exact_result(a, b, result) {
            0
        } else {
            FPSR_IXC
                | if fp64_is_tiny(result) || fp64_is_zero(result) {
                    FPSR_UFC
                } else {
                    0
                }
        }
    } else {
        let exact = sve_fp_to_f64(esize, a) * sve_fp_to_f64(esize, b);
        fp_status_from_exact_f64(esize, exact, result)
    }
}

pub(crate) fn fp_status_recps_rsqrts(
    esize: usize,
    rsqrt: bool,
    a: u64,
    b: u64,
    result: u64,
) -> u32 {
    if fp_is_snan_bits(esize, a) || fp_is_snan_bits(esize, b) {
        return FPSR_IOC;
    }
    if fp_is_nan_bits(esize, a) || fp_is_nan_bits(esize, b) {
        return 0;
    }
    let inf_zero = (fp_is_zero_bits(esize, a) && fp_is_inf_bits(esize, b))
        || (fp_is_inf_bits(esize, a) && fp_is_zero_bits(esize, b));
    if inf_zero {
        return 0;
    }
    if !fp_is_finite_bits(esize, a) || !fp_is_finite_bits(esize, b) {
        return 0;
    }
    if esize == 8 {
        if fp64_is_inf(result) {
            return FPSR_OFC | FPSR_IXC;
        }
        let addend = if rsqrt {
            3.0f64.to_bits()
        } else {
            2.0f64.to_bits()
        };
        let target = if rsqrt {
            (f64::from_bits(result) * 2.0).to_bits()
        } else {
            result
        };
        if fp64_fma_exact(addend, fp_neg_bits(a, 64), b, target) {
            let product = fp_three_same_f64(FpKind::Mul, a, b, 0);
            if product != 0 && fp64_operand_lost(addend, product) {
                return FPSR_IXC;
            }
            if fp64_is_zero(product) && !fp64_is_zero(a) && !fp64_is_zero(b) {
                return FPSR_IXC;
            }
            return 0;
        }
        return FPSR_IXC;
    }
    let x = sve_fp_to_f64(esize, a);
    let y = sve_fp_to_f64(esize, b);
    let exact = if rsqrt {
        (3.0 - x * y) * 0.5
    } else {
        2.0 - x * y
    };
    let status = fp_status_from_exact_f64(esize, exact, result);
    if status == 0 && esize == 4 {
        let a32 = a as u32;
        let b32 = b as u32;
        if ((fp32_is_tiny(a32) && !fp32_is_zero(a32) && fp32_is_finite(b32) && !fp32_is_zero(b32))
            || (fp32_is_tiny(b32)
                && !fp32_is_zero(b32)
                && fp32_is_finite(a32)
                && !fp32_is_zero(a32)))
        {
            return FPSR_IXC;
        }
        let product = fp_three_same_f32(FpKind::Mul, fp_neg_bits(a, 32) as u32, b as u32, 0) as u64;
        let addend = if rsqrt {
            3.0f32.to_bits()
        } else {
            2.0f32.to_bits()
        };
        if !fp32_is_zero(product as u32) && fp32_operand_lost(addend, product as u32) {
            return FPSR_IXC;
        }
        if fp32_is_zero(product as u32) && !fp32_is_zero(a32) && !fp32_is_zero(b32) {
            return FPSR_IXC;
        }
        if !rsqrt && product == result && !fp32_is_zero(product as u32) {
            return FPSR_IXC;
        }
    }
    status
}

pub(crate) fn fp_three_same_status(
    esize: usize,
    kind: FpKind,
    a: u64,
    b: u64,
    d: u64,
    result: u64,
) -> u32 {
    use FpKind::*;
    match kind {
        Mla => fp_status_fma(esize, d, a, b, result),
        Mls => fp_status_fma(esize, d, fp_neg_bits(a, (esize * 8) as u32), b, result),
        Mulx => fp_status_mulx(esize, a, b, result),
        Recps => fp_status_recps_rsqrts(esize, false, a, b, result),
        Rsqrts => fp_status_recps_rsqrts(esize, true, a, b, result),
        CmEq => {
            if fp_is_snan_bits(esize, a) || fp_is_snan_bits(esize, b) {
                FPSR_IOC
            } else {
                0
            }
        }
        CmGe | CmGt | AcGe | AcGt => {
            if fp_is_nan_bits(esize, a) || fp_is_nan_bits(esize, b) {
                FPSR_IOC
            } else {
                0
            }
        }
        _ => fp_status_binop(esize, kind, a, b, result),
    }
}

pub(crate) fn fp_three_same_status_with_fpcr(
    esize: usize,
    kind: FpKind,
    a: u64,
    b: u64,
    d: u64,
    result: u64,
    fpcr: u32,
) -> u32 {
    use FpKind::*;
    match kind {
        Mla => fp_status_fma_with_fpcr(esize, d, a, b, result, fpcr),
        Mls => fp_status_fma_with_fpcr(
            esize,
            d,
            fp_neg_bits_with_fpcr(a, (esize * 8) as u32, fpcr),
            b,
            result,
            fpcr,
        ),
        Mulx => fp_status_mulx_with_fpcr(esize, a, b, result, fpcr),
        Recps => fp_status_recps_rsqrts_with_fpcr(esize, false, a, b, result, fpcr),
        Rsqrts => fp_status_recps_rsqrts_with_fpcr(esize, true, a, b, result, fpcr),
        CmEq => {
            let status =
                if fpcr & FPCR_AH != 0 && (fp_is_nan_bits(esize, a) || fp_is_nan_bits(esize, b)) {
                    0
                } else {
                    fp_fz_input_status(esize, a, fpcr) | fp_fz_input_status(esize, b, fpcr)
                };
            if fp_is_snan_bits(esize, a) || fp_is_snan_bits(esize, b) {
                status | FPSR_IOC
            } else {
                status
            }
        }
        CmGe | CmGt | AcGe | AcGt => {
            let status =
                if fpcr & FPCR_AH != 0 && (fp_is_nan_bits(esize, a) || fp_is_nan_bits(esize, b)) {
                    0
                } else {
                    fp_fz_input_status(esize, a, fpcr) | fp_fz_input_status(esize, b, fpcr)
                };
            if fp_is_nan_bits(esize, a) || fp_is_nan_bits(esize, b) {
                status | FPSR_IOC
            } else {
                status
            }
        }
        _ => fp_status_binop_with_fpcr(esize, kind, a, b, result, fpcr),
    }
}

pub(crate) fn fp16_three_same_status(
    u: u32,
    a_bit: u32,
    opcode: u32,
    n: u16,
    m: u16,
    r: u16,
) -> u32 {
    use FpKind::*;
    let kind = match (u, a_bit, opcode) {
        (0, 0, 0b000) => Some(MaxNm),
        (0, 1, 0b000) => Some(MinNm),
        (0, 0, 0b010) => Some(Add),
        (0, 1, 0b010) => Some(Sub),
        (0, 0, 0b011) => return fp_status_mulx(2, n as u64, m as u64, r as u64),
        (0, 0, 0b100) => {
            return if fp16_is_snan(n) || fp16_is_snan(m) {
                FPSR_IOC
            } else {
                0
            };
        }
        (1, 0, 0b100) | (1, 1, 0b100) => {
            return if fp16_is_nan(n) || fp16_is_nan(m) {
                FPSR_IOC
            } else {
                0
            };
        }
        (1, 0, 0b101) | (1, 1, 0b101) => {
            return if fp16_is_nan(n) || fp16_is_nan(m) {
                FPSR_IOC
            } else {
                0
            };
        }
        (0, 0, 0b110) => Some(Max),
        (0, 1, 0b110) => Some(Min),
        (0, 0, 0b111) => {
            return fp_status_recps_rsqrts(2, false, n as u64, m as u64, r as u64);
        }
        (0, 1, 0b111) => {
            return fp_status_recps_rsqrts(2, true, n as u64, m as u64, r as u64);
        }
        (1, 0, 0b000) => Some(MaxNmp),
        (1, 1, 0b000) => Some(MinNmp),
        (1, 0, 0b010) => Some(Addp),
        (1, 1, 0b010) => Some(Abd),
        (1, 0, 0b011) => Some(Mul),
        (1, 0, 0b110) => Some(Maxp),
        (1, 1, 0b110) => Some(Minp),
        (1, 0, 0b111) => Some(Div),
        _ => None,
    };
    kind.map_or(0, |k| fp_status_binop(2, k, n as u64, m as u64, r as u64))
}

pub(crate) fn fp_status_estimate(esize: usize, rsqrt: bool, a: u64, result: u64) -> u32 {
    if fp_is_snan_bits(esize, a) {
        return FPSR_IOC;
    }
    if fp_is_nan_bits(esize, a) {
        return 0;
    }
    if rsqrt && fp_sign_bit(esize, a) != 0 && !fp_is_zero_bits(esize, a) {
        return FPSR_IOC;
    }
    if fp_is_zero_bits(esize, a) {
        return FPSR_DZC;
    }
    if fp_is_finite_bits(esize, a) && fp_is_inf_bits(esize, result) {
        return FPSR_OFC | FPSR_IXC;
    }
    0
}

pub(crate) fn fp_status_estimate_with_fpcr(
    esize: usize,
    rsqrt: bool,
    a: u64,
    result: u64,
    fpcr: u32,
) -> u32 {
    if fpcr & FPCR_AH != 0 {
        return 0;
    }
    let a_flushed = fp_flush_input_bits_with_fpcr(a, (esize * 8) as u32, fpcr);
    fp_status_estimate(esize, rsqrt, a_flushed, result) | fp_fz_input_status(esize, a, fpcr)
}

pub(crate) fn fp16_two_reg_status(u: u32, a_bit: u32, opcode: u32, s: u16, r: u16) -> u32 {
    use TwoRegFp::*;
    let kind = match (u, a_bit, opcode) {
        (1, 1, 0b11111) => return fp_status_unop(2, Some(Fsqrt), s as u64, r as u64),
        (0, 1, 0b11101) => return fp_status_estimate(2, false, s as u64, r as u64),
        (1, 1, 0b11101) => return fp_status_estimate(2, true, s as u64, r as u64),
        (0, 1, 0b01101) => {
            return if fp16_is_snan(s) { FPSR_IOC } else { 0 };
        }
        (0, 1, 0b01100) | (0, 1, 0b01110) | (1, 1, 0b01100) | (1, 1, 0b01101) => {
            return if fp16_is_nan(s) { FPSR_IOC } else { 0 };
        }
        (0, 0, 0b11000) => Some(RintN),
        (0, 0, 0b11001) => Some(RintM),
        (0, 1, 0b11000) => Some(RintP),
        (0, 1, 0b11001) => Some(RintZ),
        (1, 0, 0b11000) => Some(RintA),
        (1, 0, 0b11001) => Some(RintX),
        (1, 1, 0b11001) => Some(RintI),
        (0, 0, 0b11010) => Some(CvtNS),
        (0, 0, 0b11011) => Some(CvtMS),
        (0, 0, 0b11100) => Some(CvtAS),
        (0, 1, 0b11010) => Some(CvtPS),
        (0, 1, 0b11011) => Some(CvtZS),
        (1, 0, 0b11010) => Some(CvtNU),
        (1, 0, 0b11011) => Some(CvtMU),
        (1, 0, 0b11100) => Some(CvtAU),
        (1, 1, 0b11010) => Some(CvtPU),
        (1, 1, 0b11011) => Some(CvtZU),
        (0, 0, 0b11101) => {
            let raw = (s as i16 as i128).unsigned_abs();
            return fp_status_int_to_fp_scaled(raw, 2, r as u64);
        }
        (1, 0, 0b11101) => return fp_status_int_to_fp_scaled(s as u128, 2, r as u64),
        _ => None,
    };
    kind.map_or(0, |k| {
        if matches!(
            k,
            CvtNS | CvtMS | CvtPS | CvtZS | CvtAS | CvtNU | CvtMU | CvtPU | CvtZU | CvtAU
        ) {
            fp_status_fp_to_int_unop(2, k, s as u64)
        } else {
            fp_status_unop(2, Some(k), s as u64, r as u64)
        }
    })
}

pub(crate) fn fp16_two_reg_status_with_fpcr(
    u: u32,
    a_bit: u32,
    opcode: u32,
    s: u16,
    r: u16,
    fpcr: u32,
) -> u32 {
    use TwoRegFp::*;
    if fpcr & FPCR_AH != 0 && matches!((u, a_bit, opcode), (0, 1, 0b11101) | (1, 1, 0b11101)) {
        return 0;
    }
    if fpcr & FPCR_FZ16 == 0 {
        return fp16_two_reg_status(u, a_bit, opcode, s, r);
    }
    let sf = fp16_flush_input_with_fpcr(s, fpcr);
    match (u, a_bit, opcode) {
        (1, 1, 0b11111) => fp_status_unop_f16(Some(Fsqrt), sf, r),
        (0, 1, 0b11101) => {
            let sf = fp16_flush_input_with_fpcr(s, fpcr);
            let raw_r = fp16_recpe(sf);
            let (_, status) = fp16_flush_output_status_with_fpcr(
                raw_r,
                fp_status_estimate_with_fpcr(2, false, s as u64, raw_r as u64, fpcr),
                fpcr,
            );
            status
        }
        (1, 1, 0b11101) => {
            let sf = fp16_flush_input_with_fpcr(s, fpcr);
            let raw_r = fp16_rsqrte(sf);
            let (_, status) = fp16_flush_output_status_with_fpcr(
                raw_r,
                fp_status_estimate_with_fpcr(2, true, s as u64, raw_r as u64, fpcr),
                fpcr,
            );
            status
        }
        (0, 0, 0b11101) => {
            let raw = (s as i16 as i128).unsigned_abs();
            let raw_r = int_to_fp16_bits_with_fpcr(raw, (s as i16) < 0, fpcr);
            let (_, status) = fp16_int_to_fp_output_status_with_fpcr(
                raw,
                raw_r,
                fp_status_int_to_fp_scaled(raw, 2, raw_r as u64),
                fpcr,
            );
            status
        }
        (1, 0, 0b11101) => {
            let raw_r = int_to_fp16_bits_with_fpcr(s as u128, false, fpcr);
            let (_, status) = fp16_int_to_fp_output_status_with_fpcr(
                s as u128,
                raw_r,
                fp_status_int_to_fp_scaled(s as u128, 2, raw_r as u64),
                fpcr,
            );
            status
        }
        _ => fp16_two_reg_status(u, a_bit, opcode, sf, r),
    }
}

pub(crate) fn fp_status_cvt_precision(
    src: u64,
    src_prec: usize,
    dst_prec: usize,
    result: u64,
) -> u32 {
    let snan = match src_prec {
        2 => fp16_is_snan(src as u16),
        4 => is_snan32(src as u32),
        _ => is_snan64(src),
    };
    if snan {
        return FPSR_IOC;
    }
    let is_nan = match src_prec {
        2 => fp16_is_nan(src as u16),
        4 => is_nan32(src as u32),
        _ => is_nan64(src),
    };
    if is_nan {
        return 0;
    }
    let exact = match src_prec {
        2 => fp16_to_f64(src as u16),
        4 => f32::from_bits(src as u32) as f64,
        _ => f64::from_bits(src),
    };
    if dst_prec == 8 {
        0
    } else {
        fp_status_from_exact_f64(dst_prec, exact, result)
    }
}

pub(crate) fn fp_fz_cvt_output(
    src: u64,
    src_prec: usize,
    dst_prec: usize,
    result: u64,
    round_odd: bool,
    fpcr: u32,
) -> Option<(u64, u32)> {
    if fpcr & FPCR_FZ == 0 || !matches!(dst_prec, 4 | 8) || !fp_is_zero_bits(dst_prec, result) {
        return None;
    }

    let raw = fp_cvt_elem_raw(src, src_prec, dst_prec, round_odd, fpcr);
    if !fp_is_tiny_bits(dst_prec, raw) {
        return None;
    }

    Some((raw, FPSR_UFC))
}

pub(crate) fn fp_status_cvt_precision_with_fpcr(
    src: u64,
    src_prec: usize,
    dst_prec: usize,
    result: u64,
    fpcr: u32,
) -> u32 {
    fp_status_cvt_precision_with_fpcr_rounding(src, src_prec, dst_prec, result, false, fpcr)
}

pub(crate) fn fp_status_bfcvt(src: u32, result: u16) -> u32 {
    if is_snan32(src) {
        return FPSR_IOC;
    }
    if is_nan32(src) || fp32_is_inf(src) || (src & 0xFFFF) == 0 {
        return 0;
    }

    let result_abs = result & 0x7FFF;
    if result_abs == 0x7F80 {
        FPSR_OFC | FPSR_IXC
    } else if (result_abs & 0x7F80) == 0 {
        FPSR_UFC | FPSR_IXC
    } else {
        FPSR_IXC
    }
}

pub(crate) fn fp_status_bfcvt_with_fpcr(src: u32, result: u16, fpcr: u32) -> u32 {
    if fpcr & FPCR_AH != 0 {
        return 0;
    }
    fp_status_bfcvt(fp32_flush_input_with_fpcr(src, fpcr), result)
        | fp_fz_input_status(4, src as u64, fpcr)
}

pub(crate) fn fp_invalid_binop_f32(kind: FpKind, a: u32, b: u32) -> bool {
    use FpKind::*;
    if is_snan32(a) || is_snan32(b) {
        return true;
    }
    match kind {
        Add | Addp => fp32_is_inf(a) && fp32_is_inf(b) && ((a ^ b) >> 31) != 0,
        Sub | Abd => fp32_is_inf(a) && fp32_is_inf(b) && ((a ^ b) >> 31) == 0,
        Mul | Mla | Mls => {
            (fp32_is_zero(a) && fp32_is_inf(b)) || (fp32_is_inf(a) && fp32_is_zero(b))
        }
        Div => (fp32_is_zero(a) && fp32_is_zero(b)) || (fp32_is_inf(a) && fp32_is_inf(b)),
        Max | Maxp | Min | Minp | MaxNm | MaxNmp | MinNm | MinNmp => false,
        _ => false,
    }
}

pub(crate) fn fp_invalid_binop_f64(kind: FpKind, a: u64, b: u64) -> bool {
    use FpKind::*;
    if is_snan64(a) || is_snan64(b) {
        return true;
    }
    match kind {
        Add | Addp => fp64_is_inf(a) && fp64_is_inf(b) && ((a ^ b) >> 63) != 0,
        Sub | Abd => fp64_is_inf(a) && fp64_is_inf(b) && ((a ^ b) >> 63) == 0,
        Mul | Mla | Mls => {
            (fp64_is_zero(a) && fp64_is_inf(b)) || (fp64_is_inf(a) && fp64_is_zero(b))
        }
        Div => (fp64_is_zero(a) && fp64_is_zero(b)) || (fp64_is_inf(a) && fp64_is_inf(b)),
        Max | Maxp | Min | Minp | MaxNm | MaxNmp | MinNm | MinNmp => false,
        _ => false,
    }
}

pub(crate) fn fp_status_binop_f32(kind: FpKind, a: u32, b: u32, result: u32) -> u32 {
    use FpKind::*;
    if !matches!(
        kind,
        Add | Sub
            | Mul
            | Div
            | Addp
            | Abd
            | Max
            | Maxp
            | Min
            | Minp
            | MaxNm
            | MaxNmp
            | MinNm
            | MinNmp
    ) {
        return 0;
    }

    if fp_invalid_binop_f32(kind, a, b) {
        return FPSR_IOC;
    }

    if matches!(kind, Div) && fp32_is_zero(b) && !fp32_is_zero(a) && fp32_is_finite(a) {
        return FPSR_DZC;
    }

    if !matches!(kind, Add | Sub | Mul | Div | Addp | Abd)
        || !fp32_is_finite(a)
        || !fp32_is_finite(b)
    {
        return 0;
    }

    let mut status = 0;
    if fp32_is_inf(result) {
        return FPSR_OFC | FPSR_IXC;
    }

    let x = f32::from_bits(a) as f64;
    let y = f32::from_bits(b) as f64;
    let exact = match kind {
        Add | Addp => x + y,
        Sub => x - y,
        Mul => x * y,
        Div => x / y,
        Abd => (x - y).abs(),
        _ => return 0,
    };
    let rounded = f32::from_bits(result) as f64;
    if exact != rounded {
        status |= FPSR_IXC;
        if fp32_is_tiny(result) || (fp32_is_zero(result) && exact != 0.0) {
            status |= FPSR_UFC;
        }
    } else if matches!(kind, Add | Addp | Sub | Abd) {
        let r = f32::from_bits(result);
        let x = f32::from_bits(a);
        let y = f32::from_bits(b);
        let y_effectively_lost = r == x && fp32_operand_lost(a, b);
        let x_effectively_lost = matches!(kind, Add | Addp) && r == y && fp32_operand_lost(b, a);
        let subtrahend_lost = matches!(kind, Sub | Abd) && r == x.abs() && fp32_operand_lost(a, b);
        let minuend_lost = matches!(kind, Abd) && r == y.abs() && fp32_operand_lost(b, a);
        let subtract_minuend_lost = matches!(kind, Sub)
            && fp32_operand_lost(b, a)
            && result == (-f32::from_bits(b)).to_bits();
        if y_effectively_lost
            || x_effectively_lost
            || subtrahend_lost
            || minuend_lost
            || subtract_minuend_lost
        {
            status |= FPSR_IXC;
        }
    }
    status
}

pub(crate) fn fp_status_binop_f64(kind: FpKind, a: u64, b: u64, result: u64) -> u32 {
    use FpKind::*;
    if !matches!(
        kind,
        Add | Sub
            | Mul
            | Div
            | Addp
            | Abd
            | Max
            | Maxp
            | Min
            | Minp
            | MaxNm
            | MaxNmp
            | MinNm
            | MinNmp
    ) {
        return 0;
    }

    if fp_invalid_binop_f64(kind, a, b) {
        return FPSR_IOC;
    }

    if matches!(kind, Div) && fp64_is_zero(b) && !fp64_is_zero(a) && fp64_is_finite(a) {
        return FPSR_DZC;
    }

    if !matches!(kind, Add | Sub | Mul | Div | Addp | Abd)
        || !fp64_is_finite(a)
        || !fp64_is_finite(b)
    {
        return 0;
    }

    if fp64_is_inf(result) {
        return FPSR_OFC | FPSR_IXC;
    }

    if matches!(kind, Mul | Div) {
        // A quotient is exact if its product with the divisor is the dividend.
        let exact = if matches!(kind, Mul) {
            fp64_mul_exact_result(a, b, result)
        } else {
            fp64_mul_exact_result(result, b, a)
        };
        if exact {
            return 0;
        }
        let underflow = fp64_is_tiny(result) || fp64_is_zero(result);
        return FPSR_IXC | if underflow { FPSR_UFC } else { 0 };
    }

    if matches!(kind, Add | Addp | Sub | Abd) {
        if !fp64_addsub_exact(a, b, matches!(kind, Sub | Abd)) {
            return FPSR_IXC;
        }
        let r = f64::from_bits(result);
        let x = f64::from_bits(a);
        let y = f64::from_bits(b);
        let y_effectively_lost = r == x && fp64_operand_lost(a, b);
        let x_effectively_lost = matches!(kind, Add | Addp) && r == y && fp64_operand_lost(b, a);
        let subtrahend_lost = matches!(kind, Sub | Abd) && r == x.abs() && fp64_operand_lost(a, b);
        let minuend_lost = matches!(kind, Abd) && r == y.abs() && fp64_operand_lost(b, a);
        if y_effectively_lost || x_effectively_lost || subtrahend_lost || minuend_lost {
            return FPSR_IXC;
        }
    }

    0
}

pub(crate) fn fp_invalid_binop_f16(kind: FpKind, a: u16, b: u16) -> bool {
    use FpKind::*;
    if fp16_is_snan(a) || fp16_is_snan(b) {
        return true;
    }
    match kind {
        Add | Addp => fp16_is_inf(a) && fp16_is_inf(b) && ((a ^ b) >> 15) != 0,
        Sub | Abd => fp16_is_inf(a) && fp16_is_inf(b) && ((a ^ b) >> 15) == 0,
        Mul | Mla | Mls => {
            (fp16_is_zero(a) && fp16_is_inf(b)) || (fp16_is_inf(a) && fp16_is_zero(b))
        }
        Div => (fp16_is_zero(a) && fp16_is_zero(b)) || (fp16_is_inf(a) && fp16_is_inf(b)),
        Max | Maxp | Min | Minp | MaxNm | MaxNmp | MinNm | MinNmp => false,
        _ => false,
    }
}

pub(crate) fn fp_status_binop_f16(kind: FpKind, a: u16, b: u16, result: u16) -> u32 {
    use FpKind::*;
    if !matches!(
        kind,
        Add | Sub
            | Mul
            | Div
            | Addp
            | Abd
            | Max
            | Maxp
            | Min
            | Minp
            | MaxNm
            | MaxNmp
            | MinNm
            | MinNmp
    ) {
        return 0;
    }

    if fp_invalid_binop_f16(kind, a, b) {
        return FPSR_IOC;
    }

    if matches!(kind, Div) && fp16_is_zero(b) && !fp16_is_zero(a) && fp16_abs_bits(a) < 0x7c00 {
        return FPSR_DZC;
    }

    if !matches!(kind, Add | Sub | Mul | Div | Addp | Abd)
        || fp16_abs_bits(a) >= 0x7c00
        || fp16_abs_bits(b) >= 0x7c00
    {
        return 0;
    }

    let x = fp16_to_f64(a);
    let y = fp16_to_f64(b);
    let exact = match kind {
        Add | Addp => x + y,
        Sub => x - y,
        Mul => x * y,
        Div => x / y,
        Abd => (x - y).abs(),
        _ => return 0,
    };
    fp_status_from_exact_f64(2, exact, result as u64)
}

pub(crate) fn fp_status_binop(esize: usize, kind: FpKind, a: u64, b: u64, result: u64) -> u32 {
    match esize {
        2 => fp_status_binop_f16(kind, a as u16, b as u16, result as u16),
        4 => fp_status_binop_f32(kind, a as u32, b as u32, result as u32),
        _ => fp_status_binop_f64(kind, a, b, result),
    }
}

pub(crate) fn fp_fz_binop_output(
    esize: usize,
    kind: FpKind,
    a: u64,
    b: u64,
    result: u64,
    fpcr: u32,
) -> Option<(u64, u32)> {
    if fpcr & FPCR_FZ == 0
        || !fp_is_zero_bits(esize, result)
        || !matches!(
            kind,
            FpKind::Add | FpKind::Addp | FpKind::Sub | FpKind::Mul | FpKind::Div | FpKind::Abd
        )
    {
        return None;
    }

    let raw = match esize {
        4 => fp_three_same_f32(kind, a as u32, b as u32, 0) as u64,
        8 => fp_three_same_f64(kind, a, b, 0),
        _ => return None,
    };
    if !fp_is_tiny_bits(esize, raw) {
        return None;
    }

    Some((raw, FPSR_UFC))
}

pub(crate) fn fp_fz_fma_output(
    esize: usize,
    addend: u64,
    op1: u64,
    op2: u64,
    result: u64,
    fpcr: u32,
) -> Option<(u64, u32)> {
    if fpcr & FPCR_FZ == 0 || !fp_is_zero_bits(esize, result) {
        return None;
    }

    let raw = fp_muladd_bits(addend, op1, op2, (esize * 8) as u32);
    if !fp_is_tiny_bits(esize, raw) {
        return None;
    }

    Some((raw, FPSR_UFC))
}

pub(crate) fn fp_status_unop_f32(kind: Option<TwoRegFp>, a: u32, result: u32) -> u32 {
    match kind {
        Some(TwoRegFp::Fsqrt) => {
            if is_snan32(a) || (a & 0x8000_0000) != 0 && fp32_abs(a) != 0 && !is_nan32(a) {
                return FPSR_IOC;
            }
            if fp32_is_finite(a) && a & 0x8000_0000 == 0 {
                let exact = (f32::from_bits(a) as f64).sqrt();
                let rounded = f32::from_bits(result) as f64;
                if exact != rounded {
                    return FPSR_IXC;
                }
            }
            0
        }
        Some(
            TwoRegFp::RintN
            | TwoRegFp::RintP
            | TwoRegFp::RintM
            | TwoRegFp::RintZ
            | TwoRegFp::RintA
            | TwoRegFp::RintX
            | TwoRegFp::RintI,
        ) => {
            if is_snan32(a) {
                return FPSR_IOC;
            }
            if !matches!(kind, Some(TwoRegFp::RintX)) {
                return 0;
            }
            let x = f32::from_bits(a);
            if x.is_finite() && x.fract() != 0.0 {
                FPSR_IXC
            } else {
                0
            }
        }
        Some(TwoRegFp::CmEq) => {
            if is_snan32(a) {
                FPSR_IOC
            } else {
                0
            }
        }
        Some(TwoRegFp::CmGt | TwoRegFp::CmGe | TwoRegFp::CmLe | TwoRegFp::CmLt) => {
            if is_nan32(a) {
                FPSR_IOC
            } else {
                0
            }
        }
        _ => 0,
    }
}

pub(crate) fn fp_status_unop_f64(kind: Option<TwoRegFp>, a: u64, result: u64) -> u32 {
    match kind {
        Some(TwoRegFp::Fsqrt) => {
            if is_snan64(a) || (a & 0x8000_0000_0000_0000) != 0 && fp64_abs(a) != 0 && !is_nan64(a)
            {
                return FPSR_IOC;
            }
            if fp64_is_finite(a) && a & 0x8000_0000_0000_0000 == 0 {
                if !fp64_sqrt_exact(a) {
                    return FPSR_IXC;
                }
            }
            0
        }
        Some(
            TwoRegFp::RintN
            | TwoRegFp::RintP
            | TwoRegFp::RintM
            | TwoRegFp::RintZ
            | TwoRegFp::RintA
            | TwoRegFp::RintX
            | TwoRegFp::RintI,
        ) => {
            if is_snan64(a) {
                return FPSR_IOC;
            }
            if !matches!(kind, Some(TwoRegFp::RintX)) {
                return 0;
            }
            let x = f64::from_bits(a);
            if x.is_finite() && x.fract() != 0.0 {
                FPSR_IXC
            } else {
                0
            }
        }
        Some(TwoRegFp::CmEq) => {
            if is_snan64(a) {
                FPSR_IOC
            } else {
                0
            }
        }
        Some(TwoRegFp::CmGt | TwoRegFp::CmGe | TwoRegFp::CmLe | TwoRegFp::CmLt) => {
            if is_nan64(a) {
                FPSR_IOC
            } else {
                0
            }
        }
        _ => 0,
    }
}

pub(crate) fn fp_status_unop_f16(kind: Option<TwoRegFp>, a: u16, result: u16) -> u32 {
    match kind {
        Some(TwoRegFp::Fsqrt) => {
            if fp16_is_snan(a) || (a & 0x8000) != 0 && fp16_abs_bits(a) != 0 && !fp16_is_nan(a) {
                return FPSR_IOC;
            }
            if fp16_abs_bits(a) < 0x7c00 && a & 0x8000 == 0 {
                let exact = fp16_to_f64(a).sqrt();
                return fp_status_from_exact_f64(2, exact, result as u64);
            }
            0
        }
        Some(
            TwoRegFp::RintN
            | TwoRegFp::RintP
            | TwoRegFp::RintM
            | TwoRegFp::RintZ
            | TwoRegFp::RintA
            | TwoRegFp::RintX
            | TwoRegFp::RintI,
        ) => {
            if fp16_is_snan(a) {
                return FPSR_IOC;
            }
            if !matches!(kind, Some(TwoRegFp::RintX)) {
                return 0;
            }
            let x = fp16_to_f64(a);
            if x.is_finite() && x.fract() != 0.0 {
                FPSR_IXC
            } else {
                0
            }
        }
        Some(TwoRegFp::CmEq) => {
            if fp16_is_snan(a) {
                FPSR_IOC
            } else {
                0
            }
        }
        Some(TwoRegFp::CmGt | TwoRegFp::CmGe | TwoRegFp::CmLe | TwoRegFp::CmLt) => {
            if fp16_is_nan(a) { FPSR_IOC } else { 0 }
        }
        _ => 0,
    }
}

pub(crate) fn fp_status_unop(esize: usize, kind: Option<TwoRegFp>, a: u64, result: u64) -> u32 {
    match esize {
        2 => fp_status_unop_f16(kind, a as u16, result as u16),
        4 => fp_status_unop_f32(kind, a as u32, result as u32),
        _ => fp_status_unop_f64(kind, a, result),
    }
}

pub(crate) fn fp_status_unop_with_fpcr(
    esize: usize,
    kind: Option<TwoRegFp>,
    a: u64,
    result: u64,
    fpcr: u32,
) -> u32 {
    if matches!(
        kind,
        Some(TwoRegFp::CmGt | TwoRegFp::CmGe | TwoRegFp::CmEq | TwoRegFp::CmLe | TwoRegFp::CmLt)
    ) {
        return fp_status_unop(esize, kind, a, result) | fp_fz_input_status(esize, a, fpcr);
    }
    if fpcr & FPCR_AH != 0 && matches!(kind, Some(TwoRegFp::Fsqrt)) {
        let status = fp_status_unop(esize, kind, a, result);
        let input_status = fp_fz_input_status(esize, a, fpcr);
        return if status & FPSR_IOC != 0 {
            status
        } else {
            status | input_status
        };
    }
    if fp_input_flush_enabled(esize, fpcr)
        && matches!(
            kind,
            Some(
                TwoRegFp::Fsqrt
                    | TwoRegFp::RintN
                    | TwoRegFp::RintP
                    | TwoRegFp::RintM
                    | TwoRegFp::RintZ
                    | TwoRegFp::RintA
                    | TwoRegFp::RintX
                    | TwoRegFp::RintI
            )
        )
    {
        match esize {
            2 => {
                return fp_status_unop_f16(
                    kind,
                    fp16_flush_input_with_fpcr(a as u16, fpcr),
                    result as u16,
                ) | fp_fz_input_status(esize, a, fpcr);
            }
            4 => {
                return fp_status_unop_f32(
                    kind,
                    fp32_flush_input_with_fpcr(a as u32, fpcr),
                    result as u32,
                ) | fp_fz_input_status(esize, a, fpcr);
            }
            8 => {
                return fp_status_unop_f64(kind, fp64_flush_input_with_fpcr(a, fpcr), result)
                    | fp_fz_input_status(esize, a, fpcr);
            }
            _ => {}
        }
    }
    fp_status_unop(esize, kind, a, result)
}

pub(crate) fn fp_status_fp_to_int_unop(esize: usize, kind: TwoRegFp, a: u64) -> u32 {
    use TwoRegFp::*;
    let signed = matches!(kind, CvtNS | CvtMS | CvtPS | CvtZS | CvtAS);
    if !signed && !matches!(kind, CvtNU | CvtMU | CvtPU | CvtZU | CvtAU) {
        return 0;
    }
    let input = sve_fp_to_f64(esize, a);
    let rounded = match kind {
        CvtNS | CvtNU => input.round_ties_even(),
        CvtMS | CvtMU => input.floor(),
        CvtPS | CvtPU => input.ceil(),
        CvtZS | CvtZU => input.trunc(),
        CvtAS | CvtAU => input.round(),
        _ => unreachable!(),
    };
    fp_to_int_rounded_status(input, rounded, signed, (esize * 8) as u32)
}

pub(crate) fn fp_status_fp_to_int_unop_with_fpcr(
    esize: usize,
    kind: TwoRegFp,
    a: u64,
    fpcr: u32,
) -> u32 {
    use TwoRegFp::*;
    if fp_input_flush_enabled(esize, fpcr)
        && matches!(
            kind,
            CvtNS | CvtMS | CvtPS | CvtZS | CvtAS | CvtNU | CvtMU | CvtPU | CvtZU | CvtAU
        )
    {
        return fp_status_fp_to_int_unop(
            esize,
            kind,
            fp_flush_input_bits_with_fpcr(a, (esize * 8) as u32, fpcr),
        ) | fp_fz_input_status(esize, a, fpcr);
    }
    fp_status_fp_to_int_unop(esize, kind, a)
}
