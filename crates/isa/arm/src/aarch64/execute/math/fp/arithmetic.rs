use super::*;

/// ARM FPProcessNaNs for two f32 operands (FPCR.DN=0): a signaling NaN is
/// quieted (sign+payload preserved), a quiet NaN is returned as-is; sNaN takes
/// priority, then operand order.
pub(crate) fn fp32_nan2(a: u32, b: u32) -> Option<u32> {
    if is_snan32(a) {
        Some(a | 0x0040_0000)
    } else if is_snan32(b) {
        Some(b | 0x0040_0000)
    } else if is_nan32(a) {
        Some(a)
    } else if is_nan32(b) {
        Some(b)
    } else {
        None
    }
}

pub(crate) fn fp32_ah_nan2(a: u32, b: u32) -> Option<u32> {
    if is_nan32(a) {
        Some(if is_snan32(a) { a | 0x0040_0000 } else { a })
    } else if is_nan32(b) {
        Some(if is_snan32(b) { b | 0x0040_0000 } else { b })
    } else {
        None
    }
}

/// FPProcessNaNs over three f32 operands (for the fused multiply-add forms),
/// processed in (addend, op1, op2) order as ARM FPMulAdd does.
pub(crate) fn fp32_nan3(a: u32, b: u32, c: u32) -> Option<u32> {
    for &x in &[a, b, c] {
        if is_snan32(x) {
            return Some(x | 0x0040_0000);
        }
    }
    for &x in &[a, b, c] {
        if is_nan32(x) {
            return Some(x);
        }
    }
    None
}

pub(crate) fn fp32_ah_nan3(a: u32, b: u32, c: u32) -> Option<u32> {
    for &x in &[a, b, c] {
        if is_nan32(x) {
            return Some(if is_snan32(x) { x | 0x0040_0000 } else { x });
        }
    }
    None
}

#[inline]
pub(crate) fn fp32_ah_invalid_default_nan(result: u32, fpcr: u32) -> u32 {
    fp_ah_invalid_default_nan(4, result as u64, fpcr) as u32
}

#[inline]
pub(crate) fn fp_ah_invalid_default_nan(esize: usize, result: u64, fpcr: u32) -> u64 {
    if fpcr & FPCR_AH == 0 {
        return result;
    }
    match esize {
        2 if result == 0x7e00 => 0xfe00,
        4 if result == 0x7fc0_0000 => 0xffc0_0000,
        8 if result == 0x7ff8_0000_0000_0000 => 0xfff8_0000_0000_0000,
        _ => result,
    }
}

/// `result`, or the default NaN if it is a NaN and FPCR.DN is set. FPDefaultNaN
/// takes the sign from FPCR.AH.
#[inline]
pub(crate) fn fp_default_nan_with_fpcr(esize: usize, result: u64, fpcr: u32) -> u64 {
    if fpcr & FPCR_DN == 0 || !fp_is_nan_bits(esize, result) {
        return result;
    }
    let positive = match esize {
        2 => 0x7e00,
        4 => 0x7fc0_0000,
        _ => 0x7ff8_0000_0000_0000,
    };
    fp_ah_invalid_default_nan(esize, positive, fpcr)
}

/// [`fp_default_nan_with_fpcr`] for the result of `kind`. Comparisons give masks,
/// and FPMax and FPMin with FPCR.AH return their second operand unchanged.
pub(crate) fn fp_binop_default_nan(kind: FpKind, esize: usize, result: u64, fpcr: u32) -> u64 {
    use FpKind::*;
    match kind {
        CmEq | CmGe | CmGt | AcGe | AcGt => result,
        Max | Maxp | Min | Minp if fpcr & FPCR_AH != 0 => result,
        _ => fp_default_nan_with_fpcr(esize, result, fpcr),
    }
}

pub(crate) fn fp64_nan2(a: u64, b: u64) -> Option<u64> {
    if is_snan64(a) {
        Some(a | 0x0008_0000_0000_0000)
    } else if is_snan64(b) {
        Some(b | 0x0008_0000_0000_0000)
    } else if is_nan64(a) {
        Some(a)
    } else if is_nan64(b) {
        Some(b)
    } else {
        None
    }
}

pub(crate) fn fp64_ah_nan2(a: u64, b: u64) -> Option<u64> {
    if is_nan64(a) {
        Some(if is_snan64(a) {
            a | 0x0008_0000_0000_0000
        } else {
            a
        })
    } else if is_nan64(b) {
        Some(if is_snan64(b) {
            b | 0x0008_0000_0000_0000
        } else {
            b
        })
    } else {
        None
    }
}

pub(crate) fn fp64_nan3(a: u64, b: u64, c: u64) -> Option<u64> {
    for &x in &[a, b, c] {
        if is_snan64(x) {
            return Some(x | 0x0008_0000_0000_0000);
        }
    }
    for &x in &[a, b, c] {
        if is_nan64(x) {
            return Some(x);
        }
    }
    None
}

pub(crate) fn fp64_ah_nan3(a: u64, b: u64, c: u64) -> Option<u64> {
    for &x in &[a, b, c] {
        if is_nan64(x) {
            return Some(if is_snan64(x) {
                x | 0x0008_0000_0000_0000
            } else {
                x
            });
        }
    }
    None
}

pub(crate) fn fp_three_same_f32(kind: FpKind, a: u32, b: u32, d: u32) -> u32 {
    use FpKind::*;
    // ARM NaN handling (FPCR.DN=0, the qemu-user default): a NaN input
    // propagates quieted; an invalid operation on non-NaN inputs yields the
    // default NaN 0x7FC00000 (native x86 arithmetic would give 0xFFC00000).
    match kind {
        Mla | Mls if !is_snan32(d) && fp_is_invalid_product(4, a.into(), b.into()) => {
            return 0x7FC0_0000;
        }
        // FABD = FPAbs(FPSub(a,b)): a propagated NaN has its sign cleared.
        Abd => {
            if let Some(n) = fp32_nan2(a, b) {
                return n & 0x7FFF_FFFF;
            }
        }
        Add | Sub | Mul | Div | Mulx | Addp | Max | Maxp | Min | Minp => {
            if let Some(n) = fp32_nan2(a, b) {
                return n;
            }
        }
        Mla => {
            if let Some(n) = fp32_nan3(d, a, b) {
                return n;
            }
        }
        // FMLS negates op1 (a) before the fused multiply-add, flipping its NaN
        // sign for propagation.
        Mls => {
            if let Some(n) = fp32_nan3(d, a ^ 0x8000_0000, b) {
                return n;
            }
        }
        MaxNm | MaxNmp | MinNm | MinNmp => {
            // sNaN propagates (quieted); a lone qNaN loses to the number below.
            if is_snan32(a) {
                return a | 0x0040_0000;
            }
            if is_snan32(b) {
                return b | 0x0040_0000;
            }
        }
        // Recps/Rsqrts delegate to sve_recps/sve_rsqrts (fused + FPNeg-first NaN).
        _ => {}
    }
    let x = f32::from_bits(a);
    let y = f32::from_bits(b);
    let acc = f32::from_bits(d);
    let mask = |c: bool| if c { u32::MAX } else { 0 };
    let canon = |r: f32| -> u32 { if r.is_nan() { 0x7FC0_0000 } else { r.to_bits() } };
    let inf0 = |p: f32, q: f32| (p.is_infinite() && q == 0.0) || (p == 0.0 && q.is_infinite());
    match kind {
        Add => canon(x + y),
        Sub => canon(x - y),
        Mul => canon(x * y),
        Div => canon(x / y),
        Mulx => {
            if inf0(x, y) {
                // FMULX(inf,0)=+/-2.0 with sign = sign(x) XOR sign(y).
                let neg = x.is_sign_negative() ^ y.is_sign_negative();
                (if neg { -2.0f32 } else { 2.0f32 }).to_bits()
            } else {
                canon(x * y)
            }
        }
        Mla => canon(x.mul_add(y, acc)),
        Mls => canon((-x).mul_add(y, acc)),
        Max | Maxp => fp_max_f32(x, y).to_bits(),
        Min | Minp => fp_min_f32(x, y).to_bits(),
        MaxNm | MaxNmp => {
            let (aq, bq) = (is_nan32(a), is_nan32(b));
            if aq && bq {
                a
            } else if aq {
                b
            } else if bq {
                a
            } else {
                fp_max_f32(x, y).to_bits()
            }
        }
        MinNm | MinNmp => {
            let (aq, bq) = (is_nan32(a), is_nan32(b));
            if aq && bq {
                a
            } else if aq {
                b
            } else if bq {
                a
            } else {
                fp_min_f32(x, y).to_bits()
            }
        }
        CmEq => mask(x == y),
        CmGe => mask(x >= y),
        CmGt => mask(x > y),
        AcGe => mask(x.abs() >= y.abs()),
        AcGt => mask(x.abs() > y.abs()),
        Abd => canon((x - y).abs()),
        Recps => sve_recps(4, a as u64, b as u64) as u32,
        Rsqrts => sve_rsqrts(4, a as u64, b as u64) as u32,
        Addp => canon(x + y),
    }
}

pub(crate) fn fp_three_same_f32_with_fpcr(kind: FpKind, a: u32, b: u32, d: u32, fpcr: u32) -> u32 {
    let result = three_same_f32_with_operand_nan(kind, a, b, d, fpcr);
    fp_binop_default_nan(kind, 4, result.into(), fpcr) as u32
}

/// The result with the NaN of an operand if FPCR.DN is clear.
fn three_same_f32_with_operand_nan(kind: FpKind, a: u32, b: u32, d: u32, fpcr: u32) -> u32 {
    use FpKind::*;
    let operands = [a, b, d].map(u64::from);
    if let Some(result) = controlled_arithmetic(4, kind, operands, fpcr) {
        return result as u32;
    }
    let flush_output = |r| fp32_flush_output_with_fpcr(r, fpcr);
    let (a, b, d) = if fpcr & (FPCR_FIZ | FPCR_FZ) != 0 {
        match kind {
            Add | Addp | Sub | Mul | Div | Mulx | Abd | Max | Maxp | MaxNm | MaxNmp | Min
            | Minp | MinNm | MinNmp | Recps | Rsqrts | CmEq | CmGe | CmGt | AcGe | AcGt => (
                fp32_flush_input_with_fpcr(a, fpcr),
                fp32_flush_input_with_fpcr(b, fpcr),
                d,
            ),
            Mla | Mls => (
                fp32_flush_input_with_fpcr(a, fpcr),
                fp32_flush_input_with_fpcr(b, fpcr),
                fp32_flush_input_with_fpcr(d, fpcr),
            ),
            _ => (a, b, d),
        }
    } else {
        (a, b, d)
    };
    if fpcr & FPCR_AH != 0 && matches!(kind, Mla | Mls) {
        if let Some(n) = fp32_ah_nan3(d, a, b) {
            return flush_output(n);
        }
    }
    if fpcr & FPCR_AH != 0
        && matches!(
            kind,
            Add | Addp | Sub | Mul | Div | Mulx | Abd | Recps | Rsqrts
        )
    {
        if let Some(n) = fp32_ah_nan2(a, b) {
            return flush_output(n);
        }
    }
    if fpcr & FPCR_AH != 0 && matches!(kind, Max | Min) {
        if let Some(n) = fp32_ah_nan_number(a, b) {
            return flush_output(n);
        }
    }
    if (fpcr >> 22) & 0x3 == 0
        || !matches!(
            kind,
            Add | Addp | Sub | Mul | Div | Mulx | Mla | Mls | Recps | Rsqrts
        )
    {
        return flush_output(fp32_ah_invalid_default_nan(
            fp_three_same_f32(kind, a, b, d),
            fpcr,
        ));
    }

    let x = f32::from_bits(a);
    let y = f32::from_bits(b);
    let acc = f32::from_bits(d);
    if matches!(kind, Mla | Mls) {
        if !x.is_finite() || !y.is_finite() || !acc.is_finite() {
            return flush_output(fp32_ah_invalid_default_nan(
                fp_three_same_f32(kind, a, b, d),
                fpcr,
            ));
        }
        let lhs = if matches!(kind, Mls) { -x } else { x };
        return flush_output(f64_to_f32_bits_with_fpcr(
            lhs as f64 * y as f64 + acc as f64,
            fpcr,
        ));
    }
    if matches!(kind, Recps | Rsqrts) {
        if !x.is_finite() || !y.is_finite() {
            return flush_output(fp_three_same_f32(kind, a, b, d));
        }
        let rsqrt = matches!(kind, Rsqrts);
        return flush_output(fp_narrow_step(4, rsqrt, a.into(), b.into(), fpcr) as u32);
    }
    if !x.is_finite() || !y.is_finite() {
        return flush_output(fp32_ah_invalid_default_nan(
            fp_three_same_f32(kind, a, b, d),
            fpcr,
        ));
    }

    let exact = match kind {
        Add | Addp => x as f64 + y as f64,
        Sub => x as f64 - y as f64,
        Div => x as f64 / y as f64,
        Mul | Mulx => x as f64 * y as f64,
        _ => unreachable!(),
    };
    if exact == 0.0
        && matches!(kind, Add | Addp | Sub)
        && fp_addsub_cancelled_zero_rounds_negative(
            a as u64,
            b as u64,
            matches!(kind, Sub),
            32,
            fpcr,
        )
    {
        return flush_output(0x8000_0000);
    }
    flush_output(f64_to_f32_bits_with_fpcr(exact, fpcr))
}

pub(crate) fn fp64_exact_cmp_to_nearest(
    terms: &[(i128, i32)],
    nearest: u64,
) -> Option<(std::cmp::Ordering, bool)> {
    let exact_sign = scaled_i128_terms_sign(terms);
    if exact_sign == std::cmp::Ordering::Equal {
        return Some((std::cmp::Ordering::Equal, false));
    }
    let exact_negative = exact_sign == std::cmp::Ordering::Less;
    if fp64_is_inf(nearest) {
        let cmp = if (nearest >> 63) != 0 {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Less
        };
        return Some((cmp, exact_negative));
    }
    if fp64_is_zero(nearest) {
        return Some((exact_sign, exact_negative));
    }
    let (nearest_mant, nearest_exp) = fp64_signed_mant_exp(nearest)?;
    let mut cmp_terms = Vec::with_capacity(terms.len() + 1);
    cmp_terms.extend_from_slice(terms);
    cmp_terms.push((-nearest_mant, nearest_exp));
    Some((scaled_i128_terms_sign(&cmp_terms), exact_negative))
}

pub(crate) fn fp64_adjust_nearest_with_fpcr(
    nearest: u64,
    cmp_exact_nearest: std::cmp::Ordering,
    exact_negative: bool,
    fpcr: u32,
) -> u64 {
    use std::cmp::Ordering::*;

    if cmp_exact_nearest == Equal {
        return nearest;
    }

    if fp64_is_inf(nearest) {
        let max_finite = if exact_negative {
            0xffef_ffff_ffff_ffff
        } else {
            0x7fef_ffff_ffff_ffff
        };
        return match (fpcr >> 22) & 0x3 {
            1 if exact_negative => max_finite,
            2 if !exact_negative => max_finite,
            3 => max_finite,
            _ => nearest,
        };
    }

    match (fpcr >> 22) & 0x3 {
        1 if cmp_exact_nearest == Greater => fp64_next_up_bits(nearest),
        2 if cmp_exact_nearest == Less => fp64_next_down_bits(nearest),
        3 if !exact_negative && cmp_exact_nearest == Less => fp64_next_down_bits(nearest),
        3 if exact_negative && cmp_exact_nearest == Greater => fp64_next_up_bits(nearest),
        _ => nearest,
    }
}

pub(crate) fn fp_three_same_f64_with_fpcr(kind: FpKind, a: u64, b: u64, d: u64, fpcr: u32) -> u64 {
    let result = three_same_f64_with_operand_nan(kind, a, b, d, fpcr);
    fp_binop_default_nan(kind, 8, result, fpcr)
}

/// The result with the NaN of an operand if FPCR.DN is clear.
fn three_same_f64_with_operand_nan(kind: FpKind, a: u64, b: u64, d: u64, fpcr: u32) -> u64 {
    use FpKind::*;
    if let Some(result) = controlled_arithmetic(8, kind, [a, b, d], fpcr) {
        return result;
    }
    let flush_output = |r| fp64_flush_output_with_fpcr(r, fpcr);
    let (a, b, d) = if fpcr & (FPCR_FIZ | FPCR_FZ) != 0 {
        match kind {
            Add | Addp | Sub | Mul | Div | Mulx | Abd | Max | Maxp | MaxNm | MaxNmp | Min
            | Minp | MinNm | MinNmp | Recps | Rsqrts | CmEq | CmGe | CmGt | AcGe | AcGt => (
                fp64_flush_input_with_fpcr(a, fpcr),
                fp64_flush_input_with_fpcr(b, fpcr),
                d,
            ),
            Mla | Mls => (
                fp64_flush_input_with_fpcr(a, fpcr),
                fp64_flush_input_with_fpcr(b, fpcr),
                fp64_flush_input_with_fpcr(d, fpcr),
            ),
            _ => (a, b, d),
        }
    } else {
        (a, b, d)
    };
    let nearest = if fpcr & FPCR_AH != 0 && matches!(kind, Mla | Mls) {
        fp64_ah_nan3(d, a, b).unwrap_or_else(|| fp_three_same_f64(kind, a, b, d))
    } else {
        fp_three_same_f64(kind, a, b, d)
    };
    if fpcr & FPCR_AH != 0
        && matches!(
            kind,
            Add | Addp | Sub | Mul | Div | Mulx | Abd | Recps | Rsqrts
        )
    {
        if let Some(n) = fp64_ah_nan2(a, b) {
            return flush_output(n);
        }
    }
    if fpcr & FPCR_AH != 0 && matches!(kind, Max | Min) {
        if let Some(n) = fp64_ah_nan_number(a, b) {
            return flush_output(n);
        }
    }
    let nearest = if fpcr & FPCR_AH != 0 && fp_invalid_binop_f64(kind, a, b) {
        fp_ah_invalid_default_nan(8, nearest, fpcr)
    } else {
        nearest
    };
    if (fpcr >> 22) & 0x3 == 0
        || !matches!(
            kind,
            Add | Addp | Sub | Mul | Div | Mulx | Mla | Mls | Recps | Rsqrts
        )
    {
        return flush_output(nearest);
    }

    if matches!(kind, Recps | Rsqrts) {
        return flush_output(if fp64_is_finite(a) && fp64_is_finite(b) {
            fp64_step_with_fpcr(matches!(kind, Rsqrts), a, b, fpcr)
        } else {
            nearest
        });
    }

    let signed_or_add_zero = |bits| {
        fp64_signed_mant_exp(bits)
            .or_else(|| (matches!(kind, Add | Addp | Sub) && fp64_is_zero(bits)).then_some((0, 0)))
    };
    let Some((ma, ea)) = signed_or_add_zero(a) else {
        return flush_output(nearest);
    };
    let Some((mut mb, eb)) = signed_or_add_zero(b) else {
        return flush_output(nearest);
    };
    if matches!(kind, Sub) {
        mb = -mb;
    }

    if matches!(kind, Div) {
        let exact_negative = (ma < 0) ^ (mb < 0);
        let cmp = if fp64_is_inf(nearest) {
            if (nearest >> 63) != 0 {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Less
            }
        } else if fp64_is_zero(nearest) {
            if exact_negative {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        } else {
            let Some((mn, en)) = fp64_signed_mant_exp(nearest) else {
                return flush_output(nearest);
            };
            let Some(nearest_scaled) = mn.checked_mul(mb) else {
                return flush_output(nearest);
            };
            let cmp = scaled_i128_terms_sign(&[(ma, ea), (-nearest_scaled, en + eb)]);
            if mb < 0 { cmp.reverse() } else { cmp }
        };
        return flush_output(fp64_adjust_nearest_with_fpcr(
            nearest,
            cmp,
            exact_negative,
            fpcr,
        ));
    }

    let terms = if matches!(kind, Mla | Mls) {
        let Some((md, ed)) = fp64_signed_mant_exp(d).or_else(|| fp64_is_zero(d).then_some((0, 0)))
        else {
            return flush_output(nearest);
        };
        let Some(mut product) = ma.checked_mul(mb) else {
            return flush_output(nearest);
        };
        if matches!(kind, Mls) {
            product = -product;
        }
        [(product, ea + eb), (md, ed)]
    } else if matches!(kind, Mul | Mulx) {
        let Some(product) = ma.checked_mul(mb) else {
            return flush_output(nearest);
        };
        [(product, ea + eb), (0, 0)]
    } else {
        [(ma, ea), (mb, eb)]
    };

    let Some((cmp, exact_negative)) = fp64_exact_cmp_to_nearest(&terms, nearest) else {
        return flush_output(nearest);
    };
    if cmp == std::cmp::Ordering::Equal
        && fp64_is_zero(nearest)
        && matches!(kind, Add | Addp | Sub)
        && fp_addsub_cancelled_zero_rounds_negative(a, b, matches!(kind, Sub), 64, fpcr)
    {
        return flush_output(0x8000_0000_0000_0000);
    }
    flush_output(fp64_adjust_nearest_with_fpcr(
        nearest,
        cmp,
        exact_negative,
        fpcr,
    ))
}

/// Compute one f64 element of an Advanced SIMD three-same FP operation.
pub(crate) fn fp_three_same_f64(kind: FpKind, a: u64, b: u64, d: u64) -> u64 {
    use FpKind::*;
    match kind {
        Mla | Mls if !is_snan64(d) && fp_is_invalid_product(8, a, b) => {
            return 0x7FF8_0000_0000_0000;
        }
        Abd => {
            if let Some(n) = fp64_nan2(a, b) {
                return n & 0x7FFF_FFFF_FFFF_FFFF;
            }
        }
        Add | Sub | Mul | Div | Mulx | Addp | Max | Maxp | Min | Minp => {
            if let Some(n) = fp64_nan2(a, b) {
                return n;
            }
        }
        Mla => {
            if let Some(n) = fp64_nan3(d, a, b) {
                return n;
            }
        }
        Mls => {
            if let Some(n) = fp64_nan3(d, a ^ 0x8000_0000_0000_0000, b) {
                return n;
            }
        }
        MaxNm | MaxNmp | MinNm | MinNmp => {
            if is_snan64(a) {
                return a | 0x0008_0000_0000_0000;
            }
            if is_snan64(b) {
                return b | 0x0008_0000_0000_0000;
            }
        }
        _ => {}
    }
    let x = f64::from_bits(a);
    let y = f64::from_bits(b);
    let acc = f64::from_bits(d);
    let mask = |c: bool| if c { u64::MAX } else { 0 };
    let canon = |r: f64| -> u64 {
        if r.is_nan() {
            0x7FF8_0000_0000_0000
        } else {
            r.to_bits()
        }
    };
    let inf0 = |p: f64, q: f64| (p.is_infinite() && q == 0.0) || (p == 0.0 && q.is_infinite());
    match kind {
        Add => canon(x + y),
        Sub => canon(x - y),
        Mul => canon(x * y),
        Div => canon(x / y),
        Mulx => {
            if inf0(x, y) {
                let neg = x.is_sign_negative() ^ y.is_sign_negative();
                (if neg { -2.0f64 } else { 2.0f64 }).to_bits()
            } else {
                canon(x * y)
            }
        }
        Mla => canon(x.mul_add(y, acc)),
        Mls => canon((-x).mul_add(y, acc)),
        Max | Maxp => fp_max_f64(x, y).to_bits(),
        Min | Minp => fp_min_f64(x, y).to_bits(),
        MaxNm | MaxNmp => {
            let (aq, bq) = (is_nan64(a), is_nan64(b));
            if aq && bq {
                a
            } else if aq {
                b
            } else if bq {
                a
            } else {
                fp_max_f64(x, y).to_bits()
            }
        }
        MinNm | MinNmp => {
            let (aq, bq) = (is_nan64(a), is_nan64(b));
            if aq && bq {
                a
            } else if aq {
                b
            } else if bq {
                a
            } else {
                fp_min_f64(x, y).to_bits()
            }
        }
        CmEq => mask(x == y),
        CmGe => mask(x >= y),
        CmGt => mask(x > y),
        AcGe => mask(x.abs() >= y.abs()),
        AcGt => mask(x.abs() > y.abs()),
        Abd => canon((x - y).abs()),
        Recps => sve_recps(8, a, b),
        Rsqrts => sve_rsqrts(8, a, b),
        Addp => canon(x + y),
    }
}
