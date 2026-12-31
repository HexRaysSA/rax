//! Typed floating-point results and optional underflow trap collection.

use super::*;
use rax_smir_interpreter::interpret::{ArmFpOperation, SmirInterpreter};

/// The arithmetic operation of `kind`, if the shared rounding code covers it.
fn arithmetic_operation(kind: FpKind) -> Option<ArmFpOperation> {
    match kind {
        FpKind::Add | FpKind::Addp => Some(ArmFpOperation::Add),
        FpKind::Sub | FpKind::Abd => Some(ArmFpOperation::Subtract),
        FpKind::Mul => Some(ArmFpOperation::Multiply),
        FpKind::Div => Some(ArmFpOperation::Divide),
        _ => None,
    }
}

/// The element of `esize` bytes at the bottom of `x`. Callers may pass a whole
/// register half.
fn low_element(esize: usize, x: u64) -> u64 {
    x & (u64::MAX >> (64 - 8 * esize))
}

/// The result and the status of single and double precision arithmetic, if the
/// shared rounding code covers `kind`. FPRound decides underflow from the exact
/// value, which only that code keeps.
fn shared_arithmetic(
    esize: usize,
    kind: FpKind,
    [a, b, d]: [u64; 3],
    fpcr: u32,
) -> Option<(u64, u32)> {
    if esize == 2 {
        return None;
    }
    let double = esize == 8;
    let sign = 1 << (8 * esize - 1);
    let [a, b, d] = [a, b, d].map(|x| low_element(esize, x));
    match kind {
        FpKind::Mla => return Some(SmirInterpreter::arm_eval_fused(d, a, b, double, fpcr)),
        FpKind::Mls => {
            return Some(SmirInterpreter::arm_eval_fused(
                d,
                a ^ sign,
                b,
                double,
                fpcr,
            ));
        }
        _ => {}
    }
    // A flushed operand is a zero for `FMULX`, whose product with an infinity is
    // 2.0.
    let operand = |x| fp_flush_input_bits_with_fpcr(x, 8 * esize as u32, fpcr);
    let operation = match kind {
        FpKind::Mulx if !fp_is_invalid_product(esize, operand(a), operand(b)) => {
            ArmFpOperation::Multiply
        }
        _ => arithmetic_operation(kind)?,
    };
    let (mut result, status) = SmirInterpreter::arm_eval_arithmetic(operation, a, b, double, fpcr);
    if matches!(kind, FpKind::Abd) {
        result &= !sign;
    }
    Some((result, status))
}

/// The result of single or double precision arithmetic if FPCR selects a
/// rounding mode, default NaNs or flushing to zero. FPRound decides flushing from
/// the exact value, which the host's rounded result does not tell.
pub(crate) fn controlled_arithmetic(
    esize: usize,
    kind: FpKind,
    operands: [u64; 3],
    fpcr: u32,
) -> Option<u64> {
    const ROUNDING_MODE: u32 = 3 << 22;

    if fpcr & (FPCR_FZ | FPCR_DN | ROUNDING_MODE) == 0 {
        return None;
    }
    shared_arithmetic(esize, kind, operands, fpcr).map(|(result, _)| result)
}

/// The result and the status of FPConvert between two different precisions, given
/// in bytes. The controls of FEAT_AFP need [`aarch64_fp_control`].
///
/// [`aarch64_fp_control`]: rax_smir_interpreter::interpret::aarch64_fp_control
pub(crate) fn shared_conversion(
    src: u64,
    src_prec: usize,
    dst_prec: usize,
    fpcr: u32,
) -> (u64, u32) {
    let widen = src_prec < dst_prec;
    let src = low_element(src_prec, src);
    match src_prec.min(dst_prec) {
        2 if src_prec.max(dst_prec) == 8 => {
            SmirInterpreter::arm_eval_half_double_precision_conversion(src, widen, fpcr)
        }
        2 => {
            let (result, status) =
                SmirInterpreter::arm_eval_half_precision_conversion(src as u32, widen, fpcr);
            (result.into(), status)
        }
        _ => SmirInterpreter::arm_eval_precision_conversion(src, widen, fpcr),
    }
}

pub(crate) fn controlled_half_binary(
    kind: FpKind,
    x: u16,
    y: u16,
    fpcr: u32,
) -> Option<(u16, u32)> {
    // A flushed operand is a zero for `FMULX`, whose product with an infinity is
    // 2.0.
    let operand = |value| u64::from(fp16_flush_input_with_fpcr(value, fpcr));
    let operation = match kind {
        FpKind::Mulx if !fp_is_invalid_product(2, operand(x), operand(y)) => {
            ArmFpOperation::Multiply
        }
        _ => arithmetic_operation(kind)?,
    };
    let (mut result, status) = SmirInterpreter::arm_eval_half_arithmetic(operation, x, y, fpcr);
    if matches!(kind, FpKind::Abd) {
        result &= 0x7fff;
    }
    Some((result, status))
}

fn fp_status_binop_with_fpcr_without_trap_collection(
    esize: usize,
    kind: FpKind,
    a: u64,
    b: u64,
    result: u64,
    fpcr: u32,
) -> u32 {
    if alternate::is_alternate(fpcr) {
        return alternate::three_same(esize, kind, [a, b, 0], fpcr).1;
    }
    if esize == 2 {
        if let Some((_, status)) = controlled_half_binary(kind, a as u16, b as u16, fpcr) {
            return status;
        }
    }
    if let Some((_, status)) = shared_arithmetic(esize, kind, [a, b, 0], fpcr) {
        return status;
    }
    if fp_input_flush_enabled(esize, fpcr)
        && matches!(
            kind,
            FpKind::Add
                | FpKind::Addp
                | FpKind::Sub
                | FpKind::Mul
                | FpKind::Div
                | FpKind::Abd
                | FpKind::Max
                | FpKind::Maxp
                | FpKind::MaxNm
                | FpKind::MaxNmp
                | FpKind::Min
                | FpKind::Minp
                | FpKind::MinNm
                | FpKind::MinNmp
        )
    {
        let fz_input_status =
            fp_fz_input_status(esize, a, fpcr) | fp_fz_input_status(esize, b, fpcr);
        match esize {
            2 => {
                return fp_status_binop_f16(
                    kind,
                    fp16_flush_input_with_fpcr(a as u16, fpcr),
                    fp16_flush_input_with_fpcr(b as u16, fpcr),
                    result as u16,
                );
            }
            4 => {
                let a = fp32_flush_input_with_fpcr(a as u32, fpcr);
                let b = fp32_flush_input_with_fpcr(b as u32, fpcr);
                let output = fp_fz_binop_output(esize, kind, a as u64, b as u64, result, fpcr);
                let status_result = output.map_or(result, |(raw, _)| raw);
                return fp_status_binop_f32(kind, a, b, status_result as u32)
                    | fz_input_status
                    | output.map_or(0, |(_, status)| status);
            }
            8 => {
                let a = fp64_flush_input_with_fpcr(a, fpcr);
                let b = fp64_flush_input_with_fpcr(b, fpcr);
                let output = fp_fz_binop_output(esize, kind, a, b, result, fpcr);
                let status_result = output.map_or(result, |(raw, _)| raw);
                return fp_status_binop_f64(kind, a, b, status_result)
                    | fz_input_status
                    | output.map_or(0, |(_, status)| status);
            }
            _ => {}
        }
    }
    fp_status_binop(esize, kind, a, b, result)
        | fp_fz_input_status(esize, a, fpcr)
        | fp_fz_input_status(esize, b, fpcr)
}

pub(crate) fn fp_status_binop_with_fpcr(
    esize: usize,
    kind: FpKind,
    a: u64,
    b: u64,
    result: u64,
    fpcr: u32,
) -> u32 {
    let status = fp_status_binop_with_fpcr_without_trap_collection(esize, kind, a, b, result, fpcr);
    crate::aarch64::execute::fp_traps::collect_underflow(esize, result, status, fpcr)
}

fn fp_status_fma_with_fpcr_without_trap_collection(
    esize: usize,
    addend: u64,
    op1: u64,
    op2: u64,
    result: u64,
    fpcr: u32,
) -> u32 {
    if alternate::is_alternate(fpcr) {
        return alternate::fused(esize, addend, op1, op2, fpcr).1;
    }
    if esize == 2 {
        return SmirInterpreter::arm_eval_half_fused(addend as u16, op1 as u16, op2 as u16, fpcr).1;
    }
    if let Some((_, status)) = shared_arithmetic(esize, FpKind::Mla, [op1, op2, addend], fpcr) {
        return status;
    }
    if fp_input_flush_enabled(esize, fpcr) {
        let fz_input_status = fp_fz_input_status(esize, addend, fpcr)
            | fp_fz_input_status(esize, op1, fpcr)
            | fp_fz_input_status(esize, op2, fpcr);
        match esize {
            2 => {
                return fp_status_fma(
                    esize,
                    fp16_flush_input_with_fpcr(addend as u16, fpcr) as u64,
                    fp16_flush_input_with_fpcr(op1 as u16, fpcr) as u64,
                    fp16_flush_input_with_fpcr(op2 as u16, fpcr) as u64,
                    result,
                );
            }
            4 => {
                let addend = fp32_flush_input_with_fpcr(addend as u32, fpcr) as u64;
                let op1 = fp32_flush_input_with_fpcr(op1 as u32, fpcr) as u64;
                let op2 = fp32_flush_input_with_fpcr(op2 as u32, fpcr) as u64;
                let output = fp_fz_fma_output(esize, addend, op1, op2, result, fpcr);
                let status_result = output.map_or(result, |(raw, _)| raw);
                return fp_status_fma(esize, addend, op1, op2, status_result)
                    | fz_input_status
                    | output.map_or(0, |(_, status)| status);
            }
            8 => {
                let addend = fp64_flush_input_with_fpcr(addend, fpcr);
                let op1 = fp64_flush_input_with_fpcr(op1, fpcr);
                let op2 = fp64_flush_input_with_fpcr(op2, fpcr);
                let output = fp_fz_fma_output(esize, addend, op1, op2, result, fpcr);
                let status_result = output.map_or(result, |(raw, _)| raw);
                return fp_status_fma(esize, addend, op1, op2, status_result)
                    | fz_input_status
                    | output.map_or(0, |(_, status)| status);
            }
            _ => {}
        }
    }
    fp_status_fma(esize, addend, op1, op2, result)
        | fp_fz_input_status(esize, addend, fpcr)
        | fp_fz_input_status(esize, op1, fpcr)
        | fp_fz_input_status(esize, op2, fpcr)
}

pub(crate) fn fp_status_fma_with_fpcr(
    esize: usize,
    addend: u64,
    op1: u64,
    op2: u64,
    result: u64,
    fpcr: u32,
) -> u32 {
    let status =
        fp_status_fma_with_fpcr_without_trap_collection(esize, addend, op1, op2, result, fpcr);
    crate::aarch64::execute::fp_traps::collect_underflow(esize, result, status, fpcr)
}

fn fp_status_mulx_with_fpcr_without_trap_collection(
    esize: usize,
    a: u64,
    b: u64,
    result: u64,
    fpcr: u32,
) -> u32 {
    if alternate::is_alternate(fpcr) {
        return alternate::three_same(esize, FpKind::Mulx, [a, b, 0], fpcr).1;
    }
    if esize == 2 {
        if let Some((_, status)) = controlled_half_binary(FpKind::Mulx, a as u16, b as u16, fpcr) {
            return status;
        }
    }
    if let Some((_, status)) = shared_arithmetic(esize, FpKind::Mulx, [a, b, 0], fpcr) {
        return status;
    }
    let input_status = fp_fz_input_status(esize, a, fpcr) | fp_fz_input_status(esize, b, fpcr);
    if fp_input_flush_enabled(esize, fpcr) {
        match esize {
            2 => {
                return fp_status_mulx(
                    esize,
                    fp16_flush_input_with_fpcr(a as u16, fpcr) as u64,
                    fp16_flush_input_with_fpcr(b as u16, fpcr) as u64,
                    result,
                ) | input_status;
            }
            4 => {
                return fp_status_mulx(
                    esize,
                    fp32_flush_input_with_fpcr(a as u32, fpcr) as u64,
                    fp32_flush_input_with_fpcr(b as u32, fpcr) as u64,
                    result,
                ) | input_status;
            }
            8 => {
                return fp_status_mulx(
                    esize,
                    fp64_flush_input_with_fpcr(a, fpcr),
                    fp64_flush_input_with_fpcr(b, fpcr),
                    result,
                ) | input_status;
            }
            _ => {}
        }
    }
    fp_status_mulx(esize, a, b, result) | input_status
}

pub(crate) fn fp_status_mulx_with_fpcr(
    esize: usize,
    a: u64,
    b: u64,
    result: u64,
    fpcr: u32,
) -> u32 {
    let mut status = fp_status_mulx_with_fpcr_without_trap_collection(esize, a, b, result, fpcr);
    // Flushing a tiny result is an underflow, but no inexact result without AH.
    let flushes = esize != 2 && fpcr & (FPCR_FZ | FPCR_AH) == FPCR_FZ;
    let flushed = flushes && fp_is_zero_bits(esize, result);
    if flushed && status & FPSR_UFC != 0 {
        status &= !FPSR_IXC;
    }
    crate::aarch64::execute::fp_traps::collect_underflow(esize, result, status, fpcr)
}

fn fp_status_recps_rsqrts_with_fpcr_without_trap_collection(
    esize: usize,
    rsqrt: bool,
    a: u64,
    b: u64,
    result: u64,
    fpcr: u32,
) -> u32 {
    if alternate::is_alternate(fpcr) {
        let kind = if rsqrt { FpKind::Rsqrts } else { FpKind::Recps };
        return alternate::three_same(esize, kind, [a, b, 0], fpcr).1;
    }
    let input_status = fp_fz_input_status(esize, a, fpcr) | fp_fz_input_status(esize, b, fpcr);
    if fp_input_flush_enabled(esize, fpcr) {
        match esize {
            2 => {
                let [a, b] = [a, b].map(|x| fp16_flush_input_with_fpcr(x as u16, fpcr));
                let unflushed = fp16_unflushed_step(rsqrt, a, b, fpcr);
                let status =
                    fp_status_recps_rsqrts(esize, rsqrt, a.into(), b.into(), unflushed.into());
                return fp16_flush_output_status_with_fpcr(unflushed, status, fpcr).1;
            }
            4 => {
                return fp_status_recps_rsqrts(
                    esize,
                    rsqrt,
                    fp32_flush_input_with_fpcr(a as u32, fpcr) as u64,
                    fp32_flush_input_with_fpcr(b as u32, fpcr) as u64,
                    result,
                ) | input_status;
            }
            8 => {
                return fp_status_recps_rsqrts(
                    esize,
                    rsqrt,
                    fp64_flush_input_with_fpcr(a, fpcr),
                    fp64_flush_input_with_fpcr(b, fpcr),
                    result,
                ) | input_status;
            }
            _ => {}
        }
    }
    fp_status_recps_rsqrts(esize, rsqrt, a, b, result)
}

pub(crate) fn fp_status_recps_rsqrts_with_fpcr(
    esize: usize,
    rsqrt: bool,
    a: u64,
    b: u64,
    result: u64,
    fpcr: u32,
) -> u32 {
    let status =
        fp_status_recps_rsqrts_with_fpcr_without_trap_collection(esize, rsqrt, a, b, result, fpcr);
    crate::aarch64::execute::fp_traps::collect_underflow(esize, result, status, fpcr)
}

/// The status of [`fp_cvt_elem`], whose result is `result`.
pub(crate) fn fp_status_cvt_precision_with_fpcr_rounding(
    src: u64,
    src_prec: usize,
    dst_prec: usize,
    result: u64,
    round_odd: bool,
    fpcr: u32,
) -> u32 {
    let (_, status) = alternate::conversion(src_prec, dst_prec, round_odd, src, fpcr);
    crate::aarch64::execute::fp_traps::collect_underflow(
        dst_prec,
        result,
        status,
        if dst_prec == 2 {
            fpcr & !FPCR_FZ16
        } else {
            fpcr
        },
    )
}

fn fp_status_sve_underflow_without_trap_collection(esize: usize, result: u64, status: u32) -> u32 {
    if status & FPSR_IXC == 0 {
        return status;
    }
    let underflow = match esize {
        2 => fp16_is_tiny(result as u16) || fp16_is_zero(result as u16),
        4 => fp32_is_tiny(result as u32) || fp32_is_zero(result as u32),
        _ => fp64_is_tiny(result) || fp64_is_zero(result),
    };
    status | if underflow { FPSR_UFC } else { 0 }
}

pub(crate) fn fp_status_sve_underflow(esize: usize, result: u64, status: u32) -> u32 {
    let status = fp_status_sve_underflow_without_trap_collection(esize, result, status);
    crate::aarch64::execute::fp_traps::collect_sve_underflow(esize, result, status)
}

fn fp_status_from_exact_f64_without_trap_collection(esize: usize, exact: f64, result: u64) -> u32 {
    if !exact.is_finite() {
        return 0;
    }
    // FPRound overflows if the rounded value needs a larger exponent. A value
    // between the largest finite number and the next power of two overflows only
    // if it rounds away from zero, and then the result is an infinity.
    match esize {
        2 => {
            let r = result as u16;
            if fp16_is_inf(r) || exact.abs() >= 65536.0 {
                return FPSR_OFC | FPSR_IXC;
            }
            if exact != fp16_to_f64(r) {
                let underflow = fp16_is_tiny(r) || (fp16_is_zero(r) && exact != 0.0);
                FPSR_IXC | if underflow { FPSR_UFC } else { 0 }
            } else {
                0
            }
        }
        4 => {
            let r = result as u32;
            if fp32_is_inf(r) || exact.abs() >= 2.0f64.powi(128) {
                return FPSR_OFC | FPSR_IXC;
            }
            if exact != f32::from_bits(r) as f64 {
                let underflow = fp32_is_tiny(r) || (fp32_is_zero(r) && exact != 0.0);
                FPSR_IXC | if underflow { FPSR_UFC } else { 0 }
            } else {
                0
            }
        }
        _ => 0,
    }
}
pub(crate) fn fp_status_from_exact_f64(esize: usize, exact: f64, result: u64) -> u32 {
    let status = fp_status_from_exact_f64_without_trap_collection(esize, exact, result);
    crate::aarch64::execute::fp_traps::collect_sve_underflow(esize, result, status)
}

pub(crate) fn fp16_mla_with_fpcr(acc: u16, a: u16, b: u16, fpcr: u32) -> u16 {
    alternate::fused(2, acc.into(), a.into(), b.into(), fpcr).0 as u16
}

#[inline]
pub(crate) fn fp16_int_to_fp_output_status_with_fpcr(
    abs_int: u128,
    raw: u16,
    status: u32,
    fpcr: u32,
) -> (u16, u32) {
    let (result, status) = fp16_flush_output_status_with_fpcr(raw, status, fpcr);
    if fpcr & FPCR_FZ16 != 0 && abs_int != 0 && fp16_is_zero(result) {
        (result, (status & !FPSR_IXC) | FPSR_UFC)
    } else {
        (
            result,
            crate::aarch64::execute::fp_traps::collect_underflow(
                2,
                u64::from(result),
                status,
                fpcr,
            ),
        )
    }
}
