//! AArch64 BF16 operations and FPCR handling.

use super::*;
use crate::aarch64::execute::fp_traps::collect_underflow;
use rax_smir_interpreter::interpret::{ArmFpOperation, SmirInterpreter, aarch64_fp_control};

// ---- BFloat16 (bf16) helpers (FEAT_BF16) ----

/// Widen a bf16 to f32 — exact (bf16 is the top 16 bits of an f32).
#[inline]
pub(crate) fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
pub(crate) fn f32_to_bf16_with_fpcr(x: u32, fpcr: u32) -> u16 {
    let fpcr = alternate::quiet_controls(fpcr);
    let x = fp32_flush_input_with_fpcr(x, fpcr);
    if is_nan32(x) && fpcr & FPCR_DN != 0 {
        return if fpcr & FPCR_AH != 0 { 0xffc0 } else { 0x7fc0 };
    }
    f32_to_bf16_round(x, (fpcr >> 22) & 0x3)
}
/// BFAdd, BFSub, BFMul, BFMax, BFMin, BFMaxNum or BFMinNum of FEAT_SVE_B16B16: the
/// result and what it adds to FPSR.
pub(crate) fn bf16_binop(kind: FpKind, a: u16, b: u16, fpcr: u32) -> (u16, u32) {
    let control = aarch64_fp_control(fpcr);
    let operation = match kind {
        FpKind::Add => ArmFpOperation::Add,
        FpKind::Sub => ArmFpOperation::Subtract,
        FpKind::Mul => ArmFpOperation::Multiply,
        _ => {
            let maximum = matches!(kind, FpKind::Max | FpKind::MaxNm);
            let number = matches!(kind, FpKind::MaxNm | FpKind::MinNm);
            return SmirInterpreter::arm_eval_bf16_minmax(a, b, maximum, number, control);
        }
    };
    let (result, status) = SmirInterpreter::arm_eval_bf16_arithmetic(operation, a, b, control);
    let single = u64::from(result) << 16;
    (result, collect_underflow(4, single, status, fpcr))
}
/// BFMulAdd of FEAT_SVE_B16B16: `a + n * m`, or `a - n * m` with `sub`, and what it
/// adds to FPSR. BFNeg does not change a NaN with FPCR.AH.
pub(crate) fn bf16_fma(a: u16, n: u16, m: u16, sub: bool, fpcr: u32) -> (u16, u32) {
    let is_nan = n & 0x7fff > 0x7f80;
    let negates = sub && !(is_nan && fpcr & FPCR_AH != 0);
    let n = if negates { n ^ 0x8000 } else { n };
    let (result, status) = SmirInterpreter::arm_eval_bf16_fused(a, n, m, aarch64_fp_control(fpcr));
    let single = u64::from(result) << 16;
    (result, collect_underflow(4, single, status, fpcr))
}
/// The number that `BFCLAMP` puts between `n` and `m`, from the old value `d`.
pub(crate) fn bf16_clamp(d: u16, n: u16, m: u16, fpcr: u32) -> (u16, u32) {
    let (lower, raised) = bf16_binop(FpKind::MaxNm, n, d, fpcr);
    let (result, status) = bf16_binop(FpKind::MinNm, lower, m, fpcr);
    (result, raised | status)
}
/// FPDotAdd, an element of `FDOT` from half to single precision: `sum` plus the
/// products of the halves of `n` and `m`, and what it adds to FPSR.
pub(crate) fn f16_dotadd(sum: u32, n: u32, m: u32, fpcr: u32) -> (u32, u32) {
    let (result, status) = SmirInterpreter::arm_eval_half_dot(sum, n, m, aarch64_fp_control(fpcr));
    let status = collect_underflow(4, u64::from(result), status, fpcr);
    (result, status)
}
/// One round-to-odd f32 add step (`a + b` rounded once to f32, returned widened
/// to f64 for chaining). The BF16 dot/matrix instructions accumulate as a
/// sequence of these per-pair round-to-odd adds (matching the hardware), NOT a
/// single round of the exact multi-term sum.
#[inline]
pub(crate) fn bf_odd_add(a: f64, b: f64) -> f64 {
    f32::from_bits(round_odd_f64_to_f32(a + b)) as f64
}
#[inline]
pub(crate) fn bf16_dot_result_with_fpcr(bits: u32, fpcr: u32) -> u32 {
    if fpcr & FPCR_AH != 0 && bits == 0x7fc0_0000 {
        0xffc0_0000
    } else {
        bits
    }
}
/// Four copies of `word`.
pub(crate) fn same_words(word: u32) -> u128 {
    u128::from(word) * 0x0000_0001_0000_0001_0000_0001_0000_0001
}
/// The low `lanes` words of `BFDOT`: a single-precision number of `sum` plus the
/// dot product of two pairs of numbers. The other words are zero.
pub(crate) fn bf16_dot_products(sum: u128, n: u128, m: u128, lanes: u32, fpcr: u32) -> u128 {
    (0..lanes).map(|lane| lane * 32).fold(0, |result, shift| {
        let [sum, n, m] = [sum, n, m].map(|vector| (vector >> shift) as u32);
        let number = bf16_dot_result_with_fpcr(bfdotadd_ebf0(sum, n, m), fpcr);
        result | u128::from(number) << shift
    })
}
/// `BFMMLA`: the sum of `sum` and the product of two matrices, which have a row
/// of four numbers in each half of `n` and `m`.
pub(crate) fn bf16_matrix_product(sum: u128, n: u128, m: u128, fpcr: u32) -> u128 {
    (0..4_u32).fold(0, |result, lane| {
        let shift = lane * 32;
        let row = (n >> (64 * (lane / 2))) as u64;
        let column = (m >> (64 * (lane % 2))) as u64;
        // Two steps of `BFDOT`.
        let first = bfdotadd_ebf0((sum >> shift) as u32, row as u32, column as u32);
        let second = bfdotadd_ebf0(first, (row >> 32) as u32, (column >> 32) as u32);
        result | u128::from(bf16_dot_result_with_fpcr(second, fpcr)) << shift
    })
}
