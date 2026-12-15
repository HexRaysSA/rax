//! Hexagon scalar evaluation and update of the current packet's working USR.

use crate::isa::hexagon::fp::FpStatus;
use crate::smir::ir::context::{ArchRegState, SmirContext};
#[cfg(test)]
use crate::smir::ir::ops::{HexFpOp, HexFpRecipKind};

pub(crate) fn with_hexagon_fp<T>(
    ctx: &mut SmirContext,
    evaluate: impl FnOnce(&mut FpStatus) -> T,
) -> T {
    let usr = match &ctx.arch_regs {
        ArchRegState::Hexagon(state) => state.usr,
        _ => 0,
    };
    let mut status = FpStatus::new(usr);
    let result = evaluate(&mut status);
    if let ArchRegState::Hexagon(state) = &mut ctx.arch_regs {
        state.usr |= status.flags;
    }
    result
}

#[cfg(test)]
pub(crate) fn hex_fp_eval(op: HexFpOp, a: u64, b: u64) -> u64 {
    FpStatus::new(0).eval(op, a, b)
}
#[cfg(test)]
pub(crate) fn hex_fp_recip_eval(kind: HexFpRecipKind, a: u32, b: u32) -> (u32, u8) {
    FpStatus::new(0).reciprocal(kind, a, b)
}
#[cfg(test)]
pub(crate) fn hex_sf_fma(a: u32, b: u32, c: u32, subtract: bool) -> u32 {
    FpStatus::new(0).fused(a, b, c, subtract, false)
}
#[cfg(test)]
pub(crate) fn hex_sf_fma_lib(a: u32, b: u32, c: u32, subtract: bool) -> u32 {
    FpStatus::new(0).fused(a, b, c, subtract, true)
}

// ============================================================================
// CABAC binary arithmetic decode (S2_cabacdecbin) + TLB match (A4_tlbmatch).
// ============================================================================
//
// Both are PURE FUNCTIONS of their register inputs (plus, for CABAC, the
// constant H.264 transition tables) — neither reads hidden global state, so both
// are oracle-backed and portable. Tables copied VERBATIM from the reference sem
// (sem/extra2.rs), recovered cell-for-cell against qemu-hexagon.

#[rustfmt::skip]
pub(crate) const HEX_R_LPS_TABLE_64X4: [[u8; 4]; 64] = [
    [128, 176, 208, 240], [128, 167, 197, 227], [128, 158, 187, 216], [123, 150, 178, 205],
    [116, 142, 169, 195], [111, 135, 160, 185], [105, 128, 152, 175], [100, 122, 144, 166],
    [ 95, 116, 137, 158], [ 90, 110, 130, 150], [ 85, 104, 123, 142], [ 81,  99, 117, 135],
    [ 77,  94, 111, 128], [ 73,  89, 105, 122], [ 69,  85, 100, 116], [ 66,  80,  95, 110],
    [ 62,  76,  90, 104], [ 59,  72,  86,  99], [ 56,  69,  81,  94], [ 53,  65,  77,  89],
    [ 51,  62,  73,  85], [ 48,  59,  69,  80], [ 46,  56,  66,  76], [ 43,  53,  63,  72],
    [ 41,  50,  59,  69], [ 39,  48,  56,  65], [ 37,  45,  54,  62], [ 35,  43,  51,  59],
    [ 33,  41,  48,  56], [ 32,  39,  46,  53], [ 30,  37,  43,  50], [ 29,  35,  41,  48],
    [ 27,  33,  39,  45], [ 26,  31,  37,  43], [ 24,  30,  35,  41], [ 23,  28,  33,  39],
    [ 22,  27,  32,  37], [ 21,  26,  30,  35], [ 20,  24,  29,  33], [ 19,  23,  27,  31],
    [ 18,  22,  26,  30], [ 17,  21,  25,  28], [ 16,  20,  23,  27], [ 15,  19,  22,  25],
    [ 14,  18,  21,  24], [ 14,  17,  20,  23], [ 13,  16,  19,  22], [ 12,  15,  18,  21],
    [ 12,  14,  17,  20], [ 11,  14,  16,  19], [ 11,  13,  15,  18], [ 10,  12,  15,  17],
    [ 10,  12,  14,  16], [  9,  11,  13,  15], [  9,  11,  12,  14], [  8,  10,  12,  14],
    [  8,   9,  11,  13], [  7,   9,  11,  12], [  7,   9,  10,  12], [  7,   8,  10,  11],
    [  6,   8,   9,  11], [  6,   7,   9,  10], [  6,   7,   8,   9], [  2,   2,   2,   2],
];

#[rustfmt::skip]
pub(crate) const HEX_AC_NEXT_STATE_MPS_64: [u8; 64] = [
     1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
    49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63,
];

#[rustfmt::skip]
pub(crate) const HEX_AC_NEXT_STATE_LPS_64: [u8; 64] = [
     0,  0,  1,  2,  2,  4,  4,  5,  6,  7,  8,  9,  9, 11, 11, 12,
    13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24,
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33,
    33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

/// `fINSERT_RANGE(reg, hibit, lobit, val)`: replace bits `[hibit:lobit]`.
#[inline]
pub(crate) fn hex_insert_range(reg: u32, hibit: u32, lobit: u32, val: u32) -> u32 {
    let width = hibit - lobit + 1;
    let field_mask = if width >= 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    };
    (reg & !(field_mask << lobit)) | ((val & field_mask) << lobit)
}

/// `Rdd = decbin(Rss,Rtt)` (+P0). Byte-for-byte port of the sem's
/// `S2_cabacdecbin`. Returns `(Rdd, P0)`.
pub(crate) fn hex_cabac_decbin(rss: u64, rtt: u64) -> (u64, u8) {
    let rtt_w1 = (rtt >> 32) as u32;
    let rtt_w0 = rtt as u32;
    let state = (rtt_w1 & 0x3f) as usize;
    let val_mps = (rtt_w1 >> 8) & 1;
    let bitpos = rtt_w0 & 0x1f;

    let mut range = rss as u32; // Rss.w0
    let mut offset = (rss >> 32) as u32; // Rss.w1
    range <<= bitpos;
    offset <<= bitpos;

    let r_lps = (HEX_R_LPS_TABLE_64X4[state][((range >> 29) & 3) as usize] as u32) << 23;
    let r_mps = (range & 0xff80_0000).wrapping_sub(r_lps);

    let mut rdd_w0: u32;
    let rdd_w1: u32;
    let p0: u8;
    if offset < r_mps {
        rdd_w0 = HEX_AC_NEXT_STATE_MPS_64[state] as u32;
        rdd_w0 = hex_insert_range(rdd_w0, 8, 8, val_mps);
        rdd_w0 = hex_insert_range(rdd_w0, 31, 23, r_mps >> 23);
        rdd_w1 = offset;
        p0 = val_mps as u8;
    } else {
        rdd_w0 = HEX_AC_NEXT_STATE_LPS_64[state] as u32;
        let mps_bit = if state == 0 { 1 - val_mps } else { val_mps };
        rdd_w0 = hex_insert_range(rdd_w0, 8, 8, mps_bit);
        rdd_w0 = hex_insert_range(rdd_w0, 31, 23, r_lps >> 23);
        rdd_w1 = offset.wrapping_sub(r_mps);
        p0 = (val_mps ^ 1) as u8;
    }
    let rdd = (rdd_w0 as u64) | ((rdd_w1 as u64) << 32);
    (rdd, p0)
}

/// `Pd = tlbmatch(Rss,Rt)`. Byte-for-byte port of the sem's `A4_tlbmatch`. The
/// matched "TLB entry" is the seeded register pair `Rss` itself (no hidden TLB
/// state), so it is a pure function. Returns the 0x00/0xff predicate byte.
pub(crate) fn hex_tlbmatch(rss: u64, rt: u32) -> u8 {
    let tlblo = rss as u32; // Rss.w0
    let tlbhi = (rss >> 32) as u32; // Rss.w1
    let mut mask: u32 = 0x07ff_ffff;
    let v = (!tlblo).reverse_bits();
    let size = v.leading_ones().min(6);
    mask &= 0xffff_ffffu32.wrapping_shl(2 * size);
    let valid = (tlbhi >> 31) & 1 != 0;
    let matched = valid && ((tlbhi & mask) == (rt & mask));
    if matched { 0xff } else { 0x00 }
}

// The ARM and x86 interpreters depend on this existing alignment helper.
// Its caller selects the guard width to fit its own operand precision.
pub(crate) const HR_SF_GUARD: i32 = 78;

/// Exactly add two finite scaled magnitudes.
/// (result-shaping only; no flag side-effects). Returns `(neg, mag, e, sticky)`
/// where `mag*2^e` is the magnitude truncated toward zero and `sticky` is true
/// iff the true magnitude is strictly larger than `mag*2^e`.
pub(crate) fn hr_add_scaled(
    neg_a: bool,
    ma: u128,
    ea: i32,
    neg_b: bool,
    mb: u128,
    eb: i32,
    guard: i32,
) -> (bool, u128, i32, bool) {
    if ma == 0 {
        return (neg_b, mb, eb, false);
    }
    if mb == 0 {
        return (neg_a, ma, ea, false);
    }
    let ehi = ea.max(eb);
    let ce = ehi - guard;
    let split = |m: u128, e: i32| -> (i128, bool) {
        let shift = e - ce;
        if shift >= 0 {
            ((m << shift) as i128, false)
        } else {
            let s = (-shift) as u32;
            if s >= 128 {
                (0, m != 0)
            } else {
                let kept = (m >> s) as i128;
                let residual = (m & ((1u128 << s) - 1)) != 0;
                (kept, residual)
            }
        }
    };
    let (ka, ra) = split(ma, ea);
    let (kb, rb) = split(mb, eb);
    let sa = if neg_a { -ka } else { ka };
    let sb = if neg_b { -kb } else { kb };
    let res_a = if ra { if neg_a { -1i32 } else { 1 } } else { 0 };
    let res_b = if rb { if neg_b { -1i32 } else { 1 } } else { 0 };
    let res_sign = res_a + res_b;
    let mut sum = sa + sb;
    if sum == 0 {
        if res_sign == 0 {
            return (false, 0, ce, false);
        }
        let neg = res_sign < 0;
        return (neg, 0, ce, true);
    }
    let neg = sum < 0;
    if neg {
        sum = -sum;
    }
    let mag = sum as u128;
    let sticky;
    let final_mag;
    if res_sign == 0 {
        sticky = false;
        final_mag = mag;
    } else {
        let res_neg = res_sign < 0;
        if res_neg == neg {
            sticky = true;
            final_mag = mag;
        } else {
            sticky = true;
            final_mag = mag - 1;
        }
    }
    (neg, final_mag, ce, sticky)
}
