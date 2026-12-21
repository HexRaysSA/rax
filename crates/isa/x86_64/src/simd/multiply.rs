#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use super::SimdCapabilities;
use super::{Xmm, Ymm};

// --- PMULLW ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn pmullw_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_mullo_epi16(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn pmullw_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_mullo_epi16(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PMULLW (packed word multiply low).
///
/// # Translation Strategy
/// ARM NEON `vmulq_u16` performs element-wise word multiplication:
/// 1. `vld1q_u16(dst)` loads 8 words into NEON register `a`
/// 2. `vld1q_u16(src)` loads 8 words into NEON register `b`
/// 3. `vmulq_u16(a, b)` computes `(a[i] * b[i]) & 0xFFFF` for each lane
/// 4. `vst1q_u16(dst, c)` stores 8-word result back
///
/// The "low" in PMULLW refers to keeping only the low 16 bits of the 32-bit
/// product. NEON's `vmulq_u16` naturally produces 16-bit results (truncating),
/// which matches x86 semantics.
///
/// # Dispatch Logic (`pmullw_xmm`)
/// ```text
/// if NEON available:
///     pmullw_native_neon(dst, src)   // NEON path
/// else:
///     pmullw_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`pmullw_scalar`)
/// ```text
/// for i in 0..8:
///     dst_words[i] = (dst_words[i].wrapping_mul(src_words[i])) as u16;
/// ```
///
/// # YMM (256-bit) Handling (`pmullw_ymm`)
/// ```text
/// pmullw_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// pmullw_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput on most ARM cores.
///
/// # Correctness
/// Truncation to 16 bits is equivalent to wrapping multiplication. Signed
/// and unsigned produce the same low bits, so `vmulq_u16` works for both.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn pmullw_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u16(dst.as_ptr() as *const u16);
        let b = vld1q_u16(src.as_ptr() as *const u16);
        let c = vmulq_u16(a, b);
        vst1q_u16(dst.as_mut_ptr() as *mut u16, c);
    }
}

#[inline]
pub fn pmullw_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [u16; 8]) };
    let s = unsafe { &*(src as *const Xmm as *const [u16; 8]) };
    for i in 0..8 {
        d[i] = d[i].wrapping_mul(s[i]);
    }
}

#[inline]
pub fn pmullw_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { pmullw_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { pmullw_native_neon(dst, src) };
            return;
        }
    }
    pmullw_scalar(dst, src);
}

#[inline]
pub fn pmullw_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { pmullw_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                pmullw_native_sse2(&mut dst[0], &src[0]);
                pmullw_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                pmullw_native_neon(&mut dst[0], &src[0]);
                pmullw_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    pmullw_scalar(&mut dst[0], &src[0]);
    pmullw_scalar(&mut dst[1], &src[1]);
}

// --- PMULLD ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[inline]
pub(super) unsafe fn pmulld_native_sse41(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_mullo_epi32(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn pmulld_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_mullo_epi32(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PMULLD (packed doubleword multiply low).
///
/// # Translation Strategy
/// ARM NEON `vmulq_u32` performs element-wise dword multiplication:
/// 1. `vld1q_u32(dst)` loads 4 dwords into NEON register `a`
/// 2. `vld1q_u32(src)` loads 4 dwords into NEON register `b`
/// 3. `vmulq_u32(a, b)` computes `(a[i] * b[i]) & 0xFFFFFFFF` for each lane
/// 4. `vst1q_u32(dst, c)` stores 4-dword result back
///
/// The "low" in PMULLD refers to keeping only the low 32 bits of the 64-bit
/// product. NEON's `vmulq_u32` naturally produces 32-bit results (truncating).
///
/// # Dispatch Logic (`pmulld_xmm`)
/// ```text
/// if NEON available:
///     pmulld_native_neon(dst, src)   // NEON path
/// else:
///     pmulld_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`pmulld_scalar`)
/// ```text
/// for i in 0..4:
///     dst_dwords[i] = dst_dwords[i].wrapping_mul(src_dwords[i]);
/// ```
///
/// # YMM (256-bit) Handling (`pmulld_ymm`)
/// ```text
/// pmulld_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// pmulld_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput on most ARM cores.
///
/// # Correctness
/// Truncation to 32 bits is equivalent to wrapping multiplication. Signed
/// and unsigned produce the same low bits, so `vmulq_u32` works for both.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn pmulld_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u32(dst.as_ptr() as *const u32);
        let b = vld1q_u32(src.as_ptr() as *const u32);
        let c = vmulq_u32(a, b);
        vst1q_u32(dst.as_mut_ptr() as *mut u32, c);
    }
}

#[inline]
pub fn pmulld_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [u32; 4]) };
    let s = unsafe { &*(src as *const Xmm as *const [u32; 4]) };
    for i in 0..4 {
        d[i] = d[i].wrapping_mul(s[i]);
    }
}

#[inline]
pub fn pmulld_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse4_1 {
            unsafe { pmulld_native_sse41(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { pmulld_native_neon(dst, src) };
            return;
        }
    }
    pmulld_scalar(dst, src);
}

#[inline]
pub fn pmulld_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { pmulld_native_avx2(dst, src) };
            return;
        }
        if caps.sse4_1 {
            unsafe {
                pmulld_native_sse41(&mut dst[0], &src[0]);
                pmulld_native_sse41(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                pmulld_native_neon(&mut dst[0], &src[0]);
                pmulld_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    pmulld_scalar(&mut dst[0], &src[0]);
    pmulld_scalar(&mut dst[1], &src[1]);
}

// --- PMADDWD ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn pmaddwd_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_madd_epi16(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn pmaddwd_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_madd_epi16(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PMADDWD (multiply-add packed signed words to dwords).
///
/// # Translation Strategy
/// x86 SSE2 `PMADDWD` multiplies adjacent pairs of signed 16-bit integers and
/// sums them to 32-bit results: `result[i] = a[2i]*b[2i] + a[2i+1]*b[2i+1]`.
///
/// ARM NEON translation (4 instructions):
/// 1. `vmull_s16(vget_low_s16(a), vget_low_s16(b))` - Widening multiply of
///    lower 4 word pairs, producing 4 dword products
/// 2. `vmull_high_s16(a, b)` - Widening multiply of upper 4 word pairs
/// 3. `vpaddq_s32(low_prods, high_prods)` - Pairwise horizontal add:
///    adds adjacent 32-bit elements to produce final 4-element result
///
/// The key insight is that `vpaddq_s32` pairs up products correctly because
/// we structured the multiply outputs to have adjacent pairs needing summing.
///
/// # Dispatch Logic (`pmaddwd_xmm`)
/// ```text
/// if NEON available:
///     pmaddwd_native_neon(dst, src)   // NEON path (4 instructions)
/// else:
///     pmaddwd_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`pmaddwd_scalar`)
/// ```text
/// for i in 0..4:
///     let a0 = dst_words[2*i] as i32;
///     let a1 = dst_words[2*i+1] as i32;
///     let b0 = src_words[2*i] as i32;
///     let b1 = src_words[2*i+1] as i32;
///     dst_dwords[i] = a0 * b0 + a1 * b1;
/// ```
///
/// # YMM (256-bit) Handling (`pmaddwd_ymm`)
/// ```text
/// pmaddwd_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// pmaddwd_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// 4-instruction sequence (~3-4 cycles) vs single-cycle on x86. The widening
/// multiplies and pairwise add are all single-cycle on modern ARM cores.
///
/// # Correctness
/// - Signed 16x16→32 multiplication prevents overflow
/// - 32-bit addition of two 32-bit products cannot overflow
/// - Result matches scalar: `(a[2i] as i32) * (b[2i] as i32) + (a[2i+1] as i32) * (b[2i+1] as i32)`
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn pmaddwd_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_s16(dst.as_ptr() as *const i16);
        let b = vld1q_s16(src.as_ptr() as *const i16);
        // Multiply lower 4 pairs to get 4 32-bit products
        let low_prods = vmull_s16(vget_low_s16(a), vget_low_s16(b));
        // Multiply upper 4 pairs to get 4 32-bit products
        let high_prods = vmull_high_s16(a, b);
        // Pairwise add: result[i] = prods[2i] + prods[2i+1]
        let result = vpaddq_s32(low_prods, high_prods);
        vst1q_s32(dst.as_mut_ptr() as *mut i32, result);
    }
}

#[inline]
pub fn pmaddwd_scalar(dst: &mut Xmm, src: &Xmm) {
    let a = unsafe { &*(dst as *const Xmm as *const [i16; 8]) };
    let b = unsafe { &*(src as *const Xmm as *const [i16; 8]) };
    let result = unsafe { &mut *(dst as *mut Xmm as *mut [i32; 4]) };

    for i in 0..4 {
        result[i] =
            (a[i * 2] as i32) * (b[i * 2] as i32) + (a[i * 2 + 1] as i32) * (b[i * 2 + 1] as i32);
    }
}

#[inline]
pub fn pmaddwd_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { pmaddwd_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { pmaddwd_native_neon(dst, src) };
            return;
        }
    }
    pmaddwd_scalar(dst, src);
}

#[inline]
pub fn pmaddwd_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { pmaddwd_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                pmaddwd_native_sse2(&mut dst[0], &src[0]);
                pmaddwd_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                pmaddwd_native_neon(&mut dst[0], &src[0]);
                pmaddwd_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    pmaddwd_scalar(&mut dst[0], &src[0]);
    pmaddwd_scalar(&mut dst[1], &src[1]);
}
