#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use super::SimdCapabilities;
use super::{Xmm, Ymm};

// --- PMINUB ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn pminub_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_min_epu8(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn pminub_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_min_epu8(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PMINUB (packed unsigned byte minimum).
///
/// # Translation Strategy
/// ARM NEON `vminq_u8` performs element-wise unsigned minimum:
/// 1. `vld1q_u8(dst)` loads 16 bytes into NEON register `a`
/// 2. `vld1q_u8(src)` loads 16 bytes into NEON register `b`
/// 3. `vminq_u8(a, b)` computes `min(a[i], b[i])` for each of 16 lanes
/// 4. `vst1q_u8(dst, c)` stores 16-byte result back
///
/// The "U" in PMINUB indicates unsigned comparison (0xFF > 0x00).
///
/// # Dispatch Logic (`pminub_xmm`)
/// ```text
/// if NEON available:
///     pminub_native_neon(dst, src)   // NEON path
/// else:
///     pminub_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`pminub_scalar`)
/// ```text
/// for i in 0..16:
///     dst_bytes[i] = dst_bytes[i].min(src_bytes[i]);
/// ```
///
/// # YMM (256-bit) Handling (`pminub_ymm`)
/// ```text
/// pminub_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// pminub_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput on most ARM cores.
///
/// # Correctness
/// Unsigned comparison: 0xFF > 0x00, not -1 < 0. Both architectures use
/// the same unsigned comparison semantics for `u8` element types.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn pminub_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u8(dst.as_ptr() as *const u8);
        let b = vld1q_u8(src.as_ptr() as *const u8);
        let c = vminq_u8(a, b);
        vst1q_u8(dst.as_mut_ptr() as *mut u8, c);
    }
}

#[inline]
pub fn pminub_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [u8; 16]) };
    let s = unsafe { &*(src as *const Xmm as *const [u8; 16]) };
    for i in 0..16 {
        d[i] = d[i].min(s[i]);
    }
}

#[inline]
pub fn pminub_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { pminub_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { pminub_native_neon(dst, src) };
            return;
        }
    }
    pminub_scalar(dst, src);
}

#[inline]
pub fn pminub_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { pminub_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                pminub_native_sse2(&mut dst[0], &src[0]);
                pminub_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                pminub_native_neon(&mut dst[0], &src[0]);
                pminub_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    pminub_scalar(&mut dst[0], &src[0]);
    pminub_scalar(&mut dst[1], &src[1]);
}

// --- PMAXUB ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn pmaxub_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_max_epu8(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn pmaxub_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_max_epu8(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PMAXUB (packed unsigned byte maximum).
///
/// # Translation Strategy
/// ARM NEON `vmaxq_u8` performs element-wise unsigned maximum:
/// 1. `vld1q_u8(dst)` loads 16 bytes into NEON register `a`
/// 2. `vld1q_u8(src)` loads 16 bytes into NEON register `b`
/// 3. `vmaxq_u8(a, b)` computes `max(a[i], b[i])` for each of 16 lanes
/// 4. `vst1q_u8(dst, c)` stores 16-byte result back
///
/// The "U" in PMAXUB indicates unsigned comparison (0xFF > 0x00).
///
/// # Dispatch Logic (`pmaxub_xmm`)
/// ```text
/// if NEON available:
///     pmaxub_native_neon(dst, src)   // NEON path
/// else:
///     pmaxub_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`pmaxub_scalar`)
/// ```text
/// for i in 0..16:
///     dst_bytes[i] = dst_bytes[i].max(src_bytes[i]);
/// ```
///
/// # YMM (256-bit) Handling (`pmaxub_ymm`)
/// ```text
/// pmaxub_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// pmaxub_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput on most ARM cores.
///
/// # Correctness
/// Unsigned comparison: 0xFF > 0x00, not -1 < 0. Both architectures use
/// the same unsigned comparison semantics for `u8` element types.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn pmaxub_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u8(dst.as_ptr() as *const u8);
        let b = vld1q_u8(src.as_ptr() as *const u8);
        let c = vmaxq_u8(a, b);
        vst1q_u8(dst.as_mut_ptr() as *mut u8, c);
    }
}

#[inline]
pub fn pmaxub_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [u8; 16]) };
    let s = unsafe { &*(src as *const Xmm as *const [u8; 16]) };
    for i in 0..16 {
        d[i] = d[i].max(s[i]);
    }
}

#[inline]
pub fn pmaxub_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { pmaxub_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { pmaxub_native_neon(dst, src) };
            return;
        }
    }
    pmaxub_scalar(dst, src);
}

#[inline]
pub fn pmaxub_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { pmaxub_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                pmaxub_native_sse2(&mut dst[0], &src[0]);
                pmaxub_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                pmaxub_native_neon(&mut dst[0], &src[0]);
                pmaxub_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    pmaxub_scalar(&mut dst[0], &src[0]);
    pmaxub_scalar(&mut dst[1], &src[1]);
}
