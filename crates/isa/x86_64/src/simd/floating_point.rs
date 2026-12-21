#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use super::SimdCapabilities;
use super::{Xmm, Ymm};

// --- ADDPS ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse")]
#[inline]
pub(super) unsafe fn addps_native_sse(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_ps(dst.as_ptr() as *const f32);
        let b = _mm_loadu_ps(src.as_ptr() as *const f32);
        let c = _mm_add_ps(a, b);
        _mm_storeu_ps(dst.as_mut_ptr() as *mut f32, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
pub(super) unsafe fn addps_native_avx(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_ps(dst.as_ptr() as *const f32);
        let b = _mm256_loadu_ps(src.as_ptr() as *const f32);
        let c = _mm256_add_ps(a, b);
        _mm256_storeu_ps(dst.as_mut_ptr() as *mut f32, c);
    }
}

/// NEON implementation of ADDPS (packed single-precision floating-point add).
///
/// # Translation Strategy
/// ARM NEON `vaddq_f32` performs element-wise addition of 4 floats:
/// 1. `vld1q_f32(dst)` loads 4 floats into NEON register `a`
/// 2. `vld1q_f32(src)` loads 4 floats into NEON register `b`
/// 3. `vaddq_f32(a, b)` computes `a[i] + b[i]` for each of 4 lanes
/// 4. `vst1q_f32(dst, c)` stores 4-float result back
///
/// # Dispatch Logic (`addps_xmm`)
/// ```text
/// if NEON available:
///     addps_native_neon(dst, src)   // NEON path
/// else:
///     addps_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`addps_scalar`)
/// ```text
/// for i in 0..4:
///     dst_floats[i] += src_floats[i];
/// ```
///
/// # YMM (256-bit) Handling (`addps_ymm`)
/// ```text
/// addps_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// addps_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput on most ARM cores.
///
/// # Correctness
/// - Denormals: Both x86 and NEON default to IEEE 754 denormal handling,
///   though FTZ/DAZ flags may differ. This is acceptable for emulation.
/// - NaN propagation: May differ in payload, but result is still NaN.
/// - Rounding: Uses current FPCR rounding mode (typically round-to-nearest).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn addps_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_f32(dst.as_ptr() as *const f32);
        let b = vld1q_f32(src.as_ptr() as *const f32);
        let c = vaddq_f32(a, b);
        vst1q_f32(dst.as_mut_ptr() as *mut f32, c);
    }
}

#[inline]
pub fn addps_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [f32; 4]) };
    let s = unsafe { &*(src as *const Xmm as *const [f32; 4]) };
    for i in 0..4 {
        d[i] += s[i];
    }
}

#[inline]
pub fn addps_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { addps_native_sse(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { addps_native_neon(dst, src) };
            return;
        }
    }
    addps_scalar(dst, src);
}

#[inline]
pub fn addps_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx {
            unsafe { addps_native_avx(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                addps_native_sse(&mut dst[0], &src[0]);
                addps_native_sse(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                addps_native_neon(&mut dst[0], &src[0]);
                addps_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    addps_scalar(&mut dst[0], &src[0]);
    addps_scalar(&mut dst[1], &src[1]);
}

// --- ADDPD ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn addpd_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_pd(dst.as_ptr() as *const f64);
        let b = _mm_loadu_pd(src.as_ptr() as *const f64);
        let c = _mm_add_pd(a, b);
        _mm_storeu_pd(dst.as_mut_ptr() as *mut f64, c);
    }
}

/// NEON implementation of ADDPD (packed double-precision floating-point add).
///
/// # Translation Strategy
/// ARM NEON `vaddq_f64` performs element-wise addition of 2 doubles:
/// 1. `vld1q_f64(dst)` loads 2 doubles into NEON register `a`
/// 2. `vld1q_f64(src)` loads 2 doubles into NEON register `b`
/// 3. `vaddq_f64(a, b)` computes `a[i] + b[i]` for each of 2 lanes
/// 4. `vst1q_f64(dst, c)` stores 2-double result back
///
/// # Dispatch Logic (`addpd_xmm`)
/// ```text
/// if NEON available:
///     addpd_native_neon(dst, src)   // NEON path
/// else:
///     addpd_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`addpd_scalar`)
/// ```text
/// dst_doubles[0] += src_doubles[0];
/// dst_doubles[1] += src_doubles[1];
/// ```
///
/// # Performance
/// Single-cycle throughput on most ARM cores with FP64 support.
///
/// # Correctness
/// IEEE 754 double-precision semantics. Same considerations as ADDPS for
/// denormals, NaN propagation, and rounding modes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn addpd_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_f64(dst.as_ptr() as *const f64);
        let b = vld1q_f64(src.as_ptr() as *const f64);
        let c = vaddq_f64(a, b);
        vst1q_f64(dst.as_mut_ptr() as *mut f64, c);
    }
}

#[inline]
pub fn addpd_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [f64; 2]) };
    let s = unsafe { &*(src as *const Xmm as *const [f64; 2]) };
    d[0] += s[0];
    d[1] += s[1];
}

#[inline]
pub fn addpd_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { addpd_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { addpd_native_neon(dst, src) };
            return;
        }
    }
    addpd_scalar(dst, src);
}

// --- SUBPS ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse")]
#[inline]
pub(super) unsafe fn subps_native_sse(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_ps(dst.as_ptr() as *const f32);
        let b = _mm_loadu_ps(src.as_ptr() as *const f32);
        let c = _mm_sub_ps(a, b);
        _mm_storeu_ps(dst.as_mut_ptr() as *mut f32, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
pub(super) unsafe fn subps_native_avx(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_ps(dst.as_ptr() as *const f32);
        let b = _mm256_loadu_ps(src.as_ptr() as *const f32);
        let c = _mm256_sub_ps(a, b);
        _mm256_storeu_ps(dst.as_mut_ptr() as *mut f32, c);
    }
}

/// NEON implementation of SUBPS (packed single-precision floating-point subtract).
///
/// # Translation Strategy
/// ARM NEON `vsubq_f32` performs element-wise subtraction of 4 floats:
/// 1. `vld1q_f32(dst)` loads 4 floats into NEON register `a`
/// 2. `vld1q_f32(src)` loads 4 floats into NEON register `b`
/// 3. `vsubq_f32(a, b)` computes `a[i] - b[i]` for each of 4 lanes
/// 4. `vst1q_f32(dst, c)` stores 4-float result back
///
/// # Dispatch Logic (`subps_xmm`)
/// ```text
/// if NEON available:
///     subps_native_neon(dst, src)   // NEON path
/// else:
///     subps_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`subps_scalar`)
/// ```text
/// for i in 0..4:
///     dst_floats[i] -= src_floats[i];
/// ```
///
/// # YMM (256-bit) Handling (`subps_ymm`)
/// ```text
/// subps_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// subps_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput on most ARM cores.
///
/// # Correctness
/// IEEE 754 single-precision semantics. Same considerations as ADDPS.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn subps_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_f32(dst.as_ptr() as *const f32);
        let b = vld1q_f32(src.as_ptr() as *const f32);
        let c = vsubq_f32(a, b);
        vst1q_f32(dst.as_mut_ptr() as *mut f32, c);
    }
}

#[inline]
pub fn subps_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [f32; 4]) };
    let s = unsafe { &*(src as *const Xmm as *const [f32; 4]) };
    for i in 0..4 {
        d[i] -= s[i];
    }
}

#[inline]
pub fn subps_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { subps_native_sse(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { subps_native_neon(dst, src) };
            return;
        }
    }
    subps_scalar(dst, src);
}

#[inline]
pub fn subps_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx {
            unsafe { subps_native_avx(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                subps_native_sse(&mut dst[0], &src[0]);
                subps_native_sse(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                subps_native_neon(&mut dst[0], &src[0]);
                subps_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    subps_scalar(&mut dst[0], &src[0]);
    subps_scalar(&mut dst[1], &src[1]);
}

// --- SUBPD ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn subpd_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_pd(dst.as_ptr() as *const f64);
        let b = _mm_loadu_pd(src.as_ptr() as *const f64);
        let c = _mm_sub_pd(a, b);
        _mm_storeu_pd(dst.as_mut_ptr() as *mut f64, c);
    }
}

/// NEON implementation of SUBPD (packed double-precision floating-point subtract).
///
/// # Translation Strategy
/// ARM NEON `vsubq_f64` performs element-wise subtraction of 2 doubles:
/// 1. `vld1q_f64(dst)` loads 2 doubles into NEON register `a`
/// 2. `vld1q_f64(src)` loads 2 doubles into NEON register `b`
/// 3. `vsubq_f64(a, b)` computes `a[i] - b[i]` for each of 2 lanes
/// 4. `vst1q_f64(dst, c)` stores 2-double result back
///
/// # Dispatch Logic (`subpd_xmm`)
/// ```text
/// if NEON available:
///     subpd_native_neon(dst, src)   // NEON path
/// else:
///     subpd_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`subpd_scalar`)
/// ```text
/// dst_doubles[0] -= src_doubles[0];
/// dst_doubles[1] -= src_doubles[1];
/// ```
///
/// # Performance
/// Single-cycle throughput on most ARM cores with FP64 support.
///
/// # Correctness
/// IEEE 754 double-precision semantics. Same considerations as ADDPD.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn subpd_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_f64(dst.as_ptr() as *const f64);
        let b = vld1q_f64(src.as_ptr() as *const f64);
        let c = vsubq_f64(a, b);
        vst1q_f64(dst.as_mut_ptr() as *mut f64, c);
    }
}

#[inline]
pub fn subpd_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [f64; 2]) };
    let s = unsafe { &*(src as *const Xmm as *const [f64; 2]) };
    d[0] -= s[0];
    d[1] -= s[1];
}

#[inline]
pub fn subpd_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { subpd_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { subpd_native_neon(dst, src) };
            return;
        }
    }
    subpd_scalar(dst, src);
}

// --- MULPS ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse")]
#[inline]
pub(super) unsafe fn mulps_native_sse(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_ps(dst.as_ptr() as *const f32);
        let b = _mm_loadu_ps(src.as_ptr() as *const f32);
        let c = _mm_mul_ps(a, b);
        _mm_storeu_ps(dst.as_mut_ptr() as *mut f32, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
pub(super) unsafe fn mulps_native_avx(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_ps(dst.as_ptr() as *const f32);
        let b = _mm256_loadu_ps(src.as_ptr() as *const f32);
        let c = _mm256_mul_ps(a, b);
        _mm256_storeu_ps(dst.as_mut_ptr() as *mut f32, c);
    }
}

/// NEON implementation of MULPS (packed single-precision floating-point multiply).
///
/// # Translation Strategy
/// ARM NEON `vmulq_f32` performs element-wise multiplication of 4 floats:
/// 1. `vld1q_f32(dst)` loads 4 floats into NEON register `a`
/// 2. `vld1q_f32(src)` loads 4 floats into NEON register `b`
/// 3. `vmulq_f32(a, b)` computes `a[i] * b[i]` for each of 4 lanes
/// 4. `vst1q_f32(dst, c)` stores 4-float result back
///
/// # Dispatch Logic (`mulps_xmm`)
/// ```text
/// if NEON available:
///     mulps_native_neon(dst, src)   // NEON path
/// else:
///     mulps_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`mulps_scalar`)
/// ```text
/// for i in 0..4:
///     dst_floats[i] *= src_floats[i];
/// ```
///
/// # YMM (256-bit) Handling (`mulps_ymm`)
/// ```text
/// mulps_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// mulps_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput on most ARM cores. NEON FP multiply is well-optimized.
///
/// # Correctness
/// IEEE 754 single-precision semantics. Rounding and special value handling
/// follows standard FP rules.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn mulps_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_f32(dst.as_ptr() as *const f32);
        let b = vld1q_f32(src.as_ptr() as *const f32);
        let c = vmulq_f32(a, b);
        vst1q_f32(dst.as_mut_ptr() as *mut f32, c);
    }
}

#[inline]
pub fn mulps_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [f32; 4]) };
    let s = unsafe { &*(src as *const Xmm as *const [f32; 4]) };
    for i in 0..4 {
        d[i] *= s[i];
    }
}

#[inline]
pub fn mulps_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { mulps_native_sse(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { mulps_native_neon(dst, src) };
            return;
        }
    }
    mulps_scalar(dst, src);
}

#[inline]
pub fn mulps_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx {
            unsafe { mulps_native_avx(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                mulps_native_sse(&mut dst[0], &src[0]);
                mulps_native_sse(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                mulps_native_neon(&mut dst[0], &src[0]);
                mulps_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    mulps_scalar(&mut dst[0], &src[0]);
    mulps_scalar(&mut dst[1], &src[1]);
}

// --- MULPD ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn mulpd_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_pd(dst.as_ptr() as *const f64);
        let b = _mm_loadu_pd(src.as_ptr() as *const f64);
        let c = _mm_mul_pd(a, b);
        _mm_storeu_pd(dst.as_mut_ptr() as *mut f64, c);
    }
}

/// NEON implementation of MULPD (packed double-precision floating-point multiply).
///
/// # Translation Strategy
/// ARM NEON `vmulq_f64` performs element-wise multiplication of 2 doubles:
/// 1. `vld1q_f64(dst)` loads 2 doubles into NEON register `a`
/// 2. `vld1q_f64(src)` loads 2 doubles into NEON register `b`
/// 3. `vmulq_f64(a, b)` computes `a[i] * b[i]` for each of 2 lanes
/// 4. `vst1q_f64(dst, c)` stores 2-double result back
///
/// # Dispatch Logic (`mulpd_xmm`)
/// ```text
/// if NEON available:
///     mulpd_native_neon(dst, src)   // NEON path
/// else:
///     mulpd_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`mulpd_scalar`)
/// ```text
/// dst_doubles[0] *= src_doubles[0];
/// dst_doubles[1] *= src_doubles[1];
/// ```
///
/// # Performance
/// Single-cycle throughput on most ARM cores with FP64 support.
///
/// # Correctness
/// IEEE 754 double-precision semantics.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn mulpd_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_f64(dst.as_ptr() as *const f64);
        let b = vld1q_f64(src.as_ptr() as *const f64);
        let c = vmulq_f64(a, b);
        vst1q_f64(dst.as_mut_ptr() as *mut f64, c);
    }
}

#[inline]
pub fn mulpd_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [f64; 2]) };
    let s = unsafe { &*(src as *const Xmm as *const [f64; 2]) };
    d[0] *= s[0];
    d[1] *= s[1];
}

#[inline]
pub fn mulpd_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { mulpd_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { mulpd_native_neon(dst, src) };
            return;
        }
    }
    mulpd_scalar(dst, src);
}

// --- DIVPS ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse")]
#[inline]
pub(super) unsafe fn divps_native_sse(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_ps(dst.as_ptr() as *const f32);
        let b = _mm_loadu_ps(src.as_ptr() as *const f32);
        let c = _mm_div_ps(a, b);
        _mm_storeu_ps(dst.as_mut_ptr() as *mut f32, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
pub(super) unsafe fn divps_native_avx(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_ps(dst.as_ptr() as *const f32);
        let b = _mm256_loadu_ps(src.as_ptr() as *const f32);
        let c = _mm256_div_ps(a, b);
        _mm256_storeu_ps(dst.as_mut_ptr() as *mut f32, c);
    }
}

/// NEON implementation of DIVPS (packed single-precision floating-point divide).
///
/// # Translation Strategy
/// ARM NEON `vdivq_f32` performs element-wise division of 4 floats:
/// 1. `vld1q_f32(dst)` loads 4 floats into NEON register `a` (numerator)
/// 2. `vld1q_f32(src)` loads 4 floats into NEON register `b` (denominator)
/// 3. `vdivq_f32(a, b)` computes `a[i] / b[i]` for each of 4 lanes
/// 4. `vst1q_f32(dst, c)` stores 4-float result back
///
/// # Dispatch Logic (`divps_xmm`)
/// ```text
/// if NEON available:
///     divps_native_neon(dst, src)   // NEON path
/// else:
///     divps_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`divps_scalar`)
/// ```text
/// for i in 0..4:
///     dst_floats[i] /= src_floats[i];
/// ```
///
/// # YMM (256-bit) Handling (`divps_ymm`)
/// ```text
/// divps_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// divps_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Division is slower than multiply (typically 3-10 cycles depending on core).
/// Some ARM cores use iterative refinement for higher precision.
///
/// # Correctness
/// IEEE 754 single-precision semantics. Division by zero produces infinity
/// with appropriate sign on both architectures.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn divps_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_f32(dst.as_ptr() as *const f32);
        let b = vld1q_f32(src.as_ptr() as *const f32);
        let c = vdivq_f32(a, b);
        vst1q_f32(dst.as_mut_ptr() as *mut f32, c);
    }
}

#[inline]
pub fn divps_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [f32; 4]) };
    let s = unsafe { &*(src as *const Xmm as *const [f32; 4]) };
    for i in 0..4 {
        d[i] /= s[i];
    }
}

#[inline]
pub fn divps_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { divps_native_sse(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { divps_native_neon(dst, src) };
            return;
        }
    }
    divps_scalar(dst, src);
}

#[inline]
pub fn divps_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx {
            unsafe { divps_native_avx(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                divps_native_sse(&mut dst[0], &src[0]);
                divps_native_sse(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                divps_native_neon(&mut dst[0], &src[0]);
                divps_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    divps_scalar(&mut dst[0], &src[0]);
    divps_scalar(&mut dst[1], &src[1]);
}

// --- DIVPD ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn divpd_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_pd(dst.as_ptr() as *const f64);
        let b = _mm_loadu_pd(src.as_ptr() as *const f64);
        let c = _mm_div_pd(a, b);
        _mm_storeu_pd(dst.as_mut_ptr() as *mut f64, c);
    }
}

/// NEON implementation of DIVPD (packed double-precision floating-point divide).
///
/// # Translation Strategy
/// ARM NEON `vdivq_f64` performs element-wise division of 2 doubles:
/// 1. `vld1q_f64(dst)` loads 2 doubles into NEON register `a` (numerator)
/// 2. `vld1q_f64(src)` loads 2 doubles into NEON register `b` (denominator)
/// 3. `vdivq_f64(a, b)` computes `a[i] / b[i]` for each of 2 lanes
/// 4. `vst1q_f64(dst, c)` stores 2-double result back
///
/// # Dispatch Logic (`divpd_xmm`)
/// ```text
/// if NEON available:
///     divpd_native_neon(dst, src)   // NEON path
/// else:
///     divpd_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`divpd_scalar`)
/// ```text
/// dst_doubles[0] /= src_doubles[0];
/// dst_doubles[1] /= src_doubles[1];
/// ```
///
/// # Performance
/// Division is slower than multiply. Double-precision division typically
/// takes 7-15 cycles depending on the ARM core implementation.
///
/// # Correctness
/// IEEE 754 double-precision semantics. Division by zero produces infinity.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn divpd_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_f64(dst.as_ptr() as *const f64);
        let b = vld1q_f64(src.as_ptr() as *const f64);
        let c = vdivq_f64(a, b);
        vst1q_f64(dst.as_mut_ptr() as *mut f64, c);
    }
}

#[inline]
pub fn divpd_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [f64; 2]) };
    let s = unsafe { &*(src as *const Xmm as *const [f64; 2]) };
    d[0] /= s[0];
    d[1] /= s[1];
}

#[inline]
pub fn divpd_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { divpd_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { divpd_native_neon(dst, src) };
            return;
        }
    }
    divpd_scalar(dst, src);
}
