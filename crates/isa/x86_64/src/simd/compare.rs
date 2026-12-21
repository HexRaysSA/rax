#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use super::SimdCapabilities;
use super::{Xmm, Ymm};

// --- PCMPEQB ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn pcmpeqb_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_cmpeq_epi8(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn pcmpeqb_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_cmpeq_epi8(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PCMPEQB (packed compare equal bytes).
///
/// # Translation Strategy
/// ARM NEON `vceqq_u8` performs element-wise equality comparison:
/// 1. `vld1q_u8(dst)` loads 16 bytes into NEON register `a`
/// 2. `vld1q_u8(src)` loads 16 bytes into NEON register `b`
/// 3. `vceqq_u8(a, b)` computes equality: 0xFF if equal, 0x00 otherwise
/// 4. `vst1q_u8(dst, c)` stores 16-byte result back
///
/// # Dispatch Logic (`pcmpeqb_xmm`)
/// ```text
/// if NEON available:
///     pcmpeqb_native_neon(dst, src)   // NEON path
/// else:
///     pcmpeqb_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`pcmpeqb_scalar`)
/// ```text
/// for i in 0..16:
///     dst_bytes[i] = if dst_bytes[i] == src_bytes[i] { 0xFF } else { 0x00 };
/// ```
///
/// # YMM (256-bit) Handling (`pcmpeqb_ymm`)
/// ```text
/// pcmpeqb_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// pcmpeqb_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput. Comparison operations are highly optimized.
///
/// # Correctness
/// Result format is identical: all-ones (0xFF) for true, all-zeros (0x00) for false.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn pcmpeqb_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u8(dst.as_ptr() as *const u8);
        let b = vld1q_u8(src.as_ptr() as *const u8);
        let c = vceqq_u8(a, b);
        vst1q_u8(dst.as_mut_ptr() as *mut u8, c);
    }
}

#[inline]
pub fn pcmpeqb_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [u8; 16]) };
    let s = unsafe { &*(src as *const Xmm as *const [u8; 16]) };
    for i in 0..16 {
        d[i] = if d[i] == s[i] { 0xFF } else { 0 };
    }
}

#[inline]
pub fn pcmpeqb_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { pcmpeqb_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { pcmpeqb_native_neon(dst, src) };
            return;
        }
    }
    pcmpeqb_scalar(dst, src);
}

#[inline]
pub fn pcmpeqb_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { pcmpeqb_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                pcmpeqb_native_sse2(&mut dst[0], &src[0]);
                pcmpeqb_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                pcmpeqb_native_neon(&mut dst[0], &src[0]);
                pcmpeqb_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    pcmpeqb_scalar(&mut dst[0], &src[0]);
    pcmpeqb_scalar(&mut dst[1], &src[1]);
}

// --- PCMPEQD ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn pcmpeqd_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_cmpeq_epi32(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn pcmpeqd_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_cmpeq_epi32(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PCMPEQD (packed doubleword equality comparison).
///
/// # Translation Strategy
/// ARM NEON `vceqq_u32` performs element-wise equality comparison:
/// 1. `vld1q_u32(dst)` loads 4 dwords into NEON register `a`
/// 2. `vld1q_u32(src)` loads 4 dwords into NEON register `b`
/// 3. `vceqq_u32(a, b)` computes equality: 0xFFFFFFFF if equal, 0 otherwise
/// 4. `vst1q_u32(dst, c)` stores 4-dword result back
///
/// Result encoding is identical on both architectures:
/// - Equal elements: all bits set (0xFFFFFFFF)
/// - Unequal elements: all bits clear (0x00000000)
///
/// # Dispatch Logic (`pcmpeqd_xmm`)
/// ```text
/// if NEON available:
///     pcmpeqd_native_neon(dst, src)   // NEON path
/// else:
///     pcmpeqd_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`pcmpeqd_scalar`)
/// ```text
/// for i in 0..4:
///     dst_dwords[i] = if dst_dwords[i] == src_dwords[i] { 0xFFFFFFFF } else { 0 };
/// ```
///
/// # YMM (256-bit) Handling (`pcmpeqd_ymm`)
/// ```text
/// pcmpeqd_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// pcmpeqd_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput on most ARM cores.
///
/// # Correctness
/// The all-ones/all-zeros encoding is critical for mask correctness. Both
/// architectures guarantee this encoding, no fixup required.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn pcmpeqd_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u32(dst.as_ptr() as *const u32);
        let b = vld1q_u32(src.as_ptr() as *const u32);
        let c = vceqq_u32(a, b);
        vst1q_u32(dst.as_mut_ptr() as *mut u32, c);
    }
}

#[inline]
pub fn pcmpeqd_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [u32; 4]) };
    let s = unsafe { &*(src as *const Xmm as *const [u32; 4]) };
    for i in 0..4 {
        d[i] = if d[i] == s[i] { 0xFFFFFFFF } else { 0 };
    }
}

#[inline]
pub fn pcmpeqd_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { pcmpeqd_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { pcmpeqd_native_neon(dst, src) };
            return;
        }
    }
    pcmpeqd_scalar(dst, src);
}

#[inline]
pub fn pcmpeqd_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { pcmpeqd_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                pcmpeqd_native_sse2(&mut dst[0], &src[0]);
                pcmpeqd_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                pcmpeqd_native_neon(&mut dst[0], &src[0]);
                pcmpeqd_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    pcmpeqd_scalar(&mut dst[0], &src[0]);
    pcmpeqd_scalar(&mut dst[1], &src[1]);
}
