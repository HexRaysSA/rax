#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use super::SimdCapabilities;
use super::{Xmm, Ymm};

// --- PADDB ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn paddb_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_add_epi8(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn paddb_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_add_epi8(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PADDB (packed byte addition with wraparound).
///
/// # Translation Strategy
/// ARM NEON `vaddq_u8` performs element-wise addition of 16 bytes:
/// 1. `vld1q_u8(dst)` loads 16 bytes into NEON register
/// 2. `vld1q_u8(src)` loads 16 bytes from source
/// 3. `vaddq_u8(a, b)` adds corresponding bytes with wraparound
/// 4. `vst1q_u8(dst, c)` stores 16-byte result
///
/// # Dispatch Logic (`paddb_xmm`)
/// ```text
/// if NEON available:
///     paddb_native_neon(dst, src)   // NEON path
/// else:
///     paddb_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`paddb_scalar`)
/// ```text
/// for i in 0..16:
///     dst_bytes[i] = dst_bytes[i].wrapping_add(src_bytes[i]);
/// ```
///
/// # YMM (256-bit) Handling (`paddb_ymm`)
/// YMM operations process two XMM halves sequentially since NEON lacks
/// native 256-bit registers:
/// ```text
/// paddb_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// paddb_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput per 128-bit operation.
///
/// # Correctness
/// Unsigned wraparound: 0xFF + 0x01 = 0x00 (no exception, no saturation).
/// Both architectures use identical two's complement wraparound semantics.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn paddb_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u8(dst.as_ptr() as *const u8);
        let b = vld1q_u8(src.as_ptr() as *const u8);
        let c = vaddq_u8(a, b);
        vst1q_u8(dst.as_mut_ptr() as *mut u8, c);
    }
}

#[inline]
pub fn paddb_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [u8; 16]) };
    let s = unsafe { &*(src as *const Xmm as *const [u8; 16]) };
    for i in 0..16 {
        d[i] = d[i].wrapping_add(s[i]);
    }
}

#[inline]
pub fn paddb_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { paddb_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { paddb_native_neon(dst, src) };
            return;
        }
    }
    paddb_scalar(dst, src);
}

#[inline]
pub fn paddb_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { paddb_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                paddb_native_sse2(&mut dst[0], &src[0]);
                paddb_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                paddb_native_neon(&mut dst[0], &src[0]);
                paddb_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    paddb_scalar(&mut dst[0], &src[0]);
    paddb_scalar(&mut dst[1], &src[1]);
}

// --- PADDW ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn paddw_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_add_epi16(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn paddw_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_add_epi16(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PADDW (packed word addition with wraparound).
///
/// # Translation Strategy
/// ARM NEON `vaddq_u16` performs element-wise addition of 8 words:
/// 1. `vld1q_u16(dst)` loads 8 words into NEON register
/// 2. `vld1q_u16(src)` loads 8 words from source
/// 3. `vaddq_u16(a, b)` adds corresponding words with wraparound
/// 4. `vst1q_u16(dst, c)` stores 8-word result
///
/// # Dispatch Logic (`paddw_xmm`)
/// ```text
/// if NEON available:
///     paddw_native_neon(dst, src)   // NEON path
/// else:
///     paddw_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`paddw_scalar`)
/// ```text
/// for i in 0..8:
///     dst_words[i] = dst_words[i].wrapping_add(src_words[i]);
/// ```
///
/// # YMM (256-bit) Handling (`paddw_ymm`)
/// ```text
/// paddw_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// paddw_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput.
///
/// # Correctness
/// Unsigned wraparound: 0xFFFF + 0x0001 = 0x0000 (16-bit modular arithmetic).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn paddw_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u16(dst.as_ptr() as *const u16);
        let b = vld1q_u16(src.as_ptr() as *const u16);
        let c = vaddq_u16(a, b);
        vst1q_u16(dst.as_mut_ptr() as *mut u16, c);
    }
}

#[inline]
pub fn paddw_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [u16; 8]) };
    let s = unsafe { &*(src as *const Xmm as *const [u16; 8]) };
    for i in 0..8 {
        d[i] = d[i].wrapping_add(s[i]);
    }
}

#[inline]
pub fn paddw_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { paddw_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { paddw_native_neon(dst, src) };
            return;
        }
    }
    paddw_scalar(dst, src);
}

#[inline]
pub fn paddw_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { paddw_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                paddw_native_sse2(&mut dst[0], &src[0]);
                paddw_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                paddw_native_neon(&mut dst[0], &src[0]);
                paddw_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    paddw_scalar(&mut dst[0], &src[0]);
    paddw_scalar(&mut dst[1], &src[1]);
}

// --- PADDD ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn paddd_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_add_epi32(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn paddd_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_add_epi32(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PADDD (packed dword addition with wraparound).
///
/// # Translation Strategy
/// ARM NEON `vaddq_u32` performs element-wise addition of 4 dwords:
/// 1. `vld1q_u32(dst)` loads 4 dwords into NEON register
/// 2. `vld1q_u32(src)` loads 4 dwords from source
/// 3. `vaddq_u32(a, b)` adds corresponding dwords with wraparound
/// 4. `vst1q_u32(dst, c)` stores 4-dword result
///
/// # Dispatch Logic (`paddd_xmm`)
/// ```text
/// if NEON available:
///     paddd_native_neon(dst, src)   // NEON path
/// else:
///     paddd_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`paddd_scalar`)
/// ```text
/// for i in 0..4:
///     dst_dwords[i] = dst_dwords[i].wrapping_add(src_dwords[i]);
/// ```
///
/// # YMM (256-bit) Handling (`paddd_ymm`)
/// ```text
/// paddd_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// paddd_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput.
///
/// # Correctness
/// Unsigned wraparound: 0xFFFFFFFF + 0x00000001 = 0x00000000 (32-bit modular).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn paddd_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u32(dst.as_ptr() as *const u32);
        let b = vld1q_u32(src.as_ptr() as *const u32);
        let c = vaddq_u32(a, b);
        vst1q_u32(dst.as_mut_ptr() as *mut u32, c);
    }
}

#[inline]
pub fn paddd_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [u32; 4]) };
    let s = unsafe { &*(src as *const Xmm as *const [u32; 4]) };
    for i in 0..4 {
        d[i] = d[i].wrapping_add(s[i]);
    }
}

#[inline]
pub fn paddd_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { paddd_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { paddd_native_neon(dst, src) };
            return;
        }
    }
    paddd_scalar(dst, src);
}

#[inline]
pub fn paddd_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { paddd_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                paddd_native_sse2(&mut dst[0], &src[0]);
                paddd_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                paddd_native_neon(&mut dst[0], &src[0]);
                paddd_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    paddd_scalar(&mut dst[0], &src[0]);
    paddd_scalar(&mut dst[1], &src[1]);
}

// --- PADDQ ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn paddq_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_add_epi64(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn paddq_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_add_epi64(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PADDQ (packed qword addition with wraparound).
///
/// # Translation Strategy
/// ARM NEON `vaddq_u64` performs element-wise addition of 2 qwords:
/// 1. `vld1q_u64(dst)` loads 2 qwords into NEON register
/// 2. `vld1q_u64(src)` loads 2 qwords from source
/// 3. `vaddq_u64(a, b)` adds corresponding qwords with wraparound
/// 4. `vst1q_u64(dst, c)` stores 2-qword result
///
/// # Dispatch Logic (`paddq_xmm`)
/// ```text
/// if NEON available:
///     paddq_native_neon(dst, src)   // NEON path
/// else:
///     paddq_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`paddq_scalar`)
/// ```text
/// dst[0] = dst[0].wrapping_add(src[0]);
/// dst[1] = dst[1].wrapping_add(src[1]);
/// ```
///
/// # YMM (256-bit) Handling (`paddq_ymm`)
/// ```text
/// paddq_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// paddq_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput.
///
/// # Correctness
/// Unsigned wraparound: 64-bit modular arithmetic matches x86 exactly.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn paddq_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u64(dst.as_ptr() as *const u64);
        let b = vld1q_u64(src.as_ptr() as *const u64);
        let c = vaddq_u64(a, b);
        vst1q_u64(dst.as_mut_ptr() as *mut u64, c);
    }
}

#[inline]
pub fn paddq_scalar(dst: &mut Xmm, src: &Xmm) {
    dst[0] = dst[0].wrapping_add(src[0]);
    dst[1] = dst[1].wrapping_add(src[1]);
}

#[inline]
pub fn paddq_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { paddq_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { paddq_native_neon(dst, src) };
            return;
        }
    }
    paddq_scalar(dst, src);
}

#[inline]
pub fn paddq_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { paddq_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                paddq_native_sse2(&mut dst[0], &src[0]);
                paddq_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                paddq_native_neon(&mut dst[0], &src[0]);
                paddq_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    paddq_scalar(&mut dst[0], &src[0]);
    paddq_scalar(&mut dst[1], &src[1]);
}

// --- PSUBB ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn psubb_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_sub_epi8(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn psubb_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_sub_epi8(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PSUBB (packed byte subtraction with wraparound).
///
/// # Translation Strategy
/// ARM NEON `vsubq_u8` performs element-wise subtraction of 16 bytes:
/// 1. `vld1q_u8(dst)` loads 16 bytes into NEON register (minuend)
/// 2. `vld1q_u8(src)` loads 16 bytes from source (subtrahend)
/// 3. `vsubq_u8(a, b)` computes `dst - src` for each byte with wraparound
/// 4. `vst1q_u8(dst, c)` stores 16-byte result
///
/// # Dispatch Logic (`psubb_xmm`)
/// ```text
/// if NEON available:
///     psubb_native_neon(dst, src)   // NEON path
/// else:
///     psubb_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`psubb_scalar`)
/// ```text
/// for i in 0..16:
///     dst_bytes[i] = dst_bytes[i].wrapping_sub(src_bytes[i]);
/// ```
///
/// # YMM (256-bit) Handling (`psubb_ymm`)
/// ```text
/// psubb_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// psubb_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput.
///
/// # Correctness
/// Unsigned wraparound: 0x00 - 0x01 = 0xFF (wraps around, no borrow flag).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn psubb_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u8(dst.as_ptr() as *const u8);
        let b = vld1q_u8(src.as_ptr() as *const u8);
        let c = vsubq_u8(a, b);
        vst1q_u8(dst.as_mut_ptr() as *mut u8, c);
    }
}

#[inline]
pub fn psubb_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [u8; 16]) };
    let s = unsafe { &*(src as *const Xmm as *const [u8; 16]) };
    for i in 0..16 {
        d[i] = d[i].wrapping_sub(s[i]);
    }
}

#[inline]
pub fn psubb_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { psubb_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { psubb_native_neon(dst, src) };
            return;
        }
    }
    psubb_scalar(dst, src);
}

#[inline]
pub fn psubb_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { psubb_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                psubb_native_sse2(&mut dst[0], &src[0]);
                psubb_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                psubb_native_neon(&mut dst[0], &src[0]);
                psubb_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    psubb_scalar(&mut dst[0], &src[0]);
    psubb_scalar(&mut dst[1], &src[1]);
}

// --- PSUBW ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn psubw_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_sub_epi16(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn psubw_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_sub_epi16(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PSUBW (packed word subtraction with wraparound).
///
/// # Translation Strategy
/// ARM NEON `vsubq_u16` performs element-wise subtraction of 8 words:
/// 1. `vld1q_u16(dst)` loads 8 words into NEON register `a`
/// 2. `vld1q_u16(src)` loads 8 words into NEON register `b`
/// 3. `vsubq_u16(a, b)` computes `a[i] - b[i]` for each of 8 lanes
/// 4. `vst1q_u16(dst, c)` stores 8-word result back to destination
///
/// Subtraction order: `result = dst - src` (destination minus source).
/// This matches x86 semantics where the first operand is both source and dest.
///
/// # Dispatch Logic (`psubw_xmm`)
/// ```text
/// if NEON available:
///     psubw_native_neon(dst, src)   // NEON path
/// else:
///     psubw_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`psubw_scalar`)
/// ```text
/// for i in 0..8:
///     dst_words[i] = dst_words[i].wrapping_sub(src_words[i]);
/// ```
///
/// # YMM (256-bit) Handling (`psubw_ymm`)
/// YMM operations process two XMM halves sequentially:
/// ```text
/// psubw_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// psubw_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput per 128-bit operation.
///
/// # Correctness
/// Wraparound (modular) arithmetic is identical on both architectures.
/// Example: 0x0000 - 0x0001 = 0xFFFF (wraps around, no exception).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn psubw_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u16(dst.as_ptr() as *const u16);
        let b = vld1q_u16(src.as_ptr() as *const u16);
        let c = vsubq_u16(a, b);
        vst1q_u16(dst.as_mut_ptr() as *mut u16, c);
    }
}

#[inline]
pub fn psubw_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [u16; 8]) };
    let s = unsafe { &*(src as *const Xmm as *const [u16; 8]) };
    for i in 0..8 {
        d[i] = d[i].wrapping_sub(s[i]);
    }
}

#[inline]
pub fn psubw_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { psubw_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { psubw_native_neon(dst, src) };
            return;
        }
    }
    psubw_scalar(dst, src);
}

#[inline]
pub fn psubw_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { psubw_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                psubw_native_sse2(&mut dst[0], &src[0]);
                psubw_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                psubw_native_neon(&mut dst[0], &src[0]);
                psubw_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    psubw_scalar(&mut dst[0], &src[0]);
    psubw_scalar(&mut dst[1], &src[1]);
}

// --- PSUBD ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn psubd_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_sub_epi32(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn psubd_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_sub_epi32(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PSUBD (packed doubleword subtraction with wraparound).
///
/// # Translation Strategy
/// ARM NEON `vsubq_u32` performs element-wise subtraction of 4 dwords:
/// 1. `vld1q_u32(dst)` loads 4 dwords into NEON register `a`
/// 2. `vld1q_u32(src)` loads 4 dwords into NEON register `b`
/// 3. `vsubq_u32(a, b)` computes `a[i] - b[i]` for each of 4 lanes
/// 4. `vst1q_u32(dst, c)` stores 4-dword result back to destination
///
/// Subtraction order: `result = dst - src` (destination minus source).
/// This matches x86 semantics where the first operand is both source and dest.
///
/// # Dispatch Logic (`psubd_xmm`)
/// ```text
/// if NEON available:
///     psubd_native_neon(dst, src)   // NEON path
/// else:
///     psubd_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`psubd_scalar`)
/// ```text
/// for i in 0..4:
///     dst_dwords[i] = dst_dwords[i].wrapping_sub(src_dwords[i]);
/// ```
///
/// # YMM (256-bit) Handling (`psubd_ymm`)
/// YMM operations process two XMM halves sequentially:
/// ```text
/// psubd_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// psubd_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput per 128-bit operation.
///
/// # Correctness
/// Wraparound (modular) arithmetic is identical on both architectures.
/// Example: 0x00000000 - 0x00000001 = 0xFFFFFFFF (wraps around, no exception).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn psubd_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u32(dst.as_ptr() as *const u32);
        let b = vld1q_u32(src.as_ptr() as *const u32);
        let c = vsubq_u32(a, b);
        vst1q_u32(dst.as_mut_ptr() as *mut u32, c);
    }
}

#[inline]
pub fn psubd_scalar(dst: &mut Xmm, src: &Xmm) {
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [u32; 4]) };
    let s = unsafe { &*(src as *const Xmm as *const [u32; 4]) };
    for i in 0..4 {
        d[i] = d[i].wrapping_sub(s[i]);
    }
}

#[inline]
pub fn psubd_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { psubd_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { psubd_native_neon(dst, src) };
            return;
        }
    }
    psubd_scalar(dst, src);
}

#[inline]
pub fn psubd_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { psubd_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                psubd_native_sse2(&mut dst[0], &src[0]);
                psubd_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                psubd_native_neon(&mut dst[0], &src[0]);
                psubd_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    psubd_scalar(&mut dst[0], &src[0]);
    psubd_scalar(&mut dst[1], &src[1]);
}

// --- PSUBQ ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn psubq_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_sub_epi64(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn psubq_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_sub_epi64(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PSUBQ (packed quadword subtraction with wraparound).
///
/// # Translation Strategy
/// ARM NEON `vsubq_u64` performs element-wise subtraction of 2 qwords:
/// 1. `vld1q_u64(dst)` loads 2 qwords into NEON register `a`
/// 2. `vld1q_u64(src)` loads 2 qwords into NEON register `b`
/// 3. `vsubq_u64(a, b)` computes `a[i] - b[i]` for each of 2 lanes
/// 4. `vst1q_u64(dst, c)` stores 2-qword result back to destination
///
/// Subtraction order: `result = dst - src` (destination minus source).
/// This matches x86 semantics where the first operand is both source and dest.
///
/// # Dispatch Logic (`psubq_xmm`)
/// ```text
/// if NEON available:
///     psubq_native_neon(dst, src)   // NEON path
/// else:
///     psubq_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`psubq_scalar`)
/// ```text
/// dst[0] = dst[0].wrapping_sub(src[0]);
/// dst[1] = dst[1].wrapping_sub(src[1]);
/// ```
/// Uses direct u64 operations since Xmm is `[u64; 2]`.
///
/// # YMM (256-bit) Handling (`psubq_ymm`)
/// YMM operations process two XMM halves sequentially:
/// ```text
/// psubq_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// psubq_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput per 128-bit operation.
///
/// # Correctness
/// Wraparound (modular) arithmetic is identical on both architectures.
/// 64-bit subtraction wraps the same way as smaller element sizes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn psubq_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u64(dst.as_ptr() as *const u64);
        let b = vld1q_u64(src.as_ptr() as *const u64);
        let c = vsubq_u64(a, b);
        vst1q_u64(dst.as_mut_ptr() as *mut u64, c);
    }
}

#[inline]
pub fn psubq_scalar(dst: &mut Xmm, src: &Xmm) {
    dst[0] = dst[0].wrapping_sub(src[0]);
    dst[1] = dst[1].wrapping_sub(src[1]);
}

#[inline]
pub fn psubq_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { psubq_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { psubq_native_neon(dst, src) };
            return;
        }
    }
    psubq_scalar(dst, src);
}

#[inline]
pub fn psubq_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { psubq_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                psubq_native_sse2(&mut dst[0], &src[0]);
                psubq_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                psubq_native_neon(&mut dst[0], &src[0]);
                psubq_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    psubq_scalar(&mut dst[0], &src[0]);
    psubq_scalar(&mut dst[1], &src[1]);
}
