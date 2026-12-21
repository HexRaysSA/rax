#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use super::SimdCapabilities;
use super::{Xmm, Ymm};

// --- PAND ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn pand_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_and_si128(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn pand_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_and_si256(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PAND (packed bitwise AND).
///
/// # Translation Strategy
/// ARM NEON `vandq_u64` performs bitwise AND on 128 bits as two u64 lanes:
/// 1. `vld1q_u64(dst)` loads destination as 2 × u64 into NEON register
/// 2. `vld1q_u64(src)` loads source as 2 × u64
/// 3. `vandq_u64(a, b)` computes `a & b` on both 64-bit lanes
/// 4. `vst1q_u64(dst, c)` stores 128-bit result
///
/// Element width doesn't matter for bitwise ops; u64 is used for efficiency.
///
/// # Dispatch Logic (`pand_xmm`)
/// ```text
/// if NEON available:
///     pand_native_neon(dst, src)   // NEON path
/// else:
///     pand_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`pand_scalar`)
/// ```text
/// dst[0] &= src[0];  // Low 64 bits
/// dst[1] &= src[1];  // High 64 bits
/// ```
/// Uses direct u64 AND since Xmm is `[u64; 2]`.
///
/// # YMM (256-bit) Handling (`pand_ymm`)
/// YMM operations process two XMM halves sequentially:
/// ```text
/// pand_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// pand_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Logical Operations Family
/// All packed logical operations use NEON equivalents operating on u64 pairs:
/// - AND: `vandq_u64` (PAND)
/// - OR:  `vorrq_u64` (POR)
/// - XOR: `veorq_u64` (PXOR)
/// - ANDN: `vbicq_u64` (PANDN) - note: NEON BIC is `~a & b`, same as x86 PANDN
///
/// # Performance
/// Single-cycle throughput. Logical operations are among the fastest SIMD ops.
///
/// # Correctness
/// Bitwise operations are architecturally identical. No edge cases.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn pand_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u64(dst.as_ptr() as *const u64);
        let b = vld1q_u64(src.as_ptr() as *const u64);
        let c = vandq_u64(a, b);
        vst1q_u64(dst.as_mut_ptr() as *mut u64, c);
    }
}

#[inline]
pub fn pand_scalar(dst: &mut Xmm, src: &Xmm) {
    dst[0] &= src[0];
    dst[1] &= src[1];
}

#[inline]
pub fn pand_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { pand_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { pand_native_neon(dst, src) };
            return;
        }
    }
    pand_scalar(dst, src);
}

#[inline]
pub fn pand_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { pand_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                pand_native_sse2(&mut dst[0], &src[0]);
                pand_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                pand_native_neon(&mut dst[0], &src[0]);
                pand_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    pand_scalar(&mut dst[0], &src[0]);
    pand_scalar(&mut dst[1], &src[1]);
}

// --- POR ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn por_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_or_si128(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn por_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_or_si256(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of POR (bitwise OR of 128-bit values).
///
/// # Translation Strategy
/// ARM NEON `vorrq_u64` performs bitwise OR on 128 bits as two u64 lanes:
/// 1. `vld1q_u64(dst)` loads destination as 2 × u64 into NEON register
/// 2. `vld1q_u64(src)` loads source as 2 × u64
/// 3. `vorrq_u64(a, b)` computes `a | b` on both 64-bit lanes
/// 4. `vst1q_u64(dst, c)` stores 128-bit result
///
/// Element width doesn't matter for bitwise ops; u64 is used for efficiency.
///
/// # Dispatch Logic (`por_xmm`)
/// ```text
/// if NEON available:
///     por_native_neon(dst, src)   // NEON path
/// else:
///     por_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`por_scalar`)
/// ```text
/// dst[0] |= src[0];  // Low 64 bits
/// dst[1] |= src[1];  // High 64 bits
/// ```
/// Uses direct u64 OR since Xmm is `[u64; 2]`.
///
/// # YMM (256-bit) Handling (`por_ymm`)
/// YMM operations process two XMM halves sequentially:
/// ```text
/// por_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// por_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput. Logical operations are among the fastest SIMD ops.
///
/// # Correctness
/// Bitwise OR is architecture-independent. No edge cases.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn por_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u64(dst.as_ptr() as *const u64);
        let b = vld1q_u64(src.as_ptr() as *const u64);
        let c = vorrq_u64(a, b);
        vst1q_u64(dst.as_mut_ptr() as *mut u64, c);
    }
}

#[inline]
pub fn por_scalar(dst: &mut Xmm, src: &Xmm) {
    dst[0] |= src[0];
    dst[1] |= src[1];
}

#[inline]
pub fn por_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { por_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { por_native_neon(dst, src) };
            return;
        }
    }
    por_scalar(dst, src);
}

#[inline]
pub fn por_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { por_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                por_native_sse2(&mut dst[0], &src[0]);
                por_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                por_native_neon(&mut dst[0], &src[0]);
                por_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    por_scalar(&mut dst[0], &src[0]);
    por_scalar(&mut dst[1], &src[1]);
}

// --- PXOR ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn pxor_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_xor_si128(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn pxor_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_xor_si256(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PXOR (bitwise XOR of 128-bit values).
///
/// # Translation Strategy
/// ARM NEON `veorq_u64` performs bitwise XOR on 128 bits as two u64 lanes:
/// 1. `vld1q_u64(dst)` loads destination as 2 × u64 into NEON register
/// 2. `vld1q_u64(src)` loads source as 2 × u64
/// 3. `veorq_u64(a, b)` computes `a ^ b` on both 64-bit lanes
/// 4. `vst1q_u64(dst, c)` stores 128-bit result
///
/// Common use case: `PXOR xmm0, xmm0` to zero a register. NEON equivalent
/// works identically since `a ^ a = 0` for any value.
///
/// # Dispatch Logic (`pxor_xmm`)
/// ```text
/// if NEON available:
///     pxor_native_neon(dst, src)   // NEON path
/// else:
///     pxor_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`pxor_scalar`)
/// ```text
/// dst[0] ^= src[0];  // Low 64 bits
/// dst[1] ^= src[1];  // High 64 bits
/// ```
/// Uses direct u64 XOR since Xmm is `[u64; 2]`.
///
/// # YMM (256-bit) Handling (`pxor_ymm`)
/// YMM operations process two XMM halves sequentially:
/// ```text
/// pxor_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// pxor_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput. Logical operations are among the fastest SIMD ops.
///
/// # Correctness
/// Bitwise XOR is architecture-independent. No edge cases.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn pxor_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u64(dst.as_ptr() as *const u64);
        let b = vld1q_u64(src.as_ptr() as *const u64);
        let c = veorq_u64(a, b);
        vst1q_u64(dst.as_mut_ptr() as *mut u64, c);
    }
}

#[inline]
pub fn pxor_scalar(dst: &mut Xmm, src: &Xmm) {
    dst[0] ^= src[0];
    dst[1] ^= src[1];
}

#[inline]
pub fn pxor_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { pxor_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { pxor_native_neon(dst, src) };
            return;
        }
    }
    pxor_scalar(dst, src);
}

#[inline]
pub fn pxor_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { pxor_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                pxor_native_sse2(&mut dst[0], &src[0]);
                pxor_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                pxor_native_neon(&mut dst[0], &src[0]);
                pxor_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    pxor_scalar(&mut dst[0], &src[0]);
    pxor_scalar(&mut dst[1], &src[1]);
}

// --- PANDN ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn pandn_native_sse2(dst: &mut Xmm, src: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let c = _mm_andnot_si128(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn pandn_native_avx2(dst: &mut Ymm, src: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let c = _mm256_andnot_si256(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PANDN (bitwise AND-NOT: (~dst) & src).
///
/// # Translation Strategy
/// ARM NEON `vbicq_u64` performs Bit Clear (`a & ~b`). Since x86 PANDN
/// computes `(~dst) & src`, we swap operands:
/// 1. `vld1q_u64(dst)` loads destination as 2 × u64 into NEON register `a`
/// 2. `vld1q_u64(src)` loads source as 2 × u64 into register `b`
/// 3. `vbicq_u64(b, a)` computes `b & ~a` = `src & ~dst` = `~dst & src`
/// 4. `vst1q_u64(dst, c)` stores 128-bit result
///
/// # Operand Order Note
/// - x86 PANDN: `result = (~dst) & src`
/// - NEON BIC:  `vbicq_u64(a, b) = a & (~b)`
/// - To match: `vbicq_u64(src, dst)` yields `src & (~dst)` ≡ `(~dst) & src`
///
/// # Dispatch Logic (`pandn_xmm`)
/// ```text
/// if NEON available:
///     pandn_native_neon(dst, src)   // NEON path
/// else:
///     pandn_scalar(dst, src)        // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`pandn_scalar`)
/// ```text
/// dst[0] = !dst[0] & src[0];  // Low 64 bits: NOT dst, then AND
/// dst[1] = !dst[1] & src[1];  // High 64 bits
/// ```
/// Uses Rust's `!` for bitwise NOT and `&` for AND.
///
/// # YMM (256-bit) Handling (`pandn_ymm`)
/// YMM operations process two XMM halves sequentially:
/// ```text
/// pandn_native_neon(&mut dst[0], &src[0]);  // Low 128 bits
/// pandn_native_neon(&mut dst[1], &src[1]);  // High 128 bits
/// ```
///
/// # Performance
/// Single-cycle throughput. The operand swap is purely syntactic.
///
/// # Correctness
/// Operand ordering verified: `vbicq_u64(b, a)` = `b & ~a` = `~a & b`
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn pandn_native_neon(dst: &mut Xmm, src: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u64(dst.as_ptr() as *const u64);
        let b = vld1q_u64(src.as_ptr() as *const u64);
        let c = vbicq_u64(b, a); // NEON: BIC = b AND NOT a
        vst1q_u64(dst.as_mut_ptr() as *mut u64, c);
    }
}

#[inline]
pub fn pandn_scalar(dst: &mut Xmm, src: &Xmm) {
    dst[0] = !dst[0] & src[0];
    dst[1] = !dst[1] & src[1];
}

#[inline]
pub fn pandn_xmm(dst: &mut Xmm, src: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 {
            unsafe { pandn_native_sse2(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { pandn_native_neon(dst, src) };
            return;
        }
    }
    pandn_scalar(dst, src);
}

#[inline]
pub fn pandn_ymm(dst: &mut Ymm, src: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { pandn_native_avx2(dst, src) };
            return;
        }
        if caps.sse2 {
            unsafe {
                pandn_native_sse2(&mut dst[0], &src[0]);
                pandn_native_sse2(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                pandn_native_neon(&mut dst[0], &src[0]);
                pandn_native_neon(&mut dst[1], &src[1]);
            }
            return;
        }
    }
    pandn_scalar(&mut dst[0], &src[0]);
    pandn_scalar(&mut dst[1], &src[1]);
}
