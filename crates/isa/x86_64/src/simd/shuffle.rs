#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use super::SimdCapabilities;
use super::{Xmm, Ymm};

// --- PSHUFB ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
#[inline]
pub(super) unsafe fn pshufb_native_ssse3(dst: &mut Xmm, mask: &Xmm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(mask.as_ptr() as *const __m128i);
        let c = _mm_shuffle_epi8(a, b);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn pshufb_native_avx2(dst: &mut Ymm, mask: &Ymm) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(mask.as_ptr() as *const __m256i);
        let c = _mm256_shuffle_epi8(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, c);
    }
}

/// NEON implementation of PSHUFB (packed shuffle bytes).
///
/// # Translation Strategy
/// x86 SSSE3 `PSHUFB` is the most complex operation to translate because it has
/// special MSB-based zeroing semantics that NEON's table lookup doesn't provide.
///
/// x86 PSHUFB semantics:
/// ```text
/// for each byte position i:
///   if mask[i] & 0x80:  // MSB set
///     result[i] = 0
///   else:
///     result[i] = src[mask[i] & 0x0F]  // Low 4 bits index into src
/// ```
///
/// NEON translation (4 instructions):
/// 1. `vandq_u8(mask, vdupq_n_u8(0x0F))` - mask indices to 0-15 range
/// 2. `vqtbl1q_u8(data, indices)` - perform table lookup
/// 3. `vcgeq_u8(vdupq_n_u8(0x7F), mask)` - create MSB-clear mask
///    - Produces 0xFF where mask byte <= 0x7F (MSB clear)
///    - Produces 0x00 where mask byte > 0x7F (MSB set)
/// 4. `vandq_u8(result, msb_clear)` - zero MSB-set positions
///
/// # Dispatch Logic (`pshufb_xmm`)
/// ```text
/// if NEON available:
///     pshufb_native_neon(dst, mask)   // NEON path (4 instructions)
/// else:
///     pshufb_scalar(dst, mask)        // Scalar fallback (16 iterations)
/// ```
///
/// # Scalar Fallback Behavior (`pshufb_scalar`)
/// ```text
/// for i in 0..16:
///     if mask_bytes[i] & 0x80 != 0:
///         dst_bytes[i] = 0;
///     else:
///         dst_bytes[i] = src_bytes[mask_bytes[i] & 0x0F];
/// ```
///
/// # YMM (256-bit) Handling (`pshufb_ymm`)
/// ```text
/// pshufb_native_neon(&mut dst[0], &mask[0]);  // Low 128 bits
/// pshufb_native_neon(&mut dst[1], &mask[1]);  // High 128 bits
/// ```
///
/// # Performance
/// 4 NEON instructions vs 1 x86 instruction, but still ~2-4 cycles total.
/// The extra operations are necessary to match x86 semantics exactly.
///
/// # Correctness
/// - MSB masking: Correctly zeros bytes where mask[i] & 0x80 != 0
/// - Index range: Low 4 bits correctly index into 16-byte source
/// - This is the only SIMD operation requiring significant emulation logic
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn pshufb_native_neon(dst: &mut Xmm, mask: &Xmm) {
    use std::arch::aarch64::*;
    unsafe {
        let data = vld1q_u8(dst.as_ptr() as *const u8);
        let m = vld1q_u8(mask.as_ptr() as *const u8);
        // Mask indices to 0-15 range for table lookup
        let indices = vandq_u8(m, vdupq_n_u8(0x0F));
        // Perform table lookup
        let result = vqtbl1q_u8(data, indices);
        // Zero bytes where MSB was set in original mask
        let msb_clear = vcgeq_u8(vdupq_n_u8(0x7F), m); // 0xFF where m <= 0x7F (MSB clear)
        let final_result = vandq_u8(result, msb_clear);
        vst1q_u8(dst.as_mut_ptr() as *mut u8, final_result);
    }
}

#[inline]
pub fn pshufb_scalar(dst: &mut Xmm, mask: &Xmm) {
    let src_bytes = unsafe { *(dst as *const Xmm as *const [u8; 16]) };
    let mask_bytes = unsafe { &*(mask as *const Xmm as *const [u8; 16]) };
    let dst_bytes = unsafe { &mut *(dst as *mut Xmm as *mut [u8; 16]) };

    for i in 0..16 {
        let m = mask_bytes[i];
        dst_bytes[i] = if m & 0x80 != 0 {
            0
        } else {
            src_bytes[(m & 0x0F) as usize]
        };
    }
}

#[inline]
pub fn pshufb_xmm(dst: &mut Xmm, mask: &Xmm) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().ssse3 {
            unsafe { pshufb_native_ssse3(dst, mask) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe { pshufb_native_neon(dst, mask) };
            return;
        }
    }
    pshufb_scalar(dst, mask);
}

#[inline]
pub fn pshufb_ymm(dst: &mut Ymm, mask: &Ymm) {
    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();
        if caps.avx2 {
            unsafe { pshufb_native_avx2(dst, mask) };
            return;
        }
        if caps.ssse3 {
            // AVX2 VPSHUFB shuffles within each 128-bit lane independently
            unsafe {
                pshufb_native_ssse3(&mut dst[0], &mask[0]);
                pshufb_native_ssse3(&mut dst[1], &mask[1]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon {
            unsafe {
                pshufb_native_neon(&mut dst[0], &mask[0]);
                pshufb_native_neon(&mut dst[1], &mask[1]);
            }
            return;
        }
    }
    pshufb_scalar(&mut dst[0], &mask[0]);
    pshufb_scalar(&mut dst[1], &mask[1]);
}
