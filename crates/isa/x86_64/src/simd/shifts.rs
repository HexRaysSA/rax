#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use super::SimdCapabilities;
use super::Xmm;

// --- PSLLW (shift left logical words) ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn psllw_native_sse2(dst: &mut Xmm, count: u8) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let cnt = _mm_cvtsi64_si128(count as i64);
        let c = _mm_sll_epi16(a, cnt);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

/// NEON implementation of PSLLW (packed word left shift).
///
/// # Translation Strategy
/// ARM NEON `vshlq_u16` with positive shift count performs left shift:
/// 1. `vld1q_u16(dst)` loads 8 words into NEON register
/// 2. `vdupq_n_s16(count as i16)` broadcasts shift count to all lanes
/// 3. `vshlq_u16(a, shift)` shifts all 8 words left by `count` bits
/// 4. `vst1q_u16(dst, c)` stores result back
///
/// # Dispatch Logic (`psllw_xmm`)
/// ```text
/// if NEON available && count < 16:
///     psllw_native_neon(dst, count)  // NEON path
/// else:
///     psllw_scalar(dst, count)       // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`psllw_scalar`)
/// ```text
/// if count >= 16:
///     dst[0] = 0; dst[1] = 0;  // All bits shifted out → zero
/// else:
///     for each word: word <<= count;
/// ```
///
/// # Performance
/// Single-cycle throughput when count < 16. Out-of-range counts take the
/// scalar path which is still fast (just zeroes the register).
///
/// # Correctness
/// - Shift count 0: No-op (value unchanged)
/// - Shift count 1-15: Standard left shift, zeros shifted in from right
/// - Shift count >= 16: All bits shifted out, result is zero
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn psllw_native_neon(dst: &mut Xmm, count: u8) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u16(dst.as_ptr() as *const u16);
        let shift = vdupq_n_s16(count as i16);
        let c = vshlq_u16(a, shift);
        vst1q_u16(dst.as_mut_ptr() as *mut u16, c);
    }
}

#[inline]
pub fn psllw_scalar(dst: &mut Xmm, count: u8) {
    if count >= 16 {
        dst[0] = 0;
        dst[1] = 0;
        return;
    }
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [u16; 8]) };
    for i in 0..8 {
        d[i] <<= count;
    }
}

#[inline]
pub fn psllw_xmm(dst: &mut Xmm, count: u8) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 && count < 16 {
            unsafe { psllw_native_sse2(dst, count) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon && count < 16 {
            unsafe { psllw_native_neon(dst, count) };
            return;
        }
    }
    psllw_scalar(dst, count);
}

// --- PSLLD (shift left logical dwords) ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn pslld_native_sse2(dst: &mut Xmm, count: u8) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let cnt = _mm_cvtsi64_si128(count as i64);
        let c = _mm_sll_epi32(a, cnt);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

/// NEON implementation of PSLLD (packed doubleword left shift).
///
/// # Translation Strategy
/// ARM NEON `vshlq_u32` with positive shift count performs left shift:
/// 1. `vld1q_u32(dst)` loads 4 dwords into NEON register
/// 2. `vdupq_n_s32(count as i32)` broadcasts shift count to all lanes
/// 3. `vshlq_u32(a, shift)` shifts all 4 dwords left by `count` bits
/// 4. `vst1q_u32(dst, c)` stores result back
///
/// # Dispatch Logic (`pslld_xmm`)
/// ```text
/// if NEON available && count < 32:
///     pslld_native_neon(dst, count)  // NEON path
/// else:
///     pslld_scalar(dst, count)       // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`pslld_scalar`)
/// ```text
/// if count >= 32:
///     dst[0] = 0; dst[1] = 0;  // All bits shifted out → zero
/// else:
///     for each dword: dword <<= count;
/// ```
///
/// # Performance
/// Single-cycle throughput when count < 32.
///
/// # Correctness
/// - Shift count 0: No-op (value unchanged)
/// - Shift count 1-31: Standard left shift, zeros shifted in from right
/// - Shift count >= 32: All bits shifted out, result is zero
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn pslld_native_neon(dst: &mut Xmm, count: u8) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u32(dst.as_ptr() as *const u32);
        let shift = vdupq_n_s32(count as i32);
        let c = vshlq_u32(a, shift);
        vst1q_u32(dst.as_mut_ptr() as *mut u32, c);
    }
}

#[inline]
pub fn pslld_scalar(dst: &mut Xmm, count: u8) {
    if count >= 32 {
        dst[0] = 0;
        dst[1] = 0;
        return;
    }
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [u32; 4]) };
    for i in 0..4 {
        d[i] <<= count;
    }
}

#[inline]
pub fn pslld_xmm(dst: &mut Xmm, count: u8) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 && count < 32 {
            unsafe { pslld_native_sse2(dst, count) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon && count < 32 {
            unsafe { pslld_native_neon(dst, count) };
            return;
        }
    }
    pslld_scalar(dst, count);
}

// --- PSLLQ (shift left logical qwords) ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn psllq_native_sse2(dst: &mut Xmm, count: u8) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let cnt = _mm_cvtsi64_si128(count as i64);
        let c = _mm_sll_epi64(a, cnt);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

/// NEON implementation of PSLLQ (packed quadword left shift).
///
/// # Translation Strategy
/// ARM NEON `vshlq_u64` with positive shift count performs left shift:
/// 1. `vld1q_u64(dst)` loads 2 qwords into NEON register
/// 2. `vdupq_n_s64(count as i64)` broadcasts shift count to both lanes
/// 3. `vshlq_u64(a, shift)` shifts both qwords left by `count` bits
/// 4. `vst1q_u64(dst, c)` stores result back
///
/// # Dispatch Logic (`psllq_xmm`)
/// ```text
/// if NEON available && count < 64:
///     psllq_native_neon(dst, count)  // NEON path
/// else:
///     psllq_scalar(dst, count)       // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`psllq_scalar`)
/// ```text
/// if count >= 64:
///     dst[0] = 0; dst[1] = 0;  // All bits shifted out → zero
/// else:
///     dst[0] <<= count; dst[1] <<= count;
/// ```
///
/// # Performance
/// Single-cycle throughput when count < 64.
///
/// # Correctness
/// - Shift count 0: No-op (value unchanged)
/// - Shift count 1-63: Standard left shift, zeros shifted in from right
/// - Shift count >= 64: All bits shifted out, result is zero
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn psllq_native_neon(dst: &mut Xmm, count: u8) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u64(dst.as_ptr() as *const u64);
        let shift = vdupq_n_s64(count as i64);
        let c = vshlq_u64(a, shift);
        vst1q_u64(dst.as_mut_ptr() as *mut u64, c);
    }
}

#[inline]
pub fn psllq_scalar(dst: &mut Xmm, count: u8) {
    if count >= 64 {
        dst[0] = 0;
        dst[1] = 0;
        return;
    }
    dst[0] <<= count;
    dst[1] <<= count;
}

#[inline]
pub fn psllq_xmm(dst: &mut Xmm, count: u8) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 && count < 64 {
            unsafe { psllq_native_sse2(dst, count) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon && count < 64 {
            unsafe { psllq_native_neon(dst, count) };
            return;
        }
    }
    psllq_scalar(dst, count);
}

// --- PSRLW (shift right logical words) ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn psrlw_native_sse2(dst: &mut Xmm, count: u8) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let cnt = _mm_cvtsi64_si128(count as i64);
        let c = _mm_srl_epi16(a, cnt);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

/// NEON implementation of PSRLW (packed shift right logical words).
///
/// # Translation Strategy
/// ARM NEON `vshlq_u16` with **negative** shift count performs right shift:
/// 1. `vld1q_u16(dst)` loads 8 words into NEON register
/// 2. `vdupq_n_s16(-(count as i16))` broadcasts **negated** count to all lanes
/// 3. `vshlq_u16(a, shift)` - negative shift value causes right shift
/// 4. `vst1q_u16(dst, c)` stores result back
///
/// **Key NEON quirk**: `vshlq_*` direction is determined by shift sign:
/// - Positive shift value → left shift
/// - Negative shift value → right shift
///
/// # Dispatch Logic (`psrlw_xmm`)
/// ```text
/// if NEON available && count < 16:
///     psrlw_native_neon(dst, count)  // NEON path
/// else:
///     psrlw_scalar(dst, count)       // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`psrlw_scalar`)
/// ```text
/// if count >= 16:
///     dst[0] = 0; dst[1] = 0;  // All bits shifted out → zero
/// else:
///     for each word: word >>= count;
/// ```
///
/// # Performance
/// Single-cycle throughput when count < 16. Out-of-range counts take the
/// scalar path which is still fast (just zeroes the register).
///
/// # Correctness
/// - Shift count 0: No-op (value unchanged)
/// - Shift count 1-15: Standard right shift, zeros shifted in from left
/// - Shift count >= 16: All bits shifted out, result is zero
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn psrlw_native_neon(dst: &mut Xmm, count: u8) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u16(dst.as_ptr() as *const u16);
        // Negative shift for right shift (NEON uses negative values for right shifts)
        let shift = vdupq_n_s16(-(count as i16));
        let c = vshlq_u16(a, shift);
        vst1q_u16(dst.as_mut_ptr() as *mut u16, c);
    }
}

#[inline]
pub fn psrlw_scalar(dst: &mut Xmm, count: u8) {
    if count >= 16 {
        dst[0] = 0;
        dst[1] = 0;
        return;
    }
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [u16; 8]) };
    for i in 0..8 {
        d[i] >>= count;
    }
}

#[inline]
pub fn psrlw_xmm(dst: &mut Xmm, count: u8) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 && count < 16 {
            unsafe { psrlw_native_sse2(dst, count) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon && count < 16 {
            unsafe { psrlw_native_neon(dst, count) };
            return;
        }
    }
    psrlw_scalar(dst, count);
}

// --- PSRLD (shift right logical dwords) ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn psrld_native_sse2(dst: &mut Xmm, count: u8) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let cnt = _mm_cvtsi64_si128(count as i64);
        let c = _mm_srl_epi32(a, cnt);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

/// NEON implementation of PSRLD (packed doubleword logical right shift).
///
/// # Translation Strategy
/// ARM NEON `vshlq_u32` with **negative** shift count performs right shift:
/// 1. `vld1q_u32(dst)` loads 4 dwords into NEON register
/// 2. `vdupq_n_s32(-(count as i32))` broadcasts **negated** count to all lanes
/// 3. `vshlq_u32(a, shift)` - negative shift value causes right shift
/// 4. `vst1q_u32(dst, c)` stores result back
///
/// **Key NEON quirk**: `vshlq` direction is determined by shift sign:
/// - Positive shift value → left shift
/// - Negative shift value → right shift
///
/// # Dispatch Logic (`psrld_xmm`)
/// ```text
/// if NEON available && count < 32:
///     psrld_native_neon(dst, count)  // NEON path
/// else:
///     psrld_scalar(dst, count)       // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`psrld_scalar`)
/// ```text
/// if count >= 32:
///     dst[0] = 0; dst[1] = 0;  // All bits shifted out → zero
/// else:
///     for each dword: dword >>= count;
/// ```
///
/// # Performance
/// Single-cycle throughput when count < 32.
///
/// # Correctness
/// - Shift count 0: No-op (value unchanged)
/// - Shift count 1-31: Logical right shift, zeros shifted in from left
/// - Shift count >= 32: All bits shifted out, result is zero
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn psrld_native_neon(dst: &mut Xmm, count: u8) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u32(dst.as_ptr() as *const u32);
        // Negative shift for right shift (NEON uses negative values for right shifts)
        let shift = vdupq_n_s32(-(count as i32));
        let c = vshlq_u32(a, shift);
        vst1q_u32(dst.as_mut_ptr() as *mut u32, c);
    }
}

#[inline]
pub fn psrld_scalar(dst: &mut Xmm, count: u8) {
    if count >= 32 {
        dst[0] = 0;
        dst[1] = 0;
        return;
    }
    let d = unsafe { &mut *(dst as *mut Xmm as *mut [u32; 4]) };
    for i in 0..4 {
        d[i] >>= count;
    }
}

#[inline]
pub fn psrld_xmm(dst: &mut Xmm, count: u8) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 && count < 32 {
            unsafe { psrld_native_sse2(dst, count) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon && count < 32 {
            unsafe { psrld_native_neon(dst, count) };
            return;
        }
    }
    psrld_scalar(dst, count);
}

// --- PSRLQ (shift right logical qwords) ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
pub(super) unsafe fn psrlq_native_sse2(dst: &mut Xmm, count: u8) {
    use std::arch::x86_64::*;

    // The feature-gated caller supplies full-width registers. Unaligned
    // loads and stores access only the bytes of those register arrays.
    unsafe {
        let a = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
        let cnt = _mm_cvtsi64_si128(count as i64);
        let c = _mm_srl_epi64(a, cnt);
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, c);
    }
}

/// NEON implementation of PSRLQ (packed quadword logical right shift).
///
/// # Translation Strategy
/// ARM NEON `vshlq_u64` with **negative** shift count performs right shift:
/// 1. `vld1q_u64(dst)` loads 2 qwords into NEON register
/// 2. `vdupq_n_s64(-(count as i64))` broadcasts **negated** count to both lanes
/// 3. `vshlq_u64(a, shift)` - negative shift value causes right shift
/// 4. `vst1q_u64(dst, c)` stores result back
///
/// **Key NEON quirk**: `vshlq` direction is determined by shift sign:
/// - Positive shift value → left shift
/// - Negative shift value → right shift
///
/// # Dispatch Logic (`psrlq_xmm`)
/// ```text
/// if NEON available && count < 64:
///     psrlq_native_neon(dst, count)  // NEON path
/// else:
///     psrlq_scalar(dst, count)       // Scalar fallback
/// ```
///
/// # Scalar Fallback Behavior (`psrlq_scalar`)
/// ```text
/// if count >= 64:
///     dst[0] = 0; dst[1] = 0;  // All bits shifted out → zero
/// else:
///     dst[0] >>= count; dst[1] >>= count;
/// ```
///
/// # Performance
/// Single-cycle throughput when count < 64.
///
/// # Correctness
/// - Shift count 0: No-op (value unchanged)
/// - Shift count 1-63: Logical right shift, zeros shifted in from left
/// - Shift count >= 64: All bits shifted out, result is zero
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn psrlq_native_neon(dst: &mut Xmm, count: u8) {
    use std::arch::aarch64::*;
    unsafe {
        let a = vld1q_u64(dst.as_ptr() as *const u64);
        // Negative shift for right shift (NEON uses negative values for right shifts)
        let shift = vdupq_n_s64(-(count as i64));
        let c = vshlq_u64(a, shift);
        vst1q_u64(dst.as_mut_ptr() as *mut u64, c);
    }
}

#[inline]
pub fn psrlq_scalar(dst: &mut Xmm, count: u8) {
    if count >= 64 {
        dst[0] = 0;
        dst[1] = 0;
        return;
    }
    dst[0] >>= count;
    dst[1] >>= count;
}

#[inline]
pub fn psrlq_xmm(dst: &mut Xmm, count: u8) {
    #[cfg(target_arch = "x86_64")]
    {
        if SimdCapabilities::get().sse2 && count < 64 {
            unsafe { psrlq_native_sse2(dst, count) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if SimdCapabilities::get().neon && count < 64 {
            unsafe { psrlq_native_neon(dst, count) };
            return;
        }
    }
    psrlq_scalar(dst, count);
}
