//! The compression function using the x86 SHA extensions (Intel SDM volume 2,
//! `SHA256RNDS2`, `SHA256MSG1` and `SHA256MSG2`).
//!
//! Each block is one chain of 32 dependent `SHA256RNDS2` instructions and the
//! addition of the previous hash value, so their latency bounds the speed for a
//! single message. That bound is 131 cycles per block on Raptor Cove (32
//! instructions of 4 cycles, and 3 for an addition between two of them) and 98
//! on Gracemont (32 of 3, and 2). Measured side by side, this function takes at
//! most half a percent longer than the bare chain. The message schedule runs
//! beside the chain and does not delay it, so assembly with another instruction
//! order is no faster.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::{BLOCK, K};

/// {A,B,E,F} and {C,D,G,H}, most significant lane first, as `SHA256RNDS2`
/// takes them.
type State = (__m128i, __m128i);

/// Compresses `blocks` and returns true if the host has the instructions.
/// Otherwise leaves `state` unchanged.
pub(crate) fn compress(state: &mut [u32; 8], blocks: &[[u8; BLOCK]]) -> bool {
    let supported = is_x86_feature_detected!("sha")
        && is_x86_feature_detected!("ssse3")
        && is_x86_feature_detected!("sse2");
    if supported {
        // SAFETY: The host reports every feature that `compress_sha` enables.
        unsafe { compress_sha(state, blocks) };
    }
    supported
}

// The SHA instructions have no VEX encoding. While the upper half of any YMM
// register is in use, each change between them and VEX-encoded instructions
// costs a microcode assist on Raptor Cove, which made this function 130 times
// slower. The compiler clears the upper halves before a call but not inside a
// function, so this must not become part of a caller that uses YMM registers.
// That happens when `sha` is enabled at compile time, as `target-cpu=native`
// does.
#[inline(never)]
#[target_feature(enable = "sha,sse2,ssse3")]
fn compress_sha(state: &mut [u32; 8], blocks: &[[u8; BLOCK]]) {
    // Callers often pass one block, so the state is usually what the previous
    // call has just stored. Each load must read exactly one of those stores: a
    // load that spans both waits until they reach the cache.
    let (words, _) = state.as_chunks::<4>();
    let abcd = load_words(&words[0]);
    let efgh = load_words(&words[1]);
    let mut hash = (low_pairs(efgh, abcd), high_pairs(efgh, abcd));

    // Reverse the bytes within each 32-bit lane.
    let big_endian = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
    let (constants, _) = K.as_chunks::<4>();

    for block in blocks {
        let (lanes, _) = block.as_chunks::<16>();
        // Each vector holds four schedule words. `w0` is always the oldest.
        let mut w0 = _mm_shuffle_epi8(load_bytes(&lanes[0]), big_endian);
        let mut w1 = _mm_shuffle_epi8(load_bytes(&lanes[1]), big_endian);
        let mut w2 = _mm_shuffle_epi8(load_bytes(&lanes[2]), big_endian);
        let mut w3 = _mm_shuffle_epi8(load_bytes(&lanes[3]), big_endian);

        let mut working = four_rounds(hash, w0, &constants[0]);
        working = four_rounds(working, w1, &constants[1]);
        working = four_rounds(working, w2, &constants[2]);
        working = four_rounds(working, w3, &constants[3]);

        for group in [4, 8, 12] {
            w0 = extend(w0, w1, w2, w3);
            working = four_rounds(working, w0, &constants[group]);
            w1 = extend(w1, w2, w3, w0);
            working = four_rounds(working, w1, &constants[group + 1]);
            w2 = extend(w2, w3, w0, w1);
            working = four_rounds(working, w2, &constants[group + 2]);
            w3 = extend(w3, w0, w1, w2);
            working = four_rounds(working, w3, &constants[group + 3]);
        }

        hash = (
            _mm_add_epi32(hash.0, working.0),
            _mm_add_epi32(hash.1, working.1),
        );
    }

    let (abef, cdgh) = hash;
    let (words, _) = state.as_chunks_mut::<4>();
    store_words(&mut words[0], high_pairs(abef, cdgh));
    store_words(&mut words[1], low_pairs(abef, cdgh));
}

/// Returns {y0,y1,x0,x1}, most significant lane first.
#[inline]
#[target_feature(enable = "sse2")]
fn low_pairs(x: __m128i, y: __m128i) -> __m128i {
    let pairs = _mm_shuffle_ps::<0b00_01_00_01>(_mm_castsi128_ps(x), _mm_castsi128_ps(y));
    _mm_castps_si128(pairs)
}

/// Returns {y2,y3,x2,x3}, most significant lane first.
#[inline]
#[target_feature(enable = "sse2")]
fn high_pairs(x: __m128i, y: __m128i) -> __m128i {
    let pairs = _mm_shuffle_ps::<0b10_11_10_11>(_mm_castsi128_ps(x), _mm_castsi128_ps(y));
    _mm_castps_si128(pairs)
}

/// Returns schedule words `t..t + 4`, given words `t - 16..t` in order.
#[inline]
#[target_feature(enable = "sha,sse2,ssse3")]
fn extend(w16: __m128i, w12: __m128i, w8: __m128i, w4: __m128i) -> __m128i {
    let partial = _mm_add_epi32(_mm_sha256msg1_epu32(w16, w12), _mm_alignr_epi8::<4>(w4, w8));
    _mm_sha256msg2_epu32(partial, w4)
}

/// Runs four rounds with schedule words `w` and round constants `k`.
#[inline]
#[target_feature(enable = "sha,sse2")]
fn four_rounds((abef, cdgh): State, w: __m128i, k: &[u32; 4]) -> State {
    let wk = _mm_add_epi32(w, load_words(k));
    // Two rounds turn the old {A,B,E,F} into the new {C,D,G,H}, so the
    // registers exchange roles after each instruction.
    let cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
    let abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32::<0x0e>(wk));
    (abef, cdgh)
}

#[inline]
#[target_feature(enable = "sse2")]
fn load_bytes(bytes: &[u8; 16]) -> __m128i {
    // SAFETY: The array holds 16 initialized bytes, and MOVDQU has no
    // alignment requirement.
    unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "sse2")]
fn load_words(words: &[u32; 4]) -> __m128i {
    // SAFETY: The array holds 16 initialized bytes, and MOVDQU has no
    // alignment requirement.
    unsafe { _mm_loadu_si128(words.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "sse2")]
fn store_words(words: &mut [u32; 4], value: __m128i) {
    // SAFETY: The array has room for 16 bytes, and MOVDQU has no alignment
    // requirement.
    unsafe { _mm_storeu_si128(words.as_mut_ptr().cast(), value) }
}
