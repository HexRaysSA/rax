//! The compression function using the AArch64 SHA-256 instructions (Arm ARM
//! C7.2, `SHA256H`, `SHA256H2`, `SHA256SU0` and `SHA256SU1`).

use std::arch::aarch64::*;
use std::arch::{asm, is_aarch64_feature_detected};

use crate::{BLOCK, K};

/// {a,b,c,d} and {e,f,g,h}, least significant lane first, as `SHA256H` takes
/// them.
type State = (uint32x4_t, uint32x4_t);

/// Compresses `blocks` and returns true if the host has the instructions.
/// Otherwise leaves `state` unchanged.
pub(crate) fn compress(state: &mut [u32; 8], blocks: &[[u8; BLOCK]]) -> bool {
    let supported = is_aarch64_feature_detected!("sha2");
    if supported {
        // SAFETY: The host reports the feature that `compress_sha2` enables.
        unsafe { compress_sha2(state, blocks) };
    }
    supported
}

#[target_feature(enable = "neon,sha2")]
fn compress_sha2(state: &mut [u32; 8], blocks: &[[u8; BLOCK]]) {
    let (words, _) = state.as_chunks::<4>();
    let mut hash = (load_words(&words[0]), load_words(&words[1]));
    let (constants, _) = K.as_chunks::<4>();

    for block in blocks {
        let (lanes, _) = block.as_chunks::<16>();
        // Each vector holds four schedule words. `w0` is always the oldest.
        let mut w0 = load_big_endian(&lanes[0]);
        let mut w1 = load_big_endian(&lanes[1]);
        let mut w2 = load_big_endian(&lanes[2]);
        let mut w3 = load_big_endian(&lanes[3]);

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

        hash = (vaddq_u32(hash.0, working.0), vaddq_u32(hash.1, working.1));
    }

    let (words, _) = state.as_chunks_mut::<4>();
    store_words(&mut words[0], hash.0);
    store_words(&mut words[1], hash.1);
}

/// Returns schedule words `t..t + 4`, given words `t - 16..t` in order.
#[inline]
#[target_feature(enable = "neon,sha2")]
fn extend(w16: uint32x4_t, w12: uint32x4_t, w8: uint32x4_t, w4: uint32x4_t) -> uint32x4_t {
    vsha256su1q_u32(vsha256su0q_u32(w16, w12), w8, w4)
}

/// Runs four rounds with schedule words `w` and round constants `k`.
///
/// Both instructions take the state from before the four rounds and overwrite
/// half of it, so one half needs a copy. With the intrinsics, LLVM gives the
/// copy to the first instruction. This block gives it to the second, so that
/// the first need not wait for it. The gain is an estimate: it has not been
/// measured on AArch64 hardware.
#[inline]
#[target_feature(enable = "neon,sha2")]
fn four_rounds((mut abcd, mut efgh): State, w: uint32x4_t, k: &[u32; 4]) -> State {
    let wk = vaddq_u32(w, load_words(k));
    // SAFETY: The instructions only read and write the declared vector
    // registers, and this function enables the feature that they need.
    unsafe {
        asm!(
            "mov {copy:v}.16b, {abcd:v}.16b",
            "sha256h {abcd:q}, {efgh:q}, {wk:v}.4s",
            "sha256h2 {efgh:q}, {copy:q}, {wk:v}.4s",
            abcd = inout(vreg) abcd,
            efgh = inout(vreg) efgh,
            wk = in(vreg) wk,
            copy = out(vreg) _,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    (abcd, efgh)
}

/// Loads four big-endian words.
#[inline]
#[target_feature(enable = "neon")]
fn load_big_endian(bytes: &[u8; 16]) -> uint32x4_t {
    // SAFETY: The array holds 16 initialized bytes, and LD1 of bytes has no
    // alignment requirement.
    let bytes = unsafe { vld1q_u8(bytes.as_ptr()) };
    vreinterpretq_u32_u8(vrev32q_u8(bytes))
}

#[inline]
#[target_feature(enable = "neon")]
fn load_words(words: &[u32; 4]) -> uint32x4_t {
    // SAFETY: The array holds four initialized, aligned words.
    unsafe { vld1q_u32(words.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn store_words(words: &mut [u32; 4], value: uint32x4_t) {
    // SAFETY: The array has room for four aligned words.
    unsafe { vst1q_u32(words.as_mut_ptr(), value) }
}
