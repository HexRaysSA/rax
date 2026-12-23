//! Compression functions for x86 hosts, fastest first.

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2;
pub(crate) mod sha;

use crate::BLOCK;

/// Compresses `blocks` and returns true if the host supports a function here.
/// Otherwise leaves `state` unchanged.
pub(crate) fn compress(state: &mut [u32; 8], blocks: &[[u8; BLOCK]]) -> bool {
    if sha::compress(state, blocks) {
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    if avx2::compress(state, blocks) {
        return true;
    }
    false
}
