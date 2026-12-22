//! SHA-256 (FIPS 180-4, sections 5 and 6.2).
//!
//! Checkpoints and storage configurations persist these digests, so the output
//! is a compatibility surface.
//!
//! Disk images and guest memory reach many gigabytes, so the compression
//! function has a version for each instruction set that speeds it up. The host
//! picks one at run time:
//!
//! | Host | Function |
//! |---|---|
//! | x86 and x86-64 with the SHA extensions | `x86/sha.rs` |
//! | x86-64 with AVX2 and BMI2 | `x86/avx2.rs` |
//! | AArch64 with the SHA-256 instructions | `aarch64.rs` |
//! | any other | `portable.rs` |
//!
//! One message cannot use more than one core. [`OverlappedSha256`] and
//! [`digest_while`] hash on a second thread while the caller reads, compresses
//! or decodes the same bytes.

#[cfg(target_arch = "aarch64")]
mod aarch64;
mod overlapped;
mod portable;
#[cfg(test)]
mod tests;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86;

pub use overlapped::{OverlappedSha256, digest_while};

use std::fmt::Write;

/// Block size in bytes.
const BLOCK: usize = 64;

/// Offset of the big-endian message length, in bits, within the final block.
const LENGTH_OFFSET: usize = BLOCK - 8;

/// Initial hash value, FIPS 180-4 section 5.3.3.
const INITIAL_STATE: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// Round constants, FIPS 180-4 section 4.2.2.
#[rustfmt::skip]
const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Incremental SHA-256 state.
#[derive(Clone, Debug)]
pub struct Sha256 {
    state: [u32; 8],
    /// Input not yet compressed. The first `length % 64` bytes are valid.
    buffer: [u8; BLOCK],
    /// Message length so far, in bytes.
    length: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: INITIAL_STATE,
            buffer: [0; BLOCK],
            length: 0,
        }
    }

    /// Hashes one complete message.
    pub fn digest(data: impl AsRef<[u8]>) -> [u8; 32] {
        let mut hasher = Self::new();
        hasher.update(data);
        hasher.finalize()
    }

    /// Appends `data` to the message.
    pub fn update(&mut self, data: impl AsRef<[u8]>) {
        let mut data = data.as_ref();
        let buffered = self.buffered();
        self.length += data.len() as u64;

        if buffered != 0 {
            let room = BLOCK - buffered;
            if data.len() < room {
                self.buffer[buffered..buffered + data.len()].copy_from_slice(data);
                return;
            }
            let (head, rest) = data.split_at(room);
            self.buffer[buffered..].copy_from_slice(head);
            compress(&mut self.state, std::slice::from_ref(&self.buffer));
            data = rest;
        }

        let (blocks, tail) = data.as_chunks::<BLOCK>();
        if !blocks.is_empty() {
            compress(&mut self.state, blocks);
        }
        self.buffer[..tail.len()].copy_from_slice(tail);
    }

    /// Pads the message (FIPS 180-4 section 5.1.1) and returns its digest.
    pub fn finalize(mut self) -> [u8; 32] {
        let buffered = self.buffered();
        let bits = self.length * 8;

        self.buffer[buffered] = 0x80;
        self.buffer[buffered + 1..].fill(0);
        if buffered >= LENGTH_OFFSET {
            compress(&mut self.state, std::slice::from_ref(&self.buffer));
            self.buffer.fill(0);
        }
        self.buffer[LENGTH_OFFSET..].copy_from_slice(&bits.to_be_bytes());
        compress(&mut self.state, std::slice::from_ref(&self.buffer));

        let mut digest = [0; 32];
        for (bytes, word) in digest.chunks_exact_mut(4).zip(self.state) {
            bytes.copy_from_slice(&word.to_be_bytes());
        }
        digest
    }

    fn buffered(&self) -> usize {
        (self.length % BLOCK as u64) as usize
    }
}

/// Lowercase hexadecimal, most significant nibble first.
pub fn hex(bytes: impl AsRef<[u8]>) -> String {
    let bytes = bytes.as_ref();
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(text, "{byte:02x}").expect("writing to a String cannot fail");
    }
    text
}

fn compress(state: &mut [u32; 8], blocks: &[[u8; BLOCK]]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if x86::compress(state, blocks) {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if aarch64::compress(state, blocks) {
        return;
    }
    portable::compress(state, blocks);
}
