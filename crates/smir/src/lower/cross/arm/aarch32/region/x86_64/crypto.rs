//! Advanced SIMD AES rounds and the 64-bit polynomial multiply.

use super::super::vector::Crypto;
use super::Emitter;
use super::sse::{Aes, Packed};
use super::vector::{FIRST, RESULT, SECOND};

impl Emitter {
    pub(super) fn crypto(&mut self, op: Crypto, d: u8, n: u8, m: u8) {
        match op {
            Crypto::Aese | Crypto::Aesd => {
                self.load_vector(SECOND, m, true);
                // The guest adds the round key first, and the host last. A
                // key of zero removes that step.
                let last_round = if op == Crypto::Aese {
                    Aes::EncryptLast
                } else {
                    Aes::DecryptLast
                };
                self.load_vector(RESULT, d, true);
                self.asm.packed(Packed::Xor, RESULT, SECOND);
                self.asm.packed(Packed::Xor, FIRST, FIRST);
                self.asm.aes(last_round, RESULT, FIRST);
            }
            Crypto::Aesmc => {
                self.load_vector(RESULT, m, true);
                self.asm.aes_mix_columns(RESULT, FIRST);
            }
            Crypto::Aesimc => {
                self.load_vector(SECOND, m, true);
                self.asm.aes(Aes::InverseMixColumns, RESULT, SECOND);
            }
            Crypto::Pmull64 => {
                self.load_vector(SECOND, m, false);
                self.load_vector(RESULT, n, false);
                self.asm.carryless_multiply(RESULT, SECOND);
            }
            Crypto::Sha1c
            | Crypto::Sha1p
            | Crypto::Sha1m
            | Crypto::Sha1h
            | Crypto::Sha1su0
            | Crypto::Sha1su1
            | Crypto::Sha256h
            | Crypto::Sha256h2
            | Crypto::Sha256su0
            | Crypto::Sha256su1 => {
                self.hash(op, d, n, m);
                return;
            }
        }
        self.store_vector(d, RESULT, true);
    }
}
