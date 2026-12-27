//! A map from the encodings of system registers to their values.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Values of the registers with the encodings `op0:op1:CRn:CRm:op2`.
pub type EncodingMap = HashMap<u16, u64, BuildHasherDefault<EncodingHasher>>;

/// Hasher for register encodings. The CPU looks up the FP trap controls before
/// it runs native code or an FP instruction, which the default hasher would
/// dominate.
#[derive(Default)]
pub struct EncodingHasher(u64);

impl Hasher for EncodingHasher {
    fn finish(&self) -> u64 {
        // The table uses the low and the high bits. An odd factor keeps the low
        // bits of different encodings apart and spreads them over the high ones.
        self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = self.0 << 8 | u64::from(byte);
        }
    }

    fn write_u16(&mut self, encoding: u16) {
        self.0 = u64::from(encoding);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::hash::{BuildHasher, BuildHasherDefault};

    use super::EncodingHasher;

    #[test]
    fn every_encoding_has_its_own_hash() {
        let build = BuildHasherDefault::<EncodingHasher>::default();
        let hashes: HashSet<u64> = (0..=u16::MAX)
            .map(|encoding| build.hash_one(encoding))
            .collect();
        assert_eq!(hashes.len(), 1 << 16);
    }

    #[test]
    fn the_registers_of_a_table_rarely_share_a_position() {
        // The encodings of all registers of EL2 with one CRn, in a table with
        // twice as many positions.
        let build = BuildHasherDefault::<EncodingHasher>::default();
        let positions: HashSet<u64> = (0..128)
            .map(|register| build.hash_one(0xe080_u16 | register) & 0xff)
            .collect();
        assert_eq!(positions.len(), 128);
    }
}
