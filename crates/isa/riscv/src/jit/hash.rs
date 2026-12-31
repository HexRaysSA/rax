//! Maps and sets by addresses and numbers. An exit whose region was found through
//! a fenced translation searches several of them, so their hash takes few cycles.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

pub(super) type NumberMap<K, V> = HashMap<K, V, BuildHasherDefault<NumberHasher>>;
pub(super) type NumberSet<K> = HashSet<K, BuildHasherDefault<NumberHasher>>;

/// Hasher for keys of integers that differ in few bits.
#[derive(Default)]
pub(super) struct NumberHasher(u64);

impl Hasher for NumberHasher {
    fn finish(&self) -> u64 {
        // The table takes its position from the low bits.
        self.0 ^ self.0 >> 32
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(byte.into());
        }
    }

    fn write_u8(&mut self, number: u8) {
        self.write_u64(number.into());
    }

    fn write_u32(&mut self, number: u32) {
        self.write_u64(number.into());
    }

    fn write_u64(&mut self, number: u64) {
        let mixed = self.0.rotate_left(23) ^ number;
        self.0 = (mixed ^ mixed >> 32).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::BuildHasher;

    fn hash(key: impl std::hash::Hash) -> u64 {
        BuildHasherDefault::<NumberHasher>::default().hash_one(key)
    }

    /// Addresses of code are even and close to each other, and the pages of an
    /// address space differ in bits 38:12. The table uses the low bits as the
    /// position and the seven high ones to tell its entries apart.
    #[test]
    fn close_numbers_have_different_positions() {
        for (name, distance) in [("code", 2u64), ("pages", 1 << 12), ("spaces", 1 << 44)] {
            let count = 4096;
            let hashes: Vec<_> = (0..count).map(|index| hash(index * distance)).collect();
            let positions: HashSet<_> = hashes.iter().map(|hash| hash % (2 * count)).collect();
            let tags: HashSet<_> = hashes.iter().map(|hash| hash >> 57).collect();
            // Random numbers would have 3,223 positions.
            assert!(positions.len() > 2800, "{name}: {}", positions.len());
            assert_eq!(tags.len(), 128, "{name}");
        }
    }

    #[test]
    fn every_part_of_a_key_counts() {
        let keys = [
            (0u64, 0u64, 0u8),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 1, 0),
        ];
        let hashes: HashSet<_> = keys.map(hash).into_iter().collect();
        assert_eq!(hashes.len(), keys.len());
    }
}
