//! Hash tables for small integer keys that the guest cannot choose freely.
//!
//! Lookups in them accompany single guest instructions, for which the default
//! hasher of the standard library is too slow.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};

/// FxHash. The low bits of a hash depend only on the low bits of the integers,
/// so a key should be a page number rather than the address of a page.
#[derive(Default)]
pub(crate) struct IntHasher(u64);

impl Hasher for IntHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }

    #[inline(always)]
    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline(always)]
    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct BuildIntHasher;

impl BuildHasher for BuildIntHasher {
    type Hasher = IntHasher;

    #[inline(always)]
    fn build_hasher(&self) -> Self::Hasher {
        IntHasher(0)
    }
}

pub(crate) type IntMap<K, V> = HashMap<K, V, BuildIntHasher>;
pub(crate) type IntSet<K> = HashSet<K, BuildIntHasher>;
