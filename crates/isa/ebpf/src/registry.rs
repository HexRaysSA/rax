//! Functions and host helpers by the 32-bit key that a call names.

use std::collections::HashMap;
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

/// Hasher for 32-bit keys. The host chooses the keys, so it only has to
/// spread them.
#[derive(Clone, Copy, Debug, Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u32(u32::from(byte));
        }
    }

    fn write_u32(&mut self, key: u32) {
        // 2^64 divided by the golden ratio, rounded to an odd number.
        const MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;
        self.0 = (self.0.rotate_left(32) ^ u64::from(key)).wrapping_mul(MULTIPLIER);
    }
}

/// Entries by 32-bit key.
///
/// The version identifies the entries without a comparison: two registries of
/// the same version have the same keys, with the same functions.
pub struct Registry<V> {
    entries: HashMap<u32, V, BuildHasherDefault<KeyHasher>>,
    version: u64,
}

impl<V> Default for Registry<V> {
    fn default() -> Self {
        Self {
            entries: HashMap::default(),
            version: 0,
        }
    }
}

impl<V> fmt::Debug for Registry<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Registry")
            .field("entries", &self.entries.len())
            .field("version", &self.version)
            .finish()
    }
}

impl<V> Registry<V> {
    /// Take a version that no registry had before.
    fn change(&mut self) {
        static LAST: AtomicU64 = AtomicU64::new(0);
        self.version = LAST.fetch_add(1, Ordering::Relaxed) + 1;
    }

    /// Bind `key` to `value` and return what it was bound to.
    pub fn insert(&mut self, key: u32, value: V) -> Option<V> {
        self.change();
        self.entries.insert(key, value)
    }

    /// Unbind `key` and return what it was bound to.
    pub fn remove(&mut self, key: u32) -> Option<V> {
        self.change();
        self.entries.remove(&key)
    }

    /// What `key` is bound to.
    pub fn get(&self, key: u32) -> Option<&V> {
        self.entries.get(&key)
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing is registered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The entries in no particular order.
    pub fn iter(&self) -> impl Iterator<Item = (u32, &V)> {
        self.entries.iter().map(|(&key, value)| (key, value))
    }

    /// Version of the current entries.
    pub fn version(&self) -> u64 {
        self.version
    }
}

impl<F: ?Sized> Registry<Box<F>> {
    /// The function behind `key`, to call it. The binding stays the same.
    pub(crate) fn function(&mut self, key: u32) -> Option<&mut F> {
        self.entries.get_mut(&key).map(|function| &mut **function)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_change_with_the_entries() {
        let mut functions = Registry::default();
        assert!(functions.is_empty());
        assert_eq!(functions.version(), Registry::<u64>::default().version());
        assert_eq!(functions.insert(7, 0x100), None);
        let first = functions.version();
        assert_eq!(functions.insert(7, 0x200), Some(0x100));
        let second = functions.version();
        assert_eq!(functions.get(7), Some(&0x200));
        assert_eq!(functions.get(8), None);
        assert_eq!(functions.iter().collect::<Vec<_>>(), [(7, &0x200)]);
        assert_eq!(functions.remove(7), Some(0x200));
        assert_eq!(functions.len(), 0);

        let mut other = Registry::default();
        other.insert(7, 0x100);
        let versions = [0, first, second, functions.version(), other.version()];
        let mut distinct = versions.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), versions.len());
    }

    #[test]
    fn calls_keep_the_version() {
        let mut helpers: Registry<Box<dyn FnMut() -> u32>> = Registry::default();
        let mut calls = 0;
        helpers.insert(
            1,
            Box::new(move || {
                calls += 1;
                calls
            }),
        );
        let version = helpers.version();
        assert_eq!(helpers.function(1).unwrap()(), 1);
        assert_eq!(helpers.function(1).unwrap()(), 2);
        assert!(helpers.function(2).is_none());
        assert_eq!(helpers.version(), version);
    }
}
