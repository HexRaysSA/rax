//! Identity of the contents of a table that the threads of a core share.
use std::sync::atomic::{AtomicU64, Ordering};

/// Tables with the same version have the same contents. Every change takes a
/// number of its own, also in two copies of one processor. The default
/// belongs to the default contents.
///
/// A version is not part of the architectural state. Comparisons ignore it
/// and checkpoints do not contain it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Version(u64);

impl Version {
    pub fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }

    pub fn number(self) -> u64 {
        self.0
    }
}

impl PartialEq for Version {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for Version {}
