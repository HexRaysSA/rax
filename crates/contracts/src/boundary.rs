//! Backend-owned exclusion held across a complete checkpoint operation.

use rax_core::error::{Error, Result};
use rax_core::time::Instant;
use std::sync::RwLock;

trait Held {}
impl<T> Held for T {}

/// A stopped backend boundary. Only a producing backend can issue a matching
/// owner identity; hardware operations use it without recursively taking the
/// exclusion lock. The lease remains on the calling checkpoint thread.
pub struct CheckpointBoundary<'a> {
    owner: Option<&'a RwLock<()>>,
    clock: Option<(Instant, u64)>,
    _lease: Box<dyn Held + 'a>,
}

impl<'a> CheckpointBoundary<'a> {
    pub fn empty() -> Self {
        Self {
            owner: None,
            clock: None,
            _lease: Box::new(()),
        }
    }

    /// Retain the backend's writer lease and borrow its private exclusion lock
    /// as the identity of this stopped VM for the duration of the operation.
    pub fn held<T: 'a>(owner: &'a RwLock<()>, lease: T) -> Self {
        Self {
            owner: Some(owner),
            clock: None,
            _lease: Box::new(lease),
        }
    }

    /// Sample the native clock while acquiring the boundary. A consumer of an
    /// existing boundary cannot replace its saved clock sample.
    pub fn held_with_native_clock<T: 'a>(
        owner: &'a RwLock<()>,
        lease: T,
        read: impl FnOnce() -> u64,
    ) -> Self {
        let mut boundary = Self::held(owner, lease);
        let before = Instant::now();
        let ticks = read();
        let after = Instant::now();
        // The SDK clock read occurred inside this interval. The midpoint
        // minimizes the maximum difference from the unknown sample point.
        boundary.clock = Some((before + after.duration_since(before) / 2, ticks));
        boundary
    }

    pub fn host_clock_sample(&self) -> Option<Instant> {
        self.clock.map(|(instant, _)| instant)
    }

    pub fn native_clock_sample(&self) -> Option<u64> {
        self.clock.map(|(_, ticks)| ticks)
    }

    pub fn require_owner(&self, owner: &RwLock<()>) -> Result<()> {
        if self.owner.is_some_and(|held| std::ptr::eq(held, owner)) {
            Ok(())
        } else {
            Err(Error::InvalidConfig(
                "checkpoint boundary belongs to another backend VM".into(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_clock_is_sampled_while_entry_is_excluded() {
        let lock = RwLock::new(());
        let boundary =
            CheckpointBoundary::held_with_native_clock(&lock, lock.write().unwrap(), || {
                assert!(lock.try_read().is_err());
                17
            });

        assert_eq!(boundary.native_clock_sample(), Some(17));
        assert!(boundary.host_clock_sample().is_some());
    }

    #[test]
    fn only_the_producing_vm_can_use_the_held_boundary() {
        let owner = RwLock::new(());
        let other = RwLock::new(());

        assert!(CheckpointBoundary::empty().require_owner(&owner).is_err());
        let boundary = CheckpointBoundary::held(&owner, owner.write().unwrap());
        boundary.require_owner(&owner).unwrap();
        assert!(boundary.require_owner(&other).is_err());
        assert!(owner.try_read().is_err());

        drop(boundary);
        assert!(owner.try_read().is_ok());
    }
}
