//! Backend-owned exclusion held across a complete checkpoint operation.

use crate::error::{Error, Result};
use crate::host::time::Instant;

trait Held {}
impl<T> Held for T {}

/// A stopped backend boundary. Only a producing backend can issue a matching
/// owner identity; hardware operations use it without recursively taking the
/// exclusion lock. The lease remains on the calling checkpoint thread.
pub struct CheckpointBoundary<'a> {
    owner: Option<usize>,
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

    pub(crate) fn held<T: 'a>(owner: usize, lease: T) -> Self {
        Self {
            owner: Some(owner),
            clock: None,
            _lease: Box::new(lease),
        }
    }

    #[cfg(all(
        feature = "hvf",
        any(test, all(target_os = "macos", target_arch = "x86_64"))
    ))]
    pub(crate) fn with_native_clock(mut self, read: impl FnOnce() -> u64) -> Self {
        let before = Instant::now();
        let ticks = read();
        let after = Instant::now();
        // The SDK clock read occurred inside this interval. The midpoint
        // minimizes the maximum difference from the unknown sample point.
        self.clock = Some((before + after.duration_since(before) / 2, ticks));
        self
    }

    pub(crate) fn host_clock_sample(&self) -> Option<Instant> {
        self.clock.map(|(instant, _)| instant)
    }

    #[cfg(all(
        feature = "hvf",
        any(test, all(target_os = "macos", target_arch = "x86_64"))
    ))]
    pub(crate) fn native_clock_sample(&self) -> Option<u64> {
        self.clock.map(|(_, ticks)| ticks)
    }

    pub(crate) fn require_owner(&self, owner: usize) -> Result<()> {
        if self.owner == Some(owner) {
            Ok(())
        } else {
            Err(Error::InvalidConfig(
                "checkpoint boundary belongs to another backend VM".into(),
            ))
        }
    }
}
