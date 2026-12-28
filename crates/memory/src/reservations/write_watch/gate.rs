//! A write watch ends the direct stores of the whole process, and the tests of
//! this crate run at the same time. Tests that create a watch and tests that
//! expect direct stores therefore exclude each other.
//!
//! A test takes its guard before anything else, so that the guard lives longer
//! than the watches.

use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

static GATE: RwLock<()> = RwLock::new(());

/// While the guard exists, no test has a write watch.
pub(in crate::reservations) fn without_watches() -> RwLockReadGuard<'static, ()> {
    GATE.read().unwrap_or_else(PoisonError::into_inner)
}

/// While the guard exists, only the calling test has write watches.
pub(in crate::reservations) fn with_watches() -> RwLockWriteGuard<'static, ()> {
    GATE.write().unwrap_or_else(PoisonError::into_inner)
}
