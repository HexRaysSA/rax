//! Supplied files and devices, workspace volumes and record locks.

use super::harness;

mod devices;
mod supplied;
#[cfg(unix)]
mod timed_locks;
mod workspace;
