//! Mappings, locking, sealing and access to another process's memory.

use super::harness;

#[cfg(unix)]
mod mlock;
mod mseal;
#[cfg(unix)]
mod procmem;
#[cfg(unix)]
mod syscall_mm;
