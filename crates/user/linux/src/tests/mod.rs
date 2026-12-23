//! Linux personality unit tests.
//!
//! Host-service fixtures require the Unix host profile. The closed embedding,
//! scheduler, syscall-entry, EL0 identification register, resource limits,
//! sealing, restartable sequences, ELF-loader, and stack contracts run on every
//! host.

#[cfg(unix)]
mod arm;
mod el0_id;
mod embedding;
mod entry;
mod filesystem;
pub(super) mod harness;
#[cfg(unix)]
mod i386;
#[cfg(unix)]
mod io;
#[cfg(unix)]
mod ipc;
mod loader;
mod memory;
#[cfg(unix)]
mod network;
mod processes;
mod scheduling;
#[cfg(unix)]
mod signals;
mod stack;
mod tracing;
