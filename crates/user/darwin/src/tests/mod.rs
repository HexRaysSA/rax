//! Darwin personality unit tests.
//!
//! The closed embedding, scheduler, supplied-file, memory and debug-state
//! contracts run on every host. Tests that open host descriptors require the
//! Unix host profile.

mod embedding;
mod filesystem;
pub(super) mod harness;
mod io;
mod memory;
mod processes;
mod scheduling;
mod signals;
mod tracing;
