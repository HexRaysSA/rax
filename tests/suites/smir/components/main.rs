//! SMIR tests that need several components.
//!
//! They run a lifter with the optimizer, the interpreter or a host lowerer, or
//! compare SMIR and native execution with the direct CPUs. Tests that need only
//! one engine crate are in that crate.

// Modules name the engine by its public paths, such as `crate::smir::ir`.
use rax::{codec, config, error, isa, oracle, smir, vm};

#[cfg(feature = "all-guests")]
mod interpret;
mod ir;
mod lift;
mod lower;
#[cfg(feature = "guest-x86_64")]
mod optimize;
