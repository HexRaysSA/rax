//! Shared platform types for guests left out of a build.
//!
//! The VM runtime and checkpoints refer to these types for every guest. A type
//! here has no values, so its methods are unreachable and carry no behavior.
//! Reading a saved record reports the missing guest.

#[cfg(not(feature = "guest-arm"))]
pub mod arm;
#[cfg(not(feature = "guest-hexagon"))]
pub mod hexagon;
#[cfg(not(feature = "guest-riscv"))]
pub mod riscv;
