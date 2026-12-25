//! Guest instruction-set implementations.
//!
//! This namespace contains decoding, architectural state, and instruction
//! semantics. Machine construction and execution-backend selection live in
//! their respective top-level modules.

#[cfg(feature = "guest-arm")]
pub mod arm;
#[cfg(feature = "guest-ebpf")]
pub mod ebpf;
#[cfg(feature = "guest-hexagon")]
pub mod hexagon;
#[cfg(feature = "guest-riscv")]
pub mod riscv;
#[cfg(feature = "guest-x86_64")]
pub mod x86_64;
pub mod xtensa;
