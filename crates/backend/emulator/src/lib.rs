//! Virtual CPU adapters for software execution.

#[cfg(feature = "guest-arm")]
pub mod arm;

#[cfg(feature = "guest-ebpf")]
pub mod ebpf;
