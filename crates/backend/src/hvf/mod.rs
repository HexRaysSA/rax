//! Apple Hypervisor.framework backend implementation.
//!
//! This backend uses Apple's Hypervisor.framework to provide hardware-accelerated
//! virtualization on macOS:
//! - On Intel Macs: Native x86_64 virtualization
//! - On Apple Silicon: Native ARM64 virtualization for AArch64 guests
//!
//! Note: x86_64 guests on Apple Silicon are NOT supported by HVF.
//! Apple's Hypervisor.framework only supports guests matching the host architecture.
//! For x86_64 emulation on Apple Silicon, use the emulator backend.
//!
//! Native checkpoint records stay readable on every host. Each architecture's
//! `native` module holds the code that needs the macOS SDK.

pub mod common;

#[cfg(feature = "guest-arm")]
pub mod aarch64;
#[cfg(feature = "guest-x86_64")]
pub mod x86_64;
