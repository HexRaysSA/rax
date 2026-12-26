//! SMIR lowering and native admission for x86-64 hosts.

#[cfg(feature = "smir-jit")]
pub mod admission;
pub mod host;
pub mod lower;

#[cfg(target_arch = "x86_64")]
pub(crate) use host::host_feature_detected;
use rax_smir::abi::x86_64::*;
use rax_smir::lower::*;
