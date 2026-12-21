//! SMIR lowering and native admission for x86-64 hosts.

#[cfg(feature = "smir-jit")]
pub mod admission;
pub mod lower;

use rax_smir::abi::x86_64::*;
use rax_smir::lower::*;
