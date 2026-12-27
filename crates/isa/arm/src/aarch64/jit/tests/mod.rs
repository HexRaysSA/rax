//! Native entry, admission and retirement tests.

use super::*;
use crate::aarch64::cpu::AArch64Config;
use crate::aarch64::cpu::tests::*;
use rax_model_arm::common::cpu::{ArmCpu, MemoryFaultType};
use rax_model_arm::common::memory::{ArmMemory, FlatMemory};

#[cfg(target_arch = "x86_64")]
mod baseline;
mod comparisons;
mod fetch;
mod loop_exits;
mod memory;
mod pauth;
mod permissions;
mod regions;
mod resize;
mod retirement;
mod saturating;
mod scalar_simd;
mod system_entry;
mod vector_memory;
mod walker;
