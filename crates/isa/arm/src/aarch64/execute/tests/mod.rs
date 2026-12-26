//! A64 instruction execution tests by instruction class.

use crate::aarch64::cpu::tests::*;
use crate::aarch64::cpu::{AArch64Config, AArch64Cpu, CoreCheckpoint};
use crate::aarch64::execute::math::*;
use rax_model_arm::common::cpu::{ArmCpu, ArmError, ArmVersion, CpuExit, MemoryFaultType};
use rax_model_arm::common::features::ArmFeatures;
use rax_model_arm::common::memory::{ArmMemory, FlatMemory};
use rax_model_arm::common::sysreg::Aarch64SysRegEncoding;

mod arithmetic;
mod branch;
mod data;
mod nan_controls;
pub(in crate::aarch64) mod pauth;
mod simd;
mod sve;
mod undefined;
