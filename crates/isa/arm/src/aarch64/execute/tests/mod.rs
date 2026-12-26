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

#[test]
fn irg_respects_excluded_tags_with_overlapping_registers() {
    for (excluded, expected) in [(0, 0), (7, 3), (0x7fff, 15), (0xffff, 0)] {
        let mut cpu = create_cpu_with_insn(0x9ac2_1021);
        cpu.config.features.insert(ArmFeatures::MTE);
        cpu.set_x(1, 0xaf00_0000_0000_0042);
        cpu.set_x(2, excluded);

        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
        assert_eq!(cpu.get_x(1), 0xa000_0000_0000_0042 | (expected << 56));
    }
}
