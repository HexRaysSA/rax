//! Loads and stores of SIMD and floating-point registers (`AccType_VEC`).
//!
//! A Q register is transferred as two doublewords in the order of their
//! addresses. If the second one faults, a store has already written the first.

use rax_model_arm::common::cpu::ArmError;

use super::range::AlignedUnit;
use crate::aarch64::cpu::AArch64Cpu;

const DOUBLEWORD: usize = 8;

impl AArch64Cpu {
    /// Load a register or an element of `width` bytes, which may be up to 16.
    pub(in crate::aarch64) fn read_vector_unit(
        &self,
        va: u64,
        width: usize,
    ) -> Result<u128, ArmError> {
        let unit = AlignedUnit { va, width };
        let privileged = self.current_el > 0;
        if width <= DOUBLEWORD {
            let value = self.read_data_part(va, width, unit, privileged)?;
            return Ok(value.into());
        }
        let second = va.wrapping_add(DOUBLEWORD as u64);
        let first_half = self.read_data_part(va, DOUBLEWORD, unit, privileged)?;
        let second_half = self.read_data_part(second, DOUBLEWORD, unit, privileged)?;
        let (low, high) = if self.memory.is_big_endian() {
            (second_half, first_half)
        } else {
            (first_half, second_half)
        };
        Ok(u128::from(low) | u128::from(high) << 64)
    }

    /// Store the low `width` bytes of `value`, up to 16.
    pub(in crate::aarch64) fn write_vector_unit(
        &mut self,
        va: u64,
        width: usize,
        value: u128,
    ) -> Result<(), ArmError> {
        let unit = AlignedUnit { va, width };
        let privileged = self.current_el > 0;
        let (low, high) = (value as u64, (value >> 64) as u64);
        if width <= DOUBLEWORD {
            return self.write_data_part(va, low, width, unit, privileged);
        }
        let second = va.wrapping_add(DOUBLEWORD as u64);
        let (first_half, second_half) = if self.memory.is_big_endian() {
            (high, low)
        } else {
            (low, high)
        };
        self.write_data_part(va, first_half, DOUBLEWORD, unit, privileged)?;
        self.write_data_part(second, second_half, DOUBLEWORD, unit, privileged)
    }
}
