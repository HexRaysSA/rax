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

    /// Load the bytes of a scalable register one after the other. If alignment
    /// is checked, `va` has to be a multiple of `alignment`, which is 16 bytes for
    /// a vector and 2 for a predicate (`LDR_Z.BI__` and `LDR_P.BI__`,
    /// `docs/architecture/arm/asl/arm_instrs.asl`).
    pub(in crate::aarch64) fn read_register_bytes(
        &self,
        va: u64,
        alignment: usize,
        bytes: &mut [u8],
    ) -> Result<(), ArmError> {
        let unit = AlignedUnit {
            va,
            width: alignment,
        };
        let privileged = self.current_el > 0;
        for (offset, byte) in bytes.iter_mut().enumerate() {
            let va = va.wrapping_add(offset as u64);
            *byte = self.read_data_part(va, 1, unit, privileged)? as u8;
        }
        Ok(())
    }

    /// Store the bytes of a scalable register; see [`Self::read_register_bytes`].
    pub(in crate::aarch64) fn write_register_bytes(
        &mut self,
        va: u64,
        alignment: usize,
        bytes: &[u8],
    ) -> Result<(), ArmError> {
        let unit = AlignedUnit {
            va,
            width: alignment,
        };
        let privileged = self.current_el > 0;
        for (offset, &byte) in bytes.iter().enumerate() {
            let va = va.wrapping_add(offset as u64);
            self.write_data_part(va, byte.into(), 1, unit, privileged)?;
        }
        Ok(())
    }
}
