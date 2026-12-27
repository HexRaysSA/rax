//! Two 128-bit segments for lane-local integer operations. Instructions
//! that exchange elements across segments require their own implementation.

use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::execute::math::sve_pattern_count;
use rax_model_arm::common::cpu::{ArmError, CpuExit};

impl AArch64Cpu {
    /// Configure an isolated direct-interpreter replay before loading state.
    pub fn set_wide_vectors(&mut self, wide: bool) {
        self.sve_vl = if wide { 256 } else { 128 };
        self.z_upper.fill(0);
        self.sve_p.fill(0);
        self.sve_ffr = 0;
    }

    pub fn z_upper(&self, n: u8) -> u128 {
        self.z_upper[usize::from(n)]
    }

    pub fn set_z_upper(&mut self, n: u8, value: u128) {
        self.z_upper[usize::from(n)] = value;
    }

    /// Execute the SVE instruction `word`, which this CPU has and may execute.
    pub(in crate::aarch64) fn exec_wide_sve(&mut self, word: u32) -> Result<CpuExit, ArmError> {
        if matches!(word & 0xffc0_a000, 0x8580_0000 | 0xe580_0000)
            || matches!(word & 0xfe10_e000, 0xa400_a000 | 0xe400_e000)
        {
            return self.exec_sve_ldst(word);
        }

        if word & 0xff20_e400 == 0x2520_0400 {
            return self.exec_sve_pred_ops(word);
        }

        if word & 0xff30_fc00 == 0x0420_e000
            || word & 0xffff_f800 == 0x04bf_5000
            || word & 0xffa0_f800 == 0x0420_5000
        {
            return self.exec_sve_elem_count(word);
        }

        let destination = (word & 15) as usize;
        if word & 0xff3f_fc10 == 0x2518_e000 {
            let bytes = 1 << ((word >> 22) & 3);
            let count = sve_pattern_count((word >> 5) & 31, 32 / bytes);
            let mut active = 0;
            for lane in 0..count {
                active |= 1 << (lane * bytes);
            }
            self.sve_p[destination] = active;
        } else if word & 0xffff_fff0 == 0x2518_e400 {
            self.sve_p[destination] = 0;
        } else if word == 0x252c_9000 {
            self.sve_ffr = u32::MAX;
        } else if word & 0xffff_fff0 == 0x2519_f000 {
            self.sve_p[destination] = self.sve_ffr;
        } else if word & 0xff20_e000 == 0x0400_0000
            || word & 0xffff_fc00 == 0x0420_bc00
            || word & 0xff20_f800 == 0x0420_0000
            || word & 0xff20_fc00 == 0x0420_3000
        {
            let result = self.exec_sve_inner(word)?;
            if result != CpuExit::Continue {
                return Ok(result);
            }

            let predicates = self.sve_p;
            self.sve_p = predicates.map(|p| p >> 16);
            std::mem::swap(&mut self.v, &mut self.z_upper);
            let result = self.exec_sve_inner(word);
            std::mem::swap(&mut self.v, &mut self.z_upper);
            self.sve_p = predicates;

            return result;
        } else {
            return Err(ArmError::UnsupportedExecutionState(format!(
                "SVE instruction {word:#010x} at VL=256"
            )));
        }

        Ok(CpuExit::Continue)
    }
}
