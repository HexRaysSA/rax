//! Streaming mode and the 16-byte rows of ZA for SVL=128.

use super::fp_access::SmeException;
use crate::aarch64::cpu::AArch64Cpu;
use rax_model_arm::common::cpu::{ArmError, CpuExit};
use rax_model_arm::common::features::ArmFeatures;
use rax_model_arm::common::fp_access::{FpAccessClass, is_streaming_instruction};

/// FPSR after a change of PSTATE.SM (`ResetSVEState`): QC and all cumulative
/// exception bits are set.
pub(in crate::aarch64) const STREAMING_CHANGE_FPSR: u32 = 0x0800_009f;

pub(super) fn recognizes(word: u32) -> bool {
    is_streaming_instruction(word)
}

impl AArch64Cpu {
    pub fn svcr(&self) -> u8 {
        self.svcr
    }

    pub fn za_rows(&self) -> &[u128; 16] {
        &self.za
    }

    /// Restore state between instructions without triggering mode changes. The rows of
    /// ZA are zero unless `control` sets PSTATE.ZA.
    pub fn restore_streaming_state(&mut self, control: u8, rows: [u128; 16]) {
        self.svcr = control & 3;
        self.za = if control & 2 != 0 { rows } else { [0; 16] };
    }

    pub(super) fn exec_sme(&mut self, word: u32) -> Result<CpuExit, ArmError> {
        if !self.config.features.contains(ArmFeatures::SME) || self.sve_vl != 128 {
            return Err(ArmError::UndefinedInstruction(word));
        }

        self.check_fp_access(FpAccessClass::Sme)?;
        let register = (word & 31) as u8;
        if word & 0xffff_ffe0 == 0xd53b_4240 {
            self.set_x(register, self.svcr.into());
        } else if word >> 24 == 0xd5 {
            if self.write_streaming_control(word, self.get_x(register)) {
                self.v.fill(0);
            }
        } else {
            let [left, right] = [5, 16].map(|field| self.v[(word >> field & 31) as usize]);
            self.use_tiles(word, left, right)
                .map_err(|exception| self.sme_access_trap(exception))?;
        }

        Ok(CpuExit::Continue)
    }

    /// Execute `SMSTART`, `SMSTOP`, or `MSR SVCR` with `value` in its register.
    /// Returns whether PSTATE.SM changes. The caller then has to clear the vector
    /// registers. FPSR of the CPU has its new value.
    pub(in crate::aarch64) fn write_streaming_control(&mut self, word: u32, value: u64) -> bool {
        let next = if word & 0xffff_ffe0 == 0xd51b_4240 {
            value as u8 & 3
        } else {
            let mask = ((word >> 9) & 3) as u8;
            let enable = word & 0x100 != 0;
            if enable {
                self.svcr | mask
            } else {
                self.svcr & !mask
            }
        };
        let changed = self.svcr ^ next;
        if changed & 1 != 0 {
            self.sve_p.fill(0);
            self.sve_ffr = 0;
            self.fpsr = STREAMING_CHANGE_FPSR;
        }
        if changed & 2 != 0 {
            self.za.fill(0);
        }
        self.svcr = next;
        changed & 1 != 0
    }

    /// Execute `ZERO` of ZA tiles, or an outer product of the vectors `left` and
    /// `right`. Changes nothing if the mode does not permit the instruction
    /// (`CheckSMEAndZAEnabled`, `CheckStreamingSVEAndZAEnabled`).
    pub(in crate::aarch64) fn use_tiles(
        &mut self,
        word: u32,
        left: u128,
        right: u128,
    ) -> Result<(), SmeException> {
        let is_zero = word >> 24 == 0xc0;
        if !is_zero && self.svcr & 1 == 0 {
            return Err(SmeException::NotStreaming);
        }
        if self.svcr & 2 == 0 {
            return Err(SmeException::InactiveZa);
        }
        if is_zero {
            for (row, value) in self.za.iter_mut().enumerate() {
                if word & (1 << (row % 8)) != 0 {
                    *value = 0;
                }
            }
        } else {
            self.integer_outer_product(word, left.to_le_bytes(), right.to_le_bytes());
        }
        Ok(())
    }

    fn integer_outer_product(&mut self, word: u32, left: [u8; 16], right: [u8; 16]) {
        let tile = (word & 3) as usize;
        let rows = self.sve_p[(word >> 10 & 7) as usize];
        let columns = self.sve_p[(word >> 13 & 7) as usize];
        let extend = |byte: u8, unsigned| {
            if unsigned {
                i32::from(byte)
            } else {
                i32::from(byte as i8)
            }
        };

        for row in 0..4 {
            let target = &mut self.za[4 * row + tile];
            for column in 0..4 {
                let mut dot = 0;
                for k in 0..4 {
                    let a = 4 * row + k;
                    let b = 4 * column + k;
                    if rows & (1 << a) != 0 && columns & (1 << b) != 0 {
                        let x = extend(left[a], word & (1 << 24) != 0);
                        let y = extend(right[b], word & (1 << 21) != 0);
                        dot += x * y;
                    }
                }

                let shift = column * 32;
                let old = (*target >> shift) as u32;
                let delta = if word & 16 != 0 { -dot } else { dot };
                let result = old.wrapping_add_signed(delta);
                *target &= !(u128::from(u32::MAX) << shift);
                *target |= u128::from(result) << shift;
            }
        }
    }
}
