//! Streaming mode and the 16-byte rows of ZA for SVL=128.

use crate::aarch64::cpu::AArch64Cpu;
use rax_model_arm::common::cpu::{ArmError, CpuExit};
use rax_model_arm::common::features::ArmFeatures;
use rax_model_arm::common::fp_access::FpAccessClass;

pub(super) fn recognizes(word: u32) -> bool {
    word & 0xffff_f8ff == 0xd503_407f && word & 0x600 != 0
        || word & 0xffdf_ffe0 == 0xd51b_4240
        || word & 0xffff_ff00 == 0xc008_0000
        || word & 0xfec0_000c == 0xa080_0000
}

impl AArch64Cpu {
    pub fn svcr(&self) -> u8 {
        self.svcr
    }

    pub fn za_rows(&self) -> &[u128; 16] {
        &self.za
    }

    /// Restore state between instructions without triggering mode changes.
    pub fn restore_streaming_state(&mut self, control: u8, rows: [u128; 16]) {
        self.svcr = control & 3;
        self.za = rows;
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
            let next = if word & 0xffff_ffe0 == 0xd51b_4240 {
                self.get_x(register) as u8 & 3
            } else {
                let mask = ((word >> 9) & 3) as u8;
                let enable = word & 0x100 != 0;
                if enable {
                    self.svcr | mask
                } else {
                    self.svcr & !mask
                }
            };
            if (self.svcr ^ next) & 1 != 0 {
                self.v.fill(0);
                self.sve_p.fill(0);
                self.sve_ffr = 0;
            }
            if (self.svcr ^ next) & 2 != 0 {
                self.za.fill(0);
            }
            self.svcr = next;
        } else if self.svcr & 2 == 0 {
            return Err(ArmError::UndefinedInstruction(word));
        } else if word >> 24 == 0xc0 {
            for (row, value) in self.za.iter_mut().enumerate() {
                if word & (1 << (row % 8)) != 0 {
                    *value = 0;
                }
            }
        } else if self.svcr & 1 == 0 {
            return Err(ArmError::UndefinedInstruction(word));
        } else {
            self.integer_outer_product(word);
        }

        Ok(CpuExit::Continue)
    }

    fn integer_outer_product(&mut self, word: u32) {
        let tile = (word & 3) as usize;
        let left = self.v[(word >> 5 & 31) as usize].to_le_bytes();
        let right = self.v[(word >> 16 & 31) as usize].to_le_bytes();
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
