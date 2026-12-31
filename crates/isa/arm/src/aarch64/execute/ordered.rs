//! FEAT_LRCPC3 indexed, paired, vector and single-lane transfers.
//!
//! Each register, and each half of a quadword, is one load with acquire or one
//! store with release semantics. The order of two of them is that of the calls.
//! A misaligned address faults before the first one, see `memory::atomic`.

use crate::aarch64::cpu::AArch64Cpu;
use rax_model_arm::common::cpu::{AccessType, ArmError, CpuExit};
use rax_model_arm::common::features::ArmFeatures;

const DOUBLEWORD: usize = 8;

pub(super) fn is_rcpc3(word: u32) -> bool {
    word & 0xbfbf_fc00 == 0x9980_0800
        || word & 0xbfa0_ec00 == 0x9900_0800
        || word & 0x3f20_0c00 == 0x1d00_0800
        || word & 0xbfbf_fc00 == 0x0d01_8400
}

impl AArch64Cpu {
    pub(super) fn exec_rcpc3(&mut self, word: u32) -> Result<CpuExit, ArmError> {
        if !self.config.features.contains(ArmFeatures::RCPC3) {
            return Err(ArmError::UndefinedInstruction(word));
        }
        if word & (1 << 26) != 0 {
            // The upper bit of opc in LDAPUR and STLUR stands for a quadword.
            let is_quadword = word & (1 << 28) != 0 && word & (1 << 23) != 0;
            if is_quadword && word >> 30 != 0 {
                return Err(ArmError::UndefinedInstruction(word));
            }
            self.check_vector_mode(word)?;
        }

        let load = word & (1 << 22) != 0;
        let rn = ((word >> 5) & 31) as u8;
        let rt = (word & 31) as u8;
        let access = if load {
            AccessType::Read
        } else {
            AccessType::Write
        };
        let base = if rn == 31 {
            self.checked_sp(access)?
        } else {
            self.get_x(rn)
        };

        if word & (1 << 26) != 0 {
            self.rcpc_vector(word, base, usize::from(rt), access)?;
        } else {
            let pair = word & (1 << 23) == 0;
            let writeback = word & (1 << 12) == 0;
            let rt2 = ((word >> 16) & 31) as u8;
            let overlap = rn != 31 && (rn == rt || pair && rn == rt2);
            if (writeback && overlap) || (load && pair && rt == rt2) {
                return Err(ArmError::UndefinedInstruction(word));
            }

            let bytes = 1_usize << (word >> 30);
            let total = if pair { 2 * bytes } else { bytes } as u64;
            let address = if !load && writeback {
                base.wrapping_sub(total)
            } else {
                base
            };
            let second = address.wrapping_add(bytes as u64);
            if pair {
                self.check_ordered_pair(address, bytes, access)?;
            }
            if load {
                let first = self.read_ordered(address, bytes)?;
                if pair {
                    let other = self.read_ordered(second, bytes)?;
                    self.set_x(rt2, other);
                }
                self.set_x(rt, first);
            } else {
                // Pre-index STILP orders the higher address first.
                if pair && writeback {
                    self.write_ordered(second, bytes, self.get_x(rt2))?;
                }
                self.write_ordered(address, bytes, self.get_x(rt))?;
                if pair && !writeback {
                    self.write_ordered(second, bytes, self.get_x(rt2))?;
                }
            }
            if writeback {
                let updated = if load {
                    base.wrapping_add(total)
                } else {
                    address
                };
                self.set_gpr_or_sp(rn, updated);
            }
        }

        Ok(CpuExit::Continue)
    }

    fn rcpc_vector(
        &mut self,
        word: u32,
        base: u64,
        register: usize,
        access: AccessType,
    ) -> Result<(), ArmError> {
        let load = access == AccessType::Read;
        let old = self.v[register];
        if word & (1 << 28) == 0 {
            let shift = ((word >> 30) & 1) * 64;
            if load {
                let value = self.read_ordered(base, DOUBLEWORD)?;
                let kept = old & !(u128::from(u64::MAX) << shift);
                self.v[register] = kept | (u128::from(value) << shift);
            } else {
                self.write_ordered(base, DOUBLEWORD, (old >> shift) as u64)?;
            }

            return Ok(());
        }

        let offset = ((word as i32) << 11) >> 23;
        let address = base.wrapping_add_signed(i64::from(offset));
        let size = word >> 30;
        if word & (1 << 23) == 0 {
            let bytes = 1 << size;
            if load {
                self.v[register] = u128::from(self.read_ordered(address, bytes)?);
            } else {
                self.write_ordered(address, bytes, old as u64)?;
            }
        } else {
            let second = address.wrapping_add(DOUBLEWORD as u64);
            let shift = if self.memory.is_big_endian() { 64 } else { 0 };
            self.check_ordered_quadword(address, access)?;
            if load {
                let first = u128::from(self.read_ordered(address, DOUBLEWORD)?);
                let last = u128::from(self.read_ordered(second, DOUBLEWORD)?);
                self.v[register] = (first << shift) | (last << (64 - shift));
            } else {
                self.write_ordered(address, DOUBLEWORD, (old >> shift) as u64)?;
                self.write_ordered(second, DOUBLEWORD, (old >> (64 - shift)) as u64)?;
            }
        }

        Ok(())
    }
}
