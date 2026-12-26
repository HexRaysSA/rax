//! FEAT_LRCPC3 indexed, paired, vector and single-lane transfers.

use crate::aarch64::cpu::AArch64Cpu;
use rax_model_arm::common::cpu::{AccessType, ArmError, CpuExit};
use rax_model_arm::common::features::ArmFeatures;
use std::sync::atomic::{Ordering, fence};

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

        if !load {
            fence(Ordering::Release);
        }
        if word & (1 << 26) != 0 {
            self.rcpc_vector(word, base, usize::from(rt), load)?;
        } else {
            let pair = word & (1 << 23) == 0;
            let writeback = word & (1 << 12) == 0;
            let rt2 = ((word >> 16) & 31) as u8;
            let overlap = rn != 31 && (rn == rt || pair && rn == rt2);
            if (writeback && overlap) || (load && pair && rt == rt2) {
                return Err(ArmError::UndefinedInstruction(word));
            }

            let bytes = 1u64 << (word >> 30);
            let total = if pair { 2 * bytes } else { bytes };
            let address = if !load && writeback {
                base.wrapping_sub(total)
            } else {
                base
            };
            let second = address.wrapping_add(bytes);
            if load {
                let first = self.rcpc_read(address, bytes)?;
                if pair {
                    let other = self.rcpc_read(second, bytes)?;
                    self.set_x(rt2, other);
                }
                self.set_x(rt, first);
            } else {
                // Pre-index STILP orders the higher address first.
                if pair && writeback {
                    self.rcpc_write(second, bytes, self.get_x(rt2))?;
                }
                self.rcpc_write(address, bytes, self.get_x(rt))?;
                if pair && !writeback {
                    self.rcpc_write(second, bytes, self.get_x(rt2))?;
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
        if load {
            fence(Ordering::Acquire);
        }

        Ok(CpuExit::Continue)
    }

    fn rcpc_read(&self, address: u64, bytes: u64) -> Result<u64, ArmError> {
        match bytes {
            1 => self.mem_read_u8(address).map(u64::from),
            2 => self.mem_read_u16(address).map(u64::from),
            4 => self.mem_read_u32(address).map(u64::from),
            _ => self.mem_read_u64(address),
        }
    }

    fn rcpc_write(&mut self, address: u64, bytes: u64, value: u64) -> Result<(), ArmError> {
        match bytes {
            1 => self.mem_write_u8(address, value as u8),
            2 => self.mem_write_u16(address, value as u16),
            4 => self.mem_write_u32(address, value as u32),
            _ => self.mem_write_u64(address, value),
        }
    }

    fn rcpc_vector(
        &mut self,
        word: u32,
        base: u64,
        register: usize,
        load: bool,
    ) -> Result<(), ArmError> {
        let old = self.v[register];
        if word & (1 << 28) == 0 {
            let shift = ((word >> 30) & 1) * 64;
            if load {
                let value = self.mem_read_u64(base)?;
                let kept = old & !(u128::from(u64::MAX) << shift);
                self.v[register] = kept | (u128::from(value) << shift);
            } else {
                self.mem_write_u64(base, (old >> shift) as u64)?;
            }

            return Ok(());
        }

        let offset = ((word as i32) << 11) >> 23;
        let address = base.wrapping_add_signed(i64::from(offset));
        let size = word >> 30;
        if word & (1 << 23) == 0 {
            let bytes = 1 << size;
            if load {
                self.v[register] = u128::from(self.rcpc_read(address, bytes)?);
            } else {
                self.rcpc_write(address, bytes, old as u64)?;
            }
        } else if size == 0 {
            let second = address.wrapping_add(8);
            let shift = if self.memory.is_big_endian() { 64 } else { 0 };
            if load {
                let first = u128::from(self.mem_read_u64(address)?);
                let last = u128::from(self.mem_read_u64(second)?);
                self.v[register] = (first << shift) | (last << (64 - shift));
            } else {
                self.mem_write_u64(address, (old >> shift) as u64)?;
                self.mem_write_u64(second, (old >> (64 - shift)) as u64)?;
            }
        } else {
            return Err(ArmError::UndefinedInstruction(word));
        }

        Ok(())
    }
}
