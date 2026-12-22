//! RISC-V core-local interruptor with software interrupts and machine timers.
//!
//! The layout follows the ACLINT 1.0-rc4 compatibility map. Unimplemented
//! slots read zero and ignore writes. The owner samples the timer clock and
//! wakes harts, so this model holds no clock, lock or thread handle.

use crate::register::{self, AccessError};
use serde::{Deserialize, Serialize};

pub const BASE: u64 = 0x0200_0000;
pub const LEN: u64 = 0x1_0000;
/// Rate of the counter that drives `mtime`.
pub const FREQUENCY_HZ: u64 = 10_000_000;
/// Offset of the first hart's `mtimecmp`.
pub const COMPARE: u64 = 0x4000;
/// Offset of `mtime`.
pub const TIME: u64 = 0xbff8;

const MAX_HARTS: usize = u8::MAX as usize;

/// Register state in checkpoint field order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Clint {
    #[serde(deserialize_with = "saved_software")]
    pub msip: Vec<bool>,
    #[serde(deserialize_with = "saved_compare")]
    pub compare: Vec<u64>,
    /// Added to the counter to produce `mtime`, modulo 2^64.
    pub offset: u64,
}

fn saved_software<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<bool>, D::Error> {
    rax_core::checkpoint_serde::vector::<bool, D, MAX_HARTS>(d)
}

fn saved_compare<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<u64>, D::Error> {
    rax_core::checkpoint_serde::vector::<u64, D, MAX_HARTS>(d)
}

enum Register {
    Software(usize),
    Compare(usize, u32),
    Time(u32),
    Reserved,
}

pub fn overlaps(address: u64, size: usize) -> bool {
    register::overlaps(BASE, LEN, address, size)
}

/// Check an access for a platform with `harts` harts.
pub fn probe(address: u64, size: usize, harts: usize) -> Result<(), AccessError> {
    decode(address, size, harts).map(|_| ())
}

fn decode(address: u64, size: usize, harts: usize) -> Result<Register, AccessError> {
    if !matches!(size, 4 | 8)
        || address < BASE
        || address
            .checked_add(size as u64)
            .is_none_or(|end| end > BASE + LEN)
    {
        return Err(AccessError::Range);
    }
    if address & (size as u64 - 1) != 0 {
        return Err(AccessError::Alignment);
    }

    let offset = address - BASE;
    if offset < COMPARE {
        if size != 4 {
            return Err(AccessError::Range);
        }
        let hart = (offset / 4) as usize;
        return Ok(if hart < harts {
            Register::Software(hart)
        } else {
            Register::Reserved
        });
    }
    if (TIME..TIME + 8).contains(&offset) {
        return Ok(Register::Time(((offset - TIME) * 8) as u32));
    }
    if offset < TIME {
        let hart = ((offset - COMPARE) / 8) as usize;
        return Ok(if hart < harts {
            Register::Compare(hart, ((offset & 7) * 8) as u32)
        } else {
            Register::Reserved
        });
    }
    Ok(Register::Reserved)
}

impl Clint {
    /// Start `mtime` at zero when the counter reads `ticks`.
    pub fn new(harts: u8, ticks: u64) -> Self {
        Self {
            msip: vec![false; usize::from(harts)],
            compare: vec![u64::MAX; usize::from(harts)],
            offset: ticks.wrapping_neg(),
        }
    }

    pub fn matches_topology(&self, harts: usize) -> bool {
        self.msip.len() == harts && self.compare.len() == harts
    }

    pub fn time(&self, ticks: u64) -> u64 {
        ticks.wrapping_add(self.offset)
    }

    /// Fill `bytes`, whose length is the access width, in little-endian order.
    pub fn read(&self, address: u64, bytes: &mut [u8], ticks: u64) -> Result<(), AccessError> {
        let value = match decode(address, bytes.len(), self.msip.len())? {
            Register::Software(hart) => u64::from(self.msip[hart]),
            Register::Compare(hart, shift) => self.compare[hart] >> shift,
            Register::Time(shift) => self.time(ticks) >> shift,
            Register::Reserved => 0,
        };
        bytes.copy_from_slice(&value.to_le_bytes()[..bytes.len()]);
        Ok(())
    }

    /// Store `bytes` and return the hart whose pending interrupts may change.
    pub fn write(
        &mut self,
        address: u64,
        bytes: &[u8],
        ticks: u64,
    ) -> Result<Option<usize>, AccessError> {
        let register = decode(address, bytes.len(), self.msip.len())?;
        let mut raw = [0; 8];
        raw[..bytes.len()].copy_from_slice(bytes);
        let value = u64::from_le_bytes(raw);
        let merge = |old: u64, shift: u32| {
            if bytes.len() == 8 {
                value
            } else {
                let mask = u64::from(u32::MAX) << shift;
                (old & !mask) | ((value << shift) & mask)
            }
        };

        Ok(match register {
            Register::Software(hart) => {
                self.msip[hart] = value & 1 != 0;
                self.msip[hart].then_some(hart)
            }
            Register::Compare(hart, shift) => {
                self.compare[hart] = merge(self.compare[hart], shift);
                Some(hart)
            }
            Register::Time(shift) => {
                self.offset = merge(self.time(ticks), shift).wrapping_sub(ticks);
                None
            }
            Register::Reserved => None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(clint: &Clint, offset: u64, size: usize, ticks: u64) -> u64 {
        let mut bytes = [0; 8];
        clint
            .read(BASE + offset, &mut bytes[..size], ticks)
            .unwrap();
        u64::from_le_bytes(bytes)
    }

    #[test]
    fn time_starts_at_zero_and_keeps_its_offset_across_partial_writes() {
        let mut clint = Clint::new(1, 100);
        assert_eq!(read(&clint, TIME, 8, 100), 0);
        assert_eq!(read(&clint, TIME, 8, 107), 7);

        let high = 0xaabb_ccdd_u32.to_le_bytes();
        assert_eq!(clint.write(BASE + TIME + 4, &high, 107), Ok(None));
        assert_eq!(read(&clint, TIME, 8, 107), 0xaabb_ccdd_0000_0007);
        assert_eq!(read(&clint, TIME + 4, 4, 107), 0xaabb_ccdd);
        assert_eq!(read(&clint, TIME, 8, 108), 0xaabb_ccdd_0000_0008);
    }

    #[test]
    fn writes_name_only_the_hart_that_needs_a_wakeup() {
        let mut clint = Clint::new(2, 0);
        let one = 1u32.to_le_bytes();
        assert_eq!(clint.write(BASE + 4, &one, 0), Ok(Some(1)));
        assert_eq!(clint.msip, [false, true]);
        assert_eq!(clint.write(BASE + 4, &[0; 4], 0), Ok(None));
        assert_eq!(clint.write(BASE + 8, &one, 0), Ok(None));
        assert_eq!(clint.msip, [false, false]);

        let deadline = 9u64.to_le_bytes();
        assert_eq!(clint.write(BASE + COMPARE + 8, &deadline, 0), Ok(Some(1)));
        assert_eq!(clint.compare, [u64::MAX, 9]);
    }

    #[test]
    fn invalid_accesses_report_the_reason_without_changing_state() {
        let mut clint = Clint::new(1, 0);
        let original = clint.clone();
        for (offset, size, error) in [
            (0, 8, AccessError::Range),
            (0, 2, AccessError::Range),
            (LEN - 4, 8, AccessError::Range),
            (2, 4, AccessError::Alignment),
            (TIME + 4, 8, AccessError::Alignment),
        ] {
            let bytes = [0xff; 8];
            assert_eq!(probe(BASE + offset, size, 1), Err(error));
            assert_eq!(clint.write(BASE + offset, &bytes[..size], 0), Err(error));
        }
        assert_eq!(probe(BASE - 4, 4, 1), Err(AccessError::Range));
        assert_eq!(probe(u64::MAX, 4, 1), Err(AccessError::Range));
        assert_eq!(clint, original);
    }

    #[test]
    fn overlap_covers_partial_and_wrapping_accesses() {
        assert!(overlaps(BASE - 1, 2));
        assert!(!overlaps(BASE - 1, 1));
        assert!(overlaps(BASE + LEN - 1, 8));
        assert!(!overlaps(BASE + LEN, 8));
        assert!(!overlaps(u64::MAX, 8));
        assert!(!overlaps(BASE, 0));
    }
}
