//! Pure fixed-width transformations used by indivisible MMIO transactions.
use serde::{Deserialize, Serialize};

use rax_core::error::{Error, Result};

mod double_shift;
mod shift;

pub use shift::MmioShift;

/// A fixed-width MMIO read/modify/write transformation. Even an unsuccessful
/// comparison writes the old value back, matching x86 CMPXCHG bus semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MmioRmwOp {
    Exchange(u64),
    CompareExchange {
        expected: u64,
        replacement: u64,
    },
    Add {
        value: u64,
        carry: bool,
    },
    Subtract {
        value: u64,
        borrow: bool,
    },
    And(u64),
    Or(u64),
    Xor(u64),
    Not,
    Negate,
    BitSet(u8),
    BitReset(u8),
    BitComplement(u8),
    Shift {
        kind: MmioShift,
        count: u8,
        carry: bool,
    },
    DoubleShiftLeft {
        source: u64,
        count: u8,
    },
    DoubleShiftRight {
        source: u64,
        count: u8,
    },
    CompareExchange16B {
        expected: u128,
        replacement: u128,
    },
}

impl MmioRmwOp {
    /// Admit the complete descriptor before invoking a device callback.
    pub fn validate(self, size: u8) -> Result<()> {
        if matches!(self, Self::CompareExchange16B { .. }) {
            return if size == 16 {
                Ok(())
            } else {
                Err(Error::InvalidConfig(
                    "CMPXCHG16B requires a 16-byte operand".into(),
                ))
            };
        }
        if !matches!(size, 1 | 2 | 4 | 8) {
            return Err(Error::InvalidConfig("invalid scalar MMIO RMW width".into()));
        }
        if size == 1
            && matches!(
                self,
                Self::DoubleShiftLeft { .. } | Self::DoubleShiftRight { .. }
            )
        {
            return Err(Error::InvalidConfig(
                "double shifts have no byte operand".into(),
            ));
        }
        if let Self::Shift {
            kind, carry: true, ..
        } = self
            && !matches!(
                kind,
                MmioShift::RotateCarryLeft | MmioShift::RotateCarryRight
            )
        {
            return Err(Error::InvalidConfig(
                "non-carry MMIO shift has a carry input".into(),
            ));
        }
        if let Self::BitSet(bit) | Self::BitReset(bit) | Self::BitComplement(bit) = self {
            if u32::from(bit) >= u32::from(size) * 8 {
                return Err(Error::InvalidConfig(
                    "MMIO RMW bit exceeds operand width".into(),
                ));
            }
        }
        Ok(())
    }

    /// Transform one little-endian operand. Time and space are O(1), with an
    /// 16-byte maximum operand; rejection leaves the buffer unchanged.
    pub fn apply(self, bytes: &mut [u8]) -> Result<()> {
        let size = u8::try_from(bytes.len())
            .map_err(|_| Error::InvalidConfig("invalid scalar MMIO RMW length".into()))?;
        self.validate(size)?;
        if let Self::CompareExchange16B {
            expected,
            replacement,
        } = self
        {
            if bytes == expected.to_le_bytes() {
                bytes.copy_from_slice(&replacement.to_le_bytes());
            }
            return Ok(());
        }
        let mut raw = [0; 8];
        raw[..bytes.len()].copy_from_slice(bytes);
        let old = u64::from_le_bytes(raw);
        let mask = u64::MAX >> (64 - u32::from(size) * 8);
        let value = match self {
            Self::CompareExchange16B { .. } => unreachable!("16-byte operation handled above"),
            Self::Exchange(value) => value,
            Self::CompareExchange {
                expected,
                replacement,
            } => {
                if old == expected & mask {
                    replacement
                } else {
                    old
                }
            }
            Self::Add { value, carry } => old.wrapping_add(value).wrapping_add(u64::from(carry)),
            Self::Subtract { value, borrow } => {
                old.wrapping_sub(value).wrapping_sub(u64::from(borrow))
            }
            Self::And(value) => old & value,
            Self::Or(value) => old | value,
            Self::Xor(value) => old ^ value,
            Self::Not => !old,
            Self::Negate => old.wrapping_neg(),
            Self::BitSet(bit) => old | (1u64 << bit),
            Self::BitReset(bit) => old & !(1u64 << bit),
            Self::BitComplement(bit) => old ^ (1u64 << bit),
            Self::Shift { kind, count, carry } => kind.apply(old, size, count, carry),
            Self::DoubleShiftLeft { source, count } => {
                double_shift::apply(old, source, size, count, false)
            }
            Self::DoubleShiftRight { source, count } => {
                double_shift::apply(old, source, size, count, true)
            }
        };
        bytes.copy_from_slice(&value.to_le_bytes()[..usize::from(size)]);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
