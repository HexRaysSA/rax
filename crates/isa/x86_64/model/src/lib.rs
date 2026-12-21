//! x86-64 architectural operations shared by direct execution and SMIR.

pub mod apx;
pub mod control;
pub mod crypto;
pub mod flags;
pub mod identity;
pub mod inspection;
pub mod integer;
pub mod simd;
pub mod system;

/// Implemented MXCSR bits for the fixed x86-64 CPU profile. Bits 16..31 are
/// reserved and loading any of them as one raises #GP(0).
pub const MXCSR_SUPPORTED_MASK: u32 = 0x0000_FFFF;

#[inline]
pub const fn mxcsr_value_is_valid(value: u32) -> bool {
    value & !MXCSR_SUPPORTED_MASK == 0
}
