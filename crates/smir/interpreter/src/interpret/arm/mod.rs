//! Arithmetic, conversions, flags and pointer authentication of Arm guests.

use super::*;

pub(super) mod arithmetic;
mod bf16;
mod conversion;
mod flags;
pub(super) mod format;
mod fp;
mod fused;
mod integer_conversion;
pub mod pauth;
mod reciprocal;
mod round_integral;
mod selection;
