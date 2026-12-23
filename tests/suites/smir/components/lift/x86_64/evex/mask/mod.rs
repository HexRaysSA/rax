//! Masked vector instruction lifting across legacy, VEX and EVEX encodings.

use super::*;

mod arithmetic;
mod broadcast;
mod conversions;
mod floating_point;
mod logic;
mod memory;
mod permutations;
mod precision;
mod products;
mod saturating_pack_memory;
