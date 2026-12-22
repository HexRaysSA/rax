//! VEX lifting tests.

use super::*;

mod aligned_packed_fp_move;
mod bmi_reserved;
mod chunk;
mod chunk_extract;
mod fma;
mod immediate_permute;
mod instructions;
mod integer_compare;
mod lane_shuffle;
mod memory_prefixes;
mod mov_mask_stack_destination;
mod mxcsr;
mod packed_integer_move;
mod register_broadcast;
mod scalar_extract;
mod unaligned_packed_fp_move;
mod vpblendd;
mod vpermil2;
