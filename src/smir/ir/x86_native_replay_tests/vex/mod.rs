//! Replay classification of VEX instructions.

use super::*;

mod aligned_packed_fp_move;
mod chunk_extract;
mod fma3;
mod fma4;
mod fp_logic;
mod fp_round;
mod immediate_blend;
mod immediate_permute;
mod lane_shuffle;
mod memory_broadcast;
mod mov_mask;
mod packed_integer_move;
mod packed_string;
mod ptest;
mod register_broadcast;
mod scalar_extract;
mod scalar_l1;
mod scalar_vmovq;
mod unaligned_packed_fp_move;
mod variable_blend;
mod vpermil2;
mod widening_dword_multiply;
mod zero;
