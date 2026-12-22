//! Replay classification of EVEX instructions.

use super::*;

mod bw_immediate;
mod bw_shuffle_madd;
mod chunk_extract;
mod chunk_insert;
mod chunk_shuffle;
mod fp16_flag_compare;
mod fp16_narrow;
mod fp16_widen;
mod fp32_fp64_convert;
mod fp32_fp64_flag_compare;
mod fp_class;
mod fp_sqrt;
mod gfni;
mod gpr_broadcast;
mod high_low_move;
mod packed_move;
mod scalar_fp_convert;
mod scalar_integer_move;
mod scalar_lane_transfer;
mod scalar_move;
mod vector_align;
mod vp2intersect;
mod vpclmulqdq;
