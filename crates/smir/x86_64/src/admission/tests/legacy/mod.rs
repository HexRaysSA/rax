//! Replay tests for legacy SSE encodings. The `vex_` modules cover families
//! that share one replay classifier with their VEX forms.

use super::*;

mod aes;
mod alignr;
mod blend;
mod dot_product;
mod fp_flag_compare;
mod fp_round;
mod gfni;
mod insertps;
mod lane_shuffle;
mod mov_mask_stack_destination;
mod movd_q_stack;
mod packed_extend;
mod packed_fp_convert;
mod packed_shift;
mod packed_string;
mod pclmulqdq;
mod ptest;
mod scalar_extract;
mod scalar_fp_convert;
mod scalar_insert;
mod scalar_xmm_movq;
mod sha;
mod vex_fp_compare;
mod vex_fp_estimate;
mod vex_fp_horizontal_addsub;
mod vex_fp_shuffle;
mod vex_fp_sqrt;
mod vex_high_low_move;
mod vex_scalar_move;
mod widening_dword_multiply;
