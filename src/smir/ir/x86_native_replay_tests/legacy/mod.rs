//! Replay classification of legacy SSE, AES, GFNI and SHA instructions.

use super::*;

mod aes;
mod alignr;
mod dot_product;
mod fp_round;
mod gfni;
mod insertps;
mod lane_shuffle;
mod mov_mask;
mod movd_q_stack;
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
mod widening_dword_multiply;
