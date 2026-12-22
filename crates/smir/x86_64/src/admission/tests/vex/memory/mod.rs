//! VEX memory source and destination tests.

use super::*;

mod alignr;
mod broadcast;
mod byte_shuffle;
#[cfg(feature = "smir-jit")]
mod cross_lane_128;
mod duplicate_move;
mod estimate;
mod extract;
mod fma3;
mod fma3_scalar;
mod fma4;
mod fp16_narrow;
mod fp_arithmetic;
mod fp_compare;
mod fp_dot_product;
mod fp_flag_compare;
mod fp_shuffle;
mod gfni;
mod half_move;
mod horizontal_integer;
mod immediate_blend;
mod immediate_permute;
mod integer_arithmetic;
mod integer_compare;
mod integer_minmax;
mod integer_multiply_add;
mod integer_pack;
mod interleave;
mod lane_shuffle;
mod logic;
mod masked;
mod movntdqa;
mod mpsadbw;
mod ne_convert;
mod pabs;
mod packed_convert;
mod packed_extend;
mod packed_string;
mod pavg;
mod phminposuw;
mod pmul_high_word;
mod pmul_low;
mod pmulhrsw;
mod psadbw;
mod psign;
mod ptest;
mod round;
mod scalar_convert;
mod scalar_fp;
mod scalar_fp_arithmetic;
mod scalar_fp_compare;
mod scalar_insert;
mod scalar_integer;
mod shared_count_shift;
mod sm3_sm4;
mod sqrt;
#[cfg(feature = "smir-jit")]
mod variable_blend;
#[cfg(feature = "smir-jit")]
mod variable_permute;
mod variable_shift;
mod vpermil2;
mod widening_dword_multiply;
