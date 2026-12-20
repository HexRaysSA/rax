//! EVEX-encoded AVX-512 / AVX10 lifting

mod align;
mod compare;
mod compress_expand;
mod crypto;
mod fixup_imm;
mod fp;
mod fp16;
mod fp16_arithmetic;
mod fp_approx;
mod funnel_shift;
mod integer_pack;
mod mask_blend;
mod mem;
mod misc;
mod mul;
mod packed;
mod saturating_convert;
mod shuffle;
