//! Top-level opcode map dispatch (legacy, 0F, 0F38, 0F3A, VEX/EVEX)

// ---- module tree (auto-split) ----
mod legacy;
mod misc;
mod opcode_maps;
mod vector;
mod vector_fp_flag_compare;
mod vector_fp_precision_convert;
mod vector_map0f38;
mod vector_map0f3a;
