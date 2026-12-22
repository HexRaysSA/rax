//! Legacy opcode map, MMX, SSE, 3DNow! and SHA lifting tests.

use super::*;

mod map_0f;
mod map_0f38;
mod map_0f3a;
mod mmx_convert;
mod mmx_xmm_transfer;
mod packed_string;
mod sha_ni;
mod sse;
mod sse3_fp_paired;
mod sse4a;
mod sse_packed_minmax;
mod three_dnow;
