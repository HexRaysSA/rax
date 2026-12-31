//! Vector, opmask, MMX, SSE4a and XOP lowering tests.

use super::*;

mod bit_select;
mod compare;
mod fp_binary;
mod integer_arithmetic;
#[cfg(feature = "smir-jit")]
mod maskmov;
mod mmx_frame;
mod mmx_helpers;
#[cfg(feature = "smir-jit")]
mod mmx_memory;
mod mmx_xmm_transfer;
mod opmask;
mod simd;
mod sse4a;
mod unary_and_shift;
mod xop;
