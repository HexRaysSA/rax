//! Legacy instruction replay classifiers.

use super::*;

mod aes;
mod alignr;
mod blend;
mod dot_product;
mod gfni;
mod high_byte;
mod lane_shuffle;
mod movd_q_stack;
mod packed_fp_convert;
mod packed_shift;
mod pclmulqdq;
mod ptest;
mod scalar_extract;
mod scalar_fp_convert;
mod scalar_insert;
mod scalar_xmm_movq;
mod sha;
mod sse_memory;
mod widening_dword_multiply;

pub use aes::*;
pub use alignr::*;
pub use blend::*;
pub use dot_product::*;
pub use gfni::*;
pub use high_byte::*;
pub use lane_shuffle::*;
pub use movd_q_stack::*;
pub use packed_fp_convert::*;
pub use packed_shift::*;
pub use pclmulqdq::*;
pub use ptest::*;
pub use scalar_extract::*;
pub use scalar_fp_convert::*;
pub use scalar_insert::*;
pub use scalar_xmm_movq::*;
pub use sha::*;
pub use sse_memory::*;
pub use widening_dword_multiply::*;
