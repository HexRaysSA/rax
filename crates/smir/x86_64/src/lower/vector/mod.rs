//! Vector register operations, opmasks, XOP and VSIB memory lanes.

use super::*;

#[cfg(feature = "smir-jit")]
mod aes_memory;
mod avx_ymm16_state;
mod bit_select;
#[cfg(feature = "smir-jit")]
mod bit_select_memory;
mod compare;
#[cfg(feature = "smir-jit")]
mod compare_memory;
mod frame;
mod helpers;
#[cfg(feature = "smir-jit")]
mod maskmov;
mod narrow_vector_leaf;
mod opmask;
mod opmask_software;
mod require_xop;
mod simd;
pub(super) mod vsib;
mod xop;
#[cfg(feature = "smir-jit")]
mod xop_memory;

pub use bit_select::*;
pub use compare::*;
pub use frame::X86VectorFrame;
#[cfg(feature = "smir-jit")]
pub use maskmov::*;
pub use opmask::*;
pub use require_xop::*;
pub use simd::*;
pub use xop::*;
