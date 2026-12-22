//! MMX, 3DNow!, SSE4a and legacy SSE and SHA memory forms.

use super::*;

mod mmx_helpers;
#[cfg(feature = "smir-jit")]
mod mmx_memory;
mod mmx_movd_q;
mod require_sse4a;
#[cfg(feature = "smir-jit")]
mod sha;
#[cfg(feature = "smir-jit")]
mod sse;
mod sse4a;
mod three_dnow;

pub use mmx_helpers::*;
#[cfg(feature = "smir-jit")]
pub use mmx_memory::*;
pub use mmx_movd_q::*;
pub use require_sse4a::*;
pub use sse4a::*;
#[cfg(feature = "smir-jit")]
pub(crate) use three_dnow::x86_jit_three_dnow_memory_sequence_len;
