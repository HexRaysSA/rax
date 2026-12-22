//! Vector operation shapes, state requirements and shared memory sequences.

use super::*;

mod bit_select;
mod compare;
mod k16;
mod memory_source;
mod native_ops;
mod rotate;
mod state_mode;
mod xop;

pub use bit_select::*;
pub use compare::*;
pub use k16::*;
pub(crate) use memory_source::*;
pub use native_ops::*;
pub(crate) use rotate::*;
pub use state_mode::*;
pub use xop::*;
