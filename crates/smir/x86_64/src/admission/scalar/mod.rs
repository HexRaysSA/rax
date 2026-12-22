//! Scalar instruction sequences accepted for native execution.

use super::*;

mod ah_flags;
mod alu;
mod alu_memory;
mod alu_memory_folded;
mod alu_virtuals;
mod atomic;
mod bit_offset;
mod bmi;
mod cmpccxadd;
mod cmpxchg;
mod crc32;
mod mem_state_compare;
mod movbe;
mod movdir64b;
mod movrs;
mod multiply;
mod push_value;
mod shift;
mod stack;
mod tbm;

pub(crate) use ah_flags::*;
pub(crate) use alu::*;
pub(crate) use alu_memory::*;
pub(crate) use alu_memory_folded::*;
pub(crate) use alu_virtuals::x86_jit_scalar_alu_function_virtuals_closed;
pub use atomic::*;
pub use bit_offset::*;
pub use bmi::*;
pub use cmpccxadd::*;
pub use cmpxchg::*;
pub use crc32::*;
pub use mem_state_compare::*;
pub use movbe::*;
pub(crate) use movdir64b::*;
pub use movrs::*;
pub use multiply::*;
pub use push_value::*;
pub use shift::*;
pub(crate) use stack::*;
pub use tbm::*;
