//! General-purpose register, flag, stack and scalar atomic operations.

use super::*;

#[cfg(feature = "smir-jit")]
mod ah_flags;
mod alu;
mod alu_immediate;
mod bit_offset;
#[cfg(feature = "smir-jit")]
mod cmpccxadd;
mod cmpxchg;
#[cfg(feature = "smir-jit")]
mod enter;
mod flag_control;
mod high_byte_replay;
#[cfg(feature = "smir-jit")]
mod leave;
mod mem_state_compare;
#[cfg(feature = "smir-jit")]
mod movbe;
#[cfg(feature = "smir-jit")]
mod movdir64b;
#[cfg(feature = "smir-jit")]
mod movrs;
#[cfg(feature = "smir-jit")]
mod push_value;
mod random;
mod require_tbm;
mod software;
#[cfg(feature = "smir-jit")]
mod stack_flags;
mod xadd;

pub use alu::*;
pub(crate) use alu_immediate::{
    X86ScalarAluImmediate, scalar_alu_immediate_is_encodable, x86_scalar_alu_immediate_candidate,
    x86_scalar_alu_immediate_shape, x86_scalar_alu_immediate_valid,
};
pub use bit_offset::*;
#[cfg(feature = "smir-jit")]
pub use cmpccxadd::*;
pub use cmpxchg::*;
#[cfg(feature = "smir-jit")]
pub(crate) use enter::*;
pub(crate) use flag_control::*;
#[cfg(feature = "smir-jit")]
pub(crate) use leave::*;
pub use mem_state_compare::*;
#[cfg(feature = "smir-jit")]
pub use movbe::*;
#[cfg(feature = "smir-jit")]
pub use movrs::*;
#[cfg(feature = "smir-jit")]
pub use push_value::*;
pub(crate) use random::*;
pub use software::X86HostScalarCaps;
#[cfg(feature = "smir-jit")]
pub(crate) use stack_flags::*;
pub(crate) use xadd::*;
