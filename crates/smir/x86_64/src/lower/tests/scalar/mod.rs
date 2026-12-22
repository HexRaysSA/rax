//! Integer, flag, stack and atomic lowering tests.

use super::*;

#[cfg(feature = "smir-jit")]
mod ah_flags;
mod alu;
mod apx;
#[cfg(feature = "smir-jit")]
mod atomic_rmw;
#[cfg(feature = "smir-jit")]
mod bit_offset;
#[cfg(feature = "smir-jit")]
mod cmpxchg;
mod flag_control;
#[cfg(feature = "smir-jit")]
mod mem_rmw_flagless;
#[cfg(feature = "smir-jit")]
mod mem_state_compare;
#[cfg(feature = "smir-jit")]
mod movbe;
#[cfg(feature = "smir-jit")]
mod push_flags;
#[cfg(feature = "smir-jit")]
mod push_value;
mod random;
mod spills_and_control_flow;
mod tbm;
mod xadd;
