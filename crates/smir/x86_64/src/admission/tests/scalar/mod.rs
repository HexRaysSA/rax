//! Scalar integer, atomic, stack and BMI tests.

use super::*;

mod alu;
mod alu_immediate;
mod apx_bmi2_shift;
mod apx_bmi_memory;
mod apx_mulx;
mod apx_mulx_memory;
mod atomic_callback;
mod atomic_rmw;
mod bit_offset;
mod bmi2_shift;
mod bmi2_shift_memory;
mod bswap_undefined;
mod byte_xchg;
mod cmpccxadd;
mod cmpxchg;
mod enter;
mod high_byte_replay;
mod lea;
mod leave;
mod movbe;
mod multiply;
mod ordinary_stack;
mod push_value;
mod random_state;
mod same_width_movx;
mod tbm;
mod xadd;
