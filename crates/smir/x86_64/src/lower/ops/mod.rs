//! lower_op dispatch groups

mod bitwise;
mod comparisons;
mod data_movement;
mod extensions;
mod fp;
mod generic_ext;
mod generic_mem_helpers;
mod integer_arithmetic;
mod memory;
mod shifts;
mod system;
mod vector;
mod vector_ext;
mod x86_vec_direct;
mod x87;
pub(crate) use x87::x86_x87_state_shape_valid;
