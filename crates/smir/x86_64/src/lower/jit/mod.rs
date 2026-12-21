//! x86-64 lowering for native exits, register transfers and guest memory.

mod bit_operations;
mod call;
mod conditional_memory;
mod crc32;
mod division;
mod exits;
mod fast_tlb;
mod memory_address;
mod memory_value;
mod read_modify_write;
mod scalar_alu_rmw;
mod scalar_alu_source;
mod scalar_memory;
mod stack;
mod vector_memory;

#[cfg(feature = "smir-jit")]
mod bmi;
#[cfg(feature = "smir-jit")]
mod mul;
#[cfg(feature = "smir-jit")]
mod scalar_atomic;
#[cfg(feature = "smir-jit")]
mod shift;
#[cfg(feature = "smir-jit")]
mod tbm;
#[cfg(feature = "smir-jit")]
mod vector_memory_replay;

pub(super) use fast_tlb::{DeferredMemSlowPath, host_supports_lahf_lm};
pub(crate) use memory_address::{
    make_x86_stack_address, match_x86_stack_address, x86_guest_segment_base_offset,
};
