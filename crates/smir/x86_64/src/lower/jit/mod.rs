//! x86-64 lowering for native exits, register transfers and guest memory.

mod access_helper;
mod access_run;
mod bit_operations;
mod call;
mod callout;
mod chain;
mod chained_call;
#[cfg(feature = "smir-jit")]
mod cmpccxadd;
mod cmpxchg_pair;
mod compact;
mod conditional_memory;
mod crc32;
mod division;
mod exits;
mod fast_tlb;
mod fast_tlb_vector;
#[cfg(feature = "smir-jit")]
mod frame;
mod host_operand;
mod kernel_control;
mod masked_store;
mod memory_address;
mod memory_value;
mod mxcsr;
mod read_modify_write;
mod register_pair;
mod scalar_alu_rmw;
mod scalar_alu_source;
mod scalar_memory;
mod shared;
mod stack;
mod status_flags;
mod string_operand;
mod vector_memory;
mod vector_operand;
mod vsib_loop;
mod x87_data;

#[cfg(feature = "smir-jit")]
mod bmi;
#[cfg(feature = "smir-jit")]
mod mul;
#[cfg(feature = "smir-jit")]
mod scalar_atomic;
#[cfg(feature = "smir-jit")]
mod scratch;
#[cfg(feature = "smir-jit")]
mod shift;
#[cfg(feature = "smir-jit")]
mod tbm;
#[cfg(feature = "smir-jit")]
mod vector_memory_replay;

pub(super) use access_helper::AccessHelper;
pub(super) use access_run::{MissedRun, access_runs};
pub use chained_call::x86_calls_can_end_region;
pub(super) use compact::blocks_in_cycles;
pub(super) use fast_tlb::{DeferredMemSlowPath, host_supports_lahf_lm};
pub(super) use fast_tlb_vector::{DeferredVectorMemSlowPath, VectorMemAccess};
pub(super) use host_operand::HostOperands;
pub(crate) use memory_address::{
    make_x86_stack_address, match_x86_stack_address, x86_guest_segment_base_offset,
};
pub(super) use mxcsr::{MXCSR_EXCEPTION_MASKS, MxcsrTransfer};
pub(super) use register_pair::DeferredRegisterPair;
pub(super) use scalar_memory::SlowPathAddress;
pub(super) use shared::{SharedCode, SharedCodeUses};
pub(super) use status_flags::{FlagUse, ParkedFlags, parking_blocks};
pub(super) use string_operand::DeferredString;
#[cfg(all(test, feature = "smir-jit"))]
pub(crate) use vector_operand::BorrowedOperands;
pub(super) use vector_operand::{DeferredOperandSlowPath, OperandInstruction, OperandResult};
pub(super) use vsib_loop::DeferredVsibLoop;
pub(super) use x87_data::DeferredX87;
