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
mod flag_places;
mod flag_setters;
#[cfg(feature = "smir-jit")]
mod frame;
mod host_operand;
mod kernel_control;
mod local_call;
#[cfg(feature = "smir-jit")]
mod masked_bytes;
mod masked_store;
mod memory_address;
mod memory_value;
mod mxcsr;
mod page_crossings;
mod read_modify_write;
mod register_pair;
mod scalar_alu_rmw;
mod scalar_alu_source;
mod scalar_memory;
mod shared;
mod shared_pages;
mod stack;
mod status_flags;
mod string_operand;
mod string_skips;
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
pub(super) use chain::Boundary;
pub use chained_call::x86_calls_can_end_region;
pub(super) use compact::{blocks_in_cycles, resident};
pub(super) use fast_tlb::{DeferredMemSlowPath, host_supports_lahf_lm};
pub(super) use fast_tlb_vector::{DeferredVectorMemSlowPath, VectorMemAccess};
pub(super) use flag_places::{BlockFlags, FlagPlace, FlagUse, parking_blocks, unused_flags};
pub(super) use flag_setters::{FlagSetter, FlagSetters};
pub use host_operand::SparedRegisters;
pub(super) use host_operand::{HostMiss, HostOperands};
pub(super) use local_call::LocalCalls;
#[cfg(feature = "smir-jit")]
pub(super) use masked_bytes::DeferredMaskedBytes;
pub(crate) use memory_address::{
    make_x86_stack_address, match_x86_stack_address, x86_guest_segment_base_offset,
};
pub(super) use mxcsr::{MXCSR_EXCEPTION_MASKS, MxcsrTransfer};
pub(super) use register_pair::DeferredRegisterPair;
pub(super) use scalar_memory::SlowPathAddress;
pub(super) use shared::{SharedCode, SharedCodeUses};
pub(super) use shared_pages::{FLAGS_APART, SharedPages};
pub(super) use status_flags::ParkedFlags;
pub(super) use string_operand::DeferredString;
#[cfg(all(test, feature = "smir-jit"))]
pub(crate) use vector_operand::BorrowedOperands;
pub(super) use vector_operand::{DeferredOperandSlowPath, OperandInstruction, OperandResult};
pub(super) use vsib_loop::DeferredVsibLoop;
pub(super) use x87_data::DeferredX87;
