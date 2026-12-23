//! Native execution of hot guest code.
//!
//! `admission` samples branch targets and decides what may run natively,
//! `frontier` finds where a region returns to the interpreter, `compile` turns
//! guest bytes into a region and `execution` runs it. Native code calls back
//! through `memory`, `control_transfer`, `system` and `fallback`. `verify`
//! compares a region with direct execution. Code writes and translation changes
//! reach the region tables through `cpu/invalidation.rs`.

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use super::*;

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod admission;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod compile;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod control_transfer;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod diagnostics;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod execution;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod fallback;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod frontier;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod memory;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod state;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod system;
mod verify;

#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod tests;

/// Default per-invocation backward-edge iteration budget for free-running loops
/// in `run_loop` and `rax_jit_call`. Bounds each native slice so housekeeping,
/// interrupts, and SMC drains remain responsive while amortizing trampoline cost.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) const JIT_DEFAULT_LOOP_BUDGET: u64 = 4096;

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(super) use state::{JitHashMap, JitHashSet, JitRegion};

#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(super) use {admission::JIT_HOT_THRESHOLD, compile::JIT_LIFT_WINDOW};

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
pub(super) use {
    admission::jit_mem_enabled,
    control_transfer::{jit_call_enabled, rax_jit_call},
    fallback::{jit_strict_host_enabled, rax_jit_exec_fallback_insn},
    state::{ActiveGuestRegsPtr, jit_mxcsr_masks_all_exceptions, merge_native_rflags},
    system::{rax_jit_read_cr8, rax_jit_tsc, rax_jit_write_control},
};

#[cfg(any(test, all(feature = "smir-jit", target_arch = "x86_64")))]
pub(crate) use verify::JitVerifyVsibStop;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use {
    control_transfer::{
        rax_jit_far_call, rax_jit_far_jump, rax_jit_far_return, rax_jit_fast_system_transfer,
    },
    memory::{
        rax_jit_cache_control, rax_jit_cmpccxadd, rax_jit_cmpxchg8b16b, rax_jit_enter,
        rax_jit_mem_atomic_rmw, rax_jit_mem_cas, rax_jit_mem_load, rax_jit_mem_store,
        rax_jit_pair_load, rax_jit_pair_store, rax_jit_string_op, rax_jit_vec_load,
        rax_jit_vec_store, rax_jit_x87_op, rax_jit_xsave,
    },
    system::{
        rax_jit_cli, rax_jit_cpuid, rax_jit_descriptor_table_load, rax_jit_descriptor_table_store,
        rax_jit_invlpg, rax_jit_invpcid, rax_jit_io, rax_jit_msr, rax_jit_pmc, rax_jit_stack_flags,
        rax_jit_sti, rax_jit_system_selector, rax_jit_system_selector_load,
    },
};
