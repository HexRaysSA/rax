//! Native translation, execution and verification of AArch64 guest code.
//!
//! When a guest loop head turns hot, the region is lifted to SMIR
//! (Aarch64Lifter), optimized, lowered to host code (Aarch64Lowerer on AArch64,
//! Aarch64X86_64Lowerer on x86-64), mapped W^X (ExecutableMemory) and run in
//! one call. Frontier terminators (RET/BR/SVC/...) lower to native-exit stubs
//! that record the resume guest PC; memory operations go through the callbacks
//! in `memory`, which use the CPU's MMU and report faults.
//!
//! Builds without `smir-jit` keep the checkpointed policy in [`execution`] and
//! the interpreted path of the EL0 embedder adapter in `pauth_user`.

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use crate::aarch64::cpu::AArch64Cpu;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use rax_model_arm::common::cpu::{ArmError, CpuExit};
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use rax_model_arm::common::features::ArmFeatures;

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod admission;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod bounded;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod cache;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod compile;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod entry;
mod execution;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod fallback;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod invalidate;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod marshal;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod memory;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod pauth;
mod pauth_user;
#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod region;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod run;
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
mod slice;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod state;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod stats;
#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod tests;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod tlb;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod vector_memory;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod verify;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod words;

pub(super) use execution::NativeExecution;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(super) use state::{A64_JIT_HOT_THRESHOLD, Aarch64JitState, JitModeTag, JitRegion};
