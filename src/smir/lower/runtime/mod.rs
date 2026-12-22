//! Native execution adapters for SMIR blocks.
//!
//! [`ExecMem`] delegates executable storage and host entry to `rax-smir`.
//! The x86-64 and AArch64 identity trampolines transfer [`GuestRegs`] and
//! [`Aarch64GuestRegs`] respectively. Both hosts use [`Aarch32GuestRegs`]
//! to narrow AArch32 and Thumb state on return. RISC-V blocks access
//! [`RiscVGuestRegs`] directly through the native calling convention.

#![cfg(feature = "smir-jit")]

use rax_smir::abi::x86_64::{
    X86_GUEST_CALL_FN_OFFSET, X86_GUEST_CTX_OFFSET, X86_GUEST_EXIT_PC_OFFSET,
    X86_GUEST_FS_BASE_OFFSET, X86_GUEST_GS_BASE_OFFSET, X86_GUEST_LOAD_FN_OFFSET,
    X86_GUEST_STORE_FN_OFFSET, X86_STATE_PTR_AT_RBP,
};

pub use super::{
    A64_FAST_TLB_BITS, A64_FAST_TLB_MASK, A64_FAST_TLB_SIZE, A64CasPairArgs, A64FastTlbEntry,
    A64LoadRet, A64SimdOpArgs, Aarch64GuestRegs,
};
pub use code_cache::{L1CodeCache, PageEpoch, SharedCodeCache};
pub use rax_smir::abi::x86_64::{
    GuestRegs, X86_VECTOR_STATE_INACTIVE, X86_VECTOR_STATE_K16, X86_VECTOR_STATE_K64,
    X86_VECTOR_STATE_XMM16, X86_VECTOR_STATE_YMM16, X86AtomicCasFn, X86AtomicCasRet,
    X86AtomicRmwFn, X86AtomicRmwOp, X86AtomicRmwRet,
};
pub use rax_smir::runtime::ExecMem;
#[cfg(feature = "guest-x86_64")]
pub(crate) use rax_smir::runtime::admission::x86_64::*;
pub use rax_smir::runtime::admission::*;
pub use rax_smir::runtime::cache as code_cache;
pub use rax_smir::runtime::executable_memory::ExecMemError;
pub use rax_smir_interpreter::runtime::{
    Aarch64PauthRuntime, aarch64_x86_fp_helper, aarch64_x86_simd_helper,
};
#[cfg(feature = "guest-x86_64")]
pub use rax_smir_x86_64::admission::*;

pub use rax_smir::abi::aarch32::{Aarch32GuestRegs, Aarch32MemHelpers, Aarch32NativeExit};

pub use super::cross::riscv_x86_64_abi::{
    RISCV_FP_RESULT_INVALID, RiscVAtomicCasStatus, RiscVAtomicOpCode, RiscVFpOpCode,
    RiscVIntCryptoOpCode, RiscVMemoryOrderCode,
};

pub use rax_smir::abi::riscv::registers::{
    RiscVAtomicCasResult, RiscVAtomicResult, RiscVFpResult, RiscVGuestRegs, RiscVLoadResult,
};

/// Byte offset of `GuestRegs.exit_pc` (after `gpr[32]` + `rflags`). An exit stub
/// writes the resume guest PC here via the state pointer.
pub const EXIT_PC_OFFSET: i32 = X86_GUEST_EXIT_PC_OFFSET;

/// Offset of the `*mut GuestRegs` state pointer relative to a lowered block's
/// frame pointer (RBP), under the `rax_smir_enter_native` trampoline's stack
/// layout: the trampoline does `sub rsp,24; [rsp+8]=state` before `call`, and
/// the block's prologue `push rbp; mov rbp,rsp` lands RBP 24 bytes below that
/// slot — so `[rbp+24]` holds the state pointer throughout the block. An exit
/// stub loads it from here to record `exit_pc` (no reserved guest register).
pub const STATE_PTR_AT_RBP: i32 = X86_STATE_PTR_AT_RBP;

/// Byte offset of `GuestRegs.ctx` (the memory-helper context pointer).
pub const CTX_OFFSET: i32 = X86_GUEST_CTX_OFFSET;
/// Byte offset of `GuestRegs.load_fn` (the memory-load helper address).
pub const LOAD_FN_OFFSET: i32 = X86_GUEST_LOAD_FN_OFFSET;
/// Byte offset of `GuestRegs.store_fn` (the memory-store helper address).
pub const STORE_FN_OFFSET: i32 = X86_GUEST_STORE_FN_OFFSET;
/// Byte offset of `GuestRegs.fs_base` (the FS segment base for `fs:` operands).
pub const FS_BASE_OFFSET: i32 = X86_GUEST_FS_BASE_OFFSET;
/// Byte offset of `GuestRegs.gs_base` (the GS segment base for `gs:` operands).
pub const GS_BASE_OFFSET: i32 = X86_GUEST_GS_BASE_OFFSET;
/// Byte offset of `GuestRegs.call_fn` (the lift-through-calls helper address).
pub const CALL_FN_OFFSET: i32 = X86_GUEST_CALL_FN_OFFSET;
