//! Instruction and state checks for native x86-64 execution.

#[cfg(test)]
use rax_smir::abi::aarch64::Aarch64GuestRegs;
#[cfg(test)]
use rax_smir::abi::riscv::registers::RiscVGuestRegs;
pub(crate) use rax_smir::abi::x86_64::*;
#[cfg(test)]
pub(crate) use rax_smir::runtime::ExecMem;
pub(crate) use rax_smir::runtime::admission::x86_64::*;
#[cfg(test)]
pub(crate) use rax_smir::runtime::admission::*;
#[cfg(all(target_arch = "x86_64", target_os = "macos"))]
use rax_smir::runtime::executable_memory::running_under_rosetta;

use crate::{
    X86_GUEST_APX_ENABLED_OFFSET, X86_GUEST_CALL_FN_OFFSET, X86_GUEST_CMPCCXADD_FN_OFFSET,
    X86_GUEST_CPL_OFFSET, X86_GUEST_CR0_OFFSET, X86_GUEST_CR4_OFFSET, X86_GUEST_CTX_OFFSET,
    X86_GUEST_EXIT_PC_OFFSET, X86_GUEST_FS_BASE_OFFSET, X86_GUEST_GPR_COUNT,
    X86_GUEST_GS_BASE_OFFSET, X86_GUEST_K_OFFSET, X86_GUEST_LOAD_FN_OFFSET, X86_GUEST_MM_OFFSET,
    X86_GUEST_MMX_ACTIVE_OFFSET, X86_GUEST_MXCSR_OFFSET, X86_GUEST_PAIR_LOAD_FN_OFFSET,
    X86_GUEST_PAIR_STORE_FN_OFFSET, X86_GUEST_RFLAGS_OFFSET, X86_GUEST_STORE_FN_OFFSET,
    X86_GUEST_TSC_AUX_OFFSET, X86_GUEST_VEC_LOAD_FN_OFFSET, X86_GUEST_VEC_STORE_FN_OFFSET,
    X86_GUEST_VECTOR_ACTIVE_OFFSET, X86_GUEST_X87_TAG_WORD_OFFSET, X86_GUEST_XCR0_OFFSET,
    X86_GUEST_XGETBV1_OFFSET, X86_GUEST_ZMM_OFFSET, X86_HOST_MXCSR_OFFSET, X86_STATE_PTR_AT_RBP,
};

mod clobber;
mod diagnostics;
mod evex;
mod host_features;
mod jit;
mod legacy;
mod mxcsr;
mod replay;
mod scalar;
mod vector;
mod vex;

pub use clobber::*;
pub use diagnostics::classify_rejection;
pub(crate) use evex::*;
#[cfg(target_arch = "x86_64")]
pub(crate) use host_features::*;
pub use jit::*;
pub use legacy::*;
pub use mxcsr::*;
pub use replay::x86_native_vector_mask_independent_excluding;
pub(crate) use replay::*;
pub use scalar::*;
pub use vector::*;
pub(crate) use vex::*;

/// Rosetta does not preserve unmasked MXCSR mask bits across native execution;
/// keep the unmasked-vector fast path on physical x86-64 hosts only.
#[cfg(target_arch = "x86_64")]
pub fn x86_native_unmasked_mxcsr_supported() -> bool {
    #[cfg(target_os = "macos")]
    {
        !running_under_rosetta()
    }
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

#[cfg(test)]
mod tests;
