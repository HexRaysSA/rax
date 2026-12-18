//! x86_64 CPU emulator implementation.

pub mod bios;
mod cpu;
mod decode;
pub use decode::metadata as instruction_metadata;
mod exception;
pub(crate) mod execute;
pub(crate) mod inspection;
mod linear;
pub(crate) mod memory;
#[cfg(test)]
mod memory_tests;
mod simd_native;
mod threaded;
mod user_gdt;
mod user_mode;
#[cfg(test)]
mod user_mode_tests;
mod user_xstate;

pub use rax_model_x86_64::flags;
pub(crate) use rax_model_x86_64::{MXCSR_SUPPORTED_MASK, apx, identity, mxcsr_value_is_valid};

pub use cpu::{
    CURRENT_RIP, RIP_HISTORY, RIP_IDX, X86_64Config, X86_64Vcpu, get_total_instruction_count,
};
pub use memory::{AccessType, Mmu};
pub use user_gdt::{
    GDT_ENTRY_CPUNODE, GDT_ENTRY_TLS_MAX, GDT_ENTRY_TLS_MIN, USER_GDT_BASE, X86SegmentFault,
    X86UserSegment, gdt_entry,
};
pub use user_mode::{
    LINUX_USER_CS, LINUX_USER_DS, LINUX_USER32_CS, X86EventSource, X86SyscallInsn, X86UserEvent,
    X86UserTrap,
};
pub use user_xstate::{
    XSAVE_EXTENDED_OFFSET, XSAVE_HEADER_OFFSET, XSAVE_LEGACY_SIZE, XrstorError, XsaveImage,
};

// Compatibility path for callers that previously reached VM-wide timing
// through the x86-64 ISA namespace. Internal code uses `crate::vm::timing`.
#[doc(hidden)]
pub use crate::vm::timing;

// Compatibility alias for the former file/module name.
pub(crate) use memory as mmu;
