//! Compatibility exports for x86-64 execution and instruction metadata.

pub use rax_isa_x86_64::{
    AccessType, CURRENT_RIP, GDT_ENTRY_CPUNODE, GDT_ENTRY_TLS_MAX, GDT_ENTRY_TLS_MIN,
    LINUX_USER_CS, LINUX_USER_DS, LINUX_USER32_CS, Mmu, RIP_HISTORY, RIP_IDX, USER_GDT_BASE,
    X86_64Config, X86_64Vcpu, X86EventSource, X86SegmentFault, X86SyscallInsn, X86UserEvent,
    X86UserSegment, X86UserTrap, XSAVE_EXTENDED_OFFSET, XSAVE_HEADER_OFFSET, XSAVE_LEGACY_SIZE,
    XrstorError, XsaveImage, bios, flags, gdt_entry, get_total_instruction_count,
    instruction_metadata,
};
pub(crate) use rax_model_x86_64::{MXCSR_SUPPORTED_MASK, apx, identity, mxcsr_value_is_valid};

pub use rax_model_x86_64::{
    crypto::clmul,
    integer,
    simd::{f16c, pcmpxstrx},
};

#[doc(hidden)]
pub use rax_core::timing;
