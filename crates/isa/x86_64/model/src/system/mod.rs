//! Validation and register effects for privileged and system instructions.

pub mod control_regs;
pub mod cpuid;
pub mod descriptor;
pub mod flags;
pub mod invpcid;
pub mod msr;
pub mod stack_flags;
pub mod sysenter;
pub mod timing;

pub use control_regs::{
    X86ControlWriteEffect, X86ControlWriteFault, X86ControlWriteState, validate_x86_control_write,
};
pub use cpuid::*;
pub use descriptor::*;
pub use flags::*;
pub use invpcid::*;
pub use msr::*;
pub use stack_flags::*;
pub use sysenter::*;
pub use timing::{
    X86_LEGACY_PMC_COUNT, X86_LEGACY_PMC_WIDTH, X86PmcFault, X86PmcState, read_x86_pmc,
};
