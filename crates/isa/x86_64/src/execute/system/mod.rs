//! System instructions: CPUID, RDMSR, WRMSR, LGDT, LIDT, CLI, STI, etc.

mod cache;
mod control_regs;
mod cpuid;
mod descriptor;
mod descriptor_table;
mod extended_control;
mod fence;
mod flags;
mod invpcid;
mod msr;
mod nop;
mod random;
mod stack_flags;
mod syscall;
mod sysenter;
mod timing;
mod x2apic;

// Re-export all instruction functions
pub use cache::*;
pub use control_regs::*;
pub use cpuid::*;
pub use descriptor::*;
pub(crate) use extended_control::*;
pub use fence::*;
pub use flags::*;
pub use invpcid::*;
pub use msr::*;
pub use nop::*;
pub(crate) use random::*;
pub use stack_flags::*;
pub use syscall::*;
pub use sysenter::*;
pub use timing::*;
