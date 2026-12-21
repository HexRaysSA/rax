//! Backend-owned checkpoint payloads and stable producer identifiers.

mod table;
pub use table::{BackendContexts, HVF_ARM64_MAX_BYTES, HVF_INTEL_MAX_BYTES};

/// Standalone AArch32 interpreter, versioned by its inner context tag.
pub const AARCH32_CONTEXT: u32 = 1;
/// ARM1176 interpreter and its S3C64xx platform, versioned by its inner tag.
pub const S3C64XX_CONTEXT: u32 = 2;
/// RISC-V interpreter and ordered adapter events, versioned by its inner tag.
pub const RISCV_CONTEXT: u32 = 3;
/// Software x86 CPU/MMU/user context, versioned by its inner tag.
pub const X86_64_CONTEXT: u32 = 4;
/// Software AArch64 core, memory observations and pending adapter execution.
pub const AARCH64_CONTEXT: u32 = 5;
/// Native ARM64 HVF CPU and shared VM producer, with distinct inner tags.
pub const HVF_AARCH64_CONTEXT: u32 = 6;
/// Native Intel HVF CPU and shared VM producer, with distinct inner tags.
pub const HVF_INTEL_CONTEXT: u32 = 7;
/// Software Cortex-M core, internal controllers and adapter execution state.
pub const CORTEX_M_CONTEXT: u32 = 8;
/// Hexagon software packet engine and its represented in-flight transaction.
pub const HEXAGON_CONTEXT: u32 = 9;
/// GSC RV32 hart and its represented platform/runtime state, with resource bindings.
pub const GSC_CONTEXT: u32 = 10;
/// S5L8900 ARM1176 core and complete represented platform, with resource bindings.
pub const S5L8900_CONTEXT: u32 = 11;
/// Managed Linux KVM CPU and shared VM records.
pub const KVM_X86_64_CONTEXT: u32 = 12;
/// ARM926EJ-S RealView Versatile/PB (`versatilepb`) core and complete board peripherals.
pub const VERSATILEPB_CONTEXT: u32 = 13;
/// ARM926EJ-S Integrator/CP (`integratorcp`) core and complete board peripherals.
pub const INTEGRATORCP_CONTEXT: u32 = 14;
/// An injected ARM926 platform, identified by its inner producer and version.
pub const ARM926_PLATFORM_CONTEXT: u32 = 15;

pub const KVM_CPU_TAG: &[u8; 8] = b"RAXKCPU1";
pub const KVM_VM_TAG: &[u8; 8] = b"RAXKVM01";

/// An opaque, bounded backend-owned record. Its kind identifies its producer;
/// an architectural register projection cannot substitute for this payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendContext {
    pub kind: u32,
    pub data: Vec<u8>,
}
