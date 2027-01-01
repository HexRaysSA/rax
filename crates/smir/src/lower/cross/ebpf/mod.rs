//! Native lowering of whole eBPF and Solana SBPF programs.
//!
//! Input is the output of [`crate::lift::ebpf::EbpfLifter::lift_program`]. A
//! host-independent plan selects the operations; one emitter per host turns it
//! into code that keeps the guest registers in host registers, pushes guest
//! calls onto both the shadow and the host stack, charges the instruction
//! budget once per basic block, and accesses guest memory through the view
//! that [`EbpfMemoryModel`] describes. Whatever native code does not finish
//! leaves through a site with the exact guest state; see [`crate::abi::ebpf`]
//! for the contract with the runtime.

mod aarch64;
mod label;
mod plan;
#[cfg(test)]
mod tests;
mod x86_64;

use rax_core::extensions::aarch64::{self as extensions, Extensions};
use rax_model_ebpf::EbpfConfig;

use crate::ir::SmirFunction;
use crate::lower::LowerError;

pub use plan::{EbpfCallSite, EbpfCallTargetSource, EbpfSite, EbpfSiteAction};

/// Guest memory layouts with an inline access path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EbpfMemoryModel {
    /// Every access calls the runtime.
    Opaque,
    /// One contiguous range, with the store range inside the load range.
    Flat {
        /// The load range starts at guest address zero.
        from_zero: bool,
    },
    /// The SBPF segments selected by address bits 32 and up.
    Segmented {
        /// Log2 of the frame size when the stack has a gap after each frame.
        stack_gap: Option<u32>,
    },
}

/// Direct access to the current stack frame through a host pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EbpfFrameWindow {
    /// Bytes below `r10` that belong to the frame.
    pub bytes: u32,
    /// Host distance between the frames of a caller and its callee.
    pub host_step: i64,
}

/// Parameters fixed when a program is compiled.
#[derive(Clone, Copy, Debug)]
pub struct EbpfLowerOptions<'a> {
    /// Execution parameters; the program was lifted for the same ones.
    pub config: &'a EbpfConfig,
    /// Layout of the memory view the runtime installs.
    pub memory: EbpfMemoryModel,
    /// Frame window, when every entry and call can establish one.
    pub window: Option<EbpfFrameWindow>,
    /// Number of the first site. Programs that call each other through the
    /// call table need disjoint site numbers.
    pub first_site: u32,
    /// Whether an AArch64 host has the Large System Extensions.
    pub large_system_extensions: bool,
}

/// Native code of a program.
#[derive(Clone, Debug)]
pub struct EbpfNativeCode {
    /// Position-independent host code.
    pub code: Vec<u8>,
    /// Offset of the [`crate::abi::ebpf::EbpfNativeEntry`] function.
    pub entry: u32,
    /// Guest address and code offset of every block, the points at which
    /// execution can start.
    pub blocks: Vec<(u64, u32)>,
    /// Guest address and code offset of every function as a call target.
    pub functions: Vec<(u64, u32)>,
    /// Instructions at which native code can leave.
    pub sites: Vec<EbpfSite>,
    /// Guest byte ranges `[start, end)` the code was compiled from.
    pub instruction_ranges: Vec<(u64, u64)>,
}

/// Lower a program for an AArch64 host.
pub fn lower_for_aarch64(
    functions: &[SmirFunction],
    options: &EbpfLowerOptions<'_>,
) -> Result<EbpfNativeCode, LowerError> {
    let plan = plan::plan_program(functions, options.config)?;
    let mut native = aarch64::lower(plan, options)?;
    native.instruction_ranges = plan::instruction_ranges(functions);
    Ok(native)
}

/// Lower a program for an x86-64 host.
pub fn lower_for_x86_64(
    functions: &[SmirFunction],
    options: &EbpfLowerOptions<'_>,
) -> Result<EbpfNativeCode, LowerError> {
    let plan = plan::plan_program(functions, options.config)?;
    let mut native = x86_64::lower(plan, options)?;
    native.instruction_ranges = plan::instruction_ranges(functions);
    Ok(native)
}

/// Whether native code on this host can use the Large System Extensions of AArch64.
pub fn host_has_large_system_extensions() -> bool {
    extensions::host().contains(Extensions::LSE)
}

/// Lower a program for the host this library runs on.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub fn lower_for_host(
    functions: &[SmirFunction],
    options: &EbpfLowerOptions<'_>,
) -> Result<EbpfNativeCode, LowerError> {
    #[cfg(target_arch = "aarch64")]
    return lower_for_aarch64(functions, options);
    #[cfg(target_arch = "x86_64")]
    return lower_for_x86_64(functions, options);
}
