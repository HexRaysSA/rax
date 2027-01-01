//! What the tests of random code need from the host.
//!
//! Regions follow one another in `jit_run_fast_chain` on an x86-64 host. On an
//! AArch64 host they do that by themselves.

use std::ops::Range;
use std::sync::Arc;

use super::super::JitRegion;
use crate::cpu::X86_64Vcpu;

#[cfg(target_arch = "x86_64")]
pub(super) use super::super::compile::{with_optimized_regions, with_spared_registers};
#[cfg(target_arch = "aarch64")]
use rax_core::extensions::aarch64::{Extensions, without};
#[cfg(target_arch = "x86_64")]
pub(super) use rax_smir_x86_64::host::{HostLevel, with_host_level};

/// Run `body`, which optimizes every region before the lowerer sees it. An
/// AArch64 host does not use the SMIR optimizer.
#[cfg(target_arch = "aarch64")]
pub(super) fn with_optimized_regions<R>(body: impl FnOnce() -> R) -> R {
    body()
}

/// Run `body`. If `always` is set, its regions keep registers in the state wherever that
/// is possible. Also returns how many of them do. An AArch64 host has enough registers.
pub(super) fn with_sparing<R>(always: bool, body: impl FnOnce() -> R) -> (R, u64) {
    #[cfg(target_arch = "x86_64")]
    if always {
        return with_spared_registers(body);
    }
    #[cfg(target_arch = "aarch64")]
    let _ = always;
    (body(), 0)
}

/// A host with fewer instructions than this one can have.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HostLevel {
    /// Armv8.0 with the instructions of FEAT_CRC32. Without FEAT_AFP, native code checks
    /// floating-point operands and results for the cases in which x86 and AArch64
    /// differ.
    Armv8,
}

/// Run `body` with native code for a processor of `level`. It must not start
/// threads.
#[cfg(target_arch = "aarch64")]
pub(super) fn with_host_level<R>(level: HostLevel, body: impl FnOnce() -> R) -> R {
    match level {
        HostLevel::Armv8 => without(Extensions::OPTIONAL, body),
    }
}

/// The level with the most other code. An x86-64 processor without AVX runs the
/// VEX, XOP and EVEX instructions as sequences of SSE instructions.
#[cfg(target_arch = "x86_64")]
pub(super) const REDUCED: HostLevel = HostLevel::Sse42;
#[cfg(target_arch = "aarch64")]
pub(super) const REDUCED: HostLevel = HostLevel::Armv8;

/// Run `region`, which starts at RIP, and the regions behind it up to about
/// `limit` instructions. An x86-64 host returns to the region table at most
/// `hops` times.
///
/// Returns whether native code can go on at RIP. Otherwise the interpreter has to
/// execute the instruction there, or to report its fault. `None` if the region
/// cannot have others behind it, and has not run.
#[cfg(target_arch = "x86_64")]
pub(super) fn run_regions(
    cpu: &mut X86_64Vcpu,
    region: &Arc<JitRegion>,
    hops: usize,
    limit: u64,
) -> Option<bool> {
    use crate::cpu::ChainLimit;

    if !region.fast_chainable {
        return None;
    }
    let (rip, tag) = (cpu.regs.rip, cpu.jit_mode_tag());
    let limit = ChainLimit::Poll(limit);
    let chain = cpu.jit_run_fast_chain(region, rip, tag, &mut 0, hops, limit);
    chain.map(|(deopted, _)| !deopted)
}

#[cfg(target_arch = "aarch64")]
pub(super) fn run_regions(
    cpu: &mut X86_64Vcpu,
    region: &Arc<JitRegion>,
    _hops: usize,
    limit: u64,
) -> Option<bool> {
    let (rip, before) = (cpu.regs.rip, cpu.insn_count);
    cpu.jit_run_cached_region(region, limit);
    let retired = cpu.insn_count - before;
    assert!(
        retired <= limit,
        "{retired} instructions instead of {limit}"
    );
    Some((retired != 0 || cpu.regs.rip != rip) && !cpu.jit_has_fault())
}

/// Run `region`, which starts at RIP, for up to `iterations` backward edges, and
/// verify it with `RAX_JIT_VERIFY`.
pub(super) fn run_alone(cpu: &mut X86_64Vcpu, region: &JitRegion, iterations: u64) {
    #[cfg(target_arch = "x86_64")]
    cpu.jit_run_region_with_budget(region, iterations);
    #[cfg(target_arch = "aarch64")]
    cpu.jit_run_region_native_with_budget(region, iterations);
}

/// Compile the region at RIP like the run loop, which lowers the lifted code if it
/// can, or from the code that the SMIR optimizer makes of it.
pub(super) fn compile_region(
    cpu: &mut X86_64Vcpu,
    allow_call: bool,
    is_optimized: bool,
) -> Option<Arc<JitRegion>> {
    let mut compile = || cpu.jit_compile_region_with_options(true, allow_call, None);
    let region = if is_optimized {
        with_optimized_regions(compile)
    } else {
        compile()
    };
    region.expect("compilation does not fault").map(Arc::new)
}

/// Tell the CPU that the accesses of the instructions at `code` are in another page
/// each time. Regions on an AArch64 host then look into the whole fast TLB at once,
/// and those on an x86-64 host always do.
pub(super) fn scatter_accesses(cpu: &mut X86_64Vcpu, code: Range<u64>) {
    #[cfg(target_arch = "aarch64")]
    cpu.jit_scatter_accesses(code);
    #[cfg(target_arch = "x86_64")]
    let _ = (cpu, code);
}

/// Forget all regions, because other code is at their addresses.
pub(super) fn forget_regions(cpu: &mut X86_64Vcpu) {
    cpu.jit_cache.clear();
    cpu.jit_ineligible.clear();
    #[cfg(target_arch = "x86_64")]
    cpu.jit_chain.clear();
    #[cfg(target_arch = "aarch64")]
    cpu.jit_host.invalidate_code();
    cpu.drain_smc();
}
