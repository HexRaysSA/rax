//! AArch64 instruction execution, exceptions, memory and interrupt delivery.

use std::collections::HashSet;
use std::fmt::Debug;

use super::exceptions::{ExceptionType, SyndromeRegister, exception_target_el, parse_spsr};
use super::gic::{Gic, GicConfig};
use super::mmu::{Mmu, MmuConfig, TranslationFault};
use super::sysregs::SystemRegisters;
use super::{NUM_ELS, NUM_GPRS, NUM_SIMD_REGS, sctlr};

use rax_model_arm::common::cpu::{
    ArmCpu, ArmError, ArmException, ArmProfile, ArmVersion, CpuExit, MemoryFaultInfo,
    MemoryFaultType, ProcessorState, WatchpointKind,
};
use rax_model_arm::common::features::ArmFeatures;
use rax_model_arm::common::memory::ArmMemory;
use rax_model_arm::common::sysreg::Aarch64SysRegEncoding;
use rax_state::arm::aarch64::Aarch64SystemRegisters;

mod aarch32;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod bounded_jit;
mod branch;
mod checkpoint;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod jit_compile;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod jit_fallback;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod jit_run;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod jit_tlb;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod jit_verify;
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
mod slice_jit;
mod system_counter;

#[cfg(feature = "test-instrumentation")]
mod test_support;

pub use checkpoint::CoreCheckpoint;
pub use system_counter::SystemCounterState;
mod entry;
#[cfg(test)]
mod event_tests;
mod events;
mod exception_return;
mod exec;
mod fp_access;
#[cfg(test)]
mod fp_control_tests;
mod fp_profile;
#[cfg(test)]
mod fp_trap_tests;
mod fp_traps;
#[cfg(test)]
mod fpexc32_tests;
mod identity;
mod instruction;
mod instruction_debug;
#[cfg(test)]
mod instruction_debug_tests;
mod interrupt_binding;
mod interrupt_delivery;
#[cfg(test)]
mod interrupt_delivery_tests;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod native_admission;
mod native_execution;
mod psci_entry;
#[cfg(test)]
mod sve_profile_tests;
#[cfg(test)]
mod timer_output_tests;

mod math;
#[cfg(test)]
mod sve_admission_tests;
pub use math::*;
mod memory;
mod pauth;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod pauth_jit;
mod pauth_user_jit;
mod registers;
mod simd;
mod state;
mod sve;
mod system;
mod system_step;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod user_cycle_counter_tests;
mod user_mode;

pub use user_mode::UserDebugRegisters;

// =============================================================================
// CPU Configuration
// =============================================================================

/// AArch64 CPU configuration.
#[derive(Clone, Debug)]
pub struct AArch64Config {
    /// Architecture version.
    pub version: ArmVersion,
    /// Enabled features.
    pub features: ArmFeatures,
    /// Pointer-authentication algorithm and failure profile.
    pub pauth: super::pauth::PauthConfig,
    /// Initial exception level (0 through 3).
    pub initial_el: u8,
    /// GIC configuration.
    pub gic_config: Option<GicConfig>,
    /// Number of breakpoint registers, normalized to 2..=16 on construction.
    pub num_breakpoints: u8,
    /// Number of watchpoint registers, normalized to 2..=16 on construction.
    pub num_watchpoints: u8,
}

impl Default for AArch64Config {
    fn default() -> Self {
        Self {
            version: ArmVersion::V8_0A,
            features: ArmFeatures::armv8_0_base(),
            pauth: super::pauth::PauthConfig::default(),
            initial_el: 1,
            gic_config: Some(GicConfig::default()),
            num_breakpoints: 6,
            num_watchpoints: 4,
        }
    }
}

impl AArch64Config {
    /// Create configuration for ARMv8.0-A.
    pub fn v8_0() -> Self {
        Self {
            version: ArmVersion::V8_0A,
            features: ArmFeatures::armv8_0_base(),
            ..Default::default()
        }
    }

    /// Create configuration for ARMv8.1-A.
    pub fn v8_1() -> Self {
        Self {
            version: ArmVersion::V8_1A,
            features: ArmFeatures::armv8_1_base(),
            ..Default::default()
        }
    }

    /// Create configuration for ARMv8.2-A.
    pub fn v8_2() -> Self {
        Self {
            version: ArmVersion::V8_2A,
            features: ArmFeatures::armv8_2_base(),
            ..Default::default()
        }
    }

    /// Create configuration for ARMv9.0-A.
    pub fn v9_0() -> Self {
        Self {
            version: ArmVersion::V9_0A,
            features: ArmFeatures::armv9_0_base(),
            ..Default::default()
        }
    }
}

// =============================================================================
// AArch64 CPU
// =============================================================================

/// AArch64 CPU emulator.
pub struct AArch64Cpu {
    // Note: Debug derived manually below due to Box<dyn ArmMemory>
    // =========================================================================
    // General Purpose Registers
    // =========================================================================
    /// X0-X30 (64-bit general purpose registers).
    x: [u64; NUM_GPRS],

    /// Stack pointers for each EL.
    sp_el: [u64; NUM_ELS],

    /// Program Counter.
    pc: u64,

    // =========================================================================
    // Processor State (PSTATE)
    // =========================================================================
    /// NZCV condition flags.
    nzcv: u8,

    /// DAIF interrupt masks (D, A, I, F).
    daif: u8,

    /// Current exception level (0-3).
    current_el: u8,

    /// SP selection (false = SP_EL0, true = SP_ELx).
    sp_sel: bool,

    /// Active AArch32-specific PSTATE fields; X/V registers remain shared.
    aarch32: Option<super::aarch32_state::Aarch32Pstate>,
    aarch32_monitor: crate::aarch32::instructions::ExclusiveMonitor,

    /// PAN (Privileged Access Never).
    pan: bool,

    /// UAO (User Access Override).
    uao: bool,

    /// DIT (Data Independent Timing).
    dit: bool,

    /// SSBS (Speculative Store Bypass Safe).
    ssbs: bool,

    /// TCO (Tag Check Override).
    tco: bool,

    /// BTYPE (Branch Type for BTI).
    btype: u8,

    /// IL (Illegal execution state).
    il: bool,

    /// SS (Software Step).
    ss: bool,

    // =========================================================================
    // SIMD/FP Registers
    // =========================================================================
    /// V0-V31 (128-bit SIMD/FP registers).
    v: [u128; NUM_SIMD_REGS],

    /// Floating-point Control Register.
    fpcr: u32,

    /// Floating-point Status Register.
    fpsr: u32,

    // =========================================================================
    // SVE (Scalable Vector Extension)
    // =========================================================================
    /// SVE Vector Length in bits (must be multiple of 128, min 128, max 2048).
    /// For simplicity, we use VL=128 which makes Z registers equivalent to V registers.
    sve_vl: u16,

    /// SVE Predicate registers P0-P15.
    /// Each bit corresponds to one byte of the vector (VL/8 bits per predicate).
    /// For VL=128: 16 bits, VL=256: 32 bits, etc.
    /// We use u32 to support up to VL=256.
    sve_p: [u32; 16],

    /// First-fault register (FFR) - special predicate for first-fault loads.
    sve_ffr: u32,

    // =========================================================================
    // System Registers
    // =========================================================================
    /// All system registers.
    sysregs: SystemRegisters,

    // =========================================================================
    // MMU
    // =========================================================================
    /// Memory Management Unit.
    mmu: Mmu,

    // =========================================================================
    // GIC
    // =========================================================================
    /// Generic Interrupt Controller, shared with the memory bridge so that
    /// distributor/redistributor MMIO and the CPU's ICC system registers
    /// observe the same state.
    gic: Option<std::sync::Arc<std::sync::Mutex<Gic>>>,
    gic_cpu_id: usize,
    gic_shared: bool,
    nonsecure_reset: bool,
    /// Lock-free mirror of this CPU's GIC IRQ line (published by the GIC on
    /// every state change); checked on the hot path of `step_system`.
    gic_irq_line: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Cached generic-timer output levels mirrored into GIC PPIs (virt PPI 27,
    /// phys PPI 30); avoids locking the GIC when nothing changed.
    timer_levels: (bool, bool),
    /// Target-owned common system counter; standalone cores retain local ticks.
    system_counter: Option<system_counter::SystemCounterBinding>,
    /// Guarded-page attribute of the most recent successful instruction fetch.
    instruction_guarded: std::sync::atomic::AtomicBool,
    /// Translation level of the most recent MMU fault, for abort syndromes.
    /// (Atomic only for interior mutability behind `&self`; the CPU is
    /// single-threaded.)
    last_fault_level: std::sync::atomic::AtomicU8,
    /// Bits [63:56] of the most recent data address whose top byte
    /// translation ignored (TBI), with bit 0 set; 0 when the most recent
    /// data address kept its top byte. A fault on that access reports the
    /// address with its tag restored. (Atomic only for interior mutability
    /// behind `&self`.)
    tbi_tag: std::sync::atomic::AtomicU64,
    /// Remaining debug-log quota for delivered faults.
    fault_log_budget: u32,
    /// Ring buffer of recently executed PCs (boot debugging).
    pc_ring: [u64; 64],
    pc_ring_idx: usize,

    // =========================================================================
    // Memory
    // =========================================================================
    /// Physical memory.
    memory: Box<dyn ArmMemory>,

    // =========================================================================
    // Execution State
    // =========================================================================
    /// Instruction count.
    insn_count: u64,

    /// Width of the current instruction, for precise AArch32 exception IL.
    last_instruction_size: u8,

    /// Cycle count.
    cycle_count: u64,

    /// Trusted process-personality read source, not architectural PMU state.
    /// The argument is this core's modulo-2^64 retired-cycle count.
    el0_cycle_counter: Option<fn(u64) -> u64>,

    /// Optional half-open `[lo, hi)` PC clamp for bounded user execution (used
    /// by Windows ARM64EC homogeneous code ranges so neither native regions nor
    /// budgeted interpreter steps execute across an ISA boundary).
    pc_bounds: Option<(u64, u64)>,

    /// Portable native continuation and per-instance execution policy.
    execution: native_execution::NativeExecution,

    /// SMIR hot-block JIT tier state (region cache + hotness counters). Present
    /// on aarch64 and x86_64 hosts with the `smir-jit` feature.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    jit: Aarch64JitState,

    /// CPU halted.
    halted: bool,

    /// Waiting for interrupt.
    wfi: bool,

    /// Waiting for event.
    wfe: bool,

    /// Event signaled.
    event_register: std::sync::Arc<std::sync::atomic::AtomicBool>,

    /// Asynchronous host wakeup / JIT safepoint kick handle.
    kick: std::sync::Arc<rax_core::sync::kick::VcpuKick>,

    /// Shared SMP cluster coherency epochs for cross-PE TLBI / IC broadcasts.
    cluster_coherency: Option<std::sync::Arc<Aarch64ClusterCoherency>>,
    /// Last observed `cluster_coherency.tlbi_epoch`.
    seen_tlbi_epoch: u64,
    /// Last observed `cluster_coherency.ic_epoch`.
    seen_ic_epoch: u64,

    /// Pending exceptions.
    pending_exceptions: Vec<ArmException>,

    // =========================================================================
    // Debug
    // =========================================================================
    /// Breakpoints (PC addresses).
    breakpoints: HashSet<u64>,

    /// Watchpoints (address, size, kind).
    watchpoints: Vec<(u64, usize, WatchpointKind)>,

    // =========================================================================
    // Configuration
    // =========================================================================
    /// CPU configuration.
    config: AArch64Config,
}

impl std::fmt::Debug for AArch64Cpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AArch64Cpu")
            .field("pc", &format_args!("0x{:016x}", self.pc))
            .field("current_el", &self.current_el)
            .field("sp_sel", &self.sp_sel)
            .field("nzcv", &format_args!("{:04b}", self.nzcv))
            .field("daif", &format_args!("{:04b}", self.daif))
            .field("insn_count", &self.insn_count)
            .field("halted", &self.halted)
            .finish_non_exhaustive()
    }
}

// =============================================================================
// ArmCpu Trait Implementation
// =============================================================================

// =============================================================================
// System-mode execution (full-machine emulation)
// =============================================================================
//
// `ArmCpu::step` surfaces faults and exception-generating instructions as
// errors/exits — the right behavior for the instruction-level oracle tests.
// Booting an OS instead requires architectural delivery: SVC vectors to the
// EL1 handler, page faults become data aborts with a syndrome, and GIC/timer
// interrupts asynchronously enter the vector table. `step_system` wraps the
// same execution core with that delivery layer.

/// Map an MMU walk fault to the internal fault-type enum (for AT/PAR).
fn translation_fault_type_of(fault: &TranslationFault) -> MemoryFaultType {
    use super::mmu::TranslationFaultType as T;
    match fault.fault_type {
        T::Translation => MemoryFaultType::Translation,
        T::Permission => MemoryFaultType::Permission,
        T::Alignment => MemoryFaultType::Alignment,
        T::AccessFlag => MemoryFaultType::AccessFlag,
        T::AddressSize => MemoryFaultType::AddressSize,
        T::ExternalAbort => MemoryFaultType::External,
    }
}

/// Map an internal fault type + translation level to the architectural fault
/// status code.
fn fsc_for_fault(fault_type: MemoryFaultType, level: u8) -> super::exceptions::FaultStatusCode {
    use super::exceptions::FaultStatusCode as F;
    let level = level.min(3);
    match fault_type {
        MemoryFaultType::Translation => match level {
            0 => F::TranslationL0,
            1 => F::TranslationL1,
            2 => F::TranslationL2,
            _ => F::TranslationL3,
        },
        MemoryFaultType::AccessFlag => match level {
            1 => F::AccessFlagL1,
            2 => F::AccessFlagL2,
            _ => F::AccessFlagL3,
        },
        MemoryFaultType::Permission => match level {
            1 => F::PermissionL1,
            2 => F::PermissionL2,
            _ => F::PermissionL3,
        },
        MemoryFaultType::Alignment => F::Alignment,
        MemoryFaultType::AddressSize => match level {
            0 => F::AddressSizeL0,
            1 => F::AddressSizeL1,
            2 => F::AddressSizeL2,
            _ => F::AddressSizeL3,
        },
        _ => F::SyncExternal,
    }
}

// ============================================================================
// SMIR hot-block JIT tier (aarch64 host; opt-in via the `smir-jit` feature).
//
// Mirrors the x86_64 tier (`crates/isa/x86_64/src/cpu/mod.rs`): when a guest
// loop head turns hot, the region is lifted to SMIR (Aarch64Lifter), optimized,
// lowered to native AArch64 under the identity register map (Aarch64Lowerer),
// W^X-mapped (ExecutableMemory), and run in one call through the rax_a64_enter_native
// trampoline. Frontier terminators (RET/BR/SVC/...) lower to native-exit stubs
// that record the resume guest PC; memory ops (when jit.mem is set) route
// through the rax_a64_mem_* helpers (MMU-translated, fault-bail). Validated
// differentially against the interpreter.
// ============================================================================

/// Back-edge hits to a loop head before it is promoted (compiled).
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
const A64_JIT_HOT_THRESHOLD: u32 = 64;

/// A compiled native AArch64 region: W^X executable code + its entry offset.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(crate) struct JitRegion {
    exec: rax_smir::runtime::executable_memory::ExecutableMemory,
    entry_offset: usize,
    /// The region touches V (SIMD/FP) registers, so it must run through the FP
    /// trampoline that additionally marshals V0-V31 + FPCR/FPSR. Integer-only
    /// regions use the cheaper GPR-only trampoline.
    uses_fp: bool,
    /// Architectural access requirements, captured before dead-result removal.
    fp_access: rax_model_arm::common::fp_access::FpAccessRequirements,
    /// Original guest FP feature dependencies, independent of dead results.
    fp_features: ArmFeatures,
    /// Memory regions require interpreter SP checks when SA/SA0 is enabled.
    uses_memory: bool,
    /// Virtual/physical 4 KiB source-frame bindings for the lift window.
    source_pages: Vec<(u64, u64)>,
    /// One checked PAuth instruction, with a dispatcher exit after retirement.
    pauth_instruction: Option<u32>,
    /// One original instruction; every outgoing edge returns to the dispatcher.
    bounded_instruction: Option<u32>,
}

/// Native translation/control state and selected FP/SIMD capabilities.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct JitModeTag {
    translation_and_controls: u64,
    features: u64,
    bounded: bool,
    memory_enabled: bool,
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
impl JitModeTag {
    /// Policy-only key independent of the TTBR0 base frame, enabling
    /// cross-TTBR/ASID translation reuse when source bytes match verbatim.
    #[inline]
    pub(crate) fn policy_bits(&self) -> u64 {
        (self.translation_and_controls & 0xfff)
            ^ (self.features.rotate_left(13))
            ^ (u64::from(self.memory_enabled) << 63)
    }
}

/// Per-CPU JIT tier state.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(crate) struct Aarch64JitState {
    /// Compiled single-instruction bounded regions keyed by `(pc, mode)`.
    cache: std::collections::HashMap<(u64, JitModeTag), Option<std::sync::Arc<JitRegion>>>,
    /// Per-head hit counter for bounded single-instruction promotion.
    hot: std::collections::HashMap<u64, u32>,
    /// Compiled multi-block CFG regions keyed by `(entry_pc, mode)`.
    multi_cache:
        std::collections::HashMap<(u64, JitModeTag), std::sync::Arc<jit_compile::MultiBlockRegion>>,
    /// Per-head backedge/forward-target hit counter for multi-block promotion.
    multi_hot: std::collections::HashMap<u64, u32>,
    /// Memoized ineligible heads with 32-byte code snapshot (survives unrelated SMC).
    ineligible: std::collections::HashMap<
        (u64, JitModeTag),
        [u8; jit_compile::A64_JIT_INELIGIBLE_SNAP_LEN],
    >,
    /// Cross-TTBR/ASID translation reuse cache keyed by `(entry_pc, policy_bits)`.
    translations:
        std::collections::HashMap<(u64, u64), std::sync::Arc<jit_compile::MultiBlockRegion>>,
    translation_bytes: usize,
    /// Monotonic MMU/translation epoch for O(1) cached region validation.
    mmu_gen: u64,
    /// Reusable pooled `Aarch64GuestRegs` frame with helper pointers initialized once.
    guest_regs_pool: Option<Box<rax_smir::abi::aarch64::Aarch64GuestRegs>>,
    /// 4 KiB page bases covered by some cached region's guest code.
    code_pages: std::collections::HashSet<u64>,
    /// Set when a write hit a `code_pages` entry; drained at safe boundaries.
    smc_dirty: bool,
    /// Synchronous bounded entry owns helper faults instead of replaying MMIO.
    bounded_active: bool,
    /// True while inside a multi-block native burst (`jit_run_fast_chain`).
    multi_block_active: bool,
    /// True when the active multi-block burst is executing EL0 user mode.
    multi_block_user_mode: bool,
    /// Non-`Continue` exit or error produced by an inline `A64FallbackBlock`.
    fallback_exit: Option<Result<CpuExit, ArmError>>,
    /// Store undo log active only under `RAX_JIT_VERIFY=1`.
    verify_mem_undo: Option<Vec<(u64, u8, [u8; 16])>>,
    /// Set when a fallback instruction executed under `RAX_JIT_VERIFY=1` (whose
    /// direct interpreter memory writes bypass `verify_mem_undo`).
    verify_fallback_dirty: bool,
    /// Derived diagnostic counter; compiled caches and entry counts are not state.
    bounded_runs: u64,
    /// Direct-mapped 1024-entry read/write fast TLB for inline JIT plain-RAM hits.
    fast_tlb: jit_tlb::A64FastTlb,
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
    slices: slice_jit::SliceCache,
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
impl Default for Aarch64JitState {
    fn default() -> Self {
        Self {
            cache: Default::default(),
            hot: Default::default(),
            multi_cache: Default::default(),
            multi_hot: Default::default(),
            ineligible: Default::default(),
            translations: Default::default(),
            translation_bytes: 0,
            mmu_gen: 1,
            guest_regs_pool: None,
            code_pages: Default::default(),
            smc_dirty: false,
            bounded_active: false,
            multi_block_active: false,
            multi_block_user_mode: false,
            fallback_exit: None,
            verify_mem_undo: None,
            verify_fallback_dirty: false,
            bounded_runs: 0,
            fast_tlb: Default::default(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
            slices: Default::default(),
        }
    }
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use rax_smir::abi::aarch64::{A64CasPairArgs, A64LoadRet};

/// JIT memory-load helper: MMU-translate + read through the vcpu. `ok == 0` on a
/// fault. Legacy regions replay at the interpreter frontier; bounded entries
/// retain the actual error and never replay a completed memory/device access.
///
/// # Safety
/// `ctx` must be the live `*mut AArch64Cpu` the JIT installed for this run.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
unsafe extern "C" fn rax_a64_mem_load(
    ctx: *mut AArch64Cpu,
    addr: u64,
    size: u32,
    signed: u32,
) -> A64LoadRet {
    // SAFETY: the synchronous native entry exclusively owns this CPU. No
    // other CPU reference is accessed while this scoped helper executes.
    let cpu = unsafe { &mut *ctx };
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, size as usize, false) {
        return A64LoadRet { value: 0, ok: 0 };
    }
    let res = match size {
        1 => cpu.mem_read_u8(addr).map(|v| {
            if signed != 0 {
                v as i8 as i64 as u64
            } else {
                v as u64
            }
        }),
        2 => cpu.mem_read_u16(addr).map(|v| {
            if signed != 0 {
                v as i16 as i64 as u64
            } else {
                v as u64
            }
        }),
        4 => cpu.mem_read_u32(addr).map(|v| {
            if signed != 0 {
                v as i32 as i64 as u64
            } else {
                v as u64
            }
        }),
        _ => cpu.mem_read_u64(addr),
    };
    match res {
        Ok(value) => {
            if cpu.jit.verify_mem_undo.is_none() {
                cpu.populate_jit_fast_tlb(addr, false);
            }
            A64LoadRet { value, ok: 1 }
        }
        Err(error) => {
            if cpu.jit.bounded_active {
                cpu.execution.native_fault = Some(error);
            }
            A64LoadRet { value: 0, ok: 0 }
        }
    }
}

/// JIT memory-store helper. Returns 0 on fault (region bails to the interpreter).
///
/// # Safety
/// `ctx` must be the live `*mut AArch64Cpu` the JIT installed for this run.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
unsafe extern "C" fn rax_a64_mem_store(
    ctx: *mut AArch64Cpu,
    addr: u64,
    value: u64,
    size: u32,
) -> u64 {
    let cpu = unsafe { &mut *ctx };
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, size as usize, true) {
        return 0;
    }
    if !cpu.jit_verify_log_write(addr, size as usize) {
        return 0;
    }
    let res = match size {
        1 => cpu.mem_write_u8(addr, value as u8),
        2 => cpu.mem_write_u16(addr, value as u16),
        4 => cpu.mem_write_u32(addr, value as u32),
        _ => cpu.mem_write_u64(addr, value),
    };
    match res {
        Ok(()) => {
            if cpu.jit.verify_mem_undo.is_none() {
                cpu.populate_jit_fast_tlb(addr, true);
            }
            1
        }
        Err(error) => {
            if cpu.jit.bounded_active {
                cpu.execution.native_fault = Some(error);
            }
            0
        }
    }
}

/// JIT vector-load helper. Reads `size` bytes (8 or 16) from guest memory and
/// writes them (zero-extended to 128 bits) into the destination V register's
/// slot in the state struct (`state.v[2*dst_idx..]`); the lowered code then
/// reloads that V register. `state` is `*mut Aarch64GuestRegs`; the vcpu is
/// reached via `state.ctx`. Returns 0 on a fault (region bails).
///
/// # Safety
/// `state` must be the live state struct the JIT installed for this run, with a
/// valid `ctx`.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
unsafe extern "C" fn rax_a64_vec_load(
    state: *mut rax_smir::abi::aarch64::Aarch64GuestRegs,
    addr: u64,
    dst_idx: u32,
    size: u32,
) -> u64 {
    let st = unsafe { &mut *state };
    // SAFETY: the state and CPU are distinct exclusively owned objects in the
    // synchronous native call. No framing callback retains a CPU borrow.
    let cpu = unsafe { &mut *(st.ctx as *mut AArch64Cpu) };
    let len = (size as usize).min(16);
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, len, false) {
        return 0;
    }
    // Translate and permission-check each byte independently, exactly like the
    // interpreter's SIMD load path. A single mem_read_u64 per 8-byte chunk would
    // translate only the chunk's first byte, so a vector load straddling a guest
    // page boundary would read the second page from adjacent PHYSICAL memory,
    // bypassing that page's mapping/permissions. (#45)
    let mut bytes = [0u8; 16];
    for j in 0..(size as usize).min(16) {
        match cpu.mem_read_u8(addr.wrapping_add(j as u64)) {
            Ok(b) => bytes[j] = b,
            Err(error) => {
                if cpu.jit.bounded_active {
                    cpu.execution.native_fault = Some(error);
                }
                return 0;
            }
        }
    }
    // bytes[8..16] stay zero for an 8-byte (D-register) load, zeroing the top half.
    let lo = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let hi = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let i = (dst_idx as usize) * 2;
    st.v[i] = lo;
    st.v[i + 1] = hi;
    1
}

/// JIT vector-store helper. Reads the source V register from its state slot
/// (`state.v[2*src_idx..]`, which the lowered code has just published) and stores
/// `size` bytes to guest memory. Returns 0 on a fault.
///
/// # Safety
/// As [`rax_a64_vec_load`].
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
unsafe extern "C" fn rax_a64_vec_store(
    state: *mut rax_smir::abi::aarch64::Aarch64GuestRegs,
    addr: u64,
    src_idx: u32,
    size: u32,
) -> u64 {
    let st = unsafe { &*state };
    let cpu = unsafe { &mut *(st.ctx as *mut AArch64Cpu) };
    let len = (size as usize).min(16);
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, len, true) {
        return 0;
    }
    if !cpu.jit_verify_log_write(addr, len) {
        return 0;
    }
    let i = (src_idx as usize) * 2;
    // Translate and permission-check each byte independently, like the
    // interpreter's SIMD store path — a per-8-byte mem_write_u64 would translate
    // only the first byte and let a page-straddling vector store overwrite the
    // second page's adjacent physical memory, bypassing its mapping. (#45)
    let mut bytes = [0u8; 16];
    bytes[0..8].copy_from_slice(&st.v[i].to_le_bytes());
    bytes[8..16].copy_from_slice(&st.v[i + 1].to_le_bytes());
    for j in 0..(size as usize).min(16) {
        if let Err(error) = cpu.mem_write_u8(addr.wrapping_add(j as u64), bytes[j]) {
            if cpu.jit.bounded_active {
                cpu.execution.native_fault = Some(error);
            }
            return 0;
        }
    }
    1
}

/// JIT LSE atomic RMW helper (`LDADD`/`LDCLR`/`LDEOR`/`LDSET`/`LDSMAX`/
/// `LDSMIN`/`LDUMAX`/`LDUMIN`/`SWP`).
///
/// # Safety
/// `ctx` must be the live `*mut AArch64Cpu` installed for this native call.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
unsafe extern "C" fn rax_a64_atomic_rmw(
    ctx: *mut AArch64Cpu,
    addr: u64,
    src: u64,
    op_code: u64,
    size: u32,
    _order_code: u64,
) -> A64LoadRet {
    use rax_smir::abi::aarch64::x86_64::decode_atomic_op;
    use rax_smir::ir::types::AtomicOp;

    let cpu = unsafe { &mut *ctx };
    let Some(op) = decode_atomic_op(op_code) else {
        return A64LoadRet { value: 0, ok: 0 };
    };
    let bits = match size {
        1 => 8u32,
        2 => 16,
        4 => 32,
        8 => 64,
        _ => return A64LoadRet { value: 0, ok: 0 },
    };
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, size as usize, true) {
        return A64LoadRet { value: 0, ok: 0 };
    }
    if !cpu.jit_verify_log_write(addr, size as usize) {
        return A64LoadRet { value: 0, ok: 0 };
    }
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let o = src & mask;
    let ram_op = match op {
        AtomicOp::Add => rax_memory::atomic_ram::RamAtomicOp::Add,
        AtomicOp::Sub => rax_memory::atomic_ram::RamAtomicOp::Sub,
        AtomicOp::Neg => rax_memory::atomic_ram::RamAtomicOp::Neg,
        AtomicOp::And => rax_memory::atomic_ram::RamAtomicOp::And,
        AtomicOp::Or => rax_memory::atomic_ram::RamAtomicOp::Or,
        AtomicOp::Xor => rax_memory::atomic_ram::RamAtomicOp::Xor,
        AtomicOp::Nand => rax_memory::atomic_ram::RamAtomicOp::Nand,
        AtomicOp::Max => rax_memory::atomic_ram::RamAtomicOp::Max,
        AtomicOp::Min => rax_memory::atomic_ram::RamAtomicOp::Min,
        AtomicOp::Umax => rax_memory::atomic_ram::RamAtomicOp::Umax,
        AtomicOp::Umin => rax_memory::atomic_ram::RamAtomicOp::Umin,
        AtomicOp::Swap => rax_memory::atomic_ram::RamAtomicOp::Swap,
    };
    if !cpu.memory.is_big_endian() && (addr & 0xFFF) + u64::from(size) <= 4096 {
        match cpu.translate_address(addr, true, false).and_then(|pa| {
            cpu.memory
                .atomic_rmw_le(
                    pa,
                    size as usize,
                    ram_op,
                    o,
                    std::sync::atomic::Ordering::SeqCst,
                )
                .map_err(ArmError::from)
        }) {
            Ok(old) => {
                return A64LoadRet {
                    value: old & mask,
                    ok: 1,
                };
            }
            Err(error) => {
                if cpu.jit.bounded_active {
                    cpu.execution.native_fault = Some(error);
                }
                return A64LoadRet { value: 0, ok: 0 };
            }
        }
    }
    let read_res = match size {
        1 => cpu.mem_read_u8(addr).map(u64::from),
        2 => cpu.mem_read_u16(addr).map(u64::from),
        4 => cpu.mem_read_u32(addr).map(u64::from),
        _ => cpu.mem_read_u64(addr),
    };
    let old = match read_res {
        Ok(v) => v & mask,
        Err(error) => {
            if cpu.jit.bounded_active {
                cpu.execution.native_fault = Some(error);
            }
            return A64LoadRet { value: 0, ok: 0 };
        }
    };
    let new = ram_op.apply(old, o, size as usize) & mask;
    let write_res = match size {
        1 => cpu.mem_write_u8(addr, new as u8),
        2 => cpu.mem_write_u16(addr, new as u16),
        4 => cpu.mem_write_u32(addr, new as u32),
        _ => cpu.mem_write_u64(addr, new),
    };
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    match write_res {
        Ok(()) => A64LoadRet { value: old, ok: 1 },
        Err(error) => {
            if cpu.jit.bounded_active {
                cpu.execution.native_fault = Some(error);
            }
            A64LoadRet { value: 0, ok: 0 }
        }
    }
}

/// JIT LSE single compare-and-swap helper (`CAS`/`CASA`/`CASL`/`CASAL`).
///
/// # Safety
/// `ctx` must be the live `*mut AArch64Cpu` installed for this native call.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
unsafe extern "C" fn rax_a64_cas(
    ctx: *mut AArch64Cpu,
    addr: u64,
    expected: u64,
    new_val: u64,
    size: u32,
    _order_code: u64,
) -> A64LoadRet {
    let cpu = unsafe { &mut *ctx };
    let mask = match size {
        1 => 0xffu64,
        2 => 0xffff,
        4 => 0xffff_ffff,
        8 => u64::MAX,
        _ => return A64LoadRet { value: 0, ok: 0 },
    };
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, size as usize, true) {
        return A64LoadRet { value: 0, ok: 0 };
    }
    if !cpu.jit_verify_log_write(addr, size as usize) {
        return A64LoadRet { value: 0, ok: 0 };
    }
    if !cpu.memory.is_big_endian() && (addr & 0xFFF) + u64::from(size) <= 4096 {
        match cpu.translate_address(addr, true, false).and_then(|pa| {
            cpu.memory
                .atomic_cas_le(
                    pa,
                    size as usize,
                    expected & mask,
                    new_val & mask,
                    std::sync::atomic::Ordering::SeqCst,
                )
                .map_err(ArmError::from)
        }) {
            Ok((old, _)) => {
                return A64LoadRet {
                    value: old & mask,
                    ok: 1,
                };
            }
            Err(error) => {
                if cpu.jit.bounded_active {
                    cpu.execution.native_fault = Some(error);
                }
                return A64LoadRet { value: 0, ok: 0 };
            }
        }
    }
    let read_res = match size {
        1 => cpu.mem_read_u8(addr).map(u64::from),
        2 => cpu.mem_read_u16(addr).map(u64::from),
        4 => cpu.mem_read_u32(addr).map(u64::from),
        _ => cpu.mem_read_u64(addr),
    };
    let old = match read_res {
        Ok(v) => v & mask,
        Err(error) => {
            if cpu.jit.bounded_active {
                cpu.execution.native_fault = Some(error);
            }
            return A64LoadRet { value: 0, ok: 0 };
        }
    };
    if old == (expected & mask) {
        let nv = new_val & mask;
        let write_res = match size {
            1 => cpu.mem_write_u8(addr, nv as u8),
            2 => cpu.mem_write_u16(addr, nv as u16),
            4 => cpu.mem_write_u32(addr, nv as u32),
            _ => cpu.mem_write_u64(addr, nv),
        };
        if let Err(error) = write_res {
            if cpu.jit.bounded_active {
                cpu.execution.native_fault = Some(error);
            }
            return A64LoadRet { value: 0, ok: 0 };
        }
    }
    A64LoadRet { value: old, ok: 1 }
}

/// JIT LSE compare-and-swap-pair helper (`CASP`/`CASPA`/`CASPL`/`CASPAL`).
///
/// # Safety
/// `ctx` and `args` must point to live, exclusively borrowed structs for this
/// synchronous native call.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
unsafe extern "C" fn rax_a64_cas_pair(
    ctx: *mut AArch64Cpu,
    addr: u64,
    args: *mut A64CasPairArgs,
    _order_code: u64,
) -> u64 {
    let cpu = unsafe { &mut *ctx };
    let Some(a) = (unsafe { args.as_mut() }) else {
        return 0;
    };
    let total_pair_bytes = (a.size as usize).saturating_mul(2);
    if cpu.jit.multi_block_active
        && (!matches!(a.size, 4 | 8) || !cpu.jit_range_is_plain_ram(addr, total_pair_bytes, true))
    {
        return 0;
    }
    if matches!(a.size, 4 | 8) && !cpu.jit_verify_log_write(addr, total_pair_bytes) {
        return 0;
    }
    if a.size == 8 && (addr & 0xF) != 0 {
        if cpu.jit.bounded_active {
            cpu.execution.native_fault = Some(ArmError::MemoryError(MemoryFaultInfo {
                address: addr,
                access: rax_model_arm::common::cpu::AccessType::Write,
                fault_type: MemoryFaultType::Alignment,
                stage2: false,
            }));
        }
        return 0;
    }
    let res: Result<(u64, u64, bool), ArmError> = (|| {
        if !cpu.memory.is_big_endian()
            && matches!(a.size, 4 | 8)
            && (addr & 0xFFF) + (total_pair_bytes as u64) <= 4096
        {
            let pa = cpu.translate_address(addr, true, false)?;
            let ((lo, hi), matched) = cpu
                .memory
                .atomic_cas_pair_le(
                    pa,
                    a.size as usize,
                    (a.expected_lo, a.expected_hi),
                    (a.new_lo, a.new_hi),
                    std::sync::atomic::Ordering::SeqCst,
                )
                .map_err(ArmError::from)?;
            return Ok((lo, hi, matched));
        }
        match a.size {
            4 => {
                let hi_addr = addr.wrapping_add(4);
                let lo = u64::from(cpu.mem_read_u32(addr)?);
                let hi = u64::from(cpu.mem_read_u32(hi_addr)?);
                let matched =
                    lo == (a.expected_lo & 0xffff_ffff) && hi == (a.expected_hi & 0xffff_ffff);
                if matched {
                    cpu.mem_write_u32(addr, a.new_lo as u32)?;
                    cpu.mem_write_u32(hi_addr, a.new_hi as u32)?;
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                Ok((lo, hi, matched))
            }
            8 => {
                let hi_addr = addr.wrapping_add(8);
                let lo = cpu.mem_read_u64(addr)?;
                let hi = cpu.mem_read_u64(hi_addr)?;
                let matched = lo == a.expected_lo && hi == a.expected_hi;
                if matched {
                    cpu.mem_write_u64(addr, a.new_lo)?;
                    cpu.mem_write_u64(hi_addr, a.new_hi)?;
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                Ok((lo, hi, matched))
            }
            _ => Err(ArmError::Internal(format!("invalid CASP size {}", a.size))),
        }
    })();
    match res {
        Ok((lo, hi, matched)) => {
            a.old_lo = lo;
            a.old_hi = hi;
            a.success = u64::from(matched);
            1
        }
        Err(error) => {
            if cpu.jit.bounded_active {
                cpu.execution.native_fault = Some(error);
            }
            0
        }
    }
}

/// Lock-free cross-PE broadcast state for AArch64 SMP `TLBI *IS` and `IC *IS`
/// maintenance instructions so peer PEs flush cached JIT fast-TLB entries and
/// self-modified native blocks promptly.
pub struct Aarch64ClusterCoherency {
    tlbi_epoch: std::sync::atomic::AtomicU64,
    ic_epoch: std::sync::atomic::AtomicU64,
    /// Serialized `(epoch, last_page)` pair for `IC` invalidations so concurrent
    /// writers cannot tear `(epoch, page)` observations. Fast-path readers only
    /// check `ic_epoch` lock-free and take this lock only when `ic_epoch` changed.
    /// `last_page == u64::MAX` denotes a full `IC IALLU*` flush.
    ic_state: std::sync::Mutex<(u64, u64)>,
    cpu_count: u8,
    kicks: Vec<std::sync::OnceLock<std::sync::Arc<rax_core::sync::kick::VcpuKick>>>,
}

impl Aarch64ClusterCoherency {
    pub fn new(cpu_count: u8) -> Self {
        Self {
            tlbi_epoch: std::sync::atomic::AtomicU64::new(0),
            ic_epoch: std::sync::atomic::AtomicU64::new(0),
            ic_state: std::sync::Mutex::new((0, u64::MAX)),
            cpu_count,
            kicks: (0..cpu_count).map(|_| std::sync::OnceLock::new()).collect(),
        }
    }

    pub fn register_kick(&self, id: usize, kick: std::sync::Arc<rax_core::sync::kick::VcpuKick>) {
        if let Some(slot) = self.kicks.get(id) {
            let _ = slot.set(kick);
        }
    }

    #[inline]
    pub(crate) fn is_smp(&self) -> bool {
        self.cpu_count > 1
    }

    #[inline]
    pub(crate) fn tlbi_epoch(&self) -> u64 {
        self.tlbi_epoch.load(std::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn ic_epoch(&self) -> u64 {
        self.ic_epoch.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Cold-path read of the paired `(ic_epoch, last_page)` after observing
    /// `ic_epoch() != seen_ic_epoch`.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    #[cold]
    pub(crate) fn ic_epoch_and_page(&self) -> (u64, u64) {
        self.ic_state
            .lock()
            .map(|guard| *guard)
            .unwrap_or_else(|e| *e.into_inner())
    }

    pub(crate) fn broadcast_tlbi(&self, origin: usize) {
        if self.cpu_count <= 1 {
            return;
        }
        self.tlbi_epoch
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        for (id, slot) in self.kicks.iter().enumerate() {
            if id != origin
                && let Some(kick) = slot.get()
            {
                kick.raise(rax_core::sync::kick_bits::TLB);
            }
        }
    }

    /// Broadcast an instruction-cache invalidation (`IC IALLU*` when `page` is
    /// `None`, or `IC IVAU` for a specific 4 KiB page `Some(va & !0xFFF)`).
    pub(crate) fn broadcast_ic(&self, origin: usize, page: Option<u64>) {
        if self.cpu_count <= 1 {
            return;
        }
        let encoded = page.map_or(u64::MAX, |va| va & !0xFFF);
        {
            let mut guard = self.ic_state.lock().unwrap_or_else(|e| e.into_inner());
            let next_epoch = guard.0.wrapping_add(1);
            *guard = (next_epoch, encoded);
            self.ic_epoch
                .store(next_epoch, std::sync::atomic::Ordering::Release);
        }
        for (id, slot) in self.kicks.iter().enumerate() {
            if id != origin
                && let Some(kick) = slot.get()
            {
                kick.raise(rax_core::sync::kick_bits::SMC);
            }
        }
    }
}

impl AArch64Cpu {
    /// Access this core's asynchronous wakeup / JIT safepoint kick handle.
    pub fn kick(&self) -> &std::sync::Arc<rax_core::sync::kick::VcpuKick> {
        &self.kick
    }

    /// Replace this core's asynchronous wakeup / JIT safepoint kick handle.
    pub fn set_kick(&mut self, kick: std::sync::Arc<rax_core::sync::kick::VcpuKick>) {
        self.kick = kick;
    }

    /// Bind shared SMP cluster coherency state for cross-PE TLBI/IC broadcasts.
    pub fn bind_cluster_coherency(&mut self, coherency: std::sync::Arc<Aarch64ClusterCoherency>) {
        self.seen_tlbi_epoch = coherency.tlbi_epoch();
        self.seen_ic_epoch = coherency.ic_epoch();
        self.cluster_coherency = Some(coherency);
    }

    #[inline]
    pub(crate) fn is_smp(&self) -> bool {
        self.cluster_coherency.as_ref().is_some_and(|c| c.is_smp())
    }

    fn step_direct(&mut self, system_mode: bool) -> Result<CpuExit, ArmError> {
        if let Some(error) = self.execution.native_fault.take() {
            return Err(error);
        }
        if self.halted {
            return Ok(CpuExit::Halt);
        }

        // Check for WFI/WFE completion
        if self.wfi {
            self.tick_system(0)?;
            // WFI wakeup is independent of PSTATE.I/F (DDI0487B.a D1.17.2).
            if self.pending_interrupts(system_mode)?.any() {
                self.wfi = false;
            } else {
                return Ok(CpuExit::Wfi);
            }
        }

        if self.wfe {
            self.tick_system(0)?;
            let interrupt = self.pending_interrupts(system_mode)?;
            if self.take_event() || interrupt.deliverable(self).is_some() {
                self.wfe = false;
            } else {
                return Ok(CpuExit::Wfe);
            }
        }

        // Check for pending interrupts
        if let Some(exit) = self.check_pending_interrupts(system_mode)? {
            return Ok(exit);
        }

        // Execute one instruction
        self.execute_instruction(system_mode)
    }
}

impl ArmCpu for AArch64Cpu {
    fn step(&mut self) -> Result<CpuExit, ArmError> {
        self.step_direct(true)
    }

    fn reset(&mut self) {
        // Reset all registers
        self.x = [0; NUM_GPRS];
        self.sp_el = [0; NUM_ELS];
        self.pc = 0;

        self.nzcv = 0;
        self.daif = 0xF; // All exceptions masked
        self.current_el = self.config.initial_el;
        self.sp_sel = self.config.initial_el != 0;
        self.aarch32 = None;
        self.clear_exclusive_monitor();
        self.last_instruction_size = 4;
        self.pan = false;
        self.uao = false;
        self.dit = false;
        self.ssbs = false;
        self.tco = false;
        self.btype = 0;
        self.il = false;
        self.ss = false;

        self.v = [0; NUM_SIMD_REGS];
        self.fpcr = 0;
        self.fpsr = 0;

        // SVE state (mirrors `new()`): reset() previously left predicate/FFR/VL
        // state dirty, which is incorrect after an architectural reset.
        self.sve_vl = 128;
        self.sve_p = [0; 16];
        self.sve_ffr = 0;

        self.instruction_guarded
            .store(false, std::sync::atomic::Ordering::Relaxed);
        let mpidr = self.sysregs.mpidr_el1;
        self.sysregs.reset();
        self.sysregs.mpidr_el1 = mpidr;
        self.initialize_reset_control_state();
        if self.nonsecure_reset {
            self.sysregs.scr_el3 |= 1 | (1 << 8);
        }
        self.update_pauth_id_registers();
        self.update_debug_id_registers();
        self.mmu = Mmu::new();
        if !self.gic_shared {
            if let Some(ref gic) = self.gic {
                if let Ok(mut gic) = gic.lock() {
                    gic.reset();
                    self.timer_levels = (false, false);
                }
            } else {
                self.timer_levels = (false, false);
            }
        }
        // These are the last published levels. A retained controller, or a
        // failed controller reset, still needs the next timer poll to withdraw
        // its old outputs before another instruction can observe them.

        self.insn_count = 0;
        self.cycle_count = 0;
        self.el0_cycle_counter = None;
        self.halted = false;
        self.wfi = false;
        self.wfe = false;
        self.clear_event();
        self.pending_exceptions.clear();
        self.execution.native_fault = None;
        self.clear_jit_cache();
        self.breakpoints.clear();
        self.watchpoints.clear();
    }

    fn get_gpr(&self, reg: u8) -> u64 {
        self.get_x(reg)
    }

    fn set_gpr(&mut self, reg: u8, value: u64) {
        self.set_x(reg, value);
    }

    fn get_pc(&self) -> u64 {
        self.pc
    }

    fn set_pc(&mut self, value: u64) {
        // A trusted host selecting a new instruction frontier abandons a
        // previously produced synchronous event; cache/policy changes do not.
        self.execution.native_fault = None;
        self.pc = value;
    }

    fn get_sp(&self) -> u64 {
        self.current_sp()
    }

    fn set_sp(&mut self, value: u64) {
        self.set_current_sp(value);
    }

    fn get_lr(&self) -> u64 {
        if let Some(state) = self.aarch32 {
            let index = super::aarch32_state::register_index(14, state.mode)
                .expect("validated AArch32 register bank");
            return u64::from(self.x[usize::from(index)] as u32);
        }
        self.get_x(30) // X30 is the link register in AArch64
    }

    fn set_lr(&mut self, value: u64) {
        if let Some(state) = self.aarch32 {
            let index = super::aarch32_state::register_index(14, state.mode)
                .expect("validated AArch32 register bank");
            let register = &mut self.x[usize::from(index)];
            *register = (*register & 0xffff_ffff_0000_0000) | u64::from(value as u32);
            return;
        }
        self.set_x(30, value);
    }

    fn get_pstate(&self) -> ProcessorState {
        ProcessorState {
            n: self.get_n(),
            z: self.get_z(),
            c: self.get_c(),
            v: self.get_v(),
            q: self.aarch32.is_some_and(|state| state.q),
            ge: self.aarch32.map_or(0, |state| state.ge),
            el: self.current_el,
            sp_sel: self.sp_sel,
            t: self.aarch32.is_some_and(|state| state.t),
            i: (self.daif & 0x2) != 0,
            f: (self.daif & 0x1) != 0,
            a: (self.daif & 0x4) != 0,
            d: (self.daif & 0x8) != 0,
            e: self.aarch32.is_some_and(|state| state.e),
            it_state: self.aarch32.map_or(0, |state| state.it),
            mode: self.aarch32.map_or(0, |state| state.mode),
        }
    }

    fn set_pstate(&mut self, state: ProcessorState) {
        if state.mode & 16 != 0
            && (state.mode == 0x16 || super::aarch32_state::mode_el(state.mode).is_none())
        {
            return;
        }
        self.set_nzcv(state.n, state.z, state.c, state.v);
        if let Some(mode) = super::aarch32_state::mode_el(state.mode) {
            if state.mode != 0x16 {
                self.aarch32 = Some(super::aarch32_state::Aarch32Pstate {
                    mode: state.mode,
                    q: state.q,
                    it: state.it_state,
                    ge: state.ge & 15,
                    e: state.e,
                    t: state.t,
                });
                self.btype = 0;
                self.current_el = mode;
                self.sp_sel = !matches!(state.mode, 0x10 | 0x1f);
            }
        } else {
            self.aarch32 = None;
            self.current_el = state.el;
            self.sp_sel = state.sp_sel;
        }
        self.daif = ((state.d as u8) << 3)
            | ((state.a as u8) << 2)
            | ((state.i as u8) << 1)
            | (state.f as u8);
        self.update_mmu_config();
        self.execution.native_fault = None;
        self.clear_jit_cache();
    }

    fn is_privileged(&self) -> bool {
        self.current_el > 0
    }

    fn is_secure(&self) -> bool {
        // Check SCR_EL3.NS bit
        (self.sysregs.scr_el3 & 1) == 0
    }

    fn current_el(&self) -> u8 {
        self.current_el
    }

    fn read_memory(&self, addr: u64, size: usize) -> Result<Vec<u8>, ArmError> {
        let mut data = vec![0u8; size];
        for i in 0..size {
            data[i] = self.mem_read_u8(addr.wrapping_add(i as u64))?;
        }
        Ok(data)
    }

    fn write_memory(&mut self, addr: u64, data: &[u8]) -> Result<(), ArmError> {
        for (i, &byte) in data.iter().enumerate() {
            self.mem_write_u8(addr.wrapping_add(i as u64), byte)?;
        }
        Ok(())
    }

    fn arch_version(&self) -> ArmVersion {
        self.config.version
    }

    fn profile(&self) -> ArmProfile {
        ArmProfile::A
    }

    fn features(&self) -> ArmFeatures {
        self.config.features
    }

    fn pending_exceptions(&self) -> Vec<ArmException> {
        self.pending_exceptions.clone()
    }

    fn inject_exception(&mut self, exception: ArmException) -> Result<(), ArmError> {
        self.pending_exceptions.push(exception);
        Ok(())
    }

    fn set_breakpoint(&mut self, addr: u64) -> Result<(), ArmError> {
        self.breakpoints.insert(addr);
        Ok(())
    }

    fn clear_breakpoint(&mut self, addr: u64) -> Result<(), ArmError> {
        self.breakpoints.remove(&addr);
        Ok(())
    }

    fn set_watchpoint(
        &mut self,
        addr: u64,
        size: usize,
        kind: WatchpointKind,
    ) -> Result<(), ArmError> {
        // Check if watchpoint already exists
        if !self
            .watchpoints
            .iter()
            .any(|(a, s, k)| *a == addr && *s == size && *k == kind)
        {
            self.watchpoints.push((addr, size, kind));
        }
        Ok(())
    }

    fn clear_watchpoint(&mut self, addr: u64) -> Result<(), ArmError> {
        self.watchpoints.retain(|(a, _, _)| *a != addr);
        Ok(())
    }

    fn instruction_count(&self) -> u64 {
        self.insn_count
    }

    fn cycle_count(&self) -> Option<u64> {
        Some(self.cycle_count)
    }

    fn has_fpu(&self) -> bool {
        true // AArch64 always has FP
    }

    fn get_simd_reg(&self, reg: u8) -> Option<(u64, u64)> {
        if reg < 32 {
            let val = self.v[reg as usize];
            Some((val as u64, (val >> 64) as u64))
        } else {
            None
        }
    }

    fn set_simd_reg(&mut self, reg: u8, low: u64, high: u64) -> Result<(), ArmError> {
        if reg < 32 {
            self.v[reg as usize] = (high as u128) << 64 | (low as u128);
            Ok(())
        } else {
            Err(ArmError::InvalidRegister(reg))
        }
    }

    fn get_fpcr(&self) -> Option<u32> {
        Some(self.fpcr_value())
    }

    fn set_fpcr(&mut self, value: u32) -> Result<(), ArmError> {
        self.set_fpcr_value(value);
        Ok(())
    }

    fn get_fpsr(&self) -> Option<u32> {
        Some(mask_fpsr(self.fpsr))
    }

    fn set_fpsr(&mut self, value: u32) -> Result<(), ArmError> {
        self.fpsr = mask_fpsr(value);
        Ok(())
    }
}
