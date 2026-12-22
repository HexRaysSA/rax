//! Compiled regions, their cache key and the per-CPU native tier state.

use super::compile::MultiBlockRegion;
use super::entry::{ArrivalCounters, IneligibleHead, NextEntry};
use super::invalidate::StaleCode;
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
use super::slice::SliceCache;
use super::stats::Aarch64JitStats;
use super::tlb::{A64FastTlb, MissedPages};
use rax_model_arm::common::cpu::{ArmError, CpuExit};
use rax_model_arm::common::features::ArmFeatures;
use rax_smir::hash::{FastHashMap, FastHashSet};

/// Back-edge hits to a loop head before it is promoted (compiled).
pub(in crate::aarch64) const A64_JIT_HOT_THRESHOLD: u32 = 64;

/// A compiled native AArch64 region: W^X executable code + its entry offset.
pub(crate) struct JitRegion {
    pub(super) exec: rax_smir::runtime::executable_memory::ExecutableMemory,
    pub(super) entry_offset: usize,
    /// The region touches V (SIMD/FP) registers, so it must run through the FP
    /// trampoline that additionally marshals V0-V31 + FPCR/FPSR. Integer-only
    /// regions use the cheaper GPR-only trampoline.
    pub(in crate::aarch64) uses_fp: bool,
    /// Architectural access requirements, captured before dead-result removal.
    pub(in crate::aarch64) fp_access: rax_model_arm::common::fp_access::FpAccessRequirements,
    /// Original guest FP feature dependencies, independent of dead results.
    pub(in crate::aarch64) fp_features: ArmFeatures,
    /// Memory regions require interpreter SP checks when SA/SA0 is enabled.
    pub(in crate::aarch64) uses_memory: bool,
    /// Virtual/physical 4 KiB source-frame bindings for the lift window.
    pub(super) source_pages: Vec<(u64, u64)>,
    /// One checked PAuth instruction, with a dispatcher exit after retirement.
    pub(super) pauth_instruction: Option<u32>,
    /// One original instruction; every outgoing edge returns to the dispatcher.
    pub(super) bounded_instruction: Option<u32>,
}

/// Native translation/control state and selected FP/SIMD capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct JitModeTag {
    pub(super) translation_and_controls: u64,
    pub(super) features: u64,
    pub(super) bounded: bool,
    pub(super) memory_enabled: bool,
}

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
pub(crate) struct Aarch64JitState {
    /// Compiled single-instruction bounded regions keyed by `(pc, mode)`.
    pub(in crate::aarch64) cache: FastHashMap<(u64, JitModeTag), Option<std::sync::Arc<JitRegion>>>,
    /// Per-head hit counter for bounded single-instruction promotion.
    pub(in crate::aarch64) hot: FastHashMap<u64, u32>,
    /// Compiled multi-block CFG regions keyed by `(entry_pc, mode)`.
    pub(in crate::aarch64) multi_cache:
        FastHashMap<(u64, JitModeTag), std::sync::Arc<MultiBlockRegion>>,
    /// How often possible multi-block region heads were reached.
    pub(in crate::aarch64) arrivals: ArrivalCounters,
    /// Heads without a region, because their first instruction is interpreted.
    pub(in crate::aarch64) ineligible: FastHashMap<(u64, JitModeTag), IneligibleHead>,
    /// Where the next system step looks for native code.
    pub(in crate::aarch64) next_entry: NextEntry,
    /// Cross-TTBR/ASID translation reuse cache keyed by `(entry_pc, policy_bits)`.
    pub(in crate::aarch64) translations: FastHashMap<(u64, u64), std::sync::Arc<MultiBlockRegion>>,
    /// Sum of `MultiBlockRegion::bytes` over `translations`.
    pub(in crate::aarch64) translation_bytes: usize,
    /// Generation of the mappings in the lower and in the upper half of the
    /// address space, for O(1) cached region validation.
    pub(in crate::aarch64) mapping_generations: [u64; 2],
    /// Pages to add to the fast TLB after the current instruction.
    pub(in crate::aarch64) missed_pages: MissedPages,
    /// Reusable pooled `Aarch64GuestRegs` frame with helper pointers initialized once.
    pub(in crate::aarch64) guest_regs_pool: Option<Box<rax_smir::abi::aarch64::Aarch64GuestRegs>>,
    /// Physical 4 KiB page bases that cached regions were read from.
    pub(in crate::aarch64) code_pages: FastHashSet<u64>,
    /// Code that a write or cache maintenance made stale; discarded at safe
    /// boundaries.
    pub(in crate::aarch64) stale_code: StaleCode,
    /// Synchronous bounded entry owns helper faults instead of replaying MMIO.
    pub(in crate::aarch64) bounded_active: bool,
    /// True while inside a multi-block native burst (`jit_run_fast_chain`).
    pub(in crate::aarch64) multi_block_active: bool,
    /// True when the active multi-block burst is executing EL0 user mode.
    pub(in crate::aarch64) multi_block_user_mode: bool,
    /// Non-`Continue` exit or error produced by an inline `A64FallbackBlock`.
    pub(in crate::aarch64) fallback_exit: Option<Result<CpuExit, ArmError>>,
    /// Store undo log active only under `RAX_JIT_VERIFY=1`.
    pub(in crate::aarch64) verify_mem_undo: Option<Vec<(u64, u8, [u8; 16])>>,
    /// Set when a fallback instruction executed under `RAX_JIT_VERIFY=1` (whose
    /// direct interpreter memory writes bypass `verify_mem_undo`).
    pub(in crate::aarch64) verify_fallback_dirty: bool,
    /// Derived diagnostic counter; compiled caches and entry counts are not state.
    pub(in crate::aarch64) bounded_runs: u64,
    /// Counters attached by `RAX_JIT_STATS`; not reset with the caches.
    pub(in crate::aarch64) stats: Option<Box<Aarch64JitStats>>,
    /// Direct-mapped 1024-entry read/write fast TLB for inline JIT plain-RAM hits.
    pub(in crate::aarch64) fast_tlb: A64FastTlb,
    /// True during `step_system_accelerated`, whose interpreted instructions
    /// also use `fast_tlb`.
    pub(in crate::aarch64) interpreter_uses_tlb: bool,
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
    pub(in crate::aarch64) slices: SliceCache,
}

impl Default for Aarch64JitState {
    fn default() -> Self {
        Self {
            cache: Default::default(),
            hot: Default::default(),
            multi_cache: Default::default(),
            arrivals: Default::default(),
            ineligible: Default::default(),
            next_entry: Default::default(),
            translations: Default::default(),
            translation_bytes: 0,
            mapping_generations: [1; 2],
            missed_pages: Default::default(),
            guest_regs_pool: None,
            code_pages: Default::default(),
            stale_code: Default::default(),
            bounded_active: false,
            multi_block_active: false,
            multi_block_user_mode: false,
            fallback_exit: None,
            verify_mem_undo: None,
            verify_fallback_dirty: false,
            bounded_runs: 0,
            stats: Aarch64JitStats::from_environment(),
            fast_tlb: Default::default(),
            interpreter_uses_tlb: false,
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
            slices: Default::default(),
        }
    }
}
