//! Compiled regions, their cache key and the per-CPU native tier state.

use super::address_spaces::AddressSpaces;
use super::callout::BurstClock;
use super::compat::{CompatCode, CompatNotes};
use super::compile::MultiBlockRegion;
use super::entry::{ArrivalCounters, IneligibleHead, NextEntry};
use super::exclusive::MONITOR_IN_MEMORY;
use super::executed::ExecutedCode;
use super::invalidate::StaleCode;
use super::levels::LevelChanges;
use super::link::{LINKED_LEVELS, RegionLinks};
use super::pauth_results::PauthResults;
use super::peers::CacheUse;
use super::scattered::{PageChanges, no_page_changes};
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
use super::slice::SliceCache;
use super::stats::Aarch64JitStats;
use super::tlb::{A64FastTlb, MissedPages};
use super::translations::Translations;
use rax_model_arm::common::cpu::{ArmError, CpuExit};
use rax_model_arm::common::features::ArmFeatures;
use rax_model_arm::common::fp_access::FpAccessRequirements;
use rax_smir::abi::aarch64::exclusive_monitor::A64ExclusiveMonitor;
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
    pub(in crate::aarch64) fp_access: FpAccessRequirements,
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
    /// On an x86-64 host, the FPCR that the code computes with. Other hosts
    /// load it when they enter the code.
    pub(super) fpcr: u32,
    pub(super) bounded: bool,
    pub(super) memory_enabled: bool,
    /// Whether scalable vectors have 256 bits.
    pub(super) wide_vectors: bool,
    /// PSTATE.SM, in which some of the vector instructions are illegal.
    pub(super) streaming: bool,
}

/// [`JitModeTag`] without the address space: the features, FPCR and the other
/// controls.
pub(crate) type PolicyBits = (u64, u32, u32);

impl JitModeTag {
    /// The classes of accesses in `translation_and_controls` that take an exception.
    pub(super) const DATA_FAULTS: u64 = 1 << 6;
    pub(super) const SYSTEM_FAULTS: u64 = 1 << 7;
    pub(super) const SVE_FAULTS: u64 = 1 << 8;
    /// Only a CPU with SME has this bit.
    pub(super) const SME_FAULTS: u64 = 1 << 11;
    /// PSTATE.SP in `translation_and_controls`.
    pub(super) const OWN_STACK: u64 = 1 << 9;

    /// Whether an exception level above EL0 uses its own stack pointer.
    pub(super) fn has_own_stack(&self) -> bool {
        self.translation_and_controls & Self::OWN_STACK != 0
    }

    /// Whether the mode permits the accesses of `uses` to the state for floating point
    /// and vectors, like [`FpAccessRequirements::permitted`].
    pub(super) fn permits(&self, uses: FpAccessRequirements) -> bool {
        let faults = u64::from(uses.data) * Self::DATA_FAULTS
            | u64::from(uses.system) * Self::SYSTEM_FAULTS
            | u64::from(uses.sve) * Self::SVE_FAULTS
            | u64::from(uses.sme) * Self::SME_FAULTS;
        self.translation_and_controls & faults == 0
    }

    /// Policy-only key independent of the TTBR0 base frame, enabling
    /// cross-TTBR/ASID translation reuse when source bytes match verbatim.
    #[inline]
    pub(crate) fn policy_bits(&self) -> PolicyBits {
        let controls = (self.translation_and_controls & 0xfff) as u32
            | (u32::from(self.wide_vectors) << 12)
            | (u32::from(self.streaming) << 13)
            | (u32::from(self.memory_enabled) << 14);
        (self.features, self.fpcr, controls)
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
    /// The regions of `multi_cache` that native code can branch to.
    pub(in crate::aarch64) links: RegionLinks,
    /// How often possible multi-block region heads were reached.
    pub(in crate::aarch64) arrivals: ArrivalCounters,
    /// The code that a region may contain.
    pub(in crate::aarch64) executed: ExecutedCode,
    /// Heads without a region, because their first instruction is interpreted.
    pub(in crate::aarch64) ineligible: FastHashMap<(u64, JitModeTag), IneligibleHead>,
    /// Where the next system step looks for native code.
    pub(in crate::aarch64) next_entry: NextEntry,
    /// Native code for other address spaces and CPUs.
    pub(in crate::aarch64) translations: std::sync::Arc<Translations>,
    /// What the TLBs, `links` and `multi_cache` rely on in the current address
    /// space and in those that were set aside.
    pub(in crate::aarch64) spaces: AddressSpaces,
    /// Pages to add to the fast TLB after the current instruction.
    pub(in crate::aarch64) missed_pages: MissedPages,
    /// The accesses that native code has reported for their changes of the page.
    pub(in crate::aarch64) page_changes: PageChanges,
    /// Reusable pooled `Aarch64GuestRegs` frame with helper pointers initialized once.
    pub(in crate::aarch64) guest_regs_pool: Option<Box<rax_smir::abi::aarch64::Aarch64GuestRegs>>,
    /// Physical 4 KiB page bases that cached regions were read from.
    pub(in crate::aarch64) code_pages: FastHashSet<u64>,
    /// Code that a write or cache maintenance made stale; discarded at safe
    /// boundaries.
    pub(in crate::aarch64) stale_code: StaleCode,
    /// Synchronous bounded entry owns helper faults instead of replaying MMIO.
    pub(in crate::aarch64) bounded_active: bool,
    /// Whether the instruction that a bounded entry executes is a load or store
    /// with acquire or release semantics.
    pub(in crate::aarch64) bounded_ordered: bool,
    /// True while inside a multi-block native burst (`jit_run_fast_chain`).
    pub(in crate::aarch64) multi_block_active: bool,
    /// True when the active multi-block burst is executing EL0 user mode.
    pub(in crate::aarch64) multi_block_user_mode: bool,
    /// Whether the register file of the active burst holds the vector registers,
    /// FPCR and FPSR. Regions that use them always have them.
    pub(in crate::aarch64) native_fp: bool,
    /// Non-`Continue` exit or error produced by an inline `A64FallbackBlock`.
    pub(in crate::aarch64) fallback_exit: Option<Result<CpuExit, ArmError>>,
    /// Address of the instruction behind `fallback_exit`, or of the one that an
    /// accelerated step has interpreted.
    pub(in crate::aarch64) exit_pc: u64,
    /// Whether somebody stores to code without telling the CPU, so that a new
    /// generation of the mappings has to compare the code itself.
    pub(in crate::aarch64) has_unreported_stores: bool,
    /// Timer progress of the active burst. `None` if the caller keeps the time.
    pub(in crate::aarch64) burst_clock: Option<BurstClock>,
    /// The bits of PSTATE.DAIF that may mask an interrupt which was pending when
    /// native code was entered or last called the CPU. Native code reads them.
    pub(in crate::aarch64) pending_interrupts: u8,
    /// Interpreted instructions since the last sample of the system counter.
    pub(in crate::aarch64) clock_age: u8,
    /// Store undo log active only under `RAX_JIT_VERIFY=1`.
    pub(in crate::aarch64) verify_mem_undo: Option<Vec<(u64, u8, [u8; 16])>>,
    /// Set when a fallback instruction executed under `RAX_JIT_VERIFY=1` (whose
    /// direct interpreter memory writes bypass `verify_mem_undo`).
    pub(in crate::aarch64) verify_fallback_dirty: bool,
    /// Set under `RAX_JIT_VERIFY=1` until the run executes a load-exclusive. A
    /// store-exclusive then belongs to one before the run, and the interpreter
    /// cannot repeat it.
    pub(in crate::aarch64) verify_earlier_reservation: bool,
    /// Derived diagnostic counter; compiled caches and entry counts are not state.
    pub(in crate::aarch64) bounded_runs: u64,
    /// Counters attached by `RAX_JIT_STATS`; not reset with the caches.
    pub(in crate::aarch64) stats: Option<Box<Aarch64JitStats>>,
    /// Direct-mapped 1024-entry read/write fast TLB for inline JIT plain-RAM hits.
    pub(in crate::aarch64) fast_tlb: A64FastTlb,
    /// True during `step_system_accelerated`, whose interpreted instructions
    /// also use `fast_tlb`.
    pub(in crate::aarch64) interpreter_uses_tlb: bool,
    /// Whether this CPU uses its caches, which its peers wait for.
    pub(in crate::aarch64) cache_use: std::sync::Arc<CacheUse>,
    /// Whether the peers may still use what a `TLBI` or `IC` of this CPU has
    /// invalidated. The next `DSB` waits for them.
    pub(in crate::aarch64) broadcasts_pending: bool,
    /// Results of pointer authentication, if the CPU implements it. They do not
    /// depend on memory or compiled code.
    pub(in crate::aarch64) pauth_results: Option<Box<PauthResults>>,
    /// The record of the exclusive monitor that native code uses.
    pub(in crate::aarch64) monitor: A64ExclusiveMonitor,
    /// Whether that is the monitor of the host, because the CPU has peers.
    pub(in crate::aarch64) uses_host_monitor: bool,
    /// Stores of native code that called the CPU although their page had been missed
    /// before, since the last page that was admitted again.
    pub(in crate::aarch64) repeated_misses: u32,
    /// Whether the CPU takes the exceptions of its instructions itself. If not,
    /// an embedder handles `SVC`.
    pub(in crate::aarch64) takes_exceptions: bool,
    /// What native code needs to change the exception level.
    pub(in crate::aarch64) levels: LevelChanges,
    /// `Aarch64GuestRegs::jump_table_ptr` outside of streaming mode and in it, for the
    /// current level and those in `levels`, see [`super::link::linked_level`]. Only a
    /// CPU with SME has them.
    pub(in crate::aarch64) mode_links: [[u64; LINKED_LEVELS]; 2],
    /// Native code for AArch32 state. `None` before its first use and while it
    /// executes.
    pub(in crate::aarch64) compat: Option<Box<CompatCode>>,
    /// What that code has to learn when it executes next.
    pub(in crate::aarch64) compat_notes: CompatNotes,
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
    pub(in crate::aarch64) slices: SliceCache,
}

impl Default for Aarch64JitState {
    fn default() -> Self {
        Self {
            cache: Default::default(),
            hot: Default::default(),
            multi_cache: Default::default(),
            links: Default::default(),
            arrivals: Default::default(),
            executed: Default::default(),
            ineligible: Default::default(),
            next_entry: Default::default(),
            translations: Default::default(),
            spaces: Default::default(),
            missed_pages: Default::default(),
            page_changes: no_page_changes(),
            guest_regs_pool: None,
            code_pages: Default::default(),
            stale_code: Default::default(),
            bounded_active: false,
            bounded_ordered: false,
            multi_block_active: false,
            multi_block_user_mode: false,
            native_fp: false,
            fallback_exit: None,
            exit_pc: 0,
            has_unreported_stores: false,
            burst_clock: None,
            pending_interrupts: 0,
            clock_age: 0,
            verify_mem_undo: None,
            verify_fallback_dirty: false,
            verify_earlier_reservation: false,
            bounded_runs: 0,
            stats: Aarch64JitStats::from_environment(),
            fast_tlb: Default::default(),
            interpreter_uses_tlb: false,
            cache_use: Default::default(),
            broadcasts_pending: false,
            pauth_results: None,
            monitor: MONITOR_IN_MEMORY,
            uses_host_monitor: false,
            repeated_misses: 0,
            takes_exceptions: false,
            levels: Default::default(),
            mode_links: Default::default(),
            compat: None,
            compat_notes: Default::default(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
            slices: Default::default(),
        }
    }
}
