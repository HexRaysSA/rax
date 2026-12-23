//! Choice of the guest code that runs natively.
//!
//! Sampling counts branch targets and promotes hot heads. Heads that cannot run
//! natively are memoized with their exact code bytes, so the same futile lift is
//! not repeated. A lifted candidate must then pass the structural and host
//! feature gates here before it is lowered.

use super::JitRegion;
use super::compile::JIT_LIFT_WINDOW;
use super::diagnostics::jit_bail_log;
use super::frontier::RegionCfg;
#[cfg(target_arch = "x86_64")]
use super::{
    fallback::{is_x86_mode32_long_mode_only_system_op, plan_x86_fallback_blocks},
    frontier::FrontierPolicy,
    state::jit_mxcsr_masks_all_exceptions,
};
use crate::cpu::X86_64Vcpu;
use crate::decode::MAX_INSN_LEN;
#[cfg(target_arch = "x86_64")]
use rax_smir::ir::X86InstructionBytes;
#[cfg(target_arch = "x86_64")]
use rax_smir::ir::ops::{OpKind, X86OpHint};
use rax_smir::ir::types::BlockId;
use rax_smir::ir::{SmirFunction, Terminator};
#[cfg(target_arch = "aarch64")]
use rax_smir::runtime::admission::is_x86_aarch64_native_clobber_safe_with_options;
#[cfg(target_arch = "x86_64")]
use rax_smir_x86_64::admission::{
    X86VectorStateMode, analyze_native_clobbers, classify_rejection, uses_x86_native_mmx_excluding,
    x86_native_mmx_features_supported_excluding, x86_native_mmx_pairs_valid_excluding,
    x86_native_scalar_features_supported_with_sw_excluding, x86_native_unmasked_mxcsr_supported,
    x86_native_vector_mask_independent_excluding,
    x86_native_vector_mode_features_supported_excluding, x86_native_vector_state_mode_excluding,
};
#[cfg(target_arch = "x86_64")]
use rax_smir_x86_64::lower::{X86BlockAnalyses, X86FallbackBlock};
#[cfg(target_arch = "x86_64")]
use std::borrow::Cow;
use std::collections::HashMap;

/// Backward-branch hits at a loop head before the JIT promotes (compiles) it.
/// Low enough to catch real hot loops quickly, high enough to skip loops that
/// run only a handful of times (where lift+lower would not pay off).
pub(in crate::cpu) const JIT_HOT_THRESHOLD: u32 = 64;

/// Non-sequential forward jump/call target hits before promoting straight-line
/// or DAG functions without an explicit backward loop edge.
const JIT_FORWARD_HOT_THRESHOLD: u32 = 128;

/// Soft cap on pending hotness counters so long-running guests with many cold
/// forward targets cannot grow `jit_hot` without bound.
const JIT_HOT_CAP: usize = 16_384;

const JIT_INELIGIBLE_CAP: usize = 2048;

/// Memory-touching hot regions are enabled by default: register Load/Store lower
/// to MMU helper calls (`rax_jit_mem_load`/`rax_jit_mem_store`) with per-op
/// fault-bail to the interpreter. `RAX_JIT_NO_MEM=1` restores register-only JIT.
#[cfg(target_arch = "x86_64")]
pub(super) fn jit_default_enabled(disable_present: bool) -> bool {
    !disable_present
}

#[cfg(target_arch = "x86_64")]
pub(in crate::cpu) fn jit_mem_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| jit_default_enabled(std::env::var_os("RAX_JIT_NO_MEM").is_some()))
}

/// Host requirements of a candidate whose executed blocks can all run natively.
#[cfg(target_arch = "x86_64")]
pub(super) struct NativeAdmission {
    pub(super) uses_vector: bool,
    pub(super) vector_mode: X86VectorStateMode,
    pub(super) vsib_instructions: Vec<(u64, X86InstructionBytes)>,
    pub(super) block_analyses: X86BlockAnalyses,
}

/// Graph accepted for lowering together with the facts the lowerer needs.
#[cfg(target_arch = "x86_64")]
pub(super) struct AdmittedRegion<'a> {
    pub(super) func: Cow<'a, SmirFunction>,
    pub(super) cfg: RegionCfg,
    /// Blocks that run one instruction through the interpreter.
    pub(super) fallback_blocks: HashMap<BlockId, X86FallbackBlock>,
    /// `cfg.exits` and the fallback blocks: everything that is not native code.
    pub(super) effective_exits: HashMap<BlockId, u64>,
    pub(super) native: NativeAdmission,
}

/// Whether the candidate starts with native work and has a defined way back to
/// the interpreter.
pub(super) fn has_native_entry(
    func: &SmirFunction,
    cfg: &RegionCfg,
    entry: u64,
    lift_through_calls: bool,
) -> bool {
    let cm = lift_through_calls;
    #[cfg(target_arch = "x86_64")]
    if !cfg.metadata_complete {
        // The lowerer also rejects missing/ambiguous CALL
        // provenance. Fail this mode before producing unverifiable
        // runtime metadata and retry the call-as-frontier mode.
        return false;
    }
    if cfg.exits.is_empty() && cfg.edge_exits.is_empty() && !cfg.has_native_terminal {
        if jit_bail_log() {
            eprintln!("[JIT-BAIL] no-frontier @ {entry:#x} (call={cm})");
        }
        return false;
    }
    // Entry block is itself a frontier ⇒ no native work.
    if cfg.exits.contains_key(&func.entry) {
        if jit_bail_log() {
            // Diagnostic: WHY is the entry a frontier? Print the entry
            // terminator's shape (and, for a Call, why it stayed a
            // frontier) so we can see what lift-through-calls must crack.
            let why = func
                .blocks
                .iter()
                .find(|b| b.id == func.entry)
                .map(|b| match &b.terminator {
                    Terminator::Trap { .. } => "Trap".to_string(),
                    Terminator::Return { .. } => "Return".to_string(),
                    Terminator::TailCall { .. } => "TailCall".to_string(),
                    Terminator::IndirectBranch { .. } => "IndirectBranch".to_string(),
                    Terminator::IndirectBranchMem { .. } => "IndirectBranchMem".to_string(),
                    Terminator::Switch { .. } => "Switch".to_string(),
                    Terminator::Call {
                        target,
                        continuation,
                        ..
                    } => {
                        let tk = target.kind_name();
                        format!(
                            "Call/{tk}(lifted-cont={})",
                            cfg.lifted.contains(continuation)
                        )
                    }
                    _ => "other".to_string(),
                })
                .unwrap_or_else(|| "?".to_string());
            eprintln!("[JIT-BAIL] entry-frontier:{why} @ {entry:#x} (call={cm})");
        }
        return false;
    }
    true
}

impl X86_64Vcpu {
    /// Loop-head and non-sequential target hotness sampling: called after an
    /// interpreted instruction. Backward branches promote after
    /// `JIT_HOT_THRESHOLD` hits; non-sequential forward jump/call targets
    /// (`head > rip_before + MAX_INSN_LEN`) promote after
    /// `JIT_FORWARD_HOT_THRESHOLD` hits. Runs the newly promoted region
    /// immediately (with single-iteration backedge budget on promotion).
    pub(in crate::cpu) fn jit_sample_backedge(&mut self, rip_before: u64) {
        self.jit_sample_backedge_inner(rip_before, true, true);
    }

    /// Hotness sampling for nested callouts (`rax_jit_call`): compiles and
    /// caches hot targets without immediately executing them, keeping
    /// `lift-through-calls` enabled for nested callees.
    pub(in crate::cpu) fn jit_sample_backedge_compile_only(&mut self, rip_before: u64) {
        self.jit_sample_backedge_inner(rip_before, false, true);
    }

    /// Hotness sampling for strictly bounded retirement loops
    /// (`run_retirement_budget`): compiles call-free regions (`allow_call = false`)
    /// so every promoted region has an exact `max_slice_insns` bound and can
    /// actually execute inside `run_retirement_budget`.
    pub(in crate::cpu) fn jit_sample_backedge_bounded(&mut self, rip_before: u64) {
        self.jit_sample_backedge_inner(rip_before, false, false);
    }

    /// Hotness sampling for an uncached target reached upon exiting a native
    /// region (e.g., via native `RET` or indirect `JMP r/m`), allowing hot
    /// downstream targets to promote and chain natively.
    pub(in crate::cpu) fn jit_sample_native_exit_target(&mut self) {
        self.jit_sample_target_with_threshold(JIT_FORWARD_HOT_THRESHOLD, false, true);
    }

    /// Bounded variant of `jit_sample_native_exit_target` for
    /// `run_retirement_budget` (`allow_call = false`).
    pub(in crate::cpu) fn jit_sample_native_exit_target_bounded(&mut self) {
        self.jit_sample_target_with_threshold(JIT_FORWARD_HOT_THRESHOLD, false, false);
    }

    fn jit_sample_backedge_inner(
        &mut self,
        rip_before: u64,
        run_immediately: bool,
        allow_call: bool,
    ) {
        let head = self.regs.rip;
        let threshold = if head < rip_before {
            JIT_HOT_THRESHOLD
        } else if head > rip_before.saturating_add(MAX_INSN_LEN as u64) {
            JIT_FORWARD_HOT_THRESHOLD
        } else {
            return; // sequential fallthrough or trivial short forward step
        };
        self.jit_sample_target_with_threshold(threshold, run_immediately, allow_call);
    }

    fn jit_sample_target_with_threshold(
        &mut self,
        threshold: u32,
        run_immediately: bool,
        allow_call: bool,
    ) {
        // Defer when interrupts are inhibited, the debugger is active, or the
        // current CPU mode (16-bit real/protected/VM86 or non-flat segments) is
        // outside the JIT's Mode64/Mode32 envelope.
        if self.interrupt_inhibit
            || self.jit_disabled_for_debugger()
            || self.jit_execution_mode().is_none()
        {
            return;
        }

        // Diagnostic kill-switch: RAX_NO_JIT disables hot-region promotion so the
        // interpreter handles everything (isolates JIT-codegen bugs from the
        // sampling/SMC infrastructure). Cached once — branches are hot.
        {
            use std::sync::OnceLock;
            static OFF: OnceLock<bool> = OnceLock::new();
            if *OFF.get_or_init(|| std::env::var_os("RAX_NO_JIT").is_some()) {
                return;
            }
        }
        let head = self.regs.rip;
        let key = self.jit_cache_key(head);
        let hot_key = if self.sregs.cs.l {
            head
        } else {
            self.segment_linear(self.sregs.cs.base, head)
        };
        if self.jit_cache.contains_key(&key) {
            return; // already promoted (runnable) this session
        }
        // Known-ineligible memo (survives SMC). Skip the futile re-lift unless the
        // head's actual code bytes changed — a self-modifying-code write to a
        // page that merely shares a frame with this head must not re-promote it.
        let memo_on = {
            use std::sync::OnceLock;
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| std::env::var_os("RAX_JIT_NOMEMO").is_none())
        };
        if memo_on && self.jit_ineligible_unchanged(key) {
            return;
        }
        if self.jit_hot.len() >= JIT_HOT_CAP && !self.jit_hot.contains_key(&hot_key) {
            self.jit_hot.clear();
        }
        let hot = {
            let c = self.jit_hot.entry(hot_key).or_insert(0);
            *c = c.saturating_add(1);
            *c
        };
        #[cfg(target_arch = "x86_64")]
        let reused = if hot == 1 || hot >= threshold {
            self.jit_match_translation(key, allow_call)
        } else {
            None
        };
        #[cfg(target_arch = "aarch64")]
        let reused: Option<std::sync::Arc<JitRegion>> = None;
        if hot < threshold && reused.is_none() {
            return;
        }
        self.jit_hot.remove(&hot_key);
        #[cfg(target_arch = "x86_64")]
        let region = reused.or_else(|| self.jit_compile_hot_translation(key, allow_call));
        #[cfg(target_arch = "aarch64")]
        let region = self
            .jit_compile_region_with_options(true, allow_call, None)
            .ok()
            .flatten()
            .map(std::sync::Arc::new);
        if std::env::var_os("RAX_JIT_LOG").is_some() {
            eprintln!(
                "[JIT] promote @ {head:#x} -> {}",
                if region.is_some() {
                    "compiled"
                } else {
                    "ineligible"
                }
            );
        }
        match &region {
            Some(r) => {
                let r = r.clone();
                self.jit_cache.insert(key, region);
                if run_immediately && self.jit_source_pages_accessible(&r) {
                    self.jit_run_region(&r);
                }
            }
            None => {
                if memo_on {
                    // Soft-cap the table so a long-running guest cannot grow it
                    // without bound (cleared wholesale; snapshots rebuild on
                    // demand). `RAX_JIT_NOMEMO` bypasses both lookup and storage.
                    if self.jit_ineligible.len() >= JIT_INELIGIBLE_CAP {
                        self.jit_ineligible.clear();
                        self.jit_ineligible_dirty.clear();
                    }
                    let snapshot = self.jit_code_snapshot(hot_key);
                    self.jit_ineligible.insert(key, snapshot);
                    self.jit_ineligible_dirty.remove(&key);
                }
            }
        }
    }

    /// Return whether an existing ineligible memo still applies. A clean key has
    /// observed no overlapping code-page write and returns without touching the
    /// MMU. A dirty key compares the exact lift-window snapshot once, eliminating
    /// both the former 16-byte blind suffix and hash-collision false matches.
    pub(in crate::cpu) fn jit_ineligible_unchanged(&mut self, key: (u64, u64)) -> bool {
        if !self.jit_ineligible.contains_key(&key) {
            self.jit_ineligible_dirty.remove(&key);
            return false;
        }
        if !self.jit_ineligible_dirty.remove(&key) {
            return true;
        }

        let linear_entry = if (key.1 & 1) == 0 {
            ((key.0 >> 32).wrapping_add(key.0 & 0xFFFF_FFFF)) & 0xFFFF_FFFF
        } else {
            key.0
        };
        let current = self.jit_code_snapshot(linear_entry);
        if self
            .jit_ineligible
            .get(&key)
            .is_some_and(|saved| saved == &current)
        {
            return true;
        }

        self.jit_ineligible.remove(&key);
        false
    }

    /// Snapshot the exact largest readable prefix used for JIT lifting. An empty
    /// vector is the stable representation of an unreadable entry address.
    pub(in crate::cpu) fn jit_code_snapshot(&mut self, head: u64) -> Vec<u8> {
        self.jit_read_lift_window(head, JIT_LIFT_WINDOW)
            .unwrap_or_default()
    }

    /// Fail-safe gate over the EXECUTED (non-exit) blocks. When the host cannot
    /// run a candidate as a whole, plan interpreter fallback for the rejected
    /// instructions and evaluate the remaining native blocks again. `original`
    /// is the unoptimized graph when `func` is an optimized copy of it.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn jit_admit_region<'a>(
        &self,
        func: Cow<'a, SmirFunction>,
        original: Option<&'a SmirFunction>,
        cfg: RegionCfg,
        policy: FrontierPolicy,
        entry: u64,
    ) -> Option<AdmittedRegion<'a>> {
        let allow_mem = self.jit_mem;
        let cm = policy.lift_through_calls;
        let reason = match self.jit_evaluate_native(&func, &cfg.exits, allow_mem) {
            Ok(native) => {
                return Some(AdmittedRegion {
                    func,
                    fallback_blocks: HashMap::new(),
                    effective_exits: cfg.exits.clone(),
                    cfg,
                    native,
                });
            }
            Err(reason) => reason,
        };
        let retirement_graph = original.unwrap_or(&func);
        // Plan per-instruction fallback on the unoptimized
        // `retirement_graph` so O2 copy-propagation, DCE, and
        // dead-flag elimination can never stale architectural
        // registers or flags before `rax_jit_exec_fallback_insn`
        // executes the raw guest instruction bytes.
        let original_cfg = original
            .filter(|_| allow_mem && !self.jit_strict_host)
            .map(|graph| self.jit_region_cfg(graph, policy));
        let fb_cfg = original_cfg.as_ref().unwrap_or(&cfg);
        let fallback_candidate = if allow_mem && !self.jit_strict_host {
            if fb_cfg.metadata_complete
                && (!fb_cfg.exits.is_empty()
                    || !fb_cfg.edge_exits.is_empty()
                    || fb_cfg.has_native_terminal)
                && !fb_cfg.exits.contains_key(&retirement_graph.entry)
            {
                plan_x86_fallback_blocks(
                    retirement_graph,
                    &fb_cfg.exits,
                    allow_mem,
                    self.sregs.cs.l,
                    jit_mxcsr_masks_all_exceptions(self.mxcsr),
                    (self.avx10_media, self.avx10_vminmax, self.avx10_sat_convert),
                )
            } else {
                None
            }
        } else {
            None
        };
        let Some(planned) = fallback_candidate else {
            if jit_bail_log() {
                if reason == "clobber-gate" {
                    eprintln!(
                        "[JIT-BAIL] gate:{} @ {:#x} (call={cm})",
                        classify_rejection(&func, &cfg.exits, allow_mem),
                        entry
                    );
                } else {
                    eprintln!("[JIT-BAIL] {reason} @ {entry:#x} (call={cm})");
                }
            }
            return None;
        };
        let mut effective_exits = fb_cfg.exits.clone();
        for (&block_id, desc) in &planned {
            effective_exits.insert(block_id, desc.guest_pc);
        }
        match self.jit_evaluate_native(retirement_graph, &effective_exits, allow_mem) {
            Ok(native) => Some(AdmittedRegion {
                func: original.map_or(func, Cow::Borrowed),
                cfg: original_cfg.unwrap_or(cfg),
                fallback_blocks: planned,
                effective_exits,
                native,
            }),
            Err(post_reason) => {
                if jit_bail_log() {
                    eprintln!("[JIT-BAIL] fallback-{post_reason} @ {entry:#x} (call={cm})");
                }
                None
            }
        }
    }

    /// Check every block outside `eff` against the host features, the guest's
    /// AVX10 features and the clobber rules. The error names the failed gate.
    #[cfg(target_arch = "x86_64")]
    fn jit_evaluate_native(
        &self,
        candidate: &SmirFunction,
        eff: &HashMap<BlockId, u64>,
        allow_mem: bool,
    ) -> Result<NativeAdmission, &'static str> {
        if !self.sregs.cs.l
            && candidate
                .blocks
                .iter()
                .filter(|block| !eff.contains_key(&block.id))
                .flat_map(|block| &block.ops)
                .any(|op| is_x86_mode32_long_mode_only_system_op(&op.kind))
        {
            return Err("long-mode-system-op");
        }
        if !x86_native_scalar_features_supported_with_sw_excluding(candidate, eff) {
            return Err("host-scalar-features");
        }
        let vector_mode = x86_native_vector_state_mode_excluding(candidate, eff);
        let uses_vector = vector_mode.is_active();
        if uses_vector
            && !x86_native_vector_mode_features_supported_excluding(candidate, eff, vector_mode)
        {
            return Err("host-vector-features");
        }
        if uses_vector
            && !jit_mxcsr_masks_all_exceptions(self.mxcsr)
            && (!x86_native_unmasked_mxcsr_supported()
                || !x86_native_vector_mask_independent_excluding(candidate, eff))
        {
            return Err("unmasked-mxcsr");
        }
        let uses_mmx = uses_x86_native_mmx_excluding(candidate, eff);
        if uses_mmx && !x86_native_mmx_features_supported_excluding(candidate, eff) {
            return Err("host-mmx-features");
        }
        if !x86_native_mmx_pairs_valid_excluding(candidate, eff) {
            return Err("mmx-state-pair");
        }
        let Some(vsib) = JitRegion::collect_vsib_instructions_excluding(candidate, eff) else {
            return Err("vsib-metadata");
        };
        let analyses = analyze_native_clobbers(candidate, eff, allow_mem).ok_or("clobber-gate")?;
        let guest_3dnow_disabled = candidate
            .blocks
            .iter()
            .filter(|b| !eff.contains_key(&b.id))
            .flat_map(|b| &b.ops)
            .any(|op| matches!(op.kind, OpKind::X86ThreeDNow { .. }));
        if guest_3dnow_disabled {
            return Err("guest-3dnow-disabled");
        }
        let guest_avx10_disabled = candidate
            .blocks
            .iter()
            .filter(|b| !eff.contains_key(&b.id))
            .flat_map(|b| &b.ops)
            .any(|op| match &op.kind {
                OpKind::VMinMax { .. } => !self.avx10_vminmax,
                OpKind::VDotProductExt { .. }
                    if matches!(op.x86_hint, Some(X86OpHint::EvexOp { .. })) =>
                {
                    !self.avx10_media
                }
                OpKind::VCvtFpToIntSat { .. } | OpKind::X86ScalarFpToIntSat { .. } => {
                    !self.avx10_sat_convert
                }
                _ => false,
            });
        if guest_avx10_disabled {
            return Err("guest-avx10-disabled");
        }
        Ok(NativeAdmission {
            uses_vector,
            vector_mode,
            vsib_instructions: vsib,
            block_analyses: analyses,
        })
    }

    /// Fail-safe gate over the EXECUTED (non-exit) blocks.
    #[cfg(target_arch = "aarch64")]
    pub(super) fn jit_admits_region(
        &self,
        func: &SmirFunction,
        exits: &HashMap<BlockId, u64>,
        entry: u64,
    ) -> bool {
        if is_x86_aarch64_native_clobber_safe_with_options(func, exits, true, self.jit_mem) {
            return true;
        }
        if jit_bail_log() {
            eprintln!("[JIT-BAIL] x86-aarch64-gate @ {entry:#x}");
        }
        false
    }

    /// Enable/disable JIT of memory-touching regions (Load/Store via MMU helper
    /// calls). For tests; production defaults on unless `RAX_JIT_NO_MEM` is set.
    #[cfg(target_arch = "x86_64")]
    pub fn set_jit_mem(&mut self, on: bool) {
        self.jit_mem = on;
    }

    /// Enable lift-through-calls for tests. Callouts require the MMU helper path
    /// for the guest return-address push, so enabling calls also enables memory
    /// helpers.
    #[cfg(target_arch = "x86_64")]
    pub fn set_jit_call(&mut self, on: bool) {
        self.jit_call = on;
        if on {
            self.jit_mem = true;
        }
    }

    /// Require strict whole-region host ISA feature support (disabling
    /// per-instruction runtime fallback helpers). Equivalent to
    /// `RAX_JIT_STRICT_HOST=1`.
    #[cfg(target_arch = "x86_64")]
    pub fn set_jit_strict_host(&mut self, strict: bool) {
        self.jit_strict_host = strict;
    }
}
