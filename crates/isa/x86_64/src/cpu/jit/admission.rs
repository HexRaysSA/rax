//! Choice of the guest code that runs natively.
//!
//! Sampling counts branch targets and promotes hot heads. Heads that cannot run
//! natively are memoized with their exact code bytes, so the same futile lift is
//! not repeated. A lifted candidate must then pass the structural and host
//! feature gates here before it is lowered.

use super::compile::JIT_LIFT_WINDOW;
use super::diagnostics::jit_promotion_log;
#[cfg(target_arch = "x86_64")]
use super::{
    JitRegion,
    diagnostics::jit_bail_log,
    extensions::Extensions,
    frontier::{FrontierPolicy, RegionCfg},
    planner::{PlanScope, RegionPlan, blocks_to_stage, is_x86_mode32_long_mode_only_system_op},
    state::jit_mxcsr_masks_all_exceptions,
};
use crate::cpu::X86_64Vcpu;
use crate::decode::MAX_INSN_LEN;
#[cfg(target_arch = "x86_64")]
use rax_smir::ir::ops::{OpKind, X86OpHint};
#[cfg(target_arch = "x86_64")]
use rax_smir::ir::types::BlockId;
#[cfg(target_arch = "x86_64")]
use rax_smir::ir::{CallTarget, SmirBlock, SmirFunction, Terminator, X86InstructionBytes};
#[cfg(target_arch = "x86_64")]
use rax_smir_x86_64::admission::{
    X86VectorStateMode, analyze_native_clobbers, classify_rejection, uses_x86_native_mmx_excluding,
    x86_native_mmx_features_supported_excluding, x86_native_mmx_pairs_valid_excluding,
    x86_native_scalar_features_supported_with_sw_excluding, x86_native_unmasked_mxcsr_supported,
    x86_native_vector_mask_independent_excluding,
    x86_native_vector_mode_features_supported_excluding, x86_native_vector_state_mode_excluding,
};
#[cfg(target_arch = "x86_64")]
use rax_smir_x86_64::lower::{X86_64Lowerer, X86BlockAnalyses, X86FallbackBlock};
#[cfg(target_arch = "x86_64")]
use std::collections::{HashMap, HashSet};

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

/// Entries of the region table, all of which a write to code has to visit.
pub(in crate::cpu) const JIT_CACHE_CAP: usize = 16_384;

/// Gate for instructions that this CPU can refuse. Neither a staged nor a split
/// block may run them.
#[cfg(target_arch = "x86_64")]
pub(super) const UNDEFINED_ENCODING: &str = "undefined-encoding";

/// Gate for direct transfers that raise #GP because of their target.
#[cfg(target_arch = "x86_64")]
pub(super) const REFUSED_TRANSFER: &str = "refused-transfer";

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
    pub(super) func: &'a SmirFunction,
    pub(super) cfg: RegionCfg,
    /// Blocks that native code runs through a stack frame.
    pub(super) staged_blocks: HashSet<BlockId>,
    /// Blocks whose EVEX instruction runs as VEX instructions.
    pub(super) split_blocks: HashSet<BlockId>,
    /// Blocks that run one instruction through the interpreter.
    pub(super) fallback_blocks: HashMap<BlockId, X86FallbackBlock>,
    /// `cfg.exits`, the staged, split and fallback blocks: everything that the
    /// usual lowerers do not see.
    pub(super) effective_exits: HashMap<BlockId, u64>,
    pub(super) native: NativeAdmission,
    /// Failed gate of every instruction that is not native, by guest PC.
    #[cfg(test)]
    pub(super) refusals: Vec<(u64, String)>,
}

/// Blocks that end with a direct transfer to an address above `limit`. The way
/// to the next instruction is no transfer.
#[cfg(target_arch = "x86_64")]
fn transfers_beyond(func: &SmirFunction, limit: u64) -> HashSet<BlockId> {
    let places: HashMap<BlockId, u64> = func
        .blocks
        .iter()
        .map(|block| (block.id, block.guest_pc))
        .collect();
    let leaves = |block: &SmirBlock| {
        if let Terminator::Call {
            target: CallTarget::GuestAddr(target),
            ..
        } = block.terminator
        {
            return target > limit;
        }
        let source = (block.id, block.guest_pc);
        let next = func
            .x86_instruction_bytes
            .get(&source)
            .map(|instruction| block.guest_pc.wrapping_add(instruction.guest_len() as u64));
        block
            .terminator
            .successors()
            .iter()
            .filter_map(|successor| places.get(successor))
            .any(|&target| target > limit && Some(target) != next)
    };
    func.blocks
        .iter()
        .filter(|block| leaves(block))
        .map(|block| block.id)
        .collect()
}

/// Whether the candidate starts with native work and has a defined way back to
/// the interpreter.
#[cfg(target_arch = "x86_64")]
pub(super) fn has_native_entry(
    func: &SmirFunction,
    cfg: &RegionCfg,
    entry: u64,
    lift_through_calls: bool,
) -> bool {
    let cm = lift_through_calls;
    if !cfg.has_way_out() {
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
    ///
    /// On an AArch64 host the run loop enters the region, because it has to
    /// deliver the fault that can end a native run.
    pub(in crate::cpu) fn jit_sample_backedge(&mut self, rip_before: u64) {
        self.jit_sample_backedge_inner(rip_before, cfg!(target_arch = "x86_64"), true);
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
        // A branch to itself is a loop of one instruction.
        let threshold = if head <= rip_before {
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
        if self.has_open_interrupt_window() || self.jit_disabled_for_debugger() {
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
        // The compiler refuses an entry outside of the addresses for this run,
        // which tells nothing about the code there.
        if self
            .jit_pc_bounds
            .is_some_and(|(low, high)| head < low || head >= high)
        {
            return;
        }
        let key = self.jit_cache_key(head);
        let hot_key = if self.sregs.cs.l {
            head
        } else {
            self.segment_linear(self.sregs.cs.base, head)
        };
        if let Some(known) = self.jit_cache.get(&key) {
            let limit = self.code_limit();
            if known
                .as_ref()
                .is_none_or(|region| region.has_code_limit(limit))
            {
                return; // already promoted (runnable) this session
            }
            // Another code segment at the same base has another limit.
            self.jit_cache.remove(&key);
            #[cfg(target_arch = "aarch64")]
            self.jit_host.invalidate_code();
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
        let mut reused = self.jit_unwritten_translation(key, allow_call);
        if reused.is_none() && (hot == 1 || hot >= threshold) {
            reused = self.jit_match_translation(key, allow_call);
        }
        #[cfg(target_arch = "aarch64")]
        if reused.is_none() {
            self.jit_note_arrival();
        }
        if hot < threshold && reused.is_none() {
            return;
        }
        self.jit_hot.remove(&hot_key);
        #[cfg(target_arch = "aarch64")]
        if reused.is_some() {
            self.jit_host.count_reused_region();
        }
        let region = reused.or_else(|| self.jit_compile_hot_translation(key, allow_call));
        if jit_promotion_log() {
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
                self.jit_limit_region_table();
                #[cfg(target_arch = "x86_64")]
                self.jit_insert_continuations(&r, key.1);
                self.jit_cache.insert(key, region);
                if run_immediately && self.jit_source_pages_accessible(&r) {
                    self.jit_run_region(&r);
                }
            }
            None => {
                // Another limit can leave more code for a region.
                let is_clipped = self
                    .jit_pc_bounds
                    .is_some_and(|(_, high)| high.saturating_sub(head) < JIT_LIFT_WINDOW as u64);
                if memo_on && !is_clipped {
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

    /// Enter `region` also behind its guest calls, where no region starts yet.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn jit_insert_continuations(
        &mut self,
        region: &std::sync::Arc<JitRegion>,
        mode_tag: u64,
    ) {
        for &(pc, _) in &region.continuation_entries {
            let key = (self.jit_cache_pc(pc), mode_tag);
            self.jit_cache
                .entry(key)
                .or_insert_with(|| Some(std::sync::Arc::clone(region)));
        }
    }

    /// Start the region table again when it is full. It has an entry for each
    /// region and address space, and the guest never tells which address spaces
    /// are gone. The regions return from the table of translations.
    fn jit_limit_region_table(&mut self) {
        // Native code that is still running can depend on the entries.
        let running = self.jit_active_source_range.is_some();
        if self.jit_cache.len() < JIT_CACHE_CAP || running {
            return;
        }
        self.jit_cache.clear();
        #[cfg(target_arch = "x86_64")]
        self.jit_chain.clear();
        #[cfg(target_arch = "aarch64")]
        self.jit_host.invalidate_code();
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

    /// Fail-safe gate over the EXECUTED (non-exit) blocks. When the usual
    /// lowerers cannot take a candidate as a whole, plan every instruction on
    /// its own and evaluate the remaining native blocks again. `original` is
    /// the unoptimized graph when `func` is an optimized copy of it.
    /// `lowering_failures` holds the blocks that the lowerer refused in an
    /// earlier attempt.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn jit_admit_region<'a>(
        &self,
        func: &'a SmirFunction,
        original: Option<&'a SmirFunction>,
        cfg: RegionCfg,
        policy: FrontierPolicy,
        entry: u64,
        lowering_failures: &HashSet<BlockId>,
    ) -> Option<AdmittedRegion<'a>> {
        let allow_mem = self.jit_mem;
        let cm = policy.lift_through_calls;
        if !self.jit_strict_host && lowering_failures.is_empty() {
            let (graph, cfg) = self.jit_unoptimized(func, original, &cfg, policy);
            let split = self.jit_preferred_splits(graph, &cfg.exits);
            if !split.is_empty()
                && !cfg.exits.contains_key(&graph.entry)
                && let Some(plan) = self.jit_plan_region(
                    graph,
                    &cfg,
                    lowering_failures,
                    &split,
                    PlanScope::Interpreter,
                )
                && let Some(admitted) = self.jit_admit_plan(graph, cfg, policy, entry, plan)
            {
                return Some(admitted);
            }
        }
        let reason = if lowering_failures.is_empty() {
            match self.jit_evaluate_native(func, &cfg.exits, allow_mem) {
                Ok(native) => {
                    let staged = blocks_to_stage(func, &cfg.exits);
                    let mut effective_exits = cfg.exits.clone();
                    effective_exits.extend(
                        func.blocks
                            .iter()
                            .filter(|block| staged.contains(&block.id))
                            .map(|block| (block.id, block.guest_pc)),
                    );
                    return Some(AdmittedRegion {
                        func,
                        staged_blocks: staged,
                        split_blocks: HashSet::new(),
                        fallback_blocks: HashMap::new(),
                        effective_exits,
                        cfg,
                        native,
                        #[cfg(test)]
                        refusals: Vec::new(),
                    });
                }
                Err(reason) => reason,
            }
        } else {
            "lowering"
        };
        let plan = |graph: &SmirFunction, cfg: &RegionCfg, scope| {
            if cfg.exits.contains_key(&graph.entry) {
                None
            } else {
                self.jit_plan_region(graph, cfg, lowering_failures, &HashSet::new(), scope)
            }
        };
        if let Some(plan) = plan(func, &cfg, PlanScope::Native)
            && let Some(admitted) = self.jit_admit_plan(func, cfg.clone(), policy, entry, plan)
        {
            return Some(admitted);
        }
        if !self.jit_strict_host {
            // Callouts execute the raw guest bytes. The optimizer removes
            // register and flag writes that no later operation reads, so the
            // plan uses the unoptimized graph, where all architectural state is
            // current.
            let (graph, cfg) = self.jit_unoptimized(func, original, &cfg, policy);
            if let Some(plan) = plan(graph, &cfg, PlanScope::Interpreter) {
                return self.jit_admit_plan(graph, cfg, policy, entry, plan);
            }
        }
        if jit_bail_log() {
            if reason == "clobber-gate" {
                eprintln!(
                    "[JIT-BAIL] gate:{} @ {:#x} (call={cm})",
                    classify_rejection(func, &cfg.exits, allow_mem),
                    entry
                );
            } else {
                eprintln!("[JIT-BAIL] {reason} @ {entry:#x} (call={cm})");
            }
        }
        None
    }

    /// Unoptimized graph of a candidate with its frontiers. `func` with `cfg` is
    /// the candidate, `original` the graph before the optimizer changed it.
    #[cfg(target_arch = "x86_64")]
    fn jit_unoptimized<'a>(
        &self,
        func: &'a SmirFunction,
        original: Option<&'a SmirFunction>,
        cfg: &RegionCfg,
        policy: FrontierPolicy,
    ) -> (&'a SmirFunction, RegionCfg) {
        match original {
            Some(graph) => (graph, self.jit_region_cfg(graph, policy, &HashMap::new())),
            None => (func, cfg.clone()),
        }
    }

    /// Apply a plan to `graph` and check the blocks that the usual lowerers
    /// keep.
    #[cfg(target_arch = "x86_64")]
    fn jit_admit_plan<'a>(
        &self,
        graph: &'a SmirFunction,
        cfg: RegionCfg,
        policy: FrontierPolicy,
        entry: u64,
        plan: RegionPlan,
    ) -> Option<AdmittedRegion<'a>> {
        let RegionPlan {
            staged,
            split,
            callouts,
            exits,
            refusals,
        } = plan;
        let cm = policy.lift_through_calls;
        if jit_bail_log() {
            for (pc, refusal) in &refusals {
                eprintln!("[JIT-PLAN] {refusal} @ {pc:#x} (region {entry:#x} call={cm})");
            }
        }
        let cfg = if exits.is_empty() {
            cfg
        } else {
            self.jit_region_cfg(graph, policy, &exits)
        };
        if !has_native_entry(graph, &cfg, entry, cm) {
            return None;
        }
        let mut effective_exits = cfg.exits.clone();
        for (&block_id, callout) in &callouts {
            effective_exits.insert(block_id, callout.guest_pc);
        }
        for block in &graph.blocks {
            if staged.contains(&block.id) || split.contains(&block.id) {
                effective_exits.insert(block.id, block.guest_pc);
            }
        }
        let native = self
            .jit_evaluate_native(graph, &effective_exits, self.jit_mem)
            .and_then(|mut native| {
                if !split.is_empty() {
                    // Split blocks work on YMM0 to YMM15 in the host registers,
                    // or on XMM0 to XMM15 of a host without AVX2.
                    let mode = if X86_64Lowerer::split_blocks_use_ymm() {
                        X86VectorStateMode::AvxYmm16
                    } else {
                        native.vector_mode.max(X86VectorStateMode::SseXmm16)
                    };
                    if !matches!(
                        native.vector_mode,
                        X86VectorStateMode::Inactive
                            | X86VectorStateMode::SseXmm16
                            | X86VectorStateMode::AvxYmm16
                    ) || !x86_native_vector_mode_features_supported_excluding(
                        graph,
                        &effective_exits,
                        mode,
                    ) {
                        return Err("split-vector-mode");
                    }
                    native.vector_mode = mode;
                    native.uses_vector = true;
                }
                Ok(native)
            });
        match native {
            Ok(native) => Some(AdmittedRegion {
                func: graph,
                cfg,
                staged_blocks: staged,
                split_blocks: split,
                fallback_blocks: callouts,
                effective_exits,
                native,
                #[cfg(test)]
                refusals,
            }),
            Err(post_reason) => {
                if jit_bail_log() {
                    eprintln!("[JIT-BAIL] plan-{post_reason} @ {entry:#x} (call={cm})");
                }
                None
            }
        }
    }

    /// Whether only the interpreter can run `insn`, because this CPU refuses
    /// the encoding although the lifter translates it.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn jit_refuses(&self, insn: &X86InstructionBytes) -> bool {
        const REX2: u8 = 0xD5;

        let mut extensions = Extensions::of(self);
        let first = insn.as_slice().iter().find(|byte| {
            !matches!(
                byte,
                0x26 | 0x2E | 0x36 | 0x3E | 0x64..=0x67 | 0xF0 | 0xF2 | 0xF3
            )
        });
        // Native code of an instruction with REX2 checks for APX when it runs.
        extensions.apx |= self.sregs.cs.l && first == Some(&REX2);
        extensions.refuse(self.jit_execution_mode(), insn.as_slice())
    }

    /// Blocks whose direct transfer raises #GP because of its target. Only the
    /// interpreter delivers the fault.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn jit_refused_transfers(&self, func: &SmirFunction) -> HashSet<BlockId> {
        match self.jit_direct_target_limit() {
            u64::MAX => HashSet::new(),
            limit => transfers_beyond(func, limit),
        }
    }

    /// Check every block outside `eff` against the extensions of the CPU, the
    /// host features and the clobber rules. The error names the failed gate.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn jit_evaluate_native(
        &self,
        candidate: &SmirFunction,
        eff: &HashMap<BlockId, u64>,
        allow_mem: bool,
    ) -> Result<NativeAdmission, &'static str> {
        if candidate
            .x86_instruction_bytes
            .iter()
            .any(|((block, _), insn)| !eff.contains_key(block) && self.jit_refuses(insn))
        {
            return Err(UNDEFINED_ENCODING);
        }
        if !self
            .jit_refused_transfers(candidate)
            .iter()
            .all(|block| eff.contains_key(block))
        {
            return Err(REFUSED_TRANSFER);
        }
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

    /// Enable/disable JIT of memory-touching regions (Load/Store via MMU helper
    /// calls). For tests; production defaults on unless `RAX_JIT_NO_MEM` is set.
    pub fn set_jit_mem(&mut self, on: bool) {
        self.jit_mem = on;
    }

    /// Enable lift-through-calls for tests. Callouts require the MMU helper path
    /// for the guest return-address push, so enabling calls also enables memory
    /// helpers.
    pub fn set_jit_call(&mut self, on: bool) {
        self.jit_call = on;
        if on {
            self.jit_mem = true;
        }
    }

    /// Whether a region with integer code only ends at its guest calls, for
    /// tests of the helper that runs a callee within the region.
    #[cfg(target_arch = "x86_64")]
    pub fn set_jit_chained_calls(&mut self, on: bool) {
        self.jit_chained_calls = on;
    }

    /// Require strict whole-region host ISA feature support (disabling
    /// per-instruction runtime fallback helpers). Equivalent to
    /// `RAX_JIT_STRICT_HOST=1`.
    #[cfg(target_arch = "x86_64")]
    pub fn set_jit_strict_host(&mut self, strict: bool) {
        self.jit_strict_host = strict;
    }
}
