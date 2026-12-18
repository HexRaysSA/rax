//! Bounded guest-region compilation and native admission.

use super::*;

impl X86_64Vcpu {
    /// Loop-head and non-sequential target hotness sampling: called after an
    /// interpreted instruction. Backward branches promote after
    /// `JIT_HOT_THRESHOLD` hits; non-sequential forward jump/call targets
    /// (`head > rip_before + MAX_INSN_LEN`) promote after
    /// `JIT_FORWARD_HOT_THRESHOLD` hits. Runs the newly promoted region
    /// immediately (with single-iteration backedge budget on promotion).
    pub(in super::super) fn jit_sample_backedge(&mut self, rip_before: u64) {
        self.jit_sample_backedge_inner(rip_before, true, true);
    }

    /// Hotness sampling for nested callouts (`rax_jit_call`): compiles and
    /// caches hot targets without immediately executing them, keeping
    /// `lift-through-calls` enabled for nested callees.
    pub(in super::super) fn jit_sample_backedge_compile_only(&mut self, rip_before: u64) {
        self.jit_sample_backedge_inner(rip_before, false, true);
    }

    /// Hotness sampling for strictly bounded retirement loops
    /// (`run_retirement_budget`): compiles call-free regions (`allow_call = false`)
    /// so every promoted region has an exact `max_slice_insns` bound and can
    /// actually execute inside `run_retirement_budget`.
    pub(in super::super) fn jit_sample_backedge_bounded(&mut self, rip_before: u64) {
        self.jit_sample_backedge_inner(rip_before, false, false);
    }

    /// Hotness sampling for an uncached target reached upon exiting a native
    /// region (e.g., via native `RET` or indirect `JMP r/m`), allowing hot
    /// downstream targets to promote and chain natively.
    pub(in super::super) fn jit_sample_native_exit_target(&mut self) {
        self.jit_sample_target_with_threshold(JIT_FORWARD_HOT_THRESHOLD, false, true);
    }

    /// Bounded variant of `jit_sample_native_exit_target` for
    /// `run_retirement_budget` (`allow_call = false`).
    pub(in super::super) fn jit_sample_native_exit_target_bounded(&mut self) {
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

    /// Compile a region, optionally lowering internal backward Branch/CondBranch
    /// edges as native exits. The yielding mode is for run-loop auto promotion:
    /// it bounds each native invocation to an acyclic slice of the lifted CFG.
    pub(in super::super) fn jit_compile_region_with_edge_exits(
        &mut self,
        yield_backward_edges: bool,
    ) -> Result<Option<JitRegion>> {
        #[cfg(target_arch = "x86_64")]
        let allow_call = self.jit_call;
        #[cfg(target_arch = "aarch64")]
        let allow_call = false;
        self.jit_compile_region_with_options(yield_backward_edges, allow_call, None)
    }

    #[cfg(target_arch = "x86_64")]
    pub(in super::super) fn jit_read_plain_lift_window(
        &mut self,
        pc: u64,
        len: usize,
    ) -> Option<Vec<u8>> {
        if self.mmu.user_tables.is_some() || self.mmu.has_flat_translation() {
            return None;
        }
        self.mmu.set_fetch_active(true);
        let bytes = if self.mmu.read_range_is_plain_ram(pc, len, &self.sregs) {
            self.read_bytes(pc, len).ok()
        } else {
            None
        };
        self.mmu.set_fetch_active(false);
        bytes
    }

    #[cfg(target_arch = "x86_64")]
    pub(in super::super) fn jit_match_translation(
        &mut self,
        (pc, tag): (u64, u64),
        allow_call: bool,
    ) -> Option<std::sync::Arc<JitRegion>> {
        use std::sync::atomic::Ordering::Relaxed;
        // Mode64 code generation depends on the low policy bits of the mode
        // tag. CR3 selects the bytes and execute permissions, checked afresh.
        let key = (pc, tag & 0xfff, allow_call);
        if !self.sregs.cs.l || !self.jit_translations.contains_key(&key) {
            return None;
        }
        let bytes = self.jit_read_plain_lift_window(pc, JIT_LIFT_WINDOW)?;
        let (source, region) = self.jit_translations.get(&key)?;
        if **source != bytes[..] {
            return None;
        }
        let region = std::sync::Arc::clone(region);
        region.exec_valid_gen.store(0, Relaxed);
        region.marked_code_epoch.store(0, Relaxed);
        self.jit_source_pages_accessible(&region).then_some(region)
    }

    #[cfg(target_arch = "x86_64")]
    pub(in super::super) fn jit_compile_hot_translation(
        &mut self,
        (pc, tag): (u64, u64),
        allow_call: bool,
    ) -> Option<std::sync::Arc<JitRegion>> {
        let bytes = self
            .sregs
            .cs
            .l
            .then(|| self.jit_read_plain_lift_window(pc, JIT_LIFT_WINDOW))
            .flatten();
        let region = std::sync::Arc::new(
            self.jit_compile_region_with_options(true, allow_call, bytes.as_deref())
                .ok()??,
        );
        if let Some(bytes) = bytes {
            const CAPACITY: usize = 64 * 1024 * 1024;
            let size = bytes.len() + region.exec.mapping_bounds().1;
            if size <= CAPACITY {
                if self.jit_translation_bytes + size > CAPACITY {
                    self.jit_translations.clear();
                    self.jit_translation_bytes = 0;
                }
                let old = self.jit_translations.insert(
                    (pc, tag & 0xfff, allow_call),
                    (bytes.into_boxed_slice(), std::sync::Arc::clone(&region)),
                );
                if let Some((bytes, old)) = old {
                    self.jit_translation_bytes -= bytes.len() + old.exec.mapping_bounds().1;
                }
                self.jit_translation_bytes += size;
            }
        }
        Some(region)
    }

    /// Compile a region with explicit control over yielding backward edges and
    /// `lift-through-calls` admission. Bounded execution loops pass
    /// `allow_call = false` so they never compile unrunnable `max_slice_insns = None`
    /// call-through regions.
    pub(in super::super) fn jit_compile_region_with_options(
        &mut self,
        yield_backward_edges: bool,
        allow_call: bool,
        snapshot: Option<&[u8]>,
    ) -> Result<Option<JitRegion>> {
        #[cfg(target_arch = "x86_64")]
        use crate::smir::ir::ops::OpKind;
        use crate::smir::ir::types::SourceArch;
        use crate::smir::ir::{SmirFunction, Terminator};
        use crate::smir::lift::LiftContext;
        use crate::smir::lift::x86_64::X86_64Lifter;
        use crate::smir::lower::SmirLowerer;
        #[cfg(target_arch = "aarch64")]
        use crate::smir::lower::aarch64::Aarch64Lowerer;
        use crate::smir::lower::runtime::ExecMem;
        #[cfg(target_arch = "aarch64")]
        use crate::smir::lower::runtime::is_x86_aarch64_native_clobber_safe_with_options;
        #[cfg(target_arch = "x86_64")]
        use crate::smir::lower::runtime::{
            X86VectorStateMode, analyze_native_clobbers, uses_x86_mxcsr_state_excluding,
            uses_x86_native_mmx_excluding, uses_x86_x87_environment_state_excluding,
            uses_x86_x87_tag_state_excluding, uses_x86_xmm_state_excluding,
            x86_jit_op_uses_mem_helper, x86_native_mmx_features_supported_excluding,
            x86_native_mmx_pairs_valid_excluding,
            x86_native_scalar_features_supported_with_sw_excluding,
            x86_native_vector_mask_independent_excluding,
            x86_native_vector_mode_features_supported_excluding,
            x86_native_vector_state_mode_excluding,
        };
        #[cfg(target_arch = "x86_64")]
        use crate::smir::lower::x86_64::{
            X86_64Lowerer, X86HostScalarCaps, x86_far_call_terminal_shape_valid,
            x86_far_jump_terminal_shape_valid, x86_far_return_terminal_shape_valid,
            x86_fast_system_transfer_terminal_shape_valid,
            x86_near_indirect_branch_mem_terminal_shape_valid,
            x86_near_indirect_branch_terminal_shape_valid, x86_near_return_terminal_shape_valid,
        };
        use crate::smir::optimize::{OptLevel, optimize_function};
        use std::borrow::Cow;
        use std::collections::HashMap;

        let Some(lift_mode) = self.jit_execution_mode() else {
            return Ok(None);
        };
        let entry = self.regs.rip;
        let cs_base = if self.sregs.cs.l {
            0
        } else {
            self.sregs.cs.base
        };
        let fetch_entry = if self.sregs.cs.l {
            entry
        } else {
            self.segment_linear(cs_base, entry)
        };
        let mut max_win = JIT_LIFT_WINDOW;
        if lift_mode == crate::smir::lift::x86_64::X86LiftMode::Mode16 {
            let ip_rem = 0x1_0000u64.saturating_sub(entry & 0xFFFF) as usize;
            max_win = max_win.min(ip_rem);
        }
        if !self.sregs.cs.l {
            let lin_rem = 0x1_0000_0000u64.saturating_sub(fetch_entry) as usize;
            max_win = max_win.min(lin_rem);
        }
        if let Some((lo, hi)) = self.jit_pc_bounds {
            if entry < lo || entry >= hi {
                return Ok(None);
            }
            max_win = max_win.min((hi - entry) as usize);
        }
        if max_win == 0 {
            return Ok(None);
        }

        // Snapshot the largest readable prefix of a bounded guest-code window.
        // 4 KiB covers large functions and multi-branch loops; an unmapped
        // suffix becomes an explicit interpreter frontier instead of rejecting
        // an otherwise liftable prefix.
        let owned;
        let bytes = if let Some(bytes) = snapshot {
            bytes
        } else {
            let Some(window) = self.jit_read_lift_window(fetch_entry, max_win) else {
                return Ok(None);
            };
            owned = window;
            &owned
        };

        // Try lift-through-calls first (a call-heavy loop body lifts into one
        // native region with runtime call-outs). If that bigger region is
        // ineligible, retry WITHOUT call-mode (the smaller call-as-frontier
        // region). This makes lift-through-calls STRICTLY ADDITIVE — never worse
        // than the baseline mem/register JIT coverage.
        #[cfg(target_arch = "x86_64")]
        // The callout helper supports both 64-bit (`push64`) and flat 32-bit
        // (`push32`) near-CALL contracts; 16-bit (`66h`) near CALLs do not emit
        // `Terminator::Call` and stay fault-precise.
        let want_call = allow_call && self.jit_call;
        #[cfg(target_arch = "aarch64")]
        let want_call = false;
        #[cfg(target_arch = "x86_64")]
        let native_near_ret = yield_backward_edges && self.jit_mem;
        let segmented_addressing = self.jit_needs_segmented_addressing();
        let stack_width_16 = !self.sregs.cs.l && !self.sregs.ss.db;
        let modes: &[bool] = if want_call { &[true, false] } else { &[false] };
        // Auto-promoted plain-RAM code already has the precise per-instruction
        // CFG needed by native admission. Lower it directly first. Retain O2
        // as a second chance when the direct graph cannot be admitted.
        let no_opt = std::env::var_os("RAX_JIT_NO_OPT").is_some();
        let levels: &[bool] = if no_opt {
            &[false]
        } else if snapshot.is_some() {
            &[false, true]
        } else {
            &[true]
        };
        let is_long_mode = self.sregs.cs.l;
        #[cfg(target_arch = "x86_64")]
        let jit_mem = self.jit_mem;
        let lift = |cm| {
            let mut lifter = X86_64Lifter::strict();
            lifter.set_mode(lift_mode);
            lifter.set_segmented_addressing(segmented_addressing);
            lifter.set_stack_width_16(stack_width_16);
            lifter.set_interpreter_frontiers(true);
            lifter.set_instruction_retirement(true);
            #[cfg(target_arch = "x86_64")]
            {
                lifter.set_native_indirect_branch(true, jit_mem);
                lifter.set_native_near_return(native_near_ret);
            }
            if cm {
                lifter.set_lift_through_calls(1024);
            }
            let mut lctx = LiftContext::new(SourceArch::X86_64);
            let mut func = match lifter.lift_function_from_slice(entry, bytes, &mut lctx) {
                Ok(f) => f,
                Err(e) => {
                    if jit_bail_log() {
                        eprintln!("[JIT-BAIL] lift-err:{e:?} @ {entry:#x} (call={cm})");
                    }
                    return None;
                }
            };

            // Capture source pages before optimization can merge or discard IR
            // structure. A runnable region with incomplete provenance cannot be
            // protected against self-modifying code and therefore fails closed.
            let Some(source_pages) =
                JitRegion::collect_source_pages_with_base(&func, cs_base, !is_long_mode)
            else {
                if jit_bail_log() {
                    eprintln!("[JIT-BAIL] source-pages @ {entry:#x} (call={cm})");
                }
                return None;
            };
            func.attrs.yield_backward_edges = yield_backward_edges;
            Some((func, source_pages))
        };

        let mut lifted = None;
        'modes: for (&cm, &optimize) in modes
            .iter()
            .flat_map(|cm| levels.iter().map(move |opt| (cm, opt)))
        {
            if lifted.as_ref().is_none_or(|(policy, _)| *policy != cm) {
                lifted = Some((cm, lift(cm)));
            }
            let Some((base, source_pages)) = lifted.as_ref().and_then(|(_, graph)| graph.as_ref())
            else {
                continue 'modes;
            };
            // Optimize across instruction boundaries as before, then restore
            // the original dynamic retirement CFG. Keeping the exact original
            // graph includes NOPs and merged branches whose semantic ops vanish.
            let original = optimize.then_some(base);
            let mut func = if optimize {
                let mut optimized = base.clone();
                optimized.attrs.x86_instruction_retirement = false;
                optimize_function(&mut optimized, OptLevel::O2);
                if let Err(error) = crate::smir::ir::split_x86_retirement(&mut optimized, base) {
                    if jit_bail_log() {
                        eprintln!("[JIT-BAIL] retirement:{error} @ {entry:#x} (call={cm})");
                    }
                    continue 'modes;
                }
                Cow::Owned(optimized)
            } else {
                Cow::Borrowed(base)
            };

            // Compute frontier exits, backward exit edges, and callout
            // boundaries for a candidate function (used for both the O2 fast
            // path and the unoptimized per-instruction fallback path).
            struct RegionCfg {
                exits: HashMap<crate::smir::ir::types::BlockId, u64>,
                lifted: std::collections::HashSet<crate::smir::ir::types::BlockId>,
                edge_exits: HashMap<
                    (
                        crate::smir::ir::types::BlockId,
                        crate::smir::ir::types::BlockId,
                    ),
                    u64,
                >,
                #[cfg(target_arch = "x86_64")]
                yielded_backward_exit_pcs: Vec<u64>,
                #[cfg(target_arch = "x86_64")]
                callout_boundaries: Vec<(u64, u64)>,
                #[cfg(target_arch = "x86_64")]
                metadata_complete: bool,
                has_native_terminal: bool,
            }
            let compute_region_cfg = |candidate: &SmirFunction| -> RegionCfg {
                let mut exits: HashMap<_, u64> = HashMap::new();
                let lifted: std::collections::HashSet<_> =
                    candidate.blocks.iter().map(|b| b.id).collect();
                for b in &candidate.blocks {
                    let frontier = match &b.terminator {
                        Terminator::Trap { .. } | Terminator::TailCall { .. } => true,
                        Terminator::Return { .. } => {
                            #[cfg(target_arch = "x86_64")]
                            {
                                !(native_near_ret
                                    && x86_near_return_terminal_shape_valid(
                                        b,
                                        &candidate.x86_instruction_bytes,
                                        lift_mode,
                                    )
                                    .is_some())
                            }
                            #[cfg(target_arch = "aarch64")]
                            {
                                true
                            }
                        }
                        Terminator::IndirectBranchMem { .. } => {
                            #[cfg(target_arch = "x86_64")]
                            {
                                !(self.jit_mem
                                    && x86_near_indirect_branch_mem_terminal_shape_valid(
                                        b,
                                        &candidate.x86_instruction_bytes,
                                        lift_mode,
                                    ))
                            }
                            #[cfg(target_arch = "aarch64")]
                            {
                                true
                            }
                        }
                        Terminator::Switch {
                            targets, default, ..
                        } => {
                            #[cfg(target_arch = "x86_64")]
                            {
                                !(lifted.contains(default)
                                    && targets.iter().all(|target| lifted.contains(target)))
                            }
                            #[cfg(target_arch = "aarch64")]
                            {
                                true
                            }
                        }
                        Terminator::IndirectBranch { .. } => {
                            #[cfg(target_arch = "x86_64")]
                            {
                                !(x86_far_jump_terminal_shape_valid(b)
                                    || x86_far_call_terminal_shape_valid(b)
                                    || x86_far_return_terminal_shape_valid(b)
                                    || x86_fast_system_transfer_terminal_shape_valid(b)
                                    || x86_near_indirect_branch_terminal_shape_valid(
                                        b,
                                        &candidate.x86_instruction_bytes,
                                        lift_mode,
                                    ))
                            }
                            #[cfg(target_arch = "aarch64")]
                            {
                                true
                            }
                        }
                        Terminator::Call {
                            target,
                            continuation,
                            ..
                        } => {
                            #[cfg(target_arch = "x86_64")]
                            let target_ok =
                                jit_call_target_supported(target, self.jit_mem, self.sregs.cs.l);
                            #[cfg(target_arch = "aarch64")]
                            let target_ok = false;
                            !(cm && target_ok && lifted.contains(continuation))
                        }
                        _ => false,
                    };
                    if frontier {
                        exits.insert(b.id, b.guest_pc);
                    }
                }
                let edge_exits = if yield_backward_edges {
                    Self::jit_backward_native_exit_edges(candidate, &exits)
                } else {
                    HashMap::new()
                };
                #[cfg(target_arch = "x86_64")]
                let mut yielded_backward_exit_pcs: Vec<u64> =
                    edge_exits.values().copied().collect();
                #[cfg(target_arch = "x86_64")]
                {
                    yielded_backward_exit_pcs.sort_unstable();
                    yielded_backward_exit_pcs.dedup();
                }
                #[cfg(target_arch = "x86_64")]
                let mut callout_boundaries = Vec::new();
                #[cfg(target_arch = "x86_64")]
                let mut metadata_complete = true;
                #[cfg(target_arch = "x86_64")]
                if cm
                    && candidate
                        .blocks
                        .iter()
                        .any(|b| matches!(b.terminator, Terminator::Call { .. }))
                {
                    let block_pcs: HashMap<_, _> = candidate
                        .blocks
                        .iter()
                        .map(|block| (block.id, block.guest_pc))
                        .collect();
                    let mut sites = HashMap::new();
                    for block in &candidate.blocks {
                        let Terminator::Call {
                            target,
                            continuation,
                            ..
                        } = &block.terminator
                        else {
                            continue;
                        };
                        if !jit_call_target_supported(target, self.jit_mem, self.sregs.cs.l)
                            || !lifted.contains(continuation)
                        {
                            continue;
                        }
                        let Some(&return_pc) = block_pcs.get(continuation) else {
                            metadata_complete = false;
                            break;
                        };
                        sites.insert(block.id, (return_pc, None));
                    }
                    for (&(block, pc), insn) in &candidate.x86_instruction_bytes {
                        if let Some((ret, site)) = sites.get_mut(&block)
                            && pc.checked_add(insn.as_slice().len() as u64) == Some(*ret)
                            && site.replace(pc).is_some()
                        {
                            metadata_complete = false;
                            break;
                        }
                    }
                    for (return_pc, call_pc) in sites.into_values() {
                        let Some(pc) = call_pc else {
                            metadata_complete = false;
                            break;
                        };
                        callout_boundaries.push((pc, return_pc));
                    }
                    callout_boundaries.sort_unstable();
                }
                #[cfg(target_arch = "x86_64")]
                let has_native_terminal = candidate
                    .blocks
                    .iter()
                    .filter(|block| !exits.contains_key(&block.id))
                    .any(|block| {
                        x86_far_jump_terminal_shape_valid(block)
                            || x86_far_call_terminal_shape_valid(block)
                            || x86_far_return_terminal_shape_valid(block)
                            || x86_fast_system_transfer_terminal_shape_valid(block)
                            || (native_near_ret
                                && x86_near_return_terminal_shape_valid(
                                    block,
                                    &candidate.x86_instruction_bytes,
                                    lift_mode,
                                )
                                .is_some())
                            || x86_near_indirect_branch_terminal_shape_valid(
                                block,
                                &candidate.x86_instruction_bytes,
                                lift_mode,
                            )
                            || (self.jit_mem
                                && x86_near_indirect_branch_mem_terminal_shape_valid(
                                    block,
                                    &candidate.x86_instruction_bytes,
                                    lift_mode,
                                ))
                    });
                #[cfg(target_arch = "aarch64")]
                let has_native_terminal = false;
                RegionCfg {
                    exits,
                    lifted,
                    edge_exits,
                    #[cfg(target_arch = "x86_64")]
                    yielded_backward_exit_pcs,
                    #[cfg(target_arch = "x86_64")]
                    callout_boundaries,
                    #[cfg(target_arch = "x86_64")]
                    metadata_complete,
                    has_native_terminal,
                }
            };

            let mut cfg = compute_region_cfg(&func);
            #[cfg(target_arch = "x86_64")]
            if !cfg.metadata_complete {
                // The lowerer also rejects missing/ambiguous CALL
                // provenance. Fail this mode before producing unverifiable
                // runtime metadata and retry the call-as-frontier mode.
                continue 'modes;
            }
            if cfg.exits.is_empty() && cfg.edge_exits.is_empty() && !cfg.has_native_terminal {
                if jit_bail_log() {
                    eprintln!("[JIT-BAIL] no-frontier @ {entry:#x} (call={cm})");
                }
                continue 'modes;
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
                continue 'modes;
            }
            // Fail-safe gate over the EXECUTED (non-exit) blocks.
            let allow_mem = self.jit_mem;
            #[cfg(target_arch = "x86_64")]
            let (
                uses_vector,
                vector_mode,
                fallback_blocks,
                effective_exits,
                vsib_instructions,
                block_analyses,
            ) = {
                let evaluate_native = |candidate: &SmirFunction, eff: &HashMap<_, u64>| {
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
                        && !x86_native_vector_mode_features_supported_excluding(
                            candidate,
                            eff,
                            vector_mode,
                        )
                    {
                        return Err("host-vector-features");
                    }
                    if uses_vector
                        && !jit_mxcsr_masks_all_exceptions(self.mxcsr)
                        && (!crate::smir::lower::runtime::x86_native_unmasked_mxcsr_supported()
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
                    let Some(vsib) = JitRegion::collect_vsib_instructions_excluding(candidate, eff)
                    else {
                        return Err("vsib-metadata");
                    };
                    let analyses =
                        analyze_native_clobbers(candidate, eff, allow_mem).ok_or("clobber-gate")?;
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
                            crate::smir::ir::ops::OpKind::VMinMax { .. } => !self.avx10_vminmax,
                            crate::smir::ir::ops::OpKind::VDotProductExt { .. }
                                if matches!(
                                    op.x86_hint,
                                    Some(crate::smir::ir::ops::X86OpHint::EvexOp { .. })
                                ) =>
                            {
                                !self.avx10_media
                            }
                            crate::smir::ir::ops::OpKind::VCvtFpToIntSat { .. }
                            | crate::smir::ir::ops::OpKind::X86ScalarFpToIntSat { .. } => {
                                !self.avx10_sat_convert
                            }
                            _ => false,
                        });
                    if guest_avx10_disabled {
                        return Err("guest-avx10-disabled");
                    }
                    Ok((uses_vector, vector_mode, vsib, analyses))
                };

                match evaluate_native(&func, &cfg.exits) {
                    Ok((uses_vector, vector_mode, vsib, analyses)) => (
                        uses_vector,
                        vector_mode,
                        HashMap::new(),
                        cfg.exits.clone(),
                        vsib,
                        analyses,
                    ),
                    Err(reason) => {
                        let retirement_graph = original.unwrap_or(&func);
                        // Plan per-instruction fallback on the unoptimized
                        // `retirement_graph` so O2 copy-propagation, DCE, and
                        // dead-flag elimination can never stale architectural
                        // registers or flags before `rax_jit_exec_fallback_insn`
                        // executes the raw guest instruction bytes.
                        let original_cfg = original
                            .filter(|_| allow_mem && !self.jit_strict_host)
                            .map(&compute_region_cfg);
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
                                        jit_classify_bail(&func, &cfg.exits, allow_mem),
                                        entry
                                    );
                                } else {
                                    eprintln!("[JIT-BAIL] {reason} @ {entry:#x} (call={cm})");
                                }
                            }
                            continue 'modes;
                        };
                        let mut eff = fb_cfg.exits.clone();
                        for (&block_id, desc) in &planned {
                            eff.insert(block_id, desc.guest_pc);
                        }
                        match evaluate_native(retirement_graph, &eff) {
                            Ok((uses_vector, vector_mode, vsib, analyses)) => {
                                if let Some(original) = original {
                                    func = Cow::Borrowed(original);
                                }
                                if let Some(original_cfg) = original_cfg {
                                    cfg = original_cfg;
                                }
                                (uses_vector, vector_mode, planned, eff, vsib, analyses)
                            }
                            Err(post_reason) => {
                                if jit_bail_log() {
                                    eprintln!(
                                        "[JIT-BAIL] fallback-{post_reason} @ {entry:#x} (call={cm})"
                                    );
                                }
                                continue 'modes;
                            }
                        }
                    }
                }
            };
            let exits = cfg.exits;
            let edge_exits = cfg.edge_exits;
            #[cfg(target_arch = "x86_64")]
            let yielded_backward_exit_pcs = cfg.yielded_backward_exit_pcs;
            #[cfg(target_arch = "x86_64")]
            let callout_boundaries = cfg.callout_boundaries;
            #[cfg(target_arch = "x86_64")]
            let uses_fallback_insns = !fallback_blocks.is_empty();
            #[cfg(target_arch = "x86_64")]
            let sse_xmm16_vector_state = vector_mode == X86VectorStateMode::SseXmm16;
            #[cfg(target_arch = "x86_64")]
            let avx_ymm16_vector_state = vector_mode == X86VectorStateMode::AvxYmm16;
            #[cfg(target_arch = "x86_64")]
            let software_opmask_state =
                uses_vector && (sse_xmm16_vector_state || avx_ymm16_vector_state);
            #[cfg(target_arch = "x86_64")]
            let narrow_vector_opmasks = vector_mode == X86VectorStateMode::Avx512K16;
            #[cfg(target_arch = "x86_64")]
            let uses_xmm_state = uses_x86_xmm_state_excluding(&func, &effective_exits);
            #[cfg(target_arch = "x86_64")]
            let uses_mxcsr_state = uses_x86_mxcsr_state_excluding(&func, &effective_exits);
            #[cfg(target_arch = "x86_64")]
            let uses_mmx = uses_x86_native_mmx_excluding(&func, &effective_exits);
            #[cfg(target_arch = "x86_64")]
            let uses_x87_tag_state = uses_x86_x87_tag_state_excluding(&func, &effective_exits);
            #[cfg(target_arch = "x86_64")]
            let uses_x87_environment_state =
                uses_x86_x87_environment_state_excluding(&func, &effective_exits);
            #[cfg(target_arch = "x86_64")]
            let uses_timestamp = func
                .blocks
                .iter()
                .filter(|block| !exits.contains_key(&block.id))
                .flat_map(|block| &block.ops)
                .any(|op| {
                    matches!(
                        op.kind,
                        OpKind::X86ReadTsc(..)
                            | OpKind::X86ReadPmc(..)
                            | OpKind::X86Msr(..)
                            | OpKind::X86Random { .. }
                    )
                });
            #[cfg(target_arch = "x86_64")]
            let uses_io = JitRegion::uses_io_excluding(&func, &exits);
            #[cfg(target_arch = "x86_64")]
            let uses_mem_helpers = allow_mem
                && func
                    .blocks
                    .iter()
                    .filter(|block| !effective_exits.contains_key(&block.id))
                    .any(|block| {
                        block
                            .ops
                            .iter()
                            .any(|op| x86_jit_op_uses_mem_helper(&op.kind))
                            || matches!(
                                &block.terminator,
                                Terminator::Call { target, .. }
                                    if jit_call_target_uses_mem_helper(target)
                            )
                            || matches!(
                                &block.terminator,
                                Terminator::Return { .. } | Terminator::IndirectBranchMem { .. }
                            )
                    });
            #[cfg(target_arch = "aarch64")]
            if !is_x86_aarch64_native_clobber_safe_with_options(&func, &exits, true, allow_mem) {
                if jit_bail_log() {
                    eprintln!("[JIT-BAIL] x86-aarch64-gate @ {entry:#x}");
                }
                continue 'modes;
            }

            #[cfg(target_arch = "aarch64")]
            let mut lowerer = Aarch64Lowerer::new();
            #[cfg(target_arch = "aarch64")]
            {
                lowerer.set_x86_guest_state_guards(true);
                lowerer.set_x86_canonical_cf(true);
                lowerer.set_mem_helpers(allow_mem);
                lowerer.set_budgeted_native_exit_edges(!edge_exits.is_empty());
            }
            #[cfg(target_arch = "x86_64")]
            let mut lowerer = X86_64Lowerer::new();
            #[cfg(target_arch = "x86_64")]
            lowerer.set_host_scalar_caps(X86HostScalarCaps::detect_host());
            #[cfg(target_arch = "x86_64")]
            lowerer.set_host_vector_caps(
                crate::smir::lower::x86_64::avx10::X86HostVectorCaps::detect_host(),
            );
            #[cfg(target_arch = "x86_64")]
            lowerer.set_avx10_sw_bridge(uses_vector);
            #[cfg(target_arch = "x86_64")]
            lowerer.set_fallback_blocks(fallback_blocks);
            #[cfg(target_arch = "x86_64")]
            lowerer.set_narrow_vector_opmask_helpers(narrow_vector_opmasks);
            #[cfg(target_arch = "x86_64")]
            lowerer.set_sse_xmm16_vector_state(sse_xmm16_vector_state);
            #[cfg(target_arch = "x86_64")]
            lowerer.set_avx_ymm16_vector_state(avx_ymm16_vector_state);
            #[cfg(target_arch = "x86_64")]
            lowerer.set_software_opmask_state(software_opmask_state);
            #[cfg(target_arch = "x86_64")]
            lowerer.set_native_vector_state_active(uses_vector);
            #[cfg(target_arch = "x86_64")]
            lowerer.set_guest_pcrel_lea_immediates(true);
            #[cfg(target_arch = "x86_64")]
            lowerer.set_jit_fault_deopt_guards(true);
            #[cfg(target_arch = "x86_64")]
            lowerer.set_preserve_mmx_helpers(uses_mmx);
            #[cfg(target_arch = "x86_64")]
            lowerer.set_preserve_vector_system_helpers(uses_vector);
            #[cfg(target_arch = "x86_64")]
            let max_slice_insns = JitRegion::compute_max_slice_insns(
                &func,
                &exits,
                &edge_exits,
                !callout_boundaries.is_empty(),
            );
            #[cfg(target_arch = "aarch64")]
            let max_slice_insns =
                JitRegion::compute_max_slice_insns(&func, &exits, &edge_exits, false);
            #[cfg(target_arch = "x86_64")]
            let native_block_pcs = JitRegion::collect_native_block_pcs(&func, &exits);
            #[cfg(target_arch = "x86_64")]
            let has_budgeted_edges = !edge_exits.is_empty();
            #[cfg(target_arch = "x86_64")]
            let ops_use_cr8 = func
                .blocks
                .iter()
                .filter(|b| !exits.contains_key(&b.id))
                .any(|b| {
                    b.ops.iter().any(|op| {
                        matches!(
                            op.kind,
                            OpKind::X86ReadControl { .. } | OpKind::X86WriteControl { .. }
                        )
                    })
                });
            #[cfg(target_arch = "x86_64")]
            let uses_cr8 = !callout_boundaries.is_empty() || uses_fallback_insns || ops_use_cr8;
            #[cfg(target_arch = "x86_64")]
            let ops_use_system_state = ops_use_cr8
                || func
                    .blocks
                    .iter()
                    .filter(|b| !exits.contains_key(&b.id))
                    .any(|b| {
                        b.ops.iter().any(|op| {
                            !matches!(
                                op.kind,
                                OpKind::Add { .. }
                                    | OpKind::Sub { .. }
                                    | OpKind::MulU { .. }
                                    | OpKind::MulS { .. }
                                    | OpKind::DivU { .. }
                                    | OpKind::DivS { .. }
                                    | OpKind::Neg { .. }
                                    | OpKind::Adc { .. }
                                    | OpKind::Sbb { .. }
                                    | OpKind::Inc { .. }
                                    | OpKind::Dec { .. }
                                    | OpKind::And { .. }
                                    | OpKind::Or { .. }
                                    | OpKind::Xor { .. }
                                    | OpKind::Not { .. }
                                    | OpKind::Shl { .. }
                                    | OpKind::Shr { .. }
                                    | OpKind::Sar { .. }
                                    | OpKind::Rol { .. }
                                    | OpKind::Ror { .. }
                                    | OpKind::Rcl { .. }
                                    | OpKind::Rcr { .. }
                                    | OpKind::Shld { .. }
                                    | OpKind::Shrd { .. }
                                    | OpKind::Cmp { .. }
                                    | OpKind::Test { .. }
                                    | OpKind::TestCondition { .. }
                                    | OpKind::Mov { .. }
                                    | OpKind::CMove { .. }
                                    | OpKind::Select { .. }
                                    | OpKind::SetCC { .. }
                                    | OpKind::ZeroExtend { .. }
                                    | OpKind::SignExtend { .. }
                                    | OpKind::Truncate { .. }
                                    | OpKind::Cwd { .. }
                                    | OpKind::Bswap { .. }
                                    | OpKind::Rbit { .. }
                                    | OpKind::Crc32C { .. }
                                    | OpKind::Bt { .. }
                                    | OpKind::Bts { .. }
                                    | OpKind::Btr { .. }
                                    | OpKind::Btc { .. }
                                    | OpKind::Bsf { .. }
                                    | OpKind::Bsr { .. }
                                    | OpKind::Popcnt { .. }
                                    | OpKind::Clz { .. }
                                    | OpKind::Ctz { .. }
                                    | OpKind::Lea { .. }
                                    | OpKind::X86Lea { .. }
                                    | OpKind::Load { .. }
                                    | OpKind::Store { .. }
                                    | OpKind::Xchg { .. }
                                    | OpKind::AtomicRmw { .. }
                                    | OpKind::Cas { .. }
                                    | OpKind::Fence { .. }
                                    | OpKind::Nop
                                    | OpKind::SpinHint
                                    | OpKind::X86Xadd(..)
                                    | OpKind::X86Cmpxchg(..)
                                    | OpKind::X86Cmpxchg8b16b { .. }
                                    | OpKind::X86CheckAlignment { .. }
                                    | OpKind::X86CheckAlignmentAc { .. }
                                    | OpKind::X86String { .. }
                                    | OpKind::X86Leave { .. }
                                    | OpKind::X86Adx { .. }
                                    | OpKind::X86Count { .. }
                                    | OpKind::X86Bls { .. }
                            )
                        })
                    });
            #[cfg(target_arch = "x86_64")]
            let mutates_paging_controls = func
                .blocks
                .iter()
                .filter(|b| !exits.contains_key(&b.id))
                .any(|b| {
                    b.ops.iter().any(|op| {
                        matches!(
                            op.kind,
                            OpKind::SetAC { .. }
                                | OpKind::WriteFlags { .. }
                                | OpKind::X86StackFlags(..)
                                | OpKind::X86Pkru { write: true, .. }
                                | OpKind::X86WriteControl { .. }
                                | OpKind::X86Lmsw(..)
                                | OpKind::X86Msr(..)
                                | OpKind::X86FarJump(..)
                                | OpKind::X86FarCall(..)
                                | OpKind::X86FarReturn(..)
                                | OpKind::X86FastSystemTransfer(..)
                        )
                    })
                });
            #[cfg(target_arch = "x86_64")]
            let uses_system_state = uses_cr8 || ops_use_system_state;
            #[cfg(target_arch = "x86_64")]
            let scalar_call_chainable = !uses_vector
                && !uses_xmm_state
                && !uses_mxcsr_state
                && !uses_mmx
                && !uses_x87_tag_state
                && !uses_x87_environment_state
                && !uses_fallback_insns
                && !ops_use_system_state
                && !uses_io
                && !mutates_paging_controls
                && vsib_instructions.is_empty();
            #[cfg(target_arch = "x86_64")]
            let fast_chainable = scalar_call_chainable && callout_boundaries.is_empty();
            lowerer.set_native_exits(exits);
            lowerer.set_native_exit_edges(edge_exits);
            #[cfg(target_arch = "x86_64")]
            lowerer.set_budgeted_native_exit_edges(has_budgeted_edges);
            #[cfg(target_arch = "x86_64")]
            if allow_mem {
                lowerer.set_mem_helpers(true);
                lowerer.set_preserve_vector_mem_helpers(uses_vector && uses_mem_helpers);
            }
            #[cfg(target_arch = "x86_64")]
            if cm {
                // Lower CALL terminators as runtime call-outs (rax_jit_call).
                lowerer.set_call_helpers(true);
                lowerer.set_preserve_vector_call_helpers(uses_vector);
            }
            #[cfg(target_arch = "aarch64")]
            let lowered = lowerer.lower_function(&func);
            #[cfg(target_arch = "x86_64")]
            let lowered = lowerer.lower_function_with_analysis(&func, block_analyses);
            let res = match lowered {
                Ok(r) if r.relocations.is_empty() => r,
                Ok(r) => {
                    if jit_bail_log() {
                        eprintln!(
                            "[JIT-BAIL] relocs:{} @ {:#x} (call={cm})",
                            r.relocations.len(),
                            entry
                        );
                    }
                    continue 'modes;
                }
                Err(e) => {
                    if jit_bail_log() {
                        eprintln!("[JIT-BAIL] lower-err:{e:?} @ {entry:#x} (call={cm})");
                    }
                    continue 'modes;
                }
            };
            let code = match lowerer.finalize() {
                Ok(c) => c,
                Err(_) => continue 'modes,
            };
            let exec = match ExecMem::new(&code) {
                Ok(m) => m,
                Err(_) => continue 'modes,
            };
            return Ok(Some(JitRegion {
                exec,
                entry_offset: res.entry_offset,
                source_pages: source_pages.clone(),
                end_rip: entry.saturating_add(bytes.len() as u64),
                max_slice_insns,
                #[cfg(target_arch = "x86_64")]
                native_block_pcs,
                #[cfg(target_arch = "x86_64")]
                vsib_instructions,
                #[cfg(target_arch = "x86_64")]
                uses_vector,
                #[cfg(target_arch = "x86_64")]
                uses_xmm_state,
                #[cfg(target_arch = "x86_64")]
                uses_mxcsr_state,
                #[cfg(target_arch = "x86_64")]
                sse_xmm16_vector_state,
                #[cfg(target_arch = "x86_64")]
                avx_ymm16_vector_state,
                #[cfg(target_arch = "x86_64")]
                narrow_vector_opmasks,
                #[cfg(target_arch = "x86_64")]
                uses_mmx,
                #[cfg(target_arch = "x86_64")]
                uses_x87_tag_state,
                #[cfg(target_arch = "x86_64")]
                uses_x87_environment_state,
                #[cfg(target_arch = "x86_64")]
                uses_timestamp,
                #[cfg(target_arch = "x86_64")]
                uses_io,
                #[cfg(target_arch = "x86_64")]
                yielded_backward_exit_pcs,
                #[cfg(target_arch = "x86_64")]
                callout_boundaries,
                #[cfg(target_arch = "x86_64")]
                uses_fallback_insns,
                #[cfg(target_arch = "x86_64")]
                has_dynamic_terminal: cfg.has_native_terminal,
                #[cfg(target_arch = "x86_64")]
                uses_system_state,
                #[cfg(target_arch = "x86_64")]
                uses_cr8,
                #[cfg(target_arch = "x86_64")]
                mutates_paging_controls,
                #[cfg(target_arch = "x86_64")]
                fast_chainable,
                #[cfg(target_arch = "x86_64")]
                scalar_call_chainable,
                #[cfg(target_arch = "x86_64")]
                exec_valid_gen: std::sync::atomic::AtomicU64::new(0),
                #[cfg(target_arch = "x86_64")]
                exec_valid_cr3: std::sync::atomic::AtomicU64::new(0),
                #[cfg(target_arch = "x86_64")]
                exec_valid_ctx: std::sync::atomic::AtomicU64::new(0),
                #[cfg(target_arch = "x86_64")]
                marked_code_epoch: std::sync::atomic::AtomicU64::new(0),
            }));
        }
        Ok(None)
    }
}
