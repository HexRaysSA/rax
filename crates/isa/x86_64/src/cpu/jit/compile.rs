//! Compilation of a guest region: bounded code window, lift, optimization,
//! lowering and the reusable translations.

use super::JitRegion;
use super::admission::has_native_entry;
#[cfg(target_arch = "x86_64")]
use super::admission::{AdmittedRegion, NativeAdmission};
#[cfg(target_arch = "x86_64")]
use super::control_transfer::jit_call_target_uses_mem_helper;
use super::diagnostics::jit_bail_log;
use super::frontier::FrontierPolicy;
use crate::cpu::X86_64Vcpu;
use rax_core::error::Result;

/// Maximum guest-code prefix examined for one JIT region and retained for an
/// exact ineligibility memo. At 4096 B, every region spans at most two 4 KiB
/// virtual pages, keeping conservative page-level SMC overlap tests exact.
pub(in crate::cpu) const JIT_LIFT_WINDOW: usize = 4096;

impl X86_64Vcpu {
    /// Compile the hot region at the current RIP into a native [`JitRegion`], or
    /// return `Ok(None)` if it is ineligible (see [`Self::jit_try_block`] for the
    /// eligibility rules). This is the cacheable half — the returned region is
    /// register-state-independent and may be re-run for any later entry to the
    /// same RIP (until the underlying guest code changes; see SMC invalidation).
    pub(crate) fn jit_compile_region(&mut self) -> Result<Option<JitRegion>> {
        if self.jit_disabled_for_debugger() {
            return Ok(None);
        }

        self.jit_compile_region_with_edge_exits(false)
    }

    /// Read the largest contiguous guest-code prefix, up to `max_len`, that is
    /// currently accessible. JIT compilation must not require an entire fixed
    /// lookahead window to be mapped: the lifter can terminate at the readable
    /// boundary and return to the interpreter there.
    ///
    /// Guest prefix readability is monotonic in `len`, so binary search needs
    /// O(log(max_len)) MMU probes and retains the bytes from the largest
    /// successful probe without an additional read.
    pub(super) fn jit_read_lift_window(&mut self, entry: u64, max_len: usize) -> Option<Vec<u8>> {
        let mut readable = 0usize;
        let mut unreadable = max_len;
        let mut best = None;

        // Compilation lookahead is not a retired guest data access. Suppress
        // memory tracing for every probe, as the ordinary instruction-fetch
        // path does around decoder lookahead.
        #[cfg(target_arch = "x86_64")]
        if let Some(bytes) = self.jit_read_plain_lift_window(entry, max_len) {
            return Some(bytes);
        }
        self.mmu.set_fetch_active(true);
        while readable < unreadable {
            let len = readable + (unreadable - readable).div_ceil(2);
            match self.read_bytes(entry, len) {
                Ok(bytes) => {
                    readable = len;
                    best = Some(bytes);
                }
                Err(_) => unreadable = len - 1,
            }
        }
        self.mmu.set_fetch_active(false);

        best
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
        use rax_smir::ir::Terminator;
        #[cfg(target_arch = "x86_64")]
        use rax_smir::ir::ops::OpKind;
        use rax_smir::ir::types::SourceArch;
        use rax_smir::lift::LiftContext;
        use rax_smir::lift::x86_64::X86_64Lifter;
        use rax_smir::lower::SmirLowerer;
        #[cfg(target_arch = "aarch64")]
        use rax_smir::lower::aarch64::Aarch64Lowerer;
        use rax_smir::optimize::{OptLevel, optimize_function};
        use rax_smir::runtime::ExecMem;
        #[cfg(target_arch = "x86_64")]
        use rax_smir_x86_64::admission::{
            X86VectorStateMode, uses_x86_mxcsr_state_excluding, uses_x86_native_mmx_excluding,
            uses_x86_x87_environment_state_excluding, uses_x86_x87_tag_state_excluding,
            uses_x86_xmm_state_excluding, x86_jit_op_uses_mem_helper,
        };
        #[cfg(target_arch = "x86_64")]
        use rax_smir_x86_64::lower::{X86_64Lowerer, X86HostScalarCaps};
        use std::borrow::Cow;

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
        if lift_mode == rax_smir::lift::x86_64::X86LiftMode::Mode16 {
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
            let func = if optimize {
                let mut optimized = base.clone();
                optimized.attrs.x86_instruction_retirement = false;
                optimize_function(&mut optimized, OptLevel::O2);
                if let Err(error) = rax_smir::ir::split_x86_retirement(&mut optimized, base) {
                    if jit_bail_log() {
                        eprintln!("[JIT-BAIL] retirement:{error} @ {entry:#x} (call={cm})");
                    }
                    continue 'modes;
                }
                Cow::Owned(optimized)
            } else {
                Cow::Borrowed(base)
            };

            let policy = FrontierPolicy {
                lift_through_calls: cm,
                yield_backward_edges,
                #[cfg(target_arch = "x86_64")]
                native_near_ret,
                #[cfg(target_arch = "x86_64")]
                lift_mode,
            };
            let cfg = self.jit_region_cfg(&func, policy);
            if !has_native_entry(&func, &cfg, entry, cm) {
                continue 'modes;
            }
            let allow_mem = self.jit_mem;
            #[cfg(target_arch = "x86_64")]
            let Some(AdmittedRegion {
                func,
                cfg,
                fallback_blocks,
                effective_exits,
                native:
                    NativeAdmission {
                        uses_vector,
                        vector_mode,
                        vsib_instructions,
                        block_analyses,
                    },
            }) = self.jit_admit_region(func, original, cfg, policy, entry)
            else {
                continue 'modes;
            };
            #[cfg(target_arch = "aarch64")]
            if !self.jit_admits_region(&func, &cfg.exits, entry) {
                continue 'modes;
            }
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
                rax_smir_x86_64::lower::avx10::X86HostVectorCaps::detect_host(),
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
