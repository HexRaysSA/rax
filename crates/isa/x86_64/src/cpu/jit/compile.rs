//! Compilation of a guest region: bounded code window, lift, optimization and
//! lowering.

use super::JitRegion;
#[cfg(target_arch = "x86_64")]
use super::{
    admission::{AdmittedRegion, NativeAdmission, has_native_entry},
    decoded::Decoder,
    diagnostics::jit_bail_log,
    frontier::FrontierPolicy,
    source::RegionSource,
    state::{is_computation, is_independent_of_vectors, is_kernel_control, is_serializing},
};
use crate::cpu::X86_64Vcpu;
use rax_core::error::Result;
#[cfg(target_arch = "x86_64")]
use rax_smir::{ir::SmirFunction, lift::x86_64::X86LiftMode};
#[cfg(target_arch = "x86_64")]
use rax_smir_x86_64::lower::SparedRegisters;
#[cfg(target_arch = "x86_64")]
use std::collections::HashSet;

/// Maximum guest-code prefix examined for one JIT region and retained for an
/// exact ineligibility memo. At 4096 B, every region spans at most two 4 KiB
/// virtual pages, keeping conservative page-level SMC overlap tests exact.
pub(in crate::cpu) const JIT_LIFT_WINDOW: usize = 4096;

#[cfg(all(test, target_arch = "x86_64"))]
thread_local! {
    static ALWAYS_OPTIMIZED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ALWAYS_SPARED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SPARED_REGIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Run `test`, whose regions keep registers in the state wherever that is possible.
/// Also returns how many of them do.
#[cfg(all(test, target_arch = "x86_64"))]
pub(super) fn with_spared_registers<T>(test: impl FnOnce() -> T) -> (T, u64) {
    let before = ALWAYS_SPARED.replace(true);
    let regions = SPARED_REGIONS.get();
    let result = test();
    ALWAYS_SPARED.set(before);
    (result, SPARED_REGIONS.get() - regions)
}

/// When a region of a guest without APX keeps registers in the state.
#[cfg(target_arch = "x86_64")]
fn sparing() -> SparedRegisters {
    #[cfg(test)]
    if ALWAYS_SPARED.get() {
        return SparedRegisters::Always;
    }
    SparedRegisters::IfUseful
}

/// Run `test`, which optimizes every region before the lowerer sees it.
#[cfg(all(test, target_arch = "x86_64"))]
pub(super) fn with_optimized_regions<T>(test: impl FnOnce() -> T) -> T {
    let before = ALWAYS_OPTIMIZED.replace(true);
    let result = test();
    ALWAYS_OPTIMIZED.set(before);
    result
}

/// Whether no region is lowered as the lifter made it.
#[cfg(target_arch = "x86_64")]
fn is_always_optimized() -> bool {
    #[cfg(test)]
    return ALWAYS_OPTIMIZED.get();
    #[cfg(not(test))]
    return false;
}

/// Lowerings of one graph that may fail on a single block before the graph is
/// given up. Every failure costs one more pass over the region.
#[cfg(target_arch = "x86_64")]
const MAX_LOWERING_FAILURES: usize = 8;

/// Block that keeps a lowering from producing runnable code: the one that the
/// lowerer refused, or the one that holds the first unresolved relocation.
#[cfg(target_arch = "x86_64")]
fn refused_block(
    lowerer: &rax_smir_x86_64::lower::X86_64Lowerer,
    lowered: &std::result::Result<rax_smir::lower::LowerResult, rax_smir::lower::LowerError>,
) -> Option<rax_smir::ir::types::BlockId> {
    let result = match lowered {
        Ok(result) => result,
        Err(_) => return lowerer.refused_block(),
    };
    let relocation = result.relocations.first()?;
    result
        .block_offsets
        .iter()
        .filter(|&(_, &offset)| offset <= relocation.offset)
        .max_by_key(|&(_, &offset)| offset)
        .map(|(&block, _)| block)
}

/// Rewrite the vector instructions of `func` into the forms that the byte
/// classifiers of the host lowerer read.
///
/// Without APX, an instruction with REX2 raises #UD and stays as it is. With it,
/// the check in front of the instruction is dropped, because the key of a region
/// contains the extensions of the CPU.
#[cfg(target_arch = "x86_64")]
fn canonicalize_simd(func: &mut SmirFunction, mode: X86LiftMode, has_apx: bool) {
    let mut unguarded = HashSet::new();
    for (&key, instruction) in &mut func.x86_instruction_bytes {
        let is_rex2 = mode == X86LiftMode::Mode64 && instruction.is_rex2_simd();
        if is_rex2 && !has_apx {
            continue;
        }
        if is_rex2 {
            unguarded.insert(key);
        }
        if let Some(canonical) = instruction.simd_canonical(mode) {
            *instruction = canonical;
        }
    }
    if unguarded.is_empty() {
        return;
    }
    for block in &mut func.blocks {
        let id = block.id;
        block
            .ops
            .retain(|op| !op.is_x86_apx_guard() || !unguarded.contains(&(id, op.guest_pc)));
    }
}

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
        self.jit_compile_region_with_options(yield_backward_edges, self.jit_call, None)
    }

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

    /// Compile a region with explicit control over yielding backward edges and
    /// `lift-through-calls` admission. Bounded execution loops pass
    /// `allow_call = false` so they never compile unrunnable `max_slice_insns = None`
    /// call-through regions.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) fn jit_compile_region_with_options(
        &mut self,
        yield_backward_edges: bool,
        allow_call: bool,
        snapshot: Option<&[u8]>,
    ) -> Result<Option<JitRegion>> {
        use rax_smir::ir::ops::OpKind;
        use rax_smir::ir::types::{BlockId, SourceArch};
        use rax_smir::lift::LiftContext;
        use rax_smir::lift::x86_64::X86_64Lifter;
        use rax_smir::lower::SmirLowerer;
        use rax_smir::optimize::{OptLevel, RegionContract, optimize_region};
        use rax_smir::runtime::ExecMem;
        use rax_smir_x86_64::admission::{
            X86VectorStateMode, uses_x86_mxcsr_state_excluding, uses_x86_native_mmx_excluding,
            uses_x86_x87_environment_state_excluding, uses_x86_x87_tag_state_excluding,
            uses_x86_xmm_state_excluding,
        };
        use rax_smir_x86_64::host::{WithoutAvx512, has_avx512};
        use rax_smir_x86_64::lower::{
            X86_64Lowerer, X86HostScalarCaps, X86VectorFrame, x86_calls_can_end_region,
        };
        use std::borrow::Cow;
        use std::collections::{HashMap, VecDeque};

        let started = self.jit_timer();
        let lift_mode = self.jit_execution_mode();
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
            // An instruction with a byte behind the limit raises #GP(0).
            let segment_rem = (self.code_limit() + 1).saturating_sub(entry) as usize;
            max_win = max_win.min(lin_rem).min(segment_rem);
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
            &bytes[..bytes.len().min(max_win)]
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
        // `Terminator::Call` and stay fault-precise. A call pushes its return
        // address, so a register-only region ends in front of it.
        // A caller that admits no callouts still takes a region that ends at its
        // calls.
        let want_call = (allow_call || self.jit_chained_calls) && self.jit_call && self.jit_mem;
        #[cfg(target_arch = "x86_64")]
        let native_near_ret = yield_backward_edges && self.jit_mem;
        let segmented_addressing = self.jit_needs_segmented_addressing();
        let stack_width_16 = !self.sregs.cs.l && !self.sregs.ss.db;
        let modes: &[bool] = if want_call { &[true, false] } else { &[false] };
        // Lower the graph of the lifter first. It has the precise CFG of
        // instructions that native admission needs, its blocks exchange values
        // through guest registers only, so the region can end at its calls, and
        // the lowerer turns the operations of one instruction into one
        // instruction of the host. The optimizer takes them apart, so its graph
        // is the second chance when the first one cannot be admitted.
        let no_opt = std::env::var_os("RAX_JIT_NO_OPT").is_some();
        let levels: &[bool] = if no_opt {
            &[false]
        } else if is_always_optimized() {
            &[true]
        } else {
            &[false, true]
        };
        let is_long_mode = self.sregs.cs.l;
        #[cfg(target_arch = "x86_64")]
        let jit_mem = self.jit_mem;
        let policy = |cm, yield_backward_edges| FrontierPolicy {
            lift_through_calls: cm,
            yield_backward_edges,
            #[cfg(target_arch = "x86_64")]
            native_near_ret,
            #[cfg(target_arch = "x86_64")]
            lift_mode,
        };
        let lift = |cm| {
            let mut lifter = X86_64Lifter::strict();
            lifter.set_mode(lift_mode);
            lifter.set_segmented_addressing(segmented_addressing);
            lifter.set_stack_width_16(stack_width_16);
            lifter.set_interpreter_frontiers(true);
            lifter.set_instruction_retirement(true);
            lifter.set_x87_availability_checks(true);
            lifter.set_sse_alignment_checks(true);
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
            let end_rip = JitRegion::end_of_code(&func, entry);
            let source = RegionSource::collect(&func, cs_base, !is_long_mode, &source_pages);
            #[cfg(target_arch = "x86_64")]
            canonicalize_simd(&mut func, lift_mode, self.apx_enabled());
            // A loop without a frontier returns on its backward edges, whether
            // or not the caller asked for that. The optimizer keeps the flags
            // alive on yielding edges, so it has to know.
            func.attrs.yield_backward_edges = yield_backward_edges
                || !self
                    .jit_region_cfg(&func, policy(cm, false), &HashMap::new())
                    .has_way_out();
            // A refused or faulting access hands the CPU back at its own RIP,
            // with every register and flag that the code before it defined.
            func.attrs.precise_memory_exits = true;
            Some((func, source_pages, source, end_rip))
        };

        let mut lifted = None;
        // Each attempt names the blocks that an earlier lowering of the same
        // graph refused. They run as callouts or end the region.
        let mut attempts: VecDeque<_> = modes
            .iter()
            .flat_map(|&cm| {
                levels
                    .iter()
                    .map(move |&optimize| (cm, optimize, HashSet::<BlockId>::new()))
            })
            .collect();
        // Whether a region can use the host registers of guest registers that it
        // does not name.
        #[cfg(target_arch = "x86_64")]
        let mut can_borrow = true;
        #[cfg(target_arch = "x86_64")]
        let mut without_avx512 = None;
        'modes: while let Some((cm, optimize, lowering_failures)) = attempts.pop_front() {
            if lifted.as_ref().is_none_or(|(policy, _)| *policy != cm) {
                lifted = Some((cm, lift(cm)));
            }
            let Some((base, ..)) = lifted.as_ref().and_then(|(_, graph)| graph.as_ref()) else {
                continue 'modes;
            };
            // The strict mode has no split blocks, which replace AVX-512.
            #[cfg(target_arch = "x86_64")]
            let can_avoid_avx512 =
                without_avx512.is_none() && has_avx512() && !self.jit_strict_host;
            #[cfg(target_arch = "x86_64")]
            if can_avoid_avx512 && !X86_64Lowerer::prefers_avx512(base) {
                without_avx512 = Some(WithoutAvx512::enter());
            }
            // Optimize across instruction boundaries as before, then restore
            // the original dynamic retirement CFG. Keeping the exact original
            // graph includes NOPs and merged branches whose semantic ops vanish.
            let original = optimize.then_some(base);
            let func = if optimize {
                let mut optimized = base.clone();
                optimized.attrs.x86_instruction_retirement = false;
                let contract = RegionContract {
                    single_entry: true,
                    ..RegionContract::default()
                };
                optimize_region(&mut optimized, OptLevel::O2, &contract);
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

            let policy = policy(cm, base.attrs.yield_backward_edges);
            let cfg = self.jit_region_cfg(&func, policy, &HashMap::new());
            if !has_native_entry(&func, &cfg, entry, cm) {
                continue 'modes;
            }
            let allow_mem = self.jit_mem;
            #[cfg(target_arch = "x86_64")]
            let admitted =
                self.jit_admit_region(&func, original, cfg, policy, entry, &lowering_failures);
            // A call of the interpreter would save all AVX-512 registers, and
            // the code for AVX2 has native forms that the usual lowerers lack.
            #[cfg(target_arch = "x86_64")]
            if can_avoid_avx512
                && without_avx512.is_none()
                && admitted
                    .as_ref()
                    .is_none_or(|region| !region.fallback_blocks.is_empty())
            {
                without_avx512 = Some(WithoutAvx512::enter());
                attempts.push_front((cm, optimize, HashSet::new()));
                continue 'modes;
            }
            #[cfg(target_arch = "x86_64")]
            let Some(AdmittedRegion {
                func,
                cfg,
                staged_blocks,
                split_blocks,
                mut fallback_blocks,
                effective_exits,
                native:
                    NativeAdmission {
                        uses_vector,
                        vector_mode,
                        vsib_instructions,
                        block_analyses,
                    },
                #[cfg(test)]
                refusals,
            }) = admitted
            else {
                continue 'modes;
            };
            let exits = cfg.exits;
            let edge_exits = cfg.edge_exits;
            #[cfg(target_arch = "x86_64")]
            let yielded_backward_exit_pcs = cfg.yielded_backward_exit_pcs;
            #[cfg(target_arch = "x86_64")]
            let mut callout_boundaries = cfg.callout_boundaries;
            #[cfg(target_arch = "x86_64")]
            let decoder = Decoder::new(self, entry, bytes);
            #[cfg(target_arch = "x86_64")]
            for block in fallback_blocks.values_mut() {
                block.decoded = decoder.address(block.guest_pc).unwrap_or(0);
            }
            #[cfg(all(test, target_arch = "x86_64"))]
            let profile = {
                let ends = exits.values().copied();
                let ends = ends
                    .filter(|&pc| decoder.runs_between_regions(pc))
                    .collect();
                super::profile::RegionProfile::new(func, &exits, &fallback_blocks, ends, refusals)
            };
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
            lowerer.set_staged_blocks(staged_blocks);
            #[cfg(target_arch = "x86_64")]
            lowerer.set_split_blocks(split_blocks.clone());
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
            lowerer.set_mmx_frame(uses_mmx);
            #[cfg(target_arch = "x86_64")]
            lowerer.set_preserve_vector_system_helpers(uses_vector);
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
            let ops_use_system_state = ops_use_cr8
                || func
                    .blocks
                    .iter()
                    .filter(|b| !exits.contains_key(&b.id))
                    .flat_map(|b| &b.ops)
                    .any(|op| !is_computation(&op.kind) && !is_kernel_control(&op.kind));
            #[cfg(target_arch = "x86_64")]
            let has_kernel_controls = func
                .blocks
                .iter()
                .filter(|b| !exits.contains_key(&b.id))
                .flat_map(|b| &b.ops)
                .any(|op| is_kernel_control(&op.kind));
            #[cfg(target_arch = "x86_64")]
            let serializes = func
                .blocks
                .iter()
                .filter(|b| !exits.contains_key(&b.id))
                .flat_map(|b| &b.ops)
                .any(|op| is_serializing(&op.kind));
            #[cfg(target_arch = "x86_64")]
            let scalar_call_chainable = !uses_vector
                && !uses_xmm_state
                && !uses_mxcsr_state
                && !uses_mmx
                && !uses_x87_tag_state
                && !uses_x87_environment_state
                && !uses_fallback_insns
                && !ops_use_system_state
                && !has_kernel_controls
                && !uses_io
                && vsib_instructions.is_empty();
            #[cfg(target_arch = "x86_64")]
            let ends_at_calls = self.jit_chained_calls
                && !callout_boundaries.is_empty()
                && x86_calls_can_end_region(func, &exits);
            #[cfg(target_arch = "x86_64")]
            if ends_at_calls {
                callout_boundaries.clear();
            } else if !allow_call && !callout_boundaries.is_empty() {
                continue 'modes;
            }
            #[cfg(target_arch = "x86_64")]
            let has_callouts = !callout_boundaries.is_empty();
            #[cfg(target_arch = "x86_64")]
            let uses_cr8 = has_callouts || uses_fallback_insns || ops_use_cr8;
            #[cfg(target_arch = "x86_64")]
            let uses_system_state = uses_cr8 || ops_use_system_state;
            #[cfg(target_arch = "x86_64")]
            let max_slice_insns =
                JitRegion::compute_max_slice_insns(&func, &exits, &edge_exits, has_callouts);
            #[cfg(target_arch = "x86_64")]
            let fast_chainable = !has_callouts;
            #[cfg(target_arch = "x86_64")]
            lowerer.set_native_chaining(fast_chainable && self.jit_chained_calls);
            #[cfg(target_arch = "x86_64")]
            let vector_frame = (fast_chainable && self.jit_chained_calls && uses_vector)
                .then(|| {
                    let has_zmm = !sse_xmm16_vector_state && !avx_ymm16_vector_state;
                    let is_scalar = is_independent_of_vectors;
                    X86VectorFrame::of(func, &exits, &split_blocks, is_scalar, has_zmm)
                })
                .flatten();
            #[cfg(target_arch = "x86_64")]
            let has_vector_frame = vector_frame.is_some();
            #[cfg(target_arch = "x86_64")]
            lowerer.set_vector_frame(vector_frame);
            lowerer.set_native_exits(exits);
            lowerer.set_native_exit_edges(edge_exits);
            #[cfg(target_arch = "x86_64")]
            lowerer.set_budgeted_native_exit_edges(has_budgeted_edges);
            #[cfg(target_arch = "x86_64")]
            lowerer.set_mem_helpers(allow_mem);
            // Without a callout, no helper of such a region executes another guest
            // instruction.
            #[cfg(target_arch = "x86_64")]
            lowerer.set_borrowed_registers(fast_chainable && can_borrow && !uses_fallback_insns);
            #[cfg(target_arch = "x86_64")]
            if !self.has_upper_registers() {
                lowerer.set_spared_registers(sparing());
            }
            // Rust callbacks may clobber every host vector register. x87
            // arithmetic, atomics and cache control call them as well, also
            // without a guest-memory operand.
            #[cfg(target_arch = "x86_64")]
            lowerer.set_preserve_vector_mem_helpers(uses_vector);
            #[cfg(target_arch = "x86_64")]
            if cm {
                // Lower CALL terminators as runtime call-outs (rax_jit_call), or
                // as the end of the region.
                lowerer.set_call_helpers(true);
                lowerer.set_chained_calls(ends_at_calls);
                lowerer.set_preserve_vector_call_helpers(uses_vector);
            }
            #[cfg(target_arch = "x86_64")]
            let lowered = lowerer.lower_function_with_analysis(func, block_analyses);
            #[cfg(target_arch = "x86_64")]
            if lowered.is_err() && lowerer.borrowed_registers() > 0 {
                // An operation can lack the registers.
                can_borrow = false;
                attempts.push_front((cm, optimize, lowering_failures));
                continue 'modes;
            }
            #[cfg(target_arch = "x86_64")]
            if let Some(block) = refused_block(&lowerer, &lowered)
                && !lowering_failures.contains(&block)
                && lowering_failures.len() < MAX_LOWERING_FAILURES
            {
                if jit_bail_log() {
                    eprintln!(
                        "[JIT-BAIL] lower-block:{:?} @ {entry:#x} (call={cm})",
                        lowered.err()
                    );
                }
                let mut failures = lowering_failures;
                failures.insert(block);
                attempts.push_front((cm, optimize, failures));
                continue 'modes;
            }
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
            #[cfg(all(test, target_arch = "x86_64"))]
            SPARED_REGIONS.set(SPARED_REGIONS.get() + u64::from(lowerer.spared_registers() != 0));
            let code = match lowerer.finalize() {
                Ok(c) => c,
                Err(_) => continue 'modes,
            };
            let exec = match ExecMem::new(&code) {
                Ok(m) => m,
                Err(_) => continue 'modes,
            };
            let Some((_, Some((_, source_pages, source, end_rip)))) = lifted else {
                continue 'modes;
            };
            #[cfg(target_arch = "x86_64")]
            let decoded_calls = decoder.into_calls();
            if let Some(started) = started {
                self.jit_count_region(source.len(), code.len(), started.elapsed());
            }
            return Ok(Some(JitRegion {
                exec,
                entry_offset: res.entry_offset,
                source_frames: self.jit_source_frames(&source_pages),
                source_pages,
                source,
                end_rip,
                code_limit: self.code_limit(),
                max_slice_insns,
                #[cfg(target_arch = "x86_64")]
                native_block_pcs,
                #[cfg(target_arch = "x86_64")]
                continuation_entries: lowerer.continuation_entries().to_vec(),
                #[cfg(target_arch = "x86_64")]
                linked_entry: lowerer.linked_entry(),
                #[cfg(target_arch = "x86_64")]
                _decoded_calls: decoded_calls,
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
                has_vector_frame,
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
                has_dynamic_terminal: cfg.has_native_terminal || ends_at_calls,
                #[cfg(target_arch = "x86_64")]
                uses_system_state,
                #[cfg(target_arch = "x86_64")]
                uses_cr8,
                #[cfg(target_arch = "x86_64")]
                serializes,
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
                #[cfg(all(test, target_arch = "x86_64"))]
                profile: profile.with_helpers(lowerer.helper_blocks()),
            }));
        }
        Ok(None)
    }
}
