//! Compiles the guest code at the PC to a native region.
//!
//! [`super::graph`] collects the instructions that the region contains and
//! builds its SMIR function. This module optimizes the function, lowers it for
//! the host and keeps the result, so that another address space or CPU with the
//! same code in the same frames can use it.

use std::collections::HashSet;
use std::ops::Deref;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use super::graph::{RegionGraph, RegionLimits, discover};
use super::source::RegionSource;
use super::*;
use rax_model_arm::common::features::ArmFeatures;
use rax_model_arm::common::fp_access::FpAccessRequirements;
use rax_smir::hash::FastHashSet;
use rax_smir::ir::types::BlockId;
use rax_smir::lower::SmirLowerer;
use rax_smir::lower::aarch64::A64LinkedRegion;
use rax_smir::optimize::{OptLevel, RegionContract, arrange_blocks, optimize_region};
use rax_smir::runtime::executable_memory::ExecutableMemory;

/// Sizes to try in turn. A region that does not lower at one size is compiled
/// again at the next: the lowerer refuses some functions as a whole, for example
/// when a branch does not reach.
const SIZES: [RegionLimits; 2] = [
    RegionLimits {
        instructions: 512,
        blocks: 128,
    },
    RegionLimits {
        instructions: 64,
        blocks: 16,
    },
];

/// Most instructions of one region, and thus of one pass through it.
pub(super) const LARGEST_REGION: usize = SIZES[0].instructions;

/// Native code for the guest instructions that execution reaches from one
/// address without an indirect branch. Several CPUs may use it, see
/// [`super::translations`].
pub(crate) struct RegionCode {
    pub(crate) exec: ExecutableMemory,
    pub(crate) entry_offset: usize,
    /// Where other regions enter this one, if they can.
    link_offset: Option<usize>,
    pub(crate) entry_pc: u64,
    pub(crate) uses_fp: bool,
    pub(crate) fp_access: FpAccessRequirements,
    /// Native code accesses memory through the SP that it is entered with, which
    /// must be aligned. See [`super::stack`].
    pub(crate) needs_aligned_sp: bool,
    /// Native code writes fields of the CPU, so running the region twice is not
    /// the same as running it once.
    pub(crate) writes_cpu: bool,
    pub(crate) source: RegionSource,
    /// Most instructions that execute between the entry or a loop edge and the
    /// next loop edge or exit. With a loop budget of `remaining /
    /// max_slice_insns`, native code never executes more than `remaining`.
    pub(crate) max_slice_insns: u64,
    /// Address ranges of the native blocks in ascending order.
    pub(crate) block_ranges: Vec<(u64, u64)>,
    /// The accesses that look up their page in the whole TLB, because they change
    /// it most of the time. See [`super::scattered`].
    pub(super) scattered: FastHashSet<u64>,
    pub(crate) has_fallbacks: bool,
    /// Size of the guest and the native code.
    pub(crate) bytes: usize,
}

/// [`RegionCode`] that one CPU runs in one address space.
pub(crate) struct MultiBlockRegion {
    pub(crate) code: Arc<RegionCode>,
    /// Last `Aarch64JitState::mapping_generation` at which `RegionCode::source`
    /// was validated.
    pub(super) validated_generation: AtomicU64,
}

impl Deref for MultiBlockRegion {
    type Target = RegionCode;

    fn deref(&self) -> &RegionCode {
        &self.code
    }
}

impl RegionCode {
    /// Host address where other regions enter this one, if they can.
    #[inline]
    pub(super) fn linked_entry(&self) -> Option<u64> {
        let offset = self.link_offset?;
        Some(self.exec.as_ptr() as u64 + offset as u64)
    }

    /// Number of guest instructions with native code.
    pub(super) fn instruction_count(&self) -> u64 {
        let bytes = |&(start, end): &(u64, u64)| end - start;
        self.block_ranges.iter().map(bytes).sum::<u64>() / 4
    }

    /// Instructions of the block containing `fault_pc` that completed before
    /// that instruction faulted, unless `Aarch64GuestRegs::retired_count`
    /// includes them. The code of a linked region counts them itself, because
    /// native code may have left another region than the one it entered.
    #[inline]
    pub(crate) fn block_prefix_insns(&self, fault_pc: u64) -> u64 {
        if self.link_offset.is_some() {
            return 0;
        }
        self.block_start(fault_pc)
            .map_or(0, |start| (fault_pc - start) / 4)
    }

    /// Address of the native block that contains the instruction at `pc`.
    fn block_start(&self, pc: u64) -> Option<u64> {
        let index = self.block_ranges.partition_point(|&(start, _)| start <= pc);
        let &(start, end) = self.block_ranges.get(index.checked_sub(1)?)?;
        (pc < end).then_some(start)
    }

    /// Whether the code contains the instruction at `pc`, and compares the page
    /// that it accesses with the last one.
    pub(super) fn compares_page_of(&self, pc: u64) -> bool {
        self.block_start(pc).is_some() && !self.scattered.contains(&pc)
    }
}

/// Native code with the offsets of its entries.
struct LoweredCode {
    code: Vec<u8>,
    entry_offset: usize,
    /// `RegionCode::link_offset`.
    link_offset: Option<usize>,
    /// `RegionCode::max_slice_insns`.
    longest_pass: u64,
    /// Whether the code or one of its callbacks needs the vector registers.
    uses_fp: bool,
}

/// What the lowerers need to let other regions continue in the one of `graph`.
fn linked_region(graph: &RegionGraph) -> Option<A64LinkedRegion> {
    Some(A64LinkedRegion {
        entry_pc: graph.function.get_block(graph.function.entry)?.guest_pc,
        longest_pass: graph.longest_pass(),
        needs_aligned_sp: graph.needs_aligned_sp,
        returning_exits: graph.guard_exits.clone(),
        branch_types: graph.branch_types.clone(),
        branch_type_field: graph
            .clears_branch_type
            .then(super::system::branch_type_field),
        // `IC IVAU` waits until the other CPUs left their native code, so an ISB
        // need not look for a request.
        request_checks: Default::default(),
        calls: graph.calls.clone(),
        returns: graph.returns.clone(),
    })
}

/// Lower `graph` for an x86-64 host and a guest with `features`. `has_peers` tells
/// whether other CPUs run on the same memory, and `fpcr` is the FPCR of every
/// entry. The accesses at `scattered` change their page most of the time.
#[cfg(target_arch = "x86_64")]
fn lower_for_host(
    graph: &RegionGraph,
    features: ArmFeatures,
    allow_memory: bool,
    has_peers: bool,
    fpcr: u32,
    scattered: &FastHashSet<u64>,
) -> Option<LoweredCode> {
    use rax_smir::lower::cross::arm::aarch64::x86_64::Aarch64X86_64Lowerer;
    use rax_smir::runtime::admission::is_aarch64_x86_64_native_safe_with_fallbacks;

    let callouts: HashSet<BlockId> = graph.callouts.keys().copied().collect();
    let admitted = is_aarch64_x86_64_native_safe_with_fallbacks(
        &graph.function,
        &graph.exits,
        allow_memory,
        true,
        &callouts,
    );
    if !admitted {
        return None;
    }
    let loop_edges = graph.loop_edges();
    let mut lowerer = Aarch64X86_64Lowerer::new();
    lowerer.set_hot_gpr_cache(true);
    lowerer.set_fast_tlb(true);
    lowerer.set_recent_pages(graph.unchecked_accesses.is_none());
    if let Some(unchecked) = &graph.unchecked_accesses {
        lowerer.set_tagged_memory(unchecked.clone());
    }
    lowerer.set_scattered_accesses(scattered.clone());
    lowerer.set_atomic_helpers(true);
    lowerer.set_atomic_pair_helpers(true);
    lowerer.set_shared_memory(has_peers);
    lowerer.set_single_pairs(has_peers && features.contains(ArmFeatures::LSE2));
    lowerer.set_fpcr(fpcr);
    lowerer.set_native_exits(graph.exits.clone());
    lowerer.set_budgeted_native_exit_edges(!loop_edges.is_empty());
    lowerer.set_native_exit_edges(loop_edges);
    lowerer.set_block_insn_counts(graph.instruction_counts.clone());
    lowerer.set_fallback_blocks(graph.callouts.clone());
    let linked = linked_region(graph)?;
    let longest_pass = linked.longest_pass;
    lowerer.set_linked_region(linked);
    let result = lowerer.lower_function(&graph.function).ok()?;
    if !result.relocations.is_empty() {
        return None;
    }
    Some(LoweredCode {
        code: lowerer.finalize().ok()?,
        entry_offset: result.entry_offset,
        link_offset: lowerer.linked_entry_offset(),
        longest_pass,
        uses_fp: !graph.callouts.is_empty()
            || rax_smir::lower::aarch64::uses_aarch64_fp_trampoline(&graph.function),
    })
}

/// Lower `graph` for an AArch64 host. Exclusive accesses use the monitor of the
/// host if the CPU `has_peers`. The entry loads FPCR. The accesses at `scattered`
/// change their page most of the time. A pair of registers is as atomic as on the
/// host.
#[cfg(target_arch = "aarch64")]
fn lower_for_host(
    graph: &RegionGraph,
    _features: ArmFeatures,
    allow_memory: bool,
    has_peers: bool,
    _fpcr: u32,
    scattered: &FastHashSet<u64>,
) -> Option<LoweredCode> {
    use rax_smir::lower::aarch64::Aarch64Lowerer;
    use rax_smir::runtime::admission::is_aarch64_hybrid_native_safe_excluding;

    let callouts: HashSet<BlockId> = graph.callouts.keys().copied().collect();
    if !is_aarch64_hybrid_native_safe_excluding(
        &graph.function,
        &graph.exits,
        allow_memory,
        &callouts,
    ) {
        return None;
    }
    let loop_edges = graph.loop_edges();
    let mut lowerer = Aarch64Lowerer::new();
    lowerer.set_hybrid_state_regs(true);
    lowerer.set_mem_helpers(allow_memory);
    lowerer.set_fast_tlb(allow_memory);
    lowerer.set_recent_pages(graph.unchecked_accesses.is_none());
    if let Some(unchecked) = &graph.unchecked_accesses {
        lowerer.set_tagged_memory(unchecked.clone());
    }
    lowerer.set_scattered_accesses(scattered.clone());
    lowerer.set_host_monitor(has_peers);
    lowerer.set_atomic_pair_helpers(allow_memory);
    lowerer.set_shared_state_transfer(true);
    lowerer.set_aarch64_control_exits(true);
    lowerer.set_native_exits(graph.exits.clone());
    lowerer.set_budgeted_native_exit_edges(!loop_edges.is_empty());
    lowerer.set_native_exit_edges(loop_edges);
    lowerer.set_block_insn_counts(graph.instruction_counts.clone(), false);
    lowerer.set_fallback_blocks(graph.callouts.clone());
    let linked = linked_region(graph)?;
    let longest_pass = linked.longest_pass;
    lowerer.set_linked_region(linked);
    let result = lowerer.lower_function(&graph.function).ok()?;
    if !result.relocations.is_empty() {
        return None;
    }
    Some(LoweredCode {
        code: lowerer.finalize().ok()?,
        entry_offset: result.entry_offset,
        link_offset: lowerer.linked_entry_offset(),
        longest_pass,
        uses_fp: lowerer.uses_fp_state(),
    })
}

#[cfg(test)]
thread_local! {
    static UNOPTIMIZED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `test`, which compiles its regions like with `RAX_JIT_NO_OPT`.
#[cfg(test)]
pub(super) fn without_optimization<T>(test: impl FnOnce() -> T) -> T {
    let before = UNOPTIMIZED.replace(true);
    let result = test();
    UNOPTIMIZED.set(before);
    result
}

/// Whether regions are lowered as the planner made them.
fn is_unoptimized() -> bool {
    #[cfg(test)]
    if UNOPTIMIZED.get() {
        return true;
    }
    std::env::var_os("RAX_JIT_NO_OPT").is_some()
}

/// Optimize the function of `graph`, unless `RAX_JIT_NO_OPT` is set.
fn optimize(graph: &mut RegionGraph) {
    if is_unoptimized() {
        return;
    }
    let callouts: HashSet<BlockId> = graph.callouts.keys().copied().collect();
    // Native code can stop on a loop edge when its budget is used up.
    let loop_ends: HashSet<BlockId> = graph
        .loop_edges()
        .into_keys()
        .map(|(source, _)| source)
        .collect();
    let contract = RegionContract {
        single_entry: true,
        callouts: Some(&callouts),
        stops_after: Some(&loop_ends),
        keep_blocks: true,
    };
    #[cfg(debug_assertions)]
    let blocks = graph.block_ids();
    optimize_region(&mut graph.function, OptLevel::O2, &contract);
    let calls = &graph.calls;
    arrange_blocks(&mut graph.function, &|block| {
        calls.get(&block).map(|call| call.continuation)
    });
    #[cfg(debug_assertions)]
    assert_eq!(graph.block_ids(), blocks, "the optimizer keeps the blocks");
}

impl AArch64Cpu {
    /// Compile the region that starts at the PC. Returns `None` if native code
    /// cannot start there.
    pub(crate) fn jit_compile_multi_block(&mut self) -> Option<Arc<MultiBlockRegion>> {
        if self.native_code_is_off() || self.aarch32.is_some() || self.il {
            return None;
        }
        let entry = self.pc;
        let mode = self.jit_mode_tag();
        let code = match self.jit_find_translation(entry, mode) {
            Some(code) => {
                self.jit_count(|stats| stats.reused_regions += 1);
                self.jit.executed.insert_ranges(&code.block_ranges);
                code
            }
            None => {
                let code = SIZES
                    .iter()
                    .find_map(|&limits| self.jit_build_region(limits))
                    .map(Arc::new)?;
                self.jit_keep_translation(mode, &code);
                self.jit_count(|stats| {
                    stats.compiled_regions += 1;
                    stats.compiled_instructions += code.instruction_count();
                });
                code
            }
        };
        self.jit_register_source(&code.source);
        Some(Arc::new(MultiBlockRegion {
            code,
            validated_generation: AtomicU64::new(self.jit.mapping_generation(entry)),
        }))
    }

    /// Compile the region at the PC with at most `limits` instructions. Returns
    /// `None` also if other CPUs have changed them in the meantime.
    fn jit_build_region(&mut self, limits: RegionLimits) -> Option<RegionCode> {
        let discovery = discover(self, limits)?;
        let fp_access = discovery.fp_access;
        if !fp_access.permitted(self.fp_access_controls()) {
            return None;
        }
        let allow_memory = discovery.allows_memory();
        let (source, mut graph) = discovery.assemble(limits);
        let has_peers = self.jit_has_peers();
        let features = self.config.features;
        let fpcr = self.native_fpcr() as u32;
        let scattered = self.jit.translations.scattered_in(&graph.block_ranges);
        let (lowered, reopened) = self.jit_with_closed_caches(|| {
            optimize(&mut graph);
            lower_for_host(&graph, features, allow_memory, has_peers, fpcr, &scattered)
        });
        let LoweredCode {
            code,
            entry_offset,
            link_offset,
            longest_pass,
            uses_fp,
        } = lowered?;
        if reopened && !self.jit_source_is_current(&source, true) {
            return None;
        }
        let exec = ExecutableMemory::new(&code).ok()?;
        Some(RegionCode {
            exec,
            entry_offset,
            link_offset,
            entry_pc: self.pc,
            uses_fp,
            fp_access,
            needs_aligned_sp: graph.needs_aligned_sp,
            writes_cpu: graph.writes_cpu,
            max_slice_insns: longest_pass,
            bytes: source.byte_count() + code.len(),
            source,
            has_fallbacks: !graph.callouts.is_empty(),
            block_ranges: graph.block_ranges,
            scattered,
        })
    }

    /// Notice writes to the pages that `source` was read from.
    fn jit_register_source(&mut self, source: &RegionSource) {
        for page in source.physical_pages() {
            self.jit_register_code_page(page);
        }
    }
}
