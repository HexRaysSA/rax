//! Native x86 guest-region metadata shared by compilation and execution.

#[cfg(target_arch = "x86_64")]
mod operations;
#[cfg(all(test, target_arch = "x86_64"))]
mod paging_tests;
#[cfg(target_arch = "x86_64")]
mod transfer;
#[cfg(target_arch = "x86_64")]
mod x87;

use super::X86_64Vcpu;
#[cfg(target_arch = "aarch64")]
use super::aarch64::RegionSource;
#[cfg(target_arch = "x86_64")]
use super::source::RegionSource;
use crate::flags;
#[cfg(target_arch = "x86_64")]
use crate::privilege;
use rax_smir::ir::SmirFunction;

pub(in super::super) use crate::int_hash::{IntMap as JitHashMap, IntSet as JitHashSet};
#[cfg(target_arch = "x86_64")]
pub(super) use operations::{
    can_call_out_of_chain, is_computation, is_independent_of_vectors, is_kernel_control,
    is_segment_load, is_serializing, is_system_query,
};

/// MXCSR exception-mask bits IM..PM (bits 7..=12). Native vector execution
/// cannot translate a host #XM/SIGFPE into the precise guest SMIR exit, so all
/// six classes must remain masked at the native boundary.
#[cfg(target_arch = "x86_64")]
const X86_MXCSR_EXCEPTION_MASKS: u32 = 0x1F80;

#[cfg(target_arch = "x86_64")]
pub(in super::super) fn jit_mxcsr_masks_all_exceptions(mxcsr: u32) -> bool {
    mxcsr & X86_MXCSR_EXCEPTION_MASKS == X86_MXCSR_EXCEPTION_MASKS
}

/// Bit of [`X86_64Vcpu::jit_mode_tag`] for an MXCSR that masks all exceptions.
#[cfg(target_arch = "x86_64")]
pub(in super::super) const JIT_TAG_MXCSR_MASKED: u64 = 1 << 4;

/// RFLAGS fields owned by native execution. Arithmetic operations materialize
/// the six status flags, while CLD/STD commit DF through the GuestRegs shadow.
#[cfg(target_arch = "x86_64")]
pub(in super::super) const X86_NATIVE_RFLAGS_MASK: u64 = crate::flags::bits::CF
    | crate::flags::bits::PF
    | crate::flags::bits::AF
    | crate::flags::bits::ZF
    | crate::flags::bits::SF
    | crate::flags::bits::OF
    | crate::flags::bits::DF;

/// Merge host-safe native RFLAGS, the AC shadow, and virtualized interrupt
/// controls without importing any other host-process flag state.
#[cfg(target_arch = "x86_64")]
pub(in super::super) fn merge_native_rflags(
    prior: u64,
    native: u64,
    ac_flag: bool,
    interrupt_flags: u64,
) -> u64 {
    let interrupt_control = crate::execute::system::X86_INTERRUPT_CONTROL_RFLAGS_MASK;
    (prior & !(X86_NATIVE_RFLAGS_MASK | crate::flags::bits::AC | interrupt_control))
        | (native & X86_NATIVE_RFLAGS_MASK)
        | (interrupt_flags & interrupt_control)
        | if ac_flag { crate::flags::bits::AC } else { 0 }
}

/// Distribute the guest RFLAGS to the words that native code uses.
#[cfg(target_arch = "x86_64")]
pub(in super::super) fn load_native_rflags(gr: &mut rax_smir::abi::x86_64::GuestRegs, rflags: u64) {
    let interrupt_control = crate::execute::system::X86_INTERRUPT_CONTROL_RFLAGS_MASK;
    let alignment_check = crate::flags::bits::AC;
    gr.rflags = rflags & !alignment_check;
    gr.ac_flag = u64::from(rflags & alignment_check != 0);
    gr.interrupt_flags = rflags & interrupt_control;
    gr.fixed_rflags = rflags & !(X86_NATIVE_RFLAGS_MASK | alignment_check | interrupt_control);
}

/// Thread-safe handle to the currently active stack-allocated [`GuestRegs`]
/// frame while a native x86-64 JIT region is executing on the owning thread.
///
/// The pointer is non-null ONLY during synchronous execution of
/// `ExecMem::run_ptr` inside `jit_run_region_native_with_budget` and is always
/// restored to null before returning, so moving `X86_64Vcpu` across threads
/// while idle never transfers a dangling stack pointer.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct ActiveGuestRegsPtr(*mut rax_smir::abi::x86_64::GuestRegs);

#[cfg(target_arch = "x86_64")]
impl Default for ActiveGuestRegsPtr {
    fn default() -> Self {
        Self(std::ptr::null_mut())
    }
}

// SAFETY: `ActiveGuestRegsPtr` is always null whenever `X86_64Vcpu` is not
// actively executing inside `jit_run_region_native_with_budget` on the current
// thread, and `X86_64Vcpu` requires `&mut self` to execute.
#[cfg(target_arch = "x86_64")]
unsafe impl Send for ActiveGuestRegsPtr {}

#[cfg(target_arch = "x86_64")]
impl ActiveGuestRegsPtr {
    #[inline]
    pub(in super::super) fn from_ptr(ptr: *mut rax_smir::abi::x86_64::GuestRegs) -> Self {
        Self(ptr)
    }

    #[inline]
    pub(in super::super) fn as_const_ptr(self) -> *const rax_smir::abi::x86_64::GuestRegs {
        self.0 as *const rax_smir::abi::x86_64::GuestRegs
    }
}

/// A compiled native hot-block region. The lowered code is register-state
/// independent (it marshals guest state in/out per run), so one `JitRegion` is
/// cached by (RIP, mode_tag) and re-run for every later entry to that RIP until
/// an underlying guest source page is written (SMC invalidation).
pub(in super::super) struct JitRegion {
    pub(in super::super) exec: rax_smir::runtime::ExecMem,
    pub(in super::super) entry_offset: usize,
    /// Sorted, deduplicated 4 KiB virtual pages containing every instruction
    /// byte executed by this region. Compilation reads at most 4096 contiguous
    /// bytes, so this is at most two pages. Keeping the complete set
    /// makes execution-time SMC protection independent of prior interpreter
    /// fetches and keeps cache invalidation exact if the lift window changes.
    pub(in super::super) source_pages: Vec<u64>,
    /// RIP behind the last instruction of this region. No instruction of it is
    /// in front of its entry.
    pub(in super::super) end_rip: u64,
    /// The [`X86_64Vcpu::code_limit`] that the native code contains.
    #[cfg(target_arch = "aarch64")]
    pub(in super::super) code_limit: u64,
    /// Exact upper bound on retired guest instructions in one acyclic slice
    /// (before exiting or crossing a `loop_budget`-guarded backward edge).
    /// `None` when the region contains runtime callouts (`rax_jit_call`) or
    /// unyielded internal cycles.
    pub(in super::super) max_slice_insns: Option<u64>,
    /// Sorted, deduplicated guest PCs of all non-exit blocks in this region.
    /// Used by JIT-aware `rax_jit_call` to guarantee a callee region cannot
    /// skip past the caller's `return_pc`.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) native_block_pcs: Vec<u64>,
    /// Guest PC and code offset of the entries behind the guest calls that end
    /// the region.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) continuation_entries: Vec<(u64, usize)>,
    /// Entry for another region, which has allocated the common stack frame.
    #[cfg(target_arch = "aarch64")]
    pub(in super::super) chain_offset: usize,
    /// Descriptors that the native code points to.
    #[cfg(target_arch = "aarch64")]
    pub(in super::super) _helper_ops: Vec<Box<rax_smir::abi::aarch64::x86_guest::X86A64HelperOp>>,
    /// Instructions that the native code hands to the runtime.
    #[cfg(target_arch = "aarch64")]
    pub(in super::super) _decoded_calls: Vec<Box<super::aarch64::DecodedCall>>,
    /// Whether an instruction of the region reads a clock or random numbers.
    #[cfg(all(test, target_arch = "aarch64"))]
    pub(in super::super) uses_timestamp: bool,
    /// Whether an instruction of the region accesses an I/O port.
    #[cfg(all(test, target_arch = "aarch64"))]
    pub(in super::super) uses_io: bool,
    /// Whether the entry trampoline must marshal native vector state.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) uses_vector: bool,
    /// Whether state-backed XMM operations (including helper-backed masked and
    /// SSE4A scalar stores) need vector state copied through `GuestRegs`
    /// without activating the native vector entry bridge.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) uses_xmm_state: bool,
    /// Whether a scalar state-backed operation needs architectural MXCSR
    /// marshalled without activating the native vector entry bridge.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) uses_mxcsr_state: bool,
    /// Whether the baseline SSE2 wrapper marshals XMM0-XMM15 while upper
    /// YMM/ZMM lanes and opmasks remain state-backed (zero host AVX required).
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) sse_xmm16_vector_state: bool,
    /// Whether the AVX-only wrapper marshals YMM0-YMM15 while upper ZMM halves
    /// and opmasks remain state-backed.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) avx_ymm16_vector_state: bool,
    /// Whether the code loads and stores the vector registers itself, so that
    /// its entries expect them in `GuestRegs`.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) has_vector_frame: bool,
    /// Whether vector state can use AVX512F KMOVW while retaining K[63:16] in
    /// memory. False selects the general AVX512BW KMOVQ path.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) narrow_vector_opmasks: bool,
    /// Whether the native entry bridge must marshal MM0-MM7 and enter MMX state.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) uses_mmx: bool,
    /// Whether an x87/MMX state marker reads or commits the guest tag word.
    /// `EMMS` needs this channel without activating MM0-MM7 marshalling.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) uses_x87_tag_state: bool,
    /// Whether a state-backed native x87 operation reads or commits the exact
    /// environment. Real compiled regions also activate the append-only raw
    /// direct-engine payload channel for callout and exit coherence.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) uses_x87_environment_state: bool,
    /// Whether the region reads the real-time guest timestamp counter. Such a
    /// region cannot be replayed bit-for-bit by RAX_JIT_VERIFY because its
    /// interpreter replay necessarily observes a later clock value.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) uses_timestamp: bool,
    /// Whether the region terminates in helper-backed external port I/O.
    /// Verification cannot replay an unserviced external input/output exit.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) uses_io: bool,
    /// Guest PCs used as resume targets by synthesized backward-edge exits.
    /// Verification must observe the actual backward transition to one of
    /// these PCs, rather than stopping at an earlier forward arrival at the
    /// same internal block.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) yielded_backward_exit_pcs: Vec<u64>,
    /// `(call_pc, return_pc)` pairs for near CALLs lowered through the direct
    /// interpreter helper. Verification must ignore any coincidental visit to
    /// the region's final exit PC while such a callee is still active, matching
    /// the helper's own run-until-return contract.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) callout_boundaries: Vec<(u64, u64)>,
    /// Whether the region contains a native dynamic-target terminal (`RET`,
    /// indirect `JMP r/m`, or far/fast system transfer). Under `RAX_JIT_VERIFY`,
    /// a dynamic terminal can jump back to `entry_pc` or an internal block PC,
    /// so replay waits until `insn_count` catches up to the native retirement count.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) has_dynamic_terminal: bool,
    /// Whether the region contains any system/control/MSR/debug/CPUID/extension
    /// op, callout, or fallback instruction that reads or writes cold system
    /// state in `GuestRegs`. When `false`, entry/exit skips marshalling ~35 cold
    /// system registers.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) uses_system_state: bool,
    /// Whether the region can observe or update CR8 / LAPIC task priority.
    /// When `false`, entry/exit skips both `mmu.task_priority()` calls.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) uses_cr8: bool,
    /// Whether the region can mutate paging/protection controls (`CR0`, `CR3`,
    /// `CR4`, `EFER`, or `PKRU`) natively without going through a full callout
    /// boundary. When `true`, the inline TLBs stay off. CLAC and STAC change
    /// between two of them.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) mutates_paging_controls: bool,
    /// Whether the region can run in a chain, where the guest registers stay in
    /// `GuestRegs` between the regions. It has no MMX or I/O operations, no
    /// calls and no gathers. Its only system operations are those of
    /// `is_kernel_control`, `is_system_query` and `is_segment_load`, and its
    /// callouts are those of `can_call_out_of_chain`.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) fast_chainable: bool,
    /// Whether `rax_jit_call` can run the region with the `GuestRegs` of the
    /// caller. The conditions are those of `fast_chainable`, but the region has
    /// no vector, x87 or system code, and guest calls through the same helper
    /// are possible.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) scalar_call_chainable: bool,
    /// Cached `(tlb_generation, cr3, exec_ctx)` tuple under which every page
    /// in `source_pages` was verified execute-accessible. If all of them are
    /// global pages, the generation is that of global pages, and CR3 has no
    /// meaning.
    pub(in super::super) exec_valid_gen: std::sync::atomic::AtomicU64,
    pub(in super::super) exec_valid_cr3: std::sync::atomic::AtomicU64,
    pub(in super::super) exec_valid_ctx: std::sync::atomic::AtomicU64,
    /// Physical pages of `source_pages` that the code was read from. If it is
    /// empty, the next check of the region records them.
    pub(in super::super) source_frames: super::translations::SourceFrames,
    /// Code in `source_pages` that the region was compiled from.
    pub(in super::super) source: RegionSource,
    /// Whether an instruction of the region is a serializing one, so that
    /// stores of the owner have to be visible behind it.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) serializes: bool,
    /// Cached `Mmu::code_page_epoch` under which `source_pages` were marked as
    /// code.
    pub(in super::super) marked_code_epoch: std::sync::atomic::AtomicU64,
    /// Sorted exact source encodings for admitted VSIB instructions. The
    /// verifier validates a partial-lane marker against these bytes and the
    /// independently reconstructed pre-instruction state before replaying it.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) vsib_instructions: Vec<(u64, rax_smir::ir::X86InstructionBytes)>,
    /// Execution class of each source instruction, read by the coverage census.
    #[cfg(test)]
    pub(in super::super) profile: super::profile::RegionProfile,
}

impl JitRegion {
    #[cfg(any(test, target_arch = "x86_64"))]
    pub(in super::super) fn collect_vsib_instructions_excluding(
        func: &SmirFunction,
        excluded: &std::collections::HashMap<rax_smir::ir::types::BlockId, u64>,
    ) -> Option<Vec<(u64, rax_smir::ir::X86InstructionBytes)>> {
        let mut instructions: Vec<_> = func
            .x86_instruction_bytes
            .iter()
            .filter_map(|(&(block, pc), bytes)| {
                (!excluded.contains_key(&block) && bytes.evex_vsib_memory_encoding().is_some())
                    .then_some((pc, *bytes))
            })
            .collect();
        instructions.sort_unstable_by_key(|&(pc, _)| pc);
        if instructions
            .windows(2)
            .any(|pair| pair[0].0 == pair[1].0 && pair[0].1 != pair[1].1)
        {
            return None;
        }
        instructions.dedup();
        Some(instructions)
    }

    #[cfg(target_arch = "x86_64")]
    pub(in super::super) fn uses_io_excluding(
        func: &SmirFunction,
        excluded: &std::collections::HashMap<rax_smir::ir::types::BlockId, u64>,
    ) -> bool {
        func.blocks
            .iter()
            .filter(|block| !excluded.contains_key(&block.id))
            .flat_map(|block| &block.ops)
            .any(|op| {
                matches!(
                    op.kind,
                    rax_smir::ir::ops::OpKind::IoIn { .. }
                        | rax_smir::ir::ops::OpKind::IoOut { .. }
                )
            })
    }

    /// Derive the exact source-page set from pre-optimization instruction
    /// provenance, applying an optional code-segment linear base (`cs_base`)
    /// with 32-bit wrap when `mask32` is true (`!CS.L`). Returning `None` fails
    /// closed for an empty region or an instruction whose inclusive end
    /// overflows the linear-address space. For I retained instructions, sorting
    /// takes O(I log I) time and O(I) space.
    pub(in super::super) fn collect_source_pages_with_base(
        func: &SmirFunction,
        cs_base: u64,
        mask32: bool,
    ) -> Option<Vec<u64>> {
        let mut pages = Vec::new();
        for (&(_, pc), instruction) in &func.x86_instruction_bytes {
            let span = instruction.as_slice().len().checked_sub(1)? as u64;
            let (start, end) = if mask32 {
                let start = cs_base.wrapping_add(pc) & 0xFFFF_FFFF;
                let end = start.checked_add(span).filter(|&e| e <= 0xFFFF_FFFF)?;
                (start, end)
            } else {
                let end = pc.checked_add(span)?;
                (pc, end)
            };
            pages.push(start & !0xFFF);
            pages.push(end & !0xFFF);
        }
        pages.sort_unstable();
        pages.dedup();
        (!pages.is_empty()).then_some(pages)
    }

    /// Whether the region, one of whose entries is within `bounds`, has no
    /// instruction outside of them.
    pub(in super::super) fn is_within(&self, bounds: Option<(u64, u64)>) -> bool {
        // The code in front of an entry behind a call can be out of bounds.
        #[cfg(target_arch = "x86_64")]
        let starts_within = |low| self.native_block_pcs.first().is_none_or(|&pc| pc >= low);
        #[cfg(target_arch = "aarch64")]
        let starts_within = |_| true;
        bounds.is_none_or(|(low, high)| starts_within(low) && self.end_rip <= high)
    }

    /// Whether the native code can run in a code segment with the last offset
    /// `limit`. The region key does not tell on an AArch64 host, and in
    /// compatibility mode it does not on an x86-64 host. There, a limit below
    /// 4 GiB leaves direct branches to the interpreter, so that only the code of
    /// the region itself has to be within the segment.
    pub(super) fn has_code_limit(&self, limit: u64) -> bool {
        #[cfg(target_arch = "aarch64")]
        return self.code_limit == limit;
        #[cfg(target_arch = "x86_64")]
        {
            limit == u64::from(u32::MAX) || self.end_rip <= limit + 1
        }
    }

    /// Value of `GuestRegs::vector_active` that the native code requires.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn vector_state(&self) -> u64 {
        use rax_smir::abi::x86_64::{
            X86_VECTOR_STATE_INACTIVE, X86_VECTOR_STATE_K16, X86_VECTOR_STATE_K64,
            X86_VECTOR_STATE_XMM16, X86_VECTOR_STATE_YMM16,
        };

        if !self.uses_vector || self.has_vector_frame {
            X86_VECTOR_STATE_INACTIVE
        } else if self.sse_xmm16_vector_state {
            X86_VECTOR_STATE_XMM16
        } else if self.avx_ymm16_vector_state {
            X86_VECTOR_STATE_YMM16
        } else if self.narrow_vector_opmasks {
            X86_VECTOR_STATE_K16
        } else {
            X86_VECTOR_STATE_K64
        }
    }

    /// Offset of the code that continues at `rip`, an entry of the region.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) fn entry_offset_at(&self, rip: u64) -> usize {
        self.continuation_entries
            .iter()
            .find(|&&(pc, _)| pc == rip)
            .map_or(self.entry_offset, |&(_, offset)| offset)
    }

    /// RIP behind the last instruction of `func`, which starts at `entry`.
    pub(in super::super) fn end_of_code(func: &SmirFunction, entry: u64) -> u64 {
        let ends = func
            .x86_instruction_bytes
            .iter()
            .map(|(&(_, pc), instruction)| pc.saturating_add(instruction.as_slice().len() as u64));
        ends.fold(entry, u64::max)
    }

    pub(in super::super) fn collect_source_pages(func: &SmirFunction) -> Option<Vec<u64>> {
        Self::collect_source_pages_with_base(func, 0, false)
    }

    /// Collect sorted, deduplicated guest PCs of every non-exit block in `func`.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) fn collect_native_block_pcs(
        func: &SmirFunction,
        exits: &std::collections::HashMap<rax_smir::ir::types::BlockId, u64>,
    ) -> Vec<u64> {
        let mut pcs: Vec<u64> = func
            .blocks
            .iter()
            .filter(|block| !exits.contains_key(&block.id))
            .map(|block| block.guest_pc)
            .collect();
        pcs.sort_unstable();
        pcs.dedup();
        pcs
    }

    /// Compute an exact upper bound on retired guest instructions in one
    /// acyclic slice of `func` (after `split_x86_retirement`, where every
    /// non-exit block retires at most one x86 instruction).
    ///
    /// Returns `None` when the region lowers any `Terminator::Call` callout
    /// (unbounded callee retirement) or contains an unguarded internal cycle.
    /// Without callouts, a CALL ends the slice like a RET, and the slice behind
    /// it starts at its own entry.
    /// Complexity: O(B + E) time and O(B) space.
    pub(in super::super) fn compute_max_slice_insns(
        func: &SmirFunction,
        exits: &std::collections::HashMap<rax_smir::ir::types::BlockId, u64>,
        edge_exits: &std::collections::HashMap<
            (rax_smir::ir::types::BlockId, rax_smir::ir::types::BlockId),
            u64,
        >,
        has_callouts: bool,
    ) -> Option<u64> {
        use rax_smir::ir::Terminator;
        use rax_smir::ir::types::BlockId;
        use std::collections::HashMap;

        if has_callouts {
            return None;
        }
        let blocks: HashMap<BlockId, &rax_smir::ir::SmirBlock> =
            func.blocks.iter().map(|b| (b.id, b)).collect();
        // 0 = unvisited, 1 = visiting (active stack), 2 = done
        let mut state: HashMap<BlockId, u8> = HashMap::with_capacity(func.blocks.len());
        let mut memo: HashMap<BlockId, u64> = HashMap::with_capacity(func.blocks.len());

        fn dfs(
            id: BlockId,
            blocks: &HashMap<BlockId, &rax_smir::ir::SmirBlock>,
            exits: &HashMap<BlockId, u64>,
            edge_exits: &HashMap<(BlockId, BlockId), u64>,
            state: &mut HashMap<BlockId, u8>,
            memo: &mut HashMap<BlockId, u64>,
        ) -> Option<u64> {
            if exits.contains_key(&id) {
                return Some(0);
            }
            match state.get(&id).copied().unwrap_or(0) {
                1 => return None, // unguarded cycle
                2 => return memo.get(&id).copied(),
                _ => {}
            }
            state.insert(id, 1);
            let block = blocks.get(&id)?;
            let mut max_succ = 0u64;
            let mut visit_edge = |target: BlockId| -> Option<()> {
                if edge_exits.contains_key(&(id, target)) {
                    return Some(());
                }
                let child = dfs(target, blocks, exits, edge_exits, state, memo)?;
                max_succ = max_succ.max(child);
                Some(())
            };
            match &block.terminator {
                Terminator::Branch { target } => visit_edge(*target)?,
                Terminator::CondBranch {
                    true_target,
                    false_target,
                    ..
                } => {
                    visit_edge(*true_target)?;
                    visit_edge(*false_target)?;
                }
                Terminator::Switch {
                    targets, default, ..
                } => {
                    for &target in targets {
                        visit_edge(target)?;
                    }
                    visit_edge(*default)?;
                }
                Terminator::Call { .. }
                | Terminator::IndirectBranch { .. }
                | Terminator::IndirectBranchMem { .. }
                | Terminator::Return { .. }
                | Terminator::TailCall { .. }
                | Terminator::Trap { .. }
                | Terminator::Unreachable => {}
            }
            let total = 1u64.checked_add(max_succ)?;
            state.insert(id, 2);
            memo.insert(id, total);
            Some(total)
        }

        let mut overall_max = 0u64;
        for block in &func.blocks {
            if exits.contains_key(&block.id) {
                continue;
            }
            let len = dfs(block.id, &blocks, exits, edge_exits, &mut state, &mut memo)?;
            overall_max = overall_max.max(len);
        }
        (overall_max > 0).then_some(overall_max)
    }
}

impl X86_64Vcpu {
    /// Whether RFLAGS.AC or PKRU decides about a data access: with CR4.SMAP,
    /// CR4.PKE or alignment checks.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn data_accesses_depend_on_controls(&self) -> bool {
        const CR4_SMAP: u64 = 1 << 21;
        const CR4_PKE: u64 = 1 << 22;
        self.sregs.cr4 & (CR4_SMAP | CR4_PKE) != 0 || privilege::checks_alignment(&self.sregs)
    }

    /// Synchronize live native `RFLAGS.AC` and `PKRU` into the MMU's data-access
    /// protection state before a JIT memory helper checks a guest address.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(in super::super) fn sync_paging_controls_from_values(&mut self, ac_flag: bool, pkru: u32) {
        if !self.data_accesses_depend_on_controls() {
            return;
        }
        let rflags = if ac_flag {
            self.regs.rflags | flags::bits::AC
        } else {
            self.regs.rflags & !flags::bits::AC
        };
        self.mmu.set_data_access_state(rflags, pkru);
        self.mmu.select_jit_fast_tlb(&self.sregs, rflags);
    }

    /// Prepare the inline TLBs of native code for both values of RFLAGS.AC and
    /// the current one of `rflags`. Returns the addresses of those for reads and
    /// writes with AC clear and with AC set.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(in super::super) fn prepare_jit_fast_tlbs(
        &mut self,
        rflags: u64,
        pkru: u32,
    ) -> [[u64; 2]; 2] {
        const CR4_SMAP: u64 = 1 << 21;
        let depends_on_ac = self.sregs.cr4 & CR4_SMAP != 0 && self.cpl() != 3;
        let mut prepare = |rflags: u64| {
            self.mmu
                .sync_jit_fast_tlb_context(&self.sregs, rflags, pkru);
            [self.mmu.jit_read_tlb_ptr(), self.mmu.jit_write_tlb_ptr()]
        };
        if !depends_on_ac {
            return [prepare(rflags); 2];
        }
        // The MMU fills the tables of the last call.
        let other = prepare(rflags ^ flags::bits::AC);
        let current = prepare(rflags);
        if rflags & flags::bits::AC != 0 {
            [other, current]
        } else {
            [current, other]
        }
    }

    /// Synchronize live native `RFLAGS.AC` and `PKRU` from the active
    /// `GuestRegs` frame (used by helpers whose ABI passes only `*mut X86_64Vcpu`).
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(in super::super) fn sync_paging_controls_from_active_jit(&mut self) {
        if !self.data_accesses_depend_on_controls() {
            return;
        }
        let ptr = self.jit_active_guest_regs.as_const_ptr();
        if ptr.is_null() {
            self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
            return;
        }
        // SAFETY: `jit_active_guest_regs` points to the live `GuestRegs` frame
        // of the currently executing native region on this thread, and no
        // `&mut GuestRegs` exists inside `ctx`-only helpers.
        let (ac_flag, pkru) = unsafe { ((*ptr).ac_flag != 0, (*ptr).pkru) };
        self.sync_paging_controls_from_values(ac_flag, pkru);
    }

    /// Return `(read_tlb_enabled, write_tlb_enabled)` for the currently active
    /// native region, or `(false, false)` outside native execution.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(in super::super) fn active_jit_fast_tlb_flags(&self) -> (bool, bool) {
        let ptr = self.jit_active_guest_regs.as_const_ptr();
        if ptr.is_null() {
            return (false, false);
        }
        // SAFETY: `jit_active_guest_regs` points to the live `GuestRegs` frame
        // of the currently executing native region on this thread.
        unsafe { ((*ptr).has_read_tlb(), (*ptr).has_write_tlb()) }
    }

    /// Determine the architectural JIT lifting mode for the current vCPU state.
    ///
    /// - 64-bit mode (`CS.L = 1`): [`X86LiftMode::Mode64`].
    /// - 32-bit default mode (`!CS.L`, `CS.DB = 1`, protected, compatibility, or
    ///   32-bit unreal/real mode): [`X86LiftMode::Mode32`].
    /// - 16-bit default mode (`!CS.L`, `!CS.DB`, 16-bit real, virtual-8086 or
    ///   16-bit protected mode): [`X86LiftMode::Mode16`].
    ///
    /// Matches real x86 hardware and `decode/mod.rs` (`default_16bit = !cs.db`):
    /// default operand/address size follows the hidden `CS.D` bit regardless of
    /// `CR0.PE`, while `jit_needs_segmented_addressing()` keeps `CR0.PE == 0`
    /// on the segmented path.
    #[inline]
    pub(in super::super) fn jit_execution_mode(&self) -> rax_smir::lift::x86_64::X86LiftMode {
        use rax_smir::lift::x86_64::X86LiftMode;

        if self.sregs.cs.l {
            X86LiftMode::Mode64
        } else if self.sregs.cs.db {
            X86LiftMode::Mode32
        } else {
            X86LiftMode::Mode16
        }
    }

    /// Whether the current non-64-bit execution state requires explicit
    /// segment-base addressing (`CS`/`DS`/`ES`/`SS`) in lifted SMIR rather than
    /// the zero-overhead flat 32-bit fast path.
    #[inline]
    pub(in super::super) fn jit_needs_segmented_addressing(&self) -> bool {
        if self.sregs.cs.l {
            return false;
        }
        let flat_mode32 = (self.regs.rflags & flags::bits::VM) == 0
            && (self.sregs.cr0 & 1) != 0
            && self.sregs.cs.db
            && self.sregs.ss.db
            && self.sregs.cs.base == 0
            && self.sregs.ds.base == 0
            && self.sregs.es.base == 0
            && self.sregs.ss.base == 0;
        !flat_mode32
    }

    /// Bijective cache-key PC component: raw 64-bit `rip` in 64-bit mode, or
    /// `((cs.base & 0xFFFF_FFFF) << 32) | (rip & 0xFFFF_FFFF)` outside 64-bit
    /// mode (preserving exact `rip` when `cs.base == 0` while keeping distinct
    /// non-zero code segments completely disjoint).
    #[inline]
    pub(in super::super) fn jit_cache_pc(&self, rip: u64) -> u64 {
        if self.sregs.cs.l {
            rip
        } else {
            ((self.sregs.cs.base & 0xFFFF_FFFF) << 32) | (rip & 0xFFFF_FFFF)
        }
    }

    /// Full `(pc_key, mode_tag)` lookup key for `jit_cache` and `jit_ineligible`.
    #[inline]
    pub(in super::super) fn jit_cache_key(&self, rip: u64) -> (u64, u64) {
        (self.jit_cache_pc(rip), self.jit_mode_tag())
    }

    /// Highest target of a near transfer outside of 64-bit code, as in
    /// `near_branch_target`. A CS that nothing has loaded has no limit.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) fn jit_near_target_limit(&self) -> u32 {
        if self.sregs.cs.present {
            self.sregs.cs.limit
        } else {
            u32::MAX
        }
    }

    /// Bits of the mode tag for the limit of CS, which regions contain for their
    /// direct branches. They are 0 for 64-bit code and for a limit of 4 GiB.
    ///
    /// Without long mode, CR3 has 32 bits. The bits above it take the 20 bits of
    /// a limit in bytes or the complement of one in pages.
    #[cfg(target_arch = "x86_64")]
    fn jit_near_limit_tag(&self) -> u64 {
        const HAS_LIMIT: u64 = 1 << 6;
        const LIMIT_SHIFT: u32 = 32;
        let limit = self.jit_near_target_limit();
        if self.sregs.cs.l || limit == u32::MAX {
            0
        } else if self.has_long_mode_cr3() {
            HAS_LIMIT
        } else if limit < 1 << 20 {
            HAS_LIMIT | u64::from(limit) << LIMIT_SHIFT
        } else {
            u64::from(!limit >> 12) << LIMIT_SHIFT
        }
    }

    /// Highest target of a direct near branch that a region can contain. The
    /// limit does not fit into the tag of compatibility mode, so that a region
    /// contains no such branch there if CS has less than 4 GiB.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn jit_direct_target_limit(&self) -> u64 {
        let limit = self.jit_near_target_limit();
        if self.sregs.cs.l || limit == u32::MAX {
            u64::MAX
        } else if self.has_long_mode_cr3() {
            0
        } else {
            u64::from(limit)
        }
    }

    /// Whether CR3 can have more than 32 bits.
    #[cfg(target_arch = "x86_64")]
    fn has_long_mode_cr3(&self) -> bool {
        const LMA: u64 = 1 << 10;
        self.sregs.efer & LMA != 0 || self.sregs.cr3 >> 32 != 0
    }

    /// Normalize a guest linear address for the current execution mode: 64-bit
    /// in long mode, 32-bit wrapped modulo 2^32 in 32-bit compatibility or
    /// protected mode (matching `X86_64Vcpu::segment_linear`).
    #[inline(always)]
    pub(in super::super) fn jit_normalize_linear(&self, addr: u64) -> u64 {
        if self.sregs.cs.l {
            addr
        } else {
            addr & 0xFFFF_FFFF
        }
    }

    /// Whether the CPU can execute the source pages of `region` and still finds
    /// its code there.
    ///
    /// A denied page may belong to an untaken branch. Defer to the interpreter
    /// rather than injecting a speculative fetch fault for the whole region.
    #[inline]
    pub(in super::super) fn jit_source_pages_accessible(&mut self, region: &JitRegion) -> bool {
        if !region.has_code_limit(self.code_limit()) {
            return false;
        }
        if let Some((tlb_gen, cr3, ctx)) = self.mmu.jit_exec_validation_key(&self.sregs) {
            use std::sync::atomic::Ordering::Relaxed;
            let global = self.mmu.global_generation();
            let valid = region.exec_valid_gen.load(Relaxed);
            if region.exec_valid_ctx.load(Relaxed) == ctx
                && (valid == global
                    || (valid == tlb_gen && region.exec_valid_cr3.load(Relaxed) == cr3))
            {
                return true;
            }
            let ok = self.jit_check_source_frames(region);
            if ok {
                let mut pages = region.source_pages.iter();
                let is_global = pages.all(|&page| self.mmu.has_global_translation(page));
                region.exec_valid_cr3.store(cr3, Relaxed);
                region.exec_valid_ctx.store(ctx, Relaxed);
                region
                    .exec_valid_gen
                    .store(if is_global { global } else { tlb_gen }, Relaxed);
            }
            return ok;
        }
        self.jit_check_source_frames(region)
    }

    /// The JIT cache key discriminator: address space (CR3), CPU mode (CS.L
    /// long-mode, CS.DB default-size, CR0.PE, EFER.LMA, flat-segment/SS.DB/VM86),
    /// and every mutable runtime capability that changes region eligibility or
    /// lowering. A compiled region or ineligible memo can therefore never be
    /// reused after mode, segmentation, memory-helper, call-through, or
    /// native-vector MXCSR policy changes.
    #[inline]
    pub(in super::super) fn jit_mode_tag(&self) -> u64 {
        let pe = u64::from(self.sregs.cs.l || (self.sregs.cr0 & 1) != 0);
        let lma = u64::from((self.sregs.efer & (1 << 10)) != 0);
        let vm86 = (self.regs.rflags & flags::bits::VM) != 0;
        let flat_no_vm_ss_db = u64::from(
            self.sregs.cs.l
                || (!vm86
                    && (self.sregs.cr0 & 1) != 0
                    && self.sregs.cs.db
                    && self.sregs.cs.base == 0
                    && self.sregs.ds.base == 0
                    && self.sregs.es.base == 0
                    && self.sregs.ss.base == 0
                    && self.sregs.ss.db),
        );
        // Bits 7 and 8 separate VM86 and SS.DB even when `flat_no_vm_ss_db == 0`
        // (e.g. non-flat Mode32 or Mode16 with SS.DB=0 vs SS.DB=1). In 64-bit
        // mode neither has an effect.
        let non64_extra = if self.sregs.cs.l {
            0
        } else {
            (u64::from(self.sregs.ss.db) << 8) | (u64::from(vm86) << 7)
        };
        let mode = (self.sregs.cr3 & !0xFFF)
            | non64_extra
            | (self.sregs.cs.l as u64)
            | ((self.sregs.cs.db as u64) << 1)
            | (pe << 9)
            | (lma << 10)
            | (flat_no_vm_ss_db << 11);

        // CR3's page-offset bits are masked above and are available as tag-only
        // discriminators for the policy that the native code contains. The
        // extensions and registers of the CPU use bits 52 to 63, which CR3
        // reserves.
        #[cfg(target_arch = "x86_64")]
        {
            mode | (u64::from(self.jit_mem) << 2)
                | (u64::from(self.jit_call) << 3)
                | (u64::from(jit_mxcsr_masks_all_exceptions(self.mxcsr)) * JIT_TAG_MXCSR_MASKED)
                | (u64::from(self.jit_strict_host) << 5)
                | self.jit_near_limit_tag()
                | (super::extensions::Extensions::of(self).key() << 52)
        }
        #[cfg(target_arch = "aarch64")]
        {
            mode | self.jit_policy_tag()
        }
    }

    /// Establish the active native region before any helper can access guest
    /// memory. Marking is idempotent and costs O(P), where P is the number of
    /// source pages (P <= 2 for the 4 KiB lift window). Supports nesting for
    /// JIT-aware lift-through-call callees while preserving outer SMC tracking.
    pub(in super::super) fn jit_enter_region(&mut self, region: &JitRegion) {
        if let Some(outer_range) = self.jit_active_source_range {
            self.jit_active_frames
                .push((outer_range, self.jit_active_region_stale));
        }
        self.jit_active_source_range = region
            .source_pages
            .first()
            .copied()
            .zip(region.source_pages.last().copied());
        self.jit_active_region_stale = false;
        self.jit_register_source(region);
    }

    /// Register the source pages of `region` as code, so that writes to them
    /// drop it.
    pub(in super::super) fn jit_register_source(&mut self, region: &JitRegion) {
        use std::sync::atomic::Ordering::Relaxed;
        let epoch = self.mmu.code_page_epoch();
        if region.marked_code_epoch.load(Relaxed) != epoch {
            for &page in &region.source_pages {
                self.mmu.mark_code_page_in_directory(page, &self.sregs);
            }
            region.marked_code_epoch.store(epoch, Relaxed);
        }
    }

    /// Clear transient active-region state after the native trampoline has
    /// returned and all architectural state has been imported, restoring any
    /// enclosing caller frame.
    pub(in super::super) fn jit_leave_region(&mut self) {
        if let Some((outer_range, outer_stale)) = self.jit_active_frames.pop() {
            self.jit_active_source_range = Some(outer_range);
            self.jit_active_region_stale = outer_stale;
        } else {
            self.jit_active_source_range = None;
            self.jit_active_region_stale = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flags;
    use rax_smir::ir::X86InstructionBytes;
    use rax_smir::ir::types::{BlockId, FunctionId};
    use std::sync::Arc;
    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

    fn test_vcpu() -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
        let memory =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
        let mut vcpu = X86_64Vcpu::new(0, memory.clone());
        vcpu.sregs.cr0 = 0x21;
        vcpu.sregs.efer = 1 << 10;
        vcpu.sregs.cs.l = true;
        vcpu.regs.rflags = 0x2;
        (vcpu, memory)
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn mxcsr_native_vector_boundary_requires_every_exception_mask() {
        let masked_with_status_rounding_daz_and_ftz =
            X86_MXCSR_EXCEPTION_MASKS | 0x3F | (3 << 13) | (1 << 6) | (1 << 15);
        assert!(jit_mxcsr_masks_all_exceptions(
            masked_with_status_rounding_daz_and_ftz
        ));
        for bit in 7..=12 {
            assert!(
                !jit_mxcsr_masks_all_exceptions(
                    masked_with_status_rounding_daz_and_ftz & !(1 << bit)
                ),
                "MXCSR exception mask bit {bit}"
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn native_rflags_merge_commits_status_and_df_without_host_control_leakage() {
        let interrupt_control = crate::execute::system::X86_INTERRUPT_CONTROL_RFLAGS_MASK;
        let preserved = 0x2 | flags::bits::TF | flags::bits::NT | flags::bits::RF;
        let prior = preserved | X86_NATIVE_RFLAGS_MASK | flags::bits::AC | interrupt_control;
        let native_bits = [
            flags::bits::CF,
            flags::bits::PF,
            flags::bits::AF,
            flags::bits::ZF,
            flags::bits::SF,
            flags::bits::OF,
            flags::bits::DF,
        ];

        for pattern in 0u64..128 {
            let native = native_bits.into_iter().enumerate().fold(
                flags::bits::ID | flags::bits::AC | flags::bits::VM,
                |value, (index, bit)| value | (((pattern >> index) & 1) * bit),
            );
            for ac_flag in [false, true] {
                for interrupt_flags in [0, interrupt_control] {
                    let expected = preserved
                        | (native & X86_NATIVE_RFLAGS_MASK)
                        | interrupt_flags
                        | if ac_flag { flags::bits::AC } else { 0 };
                    assert_eq!(
                        merge_native_rflags(prior, native, ac_flag, interrupt_flags),
                        expected,
                        "pattern={pattern:#04X}, AC={ac_flag}, interrupt={interrupt_flags:#08X}"
                    );
                }
            }
        }
    }

    // The cached region needs a real executable mapping; non-Unix hosts reject
    // `ExecMem::new` with `Unsupported`.
    #[cfg(all(target_arch = "x86_64", unix))]
    #[test]
    fn jit_mode_tag_separates_runtime_capability_and_mxcsr_policies() {
        let (mut vcpu, _) = test_vcpu();
        vcpu.sregs.cr3 = 0x1234_5000;
        vcpu.sregs.cs.l = true;
        vcpu.sregs.cs.db = true;

        vcpu.set_jit_call(false);
        vcpu.set_jit_mem(false);
        let register_only = vcpu.jit_mode_tag();
        assert_eq!(register_only & !0xFFF, 0x1234_5000);
        assert_eq!(register_only & 0x3, 0x3);
        assert_ne!(register_only & (1 << 4), 0);

        // Verify bits 9..=11 separate CR0.PE, EFER.LMA, and flat-32/VM86/SS.DB state.
        let mut mode32 = vcpu.sregs.clone();
        mode32.cs.l = false;
        mode32.cs.db = true;
        mode32.ss.db = true;
        mode32.cr0 = 1;
        mode32.efer = 1 << 10;
        let saved_sregs = vcpu.sregs.clone();
        vcpu.sregs = mode32;
        let tag_flat32_lma = vcpu.jit_mode_tag();
        vcpu.sregs.cr0 = 0;
        assert_ne!(
            vcpu.jit_mode_tag(),
            tag_flat32_lma,
            "CR0.PE must separate tag"
        );
        vcpu.sregs.cr0 = 1;
        vcpu.sregs.efer = 0;
        assert_ne!(
            vcpu.jit_mode_tag(),
            tag_flat32_lma,
            "EFER.LMA must separate tag"
        );
        vcpu.sregs.efer = 1 << 10;
        vcpu.sregs.ds.base = 0x1000;
        assert_ne!(
            vcpu.jit_mode_tag(),
            tag_flat32_lma,
            "non-flat DS.base must separate tag"
        );
        vcpu.sregs.ds.base = 0;
        vcpu.sregs.ss.db = false;
        assert_ne!(
            vcpu.jit_mode_tag(),
            tag_flat32_lma,
            "SS.DB must separate tag"
        );
        vcpu.sregs = saved_sregs;

        // Model both kinds of stale entry under the original policy. Enabling
        // helpers must select a disjoint key without scanning or clearing either
        // table, so the new capability can trigger a fresh compilation attempt.
        let head = 0x2000;
        let cached = JitRegion {
            exec: rax_smir::runtime::ExecMem::new(&[0xC3]).unwrap(),
            entry_offset: 0,
            source_pages: vec![head & !0xFFF],
            end_rip: head + 1,
            max_slice_insns: Some(1),
            native_block_pcs: vec![head],
            continuation_entries: Vec::new(),
            uses_vector: false,
            uses_xmm_state: false,
            uses_mxcsr_state: false,
            sse_xmm16_vector_state: false,
            avx_ymm16_vector_state: false,
            has_vector_frame: false,
            narrow_vector_opmasks: false,
            uses_mmx: false,
            uses_x87_tag_state: false,
            uses_x87_environment_state: false,
            uses_timestamp: false,
            uses_io: false,
            yielded_backward_exit_pcs: Vec::new(),
            callout_boundaries: Vec::new(),
            has_dynamic_terminal: false,
            uses_system_state: false,
            uses_cr8: false,
            mutates_paging_controls: false,
            fast_chainable: false,
            scalar_call_chainable: false,
            exec_valid_gen: std::sync::atomic::AtomicU64::new(0),
            exec_valid_cr3: std::sync::atomic::AtomicU64::new(0),
            exec_valid_ctx: std::sync::atomic::AtomicU64::new(0),
            source_frames: Default::default(),
            source: Default::default(),
            serializes: false,
            marked_code_epoch: std::sync::atomic::AtomicU64::new(0),
            vsib_instructions: Vec::new(),
            profile: Default::default(),
        };
        vcpu.jit_cache
            .insert((head, register_only), Some(Arc::new(cached)));
        vcpu.jit_ineligible
            .insert((head, register_only), vec![0x90]);

        vcpu.set_jit_mem(true);
        let memory = vcpu.jit_mode_tag();
        assert_eq!(register_only ^ memory, 1 << 2);
        assert!(!vcpu.jit_cache.contains_key(&(head, memory)));
        assert!(!vcpu.jit_ineligible.contains_key(&(head, memory)));

        vcpu.set_jit_call(true);
        let calls = vcpu.jit_mode_tag();
        assert_eq!(memory ^ calls, 1 << 3);
        assert!(!vcpu.jit_cache.contains_key(&(head, calls)));
        assert!(!vcpu.jit_ineligible.contains_key(&(head, calls)));

        // Restoring a policy must recover its original discriminator; this keeps
        // cache reuse deterministic rather than leaking one tag per transition.
        vcpu.set_jit_call(false);
        assert_eq!(vcpu.jit_mode_tag(), memory);
        vcpu.set_jit_mem(false);
        assert_eq!(vcpu.jit_mode_tag(), register_only);

        // A cached vector region compiled with masked exceptions cannot be
        // selected after LDMXCSR exposes host #XM/SIGFPE. Restoring the mask
        // recovers the original cache discriminator without invalidation.
        vcpu.mxcsr &= !(1 << 7);
        let unmasked = vcpu.jit_mode_tag();
        assert_eq!(register_only ^ unmasked, 1 << 4);
        assert!(!vcpu.jit_cache.contains_key(&(head, unmasked)));
        assert!(!vcpu.jit_ineligible.contains_key(&(head, unmasked)));
        vcpu.mxcsr |= 1 << 7;
        assert_eq!(vcpu.jit_mode_tag(), register_only);
    }

    #[test]
    fn vsib_source_collection_filters_non_vsib_reserved_and_excluded_metadata() {
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0);
        let no_exclusions = std::collections::HashMap::new();
        assert_eq!(
            JitRegion::collect_vsib_instructions_excluding(&function, &no_exclusions),
            Some(Vec::new())
        );
        let gather = X86InstructionBytes::new(&[0x62, 0xF2, 0x7D, 0x4B, 0x90, 0x0C, 0x10]).unwrap();
        let scatter =
            X86InstructionBytes::new(&[0x62, 0xF2, 0x7D, 0x4B, 0xA0, 0x0C, 0x10]).unwrap();
        for (block, pc, bytes) in [
            (0, 0x3000, gather),
            (0, 0x1000, scatter),
            (1, 0x3000, gather),
            (2, 0x2500, scatter),
            (0, 0x1800, X86InstructionBytes::new(&[0x90]).unwrap()),
            (
                0,
                0x2000,
                // k0 is reserved for gather/scatter.
                X86InstructionBytes::new(&[0x62, 0xF2, 0x7D, 0x48, 0x90, 0x0C, 0x10]).unwrap(),
            ),
            (
                0,
                0x2100,
                // VSIB requires a memory ModRM and SIB.
                X86InstructionBytes::new(&[0x62, 0xF2, 0x7D, 0x4B, 0x90, 0xCC]).unwrap(),
            ),
            (
                0,
                0x2200,
                X86InstructionBytes::new(&[0x62, 0xF2, 0x7D, 0x4B, 0x90, 0x0C]).unwrap(),
            ),
        ] {
            function
                .x86_instruction_bytes
                .insert((BlockId(block), pc), bytes);
        }
        assert_eq!(
            JitRegion::collect_vsib_instructions_excluding(
                &function,
                &std::collections::HashMap::from([(BlockId(2), 0x2500)]),
            ),
            Some(vec![(0x1000, scatter), (0x3000, gather)]),
            "source output is sorted, deduplicated, valid, and non-excluded"
        );
    }

    #[test]
    fn vsib_source_collection_rejects_conflicting_exact_bytes_for_one_pc() {
        let gather = X86InstructionBytes::new(&[0x62, 0xF2, 0x7D, 0x4B, 0x90, 0x0C, 0x10]).unwrap();
        let scatter =
            X86InstructionBytes::new(&[0x62, 0xF2, 0x7D, 0x4B, 0xA0, 0x0C, 0x10]).unwrap();
        let unused_x4 =
            X86InstructionBytes::new(&[0x62, 0xF2, 0x79, 0x4B, 0x90, 0x0C, 0x10]).unwrap();
        assert_eq!(
            gather.evex_vsib_memory_encoding(),
            unused_x4.evex_vsib_memory_encoding(),
            "ignored X4 differs in exact bytes, not VSIB semantics"
        );
        for other in [scatter, unused_x4] {
            for reverse_insertion in [false, true] {
                let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
                let mut entries = [(0, gather), (1, gather), (2, other)];
                if reverse_insertion {
                    entries.reverse();
                }
                for (block, bytes) in entries {
                    function
                        .x86_instruction_bytes
                        .insert((BlockId(block), 0x1000), bytes);
                }
                assert_eq!(
                    JitRegion::collect_vsib_instructions_excluding(
                        &function,
                        &std::collections::HashMap::new(),
                    ),
                    None,
                    "the runtime PC must identify one exact instruction"
                );
                assert_eq!(
                    JitRegion::collect_vsib_instructions_excluding(
                        &function,
                        &std::collections::HashMap::from([(BlockId(2), 0x1000)]),
                    ),
                    Some(vec![(0x1000, gather)]),
                    "an excluded conflicting entry cannot execute natively"
                );
            }
        }
    }

    #[test]
    fn source_page_collection_fails_closed_on_missing_or_wrapping_provenance() {
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0);
        assert_eq!(JitRegion::collect_source_pages(&function), None);

        function.x86_instruction_bytes.insert(
            (BlockId(0), u64::MAX),
            X86InstructionBytes::new(&[0x66, 0x90]).unwrap(),
        );
        assert_eq!(JitRegion::collect_source_pages(&function), None);
    }

    #[test]
    fn region_entry_marks_cross_page_sources_on_every_run_but_compilation_does_not() {
        let (mut vcpu, memory) = test_vcpu();
        let entry = 0x2FFD;
        // MOV EAX,1 crosses from page 0x2000 into page 0x3000; RET is an
        // interpreter frontier and is deliberately absent from native source
        // provenance.
        memory
            .write_slice(&[0xB8, 1, 0, 0, 0, 0xC3], GuestAddress(entry))
            .unwrap();
        vcpu.regs.rip = entry;

        assert!(!vcpu.mmu.is_code_page(0x2000));
        assert!(!vcpu.mmu.is_code_page(0x3000));
        let region = vcpu
            .jit_compile_region()
            .unwrap()
            .expect("cross-page MOV should compile");
        assert_eq!(region.source_pages, vec![0x2000, 0x3000]);
        assert!(
            !vcpu.mmu.is_code_page(0x2000) && !vcpu.mmu.is_code_page(0x3000),
            "lookahead and successful compilation are not execution"
        );

        for run in 0..2 {
            vcpu.jit_enter_region(&region);
            assert!(vcpu.mmu.is_code_page(0x2000));
            assert!(vcpu.mmu.is_code_page(0x3000));
            assert_eq!(vcpu.jit_active_source_range, Some((0x2000, 0x3000)));
            if run == 0 {
                vcpu.invalidate_code_page(0x4000);
                assert!(!vcpu.jit_active_region_stale);
                vcpu.invalidate_code_page(0x3000);
                assert!(vcpu.jit_active_region_stale);
            } else {
                assert!(
                    !vcpu.jit_active_region_stale,
                    "each entry resets transient stale state"
                );
            }
            vcpu.jit_leave_region();
            assert_eq!(vcpu.jit_active_source_range, None);
            vcpu.mmu.clear_code_pages();
        }

        // Cache invalidation follows retained provenance rather than inferring
        // overlap solely from the cache key. The deliberately unrelated key
        // makes this assertion distinguish the two mechanisms.
        let unrelated_key = (0x7000, vcpu.jit_mode_tag());
        vcpu.jit_cache.insert(unrelated_key, Some(Arc::new(region)));
        vcpu.invalidate_code_page(0x3000);
        assert!(!vcpu.jit_cache.contains_key(&unrelated_key));

        let frontier = 0x5000;
        memory.write_slice(&[0xC3], GuestAddress(frontier)).unwrap();
        vcpu.regs.rip = frontier;
        // A return is a frontier for x86-64 hosts and native code on AArch64.
        assert_eq!(
            vcpu.jit_compile_region().unwrap().is_some(),
            cfg!(target_arch = "aarch64")
        );
        assert!(
            !vcpu.mmu.is_code_page(frontier),
            "lookahead must not classify bytes as executed code"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn scalar_store_helper_deopts_when_only_the_last_byte_is_on_a_code_page() {
        use crate::cpu::jit::memory::rax_jit_mem_store;

        let (mut vcpu, memory) = test_vcpu();
        let addr = 0x2FFC;
        let before = [0xCC_u8; 8];
        memory.write_slice(&before, GuestAddress(addr)).unwrap();
        vcpu.mmu.mark_code_page(0x3000);
        assert!(!vcpu.mmu.is_code_page(addr));

        assert_eq!(
            unsafe {
                rax_jit_mem_store(
                    &mut vcpu,
                    addr,
                    0x8877_6655_4433_2211,
                    std::mem::size_of::<u64>() as u32,
                )
            },
            0
        );
        let mut after = [0_u8; 8];
        memory.read_slice(&mut after, GuestAddress(addr)).unwrap();
        assert_eq!(after, before);
    }
}
