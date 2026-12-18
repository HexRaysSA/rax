//! Native x86 guest-region metadata shared by compilation and execution.

#[cfg(all(test, target_arch = "x86_64"))]
mod paging_tests;

use super::X86_64Vcpu;
use crate::isa::x86_64::flags;
use crate::smir::ir::SmirFunction;

/// Fast non-cryptographic integer hasher (FxHash multiply-xor) for internal
/// JIT hotness/region lookup tables, eliminating per-lookup SipHash-1-3 cost.
#[derive(Default)]
pub(in super::super) struct FastIntHasher(u64);

impl std::hash::Hasher for FastIntHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517cc1b727220a95);
        }
    }

    #[inline(always)]
    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x517cc1b727220a95);
    }

    #[inline(always)]
    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }
}

#[derive(Default, Clone, Copy)]
pub(in super::super) struct FastIntBuildHasher;

impl std::hash::BuildHasher for FastIntBuildHasher {
    type Hasher = FastIntHasher;

    #[inline(always)]
    fn build_hasher(&self) -> Self::Hasher {
        FastIntHasher(0)
    }
}

pub(in super::super) type JitHashMap<K, V> = std::collections::HashMap<K, V, FastIntBuildHasher>;
pub(in super::super) type JitHashSet<K> = std::collections::HashSet<K, FastIntBuildHasher>;

/// MXCSR exception-mask bits IM..PM (bits 7..=12). Native vector execution
/// cannot translate a host #XM/SIGFPE into the precise guest SMIR exit, so all
/// six classes must remain masked at the native boundary.
#[cfg(target_arch = "x86_64")]
const X86_MXCSR_EXCEPTION_MASKS: u32 = 0x1F80;

#[cfg(target_arch = "x86_64")]
pub(in super::super) fn jit_mxcsr_masks_all_exceptions(mxcsr: u32) -> bool {
    mxcsr & X86_MXCSR_EXCEPTION_MASKS == X86_MXCSR_EXCEPTION_MASKS
}

/// RFLAGS fields owned by native execution. Arithmetic operations materialize
/// the six status flags, while CLD/STD commit DF through the GuestRegs shadow.
#[cfg(target_arch = "x86_64")]
pub(in super::super) const X86_NATIVE_RFLAGS_MASK: u64 = crate::isa::x86_64::flags::bits::CF
    | crate::isa::x86_64::flags::bits::PF
    | crate::isa::x86_64::flags::bits::AF
    | crate::isa::x86_64::flags::bits::ZF
    | crate::isa::x86_64::flags::bits::SF
    | crate::isa::x86_64::flags::bits::OF
    | crate::isa::x86_64::flags::bits::DF;

/// Merge host-safe native RFLAGS, the AC shadow, and virtualized interrupt
/// controls without importing any other host-process flag state.
#[cfg(target_arch = "x86_64")]
pub(in super::super) fn merge_native_rflags(
    prior: u64,
    native: u64,
    ac_flag: bool,
    interrupt_flags: u64,
) -> u64 {
    let interrupt_control = crate::isa::x86_64::execute::system::X86_INTERRUPT_CONTROL_RFLAGS_MASK;
    (prior & !(X86_NATIVE_RFLAGS_MASK | crate::isa::x86_64::flags::bits::AC | interrupt_control))
        | (native & X86_NATIVE_RFLAGS_MASK)
        | (interrupt_flags & interrupt_control)
        | if ac_flag {
            crate::isa::x86_64::flags::bits::AC
        } else {
            0
        }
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
pub(in super::super) struct ActiveGuestRegsPtr(*mut crate::smir::lower::runtime::GuestRegs);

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
    pub(in super::super) fn from_ptr(ptr: *mut crate::smir::lower::runtime::GuestRegs) -> Self {
        Self(ptr)
    }

    #[inline]
    pub(in super::super) fn as_const_ptr(self) -> *const crate::smir::lower::runtime::GuestRegs {
        self.0 as *const crate::smir::lower::runtime::GuestRegs
    }
}

/// A compiled native hot-block region. The lowered code is register-state
/// independent (it marshals guest state in/out per run), so one `JitRegion` is
/// cached by (RIP, mode_tag) and re-run for every later entry to that RIP until
/// an underlying guest source page is written (SMC invalidation).
pub(in super::super) struct JitRegion {
    pub(in super::super) exec: crate::smir::lower::runtime::ExecMem,
    pub(in super::super) entry_offset: usize,
    /// Sorted, deduplicated 4 KiB virtual pages containing every instruction
    /// byte executed by this region. Compilation reads at most 4096 contiguous
    /// bytes, so this is at most two pages. Keeping the complete set
    /// makes execution-time SMC protection independent of prior interpreter
    /// fetches and keeps cache invalidation exact if the lift window changes.
    pub(in super::super) source_pages: Vec<u64>,
    /// Exclusive upper RIP bound (`entry + lift_window_len`) covering every
    /// instruction byte lifted into this region.
    pub(in super::super) end_rip: u64,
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
    /// Whether the region contains per-instruction runtime fallback blocks
    /// lowered through `GuestRegs.insn_fallback_fn`. When true, entry/exit
    /// marshals full ZMM0..31, K0..7, MXCSR, MM0..7, and x87 state so fallback
    /// instructions observe and commit complete architectural state.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) uses_fallback_insns: bool,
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
    /// `CR4`, `EFER`, `RFLAGS.AC`, or `PKRU`) natively without going through a
    /// full callout boundary. When `true`, inline fast-TLB pointers stay 0.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) mutates_paging_controls: bool,
    /// Whether this region is pure 64-bit-safe scalar code (no vector/MMX/x87,
    /// no cold system state, no CR8, no I/O, no callouts, no fallbacks, no
    /// paging control mutations, no VSIB) eligible for in-place `GuestRegs`
    /// multi-hop chaining without per-hop GPR marshalling.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) fast_chainable: bool,
    /// Like `fast_chainable` but also admits `CALL` callouts (`callout_boundaries`
    /// non-empty), letting `rax_jit_call` execute nested scalar call trees
    /// directly in-place on the live `GuestRegs` (holding an `Arc` pin across
    /// nested callouts).
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) scalar_call_chainable: bool,
    /// Cached `(tlb_generation, cr3, exec_ctx)` tuple under which every page
    /// in `source_pages` was verified execute-accessible.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) exec_valid_gen: std::sync::atomic::AtomicU64,
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) exec_valid_cr3: std::sync::atomic::AtomicU64,
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) exec_valid_ctx: std::sync::atomic::AtomicU64,
    /// Cached `Mmu::code_page_epoch` under which `source_pages` were marked
    /// in `code_page_bitmap`.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) marked_code_epoch: std::sync::atomic::AtomicU64,
    /// Sorted exact source encodings for admitted VSIB instructions. The
    /// verifier validates a partial-lane marker against these bytes and the
    /// independently reconstructed pre-instruction state before replaying it.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) vsib_instructions: Vec<(u64, crate::smir::ir::X86InstructionBytes)>,
}

impl JitRegion {
    #[cfg(any(test, target_arch = "x86_64"))]
    pub(in super::super) fn collect_vsib_instructions_excluding(
        func: &SmirFunction,
        excluded: &std::collections::HashMap<crate::smir::ir::types::BlockId, u64>,
    ) -> Option<Vec<(u64, crate::smir::ir::X86InstructionBytes)>> {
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
        excluded: &std::collections::HashMap<crate::smir::ir::types::BlockId, u64>,
    ) -> bool {
        func.blocks
            .iter()
            .filter(|block| !excluded.contains_key(&block.id))
            .flat_map(|block| &block.ops)
            .any(|op| {
                matches!(
                    op.kind,
                    crate::smir::ir::ops::OpKind::IoIn { .. }
                        | crate::smir::ir::ops::OpKind::IoOut { .. }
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

    pub(in super::super) fn collect_source_pages(func: &SmirFunction) -> Option<Vec<u64>> {
        Self::collect_source_pages_with_base(func, 0, false)
    }

    /// Collect sorted, deduplicated guest PCs of every non-exit block in `func`.
    #[cfg(target_arch = "x86_64")]
    pub(in super::super) fn collect_native_block_pcs(
        func: &SmirFunction,
        exits: &std::collections::HashMap<crate::smir::ir::types::BlockId, u64>,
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
    /// Complexity: O(B + E) time and O(B) space.
    pub(in super::super) fn compute_max_slice_insns(
        func: &SmirFunction,
        exits: &std::collections::HashMap<crate::smir::ir::types::BlockId, u64>,
        edge_exits: &std::collections::HashMap<
            (
                crate::smir::ir::types::BlockId,
                crate::smir::ir::types::BlockId,
            ),
            u64,
        >,
        has_callouts: bool,
    ) -> Option<u64> {
        use crate::smir::ir::Terminator;
        use crate::smir::ir::types::BlockId;
        use std::collections::HashMap;

        if has_callouts {
            return None;
        }
        let blocks: HashMap<BlockId, &crate::smir::ir::SmirBlock> =
            func.blocks.iter().map(|b| (b.id, b)).collect();
        // 0 = unvisited, 1 = visiting (active stack), 2 = done
        let mut state: HashMap<BlockId, u8> = HashMap::with_capacity(func.blocks.len());
        let mut memo: HashMap<BlockId, u64> = HashMap::with_capacity(func.blocks.len());

        fn dfs(
            id: BlockId,
            blocks: &HashMap<BlockId, &crate::smir::ir::SmirBlock>,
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
                Terminator::Call { .. } => return None,
                Terminator::IndirectBranch { .. }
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
    /// Synchronize live native `RFLAGS.AC` and `PKRU` into the MMU's data-access
    /// protection state before a JIT memory helper translates a guest address.
    ///
    /// Fast path: when neither `CR4.SMAP` (bit 21) nor `CR4.PKE` (bit 22) is
    /// enabled, neither control affects translation; return immediately.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(in super::super) fn sync_paging_controls_from_values(&mut self, ac_flag: bool, pkru: u32) {
        if self.sregs.cr4 & ((1 << 21) | (1 << 22)) == 0 {
            return;
        }
        let rflags = if ac_flag {
            self.regs.rflags | flags::bits::AC
        } else {
            self.regs.rflags & !flags::bits::AC
        };
        self.mmu.set_data_access_state(rflags, pkru);
    }

    /// Synchronize live native `RFLAGS.AC` and `PKRU` from the active
    /// `GuestRegs` frame (used by helpers whose ABI passes only `*mut X86_64Vcpu`).
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(in super::super) fn sync_paging_controls_from_active_jit(&mut self) {
        if self.sregs.cr4 & ((1 << 21) | (1 << 22)) == 0 {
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
        unsafe { ((*ptr).jit_read_tlb != 0, (*ptr).jit_write_tlb != 0) }
    }

    /// Determine the architectural JIT lifting mode for the current vCPU state.
    ///
    /// - 64-bit mode (`CS.L = 1`): [`X86LiftMode::Mode64`].
    /// - Virtual-8086 mode (`!CS.L`, `RFLAGS.VM = 1`): fail closed (`None`).
    /// - 32-bit default mode (`!CS.L`, `CS.DB = 1`, `!RFLAGS.VM`, protected,
    ///   compatibility, or 32-bit unreal/real mode): [`X86LiftMode::Mode32`].
    /// - 16-bit default mode (`!CS.L`, `!CS.DB`, `!RFLAGS.VM`, 16-bit real or
    ///   16-bit protected mode): [`X86LiftMode::Mode16`].
    ///
    /// Matches real x86 hardware and `decode/mod.rs` (`default_16bit = !cs.db`):
    /// default operand/address size follows the hidden `CS.D` bit regardless of
    /// `CR0.PE`, while `jit_needs_segmented_addressing()` keeps `CR0.PE == 0`
    /// on the segmented path.
    #[inline]
    pub(in super::super) fn jit_execution_mode(
        &self,
    ) -> Option<crate::smir::lift::x86_64::X86LiftMode> {
        if self.sregs.cs.l {
            return Some(crate::smir::lift::x86_64::X86LiftMode::Mode64);
        }
        if (self.regs.rflags & flags::bits::VM) != 0 {
            return None;
        }
        if self.sregs.cs.db {
            Some(crate::smir::lift::x86_64::X86LiftMode::Mode32)
        } else {
            Some(crate::smir::lift::x86_64::X86LiftMode::Mode16)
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

    /// A denied page may belong to an untaken branch. Defer to the interpreter
    /// rather than injecting a speculative fetch fault for the whole region.
    #[inline]
    pub(in super::super) fn jit_source_pages_accessible(&mut self, region: &JitRegion) -> bool {
        if self.jit_execution_mode().is_none() {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        if let Some((tlb_gen, cr3, ctx)) = self.mmu.jit_exec_validation_key(&self.sregs) {
            use std::sync::atomic::Ordering::Relaxed;
            if region.exec_valid_gen.load(Relaxed) == tlb_gen
                && region.exec_valid_cr3.load(Relaxed) == cr3
                && region.exec_valid_ctx.load(Relaxed) == ctx
            {
                return true;
            }
            let ok = region.source_pages.iter().all(|&page| {
                self.mmu
                    .translate(
                        page,
                        crate::isa::x86_64::memory::AccessType::Execute,
                        &self.sregs,
                    )
                    .is_ok()
            });
            if ok {
                region.exec_valid_cr3.store(cr3, Relaxed);
                region.exec_valid_ctx.store(ctx, Relaxed);
                region.exec_valid_gen.store(tlb_gen, Relaxed);
            }
            return ok;
        }
        region.source_pages.iter().all(|&page| {
            self.mmu
                .translate(
                    page,
                    crate::isa::x86_64::memory::AccessType::Execute,
                    &self.sregs,
                )
                .is_ok()
        })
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
        // Outside 64-bit mode CR3 is a 32-bit physical address, so bits 62..=63
        // cleanly separate VM86 and SS.DB even when `flat_no_vm_ss_db == 0`
        // (e.g. non-flat Mode32 or Mode16 with SS.DB=0 vs SS.DB=1). In 64-bit
        // mode these bits remain zero so CR3 bits [63:12] stay untouched.
        let non64_extra = if self.sregs.cs.l {
            0
        } else {
            (u64::from(self.sregs.ss.db) << 63) | (u64::from(vm86) << 62)
        };
        let mode = (self.sregs.cr3 & !0xFFF)
            | non64_extra
            | (self.sregs.cs.l as u64)
            | ((self.sregs.cs.db as u64) << 1)
            | (pe << 9)
            | (lma << 10)
            | (flat_no_vm_ss_db << 11);

        // CR3's page-offset bits are masked above and are available as tag-only
        // discriminators. These fields exist only for the native x86-64 JIT;
        // the aarch64 lowering path has neither capability.
        #[cfg(target_arch = "x86_64")]
        {
            mode | (u64::from(self.jit_mem) << 2)
                | (u64::from(self.jit_call) << 3)
                | (u64::from(jit_mxcsr_masks_all_exceptions(self.mxcsr)) << 4)
                | (u64::from(self.jit_strict_host) << 5)
                | (u64::from(self.avx10_media) << 6)
                | (u64::from(self.avx10_vminmax) << 7)
                | (u64::from(self.avx10_sat_convert) << 8)
        }
        #[cfg(target_arch = "aarch64")]
        {
            mode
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
        #[cfg(target_arch = "x86_64")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            let epoch = self.mmu.code_page_epoch();
            if region.marked_code_epoch.load(Relaxed) != epoch {
                for &page in &region.source_pages {
                    self.mmu.mark_code_page_in_directory(page, &self.sregs);
                }
                region.marked_code_epoch.store(epoch, Relaxed);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        for &page in &region.source_pages {
            self.mmu.mark_code_page_in_directory(page, &self.sregs);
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
    use crate::isa::x86_64::flags;
    use crate::smir::ir::X86InstructionBytes;
    use crate::smir::ir::types::{BlockId, FunctionId};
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
        let interrupt_control =
            crate::isa::x86_64::execute::system::X86_INTERRUPT_CONTROL_RFLAGS_MASK;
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
            exec: crate::smir::lower::runtime::ExecMem::new(&[0xC3]).unwrap(),
            entry_offset: 0,
            source_pages: vec![head & !0xFFF],
            end_rip: head + 1,
            max_slice_insns: Some(1),
            native_block_pcs: vec![head],
            uses_vector: false,
            uses_xmm_state: false,
            uses_mxcsr_state: false,
            sse_xmm16_vector_state: false,
            avx_ymm16_vector_state: false,
            narrow_vector_opmasks: false,
            uses_mmx: false,
            uses_x87_tag_state: false,
            uses_x87_environment_state: false,
            uses_timestamp: false,
            uses_io: false,
            yielded_backward_exit_pcs: Vec::new(),
            callout_boundaries: Vec::new(),
            uses_fallback_insns: false,
            has_dynamic_terminal: false,
            uses_system_state: false,
            uses_cr8: false,
            mutates_paging_controls: false,
            fast_chainable: false,
            scalar_call_chainable: false,
            exec_valid_gen: std::sync::atomic::AtomicU64::new(0),
            exec_valid_cr3: std::sync::atomic::AtomicU64::new(0),
            exec_valid_ctx: std::sync::atomic::AtomicU64::new(0),
            marked_code_epoch: std::sync::atomic::AtomicU64::new(0),
            vsib_instructions: Vec::new(),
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
        assert!(vcpu.jit_compile_region().unwrap().is_none());
        assert!(
            !vcpu.mmu.is_code_page(frontier),
            "ineligible lookahead must not classify bytes as executed code"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn scalar_store_helper_deopts_when_only_the_last_byte_is_on_a_code_page() {
        use super::super::rax_jit_mem_store;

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
