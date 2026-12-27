//! Execution of consecutive regions with the guest registers in `GuestRegs`.
//!
//! A region that ends at a branch, a guest call or a return continues in the
//! next region without the run loop. The native code finds the next region in
//! the table of [`NativeChain`] (see `runtime/x86_64/chain.rs` in `rax-smir`).
//! If the table has no entry, [`X86_64Vcpu::jit_run_fast_chain`] looks for the
//! region in the region table of the CPU, checks its source pages, enters it and
//! adds it to the table.

use std::sync::Arc;

use rax_smir::abi::x86_64::{
    GuestRegs, X86_CHAIN_ENTRIES, X86_VECTOR_STATE_INACTIVE, X86ChainEntry, x86_chain_slot,
};
use rax_smir::runtime::ExecMem;

use super::admission::JIT_CACHE_CAP;
use super::fallback::rax_jit_exec_chained_insn;
use super::state::{JIT_TAG_MXCSR_MASKED, jit_mxcsr_masks_all_exceptions};
use super::{
    ActiveGuestRegsPtr, JIT_DEFAULT_LOOP_BUDGET, JitRegion, load_native_rflags, merge_native_rflags,
};
use crate::cpu::{LazyFlagOp, LazyFlags, X86_64Vcpu};
use crate::memory::{AccessType, Mmu};
use rax_state::snapshot::SystemRegisters;

/// States of the CPU that keep their tables. A system call and its return change
/// between two of them, and a switch to another process adds two more.
const TABLES: usize = 8;

/// The loops of a chain take one of this many shares of an exact limit. The
/// transfers between its regions use the rest.
const LOOP_SHARE: u64 = 4;

/// How many instructions a chain can count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChainLimit {
    /// The run loop polls when the count reaches this number, or soon after it.
    Poll(u64),
    /// The count never exceeds this number. Every region has a bound for the
    /// instructions between two checks, and is within `jit_pc_bounds`.
    Exact(u64),
}

impl ChainLimit {
    fn instructions(self) -> u64 {
        match self {
            Self::Poll(count) | Self::Exact(count) => count,
        }
    }
}

/// Limits of the native code for one entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NativeLimits {
    /// `GuestRegs::loop_budget`
    loop_budget: u64,
    /// A transfer to another region needs a count below this one, relative to
    /// the entry. 0 permits none.
    chained: u64,
}

impl NativeLimits {
    /// Limits with which the code retires at most `left` instructions. No region
    /// of the chain retires more than `slice` of them between two checks, and
    /// the first one at most `first_slice`. `loops` says that the first region
    /// has used up its last loop budget. Returns `None` if even one slice can
    /// be too long.
    ///
    /// Each region behind a transfer runs one slice and then one for every unit
    /// of the budget but one. That is `loop_budget` slices behind the last
    /// transfer, which counts less than `chained`.
    fn exact(left: u64, slice: u64, first_slice: u64, loops: bool) -> Option<Self> {
        let loop_budget = (left / (LOOP_SHARE * slice)).min(JIT_DEFAULT_LOOP_BUDGET);
        if loop_budget != 0 && !loops {
            return Some(Self {
                loop_budget,
                chained: left - loop_budget * slice + 1,
            });
        }
        let loop_budget = (left / first_slice).min(JIT_DEFAULT_LOOP_BUDGET);
        (loop_budget != 0).then_some(Self {
            loop_budget,
            chained: 0,
        })
    }
}

/// State of the CPU under which its regions can follow one another.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ChainKey {
    mode_tag: u64,
    cs_base: u64,
    /// Last offset in CS, which the mode tag of compatibility mode does not
    /// contain.
    code_limit: u64,
    cr3: u64,
    /// Controls that an instruction fetch depends on.
    fetch_controls: u64,
    code_page_epoch: u64,
    /// Whether the regions have to respect a [`ChainLimit::Exact`], and the
    /// addresses for that.
    is_exact: bool,
    pc_bounds: Option<(u64, u64)>,
}

/// What the check of an entry depends on.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Generations {
    /// Translations for one CR3 and the global ones.
    translations: (u64, u64),
    /// The last comparison of code with the memory.
    comparison: u64,
}

/// Regions that native code can continue in without the run loop.
///
/// Every entry is a region of the region table whose source pages the CPU has
/// checked and watches for stores. Whatever takes a region out of that table
/// clears this one.
#[derive(Default)]
pub(in crate::cpu) struct NativeChain {
    tables: [ChainTable; TABLES],
    /// The table for the state of the CPU.
    current: usize,
    /// Number of changes between the tables.
    changes: u64,
}

impl NativeChain {
    /// Remove every entry.
    pub(in crate::cpu) fn clear(&mut self) {
        self.tables.iter_mut().for_each(ChainTable::clear);
    }

    fn table(&mut self) -> &mut ChainTable {
        &mut self.tables[self.current]
    }

    /// Select the table for `key`. If there is none, it takes the place of the
    /// one that has been out of use for the longest time.
    fn select(&mut self, key: ChainKey) -> &mut ChainTable {
        if self.tables[self.current].key != Some(key) {
            self.changes += 1;
            let known = self.tables.iter().position(|table| table.key == Some(key));
            self.current = known.unwrap_or_else(|| {
                let last_use = |index: &usize| self.tables[*index].last_use;
                let oldest = (0..TABLES).min_by_key(last_use).unwrap_or_default();
                self.tables[oldest].restart(key);
                oldest
            });
            self.tables[self.current].last_use = self.changes;
        }
        self.table()
    }

    /// Number of entries for the state of the CPU, for tests.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.tables[self.current].filled.len()
    }
}

/// The part of [`NativeChain`] for one state of the CPU.
#[derive(Default)]
struct ChainTable {
    /// Table for `GuestRegs::chain_table`, empty until its first use.
    entries: Vec<X86ChainEntry>,
    /// The region of each entry, which owns the code that the entry refers to.
    regions: Vec<Option<Arc<JitRegion>>>,
    /// Slots that have an entry.
    filled: Vec<u16>,
    /// Linear and physical addresses of the source pages of all entries.
    pages: Vec<(u64, u64)>,
    key: Option<ChainKey>,
    /// With which the CPU has checked `pages` and `regions`.
    generations: Generations,
    /// Value of [`NativeChain::changes`] at the last change to this table.
    last_use: u64,
    /// Whether the code of an entry has guest vector registers.
    uses_vector: bool,
    /// Whether the code of an entry has x87 instructions.
    uses_x87: bool,
    /// Whether the code of an entry has operations of `is_system_query`, or a
    /// callout.
    uses_system: bool,
    /// Whether the code of an entry reads the time.
    uses_timestamp: bool,
    /// Largest [`JitRegion::max_slice_insns`] of the entries.
    max_slice: u64,
}

impl ChainTable {
    /// Start an empty table for `key`.
    fn restart(&mut self, key: ChainKey) {
        if self.entries.is_empty() {
            self.entries = vec![X86ChainEntry::EMPTY; X86_CHAIN_ENTRIES];
            self.regions = vec![None; X86_CHAIN_ENTRIES];
        }
        self.clear();
        self.key = Some(key);
    }

    /// Remove every entry.
    fn clear(&mut self) {
        for slot in self.filled.drain(..) {
            let slot = usize::from(slot);
            self.entries[slot] = X86ChainEntry::EMPTY;
            self.regions[slot] = None;
        }
        self.pages.clear();
        self.uses_vector = false;
        self.uses_x87 = false;
        self.uses_system = false;
        self.uses_timestamp = false;
        self.max_slice = 0;
    }

    /// Let native code that ends at `guest_pc` continue in `region`. Returns
    /// whether the table has an entry for `guest_pc` now.
    fn insert(&mut self, guest_pc: u64, region: &Arc<JitRegion>) -> bool {
        let first = x86_chain_slot(guest_pc);
        let second = first + 1;
        if [first, second]
            .iter()
            .any(|&slot| self.entries[slot].guest_pc == guest_pc)
        {
            return true;
        }
        let offset = region.entry_offset_at(guest_pc);
        let vector_state = region.vector_state();
        let Some(entry) = region.exec.chain_entry(guest_pc, offset, vector_state) else {
            return false;
        };
        let Some(pages) = region.source_page_addresses() else {
            return false;
        };
        for page in pages {
            if !self.pages.contains(&page) {
                self.pages.push(page);
            }
        }
        let has_free_second = self.regions[first].is_some() && self.regions[second].is_none();
        let slot = if has_free_second { second } else { first };
        self.entries[slot] = entry;
        if self.regions[slot].replace(Arc::clone(region)).is_none() {
            self.filled.push(slot as u16);
        }
        self.uses_vector |= region.uses_vector;
        self.uses_x87 |= region.uses_x87_environment_state;
        self.uses_system |= region.uses_system_state;
        self.uses_timestamp |= region.uses_timestamp;
        self.max_slice = self.max_slice.max(region.max_slice_insns.unwrap_or(1));
        true
    }

    /// Whether every entry is as good as at `generations`. Most translations are
    /// the same after a flush of the TLB. Each time slice in user mode starts
    /// with one.
    fn is_current(&self, generations: Generations, mmu: &mut Mmu, sregs: &SystemRegisters) -> bool {
        let mut pages = self.pages.iter();
        let mut regions = self.filled.iter();
        (self.generations.translations == generations.translations
            || pages.all(|&(page, address)| {
                mmu.translate(page, AccessType::Execute, sregs)
                    .is_ok_and(|current| current == address)
            }))
            && (self.generations.comparison == generations.comparison
                || regions.all(|&slot| {
                    self.regions[usize::from(slot)]
                        .as_ref()
                        .is_none_or(|region| region.source_is_unchanged(mmu))
                }))
    }
}

/// Whether the region reads a clock that counts instructions. The CPU advances
/// it behind native code.
fn needs_current_clock(region: &JitRegion) -> bool {
    region.uses_timestamp && rax_core::timing::retired_counter().is_some()
}

impl X86_64Vcpu {
    /// Prepare the chain table for the state of the CPU. `is_exact` tells whether
    /// the limit of the chain is exact. Returns whether native code can use the
    /// table. Without it, every region needs a check of its own.
    pub(super) fn jit_select_chain(&mut self, mode_tag: u64, is_exact: bool) -> bool {
        #[cfg(feature = "debug")]
        if self.single_step || !self.debug_breakpoints.is_empty() {
            return false;
        }
        if !self.jit_chained_calls {
            return false;
        }
        let Some((tlb, cr3, context)) = self.mmu.jit_exec_validation_key(&self.sregs) else {
            return false;
        };
        // The upper half of the context numbers the comparisons.
        let key = ChainKey {
            mode_tag,
            cs_base: self.sregs.cs.base,
            code_limit: self.code_limit(),
            cr3,
            fetch_controls: context & 0xFFFF_FFFF,
            code_page_epoch: self.mmu.code_page_epoch(),
            is_exact,
            pc_bounds: self.jit_pc_bounds,
        };
        let generations = Generations {
            translations: (tlb, self.mmu.global_generation()),
            comparison: context >> 32,
        };
        let table = self.jit_chain.select(key);
        if table.generations != generations {
            if !table.is_current(generations, &mut self.mmu, &self.sregs) {
                table.clear();
            }
            table.generations = generations;
        }
        if table.uses_timestamp && rax_core::timing::retired_counter().is_some() {
            // Its entries are from a run with another clock.
            table.clear();
        }
        true
    }

    /// Run `first`, which starts at `first_rip`, and the regions behind it.
    /// `batch` counts the instructions, up to `limit`.
    ///
    /// Returns to the caller up to `max_hops` times without a table entry. The
    /// first result tells whether the last region has completed no instruction,
    /// the second one whether the next region is missing. Returns `None` without
    /// native execution if every region has to return to the run loop.
    ///
    /// With [`ChainLimit::Exact`], the caller has checked that one slice of
    /// `first` is not too long and that `first` is within `jit_pc_bounds`.
    pub(crate) fn jit_run_fast_chain(
        &mut self,
        first: &Arc<JitRegion>,
        first_rip: u64,
        mut mode_tag: u64,
        batch: &mut u64,
        max_hops: usize,
        limit: ChainLimit,
    ) -> Option<(bool, bool)> {
        use std::sync::OnceLock;

        static VERIFY: OnceLock<bool> = OnceLock::new();
        static TRACE: OnceLock<bool> = OnceLock::new();
        if self.apx_enabled()
            || self.mmu.records_everything()
            || self.jit_mem_trace.is_some()
            || self.jit_mem_log.is_some()
            || *VERIFY.get_or_init(|| std::env::var_os("RAX_JIT_VERIFY").is_some())
            || *TRACE.get_or_init(|| std::env::var_os("RAX_JIT_TRACE").is_some())
            || needs_current_clock(first)
        {
            return None;
        }
        // The dispatcher has checked the source pages of this region.
        debug_assert!(first.fast_chainable);

        self.jit_vsib_resume_pc = None;
        self.materialize_flags();
        let mut gr = self
            .jit_guest_regs_pool
            .pop()
            .unwrap_or_else(Self::new_jit_guest_regs);
        self.jit_begin_direct_stores();
        self.load_chain_state(&mut gr);
        // No region of the chain changes the state that the table depends on:
        // none loads a control register, a callout that changes the mode ends the
        // chain, and code writes and kicks wait for the run loop. The transfers
        // between the regions select again.
        let is_exact = matches!(limit, ChainLimit::Exact(_));
        let max_batch = limit.instructions();
        let mut has_table = self.jit_select_chain(mode_tag, is_exact);
        if has_table {
            gr.chain_table = self.jit_chain.table().entries.as_ptr() as u64;
        }
        gr.chain_stop = self.mmu.native_chain_stop() as u64;

        let gr_ptr: *mut GuestRegs = &mut *gr;
        let prev_guest_regs = self.jit_active_guest_regs;
        self.jit_active_guest_regs = ActiveGuestRegsPtr::from_ptr(gr_ptr);
        let mut region = Arc::clone(first);
        let mut rip = first_rip;
        let mut has_vectors = false;
        let mut has_x87 = false;
        let mut has_system = false;
        let mut deopted_at_current_rip = false;
        let mut missed_chain_target = false;
        let mut loops = false;

        'chain: for hop in 0..max_hops {
            // This also watches the source pages, which an entry relies on.
            self.jit_enter_region(&region);
            let table = self.jit_chain.table();
            let has_entry = has_table && table.insert(rip, &region);
            let (uses_vector, uses_x87) = (table.uses_vector, table.uses_x87);
            let uses_system = table.uses_system || region.uses_system_state;
            let left = max_batch.saturating_sub(*batch);
            let limits = if is_exact {
                let first_slice = region.max_slice_insns.unwrap_or(1);
                let slice = table.max_slice.max(first_slice);
                NativeLimits::exact(left, slice, first_slice, loops || !has_table)
            } else {
                // With a limit of one instruction, the chain is one region.
                let most = if self.jit_counts_transfers() { 1 } else { left };
                Some(NativeLimits {
                    loop_budget: JIT_DEFAULT_LOOP_BUDGET,
                    chained: if has_table { left.min(most) } else { 0 },
                })
            };
            let Some(limits) = limits else {
                self.jit_leave_region();
                break;
            };
            if !has_vectors && (region.uses_vector || uses_vector) {
                self.load_vector_lanes(&mut gr);
                gr.k = self.regs.k;
                has_vectors = true;
            }
            if !has_x87 && (region.uses_x87_environment_state || uses_x87) {
                self.marshal_x87_to_jit_entry(&mut gr);
                has_x87 = true;
            }
            if !has_system && uses_system {
                self.load_system_registers(&mut gr);
                has_system = true;
            }
            gr.exit_pc = rip;
            gr.loop_budget = limits.loop_budget;
            let before = gr.retired_count;
            gr.chain_limit = match limits.chained {
                0 => 0,
                count => before.saturating_add(count),
            };
            // SAFETY: `gr_ptr` points to the register file above, which only
            // this execution uses until it returns. The chain table and its
            // regions stay as they are meanwhile, because only the run loop
            // changes them, and `region` keeps its own code alive.
            unsafe {
                if has_entry && gr.chain_limit > before {
                    ExecMem::run_chain(gr_ptr);
                } else {
                    gr.vector_active = region.vector_state();
                    region.exec.run_ptr(region.entry_offset_at(rip), gr_ptr);
                }
            }
            gr.vector_active = X86_VECTOR_STATE_INACTIVE;
            self.jit_leave_region();
            let retired = gr.retired_count.wrapping_sub(before);
            *batch = batch.saturating_add(retired);
            self.jit_count_run(rip, gr.exit_pc, retired);
            debug_assert!(!is_exact || *batch <= max_batch);
            loops = gr.loop_budget <= 1 && (limits.loop_budget > 1 || limits.chained != 0);

            // With a chain, the exit can belong to another region than `region`.
            let mut next_rip = gr.exit_pc;
            if self.jit_callout_exit.is_some() {
                break;
            }
            // The caller interprets this instruction, also with a pending kick:
            // the run loop of a batch leaves kicks alone and would come back here.
            if retired == 0 && next_rip == rip {
                deopted_at_current_rip = true;
                break;
            }
            if self.user_trap_pending().is_some()
                || self.mmu.has_smc_dirty()
                || self.kick.is_pending()
                || gr.stack_flags_rflags_valid != 0
                || gr.interrupt_inhibit != 0
            {
                break;
            }
            // LDMXCSR has changed the masks, which select the regions.
            let masks_exceptions = jit_mxcsr_masks_all_exceptions(gr.mxcsr);
            if masks_exceptions != (mode_tag & JIT_TAG_MXCSR_MASKED != 0) {
                break;
            }
            if *batch >= max_batch || hop + 1 >= max_hops {
                break;
            }
            if self.must_stop_chain_at(next_rip) {
                break;
            }
            let mut key = (self.jit_cache_pc(next_rip), mode_tag);
            let mut entry = self.jit_cache.get(&key).cloned();
            // A transfer can lead to the next one, for example a far RET to
            // another far CALL.
            while !entry.as_ref().is_some_and(Option::is_some) {
                let counted = gr.retired_count;
                let is_long = self.sregs.cs.l;
                let transfers = if is_long {
                    self.jit_transfer_privilege(&mut gr)
                } else {
                    self.jit_transfer_segment(&mut gr)
                };
                if !transfers {
                    break;
                }
                *batch = batch.saturating_add(gr.retired_count.wrapping_sub(counted));
                next_rip = gr.exit_pc;
                // IRETQ may have marked a descriptor on a code page as accessed,
                // changed the mode, set TF or opened an interrupt window. Behind
                // the other transfers, `gr` is the state for any mode.
                let new_tag = self.jit_mode_tag();
                if *batch >= max_batch
                    || gr.stack_flags_rflags_valid != 0
                    || self.jit_callout_exit.is_some()
                    || self.mmu.has_smc_dirty()
                    || self.kick.is_pending()
                    || self.has_open_interrupt_window()
                    || is_long && new_tag != mode_tag
                    || self.jit_disabled_for_debugger()
                    || self.must_stop_chain_at(next_rip)
                {
                    break 'chain;
                }
                mode_tag = new_tag;
                key.1 = new_tag;
                has_table = self.jit_select_chain(mode_tag, is_exact);
                if has_table {
                    gr.chain_table = self.jit_chain.table().entries.as_ptr() as u64;
                }
                key.0 = self.jit_cache_pc(next_rip);
                entry = self.jit_cache.get(&key).cloned();
            }
            let restored = || self.jit_restore_region(key, !is_exact).map(Some);
            let Some(entry) = entry.or_else(restored) else {
                missed_chain_target = true;
                break;
            };
            let can_follow =
                |next: &Arc<JitRegion>| next.fast_chainable && !needs_current_clock(next);
            let Some(next) = entry.filter(can_follow) else {
                break;
            };
            if !self.jit_source_pages_accessible(&next) {
                break;
            }
            if is_exact && !self.jit_respects_limits(&next) {
                break;
            }
            region = next;
            rip = next_rip;
        }

        self.jit_active_guest_regs = prev_guest_regs;
        self.jit_end_direct_stores();
        if has_vectors {
            self.store_vector_lanes(&gr);
            self.regs.k = gr.k;
        }
        if has_x87 {
            self.marshal_x87_from_jit_exit(&gr);
        }
        if has_system {
            self.store_system_registers(&gr);
        }
        self.store_chain_state(&gr);
        self.jit_guest_regs_pool.push(gr);
        Some((deopted_at_current_rip, missed_chain_target))
    }

    /// Region for `key` of the region table that has run in another address
    /// space, or before the guest invalidated its translations. A new process
    /// needs hundreds of regions of the kernel and of its parent, and the chain
    /// would have to start again behind each of them. `allow_call` is the policy
    /// that it was compiled with.
    fn jit_restore_region(&mut self, key: (u64, u64), allow_call: bool) -> Option<Arc<JitRegion>> {
        if self.jit_cache.len() >= JIT_CACHE_CAP {
            return None;
        }
        let region = self.jit_unwritten_translation(key, allow_call)?;
        self.jit_insert_continuations(&region, key.1);
        self.jit_cache.insert(key, Some(Arc::clone(&region)));
        Some(region)
    }

    /// Whether the run loop has to stop at `rip`, for the debugger or because it
    /// is outside of the addresses for this run.
    fn must_stop_chain_at(&self, rip: u64) -> bool {
        #[cfg(feature = "debug")]
        if !self.single_step && self.debug_breakpoints.contains(&rip) {
            return true;
        }
        self.jit_pc_bounds
            .is_some_and(|(low, high)| rip < low || rip >= high)
    }

    /// Whether a run with a [`ChainLimit::Exact`] can enter `region`: it has a
    /// bound for its instructions, no instruction outside of `jit_pc_bounds`,
    /// and none that would miss instructions in the retired clock.
    pub(in crate::cpu) fn jit_respects_limits(&self, region: &JitRegion) -> bool {
        region.max_slice_insns.is_some()
            && region.is_within(self.jit_pc_bounds)
            && !needs_current_clock(region)
    }

    /// Fill `gr` for regions that compute with registers and guest memory, and
    /// for the instructions of `is_kernel_control`.
    fn load_chain_state(&mut self, gr: &mut GuestRegs) {
        gr.retired_count = self.insn_count;
        gr.retirement_active = 1;
        gr.ctx = self as *mut X86_64Vcpu as u64;
        gr.stack_flags_rflags_valid = 0;
        gr.x86_vsib_frontier_lane_plus_one = 0;
        gr.x86_vsib_instruction_ordinal = 0;
        gr.io_request = 0;
        gr.insn_fallback_fn = rax_jit_exec_chained_insn as usize as u64;
        gr.vector_active = X86_VECTOR_STATE_INACTIVE;
        gr.mmx_active = 0;
        gr.x87_state_active = 0;
        gr.x87_payload_active = 0;
        gr.xmm_state_active = 0;
        gr.mxcsr_state_active = 0;
        gr.mxcsr = self.mxcsr;
        gr.fs_base = self.sregs.fs.base;
        gr.gs_base = self.sregs.gs.base;
        gr.pkru = self.pkru;
        gr.cr0 = self.sregs.cr0;
        gr.cr4 = self.sregs.cr4;
        gr.efer = self.sregs.efer;
        gr.cs_l = u64::from(self.sregs.cs.l);
        if !self.sregs.cs.l {
            // A callout that loads a segment register brings these up to date.
            gr.cs_base = self.sregs.cs.base;
            gr.ds_base = self.sregs.ds.base;
            gr.es_base = self.sregs.es.base;
            gr.ss_base = self.sregs.ss.base;
            gr.near_target_limit = u64::from(self.jit_near_target_limit());
        }
        self.load_privilege_level(gr);
        gr.apx_enabled = 0;
        gr.gpr[0] = self.regs.rax;
        gr.gpr[1] = self.regs.rcx;
        gr.gpr[2] = self.regs.rdx;
        gr.gpr[3] = self.regs.rbx;
        gr.gpr[4] = self.regs.rsp;
        gr.gpr[5] = self.regs.rbp;
        gr.gpr[6] = self.regs.rsi;
        gr.gpr[7] = self.regs.rdi;
        gr.gpr[8] = self.regs.r8;
        gr.gpr[9] = self.regs.r9;
        gr.gpr[10] = self.regs.r10;
        gr.gpr[11] = self.regs.r11;
        gr.gpr[12] = self.regs.r12;
        gr.gpr[13] = self.regs.r13;
        gr.gpr[14] = self.regs.r14;
        gr.gpr[15] = self.regs.r15;
        gr.kernel_gs_base = self.kernel_gs_base;
        load_native_rflags(gr, self.regs.rflags);
        self.load_interrupt_shadow(gr);
        gr.chain_limit = 0;
        self.refresh_jit_fast_tlb_ptrs(gr, true);
        gr.exit_request_ptr = self.kick.bits_ptr() as u64;
    }

    /// Take over the results of a chain.
    fn store_chain_state(&mut self, gr: &GuestRegs) {
        self.insn_count = gr.retired_count;
        self.mxcsr = gr.mxcsr;
        self.sregs.gs.base = gr.gs_base;
        self.kernel_gs_base = gr.kernel_gs_base;
        self.regs.rax = gr.gpr[0];
        self.regs.rcx = gr.gpr[1];
        self.regs.rdx = gr.gpr[2];
        self.regs.rbx = gr.gpr[3];
        self.regs.rsp = gr.gpr[4];
        self.regs.rbp = gr.gpr[5];
        self.regs.rsi = gr.gpr[6];
        self.regs.rdi = gr.gpr[7];
        self.regs.r8 = gr.gpr[8];
        self.regs.r9 = gr.gpr[9];
        self.regs.r10 = gr.gpr[10];
        self.regs.r11 = gr.gpr[11];
        self.regs.r12 = gr.gpr[12];
        self.regs.r13 = gr.gpr[13];
        self.regs.r14 = gr.gpr[14];
        self.regs.r15 = gr.gpr[15];
        self.regs.rflags = if gr.stack_flags_rflags_valid == 1 {
            gr.stack_flags_rflags
        } else {
            merge_native_rflags(
                gr.fixed_rflags,
                gr.rflags,
                gr.ac_flag != 0,
                gr.interrupt_flags,
            )
        };
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        self.interrupt_inhibit = gr.inhibits_interrupts();
        self.regs.rip = gr.exit_pc;
        self.lazy_flags = LazyFlags {
            op: LazyFlagOp::None,
            ..Default::default()
        };
    }
}
