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
use super::{
    ActiveGuestRegsPtr, JIT_DEFAULT_LOOP_BUDGET, JitRegion, load_native_rflags, merge_native_rflags,
};
use crate::cpu::{LazyFlagOp, LazyFlags, X86_64Vcpu};
use crate::memory::{AccessType, Mmu};
use rax_state::snapshot::SystemRegisters;

/// States of the CPU that keep their tables. A system call and its return change
/// between two of them, and a switch to another process adds two more.
const TABLES: usize = 8;

/// State of the CPU under which its regions can follow one another.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ChainKey {
    mode_tag: u64,
    cs_base: u64,
    cr3: u64,
    /// Controls that an instruction fetch depends on.
    fetch_controls: u64,
    code_page_epoch: u64,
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

impl X86_64Vcpu {
    /// Prepare the chain table for the state of the CPU. Returns whether native
    /// code can use it. Without it, every region needs a check of its own.
    pub(super) fn jit_select_chain(&mut self, mode_tag: u64) -> bool {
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
            cr3,
            fetch_controls: context & 0xFFFF_FFFF,
            code_page_epoch: self.mmu.code_page_epoch(),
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
        true
    }

    /// Run `first`, which starts at `first_rip`, and the regions behind it.
    ///
    /// Returns to the caller up to `max_hops` times without a table entry, and
    /// as soon as `batch` has counted `poll_stride` instructions. The first
    /// result tells whether the last region has completed no instruction, the
    /// second one whether the next region is missing. Returns `None` without
    /// native execution if every region has to return to the run loop.
    pub(crate) fn jit_run_fast_chain(
        &mut self,
        first: &Arc<JitRegion>,
        first_rip: u64,
        mode_tag: u64,
        batch: &mut u64,
        max_hops: usize,
        poll_stride: u64,
    ) -> Option<(bool, bool)> {
        use std::sync::OnceLock;

        static VERIFY: OnceLock<bool> = OnceLock::new();
        static TRACE: OnceLock<bool> = OnceLock::new();
        if self.apx_enabled()
            || self.mmu.mem_rec_on()
            || self.jit_mem_trace.is_some()
            || self.jit_mem_log.is_some()
            || *VERIFY.get_or_init(|| std::env::var_os("RAX_JIT_VERIFY").is_some())
            || *TRACE.get_or_init(|| std::env::var_os("RAX_JIT_TRACE").is_some())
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
        // none loads a control or segment register, and code writes and kicks
        // wait for the run loop. A change of the privilege level selects again.
        let mut has_table = self.jit_select_chain(mode_tag);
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
        let mut deopted_at_current_rip = false;
        let mut missed_chain_target = false;

        for hop in 0..max_hops {
            // This also watches the source pages, which an entry relies on.
            self.jit_enter_region(&region);
            let table = self.jit_chain.table();
            let has_entry = has_table && table.insert(rip, &region);
            let (uses_vector, uses_x87) = (table.uses_vector, table.uses_x87);
            if !has_vectors && (region.uses_vector || uses_vector) {
                self.load_vector_lanes(&mut gr);
                gr.k = self.regs.k;
                gr.mxcsr = self.mxcsr;
                has_vectors = true;
            }
            if !has_x87 && (region.uses_x87_environment_state || uses_x87) {
                self.marshal_x87_to_jit_entry(&mut gr);
                has_x87 = true;
            }
            gr.exit_pc = rip;
            gr.loop_budget = JIT_DEFAULT_LOOP_BUDGET;
            let before = gr.retired_count;
            gr.chain_limit = if has_table {
                before.saturating_add(poll_stride.saturating_sub(*batch))
            } else {
                0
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
            debug_assert!(self.jit_callout_exit.is_none(), "no region has a callout");
            let retired = gr.retired_count.wrapping_sub(before);
            *batch = batch.saturating_add(retired);

            if self.user_trap_pending().is_some()
                || self.mmu.has_smc_dirty()
                || self.kick.is_pending()
                || gr.stack_flags_rflags_valid != 0
                || gr.interrupt_inhibit != 0
            {
                break;
            }
            // With a chain, the exit can belong to another region than `region`.
            let mut next_rip = gr.exit_pc;
            if retired == 0 && next_rip == rip {
                deopted_at_current_rip = true;
                break;
            }
            if *batch >= poll_stride || hop + 1 >= max_hops {
                break;
            }
            if self.has_breakpoint_in_chain(next_rip) {
                break;
            }
            let mut key = (self.jit_cache_pc(next_rip), mode_tag);
            let mut entry = self.jit_cache.get(&key).cloned();
            let has_region = entry.as_ref().is_some_and(Option::is_some);
            if !has_region && self.jit_transfer_privilege(&mut gr) {
                *batch = batch.saturating_add(1);
                next_rip = gr.exit_pc;
                // IRETQ may have marked a descriptor on a code page as accessed,
                // changed the mode or set TF.
                if *batch >= poll_stride
                    || self.mmu.has_smc_dirty()
                    || self.jit_mode_tag() != mode_tag
                    || self.jit_disabled_for_debugger()
                    || self.has_breakpoint_in_chain(next_rip)
                {
                    break;
                }
                has_table = self.jit_select_chain(mode_tag);
                if has_table {
                    gr.chain_table = self.jit_chain.table().entries.as_ptr() as u64;
                }
                key.0 = self.jit_cache_pc(next_rip);
                entry = self.jit_cache.get(&key).cloned();
            }
            let Some(entry) = entry.or_else(|| self.jit_restore_region(key).map(Some)) else {
                missed_chain_target = true;
                break;
            };
            let Some(next) = entry.filter(|next| next.fast_chainable) else {
                break;
            };
            if !self.jit_source_pages_accessible(&next) {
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
            self.mxcsr = gr.mxcsr;
        }
        if has_x87 {
            self.marshal_x87_from_jit_exit(&gr);
        }
        self.store_chain_state(&gr);
        self.jit_guest_regs_pool.push(gr);
        Some((deopted_at_current_rip, missed_chain_target))
    }

    /// Region for `key` of the region table that has run in another address
    /// space, or before the guest invalidated its translations. A new process
    /// needs hundreds of regions of the kernel and of its parent, and the chain
    /// would have to start again behind each of them.
    fn jit_restore_region(&mut self, key: (u64, u64)) -> Option<Arc<JitRegion>> {
        if self.jit_cache.len() >= JIT_CACHE_CAP {
            return None;
        }
        let region = self.jit_unwritten_translation(key, true)?;
        self.jit_insert_continuations(&region, key.1);
        self.jit_cache.insert(key, Some(Arc::clone(&region)));
        Some(region)
    }

    /// Whether the run loop has to stop at `rip` for the debugger.
    fn has_breakpoint_in_chain(&self, _rip: u64) -> bool {
        #[cfg(feature = "debug")]
        if !self.single_step && self.debug_breakpoints.contains(&_rip) {
            return true;
        }
        false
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
        gr.vector_active = X86_VECTOR_STATE_INACTIVE;
        gr.mmx_active = 0;
        gr.x87_state_active = 0;
        gr.x87_payload_active = 0;
        gr.xmm_state_active = 0;
        gr.mxcsr_state_active = 0;
        gr.fs_base = self.sregs.fs.base;
        gr.gs_base = self.sregs.gs.base;
        gr.pkru = self.pkru;
        gr.cr0 = self.sregs.cr0;
        gr.cr4 = self.sregs.cr4;
        gr.efer = self.sregs.efer;
        gr.cs_l = u64::from(self.sregs.cs.l);
        if !self.sregs.cs.l {
            // No region of the chain can load a segment register.
            gr.cs_base = self.sregs.cs.base;
            gr.ds_base = self.sregs.ds.base;
            gr.es_base = self.sregs.es.base;
            gr.ss_base = self.sregs.ss.base;
        }
        gr.cpl = u64::from(self.sregs.cs.selector & 3);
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
