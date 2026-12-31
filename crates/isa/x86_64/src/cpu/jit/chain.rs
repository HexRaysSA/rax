//! Execution of consecutive regions with the guest registers in `GuestRegs`.
//!
//! A region that ends at a branch, a guest call or a return continues in the
//! next region without the run loop. The native code finds the next region in
//! the table of [`NativeChain`] (see `runtime/x86_64/chain.rs` in `rax-smir`).
//! If the table has no entry, [`X86_64Vcpu::jit_run_fast_chain`] looks for the
//! region in the region table of the CPU, checks its source pages, enters it and
//! adds it to the table. SYSCALL, SYSRETQ and IRETQ have entries, too. Their
//! routine calls [`rax_jit_change_level`], which selects another table.

use std::sync::Arc;

use rax_smir::abi::x86_64::{
    GuestRegs, X86_CHAIN_ENTRIES, X86_MMX_IN_STATE, X86_VECTOR_STATE_INACTIVE,
    X86_VECTORS_IN_STATE, X86ChainEntry, X86LevelChange, x86_chain_slot,
};
use rax_smir::runtime::{ExecMem, x86_level_change_entry};
use rax_smir_x86_64::lower::X86_LINKED_ENTRY_DISTANCE;

use super::admission::JIT_CACHE_CAP;
use super::fallback::rax_jit_exec_chained_insn;
use super::state::{JIT_TAG_MXCSR_MASKED, jit_mxcsr_masks_all_exceptions};
use super::{
    ActiveGuestRegsPtr, JIT_LOOP_INSTRUCTIONS, JitRegion, load_native_rflags, native_rflags,
};
use crate::cpu::{LazyFlagOp, LazyFlags, X86_64Vcpu};
use crate::flags;
use crate::memory::{AccessType, Mmu};
use rax_state::snapshot::SystemRegisters;

/// States of the CPU that keep their tables. A system call and its return change
/// between two of them, and a switch to another process adds two more.
const TABLES: usize = 8;

/// ES of the x87 status word: an unmasked exception is pending.
const X87_ERROR_SUMMARY: u16 = 1 << 7;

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

/// Limits of the native code for one entry, relative to the count there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NativeLimits {
    /// Another pass of a loop needs a count below this one.
    loops: u64,
    /// A transfer to another region needs a count below this one. 0 permits
    /// none.
    chained: u64,
}

impl NativeLimits {
    /// Limits with which the code retires at most `left` instructions. No region
    /// of the chain retires more than `slice` of them between two checks, and
    /// the first one at most `first_slice`. Returns `None` if even one slice can
    /// be too long. If those of the other regions can, no region follows.
    fn exact(left: u64, slice: u64, first_slice: u64) -> Option<Self> {
        let most = |slice| left.checked_sub(slice).map(|behind| behind + 1);
        if let Some(count) = most(slice) {
            return Some(Self {
                loops: count,
                chained: count,
            });
        }
        most(first_slice).map(|loops| Self { loops, chained: 0 })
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
    /// The chain that runs now.
    running: RunningChain,
    /// Whether an instruction of the running regions has changed the state that
    /// selects the table, or has taken the guest to the handler of an exception.
    changed_state: bool,
    /// MXCSR that an interpreted instruction has left behind for native code with
    /// vector registers, if it permits an exception and the host cannot hold
    /// that. The native code stores the value of the host when it ends.
    pub(super) unmasked_mxcsr: Option<u32>,
    /// Changes of the privilege level that the run loop has executed.
    #[cfg(test)]
    pub(super) level_changes: u64,
}

/// What a chain requires of a table that native code selects.
#[derive(Clone, Copy, Default)]
struct RunningChain {
    /// Whether the chain has a [`ChainLimit::Exact`].
    is_exact: bool,
    /// Longest slice for which the limits of an exact chain leave room.
    slice: u64,
    loaded: LoadedState,
    /// Whether an x87 exception is pending, for which native MMX instructions do
    /// not check. No native code raises or leaves one.
    has_x87_error: bool,
}

/// Registers that not every chain has in `GuestRegs`.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct LoadedState {
    /// The vector registers and the opmasks.
    pub(super) vectors: bool,
    pub(super) mmx: bool,
    pub(super) x87: bool,
    /// The registers of `load_system_registers`.
    pub(super) system: bool,
}

impl LoadedState {
    /// What the code of `region` needs.
    fn of(region: &JitRegion) -> Self {
        Self {
            vectors: region.uses_vector || region.uses_xmm_state,
            mmx: region.uses_mmx,
            x87: region.uses_x87_environment_state || region.uses_x87_tag_state,
            system: region.uses_system_state,
        }
    }

    fn with(self, other: Self) -> Self {
        Self {
            vectors: self.vectors || other.vectors,
            mmx: self.mmx || other.mmx,
            x87: self.x87 || other.x87,
            system: self.system || other.system,
        }
    }

    fn contains(self, other: Self) -> bool {
        self.with(other) == self
    }

    /// Tell callouts and helpers which registers are in `gr`.
    fn mark(self, gr: &mut GuestRegs) {
        let marked = |is_loaded, marker| if is_loaded { marker } else { 0 };
        gr.xmm_state_active = marked(self.vectors, X86_VECTORS_IN_STATE);
        gr.mmx_active = marked(self.mmx, X86_MMX_IN_STATE);
        gr.x87_state_active = self.x87.into();
        gr.x87_payload_active = self.x87.into();
    }
}

impl NativeChain {
    /// Remove every entry.
    pub(in crate::cpu) fn clear(&mut self) {
        self.tables.iter_mut().for_each(ChainTable::clear);
    }

    /// Let the running chain select its table again when the native code ends.
    pub(super) fn note_changed_state(&mut self) {
        self.changed_state = true;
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

/// What an entry of a [`ChainTable`] stands for.
enum ChainTarget {
    /// The region owns the code that the entry refers to.
    Region(Arc<JitRegion>),
    /// An instruction that a routine of `rax-smir` executes.
    LevelChange(LevelChangeSource),
}

/// The bytes of a SYSCALL, SYSRET or IRETQ, which are in one page.
struct LevelChangeSource {
    /// Physical address.
    address: u64,
    code: Vec<u8>,
}

impl ChainTarget {
    /// Whether the memory still has the code of the target.
    fn source_is_unchanged(&self, mmu: &Mmu) -> bool {
        match self {
            Self::Region(region) => region.source_is_unchanged(mmu),
            Self::LevelChange(source) => mmu.holds_code(source.address, &source.code),
        }
    }
}

/// The part of [`NativeChain`] for one state of the CPU.
#[derive(Default)]
struct ChainTable {
    /// Table for `GuestRegs::chain_table`, empty until its first use.
    entries: Vec<X86ChainEntry>,
    /// The target of each entry.
    targets: Vec<Option<ChainTarget>>,
    /// Slots that have an entry.
    filled: Vec<u16>,
    /// Linear and physical addresses of the source pages of all entries.
    pages: Vec<(u64, u64)>,
    key: Option<ChainKey>,
    /// With which the CPU has checked `pages` and `targets`.
    generations: Generations,
    /// Value of [`NativeChain::changes`] at the last change to this table.
    last_use: u64,
    /// The registers that the code of the entries needs.
    uses: LoadedState,
    /// Whether the code of an entry must not run with a pending x87 exception.
    uses_x87_tags: bool,
    /// Whether the code of an entry has a serializing instruction.
    serializes: bool,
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
            self.targets.resize_with(X86_CHAIN_ENTRIES, || None);
        }
        self.clear();
        self.key = Some(key);
    }

    /// Remove every entry.
    fn clear(&mut self) {
        for slot in self.filled.drain(..) {
            let slot = usize::from(slot);
            self.entries[slot] = X86ChainEntry::EMPTY;
            self.targets[slot] = None;
        }
        self.pages.clear();
        self.uses = LoadedState::default();
        self.uses_x87_tags = false;
        self.serializes = false;
        self.uses_timestamp = false;
        self.max_slice = 0;
    }

    /// Let native code that ends at `guest_pc` continue in `region`. Returns
    /// whether the table has an entry for `guest_pc` now.
    fn insert(&mut self, guest_pc: u64, region: &Arc<JitRegion>) -> bool {
        if self.has_entry(guest_pc) {
            return true;
        }
        let offset = region.entry_offset_at(guest_pc);
        let linked = region
            .has_linked_entries
            .then_some(offset + X86_LINKED_ENTRY_DISTANCE);
        let vector_state = region.vector_state();
        let entry = region
            .exec
            .chain_entry(guest_pc, offset, linked, vector_state);
        let Some(entry) = entry else {
            return false;
        };
        let Some(pages) = region.source_page_addresses() else {
            return false;
        };
        self.store(entry, ChainTarget::Region(Arc::clone(region)), pages);
        self.uses = self.uses.with(LoadedState::of(region));
        self.uses_x87_tags |= region.uses_x87_tag_state;
        self.serializes |= region.serializes;
        self.uses_timestamp |= region.uses_timestamp;
        self.max_slice = self.max_slice.max(region.max_slice_insns.unwrap_or(1));
        true
    }

    /// Whether native code that ends at `guest_pc` can go on there.
    fn has_entry(&self, guest_pc: u64) -> bool {
        let first = x86_chain_slot(guest_pc);
        [first, first + 1]
            .iter()
            .any(|&slot| self.entries[slot].guest_pc == guest_pc)
    }

    /// Put an entry into one of its slots. `pages` are the linear and physical
    /// addresses of its source pages.
    fn store(
        &mut self,
        entry: X86ChainEntry,
        target: ChainTarget,
        pages: impl IntoIterator<Item = (u64, u64)>,
    ) {
        for page in pages {
            if !self.pages.contains(&page) {
                self.pages.push(page);
            }
        }
        let first = x86_chain_slot(entry.guest_pc);
        let second = first + 1;
        let has_free_second = self.targets[first].is_some() && self.targets[second].is_none();
        let slot = if has_free_second { second } else { first };
        self.entries[slot] = entry;
        if self.targets[slot].replace(target).is_none() {
            self.filled.push(slot as u16);
        }
    }

    /// Whether a chain with these registers and limits can go on with the
    /// entries.
    fn permits(&self, chain: &RunningChain) -> bool {
        chain.loaded.contains(self.uses)
            && !(chain.has_x87_error && self.uses_x87_tags)
            && (!chain.is_exact || self.max_slice <= chain.slice)
    }

    /// Whether every entry is as good as at `generations`. Most translations are
    /// the same after a flush of the TLB. Each time slice in user mode starts
    /// with one.
    fn is_current(&self, generations: Generations, mmu: &mut Mmu, sregs: &SystemRegisters) -> bool {
        let mut pages = self.pages.iter();
        let mut targets = self.filled.iter();
        (self.generations.translations == generations.translations
            || pages.all(|&(page, address)| {
                mmu.translate(page, AccessType::Execute, sregs)
                    .is_ok_and(|current| current == address)
            }))
            && (self.generations.comparison == generations.comparison
                || targets.all(|&slot| {
                    self.targets[usize::from(slot)]
                        .as_ref()
                        .is_none_or(|target| target.source_is_unchanged(mmu))
                }))
    }
}

/// Function in `GuestRegs::level_change_fn`.
///
/// # Safety
///
/// `state` must be the register file that a chain of the CPU in its `ctx` runs
/// with.
pub(super) unsafe extern "sysv64" fn rax_jit_change_level(
    state: *mut GuestRegs,
    guest_pc: u64,
    change: u64,
) -> u64 {
    // SAFETY: the native code of the chain waits for this function, and nothing
    // else uses the registers meanwhile.
    let gr = unsafe { &mut *state };
    // SAFETY: `load_chain_state` has stored the address of the CPU, which waits
    // for the native code.
    let cpu = unsafe { &mut *(gr.ctx as *mut X86_64Vcpu) };
    gr.exit_pc = guest_pc;
    X86LevelChange::from_number(change)
        .is_some_and(|change| cpu.jit_change_level_in_chain(gr, guest_pc, change))
        .into()
}

/// Registers that the selection of a region or the translation of an address
/// depends on: CR0, CR3, CR4, EFER, XCR0 and PKRU.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Controls([u64; 6]);

impl Controls {
    fn of(cpu: &X86_64Vcpu) -> Self {
        let sregs = &cpu.sregs;
        Self([
            sregs.cr0,
            sregs.cr3,
            sregs.cr4,
            sregs.efer,
            cpu.xcr0,
            u64::from(cpu.pkru),
        ])
    }

    /// Those of a chain that has loaded the system registers.
    fn in_state(gr: &GuestRegs) -> Self {
        Self([gr.cr0, gr.cr3, gr.cr4, gr.efer, gr.xcr0, u64::from(gr.pkru)])
    }
}

/// Whether the region reads a clock that counts instructions. The CPU advances
/// it behind native code.
fn needs_current_clock(region: &JitRegion) -> bool {
    region.uses_timestamp && rax_core::timing::counts_retirement()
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
        if table.uses_timestamp && rax_core::timing::counts_retirement() {
            // Its entries are from a run with another clock.
            table.clear();
        }
        true
    }

    /// Like [`Self::jit_select_chain`] behind an instruction that can have changed
    /// the state of the CPU. Returns its mode tag as well.
    fn jit_select_chain_again(&mut self, gr: &mut GuestRegs, is_exact: bool) -> (u64, bool) {
        let mode_tag = self.jit_mode_tag();
        let has_table = self.jit_select_chain(mode_tag, is_exact);
        if has_table {
            gr.chain_table = self.jit_chain.table().entries.as_ptr() as u64;
        }
        (mode_tag, has_table)
    }

    /// Let native code that ends in front of `change` at `guest_pc` execute this
    /// instruction and go on behind it. `code` has its bytes. The table for the
    /// state of the CPU must be selected.
    pub(super) fn jit_chain_level_change(
        &mut self,
        guest_pc: u64,
        change: X86LevelChange,
        code: &[u8],
    ) {
        let offset = guest_pc & 0xFFF;
        let page = guest_pc - offset;
        if offset + code.len() as u64 > 0x1000 || self.jit_chain.table().has_entry(guest_pc) {
            return;
        }
        let translation = self.mmu.translate(page, AccessType::Execute, &self.sregs);
        let Ok(frame) = translation else {
            return;
        };
        // From now on, the CPU learns about a store to the page.
        self.mmu.mark_code_page_in_directory(page, &self.sregs);
        let source = LevelChangeSource {
            address: frame + offset,
            code: code.to_vec(),
        };
        let target = ChainTarget::LevelChange(source);
        if target.source_is_unchanged(&self.mmu) {
            let entry = x86_level_change_entry(change, guest_pc);
            self.jit_chain.table().store(entry, target, [(page, frame)]);
        }
    }

    /// Execute `change` at `guest_pc` for native code of a chain. Returns whether
    /// the code can go on with the state in `gr`.
    fn jit_change_level_in_chain(
        &mut self,
        gr: &mut GuestRegs,
        guest_pc: u64,
        change: X86LevelChange,
    ) -> bool {
        // The run loop ends the chain in front of the instruction.
        let masks = [gr.mxcsr, self.mxcsr].map(jit_mxcsr_masks_all_exceptions);
        if gr.interrupt_inhibit != 0 || gr.stack_flags_rflags_valid != 0 || masks[0] != masks[1] {
            return false;
        }
        if !self.jit_change_level(gr, guest_pc, change) {
            return false;
        }
        self.jit_chain.changed_state = true;
        if self.must_stop_behind(gr) {
            return false;
        }
        let running = self.jit_chain.running;
        let (_, has_table) = self.jit_select_chain_again(gr, running.is_exact);
        has_table && self.jit_chain.table().permits(&running)
    }

    /// Whether the run loop has to see the state in `gr` behind an instruction
    /// that can have marked a descriptor on a code page as accessed, set TF or
    /// opened an interrupt window.
    fn must_stop_behind(&self, gr: &GuestRegs) -> bool {
        gr.stack_flags_rflags_valid != 0
            || self.jit_callout_exit.is_some()
            || self.mmu.has_smc_dirty()
            || self.kick.is_pending()
            || self.must_report()
            || self.jit_disabled_for_debugger()
            || self.must_stop_chain_at(gr.exit_pc)
    }

    /// Run `first`, which starts at `first_rip`, and the regions behind it.
    /// `batch` counts the instructions, up to `limit`.
    ///
    /// Returns to the caller up to `max_hops` times without a table entry. The
    /// first result tells whether the last region has completed no instruction or
    /// has left a fault for [`Self::jit_report_fault`], the second one whether the
    /// next region is missing. Returns `None` without native execution if every
    /// region has to return to the run loop.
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
        if self.mmu.records_everything()
            || self.jit_mem_trace.is_some()
            || self.jit_mem_log.is_some()
            || *VERIFY.get_or_init(|| std::env::var_os("RAX_JIT_VERIFY").is_some())
            || *TRACE.get_or_init(|| std::env::var_os("RAX_JIT_TRACE").is_some())
            || needs_current_clock(first)
            || first.uses_x87_tag_state && self.fpu.has_pending_error()
        {
            return None;
        }
        // The dispatcher has checked the source pages of this region.
        debug_assert!(first.fast_chainable);

        self.jit_vsib_resume_pc = None;
        self.jit_clear_resume_flag();
        self.materialize_flags();
        let mut gr = self
            .jit_guest_regs_pool
            .pop()
            .unwrap_or_else(Self::new_jit_guest_regs);
        self.jit_begin_direct_stores();
        self.load_chain_state(&mut gr);
        // Native code goes on in this table only while the state that it depends on
        // stays the same. A callout that changes this state leaves its region, code
        // writes and kicks wait for the run loop, and this loop selects the table
        // again behind each other change.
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
        let mut loaded = LoadedState::default();
        let mut deopted_at_current_rip = false;
        let mut missed_chain_target = false;
        let mut code_segment = self.sregs.cs.clone();

        'chain: for hop in 0..max_hops {
            // This also watches the source pages, which an entry relies on.
            self.jit_enter_region(&region);
            let table = self.jit_chain.table();
            let has_entry = has_table && table.insert(rip, &region);
            let needed = table.uses.with(LoadedState::of(&region));
            let uses_x87_tags = table.uses_x87_tags;
            let serializes = table.serializes || region.serializes;
            let left = max_batch.saturating_sub(*batch);
            let first_slice = region.max_slice_insns.unwrap_or(1);
            let slice = table.max_slice.max(first_slice);
            let limits = if is_exact {
                NativeLimits::exact(left, slice, first_slice)
            } else {
                // With a limit of one instruction, the chain is one region.
                let most = if self.jit_counts_transfers() { 1 } else { left };
                Some(NativeLimits {
                    loops: JIT_LOOP_INSTRUCTIONS,
                    chained: left.min(most),
                })
            };
            let Some(limits) = limits else {
                self.jit_leave_region();
                break;
            };
            let has_x87_error = self.has_x87_error(&gr, loaded);
            let can_chain = has_table && !(has_x87_error && uses_x87_tags);
            let chained = if can_chain { limits.chained } else { 0 };
            self.load_extended_state(&mut gr, &mut loaded, needed);
            self.jit_chain.running = RunningChain {
                is_exact,
                slice,
                loaded,
                has_x87_error,
            };
            gr.x86_vsib_frontier_lane_plus_one = 0;
            gr.x86_vsib_instruction_ordinal = 0;
            gr.exit_pc = rip;
            gr.permit_loops(limits.loops, self.kick.is_pending());
            let before = gr.retired_count;
            gr.chain_limit = match chained {
                0 => 0,
                count => before.saturating_add(count),
            };
            let exceptions = self.exception_entries;
            // A callout behind CLTS stores the changed CR0 into the CPU.
            let controls = Controls::of(self);
            let code = self.mmu.code_generations();
            // Only what the native code reports from here on concerns its exit.
            self.mmu.take_refusal();
            // SAFETY: `gr_ptr` points to the register file above, which only
            // this execution uses until it returns. The chain table and its
            // regions stay as they are meanwhile, because only the run loop
            // changes them, and `region` keeps its own code alive. A change of
            // the privilege level can empty a table while no region runs. The
            // region table still owns their code then.
            unsafe {
                if has_entry && gr.chain_limit > before {
                    ExecMem::run_chain(gr_ptr);
                } else {
                    gr.vector_active = region.vector_state();
                    region.exec.run_ptr(region.entry_offset_at(rip), gr_ptr);
                }
            }
            gr.vector_active = X86_VECTOR_STATE_INACTIVE;
            self.restore_unmasked_mxcsr(&mut gr);
            self.jit_leave_region();
            let retired = gr.retired_count.wrapping_sub(before);
            // An exception uses up the limit like an instruction.
            let progress = retired + self.exception_entries.wrapping_sub(exceptions);
            *batch = batch.saturating_add(progress);
            self.jit_count_run(rip, gr.exit_pc, retired);
            debug_assert!(!is_exact || *batch <= max_batch);
            let mut changed_state = std::mem::take(&mut self.jit_chain.changed_state);
            if serializes {
                // Native code goes on behind such an instruction only if this has
                // no effect.
                self.serialize_instructions();
            }
            // The guest has invalidated translations, or its code needs a
            // comparison.
            changed_state |= self.mmu.code_generations() != code;

            // With a chain, the exit can belong to another region than `region`.
            let mut next_rip = gr.exit_pc;
            if self.jit_callout_exit.is_some() {
                break;
            }
            if self.jit_has_fault() {
                deopted_at_current_rip = true;
                break;
            }
            // If the chain ends, the caller interprets an instruction that has not
            // made progress. With a pending kick, the run loop of a batch would
            // come back here otherwise.
            deopted_at_current_rip = progress == 0 && next_rip == rip;
            // A gather or scatter has stopped in front of an element.
            let is_partial = gr.x86_vsib_frontier_lane_plus_one != 0;
            let mut is_refused = self.mmu.take_refusal() || deopted_at_current_rip || is_partial;
            let opens_window =
                self.irq_window_requested && gr.interrupt_flags & flags::bits::IF != 0;
            if gr.interrupt_inhibit != 0 && !opens_window {
                // The region behind the instruction completes the next one.
                gr.interrupt_inhibit = 0;
                gr.interrupt_shadow = gr.retired_count;
            }
            if self.user_trap_pending().is_some()
                || gr.io_request != 0
                || self.mmu.has_smc_dirty()
                || self.kick.is_pending()
                || gr.stack_flags_rflags_valid != 0
                || gr.interrupt_inhibit != 0
            {
                break;
            }
            if *batch >= max_batch {
                break;
            }
            if self.must_stop_chain_at(next_rip) {
                break;
            }
            // LDMXCSR has changed the masks, which select the regions.
            let masks_exceptions = jit_mxcsr_masks_all_exceptions(gr.mxcsr);
            if masks_exceptions != (mode_tag & JIT_TAG_MXCSR_MASKED != 0) {
                self.mxcsr = gr.mxcsr;
                changed_state = true;
            }
            if loaded.system && (changed_state || Controls::in_state(&gr) != controls) {
                self.settle_system_registers(&mut gr);
                changed_state = true;
            }
            if changed_state && self.must_stop_behind(&gr) {
                break;
            }
            if changed_state || self.sregs.cs != code_segment {
                // The helper of a far transfer of 64-bit code can have loaded CS.
                // Native code can have changed AC, which selects the TLB.
                self.regs.rflags = native_rflags(&gr);
                self.load_segment_state(&mut gr);
                self.refresh_jit_fast_tlb_ptrs(&mut gr, true);
                (mode_tag, has_table) = self.jit_select_chain_again(&mut gr, is_exact);
            }
            let mut key = (self.jit_cache_pc(next_rip), mode_tag);
            let mut entry = self.jit_cache.get(&key).cloned();
            // An instruction between two regions can lead to the next one, for
            // example a far RET to another far CALL.
            loop {
                if let Some(next) = entry.as_ref().and_then(Option::as_ref) {
                    // The interpreter raises #MF.
                    is_refused |= next.uses_x87_tag_state && self.has_x87_error(&gr, loaded);
                    if !is_refused {
                        break;
                    }
                }
                let counted = gr.retired_count;
                let exceptions = self.exception_entries;
                if !is_refused && self.jit_transfer_privilege(&mut gr, has_table) {
                    #[cfg(test)]
                    {
                        self.jit_chain.level_changes += 1;
                    }
                } else if !self.jit_run_region_end(&mut gr, &mut loaded, is_refused) {
                    if is_refused {
                        deopted_at_current_rip = true;
                        break 'chain;
                    }
                    break;
                }
                is_refused = false;
                deopted_at_current_rip = self.jit_has_fault();
                gr.x86_vsib_frontier_lane_plus_one = 0;
                let retired = gr.retired_count.wrapping_sub(counted);
                let progress = retired + self.exception_entries.wrapping_sub(exceptions);
                *batch = batch.saturating_add(progress);
                next_rip = gr.exit_pc;
                if *batch >= max_batch || self.must_stop_behind(&gr) {
                    break 'chain;
                }
                (mode_tag, has_table) = self.jit_select_chain_again(&mut gr, is_exact);
                key = (self.jit_cache_pc(next_rip), mode_tag);
                entry = self.jit_cache.get(&key).cloned();
            }
            code_segment.clone_from(&self.sregs.cs);
            if hop + 1 >= max_hops {
                break;
            }
            let restored = || self.jit_restore_region(key, !is_exact).map(Some);
            let Some(entry) = entry.or_else(restored) else {
                missed_chain_target = true;
                break;
            };
            let has_x87_error = self.has_x87_error(&gr, loaded);
            let can_follow = |next: &Arc<JitRegion>| {
                next.fast_chainable
                    && !needs_current_clock(next)
                    && !(has_x87_error && next.uses_x87_tag_state)
            };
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
        self.store_registers(&gr, loaded);
        self.store_chain_state(&gr);
        self.jit_vsib_resume_pc = (gr.x86_vsib_frontier_lane_plus_one != 0).then_some(gr.exit_pc);
        self.complete_jit_io_request(&mut gr);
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

    /// Whether an x87 exception is pending.
    fn has_x87_error(&self, gr: &GuestRegs, loaded: LoadedState) -> bool {
        if loaded.x87 {
            gr.x87_status_word as u16 & X87_ERROR_SUMMARY != 0
        } else {
            self.fpu.has_pending_error()
        }
    }

    /// Load what `loaded` does not have of `needed`.
    fn load_extended_state(
        &mut self,
        gr: &mut GuestRegs,
        loaded: &mut LoadedState,
        needed: LoadedState,
    ) {
        if needed.vectors && !loaded.vectors {
            self.load_vector_lanes(gr);
            gr.k = self.regs.k;
        }
        if needed.mmx && !loaded.mmx {
            gr.mm = self.regs.mm;
        }
        if needed.x87 && !loaded.x87 {
            self.marshal_x87_to_jit_entry(gr);
        }
        if needed.system && !loaded.system {
            self.load_system_registers(gr);
            gr.cr8 = self.task_priority_class();
        }
        *loaded = loaded.with(needed);
        loaded.mark(gr);
    }

    /// Take over the general registers and those that `loaded` names, in front of
    /// [`Self::store_chain_state`].
    pub(super) fn store_registers(&mut self, gr: &GuestRegs, loaded: LoadedState) {
        // Native code can have changed XCR0, which these depend on.
        self.store_general_registers(gr);
        if loaded.vectors {
            self.store_vector_lanes(gr);
            self.regs.k = gr.k;
        }
        if loaded.mmx {
            self.regs.mm = gr.mm;
        }
        if loaded.x87 {
            self.marshal_x87_from_jit_exit(gr);
        }
        if loaded.system {
            self.store_system_registers(gr);
            self.sregs.cr8 = self.task_priority_class();
        }
    }

    /// Fill `gr` for regions that compute with registers and guest memory, and
    /// for the instructions of `is_kernel_control`.
    pub(super) fn load_chain_state(&mut self, gr: &mut GuestRegs) {
        gr.retired_count = self.insn_count;
        gr.retirement_active = 1;
        gr.ctx = self as *mut X86_64Vcpu as u64;
        gr.stack_flags_rflags_valid = 0;
        gr.x86_vsib_frontier_lane_plus_one = 0;
        gr.x86_vsib_instruction_ordinal = 0;
        gr.io_request = 0;
        gr.insn_fallback_fn = rax_jit_exec_chained_insn as usize as u64;
        gr.vector_active = X86_VECTOR_STATE_INACTIVE;
        gr.mxcsr_state_active = 1;
        gr.mxcsr = self.mxcsr;
        gr.fs_base = self.sregs.fs.base;
        gr.gs_base = self.sregs.gs.base;
        gr.pkru = self.pkru;
        gr.cr0 = self.sregs.cr0;
        gr.cr4 = self.sregs.cr4;
        gr.efer = self.sregs.efer;
        // A callout that loads a segment register brings this up to date.
        self.load_segment_state(gr);
        gr.apx_enabled = u64::from(self.apx_enabled());
        self.load_general_registers(gr);
        gr.kernel_gs_base = self.kernel_gs_base;
        load_native_rflags(gr, self.regs.rflags);
        self.load_interrupt_shadow(gr);
        gr.chain_limit = 0;
        gr.source_checks = self.mmu.native_source_checks();
        self.refresh_jit_fast_tlb_ptrs(gr, true);
        gr.exit_request_ptr = self.kick.bits_ptr() as u64;
    }

    /// Take over the results of a chain that `store_registers` does not.
    pub(super) fn store_chain_state(&mut self, gr: &GuestRegs) {
        self.insn_count = gr.retired_count;
        self.mxcsr = gr.mxcsr;
        self.sregs.gs.base = gr.gs_base;
        self.kernel_gs_base = gr.kernel_gs_base;
        self.regs.rflags = if gr.stack_flags_rflags_valid == 1 {
            gr.stack_flags_rflags
        } else {
            native_rflags(gr)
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
