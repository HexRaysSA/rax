//! Direct-mapped 1024-entry fast TLBs for data accesses and instruction fetches.
//!
//! Each entry maps a verified 4 KiB plain-RAM guest virtual page (`vpage_tag =
//! va & !0xFFF`) to a contiguous host RAM page via `host_addend = host_base -
//! vpage_tag`, so a hit computes `host_addr = va.wrapping_add(host_addend)`.
//! Native code reads the entries inline. The interpreter uses the same ones
//! while it runs the instructions between two regions, and has a third TLB for
//! its fetches.
//!
//! Every exception level has its own TLBs, because the permissions differ. An
//! exception and its return only switch between them. `LDTR` and `STTR` at EL1
//! have the permissions of EL0 and use its TLBs.
//!
//! Soundness invariants:
//! - Entries are only populated when `AArch64Cpu` has no active watchpoints,
//!   little-endian data access (`!is_big_endian()`), no alignment checking
//!   (`SCTLR.A == 0`), no MTE tag checking, and no TBI tag stripping mismatch
//!   (TBI-enabled ranges only cache untagged `top_byte == 0` pages where VA
//!   bits `[63:56] == 0` match `vpage_tag` directly).
//! - An access does not check the alignment of SP. While `SCTLR.SA` or `SA0`
//!   applies, a region is only entered with an aligned SP if it accesses memory
//!   through that SP, and it checks SP itself after instructions that could
//!   misalign it. See [`super::stack`]. The interpreter runs the access that
//!   faults.
//! - Pages with a Device memory type are never populated, even when RAM backs
//!   them: a misaligned access to them faults, which the inline path does not
//!   check.
//! - Write-TLB entries are never populated for physical pages in
//!   `jit.code_pages`. `jit_register_code_page` adds a page and at once drops
//!   every write-TLB entry, because any virtual page may map to it, so stores to
//!   code always reach the slow helper and invalidate that code.
//! - A CPU with peers uses the TLBs only while its caches are open, so that the
//!   `DSB` after a `TLBI` of another CPU can wait for it. Write-TLB entries are
//!   never populated for pages that a CPU has read with a load-exclusive, because
//!   stores to them must clear the reservations of the other CPUs. See `peers`.
//!   Those pages have a table of their own instead, which native code does not
//!   read: the helpers and the interpreter take the physical address from it and
//!   store through the shared memory.
//! - The threads of a process have CPUs without such a cluster. Their memory
//!   decides which pages have a write-TLB entry, and takes the entries back
//!   before another thread reserves one of them. See
//!   `ArmMemory::begin_direct_stores`.
//! - The interpreter uses the TLBs only during `step_system_accelerated`. In
//!   single steps, with `RAX_NO_JIT` and in user mode it translates every
//!   access. A user address space changes without telling the CPU, which drops
//!   the entries only when it next enters native code.
//! - `SCTLR`, `TCR` and `MAIR` writes, changes of the translation regime, `TLBI`
//!   operations for everything and `clear_jit_cache` drop every entry. The other
//!   `TLBI` operations drop what they name. A write of `TTBR0` or the ASID
//!   exchanges the TLBs of EL0, and the other exception levels lose their entries
//!   for the lower half of the address space. See [`super::address_spaces`].

use std::sync::atomic::{AtomicU64, Ordering};

use super::address_spaces::Half;
use super::*;
use crate::aarch64::memory::mmu::MemoryType;
use rax_core::sync::kick_bits;
use rax_memory::atomic_ram::{atomic_load_le_ptr, atomic_store_le_ptr};
use rax_model_arm::aarch64::control::sctlr;
use rax_smir::abi::aarch64::recent_pages::A64FastTlbTable;
use rax_smir::abi::aarch64::{A64FastTlbEntry, Aarch64GuestRegs};

/// The table of native code that must not access memory inline.
static EMPTY_TABLE: A64FastTlbTable = A64FastTlbTable::EMPTY;

/// Marks a `MissedPages` slot as empty. No instruction accesses its last byte
/// through a mapping, because the byte after it has no address.
const NO_MISS: u64 = u64::MAX;

/// Removing this many pages from a table takes less time than writing all of its
/// entries. An embedder can require that for every few instructions.
const FEW_PAGES: usize = 16;

/// One direct-mapped table.
struct Table {
    native: Box<A64FastTlbTable>,
    /// The pages that were inserted since the table was empty, up to one more
    /// than [`FEW_PAGES`].
    inserted: Vec<u64>,
}

impl Table {
    fn new() -> Self {
        Self {
            native: Box::new(A64FastTlbTable::EMPTY),
            inserted: Vec::new(),
        }
    }

    fn clear(&mut self) {
        if self.inserted.len() > FEW_PAGES {
            self.native.clear();
        } else {
            for &page in &self.inserted {
                self.native.remove(page);
            }
        }
        self.inserted.clear();
    }

    fn remove(&mut self, va: u64) {
        self.native.remove(va & !0xfff);
    }

    /// Drop the pages for whose address `keep` does not hold.
    fn retain(&mut self, keep: impl Fn(u64) -> bool) {
        self.native.retain(keep);
    }

    /// Map `va_page` to the page at `target`, a host address or, in the table of
    /// observed pages, a physical one.
    fn insert(&mut self, va_page: u64, target: u64) {
        debug_assert_eq!(va_page & 0xfff, 0);
        if self.inserted.len() <= FEW_PAGES && !self.inserted.contains(&va_page) {
            self.inserted.push(va_page);
        }
        self.native.insert(A64FastTlbEntry {
            vpage_tag: va_page,
            host_addend: target.wrapping_sub(va_page),
        });
    }

    /// The address that the `width` bytes at `va` map to if one entry covers
    /// them.
    #[inline]
    fn address(&self, va: u64, width: usize) -> Option<u64> {
        let entry = self.native.entry(va);
        (entry.vpage_tag == va & !0xfff && (va & 0xfff) + width as u64 <= 4096)
            .then(|| va.wrapping_add(entry.host_addend))
    }
}

/// The TLBs of one exception level.
pub(super) struct LevelTlb {
    read: Table,
    write: Table,
    /// Physical addresses of pages whose stores have to reach the memory system.
    /// Native code does not use this table, but its callbacks do.
    observed: Table,
    fetch: Table,
    /// Whether an entry of the [`Half`] was inserted since all were dropped.
    used: [bool; 2],
}

impl LevelTlb {
    pub(super) fn new() -> Self {
        Self {
            read: Table::new(),
            write: Table::new(),
            observed: Table::new(),
            fetch: Table::new(),
            used: [false; 2],
        }
    }

    fn tables(&mut self) -> [&mut Table; 4] {
        [
            &mut self.read,
            &mut self.write,
            &mut self.observed,
            &mut self.fetch,
        ]
    }

    pub(super) fn clear(&mut self) {
        if self.used == [false; 2] {
            return;
        }
        for table in self.tables() {
            table.clear();
        }
        self.used = [false; 2];
    }

    /// Drop the entries for `half` of the address space.
    pub(super) fn clear_half(&mut self, half: Half) {
        if !self.used[half as usize] {
            return;
        }
        for table in self.tables() {
            table.retain(|page| Half::of(page) != half);
        }
        self.used[half as usize] = false;
    }

    /// Drop the entries that let stores bypass the slow path.
    pub(super) fn clear_writes(&mut self) {
        if self.used != [false; 2] {
            self.write.clear();
            self.observed.clear();
        }
    }

    /// Drop the entries for the pages from `first` to `last`, which are in the
    /// same half of the address space.
    pub(super) fn remove_pages(&mut self, first: u64, last: u64) {
        if !self.used[Half::of(first) as usize] {
            return;
        }
        for table in self.tables() {
            if first == last {
                table.remove(first);
            } else {
                table.retain(|page| !(first..=last).contains(&page));
            }
        }
    }
}

/// Fast TLBs of every exception level, owned by [`Aarch64JitState`]. Those of
/// EL0 belong to the current address space.
pub(crate) struct A64FastTlb {
    levels: [LevelTlb; 4],
    /// Whether the last native code that was entered may access memory through
    /// the entries.
    pub(super) armed: bool,
}

impl Default for A64FastTlb {
    fn default() -> Self {
        Self {
            levels: std::array::from_fn(|_| LevelTlb::new()),
            armed: false,
        }
    }
}

impl A64FastTlb {
    fn level(&self, el: u8) -> &LevelTlb {
        &self.levels[usize::from(el & 3)]
    }

    /// The TLBs of `el`, which get an entry for `va`.
    fn level_mut(&mut self, el: u8, va: u64) -> &mut LevelTlb {
        let level = &mut self.levels[usize::from(el & 3)];
        level.used[Half::of(va) as usize] = true;
        level
    }

    /// Host address of the byte at `va` for an access of native code at `el`.
    #[inline]
    pub(super) fn native_address(&self, el: u8, va: u64, write: bool) -> Option<u64> {
        let level = self.level(el);
        let table = if write { &level.write } else { &level.read };
        table.address(va, 1)
    }

    /// Drop the entries of the current address space. This and the following
    /// functions are parts of those of [`Aarch64JitState`], which include the
    /// other address spaces.
    pub(super) fn invalidate_all(&mut self) {
        for level in &mut self.levels {
            level.clear();
        }
    }

    pub(super) fn invalidate_half(&mut self, half: Half) {
        for level in &mut self.levels {
            level.clear_half(half);
        }
    }

    /// Drop the entries that `TTBR0` translated for the levels above EL0.
    pub(super) fn invalidate_kernel_lower_half(&mut self) {
        for level in &mut self.levels[1..] {
            level.clear_half(Half::Lower);
        }
    }

    pub(super) fn invalidate_writes(&mut self) {
        for level in &mut self.levels {
            level.clear_writes();
        }
    }

    pub(super) fn remove_pages(&mut self, first: u64, last: u64) {
        for level in &mut self.levels {
            level.remove_pages(first, last);
        }
    }

    /// Exchange the TLBs of EL0, whose addresses native code knows. See
    /// [`AArch64Cpu::jit_provide_user_tables`].
    pub(super) fn swap_user(&mut self, other: &mut LevelTlb) {
        std::mem::swap(&mut self.levels[0], other);
    }

    /// Send the next store to the page of `va` through the slow path.
    #[inline]
    pub(crate) fn invalidate_write_page(&mut self, va: u64) {
        for level in &mut self.levels {
            if level.used[Half::of(va) as usize] {
                level.write.remove(va);
            }
        }
    }

    /// Translate the next store to the page of `va` at `el` again, which was an
    /// observed one.
    pub(super) fn forget_observed_page(&mut self, el: u8, va: u64) {
        self.level_mut(el, va).observed.remove(va);
    }

    /// Host address of the byte at `va` for reads at `el`.
    #[cfg(test)]
    pub(crate) fn lookup_read(&self, el: u8, va: u64) -> Option<u64> {
        self.level(el).read.address(va, 1)
    }

    /// Host address of the byte at `va` for writes at `el`.
    #[cfg(test)]
    pub(crate) fn lookup_write(&self, el: u8, va: u64) -> Option<u64> {
        self.level(el).write.address(va, 1)
    }

    /// Physical address of the byte at `va` for observed writes at `el`.
    #[cfg(test)]
    pub(crate) fn lookup_observed(&self, el: u8, va: u64) -> Option<u64> {
        self.level(el).observed.address(va, 1)
    }
}

/// Addresses whose interpreted access took the slow path. Loads have only a
/// shared reference to the CPU, so the entries are added after the instruction.
pub(crate) struct MissedPages {
    read: AtomicU64,
    write: AtomicU64,
    fetch: AtomicU64,
}

impl Default for MissedPages {
    fn default() -> Self {
        Self {
            read: AtomicU64::new(NO_MISS),
            write: AtomicU64::new(NO_MISS),
            fetch: AtomicU64::new(NO_MISS),
        }
    }
}

impl AArch64Cpu {
    /// Whether data accesses at the current exception level may use the TLBs.
    fn tlb_covers_data(&self) -> bool {
        self.watchpoints.is_empty()
            && !self.is_big_endian_data()
            && !self.alignment_check_enabled()
            && !self.memory.requires_alignment()
            && !self.memory.is_big_endian()
    }

    /// Whether the inline fast TLB can be armed for the current CPU state.
    pub(crate) fn jit_fast_tlb_allowed(&self) -> bool {
        (self.execution.mem || self.jit.multi_block_active) && self.tlb_covers_data()
    }

    /// Let native code access plain RAM inline through the fast TLBs if
    /// `requested` and the CPU state permits it. Otherwise every access calls a
    /// helper, which translates it again.
    pub(super) fn jit_arm_fast_tlb(&mut self, registers: &mut Aarch64GuestRegs, requested: bool) {
        let armed = requested && self.may_use_caches() && self.jit_fast_tlb_allowed();
        self.jit.fast_tlb.armed = armed;
        (registers.read_tlb_ptr, registers.write_tlb_ptr) =
            self.native_tables(Some(self.current_el));
        self.jit_provide_user_tables(registers);
    }

    /// Tell native code which TLBs serve unprivileged accesses. They are other
    /// ones after a switch to another address space.
    pub(super) fn jit_provide_user_tables(&self, registers: &mut Aarch64GuestRegs) {
        (registers.user_read_tlb_ptr, registers.user_write_tlb_ptr) =
            self.native_tables(self.unprivileged_tlb_level());
    }

    /// The tables of `level` for loads and stores of native code.
    fn native_tables(&self, level: Option<u8>) -> (u64, u64) {
        match level.filter(|_| self.jit.fast_tlb.armed) {
            Some(el) => {
                let level = self.jit.fast_tlb.level(el);
                (level.read.native.address(), level.write.native.address())
            }
            // Linked regions do not compare the pointers with zero.
            None => (EMPTY_TABLE.address(), EMPTY_TABLE.address()),
        }
    }

    /// The exception level whose TLB has the permissions of unprivileged loads
    /// and stores. EL0 shares the translation regime of EL1. `None` if there is
    /// no such TLB, in which case every such access is interpreted.
    fn unprivileged_tlb_level(&self) -> Option<u8> {
        if self.uao && self.has_uao_ext() {
            Some(self.current_el)
        } else {
            (self.current_el == 1).then_some(0)
        }
    }

    /// True if data accesses are big-endian at the current exception level.
    fn is_big_endian_data(&self) -> bool {
        const SCTLR_E0E: u64 = 1 << 24;
        const SCTLR_EE: u64 = 1 << 25;
        let controls = self.pauth_controls();
        let sctlr_val = controls.sctlr[controls.regime_el()];
        if self.current_el == 0 {
            sctlr_val & SCTLR_E0E != 0
        } else {
            sctlr_val & SCTLR_EE != 0
        }
    }

    /// True if strict alignment checking (`SCTLR_ELx.A`) is enabled.
    fn alignment_check_enabled(&self) -> bool {
        let controls = self.pauth_controls();
        controls.sctlr[controls.regime_el()] & sctlr::A != 0
    }

    /// Drop the cached pointers to pages for data accesses, but no compiled code.
    /// The owner of an address space without translation tables calls this after
    /// it changed the mappings of data.
    pub fn forget_jit_data_pointers(&mut self) {
        self.jit_count(|stats| stats.tlb_flushes += 1);
        self.jit.forget_tlb_entries();
    }

    /// Run `session` while native code may use the write TLB of a memory that
    /// other CPUs also use. A CPU that needs all stores to a page reported waits
    /// for the end of the session or for [`Self::jit_drop_revoked_stores`], so
    /// the session must not wait for another CPU.
    pub(super) fn with_direct_stores<R>(&mut self, session: impl FnOnce(&mut Self) -> R) -> R {
        struct Session<'a>(&'a mut AArch64Cpu);

        impl Drop for Session<'_> {
            fn drop(&mut self) {
                self.0.memory.end_direct_stores();
            }
        }

        // The start obeys every request so far.
        self.kick.take(kick_bits::STORES);
        if self.memory.begin_direct_stores(&self.kick) {
            self.jit.forget_stores();
        }
        let guard = Session(self);
        session(&mut *guard.0)
    }

    /// Forget the pointers for stores that the memory took back. Reservations
    /// of this CPU cause that while native code runs.
    pub(super) fn jit_drop_revoked_stores(&mut self) {
        if self.memory.take_store_revocation() {
            self.jit.forget_stores();
        }
    }

    /// Physical address of `va_page` for a data access, or `None` if the
    /// translation faults or gives the page a Device memory type.
    pub(super) fn jit_translate_normal_page(&self, va_page: u64, write: bool) -> Option<u64> {
        self.translate_normal_page_at(self.current_el, va_page, write)
    }

    /// As [`Self::jit_translate_normal_page`], with the permissions of `el`.
    fn translate_normal_page_at(&self, el: u8, va_page: u64, write: bool) -> Option<u64> {
        let (mapping, size) = self
            .translate_address_span(va_page, write, false, el > 0)
            .ok()?;
        if matches!(mapping.attributes.mem_type, MemoryType::Device(_)) {
            return None;
        }
        self.jit.note_mapping(va_page, &mapping, size);
        Some(mapping.pa)
    }

    /// Populate one 4 KiB page into the fast read or write TLB after a verified
    /// slow-path helper access succeeded at `va`.
    pub(crate) fn populate_jit_fast_tlb(&mut self, va: u64, write: bool) {
        if self.may_use_caches() && self.jit_fast_tlb_allowed() {
            self.tlb_insert_data(self.current_el, va, write);
        }
    }

    /// Populate the pages of the `length` bytes at `va` for a callback whose
    /// access missed them. The access then finds them like later ones, instead of
    /// translating the address again for each check. The verifier keeps the TLB
    /// empty so that every store reaches its undo log.
    pub(super) fn jit_cache_missed_pages(&mut self, va: u64, length: usize, write: bool) {
        if self.jit.verify_mem_undo.is_some() {
            return;
        }
        self.populate_jit_fast_tlb(va, write);
        let last = va.wrapping_add((length as u64).saturating_sub(1));
        if va >> 12 != last >> 12 {
            self.populate_jit_fast_tlb(last, write);
        }
    }

    /// Populate the page of `va` for later accesses of native code that are
    /// `unprivileged` or not.
    pub(super) fn jit_cache_page(&mut self, va: u64, write: bool, unprivileged: bool) {
        if !unprivileged {
            self.populate_jit_fast_tlb(va, write);
        } else if let Some(el) = self.unprivileged_tlb_level()
            && self.may_use_caches()
            && self.jit_fast_tlb_allowed()
        {
            self.tlb_insert_data(el, va, write);
        }
    }

    /// Add the page of `va` to the TLB of `el`, whose translation regime is the
    /// current one. The caller has established [`Self::tlb_covers_data`].
    fn tlb_insert_data(&mut self, el: u8, va: u64, write: bool) {
        // Reject tagged addresses whose top byte is ignored by TBI: the inline
        // fast-TLB matches raw VAs directly without stripping bits [63:56] or
        // recording `tbi_tag` for fault reporting.
        if self.effective_data_address(va, self.current_el) != va {
            return;
        }
        let level = self.jit.fast_tlb.level(el);
        let tables = if write {
            [&level.write, &level.observed]
        } else {
            [&level.read; 2]
        };
        if tables.iter().any(|table| table.address(va, 1).is_some()) {
            return;
        }
        let va_page = va & !0xFFF;
        // Only cache a page when translating its page base succeeds cleanly to
        // Normal memory and the underlying ArmMemory confirms a contiguous
        // 4 KiB plain-RAM host pointer for that page.
        let Some(pa_page) = self.translate_normal_page_at(el, va_page, write) else {
            return;
        };
        if pa_page & 0xFFF != 0 {
            return;
        }
        if write && self.jit.code_pages.contains(&pa_page) {
            return;
        }
        let observed = write && self.observes_stores(pa_page);
        // Native code aligns the host address for some accesses that the guest aligns,
        // for example for `DC ZVA`. Both have to reach the same bytes.
        let Some(host_ptr) = self
            .memory
            .jit_ram_page_host_ptr(pa_page, write && !observed)
            .filter(|host_ptr| host_ptr.addr() & 0xFFF == 0)
        else {
            return;
        };
        let level = self.jit.fast_tlb.level_mut(el, va_page);
        let (table, target) = if observed {
            (&mut level.observed, pa_page)
        } else if write {
            (&mut level.write, host_ptr as u64)
        } else {
            (&mut level.read, host_ptr as u64)
        };
        table.insert(va_page, target);
        self.jit_count(|stats| stats.tlb_fills += 1);
    }

    /// Make the page of the instruction address `pc` available to fetches. Pages
    /// with guarded branch targets are left out, so that a hit implies that the
    /// page is not one of them.
    fn tlb_insert_fetch(&mut self, pc: u64) {
        if self.memory.is_big_endian() || self.pauth_controls().branch_address(pc) != pc {
            return;
        }
        let va_page = pc & !0xfff;
        let privileged = self.current_el > 0;
        let translation = self.translate_address_span(va_page, false, true, privileged);
        let Ok((mapping, size)) = translation else {
            return;
        };
        if mapping.gp || mapping.pa & 0xfff != 0 {
            return;
        }
        if let Some(host_page) = self.memory.jit_ram_page_host_ptr(mapping.pa, false) {
            self.jit.note_mapping(va_page, &mapping, size);
            let level = self.jit.fast_tlb.level_mut(self.current_el, va_page);
            level.fetch.insert(va_page, host_page as u64);
            self.jit_count(|stats| stats.tlb_fills += 1);
        }
    }

    /// Add the pages whose interpreted accesses missed since the last call. Only
    /// a step that may run compiled code calls this.
    #[inline]
    pub(super) fn tlb_insert_missed_pages(&mut self) {
        let missed = &mut self.jit.missed_pages;
        let [read, write, fetch] = [&mut missed.read, &mut missed.write, &mut missed.fetch]
            .map(|slot| std::mem::replace(slot.get_mut(), NO_MISS));
        if read & write & fetch != NO_MISS {
            self.tlb_insert_missed(read, write, fetch);
        }
    }

    #[cold]
    fn tlb_insert_missed(&mut self, read: u64, write: u64, fetch: u64) {
        if !self.may_use_caches()
            || self.aarch32.is_some()
            || self.execution.disabled
            || super::verify::jit_verify_enabled()
        {
            return;
        }
        // A translation here can fail as well. The level belongs to the fault of
        // the instruction, which may still have to be reported.
        let fault_level = self.last_fault_level.load(Ordering::Relaxed);
        if fetch != NO_MISS {
            self.tlb_insert_fetch(fetch);
        }
        if (read != NO_MISS || write != NO_MISS) && self.tlb_covers_data() {
            if read != NO_MISS {
                self.tlb_insert_data(self.current_el, read, false);
            }
            if write != NO_MISS {
                self.tlb_insert_data(self.current_el, write, true);
            }
        }
        self.last_fault_level.store(fault_level, Ordering::Relaxed);
    }

    /// The instruction word at `pc` if its page is in the fetch TLB. Such a page
    /// has no guarded branch targets.
    #[inline]
    pub(in crate::aarch64) fn tlb_fetch(&self, pc: u64) -> Option<u32> {
        if !self.jit.interpreter_uses_tlb {
            return None;
        }
        let level = self.jit.fast_tlb.level(self.current_el);
        if pc & 3 == 0
            && let Some(host) = level.fetch.address(pc, 4)
        {
            // SAFETY: a valid entry covers a live, page-aligned 4 KiB range of
            // guest RAM, and `address` keeps the access inside it. Other
            // threads write guest RAM only as bytes or atomically.
            let word = unsafe { atomic_load_le_ptr(host as *const u8, 4, Ordering::Relaxed) };
            return Some(word as u32);
        }
        self.jit.missed_pages.fetch.store(pc, Ordering::Relaxed);
        None
    }

    /// Whether an interpreted data access that is `privileged` or not may use the
    /// TLBs of the current exception level. Unprivileged accesses of the kernel
    /// have other permissions.
    #[inline]
    pub(in crate::aarch64) fn tlb_serves_access(&self, privileged: bool) -> bool {
        self.jit.interpreter_uses_tlb && privileged == (self.current_el > 0)
    }

    /// Read `width` bytes at `va` if a data access with the permissions of the
    /// current exception level hits the TLB.
    #[inline]
    pub(in crate::aarch64) fn tlb_read(&self, va: u64, width: usize) -> Option<u64> {
        let level = self.jit.fast_tlb.level(self.current_el);
        let host = level.read.address(va, width)?;
        // SAFETY: as in `tlb_fetch`.
        Some(unsafe { atomic_load_le_ptr(host as *const u8, width, Ordering::Relaxed) })
    }

    /// Write `width` bytes at `va` if a data access with the permissions of the
    /// current exception level hits the TLB. Returns whether it did.
    #[inline]
    pub(in crate::aarch64) fn tlb_write(&mut self, va: u64, value: u64, width: usize) -> bool {
        let level = self.jit.fast_tlb.level(self.current_el);
        let Some(host) = level.write.address(va, width) else {
            // A failed store has no effect, and the slow path reports its error.
            return self.observed_address(va, width).is_some_and(|address| {
                let order = Ordering::Relaxed;
                self.memory
                    .atomic_store_le(address, width, value, order)
                    .is_ok()
            });
        };
        // SAFETY: as in `tlb_fetch`. The entry permits writes, and its page
        // holds no compiled code.
        unsafe { atomic_store_le_ptr(host as *mut u8, width, value, Ordering::Relaxed) };
        true
    }

    /// Physical address of the `width` bytes at `va` if stores to them have to
    /// reach the memory system, succeed at the current exception level and do not
    /// change compiled code. `None` if that is not known without a translation.
    #[inline]
    pub(super) fn observed_address(&self, va: u64, width: usize) -> Option<u64> {
        if !self.jit.interpreter_uses_tlb {
            return None;
        }
        let level = self.jit.fast_tlb.level(self.current_el);
        level.observed.address(va, width)
    }

    /// Whether a TLB shows that a data access to the `width` bytes at `va`
    /// succeeds and only reaches RAM without compiled code.
    #[inline]
    pub(super) fn tlb_admits_access(&self, va: u64, width: usize, write: bool) -> bool {
        if !self.jit.interpreter_uses_tlb {
            return false;
        }
        let level = self.jit.fast_tlb.level(self.current_el);
        let table = if write { &level.write } else { &level.read };
        table.address(va, width).is_some() || write && level.observed.address(va, width).is_some()
    }

    /// Remember an access that takes the slow path, so that its page can be
    /// added. If the access faults, so does adding the page.
    #[inline]
    pub(in crate::aarch64) fn tlb_note_miss(&self, va: u64, write: bool) {
        let missed = &self.jit.missed_pages;
        let slot = if write { &missed.write } else { &missed.read };
        slot.store(va, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aarch64::cpu::AArch64Config;
    use rax_model_arm::common::cpu::ArmCpu;
    use rax_model_arm::common::memory::FlatMemory;
    use rax_smir::abi::aarch64::A64_FAST_TLB_SIZE;

    #[test]
    fn fast_tlb_populates_plain_ram_and_blocks_code_page_writes() {
        let mut cpu = AArch64Cpu::new(
            AArch64Config::default(),
            Box::new(FlatMemory::new(0, 0x10000)),
        );
        let el = cpu.current_el;
        cpu.set_jit_mem(true);
        cpu.write_memory(0x2000, &0x1122_3344_5566_7788u64.to_le_bytes())
            .unwrap();

        cpu.populate_jit_fast_tlb(0x2008, false);
        let host_ptr = cpu
            .jit
            .fast_tlb
            .lookup_read(el, 0x2000)
            .expect("read fast TLB should populate plain RAM");
        // SAFETY: the entry covers a page of the memory that `cpu` owns, and no
        // other thread uses it.
        let val = unsafe { core::ptr::read_unaligned(host_ptr as *const u64) };
        assert_eq!(val, 0x1122_3344_5566_7788);

        cpu.populate_jit_fast_tlb(0x2008, true);
        assert!(cpu.jit.fast_tlb.lookup_write(el, 0x2000).is_some());

        // Marking 0x2000 as a compiled code page must evict and block write TLB.
        cpu.jit_register_code_page(0x2000);
        assert!(cpu.jit.fast_tlb.lookup_write(el, 0x2000).is_none());
        cpu.populate_jit_fast_tlb(0x2008, true);
        assert!(cpu.jit.fast_tlb.lookup_write(el, 0x2000).is_none());

        // Invalidate-all clears read entries too.
        cpu.invalidate_jit_fast_tlb();
        assert!(cpu.jit.fast_tlb.lookup_read(el, 0x2000).is_none());
    }

    #[test]
    fn fast_tlb_rejects_tbi0_tagged_addresses() {
        let mut cpu = AArch64Cpu::new(
            AArch64Config::default(),
            Box::new(FlatMemory::new(0, 0x10000)),
        );
        cpu.enter_el0();
        cpu.set_el0_top_byte_ignore(true, false);
        cpu.set_jit_mem(true);

        let tagged = 0xAB00_0000_0000_2008u64;
        cpu.populate_jit_fast_tlb(tagged, false);
        cpu.populate_jit_fast_tlb(tagged, true);
        assert!(cpu.jit.fast_tlb.lookup_read(0, tagged).is_none());
        assert!(cpu.jit.fast_tlb.lookup_write(0, tagged).is_none());

        // Untagged EL0 VA still populates cleanly.
        cpu.populate_jit_fast_tlb(0x2008, false);
        assert!(cpu.jit.fast_tlb.lookup_read(0, 0x2000).is_some());
    }

    #[test]
    fn every_way_to_drop_entries_reaches_all_tables() {
        const USER: (u8, u64) = (0, 0x0000_0000_0040_2000);
        const KERNEL: (u8, u64) = (1, 0xffff_8000_0040_2000);
        const IDENTITY: (u8, u64) = (1, 0x0000_0000_0040_3000);
        let last_page = !0xfff;
        type Drop = fn(&mut A64FastTlb);
        let cases: [(&str, Drop, [bool; 3]); 9] = [
            ("nothing", |_| {}, [true, true, true]),
            ("all", |tlb| tlb.invalidate_all(), [false, false, false]),
            (
                "lower half",
                |tlb| tlb.invalidate_half(Half::Lower),
                [false, true, false],
            ),
            (
                "upper half",
                |tlb| tlb.invalidate_half(Half::Upper),
                [true, false, true],
            ),
            (
                "lower half of the kernel",
                |tlb| tlb.invalidate_kernel_lower_half(),
                [true, true, false],
            ),
            (
                "other user",
                |tlb| tlb.swap_user(&mut LevelTlb::new()),
                [false, true, true],
            ),
            (
                "one page",
                |tlb| tlb.remove_pages(USER.1, USER.1),
                [false, true, true],
            ),
            (
                "a block",
                |tlb| tlb.remove_pages(0x40_0000, 0x40_3000),
                [false, true, false],
            ),
            (
                "other pages",
                |tlb| tlb.remove_pages(0x40_4000, 0x40_7000),
                [true, true, true],
            ),
        ];
        for (name, drop, kept) in cases {
            let mut tlb = A64FastTlb::default();
            for (el, va) in [USER, KERNEL, IDENTITY] {
                for table in tlb.level_mut(el, va).tables() {
                    table.insert(va, 0x5000);
                }
            }
            drop(&mut tlb);
            for ((el, va), kept) in [USER, KERNEL, IDENTITY].into_iter().zip(kept) {
                for (index, table) in tlb.levels[usize::from(el)].tables().iter().enumerate() {
                    let hit = table.address(va, 8).is_some();
                    assert_eq!(hit, kept, "{name}: EL{el} table {index} {va:#x}");
                    assert_eq!(table.address(last_page, 8), None, "{name}");
                }
            }
        }
    }

    #[test]
    fn a_table_is_empty_after_any_number_of_pages() {
        let mut table = Table::new();
        for count in [1, 3, FEW_PAGES, FEW_PAGES + 1, 3 * FEW_PAGES, 0, 2] {
            for number in 0..count as u64 {
                // Every third page takes the entry of an earlier one.
                let conflict = number % 3 / 2 * A64_FAST_TLB_SIZE as u64;
                table.insert((number / 3 + conflict) << 12, number << 12);
            }
            table.clear();
            assert!(*table.native == A64FastTlbTable::EMPTY, "{count} pages");
        }
    }

    #[test]
    fn an_entry_covers_exactly_its_page() {
        let mut table = Table::new();
        let base = 0x1_2345_6000;
        table.insert(0x7000, base);
        for (va, width, offset) in [
            (0x7000, 8, Some(0)),
            (0x7ff8, 8, Some(0xff8)),
            (0x7ff9, 8, None),
            (0x7fff, 1, Some(0xfff)),
            (0x7fff, 2, None),
            (0x6fff, 1, None),
            (0x8000, 1, None),
            (0x7000 + (A64_FAST_TLB_SIZE as u64) * 0x1000, 1, None),
        ] {
            let expected = offset.map(|offset| base + offset);
            assert_eq!(table.address(va, width), expected, "{va:#x}+{width}");
        }
        table.remove(0x6000);
        assert!(table.address(0x7000, 1).is_some());
        table.remove(0x7123);
        assert!(table.address(0x7000, 1).is_none());
    }
}
