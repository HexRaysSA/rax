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
//!   little-endian data access (`!is_big_endian()`) and no alignment checking
//!   (`SCTLR.A == 0`).
//! - Ordinary entries hold whole addresses, so an address with a tag in a top byte
//!   that TBI ignores misses them. In a memory with allocation tags, such an address
//!   finds an [`A64TaggedPage`] in the same table, which only native code uses. A
//!   page whose accesses have to have a matching tag has no ordinary entry: native
//!   code compares the tags, and all other accesses go through
//!   `ArmMemory::check_tags`.
//! - An access does not check the alignment of SP. While `SCTLR.SA` or `SA0`
//!   applies, a region is only entered with an aligned SP if it accesses memory
//!   through that SP, and it checks SP itself after instructions that could
//!   misalign it. See [`super::stack`]. The interpreter runs the access that
//!   faults.
//! - Pages with a Device memory type are never populated, even when RAM backs
//!   them: a misaligned access to them faults, which the inline path does not
//!   check. The callbacks and the interpreter find their physical addresses in
//!   [`DevicePages`].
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
//! - On x86-64 hosts, the table for stores also has the pages with open granules
//!   ([`A64OpenPage`]). Only exclusive accesses of native code find them, whose
//!   stores need no report. They leave the table together with its other entries,
//!   because everything else that forbids stores through a pointer concerns them
//!   as well.
//! - The threads of a process have CPUs without such a cluster. Their memory
//!   decides which pages have a write-TLB entry, and takes the entries back
//!   before another thread reserves one of them. See
//!   `ArmMemory::begin_direct_stores`.
//! - The interpreter uses the TLBs only during `step_system_accelerated`. In
//!   single steps, with `RAX_NO_JIT` and in user mode it translates every
//!   access. A user address space changes without telling the CPU, which drops
//!   the entries only when it next enters native code. The callbacks of that code
//!   use them as it does.
//! - `SCTLR`, `TCR` and `MAIR` writes, changes of the translation regime, `TLBI`
//!   operations for everything and `clear_jit_cache` drop every entry. The other
//!   `TLBI` operations drop what they name. A write of `TTBR0` or the ASID
//!   exchanges the TLBs of EL0, and the other exception levels lose their entries
//!   for the lower half of the address space. See [`super::address_spaces`].

use std::sync::atomic::{AtomicU64, Ordering};

use super::address_spaces::Half;
use super::device_pages::DevicePages;
use super::interpreted::LeftAccess;
use super::*;
use crate::aarch64::memory::mmu::MemoryType;
use rax_core::sync::kick_bits;
use rax_memory::atomic_ram::{
    atomic_load_le_ptr, atomic_store_le_ptr, load_quadword, store_quadword,
};
use rax_model_arm::aarch64::control::sctlr;
use rax_smir::abi::aarch64::open_pages::A64OpenPage;
use rax_smir::abi::aarch64::recent_pages::A64FastTlbTable;
use rax_smir::abi::aarch64::tagged_pages::{A64_TAG_GRANULE, A64TaggedPage};
use rax_smir::abi::aarch64::{A64FastTlbEntry, Aarch64GuestRegs};

/// The table of native code that must not access memory inline.
static EMPTY_TABLE: A64FastTlbTable = A64FastTlbTable::EMPTY;

/// Marks a `MissedPages` slot as empty. No instruction accesses its last byte
/// through a mapping, because the byte after it has no address.
const NO_MISS: u64 = u64::MAX;

/// The bits of an address that TBI excludes from the translation.
const TOP_BYTE: u64 = 0xff << 56;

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

    /// Drop the entries for the page of `va`, an address without a tag.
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
        self.note_inserted(va_page);
        self.native.insert(A64FastTlbEntry {
            vpage_tag: va_page,
            host_addend: target.wrapping_sub(va_page),
        });
    }

    /// Add the entry that a page of a memory with tags has next to its other one, or
    /// in its place if accesses to it are checked.
    fn insert_tagged(&mut self, page: A64TaggedPage) {
        self.note_inserted(page.page);
        self.native.insert_tagged(page);
    }

    fn insert_open(&mut self, page: A64OpenPage) {
        self.note_inserted(page.page);
        self.native.insert_open(page);
    }

    fn note_inserted(&mut self, va_page: u64) {
        debug_assert_eq!(va_page & 0xfff, 0);
        if self.inserted.len() <= FEW_PAGES && !self.inserted.contains(&va_page) {
            self.inserted.push(va_page);
        }
    }

    /// Whether the table already has every entry that an access to `va` can use.
    /// `is_canonical` tells whether the address has no tag.
    fn is_complete(&self, va: u64, is_canonical: bool, has_tags: bool) -> bool {
        let has_ordinary = self.address(va, 1).is_some();
        if !has_tags {
            return has_ordinary;
        }
        self.native.tagged_page(va).is_some_and(|page| {
            has_ordinary || !is_canonical || page.host & A64TaggedPage::CHECKED != 0
        })
    }

    /// The host address of the `bytes` bytes at `va` for an access of native code
    /// that compares tags where the page needs it.
    fn checked_address(&self, va: u64, bytes: usize) -> Option<u64> {
        if let Some(host) = self.address(va, bytes) {
            return Some(host);
        }
        let page = self.native.tagged_page(va)?;
        let offset = va & 0xfff;
        let end = offset + bytes as u64;
        if end > 4096 {
            return None;
        }
        let granules = offset / A64_TAG_GRANULE..end.div_ceil(A64_TAG_GRANULE);
        let logical = (va >> 56) as u8 & 0xf;
        let matches = page.host & A64TaggedPage::CHECKED == 0
            || granules.into_iter().all(|granule| {
                // SAFETY: a valid entry has the address of the 256 tags of its page,
                // which live as long as the page. Other threads write them only as
                // bytes or atomically.
                let tag = unsafe {
                    let address = (page.tags + granule) as *const u8;
                    atomic_load_le_ptr(address, 1, Ordering::Relaxed)
                };
                tag as u8 == logical
            });
        matches.then_some((page.host & !A64TaggedPage::CHECKED) + offset)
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
    devices: DevicePages,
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
            devices: DevicePages::EMPTY,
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
        self.devices.clear();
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
        self.devices.retain(|page| Half::of(page) != half);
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
        if first == last {
            self.devices.remove(first);
        } else {
            self.devices.retain(|page| !(first..=last).contains(&page));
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

    /// Host address of the byte at `va` for an access of native code at `el` that
    /// compares no tag. `None` if the address has a tag or needs one.
    #[inline]
    pub(super) fn native_address(&self, el: u8, va: u64, write: bool) -> Option<u64> {
        let level = self.level(el);
        let table = if write { &level.write } else { &level.read };
        table.address(va, 1)
    }

    /// Whether native code at `el` can store to the `bytes` bytes at `va` itself.
    pub(super) fn has_native_store(&self, el: u8, va: u64, bytes: usize) -> bool {
        self.level(el).write.checked_address(va, bytes).is_some()
    }

    /// Whether the TLB of `el` has an entry for the first byte of `access`. The access
    /// may still need another tag, a second page or a different alignment.
    pub(super) fn has_page_of(&self, el: u8, access: LeftAccess) -> bool {
        let level = self.level(el);
        let table = if access.is_write {
            &level.write
        } else {
            &level.read
        };
        let has_tagged = table.native.tagged_page(access.address).is_some();
        has_tagged || table.address(access.address, 1).is_some()
    }

    /// Let native code at `el` make exclusive accesses to the open granules of `page`.
    pub(super) fn insert_open_page(&mut self, el: u8, page: A64OpenPage) {
        self.level_mut(el, page.page).write.insert_open(page);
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

    /// Whether native code at `el` has an entry for the open granules in the page of `va`.
    #[cfg(test)]
    pub(crate) fn has_open_page(&self, el: u8, va: u64) -> bool {
        self.level(el).write.native.open_page(va).is_some()
    }

    /// Host address of the byte at `va` for writes at `el`.
    #[cfg(test)]
    pub(crate) fn lookup_write(&self, el: u8, va: u64) -> Option<u64> {
        self.level(el).write.address(va, 1)
    }

    /// Physical address of the byte at `va` in a known Device page of `el`.
    #[cfg(test)]
    pub(crate) fn lookup_device(&self, el: u8, va: u64, write: bool) -> Option<u64> {
        self.level(el).devices.address(va, 1, write)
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
    /// The last access to a known Device page, for the statistics.
    device: AtomicU64,
}

impl Default for MissedPages {
    fn default() -> Self {
        Self {
            read: AtomicU64::new(NO_MISS),
            write: AtomicU64::new(NO_MISS),
            fetch: AtomicU64::new(NO_MISS),
            device: AtomicU64::new(NO_MISS),
        }
    }
}

impl MissedPages {
    pub(super) fn forget_data(&self) {
        for slot in [&self.read, &self.write, &self.device] {
            slot.store(NO_MISS, Ordering::Relaxed);
        }
    }

    /// The address of the last data access that missed, and whether it was a store.
    /// The store counts if an instruction had both.
    pub(super) fn data(&self) -> Option<(u64, bool)> {
        [(&self.write, true), (&self.read, false)]
            .into_iter()
            .map(|(slot, is_write)| (slot.load(Ordering::Relaxed), is_write))
            .find(|&(address, _)| address != NO_MISS)
    }

    /// Whether an access found its page among the Device pages.
    pub(super) fn has_device(&self) -> bool {
        self.device.load(Ordering::Relaxed) != NO_MISS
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
    pub(super) fn native_tables(&self, level: Option<u8>) -> (u64, u64) {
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
    pub(super) fn unprivileged_tlb_level(&self) -> Option<u8> {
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
        let (mapping, size) = self
            .translate_address_span(va_page, write, false, self.current_el > 0)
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
        self.jit_count(|stats| stats.access_calls += 1);
        if self.jit.verify_mem_undo.is_some() || self.device_address(va, length, write).is_some() {
            return;
        }
        self.populate_jit_fast_tlb(va, write);
        let last = va.wrapping_add((length as u64).saturating_sub(1));
        if va >> 12 != last >> 12 {
            self.populate_jit_fast_tlb(last, write);
        }
        if write {
            self.jit_note_missed_store(va);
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

    /// Provide the page of an access that native code has `left` to the CPU. Returns
    /// whether the TLB has the page now and did not before, so that native code can try
    /// the access again. If the page was there, native code left the access for another
    /// reason, for which it would do so again. An access to two pages needs both, and is
    /// not tried again.
    pub(super) fn jit_provide_left_page(&mut self, left: LeftAccess, unprivileged: bool) -> bool {
        let LeftAccess {
            address, is_write, ..
        } = left;
        let last = address.wrapping_add(left.bytes.saturating_sub(1));
        if self.jit.verify_mem_undo.is_some() || (address ^ last) >> 12 != 0 {
            return false;
        }
        let level = if unprivileged {
            self.unprivileged_tlb_level()
        } else {
            Some(self.current_el)
        };
        let Some(el) = level else {
            return false;
        };
        if self.jit.fast_tlb.has_page_of(el, left) {
            return false;
        }
        self.jit_cache_page(address, is_write, unprivileged);
        if is_write && self.jit_note_missed_store(address) {
            self.jit_cache_page(address, is_write, unprivileged);
        }
        self.jit.fast_tlb.has_page_of(el, left)
    }

    /// Add the page of `va` to the TLB of `el`, whose translation regime is the
    /// current one. The caller has established [`Self::tlb_covers_data`].
    fn tlb_insert_data(&mut self, el: u8, va: u64, write: bool) {
        // An address with a tag in its ignored top byte misses the ordinary entries,
        // which hold whole addresses.
        let address = self.effective_data_address(va, self.current_el);
        let is_canonical = address == va;
        let has_tags = self.memory.has_allocation_tags();
        if !is_canonical && !has_tags {
            return;
        }
        let level = self.jit.fast_tlb.level(el);
        let table = if write { &level.write } else { &level.read };
        if table.is_complete(va, is_canonical, has_tags)
            || write && level.observed.address(va, 1).is_some()
            || level.devices.address(va, 1, write).is_some()
        {
            return;
        }
        let va_page = address & !0xFFF;
        // Only cache a page when translating its page base succeeds cleanly to
        // Normal memory and the underlying ArmMemory confirms a contiguous
        // 4 KiB plain-RAM host pointer for that page.
        // The address of the access may still have to be reported with its tag.
        let tag = self.tbi_tag.load(Ordering::Relaxed);
        let translation = self.translate_address_span(va_page, write, false, el > 0);
        self.tbi_tag.store(tag, Ordering::Relaxed);
        let Ok((mapping, size)) = translation else {
            return;
        };
        self.jit.note_mapping(va_page, &mapping, size);
        let pa_page = mapping.pa;
        if pa_page & 0xFFF != 0 {
            return;
        }
        if matches!(mapping.attributes.mem_type, MemoryType::Device(_)) {
            if is_canonical {
                let level = self.jit.fast_tlb.level_mut(el, va_page);
                level.devices.insert(va_page, pa_page, write);
            }
            return;
        }
        if write && self.jit_has_code_of(pa_page) {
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
        let tag_page = if has_tags {
            self.memory.jit_tag_page(pa_page)
        } else {
            None
        };
        // The ordinary entries of a page let accesses pass without a tag.
        let is_checked = tag_page.is_some_and(|tags| tags.is_checked());
        let other_top_byte = self.effective_data_address(va ^ TOP_BYTE, self.current_el);
        let level = self.jit.fast_tlb.level_mut(el, va_page);
        let (table, target) = if observed {
            (&mut level.observed, pa_page)
        } else if write {
            (&mut level.write, host_ptr as u64)
        } else {
            (&mut level.read, host_ptr as u64)
        };
        if let Some(tags) = tag_page.filter(|_| !observed) {
            let ignored = if other_top_byte == address {
                TOP_BYTE
            } else {
                0
            };
            let checked = u64::from(is_checked) * A64TaggedPage::CHECKED;
            table.insert_tagged(A64TaggedPage {
                page: va_page,
                compared: !(ignored | 0xfff),
                host: host_ptr as u64 | checked,
                tags: tags.address(),
            });
        }
        if is_canonical && !is_checked {
            table.insert(va_page, target);
        }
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
        // A process in AArch32 state has the translation regime of EL0.
        if !self.may_use_caches()
            || self.aarch32.is_some() && self.current_el != 0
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

    /// The halfword of a T32 instruction at `pc`, as [`Self::tlb_fetch`].
    pub(in crate::aarch64) fn tlb_fetch_halfword(&self, pc: u64) -> Option<u16> {
        if !self.jit.interpreter_uses_tlb {
            return None;
        }
        let level = self.jit.fast_tlb.level(self.current_el);
        if pc & 1 == 0
            && let Some(host) = level.fetch.address(pc, 2)
        {
            // SAFETY: as in `tlb_fetch`.
            let halfword = unsafe { atomic_load_le_ptr(host as *const u8, 2, Ordering::Relaxed) };
            return Some(halfword as u16);
        }
        self.jit.missed_pages.fetch.store(pc, Ordering::Relaxed);
        None
    }

    /// Whether the interpreter and the callbacks may use the TLBs for data now. The
    /// callbacks of a process only may while its native code uses them itself.
    #[inline]
    fn tlb_is_current(&self) -> bool {
        let jit = &self.jit;
        jit.interpreter_uses_tlb
            || jit.multi_block_active && jit.multi_block_user_mode && jit.fast_tlb.armed
    }

    /// Whether an interpreted data access that is `privileged` or not may use the
    /// TLBs of the current exception level. Unprivileged accesses of the kernel
    /// have other permissions.
    #[inline]
    pub(in crate::aarch64) fn tlb_serves_access(&self, privileged: bool) -> bool {
        self.tlb_is_current() && privileged == (self.current_el > 0)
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

    /// Both halves of the 16 bytes at `va`, a multiple of 16, as one access under
    /// the conditions of [`Self::tlb_read`].
    #[inline]
    pub(in crate::aarch64) fn tlb_read_quadword(&self, va: u64) -> Option<(u64, u64)> {
        let level = self.jit.fast_tlb.level(self.current_el);
        let host = level.read.address(va, 16)?;
        // SAFETY: as in `tlb_fetch`. The entry is for a whole page, so the host
        // address is as aligned as `va`.
        Some(unsafe { load_quadword(host as *const u8) })
    }

    /// Write both halves of the 16 bytes at `va`, a multiple of 16, as one access
    /// under the conditions of [`Self::tlb_write`]. Returns whether it did.
    #[inline]
    pub(in crate::aarch64) fn tlb_write_quadword(&mut self, va: u64, value: (u64, u64)) -> bool {
        let level = self.jit.fast_tlb.level(self.current_el);
        let Some(host) = level.write.address(va, 16) else {
            let block = u128::from(value.0) | u128::from(value.1) << 64;
            return self.observed_address(va, 16).is_some_and(|address| {
                self.memory.has_single_quadword(address)
                    && self.memory.write(address, &block.to_le_bytes()).is_ok()
            });
        };
        // SAFETY: as in `tlb_read_quadword`. The entry permits writes, and its
        // page holds no compiled code.
        unsafe { store_quadword(host as *mut u8, value) };
        true
    }

    /// Physical address of the `width` bytes at `va` if stores to them have to
    /// reach the memory system, succeed at the current exception level and do not
    /// change compiled code. `None` if that is not known without a translation.
    #[inline]
    pub(super) fn observed_address(&self, va: u64, width: usize) -> Option<u64> {
        if !self.tlb_is_current() {
            return None;
        }
        let level = self.jit.fast_tlb.level(self.current_el);
        level.observed.address(va, width)
    }

    /// Physical address of the `width` bytes at `va` if a data access to them passes the
    /// translation at the current exception level and gets a Device memory type from it.
    /// `None` if that is not known without a translation.
    #[inline]
    pub(super) fn device_address(&self, va: u64, width: usize, write: bool) -> Option<u64> {
        if !self.tlb_is_current() {
            return None;
        }
        let level = self.jit.fast_tlb.level(self.current_el);
        level.devices.address(va, width, write)
    }

    /// [`Self::device_address`] for an access that the interpreter makes instead of a
    /// translation.
    #[inline]
    pub(in crate::aarch64) fn tlb_device_address(
        &self,
        va: u64,
        width: usize,
        write: bool,
    ) -> Option<u64> {
        let physical = self.device_address(va, width, write)?;
        // As the translation does: a fault reports the whole address, which has no tag.
        self.tbi_tag.store(0, Ordering::Relaxed);
        self.jit.missed_pages.device.store(va, Ordering::Relaxed);
        Some(physical)
    }

    /// Whether a TLB shows that a data access to the `width` bytes at `va`
    /// succeeds and only reaches RAM without compiled code.
    #[inline]
    pub(super) fn tlb_admits_access(&self, va: u64, width: usize, write: bool) -> bool {
        if !self.tlb_is_current() {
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

    /// Only native code learns of the changes of an address space before it runs, and only
    /// if it may use the entries.
    #[test]
    fn the_callbacks_of_a_process_use_the_entries_while_native_code_does() {
        let mut cpu = AArch64Cpu::new(
            AArch64Config::default(),
            Box::new(FlatMemory::new(0, 0x10000)),
        );
        cpu.enter_el0();
        cpu.set_jit_mem(true);
        cpu.populate_jit_fast_tlb(0x2000, false);
        for case in 0..8_u32 {
            let [active, is_process, armed] = [1, 2, 4].map(|bit| case & bit != 0);
            cpu.jit.multi_block_active = active;
            cpu.jit.multi_block_user_mode = is_process;
            cpu.jit.fast_tlb.armed = armed;
            let expected = active && is_process && armed;
            assert_eq!(cpu.tlb_serves_access(false), expected, "case {case}");
            let admitted = cpu.tlb_admits_access(0x2008, 8, false);
            assert_eq!(admitted, expected, "case {case}");
            assert!(!cpu.tlb_serves_access(true), "case {case}: privileged");
        }
    }

    /// The entry for a page whose top byte is ignored and whose tags are not compared.
    fn unchecked_page(page: u64) -> A64TaggedPage {
        A64TaggedPage {
            page,
            compared: !(TOP_BYTE | 0xfff),
            host: 0x5000,
            tags: 0x100,
        }
    }

    /// A page of 256 bytes with tags, aligned as an entry needs it.
    #[repr(align(256))]
    struct Tags([u8; 256]);

    #[test]
    fn a_checked_page_needs_the_tag_of_each_granule() {
        let mut tags = Tags([5; 256]);
        tags.0[3] = 6;
        let mut table = Table::new();
        table.insert_tagged(A64TaggedPage {
            page: 0x7000,
            compared: !(TOP_BYTE | 0xfff),
            host: 0x9000 | A64TaggedPage::CHECKED,
            tags: tags.0.as_ptr() as u64,
        });
        for (va, bytes, expected) in [
            (0x7000, 48, Some(0x9000)),
            (0x7001, 47, Some(0x9001)),
            (0x7001, 48, None),
            (0x7030, 1, None),
            (0x703f, 2, None),
            (0x7040, 16, Some(0x9040)),
            (0x7fff, 1, Some(0x9fff)),
            (0x7fff, 2, None),
            (0x8000, 1, None),
        ] {
            let logical = 0xa5 << 56;
            assert_eq!(table.checked_address(va | logical, bytes), expected);
            assert_eq!(table.checked_address(va, bytes), None, "{va:#x}: tag 0");
        }
        assert_eq!(table.checked_address(0x7030 | 0x6 << 56, 16), Some(0x9030));
        // Accesses to the page do not need an ordinary entry, and must not have one.
        assert!(table.is_complete(0x7000, true, true));
        assert_eq!(table.address(0x7000, 1), None);
    }

    #[test]
    fn a_page_with_tags_can_need_two_entries() {
        let mut table = Table::new();
        let address = 0x7000;
        let tagged = address | 5 << 56;
        table.insert(address, 0x5000);
        assert!(table.is_complete(address, true, false));
        assert!(!table.is_complete(address, true, true), "without tags");
        table.clear();
        table.insert_tagged(unchecked_page(address));
        assert!(table.is_complete(tagged, false, true));
        assert!(!table.is_complete(address, true, true), "no address yet");
        table.insert(address, 0x5000);
        assert!(table.is_complete(address, true, true));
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
                let level = tlb.level_mut(el, va);
                for table in level.tables() {
                    table.insert(va, 0x5000);
                    table.insert_tagged(unchecked_page(va));
                }
                for write in [false, true] {
                    level.devices.insert(va, 0x5000, write);
                }
            }
            drop(&mut tlb);
            for ((el, va), kept) in [USER, KERNEL, IDENTITY].into_iter().zip(kept) {
                for write in [false, true] {
                    let hit = tlb.lookup_device(el, va, write).is_some();
                    assert_eq!(hit, kept, "{name}: EL{el} device {va:#x}");
                }
                for (index, table) in tlb.levels[usize::from(el)].tables().iter().enumerate() {
                    let hit = table.address(va, 8).is_some();
                    assert_eq!(hit, kept, "{name}: EL{el} table {index} {va:#x}");
                    // Only the entry of a page with tags ignores the top byte.
                    let tagged = va ^ 5 << 56;
                    assert_eq!(table.address(tagged, 8), None, "{name}");
                    let hit = table.checked_address(tagged, 8).is_some();
                    assert_eq!(hit, kept, "{name}: EL{el} table {index} {tagged:#x}");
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
                let page = (number / 3 + conflict) << 12;
                table.insert(page, number << 12);
                table.insert_tagged(unchecked_page(page));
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
