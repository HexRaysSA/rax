//! Tables through which native code accesses plain RAM without a callback.
//!
//! The entries hold what the MMU has checked for one paging context: address
//! space, privilege and protection. The tables are derived state that a flush of
//! the TLB empties.
//!
//! Native code on AArch64 hosts copies the entries that it uses into the
//! [`RecentPages`] in front of a table. A copy can outlive its entry, so whatever
//! removes a page from the table removes it from there as well.

use rax_smir::abi::aarch64::A64FastTlbEntry;
use rax_smir::abi::recent_pages::{RecentPages, RecentPagesTable};

use super::address_spaces::SPACES;
use super::*;

pub(super) const JIT_FAST_TLB_SIZE: usize = 1024;
pub(super) const JIT_FAST_TLB_MASK: usize = JIT_FAST_TLB_SIZE - 1;

/// Contexts whose tables exist at the same time. Changes between user code,
/// supervisor code and supervisor code that accesses user pages (RFLAGS.AC with
/// CR4.SMAP) are frequent, so that each of the three has its own tables.
const CONTEXTS: usize = 3;

/// Direct-mapped inline JIT data TLB entry (`16` bytes, 16-byte aligned).
///
/// The emitted native fast path indexes a table by
/// `(vaddr >> 12) & (JIT_FAST_TLB_SIZE - 1)`, checks `entry.tag == (vaddr & !0xFFF)`,
/// and accesses `*(vaddr.wrapping_add(entry.addend))` directly without spilling
/// guest GPRs or calling into Rust.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct JitFastTlbEntry {
    pub(super) tag: u64,
    pub(super) addend: u64,
}

impl JitFastTlbEntry {
    /// An entry at `index` that matches no address, even in code that compares
    /// the tag with all bits of an address and ignores a difference in the page
    /// offset.
    #[inline(always)]
    fn empty(index: usize) -> Self {
        let entry = A64FastTlbEntry::empty(index);
        Self {
            tag: entry.vpage_tag,
            addend: entry.host_addend,
        }
    }
}

/// Which address spaces have a page.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Scope {
    /// The current one.
    Local,
    /// All of them, because the page is global (Intel SDM Vol. 3A 4.10.2.4).
    Global,
}

/// Indices of the entries that have received a page of one scope. An entry can
/// be there more than once, and can hold a page of the other scope by now, see
/// [`Table::is_global`].
#[derive(Default)]
struct Filled(Vec<u16>);

impl Filled {
    /// Indices after which clearing the whole table is not slower.
    const LIMIT: usize = JIT_FAST_TLB_SIZE / 2;

    #[inline(always)]
    fn push(&mut self, index: usize) {
        if self.0.len() < Self::LIMIT {
            self.0.push(index as u16);
        }
    }

    /// Whether indices can be missing.
    fn is_incomplete(&self) -> bool {
        self.0.len() == Self::LIMIT
    }
}

/// Pages that one kind of access reaches.
struct Table {
    native: Box<RecentPagesTable<[JitFastTlbEntry; JIT_FAST_TLB_SIZE]>>,
    /// Bits of the entries that received a global page last.
    global: [u64; JIT_FAST_TLB_SIZE / 64],
    filled: [Filled; 2],
}

impl Default for Table {
    fn default() -> Self {
        Self {
            native: Box::new(RecentPagesTable {
                recent: RecentPages::EMPTY,
                table: std::array::from_fn(JitFastTlbEntry::empty),
            }),
            global: [0; JIT_FAST_TLB_SIZE / 64],
            filled: Default::default(),
        }
    }
}

impl Table {
    #[inline(always)]
    fn index(vaddr: u64) -> usize {
        (vaddr >> 12) as usize & JIT_FAST_TLB_MASK
    }

    #[inline(always)]
    fn entry(&mut self, vaddr: u64) -> &mut JitFastTlbEntry {
        &mut self.native.table[Self::index(vaddr)]
    }

    #[inline(always)]
    fn insert(&mut self, page_vaddr: u64, host_page: u64, scope: Scope) {
        let entry = JitFastTlbEntry {
            tag: page_vaddr,
            addend: host_page.wrapping_sub(page_vaddr),
        };
        self.put(entry, scope);
    }

    #[inline(always)]
    fn put(&mut self, entry: JitFastTlbEntry, scope: Scope) {
        let index = Self::index(entry.tag);
        self.native.table[index] = entry;
        let bit = 1 << (index % 64);
        let global = &mut self.global[index / 64];
        *global = match scope {
            Scope::Local => *global & !bit,
            Scope::Global => *global | bit,
        };
        self.filled[scope as usize].push(index);
    }

    /// Whether the last page that the entry at `index` has received is global.
    #[inline(always)]
    fn is_global(&self, index: usize) -> bool {
        self.global[index / 64] >> (index % 64) & 1 != 0
    }

    /// Find the host page like an access of native code, which then remembers it.
    #[cfg(test)]
    fn access(&mut self, page_vaddr: u64) -> Option<u64> {
        let recent = &self.native.recent;
        let pages = (0..RecentPages::COUNT).filter_map(|index| recent.page(index));
        let known = pages.into_iter().find(|&[page, _]| page == page_vaddr);
        if let Some([_, host_page]) = known {
            return Some(host_page);
        }
        let entry = *self.entry(page_vaddr);
        let host_page = page_vaddr.wrapping_add(entry.addend);
        (entry.tag == page_vaddr).then(|| {
            let place = Self::index(page_vaddr) % RecentPages::COUNT;
            self.native.recent.set(place, page_vaddr, host_page);
            host_page
        })
    }

    fn remove(&mut self, page_vaddr: u64) {
        let entry = self.entry(page_vaddr);
        if entry.tag == page_vaddr {
            *entry = JitFastTlbEntry::empty(Self::index(page_vaddr));
        }
        // The page can have lost its entry to another one before.
        self.native.recent.remove(page_vaddr);
    }

    /// Whether the table has not received a page since it was empty. There are no
    /// recent pages either then.
    fn is_empty(&self) -> bool {
        self.filled.iter().all(|filled| filled.0.is_empty())
    }

    /// Remove every page that leads to a host page.
    fn remove_host_page(&mut self, host_page: u64) {
        if self.is_empty() {
            return;
        }
        for (index, entry) in self.native.table.iter_mut().enumerate() {
            if entry.tag.wrapping_add(entry.addend) == host_page {
                *entry = JitFastTlbEntry::empty(index);
            }
        }
        self.native.recent.remove_host_page(host_page);
    }

    fn clear(&mut self) {
        if self.filled.iter().any(Filled::is_incomplete) {
            for (index, entry) in self.native.table.iter_mut().enumerate() {
                *entry = JitFastTlbEntry::empty(index);
            }
            self.native.recent.clear();
            self.filled.iter_mut().for_each(|filled| filled.0.clear());
        } else {
            self.clear_scope(Scope::Local);
            self.clear_scope(Scope::Global);
        }
    }

    /// Remove the pages that belong to one address space.
    fn clear_local(&mut self) {
        if self.filled[Scope::Local as usize].is_incomplete() {
            self.clear();
        } else {
            self.clear_scope(Scope::Local);
        }
    }

    fn clear_scope(&mut self, scope: Scope) {
        self.take_scope(scope, |_| ());
    }

    /// Remove the pages of one scope, whose list has to be complete, and hand
    /// each of them to `receive`.
    fn take_scope(&mut self, scope: Scope, mut receive: impl FnMut(JitFastTlbEntry)) {
        let mut filled = std::mem::take(&mut self.filled[scope as usize].0);
        if !filled.is_empty() {
            // Nobody knows the scope of a recent page.
            self.native.recent.clear();
        }
        for index in filled.drain(..).map(usize::from) {
            let empty = JitFastTlbEntry::empty(index);
            let has_scope = self.is_global(index) == (scope == Scope::Global);
            let entry = &mut self.native.table[index];
            if has_scope && entry.tag != empty.tag {
                receive(std::mem::replace(entry, empty));
            }
        }
        // Its allocation is used again.
        self.filled[scope as usize].0 = filled;
    }

    /// Move the pages of the current address space to `saved`, unless there are
    /// too many. None of them stays here.
    fn save_local(&mut self, saved: &mut Vec<JitFastTlbEntry>) {
        saved.clear();
        if self.filled[Scope::Local as usize].is_incomplete() {
            self.clear();
        } else {
            self.take_scope(Scope::Local, |entry| saved.push(entry));
        }
    }
}

/// Tables of one paging context.
struct ContextTables {
    /// Plain non-MMIO RAM.
    read: Table,
    /// Plain RAM that is dirty already and has no code.
    write: Table,
    /// CR3 and the protection controls under which the entries are valid.
    context: (u64, u64),
}

impl Default for ContextTables {
    fn default() -> Self {
        Self {
            read: Table::default(),
            write: Table::default(),
            context: (u64::MAX, u64::MAX),
        }
    }
}

/// CR4.SMAP in the protection controls of a context.
const CONTEXT_SMAP: u64 = 1 << 8;
/// Whether RFLAGS.AC lets supervisor code access user pages there.
const CONTEXT_AC: u64 = 1 << 10;

impl ContextTables {
    /// Remove the entries that are not valid in `context`. Returns the addresses
    /// of the tables for reads and writes.
    #[inline(always)]
    fn enter(&mut self, context: (u64, u64)) -> [u64; 2] {
        if self.context != context {
            self.change(context);
        }
        self.addresses()
    }

    #[inline(always)]
    fn addresses(&self) -> [u64; 2] {
        [&self.read, &self.write].map(|table| table.native.address())
    }

    fn change(&mut self, context: (u64, u64)) {
        for table in [&mut self.read, &mut self.write] {
            if self.context.1 == context.1 {
                // Another address space with the same protection.
                table.clear_local();
            } else {
                table.clear();
            }
        }
        self.context = context;
    }
}

/// Pages of an address space that is not the current one, in one context.
#[derive(Default)]
struct SavedTables {
    read: Vec<JitFastTlbEntry>,
    write: Vec<JitFastTlbEntry>,
    /// The protection controls under which the entries are valid.
    protection: u64,
}

#[derive(Default)]
pub(super) struct FastTlb {
    contexts: [ContextTables; CONTEXTS],
    /// Index of the context in which the CPU runs.
    current: usize,
    /// Pages of the address spaces to which the guest can return.
    saved: [[SavedTables; CONTEXTS]; SPACES],
}

impl FastTlb {
    #[inline(always)]
    fn current(&mut self) -> &mut ContextTables {
        &mut self.contexts[self.current]
    }

    /// Save the pages of the current address space as those of `space` and
    /// continue with the one of `cr3`, which has none yet.
    pub(super) fn leave_address_space(&mut self, space: usize, cr3: u64) {
        for (tables, saved) in self.contexts.iter_mut().zip(&mut self.saved[space]) {
            tables.read.save_local(&mut saved.read);
            tables.write.save_local(&mut saved.write);
            saved.protection = tables.context.1;
            tables.context.0 = cr3;
        }
    }

    /// Take back the pages of `space`, which is the current one now and whose
    /// translations are still the same.
    pub(super) fn return_to_address_space(&mut self, space: usize) {
        for (tables, saved) in self.contexts.iter_mut().zip(&mut self.saved[space]) {
            if tables.context.1 == saved.protection {
                for entry in saved.read.drain(..) {
                    tables.read.put(entry, Scope::Local);
                }
                for entry in saved.write.drain(..) {
                    tables.write.put(entry, Scope::Local);
                }
            }
        }
        self.forget_address_space(space);
    }

    pub(super) fn forget_address_space(&mut self, space: usize) {
        for saved in &mut self.saved[space] {
            saved.read.clear();
            saved.write.clear();
        }
    }

    /// Remove the pages of the current address space.
    pub(super) fn clear_local(&mut self) {
        for tables in &mut self.contexts {
            tables.read.clear_local();
            tables.write.clear_local();
        }
    }

    /// Remove every page of every address space.
    pub(super) fn clear(&mut self) {
        for tables in &mut self.contexts {
            tables.read.clear();
            tables.write.clear();
        }
        for space in 0..SPACES {
            self.forget_address_space(space);
        }
    }

    /// Stores of every address space for which `matches` is true go to the
    /// runtime when the guest returns to it.
    fn remove_saved_writes(&mut self, matches: impl Fn(&JitFastTlbEntry) -> bool) {
        for saved in self.saved.iter_mut().flatten() {
            saved.write.retain(|entry| !matches(entry));
        }
    }

    /// Forget a page that has a different translation now. Other address spaces
    /// compare theirs with the paging structures before they use it again.
    pub(super) fn remove(&mut self, page_vaddr: u64) {
        for tables in &mut self.contexts {
            tables.read.remove(page_vaddr);
            tables.write.remove(page_vaddr);
        }
    }

    /// Make stores to a linear page reach the runtime.
    pub(super) fn remove_writes_at(&mut self, page_vaddr: u64) {
        for tables in &mut self.contexts {
            tables.write.remove(page_vaddr);
        }
        self.remove_saved_writes(|entry| entry.tag == page_vaddr);
    }

    /// Make stores to a host page reach the runtime.
    pub(super) fn remove_writes_to(&mut self, host_page: u64) {
        self.remove_saved_writes(|entry| entry.tag.wrapping_add(entry.addend) == host_page);
        for tables in &mut self.contexts {
            tables.write.remove_host_page(host_page);
        }
    }

    #[cfg(test)]
    pub(super) fn holds(&mut self, page_vaddr: u64) -> [bool; 2] {
        self.host_pages(page_vaddr).map(|page| page.is_some())
    }

    /// Host addresses at which native code would read and write a page now.
    #[cfg(test)]
    pub(super) fn host_pages(&mut self, page_vaddr: u64) -> [Option<u64>; 2] {
        let tables = self.current();
        [&mut tables.read, &mut tables.write].map(|table| table.access(page_vaddr))
    }
}

impl Mmu {
    /// Clear populated inline JIT read/write fast-TLB tables.
    pub(crate) fn flush_jit_fast_tlb(&mut self) {
        self.jit_fast_tlb.clear();
    }

    /// Scope of the translation for `vaddr` that the TLB holds.
    #[inline(always)]
    fn translation_scope(&self, vaddr: u64) -> Scope {
        if self.has_global_translation(vaddr) {
            Scope::Global
        } else {
            Scope::Local
        }
    }

    /// Whether RFLAGS.AC lets supervisor code access user pages that CR4.SMAP
    /// would protect.
    #[inline(always)]
    fn accesses_user_pages(sregs: &SystemRegisters, rflags: u64) -> bool {
        sregs.cr4 >> 21 & 1 != 0 && rflags >> 18 & 1 != 0 && !privilege::is_user(sregs)
    }

    /// Use the tables for the privilege level and RFLAGS.AC. Requires that
    /// [`Self::sync_jit_fast_tlb_context`] has prepared them.
    #[inline(always)]
    pub(in super::super) fn select_jit_fast_tlb(&mut self, sregs: &SystemRegisters, rflags: u64) {
        self.jit_fast_tlb.current = if privilege::is_user(sregs) {
            2
        } else {
            usize::from(Self::accesses_user_pages(sregs, rflags))
        };
    }

    /// Exact bijective paging/protection context key for the inline JIT fast-TLB.
    #[inline(always)]
    fn compute_jit_fast_tlb_context(
        sregs: &SystemRegisters,
        rflags: u64,
        pkru: u32,
        has_flat: bool,
    ) -> (u64, u64) {
        let cpl = u64::from(privilege::cpl(sregs));
        let wp = (sregs.cr0 >> 16) & 1;
        let pg = (sregs.cr0 >> 31) & 1;
        let pe = sregs.cr0 & 1;
        let pae = (sregs.cr4 >> 5) & 1;
        let pse = (sregs.cr4 >> 4) & 1;
        let smep = (sregs.cr4 >> 20) & 1;
        let smap = (sregs.cr4 >> 21) & 1;
        let pke = (sregs.cr4 >> 22) & 1;
        let ac = u64::from(Self::accesses_user_pages(sregs, rflags));
        let pkru_eff = if pke != 0 { u64::from(pkru) } else { 0 };
        let lma = (sregs.efer >> 10) & 1;
        let lme = (sregs.efer >> 8) & 1;
        let nxe = (sregs.efer >> 11) & 1;
        let ctx = cpl
            | (wp << 2)
            | (pg << 3)
            | (pe << 4)
            | (pae << 5)
            | (pse << 6)
            | (smep << 7)
            | (smap * CONTEXT_SMAP)
            | (pke << 9)
            | (ac * CONTEXT_AC)
            | (lma << 11)
            | (lme << 12)
            | (nxe << 13)
            | (u64::from(has_flat) << 14)
            | (pkru_eff << 32);
        (sregs.cr3, ctx)
    }

    /// Ensure that the tables match the current paging, privilege and PKRU
    /// context for both values of RFLAGS.AC, and select those for the value in
    /// `rflags`. A change of any control bit empties them. Returns the addresses
    /// of the tables for reads and writes with AC clear and with AC set.
    #[inline(always)]
    pub(crate) fn sync_jit_fast_tlb_context(
        &mut self,
        sregs: &SystemRegisters,
        rflags: u64,
        pkru: u32,
    ) -> [[u64; 2]; 2] {
        let (cr3, protection) =
            Self::compute_jit_fast_tlb_context(sregs, rflags, pkru, self.flat.is_some());
        self.select_jit_fast_tlb(sregs, rflags);
        let FastTlb {
            contexts, current, ..
        } = &mut self.jit_fast_tlb;
        let depends_on_ac = protection & CONTEXT_SMAP != 0 && !privilege::is_user(sregs);
        if !depends_on_ac {
            return [contexts[*current].enter((cr3, protection)); 2];
        }
        let without_ac = protection & !CONTEXT_AC;
        [
            contexts[0].enter((cr3, without_ac)),
            contexts[1].enter((cr3, without_ac | CONTEXT_AC)),
        ]
    }

    /// What [`Self::sync_jit_fast_tlb_context`] would return at CPL 0 and at
    /// CPL 3 with the current controls. `None` for a level whose tables still
    /// have the pages of other controls or another address space.
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn jit_fast_tlbs_by_level(&self) -> [Option<[[u64; 2]; 2]>; 2] {
        const CPL: u64 = 0b11;
        let FastTlb {
            contexts, current, ..
        } = &self.jit_fast_tlb;
        let (cr3, protection) = contexts[*current].context;
        let common = protection & !(CPL | CONTEXT_AC);
        let tables = |index: usize, protection: u64| {
            let tables = &contexts[index];
            (tables.context == (cr3, protection)).then(|| tables.addresses())
        };
        let supervisor = tables(0, common).and_then(|without_ac| {
            let with_ac = if common & CONTEXT_SMAP == 0 {
                without_ac
            } else {
                tables(1, common | CONTEXT_AC)?
            };
            Some([without_ac, with_ac])
        });
        let user = tables(2, common | CPL).map(|tables| [tables; 2]);
        [supervisor, user]
    }

    /// Populate one 4 KiB plain-RAM page into the read table after a verified
    /// translation. Requires the entire 4 KiB physical page to reside in
    /// contiguous non-MMIO RAM (`ram_ptr::<4096>` or `FlatTranslation::jit_ram_page_host_ptr`).
    #[inline(always)]
    pub(in super::super) fn populate_jit_read_tlb(&mut self, vaddr: u64, paddr: u64) {
        if self.observes_data(vaddr & !0xFFF, 0x1000)
            || self.protection.is_implicit()
            || rax_observability::memtrace::is_active()
        {
            return;
        }
        let page_vaddr = vaddr & !0xFFF;
        let host_page = if let Some(ref flat) = self.flat {
            match flat.jit_ram_page_host_ptr(page_vaddr, false) {
                Some(ptr) => ptr as u64,
                None => return,
            }
        } else {
            if self.user_tables.is_some() {
                return;
            }
            let page_paddr = paddr & !0xFFF;
            match self.ram_ptr::<4096>(page_paddr) {
                Some(ptr) => ptr as u64,
                None => return,
            }
        };
        let scope = self.translation_scope(page_vaddr);
        let tables = self.jit_fast_tlb.current();
        tables.read.insert(page_vaddr, host_page, scope);
    }

    /// Populate one 4 KiB plain-RAM, non-code, dirty page into the write table
    /// after a verified store translation.
    #[inline(always)]
    pub(in super::super) fn populate_jit_write_tlb(&mut self, vaddr: u64, paddr: u64) {
        if self.observes_data(vaddr & !0xFFF, 0x1000)
            || self.protection.is_implicit()
            || self.is_code_page(vaddr)
            || rax_observability::memtrace::is_active()
        {
            return;
        }
        let page_vaddr = vaddr & !0xFFF;
        let host_page = if let Some(ref flat) = self.flat {
            if rax_memory::reservations::write_watches_active() {
                return;
            }
            match flat.jit_ram_page_host_ptr(page_vaddr, true) {
                Some(ptr) => ptr as u64,
                None => return,
            }
        } else {
            if self.user_tables.is_some() {
                return;
            }
            let page_paddr = paddr & !0xFFF;
            match self.ram_write_ptr::<4096>(page_paddr) {
                Some(ptr) => ptr as u64,
                None => return,
            }
        };
        if self.code_pages.is_code_page(host_page as usize)
            || self.memory_domain.has_page_reservation(host_page as usize)
        {
            return;
        }
        let scope = self.translation_scope(page_vaddr);
        let tables = self.jit_fast_tlb.current();
        tables.write.insert(page_vaddr, host_page, scope);
    }

    /// Fast-path plain-RAM store of a return address via the armed write table
    /// (used by `rax_jit_call` to push `return_pc` without a full MMU
    /// translation). The slot has 8 bytes if `wide` is set and 4 bytes
    /// otherwise. Returns `true` iff the slot fits inside a single cached
    /// writable non-code RAM page and the store succeeded.
    #[inline(always)]
    pub(in super::super) fn jit_fast_tlb_push(&self, vaddr: u64, val: u64, wide: bool) -> bool {
        if (vaddr & 0xFFF) > if wide { 0xFF8 } else { 0xFFC } {
            return false;
        }
        let page_vaddr = vaddr & !0xFFF;
        let idx = ((page_vaddr >> 12) as usize) & JIT_FAST_TLB_MASK;
        let tables = &self.jit_fast_tlb.contexts[self.jit_fast_tlb.current];
        let entry = tables.write.native.table[idx];
        if entry.tag != page_vaddr {
            return false;
        }
        let host_ptr = vaddr.wrapping_add(entry.addend) as *mut u8;
        // SAFETY: `populate_jit_write_tlb` only inserts `entry` when the entire
        // 4 KiB page resides in contiguous writable non-MMIO guest RAM
        // (`ram_write_ptr::<4096>`), and the offset check above guarantees that
        // all bytes of the slot lie within that page.
        unsafe {
            if wide {
                atomic_ram::write_u64_le_relaxed_ptr(host_ptr, val);
            } else {
                atomic_ram::write_u32_le_relaxed_ptr(host_ptr, val as u32);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u64 = 0x1000;
    /// Distance of two pages with the same entry.
    const TABLE_SPAN: u64 = PAGE * JIT_FAST_TLB_SIZE as u64;

    fn holds(table: &mut Table, page: u64) -> bool {
        table.access(page).is_some()
    }

    /// A page that native code has used stays in front of the table when another one
    /// takes its entry. Every way to remove it from the table has to find it there.
    #[test]
    fn whatever_removes_a_page_removes_its_copies() {
        let removals: [(&str, fn(&mut Table)); 5] = [
            ("one page", |table| table.remove(PAGE)),
            ("a host page", |table| table.remove_host_page(8 * PAGE)),
            ("all pages", Table::clear),
            ("an address space", Table::clear_local),
            ("a saved address space", |table| {
                table.save_local(&mut Vec::new())
            }),
        ];
        for (name, remove) in removals {
            for count in [1, Filled::LIMIT, JIT_FAST_TLB_SIZE] {
                let mut table = Table::default();
                for index in 0..count as u64 {
                    table.insert(index * PAGE, (index + 7) * PAGE, Scope::Local);
                }
                table.insert(PAGE, 8 * PAGE, Scope::Local);
                assert_eq!(table.access(PAGE), Some(8 * PAGE));
                table.insert(PAGE + TABLE_SPAN, 9 * PAGE, Scope::Global);
                assert_eq!(table.access(PAGE), Some(8 * PAGE), "the copy of {name}");
                remove(&mut table);
                assert_eq!(table.access(PAGE), None, "{name} of {count}");
            }
        }
    }

    /// The entry of a global page can have a copy, too. A change of the address space
    /// drops it although the entry stays.
    #[test]
    fn copies_of_global_pages_come_back() {
        let mut table = Table::default();
        table.insert(PAGE, 8 * PAGE, Scope::Global);
        table.insert(2 * PAGE, 9 * PAGE, Scope::Local);
        assert_eq!(table.access(PAGE), Some(8 * PAGE));
        table.clear_local();
        let recent = &table.native.recent;
        assert!((0..RecentPages::COUNT).all(|index| recent.page(index).is_none()));
        assert_eq!(table.access(PAGE), Some(8 * PAGE));
        table.clear();
        assert_eq!(table.access(PAGE), None);
    }

    #[test]
    fn a_change_of_the_address_space_removes_every_local_page() {
        for count in [1, Filled::LIMIT, Filled::LIMIT + 1, JIT_FAST_TLB_SIZE] {
            let mut table = Table::default();
            let pages = (0..count as u64).map(|index| index * PAGE);
            for page in pages.clone() {
                // The same entry receives a page of each scope.
                table.insert(page + TABLE_SPAN, page, Scope::Global);
                table.insert(page, page, Scope::Local);
            }
            table.clear_local();
            for page in pages {
                assert!(!holds(&mut table, page), "{count} pages, {page:#x}");
            }
        }
    }

    #[test]
    fn a_change_of_the_address_space_keeps_global_pages() {
        let mut table = Table::default();
        table.insert(0, 0, Scope::Global);
        table.insert(PAGE, 0, Scope::Local);
        table.clear_local();
        assert!(holds(&mut table, 0) && !holds(&mut table, PAGE));
        assert!(!table.is_empty());
        table.clear();
        assert!(!holds(&mut table, 0));
        assert!(table.is_empty());
    }

    #[test]
    fn a_flush_removes_every_page() {
        for scope in [Scope::Local, Scope::Global] {
            for count in [1, Filled::LIMIT, JIT_FAST_TLB_SIZE] {
                let mut table = Table::default();
                let pages = (0..count as u64).map(|index| index * PAGE);
                pages
                    .clone()
                    .for_each(|page| table.insert(page, page, scope));
                table.clear();
                for page in pages {
                    assert!(!holds(&mut table, page), "{count} pages, {page:#x}");
                }
            }
        }
    }
}
