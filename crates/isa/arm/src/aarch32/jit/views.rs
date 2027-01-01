//! Host addresses and jump targets that native code uses inline.
//!
//! They hold for one CPU configuration in one state of the address
//! translation, and a [`View`] has the tables for such a pair. The views of
//! earlier states are kept, so a guest that switches between a few of them,
//! like a kernel that opens the user memory for each copy, finds what it has
//! learned before.
//!
//! What ends entries in every view is counted, and a view follows the counts
//! when it becomes the current one. TLB maintenance by address or by ASID is
//! recorded instead, so that a view keeps the entries of other sections and of
//! other address spaces.

use super::cache::page_of;
use super::config::TranslationState;
use super::jumps::Jumps;
use super::{DataUse, PAGE_SIZE, RegionEnv, TranslationScope};
use crate::aarch32::memory::tlb::EndedTranslations;
use rax_smir::abi::aarch32::region::{A32_PAGE_SHIFT, A32TlbEntry, A32TranslationTable};

/// Views kept before the one that was used least recently is replaced. Each
/// has 300 KiB of tables, of which a guest touches a part.
const VIEW_LIMIT: usize = 32;

/// The page of the interpreter's open exclusive monitor. A store to it can
/// end the reservation, whatever guest address it uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WatchedPage {
    /// Address of the guest page.
    pub(super) address: u32,
    /// Host address of the page, or `None` if it is not RAM.
    pub(super) host: Option<u64>,
}

impl WatchedPage {
    /// Whether the guest page at `address`, which `host` backs, is this page.
    fn contains(&self, address: u32, host: u64) -> bool {
        self.address == address || self.host == Some(host)
    }
}

/// The host address of the page that a filled entry translates to.
fn host_page(entry: &A32TlbEntry) -> u64 {
    entry.addend.wrapping_add(entry.page << A32_PAGE_SHIFT)
}

/// log2 of the largest part of the address space that one TLB entry covers in
/// the short descriptor format: a supersection has 16 MiB. TLB maintenance by
/// address ends all translations of the part, unless each of them is known to
/// cover one page.
const SECTION_SHIFT: u32 = 24;
const SECTIONS: usize = 1 << (u32::BITS - SECTION_SHIFT);

fn section_of(address: u32) -> usize {
    (address >> SECTION_SHIFT) as usize
}

/// Whether `first` and `second` can have the same TLB entry.
pub(super) fn is_same_section(first: u32, second: u32) -> bool {
    section_of(first) == section_of(second)
}

/// Pages of RAM without an inline translation that [`Translations`] knows, and
/// as many pages of devices.
const KNOWN_PAGES: usize = 16;

/// The numbers of some pages, by their low bits. An empty slot has a number
/// that no page has.
struct PageSet([u32; KNOWN_PAGES]);

impl PageSet {
    const EMPTY: Self = PageSet([u32::MAX; KNOWN_PAGES]);

    fn contains(&self, page: u32) -> bool {
        let number = page >> A32_PAGE_SHIFT;
        self.0[number as usize % KNOWN_PAGES] == number
    }

    fn insert(&mut self, page: u32) {
        let number = page >> A32_PAGE_SHIFT;
        self.0[number as usize % KNOWN_PAGES] = number;
    }
}

/// A direct-mapped table of inline translations with the slots in use.
pub(super) struct Translations {
    table: Box<A32TranslationTable>,
    filled: Vec<u16>,
    /// Whether native code can have found a page in the table since it was flushed last.
    /// Its [recent pages](A32TranslationTable::recent) can include one whose slot has another
    /// page now.
    has_recent: bool,
    /// A page that the table does not translate.
    watched: Option<WatchedPage>,
    /// Pages at which accesses reach nothing but RAM.
    ram: PageSet,
    /// Pages at which an access has reached a device.
    devices: PageSet,
    /// Counts the pages filled.
    fills: u64,
}

impl Translations {
    pub(super) fn new() -> Self {
        Translations {
            table: Box::new(A32TranslationTable::EMPTY),
            filled: Vec::new(),
            has_recent: false,
            watched: None,
            ram: PageSet::EMPTY,
            devices: PageSet::EMPTY,
            fills: 0,
        }
    }

    pub(super) fn table(&self) -> *const A32TranslationTable {
        &*self.table
    }

    /// Whether the page at `page` is known to be RAM.
    pub(super) fn is_ram(&self, page: u32) -> bool {
        self.covers(page) || self.ram.contains(page)
    }

    /// Remembers that the page at `page` is RAM.
    pub(super) fn note_ram(&mut self, page: u32) {
        self.ram.insert(page);
        self.fills += 1;
    }

    /// Whether an access to the page at `page` has reached a device. The page
    /// can be RAM by now, because a guest needs no TLB maintenance after it has
    /// changed the permissions of a page or the wiring of the board.
    pub(super) fn is_device(&self, page: u32) -> bool {
        self.devices.contains(page)
    }

    /// Remembers that an access to the page at `page` has reached a device.
    pub(super) fn note_device(&mut self, page: u32) {
        self.devices.insert(page);
    }

    /// Forgets which pages are RAM and which belong to devices.
    fn forget_pages(&mut self) {
        self.ram = PageSet::EMPTY;
        self.devices = PageSet::EMPTY;
    }

    /// Whether the page that contains `address` has a translation.
    pub(super) fn covers(&self, address: u32) -> bool {
        let page = address >> A32_PAGE_SHIFT;
        self.table.entries[A32TranslationTable::index(page)].page == u64::from(page)
    }

    /// The host address of the RAM behind the guest page at `page`.
    pub(super) fn host(&self, page: u32) -> Option<*mut u8> {
        let entry = &self.table.entries[A32TranslationTable::index(page >> A32_PAGE_SHIFT)];
        let address = entry.addend.wrapping_add(u64::from(page));
        self.covers(page).then_some(address as *mut u8)
    }

    /// Drops the translation of `watched` and refuses it from now on. Any
    /// page that was watched before can be filled again.
    pub(super) fn watch(&mut self, watched: Option<WatchedPage>) {
        if self.watched == watched {
            return;
        }
        self.watched = watched;
        let Some(watched) = watched else {
            return;
        };
        self.forget_recent(|page, host| watched.contains(page, host));
        let entries = &mut self.table.entries;
        self.filled.retain(|&index| {
            let entry = &mut entries[usize::from(index)];
            let address = (entry.page as u32) << A32_PAGE_SHIFT;
            let is_watched = watched.contains(address, host_page(entry));
            if is_watched {
                *entry = A32TlbEntry::EMPTY;
            }
            !is_watched
        });
    }

    /// Whether the page at `page` in the RAM at `host` can be filled.
    pub(super) fn accepts(&self, page: u32, host: *mut u8) -> bool {
        !self
            .watched
            .is_some_and(|watched| watched.contains(page, host as u64))
    }

    /// Translates the page that contains `address` to the RAM at `host`.
    pub(super) fn fill(&mut self, address: u32, host: *mut u8) {
        let page = address >> A32_PAGE_SHIFT;
        let index = A32TranslationTable::index(page);
        let entry = &mut self.table.entries[index];
        if *entry == A32TlbEntry::EMPTY {
            self.filled.push(index as u16);
        }
        *entry = A32TlbEntry {
            page: u64::from(page),
            addend: (host as u64).wrapping_sub(u64::from(page) << A32_PAGE_SHIFT),
        };
        self.has_recent = true;
        self.fills += 1;
    }

    /// Has native code look into the table again for the pages for which `is_stale`
    /// holds. It receives the addresses of the guest page and of its host page.
    fn forget_recent(&mut self, is_stale: impl Fn(u32, u64) -> bool) {
        if self.has_recent {
            self.table.recent.forget(is_stale);
        }
    }

    fn flush(&mut self) {
        self.forget_pages();
        self.forget_recent(|_, _| true);
        self.has_recent = false;
        for index in self.filled.drain(..) {
            self.table.entries[usize::from(index)] = A32TlbEntry::EMPTY;
        }
    }

    /// Drops the translation of the page at `page`.
    fn flush_page(&mut self, page: u32) {
        self.forget_pages();
        self.forget_recent(|recent, _| recent == page);
        if !self.covers(page) {
            return;
        }
        let index = A32TranslationTable::index(page >> A32_PAGE_SHIFT);
        self.table.entries[index] = A32TlbEntry::EMPTY;
        let position = self
            .filled
            .iter()
            .position(|&filled| usize::from(filled) == index);
        if let Some(position) = position {
            self.filled.swap_remove(position);
        }
    }

    /// Drops the translations in the section of `address`.
    fn flush_section(&mut self, address: u32) {
        self.forget_pages();
        self.forget_recent(|recent, _| is_same_section(recent, address));
        let entries = &mut self.table.entries;
        self.filled.retain(|&index| {
            let entry = &mut entries[usize::from(index)];
            let is_ended = is_same_section((entry.page as u32) << A32_PAGE_SHIFT, address);
            if is_ended {
                *entry = A32TlbEntry::EMPTY;
            }
            !is_ended
        });
    }

    /// Copies the entries of `source` at the addresses that `is_shared`
    /// accepts to the empty table, with the page that `source` refuses.
    fn inherit(&mut self, source: &Self, is_shared: impl Fn(u32) -> bool) {
        self.watched = source.watched;
        for &index in &source.filled {
            let entry = source.table.entries[usize::from(index)];
            if is_shared((entry.page as u32) << A32_PAGE_SHIFT) {
                self.table.entries[usize::from(index)] = entry;
                self.filled.push(index);
            }
        }
        self.has_recent = true;
        self.fills += 1;
    }
}

/// What a region depends on in a code page: its identity, whose low bits are
/// zero, and whether loads read the code as well.
pub(super) fn code_key(identity: u64, loads_code: bool) -> u64 {
    debug_assert_eq!(identity % PAGE_SIZE as u64, 0);
    identity | u64::from(loads_code)
}

/// Entries of [`Identities`]. The code of a kernel has several hundred pages.
const IDENTITY_ENTRIES: usize = 1024;

/// The [keys](code_key) of code pages, by page number.
struct Identities {
    /// Page number, or [`u32::MAX`] for an empty entry, and key.
    entries: Box<[(u32, u64)]>,
    /// The slots in use, and some that are empty again.
    filled: Vec<u16>,
    /// Counts the pages asked for.
    insertions: u64,
}

impl Identities {
    const EMPTY: (u32, u64) = (u32::MAX, 0);

    fn new() -> Self {
        Identities {
            entries: vec![Self::EMPTY; IDENTITY_ENTRIES].into_boxed_slice(),
            filled: Vec::new(),
            insertions: 0,
        }
    }

    /// The number of the page at `page` and the index of its slot.
    fn position(page: u32) -> (u32, usize) {
        let number = page >> A32_PAGE_SHIFT;
        (number, number as usize % IDENTITY_ENTRIES)
    }

    fn get(&self, page: u32) -> Option<u64> {
        let (number, index) = Self::position(page);
        let (known, key) = self.entries[index];
        (known == number).then_some(key)
    }

    fn insert(&mut self, page: u32, identity: u64) {
        let (number, index) = Self::position(page);
        let previous = std::mem::replace(&mut self.entries[index], (number, identity));
        if previous == Self::EMPTY {
            self.filled.push(index as u16);
        }
        if self.filled.len() > 2 * IDENTITY_ENTRIES {
            self.filled.sort_unstable();
            self.filled.dedup();
        }
        self.insertions += 1;
    }

    fn flush(&mut self) {
        for index in self.filled.drain(..) {
            self.entries[usize::from(index)] = Self::EMPTY;
        }
    }

    fn flush_page(&mut self, page: u32) {
        let (number, index) = Self::position(page);
        if self.entries[index].0 == number {
            self.entries[index] = Self::EMPTY;
        }
    }

    fn flush_section(&mut self, address: u32) {
        for &index in &self.filled {
            let entry = &mut self.entries[usize::from(index)];
            if is_same_section(entry.0 << A32_PAGE_SHIFT, address) {
                *entry = Self::EMPTY;
            }
        }
    }

    /// Copies the entries of `source` at the addresses that `is_shared`
    /// accepts to the empty table.
    fn inherit(&mut self, source: &Self, is_shared: impl Fn(u32) -> bool) {
        for &index in &source.filled {
            let entry = source.entries[usize::from(index)];
            if entry != Self::EMPTY && is_shared(entry.0 << A32_PAGE_SHIFT) {
                self.entries[usize::from(index)] = entry;
                self.filled.push(index);
            }
        }
        self.insertions += 1;
    }
}

/// How often the entries of all views have been dropped, by kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Flushes {
    reads: u64,
    writes: u64,
    jumps: u64,
    /// All of these, and the identities of the code pages.
    translations: u64,
}

/// TLB maintenance operations that are remembered. A view that missed more of
/// them drops all of its entries.
const MAINTENANCE_LIMIT: usize = 64;

/// The last TLB maintenance operations.
struct Maintenance {
    operations: [EndedTranslations; MAINTENANCE_LIMIT],
    count: u64,
}

impl Default for Maintenance {
    fn default() -> Self {
        Maintenance {
            operations: [EndedTranslations::None; MAINTENANCE_LIMIT],
            count: 0,
        }
    }
}

impl Maintenance {
    fn add(&mut self, operation: EndedTranslations) {
        self.operations[self.count as usize % MAINTENANCE_LIMIT] = operation;
        self.count += 1;
    }

    /// The operations after the first `followed`, or `None` if they are not
    /// all remembered.
    fn since(&self, followed: u64) -> Option<impl Iterator<Item = EndedTranslations> + '_> {
        let is_remembered = self.count - followed <= MAINTENANCE_LIMIT as u64;
        is_remembered.then(|| {
            (followed..self.count)
                .map(|number| self.operations[number as usize % MAINTENANCE_LIMIT])
        })
    }
}

/// What is known about the translations in a section.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SectionScope {
    /// Whether one can cover more than its page.
    has_large_translations: bool,
    /// Whether one can belong to an address space.
    is_private: bool,
    /// The domains of the global ones, one bit each.
    domains: u16,
}

impl SectionScope {
    fn add(&mut self, translation: TranslationScope) {
        self.has_large_translations |= !translation.is_page;
        match translation.global_domain {
            Some(domain) => self.domains |= 1 << (domain % 16),
            None => self.is_private = true,
        }
    }

    /// Whether all translations hold in every address space in which only
    /// the domains `changed` have another access. A section of which nothing
    /// was noted makes no such promise.
    fn is_global(self, changed: u16) -> bool {
        !self.is_private && self.domains != 0 && self.domains & changed == 0
    }
}

/// The domains whose fields differ between two values of the DACR.
fn changed_domains(first: u32, second: u32) -> u16 {
    let differs = |domain: &u16| (first ^ second) >> (2 * domain) & 3 != 0;
    (0..16).filter(differs).map(|domain| 1 << domain).sum()
}

/// The translations for LDRT, STRT and their relatives, which have the
/// permissions of User mode in every mode.
struct UserTables {
    reads: Translations,
    writes: Translations,
}

/// The tables for one configuration in one state of the address translation.
pub(super) struct View {
    /// The number of the configuration.
    context: usize,
    translation: TranslationState,
    pub(super) reads: Translations,
    pub(super) writes: Translations,
    /// Few guests make such accesses in a privileged mode, so the tables exist
    /// from the first one on.
    user: Option<Box<UserTables>>,
    pub(super) jumps: Jumps,
    identities: Identities,
    /// The flushes that the tables have followed.
    followed: Flushes,
    /// The number of TLB maintenance operations that they have followed.
    maintained: u64,
    /// The page of the last of these operations by address, and
    /// [`View::insertions`] at that time.
    last_page: Option<(u32, u64)>,
    /// What is known about the translations behind the entries, by the number
    /// of the section.
    sections: [SectionScope; SECTIONS],
    last_use: u64,
    /// The [generation](Views::generation) in which native code has a link to
    /// this view, or zero.
    linked: u64,
}

impl View {
    fn new(context: usize, translation: TranslationState) -> Self {
        View {
            context,
            translation,
            reads: Translations::new(),
            writes: Translations::new(),
            user: None,
            jumps: Jumps::new(),
            identities: Identities::new(),
            followed: Flushes::default(),
            maintained: 0,
            last_page: None,
            sections: [SectionScope::default(); SECTIONS],
            last_use: 0,
            linked: 0,
        }
    }

    pub(super) fn translation(&self) -> TranslationState {
        self.translation
    }

    /// The translations for accesses with `usage`, if there can be any.
    pub(super) fn table(&self, usage: DataUse) -> Option<&Translations> {
        match (usage.as_user, usage.is_store) {
            (false, false) => Some(&self.reads),
            (false, true) => Some(&self.writes),
            (true, false) => self.user.as_ref().map(|user| &user.reads),
            (true, true) => self.user.as_ref().map(|user| &user.writes),
        }
    }

    fn table_mut(&mut self, usage: DataUse) -> &mut Translations {
        match (usage.as_user, usage.is_store) {
            (false, false) => &mut self.reads,
            (false, true) => &mut self.writes,
            (true, false) => &mut self.user_tables().reads,
            (true, true) => &mut self.user_tables().writes,
        }
    }

    fn user_tables(&mut self) -> &mut UserTables {
        let watched = self.writes.watched;
        self.user
            .get_or_insert_with(|| Self::new_user_tables(watched))
    }

    /// Like the tables of a view, these are built on the stack.
    #[cold]
    #[inline(never)]
    fn new_user_tables(watched: Option<WatchedPage>) -> Box<UserTables> {
        let mut writes = Translations::new();
        writes.watch(watched);
        Box::new(UserTables {
            reads: Translations::new(),
            writes,
        })
    }

    /// All tables for stores, or all for loads.
    fn tables(&mut self, is_store: bool) -> impl Iterator<Item = &mut Translations> {
        let user = self.user.as_deref_mut();
        let (table, user) = if is_store {
            (&mut self.writes, user.map(|user| &mut user.writes))
        } else {
            (&mut self.reads, user.map(|user| &mut user.reads))
        };
        std::iter::once(table).chain(user)
    }

    fn flush_data(&mut self) {
        self.tables(false).for_each(Translations::flush);
        self.tables(true).for_each(Translations::flush);
    }

    /// Has no table for stores translate `watched`, and allows them to
    /// translate any page that was watched before.
    pub(super) fn watch(&mut self, watched: Option<WatchedPage>) {
        self.tables(true).for_each(|table| table.watch(watched));
    }

    /// Drops the entries that the flushes and the TLB maintenance since the
    /// last use have ended.
    fn follow(&mut self, flushes: Flushes, maintenance: &Maintenance) {
        if self.followed != flushes {
            if self.followed.reads != flushes.reads {
                self.tables(false).for_each(Translations::flush);
            }
            if self.followed.writes != flushes.writes {
                self.tables(true).for_each(Translations::flush);
            }
            if self.followed.jumps != flushes.jumps {
                self.jumps.flush();
            }
            if self.followed.translations != flushes.translations {
                self.flush();
            }
            self.followed = flushes;
        }
        if self.maintained != maintenance.count {
            match maintenance.since(self.maintained) {
                Some(operations) => operations.for_each(|operation| self.end(operation)),
                None => self.flush(),
            }
            self.maintained = maintenance.count;
        }
    }

    /// Drops the entries that a TLB maintenance operation ends.
    fn end(&mut self, operation: EndedTranslations) {
        match operation {
            EndedTranslations::None => {}
            EndedTranslations::Address(address) if self.has_plain_sections() => {
                self.end_page(page_of(address));
            }
            EndedTranslations::Space(asid)
                if self.has_plain_sections() && self.translation.context_id as u8 != asid => {}
            _ => self.flush(),
        }
    }

    /// Whether TLB maintenance names the addresses of the guest, and the ASID
    /// in CONTEXTIDR. The FCSE modifies the addresses, and with long
    /// descriptors the ASID is elsewhere and an entry covers up to 1 GiB.
    fn has_plain_sections(&self) -> bool {
        self.translation.fcse == 0 && !self.translation.has_long_descriptors()
    }

    /// Drops the entries that can come from the translation of the page at
    /// `page`.
    fn end_page(&mut self, page: u32) {
        // A kernel ends the instruction and the data translation of a page
        // with two instructions.
        let insertions = self.insertions();
        if self.last_page == Some((page, insertions)) {
            return;
        }
        self.last_page = Some((page, insertions));
        let section = &mut self.sections[section_of(page)];
        if section.has_large_translations {
            *section = SectionScope::default();
            for is_store in [false, true] {
                self.tables(is_store)
                    .for_each(|table| table.flush_section(page));
            }
            self.jumps.flush_section(page);
            self.identities.flush_section(page);
        } else {
            for is_store in [false, true] {
                self.tables(is_store)
                    .for_each(|table| table.flush_page(page));
            }
            self.jumps.flush_page(page);
            self.identities.flush_page(page);
        }
    }

    /// How many entries were added to the tables.
    fn insertions(&self) -> u64 {
        let user = self
            .user
            .as_ref()
            .map_or(0, |user| user.reads.fills + user.writes.fills);
        let data = self.reads.fills + self.writes.fills + user;
        data + self.jumps.insertions() + self.identities.insertions
    }

    fn flush(&mut self) {
        self.flush_data();
        self.jumps.flush();
        self.identities.flush();
        self.sections = [SectionScope::default(); SECTIONS];
    }

    /// Makes the view one for another pair.
    fn replace(&mut self, context: usize, translation: TranslationState) {
        self.flush();
        self.context = context;
        self.translation = translation;
    }

    /// The identity of the code page at `page`, combined with
    /// [`RegionEnv::loads_code`] by [`code_key`].
    pub(super) fn code<E: RegionEnv>(&mut self, page: u32, env: &mut E) -> Option<u64> {
        if let Some(key) = self.identities.get(page) {
            return Some(key);
        }
        let identity = env.code_identity(page)?;
        self.note_translation(page, env);
        let key = code_key(identity, env.loads_code(page));
        self.identities.insert(page, key);
        Some(key)
    }

    /// Records how much the translation covers from which `env` has just
    /// given an identity or a host address for the page at `page`. Each new
    /// entry needs this.
    pub(super) fn note_translation<E: RegionEnv>(&mut self, page: u32, env: &E) {
        self.sections[section_of(page)].add(env.last_translation());
    }

    /// Takes over the entries of `source` that a TLB can use for this view as
    /// well: those of global mappings whose domains have the same access. The
    /// tables with the permissions of User mode stay empty.
    /// `source` has the same context and has followed all flushes.
    fn inherit(&mut self, source: &View) {
        debug_assert_eq!(self.context, source.context);
        self.flush();
        self.followed = source.followed;
        self.maintained = source.maintained;
        if !self.translation.shares_global_mappings(&source.translation) {
            return;
        }
        let changed = changed_domains(self.translation.dacr, source.translation.dacr);
        let is_shared = source.sections.map(|section| section.is_global(changed));
        for (section, known) in self.sections.iter_mut().zip(&source.sections) {
            if known.is_global(changed) {
                *section = *known;
            }
        }
        let is_shared = |address: u32| is_shared[section_of(address)];
        self.reads.inherit(&source.reads, is_shared);
        self.writes.inherit(&source.writes, is_shared);
        self.jumps.inherit(&source.jumps, is_shared);
        self.identities.inherit(&source.identities, is_shared);
    }
}

/// log2 of the entries of [`Views::hints`].
const HINT_BITS: u32 = 5;

/// The entry of [`Views::hints`] for a pair.
fn hint_of(context: usize, translation: &TranslationState) -> usize {
    let tables = translation.ttbr[0] as u32 ^ translation.context_id.rotate_left(7);
    let state = context as u32 ^ translation.dacr.rotate_left(16);
    ((tables ^ state).wrapping_mul(0x9e37_79b1) >> (u32::BITS - HINT_BITS)) as usize
}

/// The views of one CPU.
pub(super) struct Views {
    views: Vec<View>,
    current: usize,
    /// The index of the last view of each group of pairs. A kernel changes
    /// between a few of them for each system call.
    hints: [u8; 1 << HINT_BITS],
    flushes: Flushes,
    maintenance: Maintenance,
    uses: u64,
    /// Changes whenever native code must not go from one view to another by a
    /// [link](super::links) that it has: a view has to follow a flush, stands
    /// for another state or has new tables. It is never zero.
    generation: u64,
}

impl Default for Views {
    fn default() -> Self {
        Views {
            views: Vec::new(),
            current: 0,
            hints: [0; _],
            flushes: Flushes::default(),
            maintenance: Maintenance::default(),
            uses: 0,
            generation: 1,
        }
    }
}

impl Views {
    pub(super) fn generation(&self) -> u64 {
        self.generation
    }

    /// Has the current view follow the TLB maintenance at once, because native
    /// code gets a link to it.
    pub(super) fn note_link(&mut self) {
        self.views[self.current].linked = self.generation;
    }

    pub(super) fn current_index(&self) -> usize {
        self.current
    }

    /// Makes the view with this index the current one. Native code has gone
    /// there by a link of the current generation, unless its last change was
    /// none.
    pub(super) fn select_linked(&mut self, index: usize) {
        self.uses += 1;
        let is_current = std::mem::replace(&mut self.current, index) == index;
        let view = &mut self.views[index];
        debug_assert!(is_current || view.linked == self.generation);
        debug_assert_eq!(view.followed, self.flushes);
        debug_assert_eq!(view.maintained, self.maintenance.count);
        view.last_use = self.uses;
    }

    /// The current translations for accesses with `usage`.
    pub(super) fn table_mut(&mut self, usage: DataUse) -> &mut Translations {
        let view = &mut self.views[self.current];
        if usage.as_user && view.user.is_none() {
            // A link to the view has no address of these tables.
            self.generation += 1;
        }
        view.table_mut(usage)
    }

    /// Makes the view of `context` and `translation` the current one.
    pub(super) fn select(&mut self, context: usize, translation: TranslationState) {
        self.uses += 1;
        let is_wanted = |view: &View| view.context == context && view.translation == translation;
        if self.views.get(self.current).is_some_and(is_wanted) {
            // Every flush has reached the current view.
            self.views[self.current].last_use = self.uses;
            return;
        }
        let hint = hint_of(context, &translation);
        let hinted = usize::from(self.hints[hint]);
        self.current = if self.views.get(hinted).is_some_and(is_wanted) {
            hinted
        } else {
            let known = self.views.iter().position(is_wanted);
            known.unwrap_or_else(|| self.claim(context, translation))
        };
        self.hints[hint] = self.current as u8;
        let view = &mut self.views[self.current];
        view.last_use = self.uses;
        view.follow(self.flushes, &self.maintenance);
    }

    /// Makes a new view with what it can use of the last one of the context,
    /// and returns its index.
    ///
    /// The tables of a new view are built on the stack. Inlined, they would
    /// have every caller of [`select`](Self::select) touch 160 KiB of it, which
    /// is the size of the jump cache.
    #[cold]
    #[inline(never)]
    fn claim(&mut self, context: usize, translation: TranslationState) -> usize {
        let source = (0..self.views.len())
            .filter(|&index| self.views[index].context == context)
            .max_by_key(|&index| self.views[index].last_use);
        let index = self.make_room(context, translation);
        let source = source.filter(|&source| source != index);
        if let Some(source) = source
            && let Ok([view, source]) = self.views.get_disjoint_mut([index, source])
        {
            source.follow(self.flushes, &self.maintenance);
            view.inherit(source);
        }
        index
    }

    /// Finds the index for a new view, which is empty.
    fn make_room(&mut self, context: usize, translation: TranslationState) -> usize {
        if self.views.len() < VIEW_LIMIT {
            self.views.push(View::new(context, translation));
            return self.views.len() - 1;
        }
        let oldest = (0..self.views.len())
            .min_by_key(|&index| self.views[index].last_use)
            .unwrap_or(0);
        self.views[oldest].replace(context, translation);
        self.generation += 1;
        oldest
    }

    /// The view that native code uses.
    pub(super) fn current(&self) -> &View {
        &self.views[self.current]
    }

    pub(super) fn current_mut(&mut self) -> &mut View {
        &mut self.views[self.current]
    }

    /// Drops all views, whose contexts do not exist any more.
    pub(super) fn clear(&mut self) {
        self.views.clear();
        self.current = 0;
        self.generation += 1;
    }

    /// Drops the jump target `target` of all views of `context`.
    pub(super) fn remove_jump(&mut self, context: usize, target: u64) {
        for view in &mut self.views {
            if view.context == context {
                view.jumps.remove(target);
            }
        }
    }

    pub(super) fn flush_jumps(&mut self) {
        self.flushes.jumps += 1;
        self.follow_flushes();
    }

    pub(super) fn flush_writes(&mut self) {
        self.flushes.writes += 1;
        self.follow_flushes();
    }

    pub(super) fn flush_data(&mut self) {
        self.flushes.reads += 1;
        self.flush_writes();
    }

    /// Drops all that depends on the translation tables of the guest.
    pub(super) fn flush_translations(&mut self) {
        self.flushes.translations += 1;
        self.follow_flushes();
    }

    /// Drops what TLB maintenance has ended.
    pub(super) fn maintain(&mut self, ended: EndedTranslations) {
        match ended {
            EndedTranslations::None => {}
            EndedTranslations::All => self.flush_translations(),
            EndedTranslations::Address(_) | EndedTranslations::Space(_) => {
                self.maintenance.add(ended);
                for (index, view) in self.views.iter_mut().enumerate() {
                    if index == self.current || view.linked == self.generation {
                        view.follow(self.flushes, &self.maintenance);
                    }
                }
            }
        }
    }

    /// Has the current view follow a flush. The others do that when they are
    /// selected, so native code must not go there by itself.
    fn follow_flushes(&mut self) {
        self.generation += 1;
        if let Some(view) = self.views.get_mut(self.current) {
            view.follow(self.flushes, &self.maintenance);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::abi::aarch32::region::A32_TLB_ENTRIES;

    const PAGE: u32 = 0x5000;

    fn key(context_id: u32) -> TranslationState {
        TranslationState {
            context_id,
            ..TranslationState::default()
        }
    }

    fn host(number: u64) -> *mut u8 {
        std::ptr::without_provenance_mut(number as usize * 0x1_0000)
    }

    /// Whether the current view has a load, a store and a jump at [`PAGE`].
    fn contents(views: &Views) -> [bool; 3] {
        let view = views.current();
        [
            view.reads.covers(PAGE),
            view.writes.covers(PAGE),
            view.jumps.code(PAGE.into()).is_some(),
        ]
    }

    fn fill(views: &mut Views) {
        let view = views.current_mut();
        view.reads.fill(PAGE, host(1));
        view.writes.fill(PAGE, host(1));
        view.jumps.insert(PAGE.into(), 7, std::iter::empty());
        view.identities.insert(PAGE, 9);
    }

    #[test]
    fn a_state_that_returns_has_its_entries_again() {
        let mut views = Views::default();
        views.select(0, key(1));
        fill(&mut views);
        for (context, translation) in [(0, key(2)), (1, key(1))] {
            views.select(context, translation);
            assert_eq!(contents(&views), [false; 3], "{context} {translation:?}");
        }
        views.select(0, key(1));
        assert_eq!(contents(&views), [true; 3]);
    }

    #[test]
    fn a_flush_reaches_every_view() {
        type Flush = fn(&mut Views);
        let cases: [(Flush, [bool; 3]); 4] = [
            (Views::flush_writes, [true, false, true]),
            (Views::flush_data, [false, false, true]),
            (Views::flush_jumps, [true, true, false]),
            (Views::flush_translations, [false; 3]),
        ];
        for (flush, kept) in cases {
            let mut views = Views::default();
            for translation in [key(1), key(2)] {
                views.select(0, translation);
                fill(&mut views);
            }
            flush(&mut views);
            assert_eq!(contents(&views), kept, "the current view");
            let identity = views.current().identities.get(PAGE);
            assert_eq!(identity.is_some(), kept != [false; 3]);
            fill(&mut views);
            views.select(0, key(1));
            assert_eq!(contents(&views), kept, "the other view");
            views.select(0, key(2));
            assert_eq!(contents(&views), [true; 3], "filled after the flush");
        }
    }

    /// The entries at `page`: a load, a store, a jump and an identity.
    fn known(views: &mut Views, page: u32) -> [bool; 4] {
        let view = views.current_mut();
        [
            view.reads.covers(page),
            view.writes.covers(page),
            view.jumps.code(page.into()).is_some(),
            view.identities.get(page).is_some(),
        ]
    }

    fn fill_page(views: &mut Views, page: u32) {
        let view = views.current_mut();
        view.reads.fill(page, host(1));
        view.writes.fill(page, host(1));
        view.jumps.insert(page.into(), 7, std::iter::once(page));
        view.identities.insert(page, 9);
    }

    #[test]
    fn maintenance_by_address_ends_one_page_or_one_section() {
        // The pages do not share slots of the tables.
        let [page, neighbor, far] = [0x0120_1000, 0x0120_3100, 0x0220_5200];
        for is_large in [false, true] {
            let mut views = Views::default();
            for translation in [key(1), key(2)] {
                views.select(0, translation);
                for address in [page, neighbor, far] {
                    fill_page(&mut views, address);
                }
                let view = views.current_mut();
                view.sections[section_of(page)].has_large_translations = is_large;
            }
            let ended = EndedTranslations::Address(page | 0x42);
            views.maintain(ended);
            // The same page again, as the instruction side does it.
            views.maintain(ended);
            for translation in [key(2), key(1)] {
                views.select(0, translation);
                let label = format!("large: {is_large}, {translation:?}");
                assert_eq!(known(&mut views, page), [false; 4], "{label}");
                assert_eq!(known(&mut views, neighbor), [!is_large; 4], "{label}");
                assert_eq!(known(&mut views, far), [true; 4], "{label}");
            }
            // What was filled after it stays.
            fill_page(&mut views, page);
            views.select(0, key(2));
            views.select(0, key(1));
            assert_eq!(known(&mut views, page), [true; 4]);
            // Another operation on the page ends that as well.
            views.maintain(ended);
            assert_eq!(known(&mut views, page), [false; 4]);
        }
    }

    /// The table can lose a page that native code still has as a recent one.
    #[test]
    fn a_recent_page_ends_with_translations_that_are_not_in_the_table_any_more() {
        const SAME_SLOT: u32 = PAGE + ((A32_TLB_ENTRIES as u32) << A32_PAGE_SHIFT);
        const NEIGHBOR: u32 = PAGE + 0x1000;
        const RECENT: usize = 2;
        let filled = || {
            let mut views = Views::default();
            views.select(0, key(1));
            let view = views.current_mut();
            for translations in [&mut view.reads, &mut view.writes] {
                translations.fill(PAGE, host(1));
                let recent = &mut translations.table.recent;
                recent.set(RECENT, PAGE, host(1) as u64);
                translations.fill(SAME_SLOT, host(2));
                assert!(!translations.covers(PAGE));
            }
            views
        };
        let maintain = |ended| move |views: &mut Views| views.maintain(ended);
        let watch = |address: u32, number: u64| {
            let watched = WatchedPage {
                address,
                host: Some(host(number) as u64),
            };
            move |views: &mut Views| views.current_mut().watch(Some(watched))
        };
        let maintain_section = |views: &mut Views| {
            let section = &mut views.current_mut().sections[section_of(NEIGHBOR)];
            section.has_large_translations = true;
            views.maintain(EndedTranslations::Address(NEIGHBOR));
        };
        type Change<'a> = &'a dyn Fn(&mut Views);
        let [page, neighbor] = [PAGE, NEIGHBOR].map(EndedTranslations::Address);
        let cases: [(&str, Change, [bool; 2]); 11] = [
            ("stores", &Views::flush_writes, [true, false]),
            ("data", &Views::flush_data, [false; 2]),
            ("jumps", &Views::flush_jumps, [true; 2]),
            ("translations", &Views::flush_translations, [false; 2]),
            ("page", &maintain(page), [false; 2]),
            ("other page", &maintain(neighbor), [true; 2]),
            ("section", &maintain_section, [false; 2]),
            ("all", &maintain(EndedTranslations::All), [false; 2]),
            ("monitor", &watch(PAGE, 7), [true, false]),
            ("alias", &watch(NEIGHBOR, 1), [true, false]),
            ("elsewhere", &watch(NEIGHBOR, 7), [true; 2]),
        ];
        for (label, change, kept) in cases {
            let mut views = filled();
            change(&mut views);
            // A view that is not in use follows the changes when it becomes the current one.
            views.select(0, key(2));
            views.select(0, key(1));
            let view = views.current();
            let recent = [&view.reads, &view.writes].map(|translations| {
                let page = translations.table.recent.page(RECENT);
                assert!(page.is_none_or(|page| page == PAGE));
                page.is_some()
            });
            assert_eq!(recent, kept, "{label}");
        }
    }

    /// Native code goes from one view to another without a call, so a view
    /// behind a link has followed everything, or the link has ended.
    #[test]
    fn a_link_leads_to_a_view_that_is_up_to_date() {
        type Change = fn(&mut Views);
        let linked = || {
            let mut views = Views::default();
            let indices = [key(1), key(2), key(3)].map(|translation| {
                views.select(0, translation);
                fill(&mut views);
                if translation != key(3) {
                    views.note_link();
                }
                views.current_index()
            });
            (views, indices)
        };
        let ending: [(&str, Change); 7] = [
            ("stores", Views::flush_writes),
            ("data", Views::flush_data),
            ("jumps", Views::flush_jumps),
            ("translations", Views::flush_translations),
            ("maintenance", |views| {
                views.maintain(EndedTranslations::All)
            }),
            ("user tables", |views| {
                let usage = DataUse {
                    is_store: false,
                    as_user: true,
                };
                views.table_mut(usage);
            }),
            ("a view for another state", |views| {
                for number in 0..VIEW_LIMIT as u32 {
                    views.select(0, key(100 + number));
                }
            }),
        ];
        for (name, change) in ending {
            let (mut views, _) = linked();
            let generation = views.generation();
            change(&mut views);
            assert_ne!(views.generation(), generation, "{name}");
        }

        for ended in [PAGE, PAGE + 0x1000] {
            let (mut views, [first, second, third]) = linked();
            let generation = views.generation();
            views.maintain(EndedTranslations::Address(ended));
            views.maintain(EndedTranslations::Space(4));
            assert_eq!(views.generation(), generation);
            for index in [first, second, first] {
                views.select_linked(index);
                assert_eq!(views.current_index(), index);
                assert_eq!(contents(&views), [ended != PAGE; 3], "{ended:#x}");
            }
            // The view without a link follows when it is selected.
            views.select(0, key(3));
            assert_eq!(views.current_index(), third);
            assert_eq!(contents(&views), [ended != PAGE; 3], "{ended:#x}");
        }
    }

    #[test]
    fn a_new_view_has_the_global_entries_of_the_last_one_with_its_context() {
        const DACR: u32 = 0b01_01_01;
        let first = TranslationState {
            ttbr: [0x4000, 0],
            dacr: DACR,
            ..key(0x101)
        };
        let pages: [(u32, Option<u8>); 3] = [
            (0x0120_1000, Some(0)),
            (0x0220_3000, None),
            (0x0320_5000, Some(2)),
        ];
        let other_space = TranslationState {
            ttbr: [0x8000, 0],
            context_id: 0x202,
            ..first
        };
        let cases = [
            ("another address space", 0, other_space, [true, false, true]),
            (
                "another access to domain 2",
                0,
                TranslationState {
                    dacr: DACR | 0b11 << 4,
                    ..other_space
                },
                [true, false, false],
            ),
            (
                "another access to domain 1, which has no entries",
                0,
                TranslationState {
                    dacr: DACR & !(3 << 2),
                    ..other_space
                },
                [true, false, true],
            ),
            ("another context", 1, other_space, [false; 3]),
            (
                "another SCTLR",
                0,
                TranslationState {
                    sctlr: 1,
                    ..other_space
                },
                [false; 3],
            ),
            (
                "another TTBCR",
                0,
                TranslationState {
                    ttbcr: 1,
                    ..other_space
                },
                [false; 3],
            ),
            (
                "the FCSE",
                0,
                TranslationState {
                    fcse: 0x0200_0000,
                    ..other_space
                },
                [false; 3],
            ),
        ];
        for (name, context, translation, expected) in cases {
            for is_flushed in [false, true] {
                let mut views = Views::default();
                views.select(0, first);
                for (page, global_domain) in pages {
                    fill_page(&mut views, page);
                    let scope = TranslationScope {
                        is_page: true,
                        global_domain,
                    };
                    views.current_mut().sections[section_of(page)].add(scope);
                }
                let [kernel, ..] = pages.map(|(page, _)| page);
                // A code page behind the first one.
                let next = kernel + 0x1000;
                let target = u64::from(kernel + 0xf00);
                let jumps = &mut views.current_mut().jumps;
                jumps.insert(target, 5, [kernel, next].into_iter());
                if is_flushed {
                    // The first view has not followed this.
                    views.select(1, key(3));
                    views.flush_translations();
                }
                views.select(context, translation);
                let label = format!("{name}, flushed: {is_flushed}");
                let is_kept = |index: usize| expected[index] && !is_flushed;
                for (index, (page, _)) in pages.into_iter().enumerate() {
                    assert_eq!(known(&mut views, page), [is_kept(index); 4], "{label}");
                }
                let spread = views.current().jumps.code(target);
                assert_eq!(spread.is_some(), is_kept(0), "{label}");

                // The copies end like other entries.
                views.maintain(EndedTranslations::Address(next));
                assert_eq!(known(&mut views, kernel), [is_kept(0); 4], "{label}");
                assert_eq!(views.current().jumps.code(target), None);
                views.maintain(EndedTranslations::Address(kernel));
                assert_eq!(known(&mut views, kernel), [false; 4], "{label}");
                views.flush_translations();
                assert_eq!(known(&mut views, pages[2].0), [false; 4], "{label}");
                views.select(0, first);
                assert_eq!(known(&mut views, kernel), [false; 4], "{label}");
            }
        }
    }

    #[test]
    fn a_view_takes_over_nothing_from_a_section_with_private_translations() {
        let mut views = Views::default();
        views.select(0, key(1));
        let [first, second] = [0x0120_1000, 0x0120_3000];
        for (page, global_domain) in [(first, Some(0)), (second, None)] {
            fill_page(&mut views, page);
            views.current_mut().sections[section_of(page)].add(TranslationScope {
                is_page: true,
                global_domain,
            });
        }
        views.select(0, key(2));
        assert_eq!(known(&mut views, first), [false; 4]);
        assert_eq!(known(&mut views, second), [false; 4]);
    }

    #[test]
    fn maintenance_of_a_page_ends_jumps_to_code_that_goes_on_there() {
        let mut views = Views::default();
        views.select(0, key(1));
        let [start, other] = [0x0120_1f00, 0x0120_4400];
        let jumps = &mut views.current_mut().jumps;
        jumps.insert(start, 7, [0x0120_1000, 0x0120_2000].into_iter());
        jumps.insert(other, 8, std::iter::once(0x0120_4000));
        views.maintain(EndedTranslations::Address(0x0120_3000));
        assert!(views.current().jumps.code(start).is_some());
        views.maintain(EndedTranslations::Address(0x0120_2000));
        assert_eq!(views.current().jumps.code(start), None);
        assert!(views.current().jumps.code(other).is_some());
    }

    #[test]
    fn maintenance_by_asid_ends_the_views_of_one_address_space() {
        let mut views = Views::default();
        let [first, second] = [key(0x101), key(0x202)];
        let long_descriptors = TranslationState {
            ttbcr: 1 << 31,
            ..second
        };
        let relocated = TranslationState {
            fcse: 0x0200_0000,
            ..second
        };
        for translation in [first, second, long_descriptors, relocated] {
            views.select(0, translation);
            fill(&mut views);
        }
        views.maintain(EndedTranslations::Space(1));
        assert_eq!(contents(&views), [false; 3], "the FCSE");
        views.select(0, long_descriptors);
        assert_eq!(contents(&views), [false; 3], "long descriptors");
        views.select(0, first);
        assert_eq!(contents(&views), [false; 3], "the ASID");
        views.select(0, second);
        assert_eq!(contents(&views), [true; 3], "another ASID");
        views.maintain(EndedTranslations::All);
        assert_eq!(contents(&views), [false; 3]);
    }

    #[test]
    fn a_view_that_missed_much_maintenance_is_empty() {
        let mut views = Views::default();
        for missed in [MAINTENANCE_LIMIT, MAINTENANCE_LIMIT + 1] {
            views.select(0, key(1));
            fill(&mut views);
            views.select(0, key(2));
            for number in 0..missed as u32 {
                views.maintain(EndedTranslations::Address(0x0100_0000 + (number << 12)));
            }
            views.select(0, key(1));
            let is_followed = missed <= MAINTENANCE_LIMIT;
            assert_eq!(contents(&views), [is_followed; 3], "{missed} operations");
        }
    }

    #[test]
    fn a_removed_region_has_no_jumps_in_its_context() {
        let mut views = Views::default();
        for (context, translation) in [(0, key(1)), (0, key(2)), (1, key(1))] {
            views.select(context, translation);
            fill(&mut views);
        }
        views.remove_jump(0, PAGE.into());
        assert_eq!(contents(&views), [true; 3], "another context");
        for translation in [key(1), key(2)] {
            views.select(0, translation);
            assert_eq!(contents(&views), [true, true, false]);
        }
    }

    #[test]
    fn the_oldest_view_makes_room() {
        let mut views = Views::default();
        for number in 0..VIEW_LIMIT as u32 {
            views.select(0, key(number));
            fill(&mut views);
        }
        views.select(0, key(0));
        views.select(0, key(1000));
        assert_eq!(contents(&views), [false; 3], "the new view");
        assert_eq!(views.views.len(), VIEW_LIMIT);
        views.select(0, key(0));
        assert_eq!(contents(&views), [true; 3], "used recently");
        views.select(0, key(1));
        assert_eq!(contents(&views), [false; 3], "replaced");
    }
}
