//! Compiled regions and inline translations.

use super::config::Fingerprint;
use super::discover::{SITE_CAPACITY, Source};
use super::{PAGE_SIZE, RegionStats, StaleAddresses};
use rax_model_arm::decoder::DecodedInsn;
use rax_smir::abi::aarch32::region::{
    A32_JUMP_ENTRIES, A32_PAGE_SHIFT, A32_TLB_ENTRIES, A32JumpEntry, A32JumpTable, A32TlbEntry,
    A32TranslationTable,
};
use rax_smir::lower::cross::arm::aarch32::region::{RegionConfig, ServiceSite};
use rax_smir::runtime::executable_memory::ExecutableMemory;
use std::collections::{HashMap, HashSet};

/// Regions kept before everything is dropped.
const REGION_COUNT_LIMIT: usize = 8192;
/// Host code bytes kept before everything is dropped.
const CODE_SIZE_LIMIT: usize = 48 << 20;
/// CPU configurations with their own regions and translations.
const CONTEXT_LIMIT: usize = 8;
/// CPU states whose context is remembered. Several share one context.
const FINGERPRINT_LIMIT: usize = 32;
/// Addresses whose entries are counted.
const HEAT_LIMIT: usize = 1 << 16;
/// Further entries at an address where no region could start before it is
/// tried again.
const RETRY_AFTER: i32 = 512;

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

/// A direct-mapped table of inline translations with the slots in use.
pub(super) struct Translations {
    table: Box<A32TranslationTable>,
    filled: Vec<u16>,
    /// A page that the table does not translate.
    watched: Option<WatchedPage>,
}

impl Translations {
    pub(super) fn new() -> Self {
        Translations {
            table: Box::new(A32TranslationTable {
                entries: [A32TlbEntry::EMPTY; A32_TLB_ENTRIES],
            }),
            filled: Vec::new(),
            watched: None,
        }
    }

    pub(super) fn table(&self) -> *const A32TranslationTable {
        &*self.table
    }

    /// Whether the page that contains `address` has a translation.
    pub(super) fn covers(&self, address: u32) -> bool {
        let page = address >> A32_PAGE_SHIFT;
        self.table.entries[A32TranslationTable::index(page)].page == u64::from(page)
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
    }

    pub(super) fn flush(&mut self) {
        for index in self.filled.drain(..) {
            self.table.entries[usize::from(index)] = A32TlbEntry::EMPTY;
        }
    }
}

/// The jump cache with the slots in use.
pub(super) struct Jumps {
    table: Box<A32JumpTable>,
    filled: Vec<u16>,
}

impl Jumps {
    fn new() -> Self {
        Jumps {
            table: Box::new(A32JumpTable {
                entries: [A32JumpEntry::EMPTY; A32_JUMP_ENTRIES],
            }),
            filled: Vec::new(),
        }
    }

    pub(super) fn table(&self) -> *const A32JumpTable {
        &*self.table
    }

    pub(super) fn code(&self, target: u32) -> Option<u64> {
        let entry = self.table.entries[A32JumpTable::index(target)];
        (entry.target == u64::from(target)).then_some(entry.code)
    }

    fn insert(&mut self, target: u32, code: u64) {
        let index = A32JumpTable::index(target);
        let entry = &mut self.table.entries[index];
        if *entry == A32JumpEntry::EMPTY {
            self.filled.push(index as u16);
        }
        *entry = A32JumpEntry {
            target: u64::from(target),
            code,
        };
        if self.filled.len() > 2 * A32_JUMP_ENTRIES {
            self.filled.sort_unstable();
            self.filled.dedup();
        }
    }

    fn remove(&mut self, target: u32) {
        let entry = &mut self.table.entries[A32JumpTable::index(target)];
        if entry.target == u64::from(target) {
            // The slot stays in the list of used slots, which may hold it
            // twice after the next insertion.
            *entry = A32JumpEntry::EMPTY;
        }
    }

    fn flush(&mut self) {
        for index in self.filled.drain(..) {
            self.table.entries[usize::from(index)] = A32JumpEntry::EMPTY;
        }
    }
}

/// Regions and translations of one CPU configuration.
pub(super) struct Context {
    pub(super) config: RegionConfig,
    pub(super) reads: Translations,
    pub(super) writes: Translations,
    pub(super) jumps: Jumps,
    /// Blocks by guest address with the T bit, and code page identity.
    entries: HashMap<(u32, u64), Entry>,
    /// Entries seen at addresses without code.
    heat: HashMap<u32, i32>,
}

impl Context {
    fn new(config: RegionConfig) -> Self {
        Context {
            config,
            reads: Translations::new(),
            writes: Translations::new(),
            jumps: Jumps::new(),
            entries: HashMap::new(),
            heat: HashMap::new(),
        }
    }

    pub(super) fn contains(&self, target: u32, identity: u64) -> bool {
        self.entries.contains_key(&(target, identity))
    }

    /// Counts an entry at `target` and tells whether it has reached the
    /// threshold.
    pub(super) fn heat(&mut self, target: u32, threshold: u32) -> bool {
        if self.heat.len() >= HEAT_LIMIT {
            self.heat.clear();
        }
        let heat = self.heat.entry(target).or_insert(0);
        *heat += 1;
        *heat >= threshold as i32
    }

    /// Records that no region can start at `target` now.
    pub(super) fn cannot_compile(&mut self, target: u32) {
        self.heat.insert(target, -RETRY_AFTER);
    }
}

/// The code of one block.
#[derive(Clone, Copy, Debug)]
pub(super) struct Entry {
    region: usize,
    pub(super) code: u64,
    /// The budget that the block needs to start, in instructions.
    pub(super) budget: u32,
}

/// A service site with what the runtime needs to serve it.
pub(super) struct Site {
    pub(super) site: ServiceSite,
    /// The decoding, for the floating-point helper and callouts. A word that
    /// does not decode has none.
    pub(super) decoded: Option<DecodedInsn>,
}

/// A compiled region.
pub(super) struct RegionRecord {
    pub(super) context: usize,
    pub(super) code: ExecutableMemory,
    pub(super) code_size: usize,
    /// Address with the T bit, code offset and needed budget of each block.
    pub(super) blocks: Vec<(u32, usize, u32)>,
    pub(super) sites: Vec<Site>,
    pub(super) sources: Vec<Source>,
    /// The value of [`Cache::translation`] for which `sources` was checked.
    pub(super) validated: u64,
}

impl RegionRecord {
    /// The identity of the page the block at `target` starts in.
    fn identity(&self, target: u32) -> u64 {
        let page = target & !(PAGE_SIZE as u32 - 1);
        self.sources
            .iter()
            .find(|source| source.page == page)
            .map_or(u64::MAX, |source| source.identity)
    }
}

/// Code pages whose tracking has to change in the embedding.
#[derive(Default)]
pub(super) struct Tracking {
    pub(super) started: Vec<u64>,
    pub(super) stopped: Vec<u64>,
}

/// All regions of one CPU.
#[derive(Default)]
pub(super) struct Cache {
    pub(super) contexts: Vec<Context>,
    /// The contexts of CPU states seen before.
    fingerprints: Vec<(Fingerprint, usize)>,
    regions: Vec<Option<RegionRecord>>,
    free: Vec<usize>,
    /// Removed regions, one of which can be running.
    graveyard: Vec<RegionRecord>,
    /// Regions by the identity of each page they were compiled from.
    pages: HashMap<u64, Vec<usize>>,
    code_size: usize,
    /// Counts translation changes.
    pub(super) translation: u64,
    /// Exclusive loads, by address with the T bit, that always run in the
    /// interpreter when other CPUs share the memory.
    pub(super) unpairable: HashSet<u32>,
    pub(super) tracking: Tracking,
    pub(super) stats: RegionStats,
}

impl Cache {
    /// The context of a CPU with `fingerprint`. `config` computes its
    /// configuration.
    pub(super) fn context(
        &mut self,
        fingerprint: Fingerprint,
        config: impl FnOnce() -> RegionConfig,
    ) -> usize {
        let known = self
            .fingerprints
            .iter()
            .find(|(known, _)| *known == fingerprint);
        if let Some(&(_, context)) = known {
            return context;
        }
        let context = self.context_for(config());
        if self.fingerprints.len() >= FINGERPRINT_LIMIT {
            self.fingerprints.clear();
        }
        self.fingerprints.push((fingerprint, context));
        context
    }

    fn context_for(&mut self, config: RegionConfig) -> usize {
        if let Some(index) = self
            .contexts
            .iter()
            .position(|context| context.config == config)
        {
            return index;
        }
        if self.contexts.len() >= CONTEXT_LIMIT {
            self.clear();
        }
        self.contexts.push(Context::new(config));
        self.contexts.len() - 1
    }

    pub(super) fn len(&self) -> usize {
        self.regions.len() - self.free.len()
    }

    /// Frees the regions removed so far. No region may be running.
    pub(super) fn bury(&mut self) {
        self.graveyard.clear();
    }

    /// Drops everything. A running region stays mapped until [`bury`].
    ///
    /// [`bury`]: Self::bury
    pub(super) fn clear(&mut self) {
        self.remove_all();
        self.contexts.clear();
        self.fingerprints.clear();
        self.unpairable.clear();
    }

    /// Removes all regions and keeps the contexts.
    pub(super) fn remove_all(&mut self) {
        self.graveyard.extend(self.regions.drain(..).flatten());
        self.free.clear();
        for context in &mut self.contexts {
            context.entries.clear();
            context.jumps.flush();
        }
        self.code_size = 0;
        self.tracking.started.clear();
        self.tracking
            .stopped
            .extend(self.pages.drain().map(|(identity, _)| identity));
    }

    /// Forgets which host pages guest addresses refer to.
    pub(super) fn flush_data(&mut self) {
        for context in &mut self.contexts {
            context.reads.flush();
        }
        self.flush_writes();
    }

    fn flush_writes(&mut self) {
        for context in &mut self.contexts {
            context.writes.flush();
        }
    }

    /// Forgets the host addresses that native code must not use any more.
    pub(super) fn drop_stale(&mut self, addresses: StaleAddresses) {
        match addresses {
            StaleAddresses::None => {}
            StaleAddresses::Writes => self.flush_writes(),
            StaleAddresses::All => self.flush_data(),
            StaleAddresses::Translations => self.flush_translations(),
        }
    }

    /// Forgets all that depends on address translation. Regions are checked
    /// against the new translation when they are entered next.
    pub(super) fn flush_translations(&mut self) {
        self.flush_data();
        for context in &mut self.contexts {
            context.jumps.flush();
        }
        self.translation += 1;
    }

    /// The site with the number a running region passed to the runtime.
    pub(super) fn site(&self, number: u32) -> Option<&Site> {
        let region = self.regions.get(number as usize / SITE_CAPACITY)?;
        region.as_ref()?.sites.get(number as usize % SITE_CAPACITY)
    }

    /// Finds the block at `target` and enters it in the jump cache.
    /// `identity_of` gives the current identity of a code page.
    pub(super) fn lookup(
        &mut self,
        context: usize,
        target: u32,
        identity: u64,
        mut identity_of: impl FnMut(u32) -> Option<u64>,
    ) -> Option<Entry> {
        let entry = *self.contexts[context].entries.get(&(target, identity))?;
        let translation = self.translation;
        let record = self.regions[entry.region].as_mut()?;
        if record.validated != translation {
            let unchanged = record
                .sources
                .iter()
                .all(|source| identity_of(source.page) == Some(source.identity));
            if !unchanged {
                self.remove(entry.region);
                return None;
            }
            record.validated = translation;
        }
        self.contexts[context].jumps.insert(target, entry.code);
        Some(entry)
    }

    /// The slot the next region will use, whose number is part of its code.
    /// Returns `None` when the cache is full.
    pub(super) fn reserve(&mut self) -> Option<usize> {
        if self.len() >= REGION_COUNT_LIMIT || self.code_size >= CODE_SIZE_LIMIT {
            return None;
        }
        Some(self.free.pop().unwrap_or_else(|| {
            self.regions.push(None);
            self.regions.len() - 1
        }))
    }

    /// Returns a reserved slot unused.
    pub(super) fn release(&mut self, slot: usize) {
        self.free.push(slot);
    }

    pub(super) fn insert(&mut self, slot: usize, record: RegionRecord) {
        let base = record.code.as_ptr() as u64;
        let context = &mut self.contexts[record.context];
        for &(target, offset, budget) in &record.blocks {
            let key = (target, record.identity(target & !1));
            context.entries.insert(
                key,
                Entry {
                    region: slot,
                    code: base + offset as u64,
                    budget,
                },
            );
            context.heat.remove(&target);
        }
        for source in &record.sources {
            let regions = self.pages.entry(source.identity).or_default();
            if regions.is_empty() {
                self.tracking.started.push(source.identity);
            }
            if !regions.contains(&slot) {
                regions.push(slot);
            }
        }
        self.code_size += record.code_size;
        self.stats.compiled += 1;
        self.regions[slot] = Some(record);
    }

    fn remove(&mut self, slot: usize) {
        let Some(record) = self.regions[slot].take() else {
            return;
        };
        let context = &mut self.contexts[record.context];
        for &(target, _, _) in &record.blocks {
            let key = (target, record.identity(target & !1));
            if context
                .entries
                .get(&key)
                .is_some_and(|entry| entry.region == slot)
            {
                context.entries.remove(&key);
            }
            context.jumps.remove(target);
        }
        for source in &record.sources {
            if let Some(regions) = self.pages.get_mut(&source.identity) {
                regions.retain(|&region| region != slot);
                if regions.is_empty() {
                    self.pages.remove(&source.identity);
                    self.tracking.stopped.push(source.identity);
                }
            }
        }
        self.code_size -= record.code_size;
        self.stats.invalidated += 1;
        self.free.push(slot);
        self.graveyard.push(record);
    }

    /// Removes the regions whose code is in `start..start + length` and has
    /// changed, and tells whether there was one. `read` gives the current
    /// code page at a guest address.
    pub(super) fn invalidate(
        &mut self,
        start: u64,
        length: u64,
        mut read: impl FnMut(u32, &mut [u8; PAGE_SIZE]) -> Option<u64>,
    ) -> bool {
        let page_mask = PAGE_SIZE as u64 - 1;
        let end = start.saturating_add(length);
        let mut slots: Vec<usize> = Vec::new();
        let mut page = start & !page_mask;
        if end.saturating_sub(page) / PAGE_SIZE as u64 > self.pages.len() as u64 {
            for (&identity, regions) in &self.pages {
                if identity >= page && identity < end {
                    slots.extend(regions);
                }
            }
        } else {
            while page < end {
                slots.extend(self.pages.get(&page).into_iter().flatten());
                page += PAGE_SIZE as u64;
            }
        }
        slots.sort_unstable();
        slots.dedup();
        let mut removed = false;
        let mut bytes = Box::new([0; PAGE_SIZE]);
        for slot in slots {
            let Some(record) = &self.regions[slot] else {
                continue;
            };
            let changed = record.sources.iter().any(|source| {
                let from = source.identity + source.offset as u64;
                let to = from + source.bytes.len() as u64;
                to > start && from < end && !source.is_current(&mut bytes, &mut read)
            });
            if changed {
                self.remove(slot);
                removed = true;
            }
        }
        removed
    }

    /// Removes the regions with code at the guest address `address`.
    pub(super) fn remove_at(&mut self, address: u32) {
        let page = address & !(PAGE_SIZE as u32 - 1);
        let offset = (address - page) as usize;
        for slot in 0..self.regions.len() {
            let is_covered = self.regions[slot].as_ref().is_some_and(|record| {
                record.sources.iter().any(|source| {
                    let used = source.offset..source.offset + source.bytes.len();
                    source.page == page && used.contains(&offset)
                })
            });
            if is_covered {
                self.remove(slot);
            }
        }
    }

    /// Has the exclusive load at `load`, an address with the T bit, run in the
    /// interpreter from now on, and removes the regions that contain it.
    pub(super) fn forbid_pair(&mut self, load: u32) {
        self.unpairable.insert(load);
        self.remove_at(load & !1);
    }

    /// Removes the region in `slot` if its code has changed, and tells
    /// whether it is still there.
    pub(super) fn confirm(
        &mut self,
        slot: usize,
        mut read: impl FnMut(u32, &mut [u8; PAGE_SIZE]) -> Option<u64>,
    ) -> bool {
        let mut bytes = Box::new([0; PAGE_SIZE]);
        let is_current = self.regions[slot].as_ref().is_some_and(|record| {
            record
                .sources
                .iter()
                .all(|source| source.is_current(&mut bytes, &mut read))
        });
        if !is_current {
            self.remove(slot);
        }
        is_current
    }
}
