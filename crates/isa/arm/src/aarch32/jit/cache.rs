//! Compiled regions.

use super::config::{Admission, Fingerprint, TranslationState, region_config};
use super::discover::{SITE_CAPACITY, Source};
use super::links::{ClosedTable, LinkedState, Links};
use super::scattered::Scattered;
use super::views::{Translations, Views};
use super::{DataUse, PAGE_SIZE, RegionEnv, RegionStats, StaleAddresses};
use crate::aarch32::memory::tlb::EndedTranslations;
use rax_model_arm::decoder::DecodedInsn;
use rax_smir::abi::aarch32::links::{A32LinkTable, A32StateLink};
use rax_smir::abi::aarch32::region::{A32NativeState, A32TranslationTable, a32_jump_target};
use rax_smir::lower::cross::arm::aarch32::region::op::ItState;
use rax_smir::lower::cross::arm::aarch32::region::{RegionConfig, ServiceSite};
use rax_smir::runtime::executable_memory::ExecutableMemory;
use rax_smir::runtime::page_changes::ComparedPages;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hash, Hasher};

/// Regions kept before everything is dropped.
const REGION_COUNT_LIMIT: usize = 8192;
/// Host code bytes kept before everything is dropped.
const CODE_SIZE_LIMIT: usize = 48 << 20;
/// CPU configurations with their own regions.
const CONTEXT_LIMIT: usize = 8;
/// CPU states whose context is remembered. Several share one context.
const FINGERPRINT_LIMIT: usize = 32;
/// Addresses whose entries are counted.
const HEAT_LIMIT: usize = 1 << 16;
/// Further entries at an address where no region could start before it is
/// tried again.
const RETRY_AFTER: i32 = 512;

/// Hashes guest addresses and page identities, whose distribution an attacker
/// gains nothing from: the maps have limits.
#[derive(Default)]
struct AddressHasher(u64);

impl AddressHasher {
    fn add(&mut self, value: u64) {
        // 2^64 divided by the golden ratio, which is odd.
        const FACTOR: u64 = 0x9e37_79b9_7f4a_7c15;
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(FACTOR);
    }
}

impl Hasher for AddressHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.add(u64::from(byte));
        }
    }

    fn write_u32(&mut self, value: u32) {
        self.add(u64::from(value));
    }

    fn write_u64(&mut self, value: u64) {
        self.add(value);
    }

    fn finish(&self) -> u64 {
        // The map takes its slot from the low bits, and the product has its
        // best bits at the top.
        self.0.rotate_left(26)
    }
}

type AddressMap<K, V> = HashMap<K, V, BuildHasherDefault<AddressHasher>>;

/// Where a block starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Start {
    /// The address with the T bit in bit 0.
    pub(super) target: u32,
    /// CPSR.IT. An exception can return into an IT block, a branch that is not
    /// the last instruction of one leads into it, and a region can end there.
    pub(super) it: ItState,
}

impl Start {
    /// The block that native code reaches with the jump target `target`.
    pub(super) fn of_jump(target: u64) -> Self {
        Start {
            target: target as u32,
            it: ItState::of_status((target >> 32) as u32),
        }
    }

    /// What native code jumps to for this block.
    pub(super) fn jump_target(self) -> u64 {
        a32_jump_target(self.target, self.it.status())
    }
}

impl Hash for Start {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(u64::from(self.it.0) << 32 | u64::from(self.target));
    }
}

/// Regions of one CPU configuration.
pub(super) struct Context {
    pub(super) config: RegionConfig,
    admission: Admission,
    /// Blocks by their start and [`Source::key`] of the page.
    entries: AddressMap<(Start, u64), Entry>,
    /// Entries seen where no code starts.
    heat: AddressMap<Start, i32>,
}

impl Context {
    fn new(config: RegionConfig, admission: Admission) -> Self {
        Context {
            config,
            admission,
            entries: AddressMap::default(),
            heat: AddressMap::default(),
        }
    }

    pub(super) fn contains(&self, start: Start, key: u64) -> bool {
        self.entries.contains_key(&(start, key))
    }

    /// Counts an entry at `start` and tells whether it has reached the
    /// threshold.
    pub(super) fn heat(&mut self, start: Start, threshold: u32) -> bool {
        if self.heat.len() >= HEAT_LIMIT {
            self.heat.clear();
        }
        let heat = self.heat.entry(start).or_insert(0);
        *heat += 1;
        *heat >= threshold as i32
    }

    /// Records that no region can start at `start` now.
    pub(super) fn cannot_compile(&mut self, start: Start) {
        self.heat.insert(start, -RETRY_AFTER);
    }
}

/// The code of one block.
#[derive(Clone, Copy, Debug)]
pub(super) struct Entry {
    region: usize,
    pub(super) code: u64,
    /// The budget that the block needs to start, in instructions.
    pub(super) budget: u32,
    /// Whether the region has code on several pages. The identity of one page
    /// is enough to find another region.
    is_spread: bool,
}

/// A service site with what the runtime needs to serve it.
pub(super) struct Site {
    pub(super) site: ServiceSite,
    /// The decoding, from which the runtime executes the instruction. Thumb
    /// code has none on a core without Thumb.
    pub(super) decoded: Option<DecodedInsn>,
}

/// Where a region starts that is to be compiled.
#[derive(Clone, Copy)]
pub(super) struct Origin {
    pub(super) context: usize,
    pub(super) start: Start,
    /// The [key](Source::key) of the page with the start.
    pub(super) key: u64,
    /// The place among all regions in the order in which they are compiled. A region that
    /// is compiled again keeps it, because it has no block that an earlier one has.
    pub(super) order: u64,
}

/// A compiled region.
pub(super) struct RegionRecord {
    pub(super) context: usize,
    pub(super) start: Start,
    /// See [`Origin::order`].
    pub(super) order: u64,
    pub(super) code: ExecutableMemory,
    pub(super) code_size: usize,
    /// Start, code offset and needed budget of each block.
    pub(super) blocks: Vec<(Start, usize, u32)>,
    pub(super) sites: Vec<Site>,
    pub(super) sources: Vec<Source>,
    /// The accesses that look at the last page of their base register.
    pub(super) compared: ComparedPages,
}

impl RegionRecord {
    /// The key of the page in which the block at `start` starts.
    fn key(&self, start: Start) -> u64 {
        self.sources
            .iter()
            .find(|source| source.page == page_of(start.target))
            .map_or(u64::MAX, Source::key)
    }
}

/// The address of the page that contains `target`.
pub(super) fn page_of(target: u32) -> u32 {
    target & !(PAGE_SIZE as u32 - 1)
}

/// The state of the CPU for which code is looked up.
#[derive(Clone, Copy)]
struct Selection {
    fingerprint: Fingerprint,
    context: usize,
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
    /// The inline translations and jump targets.
    pub(super) views: Views,
    links: Links,
    pub(super) closed: ClosedTable,
    /// Exclusive loads, by address with the T bit, that always use the shared
    /// monitor when other CPUs share the memory.
    pub(super) unpairable: HashSet<u32>,
    pub(super) scattered: Scattered,
    /// The regions to compile again although their code is the same, in their order.
    pub(super) replaced: Vec<Origin>,
    pub(super) tracking: Tracking,
    pub(super) stats: RegionStats,
    selection: Option<Selection>,
    /// Compile the code for a host without optional instructions.
    #[cfg(test)]
    pub(super) baseline_host: bool,
}

impl Cache {
    /// Selects the configuration and the address space of the CPU for the
    /// lookups that follow, and returns the context of its regions.
    pub(super) fn select<E: RegionEnv>(&mut self, env: &mut E) -> usize {
        let cpu = env.cpu();
        let ended = std::mem::take(&mut cpu.ended_translations);
        let translation = TranslationState::of(cpu);
        self.views.maintain(ended);
        let fingerprint = Fingerprint::of(env);
        let context = match &self.selection {
            Some(known) if known.fingerprint == fingerprint => known.context,
            _ => {
                let context = self.context(fingerprint, env);
                self.selection = Some(Selection {
                    fingerprint,
                    context,
                });
                context
            }
        };
        self.views.select(context, translation);
        self.learn_link(fingerprint, context, translation, env);
        context
    }

    /// Selects the state with the `origin` that native code has gone to by a
    /// link. The CPU is in this state.
    pub(super) fn select_linked<E: RegionEnv>(&mut self, origin: u32, env: &mut E) {
        let LinkedState {
            fingerprint,
            context,
            view,
            translation,
        } = self
            .links
            .follow(origin)
            .expect("the links of an epoch lead to its states");
        debug_assert_eq!(env.cpu().ended_translations, EndedTranslations::None);
        debug_assert_eq!(translation, TranslationState::of(env.cpu()));
        debug_assert_eq!(fingerprint, Fingerprint::of(env));
        self.selection = Some(Selection {
            fingerprint,
            context,
        });
        self.views.select_linked(view);
    }

    /// Makes the selected state one that native code can leave by a link, and
    /// gives native code the link that leads here from the state selected before,
    /// if there can be one.
    fn learn_link<E: RegionEnv>(
        &mut self,
        fingerprint: Fingerprint,
        context: usize,
        translation: TranslationState,
        env: &mut E,
    ) {
        if !self.contexts[context].config.changes_state {
            self.links.forget_current();
            return;
        }
        let state = LinkedState {
            fingerprint,
            context,
            view: self.views.current_index(),
            translation,
        };
        let generation = self.views.generation();
        if self.links.is_current(&state, generation) {
            return;
        }
        let status = env.cpu().cpsr.to_u32();
        let key = self.links.select(state, generation, status);
        let (Some(key), Some(origin)) = (key, self.links.origin()) else {
            return;
        };
        self.views.note_link();
        let view = self.views.current();
        let writes = view.writes.table();
        self.links.install(A32StateLink {
            key,
            read_table: view.reads.table(),
            write_table: writes,
            jump_table: view.jumps.table(),
            exclusive_table: self.exclusive_table(writes, env.is_shared()),
            user_tables: self.user_tables(),
            origin,
            reserved: 0,
        });
    }

    /// The selected state as the origin of the links that native code follows.
    pub(super) fn link_origin<E: RegionEnv>(&mut self, env: &mut E) -> u32 {
        const WITHOUT_LINKS: u32 = 0;
        let is_current = self.links.generation() == self.views.generation();
        if let Some(origin) = self.links.origin().filter(|_| is_current) {
            return origin;
        }
        let Some(selection) = &self.selection else {
            return WITHOUT_LINKS;
        };
        let context = selection.context;
        if !self.contexts[context].config.changes_state {
            return WITHOUT_LINKS;
        }
        let fingerprint = selection.fingerprint;
        let translation = self.views.current().translation();
        self.learn_link(fingerprint, context, translation, env);
        self.links.origin().unwrap_or(WITHOUT_LINKS)
    }

    pub(super) fn links(&self) -> *const A32LinkTable {
        self.links.table()
    }

    /// The translations for exclusive accesses, where `writes` has those for
    /// stores. Native code makes no reservation in shared memory.
    pub(super) fn exclusive_table(
        &self,
        writes: *const A32TranslationTable,
        is_shared: bool,
    ) -> *const A32TranslationTable {
        if is_shared {
            self.closed.table()
        } else {
            writes
        }
    }

    /// The selected translations for loads and for stores with the permissions
    /// of User mode. A view that has had no such access gives none.
    pub(super) fn user_tables(&self) -> [*const A32TranslationTable; 2] {
        let view = self.views.current();
        [false, true].map(|is_store| {
            let usage = DataUse {
                is_store,
                as_user: true,
            };
            view.table(usage)
                .map_or(self.closed.table(), Translations::table)
        })
    }

    /// The context of a CPU with `fingerprint`, which is that of `env`.
    fn context<E: RegionEnv>(&mut self, fingerprint: Fingerprint, env: &mut E) -> usize {
        let known = self
            .fingerprints
            .iter()
            .find(|(known, _)| *known == fingerprint);
        if let Some(&(_, context)) = known {
            return context;
        }
        let config = RegionConfig {
            #[cfg(test)]
            baseline_host: self.baseline_host,
            ..region_config(env)
        };
        let context = self.context_for(config, Admission::of(env.cpu()));
        if self.fingerprints.len() >= FINGERPRINT_LIMIT {
            self.fingerprints.clear();
        }
        self.fingerprints.push((fingerprint, context));
        context
    }

    fn context_for(&mut self, config: RegionConfig, admission: Admission) -> usize {
        if let Some(index) = self
            .contexts
            .iter()
            .position(|context| context.config == config && context.admission == admission)
        {
            return index;
        }
        if self.contexts.len() >= CONTEXT_LIMIT {
            self.clear();
        }
        self.contexts.push(Context::new(config, admission));
        self.contexts.len() - 1
    }

    pub(super) fn len(&self) -> usize {
        self.regions.len() - self.free.len()
    }

    /// The jump targets of the blocks of each region, in the order of the regions.
    #[cfg(test)]
    pub(super) fn blocks(&self) -> Vec<Vec<u32>> {
        let mut regions: Vec<_> = self.regions.iter().flatten().collect();
        regions.sort_unstable_by_key(|region| region.order);
        let blocks = |region: &RegionRecord| {
            let starts = region.blocks.iter().map(|(start, _, _)| start.target);
            starts.collect()
        };
        regions.into_iter().map(blocks).collect()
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
        self.selection = None;
        self.contexts.clear();
        self.views.clear();
        self.fingerprints.clear();
        self.unpairable.clear();
        self.replaced.clear();
    }

    /// Removes all regions and keeps the contexts.
    pub(super) fn remove_all(&mut self) {
        self.graveyard.extend(self.regions.drain(..).flatten());
        self.free.clear();
        self.views.flush_jumps();
        for context in &mut self.contexts {
            context.entries.clear();
        }
        self.code_size = 0;
        self.tracking.started.clear();
        self.tracking
            .stopped
            .extend(self.pages.drain().map(|(identity, _)| identity));
    }

    /// Forgets the host addresses that native code must not use any more.
    /// Regions are checked against a new translation when they are entered
    /// next.
    pub(super) fn drop_stale(&mut self, addresses: StaleAddresses) {
        match addresses {
            StaleAddresses::None => {}
            StaleAddresses::Writes => self.views.flush_writes(),
            StaleAddresses::All => self.views.flush_data(),
            StaleAddresses::Translations => self.views.flush_translations(),
        }
    }

    /// Whether the region with the site `number` still has the code of the
    /// CPU in the selected state, which is one of `context`.
    pub(super) fn is_current<E: RegionEnv>(
        &mut self,
        number: u32,
        context: usize,
        env: &mut E,
    ) -> bool {
        let slot = number as usize / SITE_CAPACITY;
        let region = self.regions.get(slot).and_then(Option::as_ref);
        let is_kept = region.is_some_and(|region| region.context == context);
        is_kept && self.validate(slot, env)
    }

    /// Checks that the region in `slot` is at its addresses in the selected
    /// address space, and removes it otherwise.
    fn validate<E: RegionEnv>(&mut self, slot: usize, env: &mut E) -> bool {
        let Some(record) = &self.regions[slot] else {
            return false;
        };
        let view = self.views.current_mut();
        let is_unchanged = record
            .sources
            .iter()
            .all(|source| view.code(source.page, env) == Some(source.key()));
        if !is_unchanged {
            self.remove(slot);
        }
        is_unchanged
    }

    /// The site with the number a running region passed to the runtime.
    pub(super) fn site(&self, number: u32) -> Option<&Site> {
        let region = self.regions.get(number as usize / SITE_CAPACITY)?;
        region.as_ref()?.sites.get(number as usize % SITE_CAPACITY)
    }

    /// The decoding of the instruction at a [site](Self::site).
    pub(super) fn decoding(&self, number: u32) -> Option<&DecodedInsn> {
        self.site(number)?.decoded.as_ref()
    }

    /// Whether native code can jump to `start` in the state that was selected
    /// last.
    pub(super) fn has_jump(&self, start: Start) -> bool {
        // There is no view before the first selection.
        self.selection.is_some() && {
            let jumps = &self.views.current().jumps;
            jumps.code(start.jump_target()).is_some()
        }
    }

    /// Whether an attempt to compile a region at `start` in the state that
    /// was selected last has failed.
    pub(super) fn cannot_start(&self, start: Start) -> bool {
        self.selection.as_ref().is_some_and(|selection| {
            let heat = &self.contexts[selection.context].heat;
            heat.get(&start).is_some_and(|&heat| heat < 0)
        })
    }

    /// Finds the block at `start` in the state that was selected last and
    /// enters it in the jump cache. The caller passes [`Self::tracking`] on,
    /// because a region that is not at its address any more is removed.
    pub(super) fn find<E: RegionEnv>(&mut self, start: Start, env: &mut E) -> Option<Entry> {
        let context = self.selection.as_ref()?.context;
        let view = self.views.current_mut();
        let key = view.code(page_of(start.target), env)?;
        let entry = *self.contexts[context].entries.get(&(start, key))?;
        // The record of a region is not in the caches of the host as a rule.
        let sources = if entry.is_spread {
            if !self.validate(entry.region, env) {
                return None;
            }
            self.regions[entry.region]
                .as_ref()
                .map_or(&[][..], |record| &record.sources)
        } else {
            &[]
        };
        let pages = sources.iter().map(|source| source.page);
        let jumps = &mut self.views.current_mut().jumps;
        jumps.insert(start.jump_target(), entry.code, pages);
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
        for &(start, offset, budget) in &record.blocks {
            let key = (start, record.key(start));
            context.entries.insert(
                key,
                Entry {
                    region: slot,
                    code: base + offset as u64,
                    budget,
                    is_spread: record.sources.len() > 1,
                },
            );
            context.heat.remove(&start);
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

    /// Removes the regions with an access of which native code has reported in `state`
    /// that it rarely finds its page where it looks first. The next regions have it look
    /// into the table.
    pub(super) fn look_at_page_changes(&mut self, state: &mut A32NativeState) {
        let regions = self.regions.iter().flatten();
        let compared = regions.map(|region| &region.compared);
        let instructions = self.stats.native_instructions;
        let Some(access) = self.scattered.take_report(state, instructions, compared) else {
            return;
        };
        for slot in 0..self.regions.len() {
            let record = self.regions[slot].as_ref();
            let Some(record) = record.filter(|record| record.compared.has(access)) else {
                continue;
            };
            let origin = Origin {
                context: record.context,
                start: record.start,
                key: record.key(record.start),
                order: record.order,
            };
            self.replaced.push(origin);
            self.take_out(slot);
            self.stats.scattered += 1;
        }
        // In the same order, each region gets the same blocks again, and so the code behind
        // its calls.
        self.replaced.sort_unstable_by_key(|region| region.order);
    }

    /// Removes a region whose code has changed.
    fn remove(&mut self, slot: usize) {
        if self.regions[slot].is_some() {
            self.take_out(slot);
            self.stats.invalidated += 1;
        }
    }

    fn take_out(&mut self, slot: usize) {
        let Some(record) = self.regions[slot].take() else {
            return;
        };
        let context = &mut self.contexts[record.context];
        for &(start, _, _) in &record.blocks {
            let key = (start, record.key(start));
            if context
                .entries
                .get(&key)
                .is_some_and(|entry| entry.region == slot)
            {
                context.entries.remove(&key);
            }
            self.views.remove_jump(record.context, start.jump_target());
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

    /// Has the exclusive load at `load`, an address with the T bit, use the
    /// shared monitor from now on, and removes the regions that contain it.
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
