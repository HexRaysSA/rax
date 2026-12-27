//! Compiled regions.

use super::config::{Fingerprint, TranslationState, region_config};
use super::discover::{SITE_CAPACITY, Source};
use super::views::Views;
use super::{PAGE_SIZE, RegionEnv, RegionStats, StaleAddresses};
use rax_model_arm::decoder::DecodedInsn;
use rax_smir::lower::cross::arm::aarch32::region::{RegionConfig, ServiceSite};
use rax_smir::runtime::executable_memory::ExecutableMemory;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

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

/// Regions of one CPU configuration.
pub(super) struct Context {
    pub(super) config: RegionConfig,
    /// Blocks by guest address with the T bit, and [`Source::key`] of the page.
    entries: AddressMap<(u32, u64), Entry>,
    /// Entries seen at addresses without code.
    heat: AddressMap<u32, i32>,
}

impl Context {
    fn new(config: RegionConfig) -> Self {
        Context {
            config,
            entries: AddressMap::default(),
            heat: AddressMap::default(),
        }
    }

    pub(super) fn contains(&self, target: u32, key: u64) -> bool {
        self.entries.contains_key(&(target, key))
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
    /// Whether the region has code on several pages. The identity of one page
    /// is enough to find another region.
    is_spread: bool,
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
}

impl RegionRecord {
    /// The key of the page the block at `target` starts in.
    fn key(&self, target: u32) -> u64 {
        self.sources
            .iter()
            .find(|source| source.page == page_of(target))
            .map_or(u64::MAX, Source::key)
    }
}

/// The address of the page that contains `target`.
pub(super) fn page_of(target: u32) -> u32 {
    target & !(PAGE_SIZE as u32 - 1)
}

/// The state of the CPU for which code is looked up.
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
    /// Exclusive loads, by address with the T bit, that always run in the
    /// interpreter when other CPUs share the memory.
    pub(super) unpairable: HashSet<u32>,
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
        context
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
        let context = self.context_for(config);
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
        self.selection = None;
        self.contexts.clear();
        self.views.clear();
        self.fingerprints.clear();
        self.unpairable.clear();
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

    /// Whether native code can jump to `target` in the state that was
    /// selected last.
    pub(super) fn has_jump(&self, target: u32) -> bool {
        self.selection.is_some() && self.views.current().jumps.code(target).is_some()
    }

    /// Whether an attempt to compile a region at `target` in the state that
    /// was selected last has failed.
    pub(super) fn cannot_start(&self, target: u32) -> bool {
        self.selection.as_ref().is_some_and(|selection| {
            let heat = &self.contexts[selection.context].heat;
            heat.get(&target).is_some_and(|&heat| heat < 0)
        })
    }

    /// Finds the block at `target` in the state that was selected last and
    /// enters it in the jump cache. The caller passes [`Self::tracking`] on,
    /// because a region that is not at its address any more is removed.
    pub(super) fn find<E: RegionEnv>(&mut self, target: u32, env: &mut E) -> Option<Entry> {
        let context = self.selection.as_ref()?.context;
        let view = self.views.current_mut();
        let key = view.code(page_of(target), env)?;
        let entry = *self.contexts[context].entries.get(&(target, key))?;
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
        jumps.insert(target, entry.code, pages);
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
            let key = (target, record.key(target));
            context.entries.insert(
                key,
                Entry {
                    region: slot,
                    code: base + offset as u64,
                    budget,
                    is_spread: record.sources.len() > 1,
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
            let key = (target, record.key(target));
            if context
                .entries
                .get(&key)
                .is_some_and(|entry| entry.region == slot)
            {
                context.entries.remove(&key);
            }
            self.views.remove_jump(record.context, target);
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
