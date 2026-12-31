//! Tables through which native regions continue in other regions.

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use rax_core::error::Error;
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::abi::aarch64::x86_guest::{X86A64ExtState, X86A64FindRegion, X86A64JumpEntry};

use super::super::JitRegion;
use super::super::admission::JIT_CACHE_CAP;
use super::super::state::JitHashMap;
use super::super::translations::{CODE_POLICY, SourcePlaces};
use super::context::{NativeContext, running};
use super::returns::ReturnTable;
use crate::cpu::X86_64Vcpu;
use crate::memory::{AccessType, Mmu};

const _: X86A64FindRegion = rax_x86_a64_find_region;

const TABLE_SIZE: usize = X86A64JumpEntry::TABLE_SIZE;
const WAYS: usize = X86A64JumpEntry::WAYS;

/// Jump caches that exist at the same time: one for the kernel, and one for
/// each of the last programs. A guest alternates between two of them all the
/// time.
const CACHES: usize = 5;

/// Modes with a list of regions for new address spaces, usually the one of
/// programs and that of a kernel without global pages.
const KNOWN_MODES: usize = 2;

/// Most pages with code of an address space that are checked at once when it
/// returns.
const MAX_CHECKED_PAGES: usize = 64;

/// Contents of an unused entry. No guest PC that native code looks up there
/// equals the tag, because its low bits select another group of entries.
fn empty(index: usize) -> X86A64JumpEntry {
    const { assert!(TABLE_SIZE > WAYS) };
    X86A64JumpEntry {
        guest_pc: !(index as u64),
        host_address: 0,
    }
}

/// Everything that decides whether a region that ran before may run again
/// without another check by the dispatcher.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ChainEpoch {
    /// CR3 and the generation of its translations. Regions in global pages do
    /// not depend on them. A comparison starts here, because most epochs that
    /// differ have the same mode.
    address_space: (u64, u64),
    mode: Mode,
}

impl ChainEpoch {
    fn cr3(&self) -> u64 {
        self.address_space.0
    }

    /// Mode tag of the region table for this environment.
    fn mode_tag(&self) -> u64 {
        self.mode.policy | (self.cr3() & !CODE_POLICY)
    }

    /// Environment of 64-bit code at another privilege level.
    fn at_level(mut self, cpl: u8) -> Self {
        self.mode.privilege = Mmu::jit_exec_context_at(self.mode.privilege, cpl);
        self
    }
}

/// The jump cache of a privilege level.
#[derive(Clone, Copy, Debug)]
pub(super) struct LevelTables {
    /// For [`JumpCaches::follow`].
    pub(super) index: usize,
    /// Address for `X86A64ExtState::jump_table`.
    pub(super) jump_table: u64,
    /// Address for `X86A64ExtState::return_table`.
    pub(super) return_table: u64,
}

/// The part of [`ChainEpoch`] that all address spaces have in common.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Mode {
    /// Mode, segment and policy bits of the region tables.
    policy: u64,
    /// Base of the code segment, which the jump cache does not contain, and its
    /// limit, which the native code contains.
    code_segment: (u64, u64),
    /// Privilege and paging controls under which the code pages are executable,
    /// and the last comparison of the code with the memory.
    privilege: u64,
    /// Generation of the translations of global pages.
    global_pages: u64,
    /// Regions that code writes and translation changes have dropped.
    code: u64,
    /// Registration of the source pages for write detection.
    code_pages: u64,
    bounds: Option<(u64, u64)>,
}

/// The entries that can hold a guest PC. Native code finds the others by changing
/// bits of the address of the first one, so that they need this alignment.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Group([X86A64JumpEntry; WAYS]);

const _: () = assert!(
    size_of::<Group>() == WAYS * X86A64JumpEntry::SIZE && align_of::<Group>() == size_of::<Group>()
);

/// Entries in which native code looks up guest PCs.
struct Table(Box<[Group]>);

impl Table {
    fn new() -> Self {
        let groups = (0..TABLE_SIZE).step_by(WAYS);
        Self(
            groups
                .map(|first| Group(std::array::from_fn(|way| empty(first + way))))
                .collect(),
        )
    }

    fn entry(&self, index: usize) -> &X86A64JumpEntry {
        &self.0[index / WAYS].0[index % WAYS]
    }

    fn entry_mut(&mut self, index: usize) -> &mut X86A64JumpEntry {
        &mut self.0[index / WAYS].0[index % WAYS]
    }
}

/// Which address spaces have the code of a region.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Scope {
    /// The current one.
    Local,
    /// All of them, because its pages are global.
    Global,
}

/// A region in the jump cache, which keeps its code alive also when the
/// dispatcher has dropped it while native code is still running.
struct Entry {
    guest_pc: u64,
    region: Arc<JitRegion>,
    scope: Scope,
    /// Where the code of a local region is.
    places: Option<SourcePlaces>,
}

#[derive(Default)]
struct Slot {
    entry: Option<Arc<Entry>>,
    /// The list of each scope in [`JumpCache::filled`] has the slot.
    listed: [bool; 2],
}

/// Translates a linear page with code for the current privilege level.
type Translate<'a> = &'a mut dyn FnMut(u64) -> Option<u64>;

/// Pages with code of the local regions of a jump cache.
struct CodePlaces {
    known: Vec<(u64, u64)>,
    /// There are not more than [`MAX_CHECKED_PAGES`].
    is_complete: bool,
}

impl CodePlaces {
    fn new() -> Self {
        Self {
            known: Vec::new(),
            is_complete: true,
        }
    }

    fn clear(&mut self) {
        self.known.clear();
        self.is_complete = true;
    }

    fn add(&mut self, places: Option<SourcePlaces>) {
        let Some(places) = places else {
            self.is_complete = false;
            return;
        };
        for place in places {
            // New regions often are in the page of the last ones.
            if !self.is_complete || self.known.iter().rev().any(|known| *known == place) {
                continue;
            }
            self.is_complete = self.known.len() < MAX_CHECKED_PAGES;
            self.known.push(place);
        }
    }

    fn is_empty(&self) -> bool {
        self.is_complete && self.known.is_empty()
    }

    /// Whether the current address space has all pages at their places.
    fn are_current(&self, translate: Translate) -> bool {
        self.is_complete
            && self
                .known
                .iter()
                .all(|&(page, address)| translate(page) == Some(address))
    }
}

/// Local regions that have been in a jump cache of one mode, by the guest page of
/// their entry.
///
/// Many address spaces have the same code at the same place, above all those of
/// parent and child processes. The first use of a page there tells whether its
/// regions can return, without a search for each of them.
///
/// No CPU has written to the code of a region here. A write drops the regions of
/// the page from the region table, which has each region of the jump caches for at
/// least one address space, and the jump caches then get another mode.
struct KnownRegions {
    mode: Mode,
    /// Page numbers and regions. Several regions can have the same guest PC, but
    /// other physical pages.
    pages: JitHashMap<u64, Vec<Arc<Entry>>>,
    count: usize,
}

impl KnownRegions {
    fn new(mode: Mode) -> Self {
        Self {
            mode,
            pages: JitHashMap::default(),
            count: 0,
        }
    }

    /// The regions that start in the page of `guest_pc`.
    fn page(&self, guest_pc: u64) -> &[Arc<Entry>] {
        self.pages.get(&(guest_pc >> 12)).map_or(&[], Vec::as_slice)
    }

    fn insert(&mut self, entry: &Arc<Entry>) {
        let page = self.pages.entry(entry.guest_pc >> 12).or_default();
        let is_same = |known: &Arc<Entry>| {
            known.guest_pc == entry.guest_pc
                && known.places == entry.places
                && Arc::ptr_eq(&known.region, &entry.region)
        };
        if !page.iter().any(is_same) {
            page.push(Arc::clone(entry));
            self.count += 1;
        }
    }

    /// Move all regions to `displaced`.
    fn clear(&mut self, displaced: &mut Vec<Arc<Entry>>) {
        self.count = 0;
        displaced.extend(self.pages.drain().flat_map(|(_, page)| page));
    }
}

/// Regions that native code can enter from another region in one mode and
/// address space.
struct JumpCache {
    table: Table,
    slots: Box<[Slot]>,
    /// Slots that have received a region of each scope.
    filled: [Vec<usize>; 2],
    places: CodePlaces,
    epoch: Option<ChainEpoch>,
    /// Value of [`JumpCaches::changes`] when this cache became the current one.
    last_use: u64,
    returns: ReturnTable,
    /// A region without an entry can have made some of `returns`. Its code exists
    /// as long as native code is running.
    returns_expire: bool,
}

/// Jump caches of the modes and address spaces that ran last.
///
/// The guest alternates between privilege levels and between processes, and each
/// of them finds its regions again.
pub(super) struct JumpCaches {
    /// One to [`CACHES`] caches.
    caches: Vec<JumpCache>,
    /// Index of the cache for the current environment.
    current: usize,
    /// Index of the one before. Between a program and the kernel, the guest goes
    /// back there most of the time.
    previous: usize,
    /// Number of changes of the current cache.
    changes: u64,
    /// Regions for new address spaces, at most [`KNOWN_MODES`].
    known: Vec<KnownRegions>,
    /// Regions that lost their entry since native code was entered. One of them
    /// can be running.
    displaced: Vec<Arc<Entry>>,
}

impl JumpCaches {
    pub(super) fn new() -> Self {
        Self {
            caches: vec![JumpCache::new()],
            current: 0,
            previous: 0,
            changes: 0,
            known: Vec::new(),
            displaced: Vec::new(),
        }
    }

    /// Switch to the regions of `epoch` before native code is entered. Without
    /// an epoch, nothing is valid.
    pub(super) fn select(&mut self, epoch: Option<ChainEpoch>, translate: Translate) {
        self.switch(epoch, translate);
        for cache in &mut self.caches {
            if std::mem::take(&mut cache.returns_expire) {
                cache.returns.clear();
            }
        }
        self.displaced.clear();
    }

    /// Prepare for native code that begins with `region` at `guest_pc`, if the
    /// caller of the entry has it from the region table.
    pub(super) fn enter(&mut self, region: Option<(u64, &Arc<JitRegion>)>) {
        let is_kept = region.is_some_and(|(guest_pc, region)| {
            self.insert(guest_pc, region);
            self.caches[self.current].keeps(guest_pc, region)
        });
        if !is_kept {
            self.caches[self.current].returns_expire = true;
        }
    }

    /// Like [`Self::select`] while native code is running, which can come from a
    /// region that loses its entry.
    pub(super) fn switch(&mut self, epoch: Option<ChainEpoch>, translate: Translate) {
        if epoch.is_some() && self.epoch() == epoch {
            return;
        }
        let previous = std::mem::replace(&mut self.previous, self.current);
        let returns = |cache: &JumpCache| epoch.is_some() && cache.epoch == epoch;
        self.current = if self.caches.get(previous).is_some_and(returns) {
            previous
        } else {
            self.position_of(epoch)
                .unwrap_or_else(|| self.replace_oldest())
        };
        self.changes += 1;
        let cache = &mut self.caches[self.current];
        cache.last_use = self.changes;
        if cache.epoch == epoch {
            return;
        }
        let is_same_mode = cache.mode() == epoch.map(|epoch| epoch.mode);
        let keeps_regions = !cache.has_local_regions()
            || cache.epoch.map(|old| old.cr3()) == epoch.map(|new| new.cr3())
                && cache.places.are_current(translate);
        if !keeps_regions {
            cache.remove(Scope::Local, &mut self.displaced);
        }
        // Without an entry, nothing tells where the code of a region is.
        if !keeps_regions || !is_same_mode || cache.returns_expire {
            cache.returns.clear();
        }
        cache.epoch = epoch;
    }

    /// Index of the cache that has regions for `epoch`, or of an empty one if
    /// there is no epoch.
    fn position_of(&self, epoch: Option<ChainEpoch>) -> Option<usize> {
        let caches = || self.caches.iter();
        let is_same = |cache: &JumpCache| cache.epoch == epoch;
        let Some(epoch) = epoch else {
            return caches().position(is_same);
        };
        let has_mode = |cache: &JumpCache| cache.mode() == Some(epoch.mode);
        let has_cr3 = |cache: &JumpCache| cache.epoch.is_some_and(|old| old.cr3() == epoch.cr3());
        caches()
            .position(is_same)
            .or_else(|| caches().position(|cache| has_cr3(cache) && has_mode(cache)))
            .or_else(|| caches().position(|cache| has_mode(cache) && cache.is_shared()))
    }

    /// Index of an empty cache for an epoch that has none.
    fn replace_oldest(&mut self) -> usize {
        if let Some(unused) = self.position_of(None) {
            return unused;
        }
        if self.caches.len() < CACHES {
            self.caches.push(JumpCache::new());
            return self.caches.len() - 1;
        }
        let uses = self.caches.iter().map(|cache| cache.last_use);
        let oldest = uses.zip(0..).min().map_or(0, |(_, index)| index);
        self.caches[oldest].clear(&mut self.displaced);
        oldest
    }

    /// The cache that [`Self::switch`] would select without a change if the CPU
    /// went to `cpl` now and stayed in 64-bit code.
    pub(super) fn tables_at(&self, cpl: u8) -> Option<LevelTables> {
        let epoch = Some(self.epoch()?.at_level(cpl));
        let candidates = [self.current, self.previous].into_iter();
        let index = candidates
            .chain(0..self.caches.len())
            .find(|index| self.caches[*index].epoch == epoch)?;
        let cache = &self.caches[index];
        Some(LevelTables {
            index,
            jump_table: cache.table.0.as_ptr() as u64,
            return_table: cache.returns.address(),
        })
    }

    /// Native code has gone to the cache that [`Self::tables_at`] has found.
    pub(super) fn follow(&mut self, index: usize) {
        if index != self.current {
            self.previous = std::mem::replace(&mut self.current, index);
            self.changes += 1;
            self.caches[index].last_use = self.changes;
        }
    }

    /// Address for `X86A64ExtState::jump_table`.
    pub(super) fn jump_table(&self) -> u64 {
        self.caches[self.current].table.0.as_ptr() as u64
    }

    /// Address for `X86A64ExtState::return_table`.
    pub(super) fn return_table(&self) -> u64 {
        self.caches[self.current].returns.address()
    }

    /// Environment of the regions in the current table, which is the one for
    /// which native code was entered or continued.
    pub(super) fn epoch(&self) -> Option<ChainEpoch> {
        self.caches[self.current].epoch
    }

    /// See [`JumpCache::entry_of`].
    fn entry_of(&self, guest_pc: u64) -> Option<u64> {
        self.caches[self.current].entry_of(guest_pc)
    }

    /// Add a region that may run in the current environment.
    fn insert(&mut self, guest_pc: u64, region: &Arc<JitRegion>) {
        let cache = &mut self.caches[self.current];
        let Some(mode) = cache.mode() else {
            return;
        };
        if cache.holds(guest_pc) {
            return;
        }
        let is_global = region.exec_valid_gen.load(Relaxed) == mode.global_pages;
        let (scope, places) = if is_global {
            (Scope::Global, None)
        } else {
            (Scope::Local, region.source_places())
        };
        let entry = Arc::new(Entry {
            guest_pc,
            region: Arc::clone(region),
            scope,
            places,
        });
        if places.is_some() {
            self.remember(mode, &entry);
        }
        let displaced = self.caches[self.current].add(entry);
        self.displaced.extend(displaced);
    }

    /// Keep a local region for other address spaces.
    fn remember(&mut self, mode: Mode, entry: &Arc<Entry>) {
        let position = self.known.iter().position(|known| known.mode == mode);
        let position = position.unwrap_or_else(|| {
            if self.known.len() == KNOWN_MODES {
                self.known.remove(0).clear(&mut self.displaced);
            }
            self.known.push(KnownRegions::new(mode));
            self.known.len() - 1
        });
        let known = &mut self.known[position];
        if known.count >= TABLE_SIZE {
            known.clear(&mut self.displaced);
        }
        known.insert(entry);
    }

    /// Bring back the regions that start in the page of `guest_pc`, if the
    /// current address space has their code. Returns their number.
    fn restore_page(&mut self, guest_pc: u64, translate: Translate) -> u64 {
        let cache = &mut self.caches[self.current];
        let mode = cache.mode();
        let Some(known) = self.known.iter().find(|known| Some(known.mode) == mode) else {
            return 0;
        };
        // The first page is that of `guest_pc`, and regions can reach into the
        // next one.
        let mut translated: Vec<(u64, Option<u64>)> = Vec::new();
        let mut address_of = |page: u64| match translated.iter().find(|known| known.0 == page) {
            Some(&(_, address)) => address,
            None => {
                let address = translate(page);
                translated.push((page, address));
                address
            }
        };
        let mut restored = 0;
        for entry in known.page(guest_pc) {
            let is_current = |places: SourcePlaces| {
                let mut places = places.into_iter();
                places.all(|(page, address)| address_of(page) == Some(address))
            };
            if !cache.holds(entry.guest_pc) && entry.places.is_some_and(is_current) {
                self.displaced.extend(cache.add(Arc::clone(entry)));
                restored += 1;
            }
        }
        restored
    }

    /// Why native code did not reach the region at `guest_pc` by itself.
    pub(super) fn miss_cause(&self, epoch: Option<ChainEpoch>, guest_pc: u64) -> &'static str {
        let current = self.caches.iter().find(|cache| cache.epoch == epoch);
        match current.filter(|_| epoch.is_some()) {
            Some(cache) => cache.miss_cause(guest_pc),
            None => "changed environment",
        }
    }
}

impl JumpCache {
    fn new() -> Self {
        Self {
            table: Table::new(),
            slots: (0..TABLE_SIZE).map(|_| Slot::default()).collect(),
            filled: Default::default(),
            places: CodePlaces::new(),
            epoch: None,
            last_use: 0,
            returns: ReturnTable::new(),
            returns_expire: false,
        }
    }

    fn mode(&self) -> Option<Mode> {
        self.epoch.map(|epoch| epoch.mode)
    }

    /// Whether most regions can run in every address space.
    fn is_shared(&self) -> bool {
        let [local, global] = self.filled.each_ref().map(Vec::len);
        local <= global
    }

    /// Whether a region that depends on the address space has been here since they
    /// were removed.
    fn has_local_regions(&self) -> bool {
        !self.filled[Scope::Local as usize].is_empty() || !self.places.is_empty()
    }

    /// Move the entries of one scope to `displaced`.
    fn remove(&mut self, scope: Scope, displaced: &mut Vec<Arc<Entry>>) {
        let mut filled = std::mem::take(&mut self.filled[scope as usize]);
        for index in filled.drain(..) {
            let slot = &mut self.slots[index];
            slot.listed[scope as usize] = false;
            let entry = slot.entry.as_ref();
            if entry.is_some_and(|entry| entry.scope == scope) {
                displaced.extend(self.write(index, None));
            }
        }
        self.filled[scope as usize] = filled;
        if scope == Scope::Local {
            self.places.clear();
        }
    }

    /// Move all regions to `displaced`. The cache has no epoch afterwards.
    fn clear(&mut self, displaced: &mut Vec<Arc<Entry>>) {
        for scope in [Scope::Local, Scope::Global] {
            self.remove(scope, displaced);
        }
        self.returns.clear();
        self.epoch = None;
    }

    /// The entries for a guest PC in the order of their lookup.
    fn candidates(guest_pc: u64) -> [usize; WAYS] {
        let index = guest_pc as usize % TABLE_SIZE;
        std::array::from_fn(|way| index ^ way)
    }

    fn holds(&self, guest_pc: u64) -> bool {
        self.entry_of(guest_pc).is_some()
    }

    /// Whether the cache keeps the code of `region` alive for `guest_pc`.
    fn keeps(&self, guest_pc: u64, region: &Arc<JitRegion>) -> bool {
        let mut slots = Self::candidates(guest_pc)
            .into_iter()
            .filter_map(|index| self.slots[index].entry.as_ref());
        slots.any(|entry| entry.guest_pc == guest_pc && Arc::ptr_eq(&entry.region, region))
    }

    /// Host address that native code finds for `guest_pc`.
    fn entry_of(&self, guest_pc: u64) -> Option<u64> {
        let mut entries = Self::candidates(guest_pc)
            .into_iter()
            .map(|index| self.table.entry(index));
        let found = entries.find(|entry| entry.guest_pc == guest_pc)?;
        Some(found.host_address)
    }

    /// Add an entry for a guest PC without one and return the one that has to go
    /// for it.
    fn add(&mut self, entry: Arc<Entry>) -> Option<Arc<Entry>> {
        if entry.scope == Scope::Local {
            self.places.add(entry.places);
        }
        // Native code finds the new region first. The others move to the next
        // entry as far as necessary, and the last one of a full group goes.
        let mut moved = entry;
        for index in Self::candidates(moved.guest_pc) {
            moved = self.write(index, Some(moved))?;
        }
        self.returns_expire = true;
        Some(moved)
    }

    /// Replace the contents of a slot.
    fn write(&mut self, index: usize, entry: Option<Arc<Entry>>) -> Option<Arc<Entry>> {
        *self.table.entry_mut(index) = match &entry {
            Some(entry) => X86A64JumpEntry {
                guest_pc: entry.guest_pc,
                host_address: entry.region.chain_address(),
            },
            None => empty(index),
        };
        let slot = &mut self.slots[index];
        if let Some(entry) = &entry {
            let scope = entry.scope as usize;
            if !std::mem::replace(&mut slot.listed[scope], true) {
                self.filled[scope].push(index);
            }
        }
        std::mem::replace(&mut slot.entry, entry)
    }

    fn miss_cause(&self, guest_pc: u64) -> &'static str {
        let is_vacant = |index: &usize| self.slots[*index].entry.is_none();
        if self.holds(guest_pc) {
            "interruption"
        } else if Self::candidates(guest_pc).iter().any(is_vacant) {
            "first use"
        } else {
            "conflict in the jump cache"
        }
    }
}

impl JitRegion {
    /// Host address at which the region expects control from another one.
    fn chain_address(&self) -> u64 {
        self.exec.mapping_bounds().0 as u64 + self.chain_offset as u64
    }
}

/// Implements [`X86A64FindRegion`] with the region table and adds the region to
/// the jump cache.
///
/// # Safety
///
/// `state` is the register state in the [`NativeContext`] of a region that this
/// thread is running.
///
/// [`NativeContext`]: super::context::NativeContext
pub(super) unsafe extern "C" fn rax_x86_a64_find_region(
    state: *mut Aarch64GuestRegs,
    guest_pc: u64,
) -> u64 {
    // SAFETY: see the function contract.
    let (cpu, context) = unsafe { running(state) };
    let Some(epoch) = context.jumps.epoch() else {
        return 0;
    };
    // A region ends behind an instruction that changes its environment, and
    // `jit_callout` tells the jump caches about the new one.
    debug_assert!(cpu.jit_chain_epoch() == Some(epoch));
    if let Some(entry) = cpu.jit_search_region(context, epoch, guest_pc) {
        return entry;
    }
    // Regions stop at the limit by themselves, but the caller of this run must
    // not see an attempt to execute one instruction more.
    let has_budget = context.regs.x[27] < context.regs.retirement_budget;
    if has_budget && cpu.jit_fetch_faults(guest_pc) {
        X86A64ExtState::REGION_UNREADABLE
    } else {
        0
    }
}

impl X86_64Vcpu {
    /// Whether the instruction at `guest_pc` raises a page fault that goes to a
    /// handler of the guest, before the dispatcher has anything to do.
    fn jit_fetch_faults(&mut self, guest_pc: u64) -> bool {
        let is_allowed = |(low, high)| (low..high).contains(&guest_pc);
        if self.user_mode_enabled()
            || self.kick.is_pending()
            || self.mmu.has_smc_dirty()
            || !self.jit_pc_bounds.is_none_or(is_allowed)
        {
            return false;
        }
        let base = if self.sregs.cs.l {
            0
        } else {
            self.sregs.cs.base
        };
        let address = self.segment_linear(base, guest_pc);
        let translated = self
            .mmu
            .translate(address, AccessType::Execute, &self.sregs);
        matches!(translated, Err(Error::PageFault { .. }))
    }

    /// Find the region at `guest_pc`, which is not in the jump cache of the
    /// current environment `epoch`, and add it. Returns its entry.
    fn jit_search_region(
        &mut self,
        context: &mut NativeContext,
        epoch: ChainEpoch,
        guest_pc: u64,
    ) -> Option<u64> {
        if self.kick.is_pending() || self.mmu.has_smc_dirty() {
            return None;
        }
        if self.jit_knows_all_stores() {
            let restored = context
                .jumps
                .restore_page(guest_pc, &mut |page| self.jit_code_address(page));
            if restored != 0 {
                if let Some(stats) = &mut self.jit_host.stats {
                    stats.count_restored_regions(restored);
                }
                let entry = context.jumps.entry_of(guest_pc);
                if entry.is_some() {
                    return entry;
                }
            }
        }
        let region = self.jit_find_region(epoch, guest_pc)?;
        context.jumps.insert(guest_pc, &region);
        Some(region.chain_address())
    }

    /// Entry of the region at `guest_pc` after an instruction has changed the
    /// environment to `epoch`. `None` if the dispatcher has something to do
    /// first.
    pub(super) fn jit_continue_at(
        &mut self,
        context: &mut NativeContext,
        epoch: ChainEpoch,
        guest_pc: u64,
    ) -> Option<u64> {
        context
            .jumps
            .switch(Some(epoch), &mut |page| self.jit_code_address(page));
        context.ext.jump_table = context.jumps.jump_table();
        context.ext.return_table = context.jumps.return_table();
        self.jit_prepare_levels(context);
        context
            .jumps
            .entry_of(guest_pc)
            .filter(|_| !self.kick.is_pending())
            .or_else(|| self.jit_search_region(context, epoch, guest_pc))
    }

    /// Whether every store since the last comparison of the regions with the
    /// memory has been reported.
    fn jit_knows_all_stores(&self) -> bool {
        self.mmu.source_comparison().is_some()
    }

    /// Physical address of the linear page `page`, if the CPU can execute code
    /// there and the regions of that physical page still have its code.
    pub(super) fn jit_code_address(&mut self, page: u64) -> Option<u64> {
        if !self.jit_knows_all_stores() {
            return None;
        }
        let address = self.mmu.translate(page, AccessType::Execute, &self.sregs);
        address.ok()
    }

    /// Region at `guest_pc` for native code in the current environment, which is
    /// `epoch`, unless the dispatcher has something else to do first.
    pub(super) fn jit_find_region(
        &mut self,
        epoch: ChainEpoch,
        guest_pc: u64,
    ) -> Option<Arc<JitRegion>> {
        let is_allowed = |(low, high)| (low..high).contains(&guest_pc);
        if !self.jit_pc_bounds.is_none_or(is_allowed)
            || self.kick.is_pending()
            || self.mmu.has_smc_dirty()
        {
            return None;
        }
        let key = (self.jit_cache_pc(guest_pc), epoch.mode_tag());
        debug_assert_eq!(key, self.jit_cache_key(guest_pc));
        let known = self.jit_cache.get(&key).cloned();
        let region = match known {
            Some(region) => region?,
            None if self.jit_cache.len() < JIT_CACHE_CAP => {
                let region = self.jit_unwritten_translation(key, true)?;
                self.jit_cache.insert(key, Some(Arc::clone(&region)));
                self.jit_host.count_reused_region();
                region
            }
            None => return None,
        };
        if !region.is_within(self.jit_pc_bounds) || !self.jit_source_pages_accessible(&region) {
            return None;
        }
        self.jit_register_source(&region);
        if let Some(stats) = &mut self.jit_host.stats {
            stats.count_found_region();
        }
        Some(region)
    }

    /// Environment for native code that starts now. `None` if every entry needs
    /// the checks of the dispatcher.
    pub(super) fn jit_chain_epoch(&self) -> Option<ChainEpoch> {
        self.jit_chain_epoch_with(self.jit_mode_tag() & CODE_POLICY)
    }

    /// [`Self::jit_chain_epoch`] behind an instruction that went from 64-bit mode
    /// in the environment `old` to another privilege level and changed neither a
    /// control register nor MXCSR. The policy of its regions remains if it is
    /// still 64-bit mode, and to find out the policy takes longer than the rest.
    pub(super) fn jit_chain_epoch_after(&self, old: Option<ChainEpoch>) -> Option<ChainEpoch> {
        const CODE_SIZE: u64 = 0b11;
        const LONG: u64 = 0b01;
        let code_size = u64::from(self.sregs.cs.l) | u64::from(self.sregs.cs.db) << 1;
        let epoch = match old {
            Some(old) if code_size == LONG && old.mode.policy & CODE_SIZE == LONG => {
                self.jit_chain_epoch_with(old.mode.policy)
            }
            _ => self.jit_chain_epoch(),
        };
        debug_assert!(epoch == self.jit_chain_epoch());
        epoch
    }

    /// [`Self::jit_chain_epoch`] for a known policy of the regions.
    fn jit_chain_epoch_with(&self, policy: u64) -> Option<ChainEpoch> {
        let (generation, cr3, privilege) = self.mmu.jit_exec_validation_key(&self.sregs)?;
        let code_base = if self.sregs.cs.l {
            0
        } else {
            self.sregs.cs.base
        };
        Some(ChainEpoch {
            mode: Mode {
                policy,
                code_segment: (code_base, self.code_limit()),
                privilege,
                global_pages: self.mmu.global_generation(),
                code: self.jit_host.code_generation,
                code_pages: self.mmu.code_page_epoch(),
                bounds: self.jit_pc_bounds,
            },
            address_space: (cr3, generation),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

    use super::*;

    const PC: u64 = 0x1000;
    const GLOBAL_PAGES: u64 = 77;
    /// Privilege levels of the kernel and of programs.
    const KERNEL: u64 = 0;
    const USER: u64 = 3;

    /// A region whose pages are global or not.
    fn region(is_global: bool) -> Arc<JitRegion> {
        const EFER_LMA: u64 = 1 << 10;
        let ranges = [(GuestAddress(0), 0x1_0000)];
        let memory = Arc::new(GuestMemoryMmap::<()>::from_ranges(&ranges).unwrap());
        // INC RAX; JMP -5.
        memory
            .write_slice(&[0x48, 0xFF, 0xC0, 0xEB, 0xFB], GuestAddress(PC))
            .unwrap();
        let mut cpu = X86_64Vcpu::new(0, memory);
        cpu.sregs.efer = EFER_LMA;
        cpu.sregs.cs.l = true;
        cpu.sregs.cr0 |= 1;
        cpu.regs.rip = PC;
        let region = cpu.jit_compile_region().unwrap().unwrap();
        assert_eq!(region.source_places(), Some([(PC, PC); 2]));
        let generation = if is_global { GLOBAL_PAGES } else { 1 };
        region.exec_valid_gen.store(generation, Relaxed);
        Arc::new(region)
    }

    /// Environment of an address space at a privilege level.
    fn epoch(privilege: u64, cr3: u64, generation: u64) -> Option<ChainEpoch> {
        Some(ChainEpoch {
            mode: Mode {
                policy: 1,
                code_segment: (0, 0xFFFF_FFFF),
                privilege,
                global_pages: GLOBAL_PAGES,
                code: 0,
                code_pages: 0,
                bounds: None,
            },
            address_space: (cr3, generation),
        })
    }

    /// Translations of an address space with every page at its own address,
    /// with other pages, and without pages.
    fn flat(page: u64) -> Option<u64> {
        Some(page)
    }

    fn moved(page: u64) -> Option<u64> {
        Some(page + 0x1_0000)
    }

    fn absent(_page: u64) -> Option<u64> {
        None
    }

    fn select(caches: &mut JumpCaches, privilege: u64, cr3: u64, generation: u64) {
        caches.select(epoch(privilege, cr3, generation), &mut flat);
    }

    fn holds(caches: &JumpCaches, guest_pc: u64) -> bool {
        caches.entry_of(guest_pc).is_some()
    }

    /// The kernel has one cache for all address spaces.
    #[test]
    fn only_global_regions_survive_a_change_of_the_address_space() {
        let (local, global) = (region(false), region(true));
        let mut caches = JumpCaches::new();
        select(&mut caches, KERNEL, 0x1000, 1);
        caches.insert(PC, &local);
        caches.insert(PC + 8, &global);
        select(&mut caches, KERNEL, 0x1000, 1);
        assert!(holds(&caches, PC) && holds(&caches, PC + 8));

        for (cr3, generation) in [(0x2000, 2), (0x1000, 3)] {
            select(&mut caches, KERNEL, cr3, generation);
            assert!(!holds(&caches, PC), "{cr3:#x}");
            assert!(holds(&caches, PC + 8), "{cr3:#x}");
            assert_eq!(caches.caches.len(), 1);
        }
        // A global region can take the place of a local one.
        caches.insert(PC, &global);
        select(&mut caches, KERNEL, 0x2000, 4);
        assert!(holds(&caches, PC));
    }

    /// A program that returns keeps its regions if its code is still there.
    #[test]
    fn address_spaces_find_their_regions_again() {
        let region = region(false);
        let mut caches = JumpCaches::new();
        select(&mut caches, USER, 0x1000, 1);
        caches.insert(PC, &region);
        caches.insert(PC + 8, &region);
        select(&mut caches, USER, 0x2000, 2);
        assert!(!holds(&caches, PC));
        caches.insert(PC + 16, &region);
        assert_eq!(caches.caches.len(), 2);

        // One translation is enough for all regions of a page.
        let translations = Cell::new(0);
        let mut count = |page| {
            translations.set(translations.get() + 1);
            Some(page)
        };
        for _ in 0..2 {
            caches.select(epoch(USER, 0x1000, 3), &mut count);
            assert!(holds(&caches, PC) && holds(&caches, PC + 8) && !holds(&caches, PC + 16));
            assert_eq!(translations.get(), 1);
        }

        for translate in [absent as fn(u64) -> Option<u64>, moved] {
            caches.insert(PC, &region);
            caches.select(epoch(USER, 0x1000, 4), &mut { translate });
            assert!(!holds(&caches, PC));
            select(&mut caches, USER, 0x1000, 3);
        }
    }

    /// The code of a program with many pages is only checked when it is used.
    #[test]
    fn the_number_of_checked_pages_has_a_limit() {
        let mut places = CodePlaces::new();
        for page in 0..MAX_CHECKED_PAGES as u64 {
            places.add(Some([(page, page); 2]));
        }
        assert!(places.are_current(&mut flat));
        places.add(Some([(0, 0); 2]));
        assert!(places.are_current(&mut flat));
        places.add(Some([(0, 0), (0x1_0000, 0x1_0000)]));
        assert!(!places.are_current(&mut flat));
    }

    /// The first use of a page brings back all of its regions.
    #[test]
    fn regions_return_with_their_page() {
        const OTHER_PAGE: u64 = PC + 0x1000;
        let region = region(false);
        let mut caches = JumpCaches::new();
        select(&mut caches, USER, 0x1000, 1);
        for guest_pc in [PC, PC + 8, OTHER_PAGE] {
            caches.insert(guest_pc, &region);
        }
        // The next program with this CR3 has no pages yet.
        caches.select(epoch(USER, 0x1000, 2), &mut absent);
        assert!(!holds(&caches, PC));
        assert_eq!(caches.restore_page(PC + 16, &mut absent), 0);
        assert_eq!(caches.restore_page(PC + 16, &mut flat), 2);
        assert!(holds(&caches, PC) && holds(&caches, PC + 8));
        assert!(!holds(&caches, OTHER_PAGE));
        assert_eq!(caches.restore_page(PC, &mut flat), 0);

        // Another program has other code there.
        caches.select(epoch(USER, 0x1000, 3), &mut absent);
        assert_eq!(caches.restore_page(PC, &mut moved), 0);
        assert!(!holds(&caches, PC));
        let other = self::region(false);
        other.move_source_for_test(PC + 0x1_0000);
        caches.insert(PC, &other);
        // Each of them finds its own code.
        for (translate, region) in [
            (flat as fn(u64) -> Option<u64>, &region),
            (moved, &other),
            (flat, &region),
        ] {
            caches.select(epoch(USER, 0x1000, 4), &mut absent);
            assert_ne!(caches.restore_page(PC, &mut { translate }), 0);
            assert_eq!(caches.entry_of(PC), Some(region.chain_address()));
            caches.select(epoch(USER, 0x1000, 3), &mut absent);
        }

        // Nothing returns in another mode or after a change of the code.
        select(&mut caches, KERNEL, 0x1000, 3);
        assert_eq!(caches.restore_page(OTHER_PAGE, &mut flat), 0);
        let mut changed = epoch(USER, 0x1000, 3);
        changed.as_mut().unwrap().mode.code += 1;
        caches.select(changed, &mut flat);
        assert_eq!(caches.restore_page(OTHER_PAGE, &mut flat), 0);
    }

    #[test]
    fn modes_find_their_regions_again() {
        const MODES: u64 = CACHES as u64;
        let region = region(false);
        let mut caches = JumpCaches::new();
        for privilege in 0..MODES {
            select(&mut caches, privilege, 0, 1);
            caches.insert(PC + privilege, &region);
        }
        for privilege in 0..MODES {
            select(&mut caches, privilege, 0, 1);
            for other in 0..MODES {
                assert_eq!(holds(&caches, PC + other), other == privilege);
            }
        }
        // Another mode takes the place of the one that has not run for longest.
        select(&mut caches, MODES, 0, 1);
        select(&mut caches, 1, 0, 1);
        assert!(holds(&caches, PC + 1));
        select(&mut caches, 0, 0, 1);
        assert!(!holds(&caches, PC));
        assert_eq!(caches.caches.len(), CACHES);
    }

    #[test]
    fn nothing_is_valid_without_an_epoch() {
        let region = region(true);
        let mut caches = JumpCaches::new();
        caches.select(None, &mut flat);
        caches.insert(PC, &region);
        assert!(!holds(&caches, PC));
        select(&mut caches, KERNEL, 0, 1);
        caches.insert(PC, &region);
        caches.select(None, &mut flat);
        assert!(!holds(&caches, PC));
    }

    /// The region that is running can lose its entry.
    #[test]
    fn a_displaced_region_lives_until_native_code_is_entered_again() {
        // Guest PCs with this distance have the same index.
        const DISTANCE: u64 = TABLE_SIZE as u64;
        let running = region(true);
        let mut caches = JumpCaches::new();
        select(&mut caches, KERNEL, 0, 1);
        caches.insert(PC, &running);
        let weak = Arc::downgrade(&running);
        drop(running);
        let mut others = Vec::new();
        for number in 1..=WAYS as u64 {
            assert!(holds(&caches, PC), "{number}");
            others.push(PC + number * DISTANCE);
            caches.insert(PC + number * DISTANCE, &region(true));
            assert!(others.iter().all(|other| holds(&caches, *other)));
        }
        assert!(!holds(&caches, PC));
        assert!(weak.upgrade().is_some());
        select(&mut caches, KERNEL, 0, 1);
        assert!(weak.upgrade().is_none());
    }

    /// Whether the current cache still has the return entry that native code has
    /// left in it.
    fn has_returns(caches: &JumpCaches) -> bool {
        !caches.caches[caches.current].returns.are_unused()
    }

    fn leave_return(caches: &mut JumpCaches) {
        let current = caches.current;
        caches.caches[current].returns.set_for_test(3, PC + 5);
    }

    /// A return entry is usable as long as the region with its call exists.
    #[test]
    fn return_entries_go_with_the_regions_that_made_them() {
        let running = region(true);
        let mut caches = JumpCaches::new();
        select(&mut caches, KERNEL, 0, 1);
        caches.enter(Some((PC, &running)));
        leave_return(&mut caches);
        select(&mut caches, KERNEL, 0, 1);
        assert!(has_returns(&caches), "the jump cache has the region");

        // Nothing keeps the code of these alive.
        for region in [None, Some((PC, &region(true)))] {
            caches.enter(region);
            leave_return(&mut caches);
            select(&mut caches, KERNEL, 0, 1);
            assert!(!has_returns(&caches));
            caches.enter(Some((PC, &running)));
            leave_return(&mut caches);
            select(&mut caches, KERNEL, 0, 1);
            assert!(has_returns(&caches));
        }

        // The region loses its last entry while native code is running.
        for number in 1..=WAYS as u64 {
            let guest_pc = PC + number * TABLE_SIZE as u64;
            caches.insert(guest_pc, &region(true));
            assert!(has_returns(&caches), "{number}");
        }
        assert!(!holds(&caches, PC));
        select(&mut caches, KERNEL, 0, 1);
        assert!(!has_returns(&caches));
    }

    /// Code behind a call is only right in an environment that has the code of all
    /// regions.
    #[test]
    fn return_entries_survive_with_all_regions() {
        let (local, global) = (region(false), region(true));
        let mut caches = JumpCaches::new();
        select(&mut caches, KERNEL, 0x1000, 1);
        caches.enter(Some((PC, &global)));
        leave_return(&mut caches);
        // Another address space uses the same cache.
        caches.switch(epoch(KERNEL, 0x2000, 2), &mut flat);
        assert!(holds(&caches, PC) && has_returns(&caches));

        // A local region returns only with its address space, and if it is where
        // it was.
        caches.insert(PC + 8, &local);
        caches.switch(epoch(KERNEL, 0x2000, 3), &mut flat);
        assert!(holds(&caches, PC + 8) && has_returns(&caches));
        caches.switch(epoch(KERNEL, 0x2000, 4), &mut moved);
        assert!(holds(&caches, PC) && !holds(&caches, PC + 8) && !has_returns(&caches));
        leave_return(&mut caches);
        caches.insert(PC + 8, &local);
        caches.switch(epoch(KERNEL, 0x1000, 5), &mut flat);
        assert!(!holds(&caches, PC + 8) && !has_returns(&caches));

        // Nothing tells where the code of a region without an entry is.
        leave_return(&mut caches);
        caches.enter(None);
        caches.switch(epoch(KERNEL, 0x2000, 6), &mut flat);
        assert!(holds(&caches, PC) && !has_returns(&caches));
    }

    #[test]
    fn modes_have_separate_return_entries() {
        let region = region(true);
        let mut caches = JumpCaches::new();
        select(&mut caches, KERNEL, 0x2000, 2);
        caches.enter(Some((PC, &region)));
        leave_return(&mut caches);
        let kernel = caches.return_table();
        caches.switch(epoch(USER, 0x2000, 2), &mut flat);
        assert!(!has_returns(&caches));
        assert_ne!(caches.return_table(), kernel);
        caches.switch(epoch(KERNEL, 0x2000, 2), &mut flat);
        assert!(has_returns(&caches));
        assert_eq!(caches.return_table(), kernel);
    }
}
