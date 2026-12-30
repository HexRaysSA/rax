//! Per-hart ownership of compiled code: lookup by guest PC, hotness, and the
//! guest pages whose modification makes code stale.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use rax_core::stops::{RunStops, StopRanges};
use rax_model_riscv::Insn;
use rax_smir::abi::riscv::RvChainEntry;
use rax_smir::abi::riscv::registers::RiscVGuestRegs;
use rax_smir::optimize::OptLevel;

use super::calls::is_return;
use super::chains::ChainTable;
use super::executed::Executed;
use super::region::{Region, RegionCompiler};
use super::source::granules;
use super::tlb::{DataTlbs, LargePages, MappedPage, PAGE_OFFSET, PAGE_SIZE};
use crate::memory::Sv39;

/// Regions above this number are dropped together.
const MAX_REGIONS: usize = 4096;
const MAX_SINGLES: usize = 1024;
/// Fetch address spaces that keep distinct chain contexts.
const MAX_SPACES: usize = 64;
/// Sets of the table that counts arrivals. Bits 9:1 of the PC select the set.
const HOT_SETS: usize = 512;
/// Addresses that one set counts at the same time.
const HOT_WAYS: usize = 4;
const DECODED_VECTORS: usize = 256;

/// Observable activity of the RISC-V JIT.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RiscVJitStats {
    /// Compiled regions and single instructions that are kept.
    pub cache_entries: usize,
    /// Lookups that found compiled code.
    pub cache_hits: u64,
    /// Lookups that added compiled code to the hart.
    pub cache_misses: u64,
    /// Those of them that compiled it. The others found the code of another
    /// hart.
    pub compilations: u64,
    /// Entries into native code. One entry can run many regions.
    pub native_executions: u64,
    /// Instructions that direct execution performed instead of generated code,
    /// after a step of the interpreter or a call from generated code.
    pub interpreter_fallbacks: u64,
    /// Those of them that generated code called for. They were neither fetched
    /// nor decoded again, and native execution went on after them.
    pub runtime_instructions: u64,
}

/// Identity of code that `RiscVCpu::step_jit` compiled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct SingleKey {
    pub pc: u64,
    pub raw: u32,
    pub length: u8,
    pub level: u8,
}

impl SingleKey {
    pub fn new(pc: u64, insn: &Insn, level: OptLevel) -> Self {
        Self {
            pc,
            raw: insn.raw,
            length: insn.len,
            level: level_code(level),
        }
    }
}

/// Identity of a region. The generated code depends only on virtual addresses,
/// so address spaces that map the same code at the same PC share it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct RegionKey {
    pub pc: u64,
    pub physical: u64,
    pub level: u8,
}

impl RegionKey {
    pub fn new(pc: u64, physical: u64, level: OptLevel) -> Self {
        Self {
            pc,
            physical,
            level: level_code(level),
        }
    }
}

fn level_code(level: OptLevel) -> u8 {
    match level {
        OptLevel::O0 => 0,
        OptLevel::O1 => 1,
        OptLevel::O2 => 2,
    }
}

#[derive(Clone, Copy, Default)]
struct HotSlot {
    pc: u64,
    arrivals: u32,
}

/// Compiled instructions within one physical page.
struct CodePage {
    /// One bit for each 64 bytes that hold compiled instructions.
    granules: u64,
    /// Host address given to `Memory::watch_code_page`, or zero.
    watched: usize,
}

/// Address space of a chain context.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FetchSpace {
    /// `None` stands for untranslated addresses.
    Known(Option<Sv39>),
    /// The translations changed, so no exit may use the context again.
    Forgotten,
}

/// Virtual pages of the code that the chain table refers to.
#[derive(Default)]
struct FetchedPages {
    /// The chain table has no usable entries of earlier generations.
    generation: u64,
    pages: HashSet<u64>,
    large_pages: LargePages,
}

impl FetchedPages {
    fn insert(&mut self, generation: u64, pages: &[MappedPage]) {
        if self.generation != generation {
            self.generation = generation;
            self.pages.clear();
            self.large_pages.clear();
        }
        for page in pages {
            self.pages.insert(page.address);
            self.large_pages.insert(*page);
        }
    }

    /// Whether code was found through the page table entry for `address`.
    fn contains(&self, generation: u64, address: u64) -> bool {
        self.generation == generation
            && (self.pages.contains(&(address & !PAGE_OFFSET))
                || self.large_pages.contains(address))
    }
}

/// Native code of one hart and what is needed to run it.
pub(crate) struct RiscVJitCache {
    pub(super) singles: HashMap<SingleKey, Option<Box<Region>>>,
    regions: HashMap<RegionKey, Box<Region>>,
    /// PCs at which `regions` start, and some of removed regions.
    entries: HashSet<u64>,
    pub(super) compiler: Option<RegionCompiler>,
    chains: ChainTable,
    /// Fetch translations in use. The position is part of a chain context.
    spaces: Vec<FetchSpace>,
    fetched: FetchedPages,
    /// The most recent address of a set comes first.
    hot: Vec<[HotSlot; HOT_WAYS]>,
    pub(super) executed: Executed,
    code_pages: HashMap<u64, CodePage>,
    /// Bit `(page >> 12) % 4096` is set for every page in `code_pages`.
    code_filter: Box<[u64; 64]>,
    /// Watched host pages of dropped regions.
    released: Vec<usize>,
    /// Changes whenever a region may not be entered without a new check.
    generation: u64,
    /// Changes whenever instruction bytes may differ from a region's source.
    pub(super) code_generation: u64,
    /// `Memory::code_epoch` that `code_generation` accounts for.
    pub(super) code_epoch: u64,
    pub(super) tlbs: DataTlbs,
    vectors: Vec<Option<(u32, Insn)>>,
    pub(super) registers: Option<Box<RiscVGuestRegs>>,
    /// Last PC that had no native code, and how many PCs after it were not
    /// looked up because execution was sequential.
    pub(super) declined: Option<u64>,
    pub(super) skipped: u32,
    /// Whether the last native code ended because of its budget.
    pub(super) resumes: bool,
    /// PC of an instruction that a slice left to the interpreter.
    pub(super) interpret_next: Option<u64>,
    /// Instructions that native code executed since the last sample.
    pub(super) unsampled: u64,
    /// The part of `stops` that does not change from run to run.
    lasting_stops: RunStops,
    /// PCs of instructions that are never part of a region.
    stops: Arc<StopRanges>,
    pub(super) stats: RiscVJitStats,
}

impl Default for RiscVJitCache {
    fn default() -> Self {
        Self {
            singles: HashMap::new(),
            regions: HashMap::new(),
            entries: HashSet::new(),
            compiler: None,
            chains: ChainTable::default(),
            spaces: Vec::new(),
            fetched: FetchedPages::default(),
            hot: vec![Default::default(); HOT_SETS],
            executed: Executed::default(),
            code_pages: HashMap::new(),
            code_filter: Box::new([0; 64]),
            released: Vec::new(),
            generation: 1,
            code_generation: 1,
            code_epoch: 0,
            tlbs: DataTlbs::default(),
            vectors: vec![None; DECODED_VECTORS],
            registers: None,
            declined: None,
            skipped: 0,
            resumes: false,
            interpret_next: None,
            unsampled: 0,
            lasting_stops: RunStops::default(),
            stops: Arc::default(),
            stats: RiscVJitStats::default(),
        }
    }
}

impl RiscVJitCache {
    /// Drop all native code and reset the counters. Must not be called while
    /// native code runs.
    pub(crate) fn clear(&mut self) {
        let mut released = std::mem::take(&mut self.released);
        released.extend(self.code_pages.values().map(|page| page.watched));
        released.retain(|&host| host != 0);
        *self = Self {
            released,
            // Contexts of the dropped regions stay unused.
            generation: self.generation + 1,
            code_generation: self.code_generation + 1,
            code_epoch: self.code_epoch,
            lasting_stops: std::mem::take(&mut self.lasting_stops),
            stops: self.stops.clone(),
            ..Self::default()
        };
    }

    /// Keep the instructions at `stops` out of every region. Another set than the
    /// current one drops all native code and the stop of
    /// [`set_stop`](Self::set_stop). Must not be called while native code runs.
    pub(super) fn set_stops(&mut self, stops: &Arc<StopRanges>) {
        if self.lasting_stops.ranges() != &**stops {
            self.lasting_stops.set(stops);
            self.stops = Arc::clone(stops);
            self.clear();
        }
    }

    /// Keep also the instruction at `stop` out of every region. Regions without
    /// it stay. Must not be called while native code runs.
    pub(super) fn set_stop(&mut self, stop: Option<u64>) {
        let stops = self.lasting_stops.with(stop);
        if self.stops == stops {
            return;
        }
        self.stops = stops;
        let Some(stop) = stop else {
            return;
        };
        let affected: Vec<_> = self
            .regions
            .iter()
            .filter(|(_, region)| region.code.position(stop).is_some())
            .map(|(key, _)| *key)
            .collect();
        for key in affected {
            self.remove(&key);
        }
    }

    pub(super) fn stops(&self) -> Arc<StopRanges> {
        self.stops.clone()
    }

    /// Whether a run stops in front of the instruction at `pc`.
    #[inline]
    pub(super) fn stops_at(&self, pc: u64) -> bool {
        self.stops.contains(pc)
    }

    /// Require a comparison with memory before a region is entered again.
    /// Native code can be running: its next exit fails to match the chain
    /// table.
    pub(crate) fn invalidate_code(&mut self) {
        self.generation += 1;
        self.code_generation += 1;
    }

    /// Drop every translation: data entries, and the pages of the regions.
    pub(crate) fn invalidate_translations(&mut self) {
        self.generation += 1;
        self.tlbs.flush();
    }

    /// Drop what depends on the page table entry for `address` in any address
    /// space.
    pub(crate) fn invalidate_address(&mut self, address: u64) {
        self.tlbs.flush_address(address);
        if self.fetched.contains(self.generation, address) {
            self.generation += 1;
        }
    }

    /// Drop the translations of the address spaces with the identifier `asid`.
    pub(crate) fn invalidate_space(&mut self, asid: u16) {
        self.tlbs.flush_space(asid);
        for space in &mut self.spaces {
            if matches!(space, FetchSpace::Known(Some(known)) if known.asid() == asid) {
                *space = FetchSpace::Forgotten;
            }
        }
    }

    pub(super) fn stats(&self) -> RiscVJitStats {
        RiscVJitStats {
            cache_entries: self.singles.len() + self.regions.len(),
            ..self.stats
        }
    }

    /// The value of `RiscVGuestRegs::chain_context` for a fetch address space.
    pub(super) fn context(&mut self, space: Option<Sv39>) -> u64 {
        let space = FetchSpace::Known(space);
        let index = match self.spaces.iter().position(|known| *known == space) {
            Some(index) => index,
            None => {
                if self.spaces.len() == MAX_SPACES {
                    self.spaces.clear();
                    self.generation += 1;
                }
                self.spaces.push(space);
                self.spaces.len() - 1
            }
        };
        (self.generation << 16) | (index as u64 + 1)
    }

    pub(super) fn chain_table(&self) -> u64 {
        self.chains.address()
    }

    /// Address of the chain table entry for `pc`.
    pub(super) fn chain_entry(&self, pc: u64) -> Option<u64> {
        self.chains.entry_address(pc)
    }

    /// The region that a chained exit to `pc` would enter.
    pub(super) fn chained(&self, pc: u64, context: u64) -> Option<*const Region> {
        let entry = self.chains.get(pc)?;
        (entry.context == context).then_some(entry.region as usize as *const Region)
    }

    pub(super) fn region(&self, key: &RegionKey) -> Option<&Region> {
        self.regions.get(key).map(Box::as_ref)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    /// Let chained exits in `context` enter `region`, whose code was found
    /// through the translations of `pages`.
    pub(super) fn chain(
        &mut self,
        key: &RegionKey,
        context: u64,
        pages: &[MappedPage],
    ) -> Option<*const Region> {
        self.fetched.insert(self.generation, pages);
        let region: *const Region = self.regions.get(key)?.as_ref();
        // SAFETY: The region is owned by `self.regions`.
        let code = unsafe { &(*region).code }.entry_address();
        self.chains.insert(RvChainEntry {
            pc: key.pc,
            context,
            code,
            region: region as usize as u64,
        });
        Some(region)
    }

    /// Take one region that is not to be entered again.
    pub(super) fn remove(&mut self, key: &RegionKey) -> Option<Box<Region>> {
        let region = self.regions.remove(key)?;
        let address = &raw const *region as usize as u64;
        if (self.chains.get(key.pc)).is_some_and(|entry| entry.region == address) {
            self.chains.remove(key.pc);
        }
        Some(region)
    }

    /// Make the next exit to `pc` return to the runtime.
    pub(super) fn unchain(&mut self, pc: u64) {
        self.chains.remove(pc);
    }

    /// Whether another region has to displace all others.
    pub(super) fn is_full(&self) -> bool {
        self.regions.len() >= MAX_REGIONS
    }

    /// Drop all regions but keep single instructions and counters.
    pub(super) fn drop_regions(&mut self) {
        self.regions.clear();
        self.entries.clear();
        self.chains.clear();
        self.hot.fill(Default::default());
        self.released.extend(
            self.code_pages
                .drain()
                .map(|(_, page)| page.watched)
                .filter(|&host| host != 0),
        );
        self.code_filter.fill(0);
        self.generation += 1;
    }

    pub(super) fn insert(&mut self, key: RegionKey, region: Box<Region>) {
        self.remove(&key);
        self.entries.insert(key.pc);
        self.regions.insert(key, region);
    }

    pub(super) fn insert_single(&mut self, key: SingleKey, region: Option<Box<Region>>) {
        if self.singles.len() >= MAX_SINGLES {
            self.singles.clear();
        }
        self.singles.insert(key, region);
    }

    /// Host pages to report to `Memory::unwatch_code_page`.
    pub(super) fn take_released(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.released)
    }

    /// Count an arrival of `weight` at `pc`, and return the sum of the weights.
    pub(super) fn arrive(&mut self, pc: u64, weight: u32) -> u32 {
        let set = &mut self.hot[(pc >> 1) as usize % HOT_SETS];
        let known = set.iter().position(|slot| slot.pc == pc);
        // A new address displaces the least recent one.
        set[..=known.unwrap_or(HOT_WAYS - 1)].rotate_right(1);
        let slot = &mut set[0];
        if slot.pc != pc {
            *slot = HotSlot { pc, arrivals: 0 };
        }
        slot.arrivals = slot.arrivals.saturating_add(weight);
        slot.arrivals
    }

    /// Note that the interpreter executed the indirect jump `insn` at `pc`, which
    /// went to `target`. The targets of returns follow from the calls.
    pub(crate) fn observe_jump(&mut self, insn: &Insn, pc: u64, target: u64) {
        if !is_return(insn) {
            self.executed.observe_jump(pc, target);
        }
    }

    /// Whether a region at `pc` was compiled, in whatever address space. The
    /// chain table can have lost it to regions with the same index.
    pub(super) fn has_region(&self, pc: u64) -> bool {
        self.entries.contains(&pc)
    }

    /// Whether the chain table last referred to a region at `pc`, in whatever
    /// context. The region probably still exists.
    pub(super) fn was_chained(&self, pc: u64) -> bool {
        self.chains.get(pc).is_some()
    }

    /// Make `pc` cold again, because it could not be compiled.
    pub(super) fn cool(&mut self, pc: u64) {
        self.entries.remove(&pc);
        for slot in &mut self.hot[(pc >> 1) as usize % HOT_SETS] {
            if slot.pc == pc {
                *slot = HotSlot::default();
            }
        }
    }

    /// Record compiled instructions. Returns whether the page had none.
    pub(super) fn add_code(&mut self, physical: u64, size: usize) -> bool {
        let page = physical & !PAGE_OFFSET;
        let (word, bit) = filter_position(page);
        self.code_filter[word] |= bit;
        let mut added = false;
        let entry = self.code_pages.entry(page).or_insert_with(|| {
            added = true;
            CodePage {
                granules: 0,
                watched: 0,
            }
        });
        entry.granules |= granules(physical, size);
        added
    }

    pub(super) fn set_watched(&mut self, page: u64, host: usize) {
        if let Some(entry) = self.code_pages.get_mut(&page) {
            entry.watched = host;
        }
    }

    pub(super) fn is_code_page(&self, page: u64) -> bool {
        let (word, bit) = filter_position(page);
        self.code_filter[word] & bit != 0 && self.code_pages.contains_key(&page)
    }

    /// Whether a store of `size` bytes at `physical` touches compiled
    /// instructions.
    pub(super) fn store_reaches_code(&self, physical: u64, size: usize) -> bool {
        let end = physical.wrapping_add(size.max(1) as u64 - 1);
        let mut start = physical;
        loop {
            let page = start & !PAGE_OFFSET;
            let last = page == end & !PAGE_OFFSET;
            let (word, bit) = filter_position(page);
            if self.code_filter[word] & bit != 0
                && let Some(code) = self.code_pages.get(&page)
            {
                let stop = if last { end } else { page | PAGE_OFFSET };
                if code.granules & granules(start, (stop - start) as usize + 1) != 0 {
                    return true;
                }
            }
            if last {
                return false;
            }
            start = page.wrapping_add(PAGE_SIZE);
        }
    }

    /// Decode a vector instruction, which its helper receives as raw bits.
    pub(super) fn decoded_vector(&mut self, raw: u32, decode: impl FnOnce(u32) -> Insn) -> Insn {
        let hash = raw.wrapping_mul(0x9e37_79b9) >> 24;
        let slot = &mut self.vectors[hash as usize % DECODED_VECTORS];
        match slot {
            Some((known, insn)) if *known == raw => *insn,
            _ => {
                let insn = decode(raw);
                *slot = Some((raw, insn));
                insn
            }
        }
    }
}

fn filter_position(page: u64) -> (usize, u64) {
    let index = (page >> 12) & 0xfff;
    ((index >> 6) as usize, 1 << (index & 63))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stores_reach_code_only_in_compiled_granules() {
        let mut cache = RiscVJitCache::default();
        assert!(!cache.store_reaches_code(0x1000, 8));
        assert!(cache.add_code(0x1fc0, 0x40));
        assert!(!cache.add_code(0x1000, 4));
        assert!(cache.store_reaches_code(0x103f, 1));
        assert!(!cache.store_reaches_code(0x1040, 0x1fc0 - 0x1040));
        assert!(cache.store_reaches_code(0x0fff, 2));
        assert!(cache.store_reaches_code(0x1fbf, 2));
        assert!(!cache.store_reaches_code(0x2000, 8));
        // Same filter bit, other page.
        assert!(!cache.store_reaches_code(0x100_1000, 8));
        assert!(cache.is_code_page(0x1000) && !cache.is_code_page(0x100_1000));
    }

    #[test]
    fn contexts_differ_by_space_and_by_generation() {
        let mut cache = RiscVJitCache::default();
        let bare = cache.context(None);
        let space = |root| Some(Sv39::for_test(root, rax_model_riscv::Priv::User));
        let first = cache.context(space(1));
        assert_ne!(bare, first);
        assert_eq!(cache.context(None), bare);
        cache.invalidate_code();
        assert_ne!(cache.context(None), bare);
        let current = cache.context(space(1));
        for root in 2..=MAX_SPACES as u64 {
            assert_ne!(cache.context(space(root)), current);
        }
        // The full table was dropped, which also changes the generation.
        assert_ne!(cache.context(space(1)), current);
    }

    #[test]
    fn address_and_space_fences_keep_unrelated_contexts() {
        let page = |address, size_log2| MappedPage { address, size_log2 };
        let space = |asid: u64| Some(Sv39::for_test(asid << 44, rax_model_riscv::Priv::User));
        let key = RegionKey::new(0x1_0000, 0x8000_0000, OptLevel::O2);
        let mut cache = RiscVJitCache::default();
        let [first, second] = [1, 2].map(|asid| cache.context(space(asid)));
        cache.chain(&key, first, &[page(0x1_0000, 12), page(0x4000_0000, 21)]);

        cache.invalidate_address(0x1_1000);
        cache.invalidate_address(0x4020_0000);
        assert_eq!(cache.context(space(1)), first);
        for address in [0x1_0ffe, 0x401f_ffff] {
            let before = cache.context(space(1));
            cache.chain(&key, before, &[page(0x1_0000, 12), page(0x4000_0000, 21)]);
            cache.invalidate_address(address);
            assert_ne!(cache.context(space(1)), before, "{address:#x}");
        }

        let [before, other] = [1, 2].map(|asid| cache.context(space(asid)));
        assert_ne!(other, second);
        cache.invalidate_space(1);
        assert_ne!(cache.context(space(1)), before);
        assert_eq!(cache.context(space(2)), other);
    }
}
