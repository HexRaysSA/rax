//! Per-hart ownership of compiled code: lookup by guest PC, hotness, and the
//! guest pages whose modification makes code stale.

use std::sync::Arc;

use rax_core::stops::{RunStops, StopRanges};
use rax_model_riscv::Insn;
use rax_smir::abi::riscv::RvChainEntry;
use rax_smir::abi::riscv::address_space::RvAddressSpace;
use rax_smir::abi::riscv::registers::RiscVGuestRegs;
use rax_smir::optimize::OptLevel;
use rax_smir::runtime::arrivals::ArrivalTable;
use rax_smir::runtime::distances::ExpectedDistances;
use rax_smir::runtime::page_changes::CHANGES_PER_REPORT;

use super::calls::is_return;
use super::chains::ChainTable;
use super::executed::Executed;
use super::hash::{NumberMap, NumberSet};
use super::region::{Region, RegionCompiler};
use super::source::granules;
use super::spaces::AddressSpaces;
use super::tlb::{DataTlbs, LargePages, MappedPage, PAGE_OFFSET, PAGE_SIZE};

/// Regions above this number are dropped together.
const MAX_REGIONS: usize = 4096;
const MAX_SINGLES: usize = 1024;
/// Sets of the table that counts arrivals. Bits 9:1 of the PC select the set.
const HOT_SETS: usize = 512;
/// Addresses that one set counts at the same time.
const HOT_WAYS: usize = 4;
const DECODED_VECTORS: usize = 256;
/// Limit of [`ExpectedDistances`]. A tree of 50 scattered pages gains 5 % although
/// it has a mistake in fewer than 64 instructions, and a hash table with more of
/// them stays the same.
const INSNS_PER_MISTAKE: u64 = 32;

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
    /// Those of them that generated code called for or left to the runtime. They
    /// were neither fetched nor decoded again, and native execution went on
    /// after them.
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

/// Virtual pages of the code that the chain table refers to.
#[derive(Default)]
struct FetchedPages {
    /// The chain table has no usable entries of earlier generations.
    generation: u64,
    pages: NumberSet<u64>,
    large_pages: LargePages,
}

impl FetchedPages {
    fn insert(&mut self, generation: u64, pages: impl Iterator<Item = MappedPage>) {
        if self.generation != generation {
            self.generation = generation;
            self.pages.clear();
            self.large_pages.clear();
        }
        for page in pages {
            self.pages.insert(page.address);
            self.large_pages.insert(page);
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
    pub(super) singles: NumberMap<SingleKey, Option<Box<Region>>>,
    pub(super) regions: NumberMap<RegionKey, Box<Region>>,
    /// PCs at which `regions` start, and some of removed regions.
    entries: NumberSet<u64>,
    pub(super) compiler: Option<RegionCompiler>,
    chains: ChainTable,
    pub(super) spaces: AddressSpaces,
    fetched: FetchedPages,
    /// The most recent address of a set comes first.
    hot: Vec<[HotSlot; HOT_WAYS]>,
    pub(super) executed: Executed,
    code_pages: NumberMap<u64, CodePage>,
    /// Bit `(page >> 12) % 4096` is set for every page in `code_pages`.
    code_filter: Box<[u64; 64]>,
    /// The memory reports no writes to some of the pages in `code_pages`, because
    /// it gives no host address for them.
    has_unwatched_code: bool,
    /// Watched host pages of dropped regions.
    released: Vec<usize>,
    /// Changes whenever the regions found through any translation may not be
    /// entered without a new check.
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
    /// The instruction at the PC, before which the last native code left for the
    /// runtime to execute it.
    pub(super) left: Option<Insn>,
    /// Instructions that native code executed since the last sample.
    pub(super) unsampled: u64,
    /// How well the host addresses of loads can be expected.
    pub(super) distances: ExpectedDistances,
    /// The integer registers at PCs that can get a region soon.
    pub(super) arrivals: ArrivalTable<32>,
    /// The part of `stops` that does not change from run to run.
    lasting_stops: RunStops,
    /// PCs of instructions that are never part of a region.
    stops: Arc<StopRanges>,
    pub(super) stats: RiscVJitStats,
}

impl Default for RiscVJitCache {
    fn default() -> Self {
        Self {
            singles: NumberMap::default(),
            regions: NumberMap::default(),
            entries: NumberSet::default(),
            compiler: None,
            chains: ChainTable::default(),
            spaces: AddressSpaces::default(),
            fetched: FetchedPages::default(),
            hot: vec![Default::default(); HOT_SETS],
            executed: Executed::default(),
            code_pages: NumberMap::default(),
            code_filter: Box::new([0; 64]),
            has_unwatched_code: false,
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
            left: None,
            unsampled: 0,
            distances: ExpectedDistances::new(INSNS_PER_MISTAKE),
            arrivals: ArrivalTable::default(),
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
        self.renew_contexts();
        self.code_generation += 1;
    }

    /// Let every exit look its region up again.
    fn renew_contexts(&mut self) {
        self.generation += 1;
        self.spaces.renew_all();
    }

    /// Drop every translation: data entries, and the pages of the regions. The
    /// embedder can have changed where the addresses of the memory lead, so that
    /// this includes accesses without page tables.
    pub(crate) fn invalidate_translations(&mut self) {
        self.renew_contexts();
        self.tlbs.flush();
    }

    /// Drop everything that comes from page tables.
    fn invalidate_page_tables(&mut self) {
        self.generation += 1;
        self.spaces.renew_translated();
        self.tlbs.flush_translated();
    }

    /// Drop the translations that an SFENCE.VMA with these operands fences. With
    /// an address, it covers only the leaf page table entry of that address, and
    /// with an address space identifier only the entries of that address space
    /// that are not global (Privileged ISA, "Supervisor Memory-Management Fence
    /// Instruction").
    pub(crate) fn fence_translations(&mut self, address: Option<u64>, asid: Option<u16>) {
        match (address, asid) {
            (None, None) => self.invalidate_page_tables(),
            (None, Some(asid)) => self.invalidate_space(asid),
            (Some(address), _) => self.invalidate_address(address, asid),
        }
    }

    /// Drop what depends on the page table entry for `address`: in any address
    /// space, or only in those with the identifier `asid` and only if others do
    /// not have it.
    fn invalidate_address(&mut self, address: u64, asid: Option<u16>) {
        self.tlbs.flush_address(address, asid);
        if !self.fetched.contains(self.generation, address) {
            return;
        }
        match asid {
            Some(asid) => self.spaces.renew_identifier(asid),
            None => {
                self.generation += 1;
                self.spaces.renew_translated();
            }
        }
    }

    /// Drop the translations that only the address spaces with the identifier
    /// `asid` have.
    fn invalidate_space(&mut self, asid: u16) {
        self.tlbs.flush_space(asid);
        self.spaces.renew_identifier(asid);
    }

    pub(super) fn stats(&self) -> RiscVJitStats {
        RiscVJitStats {
            cache_entries: self.singles.len() + self.regions.len(),
            ..self.stats
        }
    }

    /// The entry for `satp` in the table of address spaces, with the access rules
    /// `rules`.
    pub(super) fn address_space(&mut self, satp: u64, rules: u64) -> &RvAddressSpace {
        self.spaces.provide(satp, rules, &mut self.tlbs)
    }

    pub(super) fn chain_table(&self) -> u64 {
        self.chains.address()
    }

    /// The region that a chained exit to `pc` would enter.
    pub(super) fn chained(&self, pc: u64, context: u64) -> Option<*const Region> {
        let entry = self.chains.get(pc, context)?;
        let is_reachable =
            entry.context == context || entry.context == self.spaces.global_context_of(context);
        is_reachable.then(|| region_of(entry))
    }

    pub(super) fn region(&self, key: &RegionKey) -> Option<&Region> {
        self.regions.get(key).map(Box::as_ref)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    /// Let chained exits in `context` enter the region with `key`, whose code was
    /// found through the translations of `pages`. If every address space has
    /// these, exits of the same mode in other ones may enter it as well.
    /// Supervisor code of a single address space gets a context of its own, so
    /// that `context` can be an old one afterwards.
    pub(super) fn chain(
        &mut self,
        key: &RegionKey,
        context: u64,
        pages: impl Iterator<Item = MappedPage> + Clone,
    ) -> Option<&RvChainEntry> {
        self.fetched.insert(self.generation, pages.clone());
        let mut sharing = pages.map(|page| page.is_global);
        let is_global = sharing.next() == Some(true) && sharing.all(|is_global| is_global);
        let context = if is_global {
            self.spaces.shared_context(context)
        } else {
            self.spaces.separate_context(context)
        };
        let region: *const Region = self.regions.get(key)?.as_ref();
        // SAFETY: The region is owned by `self.regions`.
        let code = unsafe { &(*region).code }.entry_address();
        let entry = RvChainEntry {
            pc: key.pc,
            context,
            code,
            region: region as usize as u64,
        };
        Some(self.chains.insert(entry))
    }

    /// Take one region that is not to be entered again.
    pub(super) fn remove(&mut self, key: &RegionKey) -> Option<Box<Region>> {
        let region = self.regions.remove(key)?;
        self.unchain(key.pc, &region);
        Some(region)
    }

    /// Make the next exit to `region` at `pc` return to the runtime.
    pub(super) fn unchain(&mut self, pc: u64, region: &Region) {
        let region = &raw const *region as usize as u64;
        // No exit has the context of an entry elsewhere.
        for context in self.spaces.contexts() {
            self.chains.remove(pc, context, region);
        }
    }

    /// Whether another region has to displace all others.
    pub(super) fn is_full(&self) -> bool {
        self.regions.len() >= MAX_REGIONS
    }

    /// Look at the loads that expected a wrong host address, which native code has
    /// counted up to the instruction `instret`. After too many of them, the hart
    /// compiles its regions again when it reaches them.
    pub(super) fn look_at_distances(&mut self, instret: u64) {
        let Some(registers) = &mut self.registers else {
            return;
        };
        if registers.distance_mistakes < ExpectedDistances::MISTAKES_PER_REPORT {
            return;
        }
        let mistakes = std::mem::take(&mut registers.distance_mistakes);
        if self.distances.report(mistakes, instret) {
            for region in self.regions.values() {
                region.outdate();
            }
            // Chained exits would still enter them.
            self.renew_contexts();
        }
    }

    /// Look at the accesses that changed the page of their base register, which native
    /// code has counted up to the instruction `instret`. The hart compiles the regions
    /// with too many of them again when it reaches them.
    #[inline]
    pub(super) fn look_at_page_changes(&mut self, instret: u64) {
        let Some(registers) = &mut self.registers else {
            return;
        };
        // Native code goes on counting after its report.
        let changes = CHANGES_PER_REPORT.wrapping_sub(registers.page_changes_left);
        if changes >= CHANGES_PER_REPORT {
            registers.page_changes_left = CHANGES_PER_REPORT;
            let access = registers.page_change_pc;
            self.take_page_report(access, changes, instret);
        }
    }

    #[cold]
    fn take_page_report(&mut self, access: u64, changes: u64, instret: u64) {
        let Some(compiler) = &mut self.compiler else {
            return;
        };
        let compared = self
            .regions
            .values()
            .map(|region| &region.code.compared_pages);
        let scattered = &mut compiler.scattered;
        if !scattered.report(access, changes, instret, compared) {
            return;
        }
        for region in self.regions.values() {
            if region.code.compared_pages.has(access) {
                region.outdate();
            }
        }
        // Chained exits would still enter them.
        self.renew_contexts();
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
        self.has_unwatched_code = false;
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

    /// Whether the chain table last referred to a region at `pc` in `context` or
    /// in an earlier one of the address space. The region probably still exists.
    pub(super) fn was_chained(&self, pc: u64, context: u64) -> bool {
        self.chains.get(pc, context).is_some()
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

    /// Record the host address at which the memory watches `page`, or 0 if it
    /// does not.
    pub(super) fn set_watched(&mut self, page: u64, host: usize) {
        self.has_unwatched_code |= host == 0;
        if let Some(entry) = self.code_pages.get_mut(&page) {
            entry.watched = host;
        }
    }

    pub(super) fn has_unwatched_code(&self) -> bool {
        self.has_unwatched_code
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

/// The region of an entry of the chain table that exits can use.
pub(super) fn region_of(entry: &RvChainEntry) -> *const Region {
    entry.region as usize as *const Region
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
    fn address_and_space_fences_keep_unrelated_contexts() {
        let pages = [(0x1_0000, 12), (0x4000_0000, 21)].map(|(address, size_log2)| MappedPage {
            address,
            size_log2,
            is_global: false,
        });
        let context = |cache: &mut RiscVJitCache, asid: u64| {
            let entry = cache.address_space(8 << 60 | asid << 44, 0);
            entry.user.chain_context
        };
        let key = RegionKey::new(0x1_0000, 0x8000_0000, OptLevel::O2);
        let mut cache = RiscVJitCache::default();
        let [first, second] = [1, 2].map(|asid| context(&mut cache, asid));
        cache.chain(&key, first, pages.into_iter());

        cache.invalidate_address(0x1_1000, None);
        cache.invalidate_address(0x4020_0000, None);
        cache.invalidate_address(0x1_0000, Some(3));
        assert_eq!(context(&mut cache, 1), first);
        cache.invalidate_address(0x1_0000, Some(1));
        assert_ne!(context(&mut cache, 1), first);
        assert_eq!(context(&mut cache, 2), second);
        for address in [0x1_0ffe, 0x401f_ffff] {
            let before = context(&mut cache, 1);
            cache.chain(&key, before, pages.into_iter());
            cache.invalidate_address(address, None);
            assert_ne!(context(&mut cache, 1), before, "{address:#x}");
        }

        let [before, other] = [1, 2].map(|asid| context(&mut cache, asid));
        assert_ne!(other, second);
        cache.invalidate_space(1);
        assert_ne!(context(&mut cache, 1), before);
        assert_eq!(context(&mut cache, 2), other);
    }
}
