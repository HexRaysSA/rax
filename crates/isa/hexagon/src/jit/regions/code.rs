//! Guest code of the regions. A region runs only if its words are the ones
//! that the vCPU would fetch.
use super::*;
use crate::hardware::icache::{InstructionLine, InstructionPage};
use rax_core::guest::{Endianness, HexagonIsa};

/// Failed checks in a row before a region with missing lines or translations
/// is dropped. A smaller region may do without them.
const ABSENT: u8 = 32;

/// Page with instructions of a region.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Page {
    pub(super) address: u32,
    pub(super) host: usize,
    /// `CodePage::version` when the instructions were equal to the page.
    pub(super) version: u64,
}

impl Page {
    pub(super) fn new(address: u32, host: usize) -> Self {
        Self {
            address,
            host,
            version: 0,
        }
    }
}

/// Host page with compiled code. The regions of a page have many words in
/// common, so the whole page is compared once instead of each region.
pub(super) struct CodePage {
    /// Regions with a packet in the page.
    pub(super) regions: u32,
    /// Stores to the page that were counted so far.
    pub(super) writes: u64,
    /// Contents of the page when it was read last, and a number that changes
    /// with them.
    contents: Box<[u64; PAGE as usize / 8]>,
    pub(super) version: u64,
    /// The count of stores to the page and the slice at that time.
    read: Option<(u64, u64)>,
    /// One bit for each word that was an instruction of a region.
    code: [u64; PAGE as usize / 4 / 64],
}

impl CodePage {
    pub(super) fn new(writes: u64) -> Self {
        Self {
            regions: 0,
            writes,
            contents: Box::new([0; PAGE as usize / 8]),
            version: 1,
            read: None,
            code: [0; PAGE as usize / 4 / 64],
        }
    }

    /// Whether the word with this index in the page was compiled.
    pub(super) fn has_code(&self, index: usize) -> bool {
        self.code[index / 64] & 1 << (index % 64) != 0
    }

    pub(super) fn add_code(&mut self, index: usize) {
        self.code[index / 64] |= 1 << (index % 64);
    }

    /// Read the page again before its contents are compared, although no
    /// store to it was counted.
    pub(super) fn forget_contents(&mut self) {
        self.read = None;
    }

    /// Read the page at `host` unless this was done at the same time.
    ///
    /// # Safety
    /// The page is in readable RAM, which stays allocated during the call.
    pub(super) unsafe fn read(&mut self, host: usize, time: (u64, u64)) {
        if self.read.replace(time) == Some(time) {
            return;
        }
        let memory = |index: usize| {
            // SAFETY: The caller guarantees the extent of the page. Other
            // threads store to it like the relaxed atomics of this crate.
            unsafe { atomic_ram::read_u64_le_relaxed_ptr((host + 8 * index) as *const u8) }
        };
        let cells = self.contents.iter().enumerate();
        let changes = cells.fold(0, |changes, (index, cell)| changes | cell ^ memory(index));
        if changes != 0 {
            *self.contents = std::array::from_fn(memory);
            self.version += 1;
        }
    }

    /// Whether these instructions are in the page as it was read last.
    fn contains(&self, run: &Run) -> bool {
        let first = (run.address % PAGE) as usize / 4;
        run.words.iter().enumerate().all(|(index, &word)| {
            let index = first + index;
            word == (self.contents[index / 2] >> (32 * (index % 2))) as u32
        })
    }
}

pub(super) struct Compiled {
    pub(super) region: Region,
    /// The region has HVX packets.
    pub(super) vector: bool,
    /// The region is one of `Regions::tails`.
    pub(super) tail: bool,
    pub(super) pages: Vec<Page>,
    /// What the vCPU does with each packet that stops the region.
    pub(super) services: Box<[Option<Service>]>,
    runs: Vec<Run>,
    /// The generation of each space for which the code is known to be current.
    generations: [u64; SPACES],
    /// The Monitor's instruction cache had all lines in this state of it.
    pub(super) cached: Option<Lines>,
    absent: u8,
}

/// Whether a region matches the guest code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Check {
    Current,
    /// A fetch would raise an exception or fill a line of the instruction
    /// cache. The region may be current afterwards.
    Absent,
    Changed,
}

impl Compiled {
    /// `endian` is the order of the bytes of an instruction word in memory.
    pub(super) fn new(
        region: Region,
        pages: Vec<Page>,
        isa: HexagonIsa,
        endian: Endianness,
    ) -> Self {
        let services = region
            .packets()
            .map(|(_, words)| Service::of_packet(words, isa));
        let mut compiled = Self {
            vector: (0..region.packets().count()).any(|index| region.vector(index)),
            services: services.collect(),
            region,
            tail: false,
            pages,
            runs: Vec::new(),
            generations: [0; SPACES],
            cached: None,
            absent: 0,
        };
        compiled.runs = compiled.runs(endian);
        compiled
    }

    /// Host address of the page with a packet of the region.
    pub(super) fn host(&self, pc: u32) -> usize {
        self.pages
            .iter()
            .find(|page| page.address == pc & !(PAGE - 1))
            .expect("page of a region word")
            .host
    }

    /// Addresses and values of all instruction words.
    pub(super) fn words(&self) -> impl Iterator<Item = (u32, u32)> {
        self.region.packets().flat_map(|(pc, words)| {
            let words = words.iter().flatten().enumerate();
            words.map(move |(index, &word)| (pc.wrapping_add(4 * index as u32), word))
        })
    }

    /// The instructions in runs that are contiguous in a page.
    fn runs(&self, endian: Endianness) -> Vec<Run> {
        let mut words: Vec<_> = self.words().collect();
        words.sort_unstable();
        words.dedup();
        let mut runs: Vec<Run> = Vec::new();
        for (address, word) in words {
            let word = match endian {
                Endianness::Little => word,
                Endianness::Big => word.swap_bytes(),
            };
            match runs.last_mut() {
                Some(run)
                    if address % PAGE != 0
                        && address == run.address.wrapping_add(4 * run.words.len() as u32) =>
                {
                    run.words.push(word);
                }
                _ => runs.push(Run {
                    address,
                    words: vec![word],
                }),
            }
        }
        runs
    }

    /// Whether all instructions in one of the pages are equal to `contents`.
    fn equals(&self, page: Page, contents: &CodePage) -> bool {
        let mut runs = self.runs.iter();
        runs.all(|run| run.address & !(PAGE - 1) != page.address || contents.contains(run))
    }
}

/// Contiguous instructions of a region in one page. The words have the value
/// that a little-endian load has.
struct Run {
    address: u32,
    words: Vec<u32>,
}

impl Regions {
    /// A page with compiled code as it is now.
    pub(super) fn read_code_page(&mut self, host: usize) -> &CodePage {
        // Read the count before the words that it covers.
        let time = (self.directory.page_write_epoch(host), self.slice);
        let page = self.pages.get_mut(&host).expect("page of a region");
        // SAFETY: `HexagonVcpu::code_page` found the page in readable RAM,
        // which the vCPU keeps alive.
        unsafe { page.read(host, time) };
        page
    }
}

impl HexagonVcpu {
    /// Version of the instruction cache of a Monitor processor. Code in
    /// memory changes with the stores to its page.
    pub(super) fn instruction_cache_version(&self) -> u64 {
        self.hardware().map_or(0, |hw| hw.table_versions()[1])
    }

    /// Compile the region at `pc`, or a tail with this number of packets.
    pub(super) fn compile_region(
        &mut self,
        regions: &mut Regions,
        pc: u32,
        tail: Option<usize>,
    ) -> Option<Compiled> {
        let known = self.jit.region_options;
        let options = Options {
            packets: tail.unwrap_or(known.packets),
            single: tail.is_some() || self.jit.verify && !regions.shared,
            ordered: regions.shared,
            big_endian: self.endian == Endianness::Big,
            system: self.region_system(),
            ..known
        };
        let registers = self.regs.clone();
        let isa = self._isa;
        // `insert` gives the region this index.
        const { assert!(CAPACITY <= 1 << u16::BITS) };
        let identity = regions.compiled.len() as u16;
        let stops = Arc::clone(&self.jit.stops);
        let fetch = &mut |pc: u32| {
            let is_stop = stops.contains(pc.into());
            (!is_stop).then(|| self.packet_at(pc)).flatten()
        };
        let region = Region::compile(isa, pc, &registers, options, identity, fetch)?;
        let mut pages: Vec<Page> = Vec::new();
        for (pc, words) in region.packets() {
            for index in 0..words.iter().flatten().count() as u32 {
                let address = pc.wrapping_add(4 * index) & !(PAGE - 1);
                if pages.iter().all(|page| page.address != address) {
                    pages.push(Page::new(address, self.code_page(address, regions)?));
                }
            }
        }
        let compiled = Compiled::new(region, pages, isa, self.endian);
        Some(Compiled {
            tail: tail.is_some(),
            ..compiled
        })
    }

    /// Words of the packet at `pc`, or None if they cannot be fetched.
    pub(super) fn packet_at(&mut self, pc: u32) -> Option<[Option<u32>; 4]> {
        // A jump through a register can go to any address. The vCPU raises
        // the exception.
        if !pc.is_multiple_of(4) {
            return None;
        }
        let mut words = [None; 4];
        for (index, slot) in words.iter_mut().enumerate() {
            let address = pc.wrapping_add(4 * index as u32);
            let word = match self.hardware() {
                Some(hw) => {
                    let page = hw.instruction_page(address)?;
                    let (line, _) = self.monitor_line(address, &page)?;
                    line[(address / 4 % 8) as usize]
                }
                None => self.fetch_word(address).ok()?,
            };
            *slot = Some(word);
            if matches!((word >> 14) & 3, 0 | 3) {
                return Some(words);
            }
        }
        None
    }

    /// Words that the Monitor processor fetches from the line of `address`,
    /// and whether they are in its instruction cache. None if a fetch has any
    /// other effect. Regions therefore only run code that is in the cache,
    /// which can differ from memory until the guest invalidates it.
    fn monitor_line(&self, address: u32, page: &InstructionPage) -> Option<([u32; 8], bool)> {
        match self.hardware()?.instruction_line(address, page) {
            InstructionLine::Cached(words) => Some((words, true)),
            InstructionLine::Absent => None,
            InstructionLine::Memory(physical) => {
                let mut bytes = [0; 32];
                self.read_packet_ram(physical, &mut bytes).ok()?;
                let (words, _) = bytes.as_chunks::<4>();
                let word = |index: usize| match self.endian {
                    Endianness::Little => u32::from_le_bytes(words[index]),
                    Endianness::Big => u32::from_be_bytes(words[index]),
                };
                Some((std::array::from_fn(word), false))
            }
        }
    }

    /// Check that a region still matches the guest code, or remove it.
    pub(super) fn check_region(&mut self, regions: &mut Regions, region: usize) -> Check {
        let (space, generation) = (regions.space.index, regions.space.generation);
        match regions.compiled.get(region) {
            // A refresh can drop all regions.
            None | Some(None) => return Check::Changed,
            Some(Some(compiled)) if compiled.generations[space] == generation => {
                return Check::Current;
            }
            Some(Some(_)) => {}
        }
        let mut compiled = regions.compiled[region].take().expect("live region");
        let mut check = self.compare_region(regions, &mut compiled);
        match check {
            Check::Current => {
                compiled.generations[space] = generation;
                compiled.absent = 0;
            }
            Check::Absent => {
                compiled.absent += 1;
                if compiled.absent == ABSENT {
                    check = Check::Changed;
                }
            }
            Check::Changed => {}
        }
        regions.compiled[region] = Some(compiled);
        if check == Check::Changed {
            regions.remove(region);
        }
        check
    }

    fn compare_region(&self, regions: &mut Regions, compiled: &mut Compiled) -> Check {
        for page in &compiled.pages {
            match self.code_page(page.address, regions) {
                None => return Check::Absent,
                Some(host) if host != page.host => return Check::Changed,
                Some(_) => {}
            }
        }
        if self.hardware().is_some() {
            let state = regions.space.lines(self.instruction_cache_version());
            return self.compare_lines(state, compiled);
        }
        for index in 0..compiled.pages.len() {
            let page = compiled.pages[index];
            let contents = regions.read_code_page(page.host);
            if page.version != contents.version {
                if !compiled.equals(page, contents) {
                    return Check::Changed;
                }
                compiled.pages[index].version = contents.version;
            }
        }
        Check::Current
    }

    /// Compare a region with what the Monitor processor fetches.
    fn compare_lines(&self, state: Lines, compiled: &mut Compiled) -> Check {
        if compiled.cached == Some(state) {
            return Check::Current;
        }
        compiled.cached = None;
        let mut page: Option<(u32, InstructionPage)> = None;
        let mut line: Option<(u32, [u32; 8])> = None;
        let mut all = true;
        for (address, word) in compiled.words() {
            let known = match line {
                Some((start, words)) if start == address & !31 => words,
                _ => {
                    let base = address & !(PAGE - 1);
                    if page.as_ref().is_none_or(|(address, _)| *address != base) {
                        page = (self.hardware())
                            .and_then(|hw| hw.instruction_page(base))
                            .map(|page| (base, page));
                    }
                    let found = page
                        .as_ref()
                        .and_then(|(_, page)| self.monitor_line(address, page));
                    let Some((words, cached)) = found else {
                        return Check::Absent;
                    };
                    all &= cached;
                    line = Some((address & !31, words));
                    words
                }
            };
            if known[(address / 4 % 8) as usize] != word {
                return Check::Changed;
            }
        }
        if all {
            compiled.cached = Some(state);
        }
        Check::Current
    }
}
