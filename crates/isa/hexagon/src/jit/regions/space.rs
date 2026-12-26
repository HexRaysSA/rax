//! Address spaces of a vCPU, as its regions see them.
//!
//! Each space has a frame of its own, with the host pages and the links that
//! were found in it. A system call, an interrupt or a switch between two
//! processes therefore selects another space and drops nothing.
//!
//! The virtual machine walks its page tables on every access. A space keeps
//! the words of the tables that its translations depend on. The pages with
//! these words are marked in the page directory, which counts the stores to
//! them. Only a changed word drops the translations made from it.
use super::code::Page;
use super::*;
use rax_smir::lower::cross::hexagon::region::PageSet;

/// Spaces of one vCPU. User and Guest mode of a process are two of them.
pub(super) const SPACES: usize = 8;
/// Direct-mapped front of the address table.
const RECENT: usize = 512;
/// Words of page tables that a space keeps before it starts again.
const DESCRIPTORS: usize = 4096;

/// Inputs of the address translation besides guest memory.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mapping {
    Flat,
    /// Active map of a virtual machine, and whether it runs a user program.
    Virtual(AddressSpace, bool),
    /// Fields of SSR and SYSCFG, and the version of the translation buffer.
    Monitor {
        status: u32,
        config: u32,
        entries: u64,
    },
}

impl Mapping {
    pub(super) fn of(cpu: &HexagonVcpu) -> Self {
        if let Some(vm) = &cpu.hvm {
            return Self::Virtual(vm.map, vm.user);
        }
        // SSR.{ASID,UM,EX,GM,XA,XE}, and the enables of the MMU and of the
        // instruction cache.
        const STATUS: u32 = 0x7f << 8 | 0b1011 << 16 | 0b1_0111 << 27;
        const CONFIG: u32 = 0b11;
        cpu.hardware().map_or(Self::Flat, |hw| Self::Monitor {
            status: hw.read(6) & STATUS,
            config: hw.read(18) & CONFIG,
            entries: hw.table_versions()[0],
        })
    }

    /// Whether this mapping cannot return after `other` was in effect. The
    /// translation buffer never has an earlier version again.
    fn superseded(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Monitor { entries, .. }, Self::Monitor { entries: new, .. }) => entries != new,
            _ => false,
        }
    }
}

/// What a space was last compared with. Every number changes with the state
/// that it stands for.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct View {
    /// The host can write to memory between two slices without a report.
    pub(super) slice: u64,
    /// Reported stores to marked pages, and those of them to pages with
    /// compiled code.
    pub(super) stores: u64,
    pub(super) code: u64,
    /// Version of the instruction cache.
    pub(super) cache: u64,
}

/// Address and value of a word of a page table.
pub(in crate::jit) type Descriptor = (usize, u32);

/// Page with descriptors.
struct Table {
    host: usize,
    /// Stores to the page that `words` include.
    writes: u64,
    words: Vec<Word>,
}

/// A descriptor and the translations that depend on it.
struct Word {
    descriptor: Descriptor,
    pages: PageSet,
    code: bool,
}

fn descriptor_at(host: usize) -> u32 {
    // SAFETY: Descriptors are aligned words in the guest RAM of the vCPU,
    // which lives longer than its regions.
    unsafe { atomic_ram::read_u32_le_relaxed_ptr(host as *const u8) }
}

pub(in crate::jit) struct Space {
    /// Number of the space, below `SPACES`.
    pub(super) index: usize,
    pub(super) mapping: Mapping,
    pub(in crate::jit) frame: RegionFrame,
    tables: Vec<Table>,
    words: usize,
    /// Host pages of the instructions at a guest page.
    code: HashMap<u32, usize>,
    recent: Box<[Option<(u32, Position)>; RECENT]>,
    /// Addresses with a link in the frame.
    links: Vec<u32>,
    /// Number of links that the last generation without earlier ones needed,
    /// and of generations that started with links since then.
    returns: usize,
    renewals: u32,
    /// Pages with code of the linked regions.
    pub(super) linked_pages: Vec<Page>,
    /// Version of the Monitor's instruction cache with all lines of the linked
    /// regions, if there is one.
    pub(super) linked_lines: Option<u64>,
    /// Registers that the linked regions can change, except the vectors.
    pub(super) linked: Registers,
    /// Registers that the linked regions use, except the ones that every run
    /// has in the frame.
    pub(super) linked_uses: Registers,
    view: View,
    /// Regions of this generation match the guest code of this space.
    pub(super) generation: u64,
    /// Value of a counter when the space was left.
    pub(super) left: u64,
}

impl Space {
    pub(super) fn new(index: usize, mapping: Mapping) -> Self {
        Self {
            index,
            mapping,
            frame: RegionFrame::default(),
            tables: Vec::new(),
            words: 0,
            code: HashMap::new(),
            recent: Box::new([None; RECENT]),
            links: Vec::new(),
            returns: 0,
            renewals: 0,
            linked_pages: Vec::new(),
            linked_lines: None,
            linked: Registers::default(),
            linked_uses: Registers::default(),
            view: View::default(),
            generation: 0,
            left: 0,
        }
    }

    /// Whether another mapping can take over this space without a loss.
    pub(super) fn superseded(&self, mapping: &Mapping) -> bool {
        self.mapping.superseded(mapping)
    }

    /// Forget everything and stand for another mapping.
    pub(super) fn reset(&mut self, mapping: Mapping, directory: &CodePageDirectory) {
        self.drop_links();
        self.frame.clear_pages();
        self.forget_code();
        for table in self.tables.drain(..) {
            directory.unmark_code_page(table.host);
        }
        self.words = 0;
        self.mapping = mapping;
        self.view = View::default();
    }

    /// Take over what happened since the last use. Returns whether compiled
    /// code has to be compared with guest memory again.
    pub(super) fn update(&mut self, view: View, directory: &CodePageDirectory) -> bool {
        let last = std::mem::replace(&mut self.view, view);
        let sliced = view.slice != last.slice;
        let mut unknown = sliced || view.code != last.code || view.cache != last.cache;
        if sliced || view.stores != last.stores {
            let mut pages = PageSet::default();
            let mut code = false;
            let mut words = 0;
            for table in &mut self.tables {
                // Read the count before the words that it covers.
                let writes = directory.page_write_epoch(table.host);
                if sliced || table.writes != writes {
                    table.writes = writes;
                    table.words.retain(|word| {
                        let (host, value) = word.descriptor;
                        let kept = descriptor_at(host) == value;
                        if !kept {
                            pages.extend(&word.pages);
                            code |= word.code;
                        }
                        kept
                    });
                }
                words += table.words.len();
            }
            self.words = words;
            self.frame.remove_pages(&pages);
            if code {
                self.forget_code();
                unknown = true;
            }
            if words > DESCRIPTORS {
                self.reset(self.mapping, directory);
                self.view = view;
                unknown = true;
            }
        }
        unknown
    }

    /// Start a generation, in which compiled code has to be compared with
    /// guest memory again. A link would skip that. Returns whether the caller
    /// should compare all linked code now and keep the links. Without them,
    /// the program returns to the vCPU once for each link that it still uses.
    pub(super) fn start_generation(&mut self, generation: u64) -> bool {
        // Nothing shows which links are still in use. They start again now and
        // then, and as soon as the comparison of their pages takes longer than
        // the returns of a generation without links.
        const RENEWALS: u32 = 64;
        self.generation = generation;
        if self.renewals == 0 {
            self.returns = self.links.len();
        }
        if self.renewals == RENEWALS || self.linked_pages.len() > self.returns {
            return false;
        }
        self.renewals += 1;
        !self.links.is_empty()
    }

    /// Note that the translation of `page` for data or instructions depends
    /// on these words. `announce` gets each page that was marked for them, and
    /// returns when all later stores to it are reported. Returns false if a
    /// word has changed since the walk.
    pub(super) fn watch(
        &mut self,
        page: u32,
        code: bool,
        descriptors: &[Descriptor],
        directory: &CodePageDirectory,
        mut announce: impl FnMut(usize),
    ) -> bool {
        for &(host, value) in descriptors {
            let table = host & !(PAGE as usize - 1);
            let index = match self.tables.iter().position(|known| known.host == table) {
                Some(index) => index,
                None => {
                    self.tables.push(Table {
                        host: table,
                        writes: directory.mark_code_page(table, None),
                        words: Vec::new(),
                    });
                    announce(table);
                    self.tables.len() - 1
                }
            };
            // The directory counts the stores behind this read.
            if descriptor_at(host) != value {
                return false;
            }
            let words = &mut self.tables[index].words;
            let index = match words.iter().position(|word| word.descriptor.0 == host) {
                Some(index) if words[index].descriptor.1 == value => index,
                // The next update drops what depends on the old value.
                Some(_) => return false,
                None => {
                    words.push(Word {
                        descriptor: (host, value),
                        pages: PageSet::default(),
                        code: false,
                    });
                    self.words += 1;
                    words.len() - 1
                }
            };
            if code {
                words[index].code = true;
            } else {
                words[index].pages.insert(page);
            }
        }
        true
    }

    pub(in crate::jit) fn code_page(&self, page: u32) -> Option<usize> {
        self.code.get(&page).copied()
    }

    pub(in crate::jit) fn insert_code_page(&mut self, page: u32, host: usize) {
        self.code.insert(page, host);
    }

    fn forget_code(&mut self) {
        self.code.clear();
        self.recent.fill(None);
    }

    pub(super) fn recent(&mut self, pc: u32) -> &mut Option<(u32, Position)> {
        &mut self.recent[pc as usize / 4 % RECENT]
    }

    /// Remember a link to a packet that was inserted into the frame.
    pub(super) fn note_link(&mut self, compiled: &Compiled, packet: usize) {
        let lines = match compiled.cached {
            Some((mapping, version)) if mapping == self.mapping => Some(version),
            _ => None,
        };
        if self.links.is_empty() {
            self.linked_lines = lines;
        } else if self.linked_lines != lines {
            self.linked_lines = None;
        }
        self.links.push(compiled.region.pc(packet));
        for page in &compiled.pages {
            if !self.linked_pages.contains(page) {
                self.linked_pages.push(*page);
            }
        }
        let (used, changed) = (compiled.region.used(), compiled.region.changed());
        self.linked.controls |= changed.controls;
        self.linked.predicates |= changed.predicates;
        self.linked.guest |= changed.guest;
        self.linked.supervisor |= changed.supervisor;
        self.linked_uses.vectors |= used.vectors;
        self.linked_uses.vector_predicates |= used.vector_predicates;
        self.linked_uses.guest |= used.guest;
        self.linked_uses.supervisor |= used.supervisor;
        self.linked_uses.counters |= used.counters;
    }

    pub(super) fn drop_links(&mut self) {
        for pc in self.links.drain(..) {
            self.frame.remove_link(pc);
        }
        self.returns = 0;
        self.renewals = 0;
        self.linked_pages.clear();
        self.linked = Registers::default();
        self.linked_uses = Registers::default();
    }
}
