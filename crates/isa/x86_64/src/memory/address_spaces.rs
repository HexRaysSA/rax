//! Address spaces whose translations survive a load of CR3.
//!
//! While CR4.PCIDE is clear, MOV to CR3 invalidates every translation that is not
//! global (Intel SDM 086 Vol. 3A, 5.10.4.1). But a processor may cache the
//! translation of any linear address at any time, also of one that no instruction
//! uses, if each paging entry on the way is present, has no reserved bit and has
//! its accessed bit set (5.10.2.3). So it may have all translations of the last
//! visit to an address space again right behind the load, if they still are what
//! the paging structures say then.
//!
//! The MMU remembers the paging entries from which the translations of an address
//! space come. When the guest returns to the address space, it reads these entries
//! in the order of a page walk and takes back the translations if none of them has
//! changed. A guest cannot tell this from the invalidation of all translations
//! with a new walk for each of them. This holds for every way to change the
//! entries: stores of any processor and of devices, and status bits.
//!
//! A flush for any other reason forgets all address spaces.

use super::*;
use rax_core::attempt::Flush;

/// Address spaces that keep translations, including the current one.
pub(super) const SPACES: usize = 4;
/// Most paging entries that a return to an address space compares. One with more
/// of them starts again without translations.
const MAX_ENTRIES: usize = 256;

/// A paging-structure entry with the status bits that a walk has set.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Entry {
    address: u64,
    value: u64,
}

/// The paging entries on the way to a page, from the first table to the last.
#[derive(Default)]
pub(super) struct Walk {
    entries: [Entry; 4],
    length: usize,
}

impl Walk {
    #[inline(always)]
    pub(super) fn push(&mut self, address: u64, value: u64) {
        self.entries[self.length] = Entry { address, value };
        self.length += 1;
    }
}

/// What the MMU remembers of an address space.
struct Space {
    /// CR3 of an address space that is not the current one. `None` if it has no
    /// translations.
    cr3: Option<u64>,
    /// [`Mmu::tlb_generation`] of its translations.
    generation: u64,
    /// Entries of all walks since then, each one behind those of the upper
    /// tables.
    entries: Vec<Entry>,
    /// Where the last entry with each hash of the address is in `entries`, if it
    /// still is there.
    positions: [u8; MAX_ENTRIES],
    /// There were more than [`MAX_ENTRIES`].
    is_incomplete: bool,
    last_use: u64,
}

impl Default for Space {
    fn default() -> Self {
        const { assert!(MAX_ENTRIES == 1 << u8::BITS) };
        Self {
            cr3: None,
            generation: 0,
            entries: Vec::new(),
            positions: [0; MAX_ENTRIES],
            is_incomplete: false,
            last_use: 0,
        }
    }
}

impl Space {
    /// Add an entry unless it is known. Walks for other pages have the same upper
    /// tables, and the TLB can lose a page to one of another address space.
    #[inline(always)]
    fn add(&mut self, entry: Entry) {
        let hash = entry.address.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (u64::BITS - u8::BITS);
        let position = &mut self.positions[hash as usize];
        if self.entries.get(usize::from(*position)) == Some(&entry) {
            return;
        }
        if self.entries.len() < MAX_ENTRIES {
            *position = self.entries.len() as u8;
            self.entries.push(entry);
        } else {
            self.is_incomplete = true;
        }
    }

    fn forget(&mut self) {
        self.cr3 = None;
        self.entries.clear();
        self.is_incomplete = false;
    }
}

/// The address spaces that ran last.
#[derive(Default)]
pub(super) struct AddressSpaces {
    spaces: [Space; SPACES],
    /// Index of the current one.
    current: usize,
    /// Number of changes of the current one.
    changes: u64,
}

impl AddressSpaces {
    /// The TLB receives a translation from `walk` that is not global.
    #[inline(always)]
    pub(super) fn record(&mut self, walk: &Walk) {
        let space = &mut self.spaces[self.current];
        for entry in &walk.entries[..walk.length] {
            space.add(*entry);
        }
    }

    /// No translation of any address space is valid any more.
    pub(super) fn clear(&mut self) {
        self.spaces.iter_mut().for_each(Space::forget);
    }

    /// Index of the space with `cr3`.
    fn position(&self, cr3: u64) -> Option<usize> {
        self.spaces.iter().position(|space| space.cr3 == Some(cr3))
    }

    /// Index of the space to replace.
    fn oldest(&self) -> usize {
        // An unused one is less than all others.
        let last_use = |space: &Space| space.cr3.map(|_| space.last_use);
        let uses = self.spaces.iter().map(last_use);
        uses.zip(0..).min().map_or(0, |(_, index)| index)
    }
}

impl Mmu {
    /// Whether the paging structures still have the entries of `space`. Only the
    /// dirty bit of a page can be new: its translation permits no stores without
    /// another walk.
    fn has_unchanged_entries(&self, space: &Space) -> bool {
        let is_wide = self.cached_paging_mode & cr4::PAE != 0;
        !space.is_incomplete
            && space.entries.iter().all(|entry| {
                let current = if is_wide {
                    self.read_pte(entry.address)
                } else {
                    self.read_legacy_entry(entry.address).map(u64::from)
                };
                current.is_ok_and(|current| {
                    current == entry.value || current == entry.value | flags::DIRTY
                })
            })
    }

    /// Load `cr3` into CR3. This drops all translations that are not global,
    /// unless the address space can take back its own.
    pub(super) fn enter_address_space(&mut self, cr3: u64) {
        self.access_log.flush(Flush::Private);
        let old = std::mem::replace(&mut self.cached_cr3, cr3);
        if self.access_log.is_on() {
            // The owner of the log compares each new walk with the tables.
            self.address_spaces.clear();
            self.drop_private_translations();
            return;
        }

        let leaving = self.address_spaces.current;
        self.address_spaces.spaces[leaving].cr3 = Some(old);
        self.address_spaces.spaces[leaving].generation = self.tlb_generation;
        let known = self.address_spaces.position(cr3);
        let is_valid = known.is_some_and(|index| {
            let space = &self.address_spaces.spaces[index];
            self.has_unchanged_entries(space)
        });
        if is_valid && known == Some(leaving) {
            return;
        }

        let entering = known.unwrap_or_else(|| self.address_spaces.oldest());
        #[cfg(feature = "smir-jit")]
        self.jit_fast_tlb.leave_address_space(leaving, cr3);
        if is_valid {
            self.tlb_generation = self.address_spaces.spaces[entering].generation;
            #[cfg(feature = "smir-jit")]
            self.jit_fast_tlb.return_to_address_space(entering);
        } else {
            self.begin_generation();
            self.address_spaces.spaces[entering].forget();
            #[cfg(feature = "smir-jit")]
            self.jit_fast_tlb.forget_address_space(entering);
        }
        let spaces = &mut self.address_spaces;
        spaces.current = entering;
        spaces.changes += 1;
        spaces.spaces[entering].last_use = spaces.changes;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_memory::Bytes;

    const PRESENT: u64 = flags::PRESENT | flags::WRITABLE | flags::USER;
    /// Tables that all address spaces have.
    const SHARED_TABLE: u64 = 0x1000;
    const GLOBAL_TABLE: u64 = 0x2000;
    /// Frames of the pages. The tables are below.
    const FRAMES: u64 = 0x20_0000;
    /// Linear addresses of pages in a table of the address space, in the two
    /// tables above and in a page of 2 MiB.
    const OWN: u64 = 0;
    const SHARED: u64 = 0x20_0000;
    const GLOBAL: u64 = 0x40_0000;
    const LARGE: u64 = 0x60_0000;

    fn root(space: u64) -> u64 {
        0x1_0000 * (space + 1)
    }

    /// CPU and memory with address spaces for [`root`].
    struct Machine {
        mmu: Mmu,
        memory: Arc<GuestMemoryMmap>,
        sregs: SystemRegisters,
    }

    impl Machine {
        fn new(spaces: u64) -> Self {
            let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x100_0000)]);
            let memory = Arc::new(memory.unwrap());
            let machine = Self {
                mmu: Mmu::new(memory.clone()),
                memory,
                sregs: SystemRegisters {
                    cr0: cr0::PE | cr0::PG | cr0::WP,
                    cr3: root(0),
                    cr4: cr4::PAE | cr4::PGE,
                    efer: efer::LME | efer::LMA | efer::NXE,
                    ..Default::default()
                },
            };
            for space in 0..spaces {
                let root = root(space);
                for level in 0..3 {
                    let table = root + level * 0x1000;
                    machine.write(table, (table + 0x1000) | PRESENT);
                }
                let directory = root + 0x2000;
                machine.write(directory + 8, SHARED_TABLE | PRESENT);
                machine.write(directory + 16, GLOBAL_TABLE | PRESENT);
                let large = FRAMES + 0x20_0000 * (1 + space);
                machine.write(directory + 24, large | PRESENT | flags::HUGE_PAGE);
                for page in 0..512 {
                    let frame = FRAMES + (page * 7 + space) % 512 * 0x1000;
                    machine.write(root + 0x3000 + page * 8, frame | PRESENT);
                }
            }
            for page in 0..512 {
                let frame = FRAMES + page * 0x1000;
                machine.write(SHARED_TABLE + page * 8, frame | PRESENT);
                let entry = (frame ^ 0x3000) | PRESENT | flags::GLOBAL;
                machine.write(GLOBAL_TABLE + page * 8, entry);
            }
            machine
        }

        fn write(&self, address: u64, entry: u64) {
            self.memory.write_obj(entry, GuestAddress(address)).unwrap();
        }

        fn read(&self, address: u64) -> u64 {
            self.memory.read_obj(GuestAddress(address)).unwrap()
        }

        fn load_cr3(&mut self, space: u64) {
            self.sregs.cr3 = root(space);
            self.mmu.flush_tlb_after_control_write(3, root(space));
        }

        fn translate(&mut self, vaddr: u64, access: AccessType) -> Option<u64> {
            self.mmu.translate(vaddr, access, &self.sregs).ok()
        }

        /// What a CPU without cached translations finds.
        fn walk(&self, vaddr: u64, access: AccessType) -> Option<u64> {
            let mut mmu = Mmu::new(self.memory.clone());
            mmu.translate(vaddr, access, &self.sregs).ok()
        }

        /// Whether the CPU still has the translations of its last visit to
        /// `space`.
        fn returns_to(&mut self, space: u64) -> bool {
            let last = self.mmu.last_generation;
            self.load_cr3(space);
            self.mmu.last_generation == last
        }
    }

    #[test]
    fn an_address_space_takes_back_its_translations() {
        let mut machine = Machine::new(2);
        let pages = [OWN + 0x5000, SHARED + 0x6000, LARGE + 0x7000];
        let first = pages.map(|page| machine.translate(page, AccessType::Write));
        let generation = machine.mmu.tlb_generation;

        assert!(!machine.returns_to(1));
        let second = pages.map(|page| machine.translate(page, AccessType::Write));
        assert_ne!(first, second);
        assert_ne!(machine.mmu.tlb_generation, generation);

        // Also the current one, whose CR3 a kernel loads to invalidate it.
        for space in [0, 1, 1, 0, 0] {
            assert!(machine.returns_to(space));
            let expected = if space == 0 { first } else { second };
            for (page, expected) in pages.into_iter().zip(expected) {
                let index = (page >> 12) as usize & TLB_MASK;
                let entry = machine.mmu.tlb[index];
                let is_valid = entry.generation == machine.mmu.tlb_generation;
                assert!(!is_valid || entry.vpn == page >> 12);
                assert_eq!(machine.translate(page, AccessType::Write), expected);
            }
        }
        assert_eq!(machine.mmu.tlb_generation, generation);
    }

    /// Every bit of every entry on the way to a page counts, whoever changes it.
    #[test]
    fn a_changed_paging_entry_invalidates_the_address_space() {
        const PAGE: u64 = OWN + 0x5000;
        let bits = (0..64).filter(|bit| 1 << bit != flags::DIRTY);
        for (level, bit) in (0..4).flat_map(|level| bits.clone().map(move |bit| (level, bit))) {
            let mut machine = Machine::new(2);
            machine.translate(PAGE, AccessType::Read).unwrap();
            machine.load_cr3(1);
            let index = if level == 3 { PAGE >> 12 } else { 0 };
            let address = root(0) + level * 0x1000 + index * 8;
            machine.write(address, machine.read(address) ^ 1 << bit);
            assert!(!machine.returns_to(0), "level {level}, bit {bit}");
            for access in [AccessType::Read, AccessType::Write, AccessType::Execute] {
                let expected = machine.walk(PAGE, access);
                assert_eq!(machine.translate(PAGE, access), expected);
            }
        }
    }

    #[test]
    fn status_bits_are_set_again_after_the_guest_has_cleared_them() {
        const PAGE: u64 = OWN + 0x5000;
        let entry = root(0) + 0x3000 + 5 * 8;
        for (status, access) in [
            (flags::ACCESSED, AccessType::Read),
            (flags::DIRTY, AccessType::Write),
        ] {
            let mut machine = Machine::new(2);
            machine.translate(PAGE, access).unwrap();
            assert_ne!(machine.read(entry) & status, 0);
            machine.load_cr3(1);
            machine.write(entry, machine.read(entry) & !status);
            assert!(!machine.returns_to(0));
            machine.translate(PAGE, access).unwrap();
            assert_ne!(machine.read(entry) & status, 0);
        }

        // Another CPU has written to a page that this one has only read.
        let mut machine = Machine::new(2);
        machine.translate(PAGE, AccessType::Read).unwrap();
        machine.load_cr3(1);
        machine.write(entry, machine.read(entry) | flags::DIRTY);
        assert!(machine.returns_to(0));
    }

    #[test]
    fn a_flush_forgets_all_address_spaces() {
        type Flush = fn(&mut Mmu);
        let flushes: [Flush; 3] = [
            |mmu| mmu.flush_tlb(),
            |mmu| mmu.flush_tlb_after_control_write(4, 0),
            |mmu| {
                mmu.mark_code_page(OWN + 0x5000);
                mmu.invlpg(OWN + 0x5000);
            },
        ];
        for flush in flushes {
            let mut machine = Machine::new(2);
            machine.translate(OWN + 0x5000, AccessType::Read).unwrap();
            machine.load_cr3(1);
            flush(&mut machine.mmu);
            assert!(!machine.returns_to(0));
        }
    }

    /// A tool that records the accesses sees each walk that a load of CR3 can
    /// cause.
    #[test]
    fn nothing_is_kept_for_an_access_log() {
        let mut machine = Machine::new(2);
        machine.translate(OWN + 0x5000, AccessType::Read).unwrap();
        machine.load_cr3(1);
        machine.mmu.access_log.set(true);
        assert!(!machine.returns_to(0));
        assert!(!machine.returns_to(1));
        machine.mmu.access_log.set(false);
        assert!(!machine.returns_to(0));
        assert!(machine.returns_to(1));
    }

    #[test]
    fn the_last_address_spaces_are_kept() {
        let spaces = SPACES as u64 + 2;
        let mut machine = Machine::new(spaces);
        for space in 0..spaces {
            machine.load_cr3(space);
            machine.translate(OWN + 0x5000, AccessType::Read).unwrap();
        }
        for space in (2..spaces).rev() {
            assert!(machine.returns_to(space), "{space}");
        }
        assert!(!machine.returns_to(1));
        // It has replaced the one that was used longest ago.
        assert!(!machine.returns_to(spaces - 1));
        assert!(machine.returns_to(2));
    }

    #[test]
    fn an_address_space_with_many_pages_starts_again() {
        // One entry for each page and some for the upper tables.
        const LIMIT: u64 = MAX_ENTRIES as u64;
        for (pages, is_kept) in [(LIMIT / 2, true), (LIMIT, false)] {
            let mut machine = Machine::new(2);
            for page in 0..pages {
                let address = OWN + page * 0x1000;
                machine.translate(address, AccessType::Read).unwrap();
            }
            machine.load_cr3(1);
            assert_eq!(machine.returns_to(0), is_kept, "{pages} pages");
            machine.translate(OWN, AccessType::Read).unwrap();
            machine.load_cr3(1);
            assert!(machine.returns_to(0));
        }
    }

    #[test]
    fn tables_with_32_bits_are_compared_too() {
        const DIRECTORIES: [u64; 2] = [0x1000, 0x2000];
        const TABLE: u64 = 0x3000;
        const PAGE: u64 = 0x5000;
        for (changed, is_large) in [(TABLE + 5 * 4, false), (DIRECTORIES[0], true)] {
            let mut machine = Machine::new(0);
            machine.sregs.cr4 = 1 << 4;
            machine.sregs.efer = 0;
            let write = |machine: &Machine, address, entry: u32| {
                let address = GuestAddress(address);
                machine.memory.write_obj(entry, address).unwrap();
            };
            for directory in DIRECTORIES {
                let entry = if is_large {
                    0x40_0000 | flags::HUGE_PAGE | PRESENT
                } else {
                    TABLE | PRESENT
                };
                write(&machine, directory, entry as u32);
            }
            // The next entry must not count.
            write(&machine, TABLE + 5 * 4, (0x7000 | PRESENT) as u32);
            write(&machine, TABLE + 6 * 4, 0);
            let load = |machine: &mut Machine, cr3| {
                let last = machine.mmu.last_generation;
                machine.sregs.cr3 = cr3;
                machine.mmu.flush_tlb_after_control_write(3, cr3);
                machine.mmu.last_generation == last
            };
            load(&mut machine, DIRECTORIES[0]);
            let before = machine.translate(PAGE, AccessType::Write).unwrap();
            assert!(!load(&mut machine, DIRECTORIES[1]));
            write(&machine, TABLE + 6 * 4, 0x9000);
            assert!(load(&mut machine, DIRECTORIES[0]));
            assert_eq!(machine.translate(PAGE, AccessType::Write), Some(before));

            load(&mut machine, DIRECTORIES[1]);
            let entry: u32 = machine.memory.read_obj(GuestAddress(changed)).unwrap();
            write(&machine, changed, entry ^ 0x40_0000);
            assert!(!load(&mut machine, DIRECTORIES[0]));
            let moved = machine.translate(PAGE, AccessType::Write).unwrap();
            assert_eq!(moved, before ^ 0x40_0000);
        }
    }

    #[cfg(feature = "smir-jit")]
    mod native {
        use super::*;

        impl Machine {
            /// Let native code access the page of `vaddr` like the MMU.
            fn cache(&mut self, vaddr: u64, access: AccessType) {
                self.mmu.sync_jit_fast_tlb_context(&self.sregs, 0, 0);
                if let Some(address) = self.translate(vaddr, access) {
                    self.mmu.populate_jit_read_tlb(vaddr, address);
                    if matches!(access, AccessType::Write) {
                        self.mmu.populate_jit_write_tlb(vaddr, address);
                    }
                }
            }

            fn holds(&mut self, vaddr: u64) -> [bool; 2] {
                self.mmu.sync_jit_fast_tlb_context(&self.sregs, 0, 0);
                self.mmu.jit_fast_tlb.holds(vaddr & !0xFFF)
            }
        }

        #[test]
        fn native_code_takes_back_its_pages() {
            let pages = [OWN + 0x5000, SHARED + 0x6000, LARGE + 0x7000];
            let mut machine = Machine::new(2);
            pages.map(|page| machine.cache(page, AccessType::Write));
            machine.load_cr3(1);
            assert_eq!(pages.map(|page| machine.holds(page)), [[false; 2]; 3]);
            machine.cache(pages[1], AccessType::Read);
            assert!(machine.returns_to(0));
            assert_eq!(pages.map(|page| machine.holds(page)), [[true; 2]; 3]);
            assert!(machine.returns_to(1));
            let read = [true, false];
            let expected = [[false; 2], read, [false; 2]];
            assert_eq!(pages.map(|page| machine.holds(page)), expected);
        }

        /// The CPU has to notice stores to its code from every address space.
        #[test]
        fn a_page_that_has_code_now_gets_no_native_stores_back() {
            // Another address space executes the frame at another address, and
            // another frame at the same address.
            let page = OWN + 0x5000;
            for alias in [OWN + 0x9000, page] {
                let mut machine = Machine::new(2);
                machine.cache(page, AccessType::Write);
                assert_eq!(machine.holds(page), [true; 2]);
                let frame = machine.translate(page, AccessType::Read).unwrap();
                machine.write(root(1) + 0x3000 + 9 * 8, frame | PRESENT);
                machine.load_cr3(1);
                let sregs = machine.sregs.clone();
                machine.mmu.mark_code_page_in_directory(alias, &sregs);
                assert!(machine.returns_to(0));
                assert_eq!(machine.holds(page), [true, false], "{alias:#x}");
            }
        }

        /// A global page belongs to no address space, so that none may bring it
        /// back after INVLPG.
        #[test]
        fn global_pages_do_not_return_with_an_address_space() {
            // Both pages have the same entry of the table.
            let global = GLOBAL + 0x5000;
            assert_eq!((GLOBAL - OWN) >> 12, 1024);
            let mut machine = Machine::new(2);
            machine.cache(OWN + 0x5000, AccessType::Write);
            machine.cache(global, AccessType::Write);
            machine.load_cr3(1);
            assert_eq!(machine.holds(global), [true; 2]);
            machine.mmu.invlpg(global);
            assert!(machine.returns_to(0));
            assert_eq!(machine.holds(global), [false; 2]);
        }

        /// The CPU never uses a translation that differs from the tables behind
        /// a load of CR3.
        #[test]
        fn random_changes_of_the_tables_are_observed() {
            const PAGES: u64 = 24;
            const COUNT: u64 = 6;
            let mut state = 0x5ACE_u64;
            // xorshift64*
            let mut below = move |limit: u64| {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) % limit
            };
            let mut returns = 0;
            for round in 0..40 {
                // A change of an upper table concerns global pages, which stay
                // as they are without INVLPG.
                let lowest_level = 3 * (round & 1);
                let mut machine = Machine::new(COUNT);
                machine.sregs.cs.selector = below(2) as u16 * 3;
                for step in 0..400 {
                    let index = below(PAGES);
                    let bases = &[OWN, SHARED, LARGE, GLOBAL][..3 + round as usize % 2];
                    let base = bases[below(bases.len() as u64) as usize];
                    let address = base + index * 0x1000;
                    let access = [AccessType::Read, AccessType::Write][below(2) as usize];
                    match below(8) {
                        0 | 1 => {
                            let space = below(3) + below(2) * below(COUNT - 2);
                            returns += u32::from(machine.returns_to(space));
                        }
                        2 => {
                            // A table of any address space, also the current one.
                            let level = lowest_level + below(4 - lowest_level);
                            let table = [root(below(COUNT)) + level * 0x1000, SHARED_TABLE]
                                [usize::from(below(4) == 0)];
                            let slot = if level == 3 { index } else { below(4) };
                            let entry = machine.read(table + slot * 8);
                            let changes = [
                                flags::PRESENT,
                                flags::WRITABLE,
                                flags::USER,
                                flags::ACCESSED,
                                flags::DIRTY,
                                flags::NO_EXECUTE,
                                0x2000,
                            ];
                            let change = changes[below(changes.len() as u64) as usize];
                            let is_frame = level == 3 || table == SHARED_TABLE;
                            if entry != 0 && (is_frame || change != 0x2000) {
                                machine.write(table + slot * 8, entry ^ change);
                            }
                            let current = (machine.sregs.cr3 - root(0)) / root(0);
                            returns += u32::from(machine.returns_to(current));
                        }
                        3 => {
                            let entry = GLOBAL_TABLE + index * 8;
                            machine.write(entry, machine.read(entry) ^ 0x4000);
                            machine.mmu.invlpg(GLOBAL + index * 0x1000);
                        }
                        _ => machine.cache(address, access),
                    }
                    let expected = machine.walk(address, access);
                    let found = machine.translate(address, access);
                    assert_eq!(found, expected, "step {step}: {address:#x}");
                    let [read, write] = {
                        machine.mmu.sync_jit_fast_tlb_context(&machine.sregs, 0, 0);
                        machine.mmu.jit_fast_tlb.host_pages(address)
                    };
                    let cached = match access {
                        AccessType::Write => write,
                        _ => read,
                    };
                    let host = expected.and_then(|address| machine.mmu.ram_ptr::<4096>(address));
                    if let Some(cached) = cached {
                        assert_eq!(Some(cached), host.map(|host| host as u64), "step {step}");
                    }
                }
            }
            assert!(returns > 500, "{returns} returns");
        }
    }
}
