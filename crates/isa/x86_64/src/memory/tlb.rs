//! Invalidation of cached translations.
//!
//! The TLB holds one entry for each 4 KiB page, also for the parts of a large
//! page. [`LargePages`] tells whether INVLPG can leave all other entries alone.

use super::*;
use crate::int_hash::IntSet;
use rax_core::attempt::Flush;

/// Sizes of large pages: 2 MiB, 4 MiB in 32-bit paging and 1 GiB.
const LARGE_PAGE_SHIFTS: [u8; 3] = [21, 22, 30];

/// Set in the generation of the TLB entries for global pages.
pub(super) const GLOBAL_PAGE: u64 = 1 << 63;

/// Large pages of which the TLB may hold a part.
///
/// INVLPG of a small page is frequent and one of a large page is rare, but
/// expensive, because everything goes. So the set has no false members.
#[derive(Default)]
pub(super) struct LargePages(IntSet<u64>);

impl LargePages {
    /// Number of the page together with its size.
    fn number(vaddr: u64, page_shift: u8) -> u64 {
        (vaddr >> page_shift) ^ (u64::from(page_shift) << 56)
    }

    /// Record the page of `vaddr` before the TLB receives a part of it.
    pub(super) fn insert(&mut self, vaddr: u64, page_shift: u8) {
        self.0.insert(Self::number(vaddr, page_shift));
    }

    fn contains(&self, vaddr: u64) -> bool {
        let numbers = LARGE_PAGE_SHIFTS.map(|page_shift| Self::number(vaddr, page_shift));
        numbers.iter().any(|number| self.0.contains(number))
    }

    fn clear(&mut self) {
        self.0.clear();
    }
}

impl Mmu {
    /// Flush the entire TLB by advancing the generation counter.
    #[inline]
    pub fn flush_tlb(&mut self) {
        self.access_log.flush(Flush::All);
        self.drop_translations();
    }

    fn drop_translations(&mut self) {
        self.address_spaces.clear();
        self.begin_generation();
        self.global_generation = GLOBAL_PAGE | self.tlb_generation;
        self.large_pages.clear();
        #[cfg(feature = "smir-jit")]
        self.flush_jit_fast_tlb();
    }

    /// Drop everything except global pages.
    pub(super) fn drop_private_translations(&mut self) {
        self.begin_generation();
        #[cfg(feature = "smir-jit")]
        self.jit_fast_tlb.clear_local();
    }

    /// Give new translations a generation that none had before.
    pub(super) fn begin_generation(&mut self) {
        self.last_generation += 1;
        if self.last_generation & GLOBAL_PAGE != 0 {
            self.tlb.fill(TlbEntry::default());
            #[cfg(feature = "smir-jit")]
            {
                self.fetch_page = Default::default();
            }
            self.address_spaces.clear();
            self.last_generation = 1;
        }
        self.tlb_generation = self.last_generation;
    }

    /// Invalidate what a MOV of `value` to a control register does.
    pub(crate) fn flush_tlb_after_control_write(&mut self, control: u8, value: u64) {
        if control == 3 {
            self.enter_address_space(value);
        } else {
            self.flush_tlb();
        }
    }

    /// Generation of the TLB entry for a page whose last paging entry is
    /// `entry`.
    #[inline(always)]
    pub(super) fn generation_of(&self, entry: u64, sregs: &SystemRegisters) -> u64 {
        if entry & flags::GLOBAL != 0 && sregs.cr4 & cr4::PGE != 0 {
            self.global_generation
        } else {
            self.tlb_generation
        }
    }

    /// Generation that stays the same as long as the translations of global
    /// pages do. No generation of an address space has the same value.
    #[cfg(feature = "smir-jit")]
    #[inline(always)]
    pub(crate) fn global_generation(&self) -> u64 {
        self.global_generation
    }

    /// Numbers of the last invalidation that can have reached a page with code
    /// (MOV to CR, INVPCID, and INVLPG of such a page) and of the last
    /// serializing instruction behind which the CPU has to compare its code with
    /// the memory. If one of them changes, the running region can be stale.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(crate) fn code_generations(&self) -> (u64, u32) {
        (self.tlb_generation, self.source_checks.generation())
    }

    /// Whether the TLB has the translation of a global page for `vaddr`.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn has_global_translation(&self, vaddr: u64) -> bool {
        let entry = &self.tlb[Self::tlb_index(vaddr)];
        entry.vpn == vaddr >> 12 && entry.generation == self.global_generation
    }

    /// Invalidate the translation of the page that contains `vaddr`.
    ///
    /// The whole TLB goes if it is a large page. Intel SDM Vol. 3A 4.10.4.1
    /// permits INVLPG to invalidate more than one page.
    pub fn invlpg(&mut self, vaddr: u64) {
        if self.large_pages.contains(vaddr) {
            self.flush_tlb();
        } else {
            self.forget_translation(vaddr);
        }
    }

    /// Let the next access to the 4 KiB around `vaddr` read the paging
    /// structures again. The other parts of a large page keep their translation.
    ///
    /// The checked source pages of native regions depend on the generation of
    /// the TLB, so the whole TLB goes if there is code.
    pub(crate) fn forget_translation(&mut self, vaddr: u64) {
        self.access_log.flush(Flush::Page(vaddr));
        if self.is_code_page(vaddr) {
            self.drop_translations();
            return;
        }
        let vpn = vaddr >> 12;
        let entry = &mut self.tlb[vpn as usize & TLB_MASK];
        if entry.vpn == vpn {
            *entry = TlbEntry::default();
        }
        #[cfg(feature = "smir-jit")]
        {
            let page = vaddr & !0xFFF;
            self.fetch_page.forget(page);
            self.jit_fast_tlb.remove(page);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_memory::Bytes;

    const PML4: u64 = 0x1000;
    const PDPT: u64 = 0x2000;
    const DIRECTORY: u64 = 0x3000;
    const TABLE: u64 = 0x4000;
    /// Mapped by `TABLE`, and by the third entry of `DIRECTORY`.
    const SMALL: u64 = 0;
    const LARGE: u64 = 0x40_0000;

    /// Long mode with 4 KiB pages from 0 and a 2 MiB page at `LARGE`, which map
    /// `offset` higher physical addresses.
    fn mmu(offset: u64) -> (Mmu, Arc<GuestMemoryMmap>, SystemRegisters) {
        let ranges = [(GuestAddress(0), 0x100_0000)];
        let memory = Arc::new(GuestMemoryMmap::from_ranges(&ranges).unwrap());
        memory.write_obj(PDPT | 7, GuestAddress(PML4)).unwrap();
        memory.write_obj(DIRECTORY | 7, GuestAddress(PDPT)).unwrap();
        memory
            .write_obj(TABLE | 7, GuestAddress(DIRECTORY))
            .unwrap();
        map(&memory, offset);
        let sregs = SystemRegisters {
            cr0: cr0::PE | cr0::PG,
            cr3: PML4,
            cr4: cr4::PAE,
            efer: efer::LME | efer::LMA,
            ..Default::default()
        };
        (Mmu::new(memory.clone()), memory, sregs)
    }

    fn map(memory: &GuestMemoryMmap, offset: u64) {
        for index in 0..512 {
            let entry = (0x10_0000 + index * 0x1000 + offset) | 0x67;
            memory
                .write_obj(entry, GuestAddress(TABLE + index * 8))
                .unwrap();
        }
        let entry = (LARGE + offset * 0x200) | 0xE7;
        memory
            .write_obj(entry, GuestAddress(DIRECTORY + 16))
            .unwrap();
    }

    fn translate(mmu: &mut Mmu, vaddr: u64, sregs: &SystemRegisters) -> u64 {
        mmu.translate(vaddr, AccessType::Read, sregs).unwrap()
    }

    #[test]
    fn the_log_tells_which_translations_go() {
        let (mut mmu, _, sregs) = mmu(0);
        mmu.access_log.set(true);
        translate(&mut mmu, LARGE, &sregs);
        let small = SMALL + 0x5123;
        type Change = fn(&mut Mmu, u64);
        let changes: [(Change, u64, Flush); 5] = [
            (Mmu::invlpg, small, Flush::Page(small)),
            (Mmu::invlpg, LARGE, Flush::All),
            (|mmu, _| mmu.flush_tlb(), 0, Flush::All),
            (
                |mmu, value| mmu.flush_tlb_after_control_write(3, value),
                PML4,
                Flush::Private,
            ),
            (
                |mmu, value| mmu.flush_tlb_after_control_write(4, value),
                0,
                Flush::All,
            ),
        ];
        for (change, value, flush) in changes {
            mmu.access_log.clear();
            change(&mut mmu, value);
            assert_eq!(mmu.access_log.flushes(), [flush], "{value:#x}");
        }
        // Every translation goes with the code, but the tables are not asked
        // again for other pages.
        mmu.access_log.clear();
        mmu.mark_code_page(small & !0xfff);
        mmu.invlpg(small);
        assert_eq!(mmu.access_log.flushes(), [Flush::Page(small)]);
    }

    #[test]
    fn invlpg_drops_a_small_page_and_keeps_the_others() {
        let (mut mmu, memory, sregs) = mmu(0);
        let pages = [SMALL + 0x5000, SMALL + 0x6000];
        for page in pages {
            assert_eq!(translate(&mut mmu, page, &sregs), 0x10_0000 + page);
        }
        let generation = mmu.tlb_generation;
        map(&memory, 0x1000);

        mmu.invlpg(pages[0] + 0x123);

        assert_eq!(mmu.tlb_generation, generation);
        assert_eq!(translate(&mut mmu, pages[0], &sregs), 0x10_1000 + pages[0]);
        assert_eq!(translate(&mut mmu, pages[1], &sregs), 0x10_0000 + pages[1]);
    }

    /// A kernel uses thousands of large pages, and programs have small ones.
    #[test]
    fn invlpg_tells_large_pages_from_small_ones() {
        const DIRECT_MAP: u64 = 0xFFFF_8880_0000_0000;
        let (mut mmu, ..) = mmu(0);
        let large = |number: u64| DIRECT_MAP + (number << 21);
        for number in 0..4096 {
            mmu.large_pages.insert(large(number), 21);
        }
        let generation = mmu.tlb_generation;
        for number in 0..4096 {
            mmu.invlpg(0x5555_0000_0000 + (number << 21) + 0x3000);
        }
        assert_eq!(mmu.tlb_generation, generation);
        mmu.invlpg(large(4095) + 0x3000);
        assert_ne!(mmu.tlb_generation, generation);
    }

    #[test]
    fn invlpg_drops_every_part_of_a_large_page() {
        let (mut mmu, memory, sregs) = mmu(0);
        // The first address fills no entry for the one that INVLPG names.
        for address in [LARGE + 0x5000, SMALL + 0x7000] {
            translate(&mut mmu, address, &sregs);
        }
        map(&memory, 0x1000);

        mmu.invlpg(LARGE + 0x1F_F000);

        let moved = LARGE + 0x20_0000 + 0x5000;
        assert_eq!(translate(&mut mmu, LARGE + 0x5000, &sregs), moved);
    }

    #[cfg(feature = "smir-jit")]
    #[test]
    fn invlpg_drops_the_entries_of_native_code() {
        let (mut mmu, _, sregs) = mmu(0);
        let pages = [SMALL + 0x5000, SMALL + 0x6000];
        for page in pages {
            let physical = mmu.translate(page, AccessType::Write, &sregs).unwrap();
            mmu.populate_jit_read_tlb(page, physical);
            mmu.populate_jit_write_tlb(page, physical);
        }

        mmu.invlpg(pages[0] + 0xFFF);

        for (page, cached) in [(pages[0], false), (pages[1], true)] {
            assert_eq!(mmu.jit_fast_tlb.holds(page), [cached; 2]);
        }
    }

    #[cfg(feature = "smir-jit")]
    #[test]
    fn native_code_keeps_the_pages_of_each_privilege_level() {
        let (mut mmu, _, kernel) = mmu(0);
        let mut user = kernel.clone();
        user.cs.selector |= 3;
        let pages = [SMALL + 0x5000, SMALL + 0x6000];
        for (sregs, page) in [(&kernel, pages[0]), (&user, pages[1])] {
            mmu.sync_jit_fast_tlb_context(sregs, 0, 0);
            let physical = mmu.translate(page, AccessType::Write, sregs).unwrap();
            mmu.populate_jit_read_tlb(page, physical);
            mmu.populate_jit_write_tlb(page, physical);
        }
        let mut held = |mmu: &mut Mmu, sregs: &SystemRegisters| {
            mmu.sync_jit_fast_tlb_context(sregs, 0, 0);
            pages.map(|page| mmu.jit_fast_tlb.holds(page))
        };

        assert_eq!(held(&mut mmu, &kernel), [[true; 2], [false; 2]]);
        assert_eq!(held(&mut mmu, &user), [[false; 2], [true; 2]]);

        // Code in a page and INVLPG concern both levels.
        mmu.mark_code_page(pages[0]);
        assert_eq!(held(&mut mmu, &kernel)[0], [true, false]);
        mmu.unmark_code_page(pages[0]);
        mmu.invlpg(pages[0]);
        assert_eq!(held(&mut mmu, &kernel)[0], [false; 2]);
        mmu.flush_tlb();
        assert_eq!(held(&mut mmu, &user)[1], [false; 2]);
    }

    /// Set the G bit in the entries for `SMALL` and `LARGE`.
    fn make_global(memory: &GuestMemoryMmap) {
        for address in [TABLE + 5 * 8, DIRECTORY + 16] {
            let address = GuestAddress(address);
            let entry: u64 = memory.read_obj(address).unwrap();
            memory.write_obj(entry | flags::GLOBAL, address).unwrap();
        }
    }

    #[test]
    fn a_load_of_cr3_keeps_global_pages() {
        let (mut mmu, memory, mut sregs) = mmu(0);
        make_global(&memory);
        sregs.cr4 |= cr4::PGE;
        // Two global pages and one that belongs to the address space.
        let pages = [SMALL + 0x5000, LARGE + 0x3000, SMALL + 0x6000];
        let before = pages.map(|page| translate(&mut mmu, page, &sregs));
        map(&memory, 0x1000);
        let after = [
            0x10_1000 + pages[0],
            pages[1] + 0x20_0000,
            0x10_1000 + pages[2],
        ];

        mmu.flush_tlb_after_control_write(3, PML4);
        let translated = pages.map(|page| translate(&mut mmu, page, &sregs));
        assert_eq!(translated, [before[0], before[1], after[2]]);

        // INVLPG and a change of CR4.PGE include global pages.
        mmu.invlpg(pages[0]);
        assert_eq!(translate(&mut mmu, pages[0], &sregs), after[0]);
        assert_eq!(translate(&mut mmu, pages[1], &sregs), before[1]);
        sregs.cr4 &= !cr4::PGE;
        assert_eq!(translate(&mut mmu, pages[1], &sregs), after[1]);
    }

    /// Native code finds global pages after a load of CR3 as the MMU does.
    #[cfg(feature = "smir-jit")]
    #[test]
    fn native_code_keeps_global_pages_in_other_address_spaces() {
        const OTHER_PML4: u64 = 0x6000;
        let (mut mmu, memory, mut sregs) = mmu(0);
        make_global(&memory);
        memory
            .write_obj(PDPT | 7, GuestAddress(OTHER_PML4))
            .unwrap();
        sregs.cr4 |= cr4::PGE;
        let pages = [SMALL + 0x5000, LARGE + 0x3000, SMALL + 0x6000];
        let fill = |mmu: &mut Mmu, sregs: &SystemRegisters| {
            for page in pages {
                mmu.sync_jit_fast_tlb_context(sregs, 0, 0);
                let physical = mmu.translate(page, AccessType::Write, sregs).unwrap();
                mmu.populate_jit_read_tlb(page, physical);
                mmu.populate_jit_write_tlb(page, physical);
            }
        };
        let held = |mmu: &mut Mmu, sregs: &SystemRegisters| {
            mmu.sync_jit_fast_tlb_context(sregs, 0, 0);
            pages.map(|page| mmu.jit_fast_tlb.holds(page))
        };
        fill(&mut mmu, &sregs);
        assert_eq!(held(&mut mmu, &sregs), [[true; 2]; 3]);

        // The same address space again, whose tables have not changed, and another
        // one.
        for (cr3, keeps_all) in [(PML4, true), (OTHER_PML4, false)] {
            fill(&mut mmu, &sregs);
            mmu.flush_tlb_after_control_write(3, cr3);
            sregs.cr3 = cr3;
            let expected = [[true; 2], [true; 2], [keeps_all; 2]];
            assert_eq!(held(&mut mmu, &sregs), expected, "{cr3:#x}");
        }

        // INVLPG, a change of the protection and a full flush reach them.
        fill(&mut mmu, &sregs);
        mmu.invlpg(pages[0]);
        assert_eq!(held(&mut mmu, &sregs)[0], [false; 2]);
        fill(&mut mmu, &sregs);
        let mut protected = sregs.clone();
        protected.cr0 |= cr0::WP;
        assert_eq!(held(&mut mmu, &protected), [[false; 2]; 3]);
        fill(&mut mmu, &sregs);
        mmu.flush_tlb();
        assert_eq!(held(&mut mmu, &sregs), [[false; 2]; 3]);
    }

    #[test]
    fn the_global_bit_needs_cr4_pge() {
        let (mut mmu, memory, sregs) = mmu(0);
        make_global(&memory);
        translate(&mut mmu, SMALL + 0x5000, &sregs);
        map(&memory, 0x1000);

        mmu.flush_tlb_after_control_write(3, PML4);

        let moved = 0x10_1000 + SMALL + 0x5000;
        assert_eq!(translate(&mut mmu, SMALL + 0x5000, &sregs), moved);
    }

    /// The generation decides whether the source pages of a region are checked
    /// again.
    #[test]
    fn invlpg_of_code_advances_the_generation() {
        let (mut mmu, _, sregs) = mmu(0);
        let code = SMALL + 0x5000;
        translate(&mut mmu, code, &sregs);
        mmu.mark_code_page(code);
        let generation = mmu.tlb_generation;

        mmu.invlpg(code + 0x10);

        assert_ne!(mmu.tlb_generation, generation);
    }
}
