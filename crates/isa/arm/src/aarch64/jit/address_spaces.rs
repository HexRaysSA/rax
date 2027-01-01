//! The address spaces that a CPU used last, and what a `TLBI` takes from them.
//!
//! `TTBR0` and the ASID select the lower half of the address space. What the TLBs
//! and the links hold for it, and which regions were compared with it, remains
//! true while another process runs: a CPU may keep a translation until a `TLBI`
//! names it, and only uses it again for the same ASID. See chapters 10 and 11 of
//! "Armv8-A Address Translation", Arm 100940_0101, in `docs/specifications/arm`.
//! A switch therefore sets all of that aside, and the switch back takes it up
//! again.
//!
//! - Only EL0 has TLBs and links for each address space. A kernel accesses its
//!   processes with the permissions of EL0, so that the tables of the other
//!   exception levels have few entries for the lower half. They lose these.
//! - `TTBR1` translates the upper half, which belongs to the kernel. It outlives
//!   a switch unless the ASID changes and one of the cached translations is not
//!   global.
//! - Every exception level has its own TLBs and links. Those of another translation
//!   regime therefore stay when an exception or a return leaves it. The first `TLBI`
//!   takes them, whichever regime it is for.
//! - A `TLBI` also applies to the address spaces that were set aside.
//! - Compiled code depends on the mapping of the pages it was read from. A
//!   `TLBI` for another page leaves it alone.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::link::UserLinks;
use super::tlb::LevelTlb;
use super::*;
use crate::aarch64::memory::mmu::{AddressDescriptor, MmuConfig};
use crate::aarch64::system::{TlbInvalidation, asid_in};

/// Address spaces that are set aside at most. A process that waits for another
/// one takes turns with a few of them.
const SET_ASIDE: usize = 8;

/// `TCR_ELx.A1`: `TTBR1` holds the ASID instead of `TTBR0`.
const TCR_A1: u64 = 1 << 22;
/// The ASID in a table base register.
const TTBR_ASID: u64 = 0xffff << 48;

/// One half of the address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Half {
    /// What `TTBR0` translates.
    Lower,
    /// What `TTBR1` translates.
    Upper,
}

impl Half {
    pub(super) const BOTH: [Self; 2] = [Self::Lower, Self::Upper];

    #[inline]
    pub(super) fn of(va: u64) -> Self {
        if va & (1 << 55) == 0 {
            Self::Lower
        } else {
            Self::Upper
        }
    }
}

/// A set of virtual pages that may contain some more than were added to it.
struct PageFilter(Box<[AtomicU64; Self::WORDS]>);

impl PageFilter {
    const WORDS: usize = 256;
    const BITS: u64 = 64 * Self::WORDS as u64;

    fn new() -> Self {
        Self(Box::new(std::array::from_fn(|_| AtomicU64::new(0))))
    }

    /// Consecutive pages have different bits.
    fn position(page: u64) -> (usize, u64) {
        let number = (page >> 12) % Self::BITS;
        ((number / 64) as usize, 1 << (number % 64))
    }

    fn insert(&self, page: u64) {
        let (word, bit) = Self::position(page);
        self.0[word].fetch_or(bit, Ordering::Relaxed);
    }

    /// Whether the set may contain a page between `first` and `last`.
    fn intersects(&self, first: u64, last: u64) -> bool {
        let count = ((last - first) >> 12) + 1;
        (0..count.min(Self::BITS)).any(|index| {
            let (word, bit) = Self::position(first + (index << 12));
            self.0[word].load(Ordering::Relaxed) & bit != 0
        })
    }

    fn clear(&mut self) {
        for word in self.0.iter_mut() {
            *word.get_mut() = 0;
        }
    }
}

/// What is known about the translations of one half that the CPU relies on.
struct Mappings {
    /// Changes whenever one of them may have changed. No two address spaces have
    /// the same number.
    generation: u64,
    /// The sizes of the pages and blocks that they come from. Every size is a
    /// power of two. 0 if the CPU relies on no translation.
    sizes: AtomicU64,
    /// Whether one of them applies to every ASID.
    has_global: AtomicBool,
    /// Whether one of them only applies to the ASID it was made for.
    has_non_global: AtomicBool,
    /// Virtual pages that code was read from in this generation.
    code: PageFilter,
}

impl Mappings {
    fn new(generation: u64) -> Self {
        Self {
            generation,
            sizes: AtomicU64::new(0),
            has_global: AtomicBool::new(false),
            has_non_global: AtomicBool::new(false),
            code: PageFilter::new(),
        }
    }

    fn is_unused(&self) -> bool {
        self.sizes.load(Ordering::Relaxed) == 0
    }

    fn note(&self, mapping: &AddressDescriptor, size: u64) {
        self.sizes.fetch_or(size, Ordering::Relaxed);
        let kind = if mapping.global {
            &self.has_global
        } else {
            &self.has_non_global
        };
        kind.store(true, Ordering::Relaxed);
    }

    /// Start `generation`, in which no code has been read. The TLBs may keep
    /// their entries.
    fn restart(&mut self, generation: u64) {
        self.generation = generation;
        self.code.clear();
    }

    /// Start `generation` without a translation.
    fn clear(&mut self, generation: u64) {
        self.restart(generation);
        self.sizes = AtomicU64::new(0);
        self.has_global = AtomicBool::new(false);
        self.has_non_global = AtomicBool::new(false);
    }

    /// The first and the last page that a cached translation of `address` may
    /// cover: those of the largest block. `None` if there is no translation.
    fn covered_by(&self, address: u64) -> Option<(u64, u64)> {
        let size = 1u64 << self.sizes.load(Ordering::Relaxed).checked_ilog2()?;
        let first = address & !(size - 1) & !0xfff;
        Some((first, first | (size - 1) & !0xfff))
    }

    /// Whether an operation for `asid` applies to one of the translations, which
    /// were made for `own`.
    fn may_belong_to(&self, asid: Option<u16>, own: u16) -> bool {
        asid.is_none_or(|asid| asid == own) || self.has_global.load(Ordering::Relaxed)
    }
}

/// What selects the lower half of the address space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AddressSpaceId {
    ttbr0: u64,
    asid: u16,
}

/// The lower half of an address space that is not the current one.
struct AddressSpace {
    /// `None` if it holds nothing but tables that can be used again.
    id: Option<AddressSpaceId>,
    mappings: Mappings,
    tlb: LevelTlb,
    links: UserLinks,
    /// [`AddressSpaces::switches`] when it was set aside.
    last_use: u64,
}

/// A translation regime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Regime {
    /// EL1 and EL0.
    #[default]
    El1,
    El2,
    El3,
    /// EL2 with `HCR_EL2.E2H`, and EL0 below it. EL0 then has the TLBs and links
    /// that are those of the first regime otherwise.
    Host,
}

/// The address spaces of a regime that the CPU has left. Its TLBs and links stay
/// where they are, because every exception level has its own ones.
struct LeftRegime {
    /// The controls that it had. `None` if nothing is known about its mappings,
    /// and the TLBs and links are empty.
    controls: Option<MmuConfig>,
    current: AddressSpaceId,
    mappings: [Mappings; 2],
    set_aside: Vec<AddressSpace>,
}

/// The current address space and those that were set aside.
pub(crate) struct AddressSpaces {
    current: AddressSpaceId,
    /// The mappings of [`Half::BOTH`]. The TLBs and links of the current address
    /// space are those of the CPU.
    mappings: [Mappings; 2],
    set_aside: Vec<AddressSpace>,
    /// What the fields above are for.
    regime: Regime,
    /// The others of [`Regime::El1`], [`Regime::El2`] and [`Regime::El3`].
    left: [Option<Box<LeftRegime>>; 3],
    switches: u64,
    /// The last generation of any mappings.
    last_generation: u64,
}

impl Default for AddressSpaces {
    fn default() -> Self {
        Self {
            current: Default::default(),
            mappings: [Mappings::new(1), Mappings::new(2)],
            set_aside: Vec::new(),
            regime: Regime::default(),
            left: Default::default(),
            switches: 0,
            last_generation: 2,
        }
    }
}

impl AddressSpaces {
    fn half(&self, half: Half) -> &Mappings {
        &self.mappings[half as usize]
    }

    fn next_generation(&mut self) -> u64 {
        self.last_generation += 1;
        self.last_generation
    }

    /// The address spaces of every regime that were set aside.
    fn all_set_aside(&mut self) -> impl Iterator<Item = &mut AddressSpace> {
        let left = self.left.iter_mut().flatten();
        let others = left.flat_map(|regime| &mut regime.set_aside);
        self.set_aside.iter_mut().chain(others)
    }

    /// Exchange the current address spaces with those of `regime`.
    fn exchange(&mut self, regime: Regime) -> &mut LeftRegime {
        let generations = [self.next_generation(), self.next_generation()];
        let left = self.left[regime as usize].get_or_insert_with(|| {
            Box::new(LeftRegime {
                controls: None,
                current: Default::default(),
                mappings: generations.map(Mappings::new),
                set_aside: Vec::new(),
            })
        });
        std::mem::swap(&mut self.current, &mut left.current);
        std::mem::swap(&mut self.mappings, &mut left.mappings);
        std::mem::swap(&mut self.set_aside, &mut left.set_aside);
        left
    }

    /// Whether something is known about the mappings of another regime.
    fn knows_other_regimes(&self) -> bool {
        let mut left = self.left.iter().flatten();
        left.any(|regime| regime.controls.is_some())
    }
}

impl Aarch64JitState {
    /// Changes whenever the mapping of `va` may have changed. Never zero.
    #[inline]
    pub(super) fn mapping_generation(&self, va: u64) -> u64 {
        self.spaces.half(Half::of(va)).generation
    }

    /// Rely on the translation `mapping` of `va`, whose page or block has `size`
    /// bytes, until a `TLBI` or a change of the controls withdraws it.
    pub(super) fn note_mapping(&self, va: u64, mapping: &AddressDescriptor, size: u64) {
        self.spaces.half(Half::of(va)).note(mapping, size);
    }

    /// Rely on the mapping of the code at `va` in the current generation.
    pub(super) fn note_code_page(&self, va: u64) {
        self.spaces.half(Half::of(va)).code.insert(va);
    }

    /// What selects the lower half of the address space: `TTBR0` and the ASID.
    pub(super) fn current_address_space(&self) -> (u64, u16) {
        let AddressSpaceId { ttbr0, asid } = self.spaces.current;
        (ttbr0, asid)
    }

    /// Forget every translation of every address space.
    pub(in crate::aarch64) fn forget_translations(&mut self) {
        self.compat_notes.end_translations();
        if self.has_unreported_stores {
            self.compat_notes.note_changed_code();
        }
        self.forget_tlb_entries();
        self.forget_code_checks();
        let spaces = &mut self.spaces;
        for half in &mut spaces.mappings {
            half.clear(half.generation);
        }
        for regime in spaces.left.iter_mut().flatten() {
            regime.controls = None;
            for half in &mut regime.mappings {
                half.clear(half.generation);
            }
        }
    }

    /// Forget the pointers to pages, but not which mappings the code has.
    pub(super) fn forget_tlb_entries(&mut self) {
        self.compat_notes.note_stale_pointers();
        self.fast_tlb.invalidate_all();
        for space in self.spaces.all_set_aside() {
            space.tlb.clear();
        }
    }

    /// Compare every region with memory before it runs again.
    pub(super) fn forget_code_checks(&mut self) {
        self.forget_monitored_address();
        self.unlink_regions();
        let spaces = &mut self.spaces;
        let mut last_generation = spaces.last_generation;
        let mut restart = |mappings: &mut Mappings| {
            last_generation += 1;
            mappings.restart(last_generation);
        };
        spaces.mappings.iter_mut().for_each(&mut restart);
        for regime in spaces.left.iter_mut().flatten() {
            regime.mappings.iter_mut().for_each(&mut restart);
        }
        for space in spaces.all_set_aside() {
            restart(&mut space.mappings);
        }
        spaces.last_generation = last_generation;
    }

    /// Let native code return at its next exit, and at every one that leads to a
    /// region which the runtime has not entered since.
    pub(super) fn unlink_regions(&mut self) {
        self.links.invalidate(None);
        for space in self.spaces.all_set_aside() {
            self.links.invalidate_user(&mut space.links, None);
        }
    }

    /// Send the stores to every page through the slow path once more. It finds
    /// those to compiled code and to reserved addresses.
    pub(crate) fn forget_stores(&mut self) {
        self.compat_notes.note_stale_stores();
        self.fast_tlb.invalidate_writes();
        for space in self.spaces.all_set_aside() {
            space.tlb.clear_writes();
        }
    }

    /// Continue in the regime `next` instead of the current one, which has the
    /// controls `current`. Returns those that `next` had when the CPU left it, if
    /// its translations are still known.
    fn switch_regime(&mut self, next: Regime, current: &MmuConfig) -> Option<MmuConfig> {
        let previous = std::mem::replace(&mut self.spaces.regime, next);
        if previous == Regime::Host || next == Regime::Host {
            self.forget_translations();
            return None;
        }
        self.forget_monitored_address();
        self.spaces.exchange(previous).controls = Some(current.clone());
        self.spaces.exchange(next).controls.take()
    }

    /// Forget the translations of the current lower half or of the upper half.
    fn forget_half(&mut self, half: Half) {
        self.forget_monitored_address();
        self.fast_tlb.invalidate_half(half);
        self.links.invalidate(Some(half));
        if half == Half::Upper {
            for space in &mut self.spaces.set_aside {
                space.tlb.clear_half(half);
                self.links.invalidate_user(&mut space.links, Some(half));
            }
        }
        let generation = self.spaces.next_generation();
        self.spaces.mappings[half as usize].clear(generation);
    }

    /// Forget the address space at `index` of those that were set aside, and
    /// keep its tables.
    fn clear_set_aside(&mut self, index: usize) {
        let generation = self.spaces.next_generation();
        let space = &mut self.spaces.set_aside[index];
        space.id = None;
        space.mappings.clear(generation);
        space.tlb.clear();
        self.links.invalidate_user(&mut space.links, None);
    }

    /// An address space without content among those that were set aside. The one
    /// that was used least recently makes room for it.
    fn unused_address_space(&mut self) -> usize {
        let spaces = &mut self.spaces;
        if let Some(unused) = spaces.set_aside.iter().position(|space| space.id.is_none()) {
            return unused;
        }
        if spaces.set_aside.len() < SET_ASIDE {
            let generation = spaces.next_generation();
            spaces.set_aside.push(AddressSpace {
                id: None,
                mappings: Mappings::new(generation),
                tlb: LevelTlb::new(),
                links: Default::default(),
                last_use: 0,
            });
            return spaces.set_aside.len() - 1;
        }
        let ages = spaces.set_aside.iter().map(|space| space.last_use);
        let (oldest, _) = ages
            .enumerate()
            .min_by_key(|&(_, last_use)| last_use)
            .unwrap_or((0, 0));
        self.clear_set_aside(oldest);
        oldest
    }

    /// Exchange the current lower half with the one of `next`. Returns whether
    /// that was set aside before.
    fn switch_address_space(&mut self, next: AddressSpaceId) -> bool {
        if self.spaces.current == next {
            return false;
        }
        self.forget_monitored_address();
        self.fast_tlb.invalidate_kernel_lower_half();
        self.links.invalidate_kernel_lower_half();

        let spaces = &mut self.spaces;
        let previous = std::mem::replace(&mut spaces.current, next);
        spaces.switches += 1;
        let found = spaces
            .set_aside
            .iter()
            .position(|space| space.id == Some(next));
        let current_is_unused = spaces.half(Half::Lower).is_unused();
        let index = match found {
            Some(index) => index,
            // Linux passes through an address space without a page.
            None if current_is_unused => {
                let generation = spaces.next_generation();
                spaces.mappings[Half::Lower as usize].restart(generation);
                return false;
            }
            None => self.unused_address_space(),
        };
        let space = &mut self.spaces.set_aside[index];
        space.id = (!current_is_unused).then_some(previous);
        space.last_use = self.spaces.switches;
        std::mem::swap(
            &mut space.mappings,
            &mut self.spaces.mappings[Half::Lower as usize],
        );
        self.fast_tlb.swap_user(&mut space.tlb);
        self.links.swap_user(&mut space.links);
        found.is_some()
    }

    /// Forget the translations of `asid` that are not global.
    fn forget_address_space(&mut self, asid: u16) {
        self.compat_notes.end_address_space(asid);
        if self.spaces.current.asid == asid {
            self.forget_half(Half::Lower);
            let upper = self.spaces.half(Half::Upper);
            if upper.has_non_global.load(Ordering::Relaxed) {
                self.forget_half(Half::Upper);
            }
        }
        for index in 0..self.spaces.set_aside.len() {
            let id = self.spaces.set_aside[index].id;
            if id.is_some_and(|id| id.asid == asid) {
                self.clear_set_aside(index);
            }
        }
    }

    /// Forget the translation of `address` for `asid`, or for all of them.
    fn forget_page(&mut self, address: u64, asid: Option<u16>) {
        self.compat_notes.end_page(address);
        self.forget_monitored_address();
        let half = Half::of(address);
        let current = self.spaces.current.asid;
        let mappings = self.spaces.half(half);
        if mappings.may_belong_to(asid, current)
            && let Some((first, last)) = mappings.covered_by(address)
        {
            let has_code = mappings.code.intersects(first, last);
            self.fast_tlb.remove_pages(first, last);
            if half == Half::Upper {
                for space in &mut self.spaces.set_aside {
                    space.tlb.remove_pages(first, last);
                }
            }
            if has_code {
                self.links.invalidate(Some(half));
                if half == Half::Upper {
                    for space in &mut self.spaces.set_aside {
                        self.links.invalidate_user(&mut space.links, Some(half));
                    }
                }
                let generation = self.spaces.next_generation();
                self.spaces.mappings[half as usize].restart(generation);
            }
        }
        if half == Half::Lower {
            for index in 0..self.spaces.set_aside.len() {
                self.forget_page_set_aside(index, address, asid);
            }
        }
    }

    /// As [`Self::forget_page`] for the address space at `index` of those that
    /// were set aside, and an `address` in the lower half.
    fn forget_page_set_aside(&mut self, index: usize, address: u64, asid: Option<u16>) {
        let space = &mut self.spaces.set_aside[index];
        let Some(id) = space.id else {
            return;
        };
        if !space.mappings.may_belong_to(asid, id.asid) {
            return;
        }
        let Some((first, last)) = space.mappings.covered_by(address) else {
            return;
        };
        space.tlb.remove_pages(first, last);
        if space.mappings.code.intersects(first, last) {
            self.links.invalidate_user(&mut space.links, None);
            let generation = self.spaces.next_generation();
            self.spaces.set_aside[index].mappings.restart(generation);
        }
    }

    /// Number of address spaces that a switch can take up again.
    #[cfg(test)]
    pub(super) fn address_spaces_set_aside(&self) -> usize {
        let spaces = self.spaces.set_aside.iter();
        spaces.filter(|space| space.id.is_some()).count()
    }
}

impl AArch64Cpu {
    /// What selects the lower half with the table base registers of `config` and
    /// the current `TCR`.
    fn address_space_id(&self, config: &MmuConfig) -> AddressSpaceId {
        let controls = self.pauth_controls();
        let tcr = self.sysregs.bank(controls.regime_el() as u8).tcr;
        let ttbr = if tcr & TCR_A1 != 0 && controls.two_ranges() {
            config.ttbr1
        } else {
            config.ttbr0
        };
        AddressSpaceId {
            ttbr0: config.ttbr0,
            asid: asid_in(ttbr, tcr),
        }
    }

    /// Drop every cached translation. Must be called whenever translations,
    /// permissions, or endian/alignment controls change.
    pub fn invalidate_jit_fast_tlb(&mut self) {
        self.jit_count(|stats| stats.tlb_flushes += 1);
        self.jit.forget_translations();
        self.jit.spaces.current = self.address_space_id(self.mmu.config());
    }

    /// Start again with the translation controls of the CPU, whatever they were before.
    pub(in crate::aarch64) fn jit_restart_address_spaces(&mut self) {
        self.jit.forget_translations();
        self.jit.spaces.regime = self.translation_regime();
        self.jit.spaces.current = self.address_space_id(self.mmu.config());
    }

    fn translation_regime(&self) -> Regime {
        let controls = self.pauth_controls();
        match controls.regime_el() {
            1 => Regime::El1,
            2 if controls.two_ranges() => Regime::Host,
            2 => Regime::El2,
            _ => Regime::El3,
        }
    }

    /// Follow the change of the translation controls from `before` to the current
    /// ones. Another process only has another lower half and another ASID.
    pub(in crate::aarch64) fn jit_translation_changed(&mut self, before: &MmuConfig) {
        let regime = self.translation_regime();
        let after = self.mmu.config();
        let resumed;
        let before = if regime == self.jit.spaces.regime {
            before
        } else {
            resumed = self.jit.switch_regime(regime, before);
            let Some(before) = &resumed else {
                self.jit.spaces.current = self.address_space_id(after);
                return;
            };
            before
        };
        if after == before {
            return;
        }
        let same_kernel = *before
            == MmuConfig {
                ttbr0: before.ttbr0,
                ttbr1: before.ttbr1 & TTBR_ASID | after.ttbr1 & !TTBR_ASID,
                ..after.clone()
            };
        if !same_kernel {
            self.invalidate_jit_fast_tlb();
            return;
        }
        let next = self.address_space_id(after);
        let upper = self.jit.spaces.half(Half::Upper);
        if next.asid != self.jit.spaces.current.asid && upper.has_non_global.load(Ordering::Relaxed)
        {
            self.jit.forget_half(Half::Upper);
        }
        let resumed = self.jit.switch_address_space(next);
        self.jit_count(|stats| {
            stats.space_switches += 1;
            stats.resumed_spaces += u64::from(resumed);
        });
    }

    /// Apply a `TLBI` of this CPU or of a peer.
    pub(in crate::aarch64) fn jit_invalidate_translations(&mut self, operation: TlbInvalidation) {
        // The operation does not say which regime it is for.
        let concerns_all =
            operation != TlbInvalidation::Stores && self.jit.spaces.knows_other_regimes();
        let operation = if concerns_all {
            TlbInvalidation::All
        } else {
            operation
        };
        match operation {
            TlbInvalidation::All => self.invalidate_jit_fast_tlb(),
            TlbInvalidation::AddressSpace(asid) => {
                self.jit_count(|stats| stats.space_flushes += 1);
                self.jit.forget_address_space(asid);
            }
            TlbInvalidation::Page { address, asid } => {
                self.jit_count(|stats| stats.page_flushes += 1);
                self.jit.forget_page(address, asid);
            }
            TlbInvalidation::Stores => self.jit.forget_stores(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_filter_finds_every_page_that_was_added() {
        let mut filter = PageFilter::new();
        assert!(!filter.intersects(0, !0xfff), "empty");
        filter.insert(0x1234_5000);
        assert!(filter.intersects(0x1234_5000, 0x1234_5000));
        assert!(filter.intersects(0x1234_0000, 0x1234_f000));
        assert!(filter.intersects(0, !0xfff), "all pages");
        assert!(!filter.intersects(0x1234_4000, 0x1234_4000));
        assert!(!filter.intersects(0x1234_6000, 0x1240_0000));
        filter.clear();
        assert!(!filter.intersects(0x1234_5000, 0x1234_5000), "cleared");
    }

    #[test]
    fn a_page_belongs_to_the_largest_block_that_is_in_use() {
        let mut mappings = Mappings::new(1);
        assert_eq!(mappings.covered_by(0x1234_5000), None);
        for (size, expected) in [
            (0x1000, (0x1234_5000, 0x1234_5000)),
            (0x4000, (0x1234_4000, 0x1234_7000)),
            (0x20_0000, (0x1220_0000, 0x123f_f000)),
            // A smaller page does not change it.
            (0x1000, (0x1220_0000, 0x123f_f000)),
        ] {
            mappings.sizes.fetch_or(size, Ordering::Relaxed);
            assert_eq!(
                mappings.covered_by(0x1234_5000),
                Some(expected),
                "{size:#x}"
            );
        }
        mappings.clear(2);
        assert!(mappings.is_unused());
    }
}
