//! Pages with code, whose changes the CPU has to notice.
//!
//! [`Mmu::note_smc`] compares the linear address of a store with those of the
//! code. A guest can also change code through another mapping of the page, as
//! Linux and dual-mapping JIT compilers do. Processors see that store too, so
//! the MMU remembers where the native code of its CPU lies in host memory.

use super::*;
use crate::int_hash::{IntMap, IntSet};

const PAGE_MASK: usize = 0xFFF;
const PAGE_SHIFT: u32 = 12;

/// Linear page addresses of the native code of one CPU for the number of each
/// host page. The CPU has registered every page of the map in the directory of
/// code pages.
pub(super) type CodeMappings = IntMap<usize, Vec<u64>>;

/// Number of 64-bit words in the filter, which distinguishes the pages of 2 GiB.
const FILTER_WORDS: usize = 1 << 13;

/// Linear pages from which the CPU has executed code.
pub(super) struct LinearCodePages {
    /// A clear bit tells that no page with these low bits of its number is a
    /// member, so that most stores need no search.
    filter: Box<[u64; FILTER_WORDS]>,
    /// Numbers of the pages.
    pages: IntSet<u64>,
    /// Page that was added last. Consecutive instructions usually share it.
    last: u64,
}

impl Default for LinearCodePages {
    fn default() -> Self {
        Self {
            filter: Box::new([0; FILTER_WORDS]),
            pages: IntSet::default(),
            last: Self::NONE,
        }
    }
}

impl LinearCodePages {
    /// Not a page number, because these have at most 52 bits.
    const NONE: u64 = u64::MAX;

    #[inline(always)]
    fn position(page: u64) -> (usize, u64) {
        let bit = page as usize % (FILTER_WORDS * 64);
        (bit / 64, 1 << (bit % 64))
    }

    #[inline(always)]
    fn contains(&self, vaddr: u64) -> bool {
        let page = vaddr >> PAGE_SHIFT;
        let (word, bit) = Self::position(page);
        self.filter[word] & bit != 0 && self.pages.contains(&page)
    }

    /// Add the page of `vaddr`. Returns whether it is new.
    #[inline(always)]
    fn insert(&mut self, vaddr: u64) -> bool {
        let page = vaddr >> PAGE_SHIFT;
        if page == self.last {
            return false;
        }
        self.last = page;
        let (word, bit) = Self::position(page);
        self.filter[word] |= bit;
        self.pages.insert(page)
    }

    fn remove(&mut self, vaddr: u64) {
        let page = vaddr >> PAGE_SHIFT;
        self.pages.remove(&page);
        if self.last == page {
            self.last = Self::NONE;
        }
    }

    fn clear(&mut self) {
        self.filter.fill(0);
        self.pages.clear();
        self.last = Self::NONE;
    }
}

/// When the CPU has to compare the source of its native code with the memory.
///
/// Stores of other CPUs, of devices and through `rax_memory::reservations` are
/// counted for each page. The owner of the CPU can also store to the memory
/// directly while the CPU does not run, and nobody counts these stores. As with
/// every change from outside, a processor has to observe them behind its next
/// serializing instruction (Intel SDM Vol. 3A, "Handling Self- and
/// Cross-Modifying Code").
#[cfg(feature = "smir-jit")]
#[repr(C)]
pub(super) struct SourceChecks {
    /// The owner has had control since the last comparison.
    is_due: bool,
    /// Another CPU can still store to a page of the code that it does not know
    /// as such. Native code reads this byte together with the one in front of it.
    peers_may_store: bool,
    /// The owner makes no store that would need a comparison.
    owner_reports_stores: bool,
    /// Number of comparisons that were necessary. It fits into the upper half of
    /// the key of [`Mmu::jit_exec_validation_key`].
    generation: u32,
}

#[cfg(feature = "smir-jit")]
impl Default for SourceChecks {
    fn default() -> Self {
        Self {
            generation: 0,
            is_due: true,
            owner_reports_stores: false,
            peers_may_store: false,
        }
    }
}

#[cfg(feature = "smir-jit")]
impl SourceChecks {
    /// Contribution to the key under which regions may run without a check.
    #[inline(always)]
    pub(super) fn key(&self) -> u64 {
        u64::from(self.generation) << 32
    }

    /// Number of comparisons that were necessary until now.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn generation(&self) -> u32 {
        self.generation
    }

    /// Two bytes that are zero unless the next serializing instruction requires
    /// a comparison.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn pending(&self) -> *const u16 {
        const {
            assert!(std::mem::offset_of!(SourceChecks, is_due) == 0);
            assert!(std::mem::offset_of!(SourceChecks, peers_may_store) == 1);
            assert!(std::mem::align_of::<SourceChecks>() >= 2);
        }
        std::ptr::from_ref(self).cast()
    }
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
impl Mmu {
    /// The owner of the CPU can store to the memory now, or could until now.
    #[inline(always)]
    pub(crate) fn owner_may_store(&mut self) {
        self.source_checks.is_due |= !self.source_checks.owner_reports_stores;
    }

    /// See [`VCpu::set_owner_reports_stores`](rax_contracts::VCpu::set_owner_reports_stores).
    pub(crate) fn set_owner_reports_stores(&mut self, reports: bool) {
        self.source_checks.owner_reports_stores = reports;
        // Stores of the time before the statement have not been reported.
        self.source_checks.is_due = true;
    }

    /// Let native code observe stores that nobody has reported before it runs
    /// again.
    #[inline(always)]
    pub(crate) fn serialize_native_code(&mut self) {
        if self.source_checks.is_due || self.source_checks.peers_may_store {
            self.request_source_comparison();
        }
    }

    #[cold]
    fn request_source_comparison(&mut self) {
        let checks = &mut self.source_checks;
        checks.is_due = false;
        // The comparison comes after this answer, so it is the last one if all
        // other CPUs report their stores now.
        checks.peers_may_store &= !self.code_pages.peers_report_stores(self.kick.as_ref());
        checks.generation = checks.generation.wrapping_add(1);
    }

    /// Number of the comparison that has to confirm the source of a region. None
    /// if the memory can have changed since then without a report.
    #[inline(always)]
    pub(crate) fn source_comparison(&self) -> Option<u32> {
        (!self.source_checks.is_due).then_some(self.source_checks.generation)
    }

    /// Whether the RAM at `paddr` holds `code`, which does not cross the end of
    /// a page. False if a device answers there.
    pub(crate) fn holds_code(&self, paddr: u64, code: &[u8]) -> bool {
        const CHUNK: usize = 64;
        debug_assert!((paddr & 0xFFF) as usize + code.len() <= 0x1000);
        if self.page_has_device(paddr) {
            return false;
        }
        let mut current = [0; CHUNK];
        let addresses = (paddr..).step_by(CHUNK);
        code.chunks(CHUNK).zip(addresses).all(|(expected, paddr)| {
            let current = &mut current[..expected.len()];
            self.read_phys(paddr, current).is_ok() && *current == *expected
        })
    }
}

impl Mmu {
    /// Mark a page as containing executed code.
    /// Called by direct instruction fetch and before a native JIT region uses
    /// instruction bytes from the page.
    #[inline(always)]
    pub fn mark_code_page(&mut self, vaddr: u64) {
        if self.linear_code.insert(vaddr) {
            #[cfg(feature = "smir-jit")]
            self.jit_fast_tlb.remove_writes_at(vaddr & !0xFFF);
        }
    }

    /// Check if a page has been marked as code.
    /// Called when writing to memory to detect self-modifying code.
    #[inline(always)]
    pub fn is_code_page(&self, vaddr: u64) -> bool {
        self.linear_code.contains(vaddr)
    }

    /// Forget a page after everything that was derived from its contents. The
    /// next use of code in the page marks it again.
    pub(crate) fn unmark_code_page(&mut self, vaddr: u64) {
        self.linear_code.remove(vaddr);
    }

    /// Record that `vaddr` was written, if it lies on a known code page (SMC).
    /// Called from every `write_u*` entry point so no store can bypass SMC
    /// detection. The vcpu drains [`Self::take_smc_dirty`] each instruction.
    #[inline(always)]
    pub(super) fn note_smc(&mut self, vaddr: u64) {
        if self.is_code_page(vaddr) {
            self.journal_code_page(vaddr & !0xFFF);
        }
    }

    /// True if any code page has been written since the last drain (cheap guard
    /// for the per-instruction hot path).
    #[inline(always)]
    pub fn has_smc_dirty(&self) -> bool {
        !self.smc_dirty_pages.is_empty()
    }

    /// Take and clear the set of code-page bases written since the last drain.
    pub fn take_smc_dirty(&mut self) -> Vec<u64> {
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        {
            self.native_chain_stop = 0;
        }
        std::mem::take(&mut self.smc_dirty_pages)
    }

    /// Forget every page with code. The caller drops the decoded and compiled
    /// code itself.
    #[inline]
    pub fn clear_code_pages(&mut self) {
        self.linear_code.clear();
        self.code_mappings.values_mut().for_each(Vec::clear);
        self.code_page_epoch = self.code_page_epoch.wrapping_add(1);
        if self.code_page_epoch == 0 {
            self.code_page_epoch = 1;
        }
    }

    /// Current monotonic epoch of the marked code pages (`>= 1`).
    #[inline(always)]
    pub(crate) fn code_page_epoch(&self) -> u64 {
        self.code_page_epoch
    }

    /// Register the physical page of the native code at `vaddr`. A CPU that
    /// stores to that page then raises `kick_bits::SMC` in the others, and this
    /// one stores to it without the write fast-TLB.
    pub fn mark_code_page_in_directory(&mut self, vaddr: u64, sregs: &SystemRegisters) {
        self.mark_code_page(vaddr);
        let Ok(paddr) = self.translate(vaddr, AccessType::Execute, sregs) else {
            return;
        };
        let Some(host) = self.ram_ptr::<1>(paddr) else {
            return;
        };

        let mappings = self
            .code_mappings
            .entry(host >> PAGE_SHIFT)
            .or_insert_with(|| {
                self.code_pages.mark_code_page(host, self.kick.as_ref());
                #[cfg(feature = "smir-jit")]
                {
                    self.source_checks.peers_may_store = true;
                }
                Vec::new()
            });
        let page = vaddr & !(PAGE_MASK as u64);
        if !mappings.contains(&page) {
            mappings.push(page);
            #[cfg(feature = "smir-jit")]
            self.jit_fast_tlb
                .remove_writes_to((host & !PAGE_MASK) as u64);
        }
    }

    /// Number of stores to the physical page at `paddr`, if the page is RAM
    /// that this CPU has registered as code. The count never misses a store
    /// between two calls that return a number.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn code_write_epoch(&self, paddr: u64) -> Option<u64> {
        let host = self.ram_ptr::<1>(paddr)?;
        self.code_mappings
            .contains_key(&(host >> PAGE_SHIFT))
            .then(|| self.code_pages.page_write_epoch(host))
    }

    /// Whether this CPU has native code in the page at the host address `host`.
    #[inline(always)]
    pub(super) fn has_own_code(&self, host: usize) -> bool {
        self.code_pages.is_code_page(host)
            && self
                .code_mappings
                .get(&(host >> PAGE_SHIFT))
                .is_some_and(|mappings| !mappings.is_empty())
    }

    /// Whether the page at `vaddr`, which is mapped to `paddr`, has code that
    /// this CPU has executed there or native code from another mapping.
    #[inline(always)]
    pub(crate) fn page_has_code(&self, vaddr: u64, paddr: u64) -> bool {
        self.is_code_page(vaddr)
            || self
                .ram_ptr::<1>(paddr)
                .is_some_and(|host| self.has_own_code(host))
    }

    /// Whether this CPU has native code in the physical page at `vaddr`, which
    /// can be another mapping than the one of the code.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    pub(crate) fn aliases_own_code(&mut self, vaddr: u64, sregs: &SystemRegisters) -> bool {
        // A store that faults later must not set the dirty bit.
        let Ok(paddr) = self.translate(vaddr, AccessType::Read, sregs) else {
            return false;
        };
        self.ram_ptr::<1>(paddr)
            .is_some_and(|host| self.has_own_code(host))
    }

    /// Whether a store to the bytes from `first` to `last`, which reach at most
    /// two pages, changes code of this CPU, also through another mapping.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    pub(crate) fn store_hits_own_code(
        &mut self,
        first: u64,
        last: u64,
        sregs: &SystemRegisters,
    ) -> bool {
        [first, last]
            .into_iter()
            .any(|address| self.is_code_page(address) || self.aliases_own_code(address, sregs))
    }

    /// Report a store of `len` bytes at the host address `host` to every CPU
    /// with native code there.
    #[inline(always)]
    pub(super) fn notify_code_write(&mut self, host: usize, len: usize) {
        if self
            .code_pages
            .notify_write_host(host, len, self.kick.as_ref())
        {
            self.journal_host_pages(host, len);
        }
    }

    /// The directory does not notify the CPU that stores. Its regions mark
    /// their pages again when they are compiled again.
    #[cold]
    fn journal_host_pages(&mut self, host: usize, len: usize) {
        for page in host >> PAGE_SHIFT..(host + len).div_ceil(PAGE_MASK + 1) {
            let mappings = self.code_mappings.get_mut(&page).map(std::mem::take);
            for address in mappings.unwrap_or_default() {
                self.journal_code_page(address);
            }
        }
    }

    /// Drop the code of the linear page `page` at the next instruction boundary.
    pub(crate) fn journal_code_page(&mut self, page: u64) {
        if !self.smc_dirty_pages.contains(&page) {
            self.smc_dirty_pages.push(page);
        }
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        {
            self.native_chain_stop = 1;
        }
    }

    /// Value of `GuestRegs::source_checks` and
    /// `X86A64ExtState::unconfirmed_code_ptr`.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[inline(always)]
    pub(crate) fn native_source_checks(&self) -> u64 {
        self.source_checks.pending() as u64
    }

    /// Word for `GuestRegs::chain_stop`: native code must not enter another
    /// region while [`Self::take_smc_dirty`] would return a page.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    pub(crate) fn native_chain_stop(&self) -> *const u64 {
        &raw const self.native_chain_stop
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_pages_are_exact() {
        const CODE: u64 = 0x40_0000;
        // The same place in the filter.
        const DATA: u64 = CODE + ((FILTER_WORDS as u64 * 64) << PAGE_SHIFT);
        let mut pages = LinearCodePages::default();
        assert!(pages.insert(CODE + 0x10));
        assert!(!pages.insert(CODE + 0xFFF));
        assert!(pages.contains(CODE + 0x800));
        assert!(!pages.contains(DATA));
        assert!(!pages.contains(CODE + 0x1000));

        assert!(pages.insert(DATA));
        pages.remove(DATA + 1);
        assert!(!pages.contains(DATA));
        assert!(pages.contains(CODE));
        assert!(pages.insert(DATA), "the page that was added last");

        pages.clear();
        assert!(!pages.contains(CODE) && !pages.contains(DATA));
        assert!(pages.insert(CODE));
    }
}
