//! Discards compiled code whose guest instructions may have changed.
//!
//! `jit.code_pages` holds the physical 4 KiB pages that compiled regions were
//! read from. Software may write code through one mapping, run it through
//! another and maintain the instruction cache by either address, as Linux does
//! when it patches its text through the fixmap. Only the physical page
//! identifies the code in all three cases.
//!
//! The architecture requires `IC IVAU` or `IC IALLU*` before modified
//! instructions execute. Every store to a code page, atomic and exclusive ones
//! included, invalidates as well, so that code which omits the maintenance does
//! not run stale regions here.
//!
//! Native code for AArch32 state has a set of its own in `jit.compat_notes`, which
//! every function here tells about the change.

use super::*;

/// Compiled code to discard at the next instruction boundary. A region that is
/// executing leaves native code first.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) enum StaleCode {
    /// Every region is current.
    #[default]
    None,
    /// Regions read from these physical pages are stale.
    Pages(Vec<u64>),
    /// Every region may be stale.
    All,
}

impl StaleCode {
    /// Whether a region has to be discarded.
    #[inline]
    pub(crate) fn is_pending(&self) -> bool {
        *self != Self::None
    }
}

/// Whether one of the `(virtual, physical)` source pages is in `stale`.
fn reads_stale_page(source_pages: &[(u64, u64)], stale: &[u64]) -> bool {
    source_pages.iter().any(|(_, page)| stale.contains(page))
}

impl AArch64Cpu {
    /// Track the physical page `page` as a source of compiled code, so that a
    /// store to it invalidates that code. The page may hold data that native
    /// code has already written through any mapping, so no write-TLB entry may
    /// survive.
    pub(super) fn jit_register_code_page(&mut self, page: u64) {
        if self.jit.code_pages.insert(page) {
            self.jit.forget_stores();
        }
    }

    /// Discard the code of the physical page `page`, if there is any.
    pub(crate) fn jit_invalidate_code_page(&mut self, page: u64) {
        self.jit.compat_notes.note_changed_page(page);
        self.jit_discard_code_page(page);
    }

    /// Discard the A64 code of the physical page `page`, if there is any.
    fn jit_discard_code_page(&mut self, page: u64) {
        if !self.jit.code_pages.contains(&page) {
            return;
        }
        // Native code then returns at its next exit.
        self.jit.unlink_regions();
        match &mut self.jit.stale_code {
            StaleCode::None => self.jit.stale_code = StaleCode::Pages(vec![page]),
            StaleCode::Pages(pages) if !pages.contains(&page) => pages.push(page),
            StaleCode::Pages(_) | StaleCode::All => {}
        }
    }

    /// Discard all compiled code.
    pub(crate) fn jit_invalidate_all_code(&mut self) {
        self.jit.compat_notes.note_changed_code();
        self.jit.unlink_regions();
        self.jit.stale_code = StaleCode::All;
    }

    /// Discard the code that was compiled from the `len` bytes at the physical
    /// address `start`, which the owner of the memory changed.
    pub fn discard_native_code_in(&mut self, start: u64, len: u64) {
        let range = start & !0xfff..start.saturating_add(len);
        let pages = self.jit.code_pages.iter().copied();
        let changed: Vec<u64> = pages.filter(|page| range.contains(page)).collect();
        for page in changed {
            self.jit_discard_code_page(page);
        }
        self.jit.compat_notes.note_changed_range(start, len);
        // An instruction that did not compile before may be another one now.
        self.jit.ineligible.clear();
    }

    /// Compare all compiled code with memory before it runs again, because the
    /// code can have changed without a report.
    pub fn recheck_native_code(&mut self) {
        self.jit.compat_notes.note_changed_code();
        self.jit.forget_code_checks();
    }

    /// Whether a region has instructions of the physical page `page`.
    #[cfg(feature = "test-instrumentation")]
    pub fn has_native_code_of(&self, page: u64) -> bool {
        let regions = self.jit.multi_cache.values();
        regions
            .flat_map(|region| region.source.physical_pages())
            .any(|source| source == page)
    }

    /// Note a completed guest write of `width` bytes at physical address `pa`.
    #[inline]
    pub(crate) fn jit_note_write(&mut self, pa: u64, width: usize) {
        self.jit.compat_notes.note_store(pa, width);
        if self.jit.code_pages.is_empty() {
            return;
        }
        let first = pa & !0xfff;
        let last = pa.wrapping_add(width as u64).wrapping_sub(1) & !0xfff;
        self.jit_discard_code_page(first);
        if last != first {
            self.jit_discard_code_page(last);
        }
    }

    /// Discard the code that an instruction-cache maintenance operation covers:
    /// the physical page of the address `operand`, or all code for operations
    /// without one. Returns that page for the other CPUs of a cluster.
    ///
    /// An operand that does not translate gives no page. The operation does not
    /// fault here, so all code is discarded instead.
    pub(in crate::aarch64) fn jit_maintain_code(&mut self, operand: Option<u64>) -> Option<u64> {
        let page = operand
            .and_then(|va| self.translate_address(va & !0xfff, false, false).ok())
            .map(|pa| pa & !0xfff);
        match page {
            Some(page) => self.jit_invalidate_code_page(page),
            None => self.jit_invalidate_all_code(),
        }
        page
    }

    /// Apply the maintenance that other CPUs broadcast since epoch `seen`. Only
    /// the page of the latest operation is known.
    pub(super) fn jit_apply_remote_maintenance(&mut self, seen: u64, epoch: u64, page: u64) {
        if epoch.wrapping_sub(seen) == 1 && page != u64::MAX {
            self.jit_invalidate_code_page(page);
        } else {
            self.jit_invalidate_all_code();
        }
    }

    /// Discard the regions that writes or cache maintenance made stale. Called
    /// between instructions, never while a region executes.
    #[inline]
    pub(crate) fn jit_drain_smc(&mut self) {
        if self.jit.stale_code.is_pending() {
            self.jit_discard_stale_code();
        }
    }

    #[cold]
    fn jit_discard_stale_code(&mut self) {
        self.jit_count(|stats| stats.code_flushes += 1);
        // The changed code may now start with a compilable instruction.
        self.jit.ineligible.clear();
        match std::mem::take(&mut self.jit.stale_code) {
            StaleCode::None => {}
            StaleCode::Pages(pages) => {
                self.jit.multi_cache.retain(|_, region| {
                    !region
                        .source
                        .physical_pages()
                        .any(|page| pages.contains(&page))
                });
                self.jit.cache.retain(|_, region| {
                    region
                        .as_ref()
                        .is_none_or(|region| !reads_stale_page(&region.source_pages, &pages))
                });
                self.jit.code_pages.retain(|page| !pages.contains(page));
            }
            StaleCode::All => {
                self.jit.cache.clear();
                self.jit.hot.clear();
                self.jit.multi_cache.clear();
                self.jit.arrivals.clear();
                self.jit.code_pages.clear();
                self.jit.forget_translations();
            }
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            self.jit.slices = Default::default();
        }
    }
}
