//! The guest memory that compiled code was read from.
//!
//! Code and data often share a page in the small memories of these processors,
//! so code is tracked in granules of 64 bytes. A write to a granule that holds
//! code starts a new generation, in which every region compares its source
//! with memory before it runs again.

use std::collections::HashMap;

const PAGE_SHIFT: u32 = 12;
const GRANULE_SHIFT: u32 = 6;

/// A write with the bytes it replaced.
#[derive(Clone, Debug)]
pub(super) struct LoggedWrite {
    pub address: u32,
    pub old: Vec<u8>,
}

#[derive(Debug)]
pub(in crate::cortex_m) struct CodeMap {
    /// The granules of each page that hold code, by page number.
    pages: HashMap<u32, u64>,
    /// One bit for each value of the low 12 bits of the page numbers above.
    filter: Box<[u64; 64]>,
    generation: u64,
    /// The writes of a verified run.
    pub(super) log: Option<Vec<LoggedWrite>>,
}

impl Default for CodeMap {
    fn default() -> Self {
        CodeMap {
            pages: HashMap::new(),
            filter: Box::new([0; 64]),
            generation: 1,
            log: None,
        }
    }
}

fn granules(address: u32, last: u32) -> u64 {
    let granule = |address: u32| (address >> GRANULE_SHIFT) & 63;
    (u64::MAX << granule(address)) & (u64::MAX >> (63 - granule(last)))
}

impl CodeMap {
    /// The current code generation. Never 0.
    pub(super) fn generation(&self) -> u64 {
        self.generation
    }

    /// Makes every region compare its source with memory before it runs.
    pub(super) fn start_generation(&mut self) {
        self.generation += 1;
    }

    /// Forgets all code.
    pub(super) fn clear(&mut self) {
        self.pages.clear();
        self.filter.fill(0);
    }

    /// The pages of the `size` bytes at `address`, with the first and last
    /// address in each.
    fn split(address: u32, size: u32) -> impl Iterator<Item = (u32, u32, u32)> {
        let last = address.saturating_add(size - 1);
        (address >> PAGE_SHIFT..=last >> PAGE_SHIFT).map(move |page| {
            let start = page << PAGE_SHIFT;
            (page, address.max(start), last.min(start | 0xFFF))
        })
    }

    /// The addresses of the pages with the `size` bytes at `address`.
    pub(super) fn pages(address: u32, size: u32) -> impl Iterator<Item = u32> {
        Self::split(address, size).map(|(page, _, _)| page << PAGE_SHIFT)
    }

    /// Records code. Returns the page addresses that held none before.
    pub(super) fn add(&mut self, address: u32, size: u32) -> Vec<u32> {
        let mut new = Vec::new();
        for (page, first, last) in Self::split(address, size) {
            let bits = self.pages.entry(page).or_insert_with(|| {
                new.push(page << PAGE_SHIFT);
                0
            });
            *bits |= granules(first, last);
            self.filter[(page >> 6 & 63) as usize] |= 1 << (page & 63);
        }
        new
    }

    fn may_hold_code(&self, page: u32) -> bool {
        self.filter[(page >> 6 & 63) as usize] & 1 << (page & 63) != 0
    }

    /// Whether the page at `address` holds code.
    pub(super) fn is_code_page(&self, address: u32) -> bool {
        let page = address >> PAGE_SHIFT;
        self.may_hold_code(page) && self.pages.contains_key(&page)
    }

    /// Whether a write of `size` bytes at `address` reaches a granule that
    /// holds code.
    #[inline]
    pub(super) fn covers(&self, address: u32, size: u32) -> bool {
        let last = address.saturating_add(size - 1);
        if !self.may_hold_code(address >> PAGE_SHIFT) && !self.may_hold_code(last >> PAGE_SHIFT) {
            return false;
        }
        Self::split(address, size).any(|(page, first, last)| {
            self.pages
                .get(&page)
                .is_some_and(|bits| bits & granules(first, last) != 0)
        })
    }
}
