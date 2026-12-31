//! The guest memory that compiled code was read from.
//!
//! Variables often follow the code that uses them in the small memories of these
//! processors, so every halfword of code is known. A write to one starts a new
//! generation, in which every region compares its source with memory before it
//! runs again.

use std::collections::HashMap;

const PAGE_SHIFT: u32 = 12;
/// The halfwords of a page, by the bits of these words.
const WORDS: usize = 32;

/// A write with the bytes it replaced.
#[derive(Clone, Debug)]
pub(super) struct LoggedWrite {
    pub address: u32,
    pub old: Vec<u8>,
}

#[derive(Debug)]
pub(in crate::cortex_m) struct CodeMap {
    /// The halfwords of each page that hold code, by page number.
    pages: HashMap<u32, Box<[u64; WORDS]>>,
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

/// The bits of the halfwords that hold the bytes from `first` to `last` of a
/// page, by the index of their word.
fn halfwords(first: u32, last: u32) -> impl Iterator<Item = (usize, u64)> {
    let index = |address: u32| (address & 0xFFF) >> 1;
    let (first, last) = (index(first), index(last));
    (first >> 6..=last >> 6).map(move |word| {
        let from = first.max(word << 6) & 63;
        let to = last.min(word << 6 | 63) & 63;
        (word as usize, u64::MAX << from & u64::MAX >> (63 - to))
    })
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
            let words = self.pages.entry(page).or_insert_with(|| {
                new.push(page << PAGE_SHIFT);
                Box::new([0; WORDS])
            });
            for (word, bits) in halfwords(first, last) {
                words[word] |= bits;
            }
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

    /// Whether a write of `size` bytes at `address` reaches code.
    #[inline]
    pub(super) fn covers(&self, address: u32, size: u32) -> bool {
        let last = address.saturating_add(size - 1);
        if !self.may_hold_code(address >> PAGE_SHIFT) && !self.may_hold_code(last >> PAGE_SHIFT) {
            return false;
        }
        Self::split(address, size).any(|(page, first, last)| {
            self.pages.get(&page).is_some_and(|words| {
                halfwords(first, last).any(|(word, bits)| words[word] & bits != 0)
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_byte_of_code_is_known() {
        // At the start and the end of a page, across words and pages, and one
        // halfword.
        let runs = [
            (0x1000, 6),
            (0x107E, 2),
            (0x10FC, 0x108),
            (0x1FFE, 4),
            (0x5002, 2),
        ];
        let mut map = CodeMap::default();
        assert_eq!(map.add(0x1FFE, 4), [0x1000, 0x2000]);
        for (address, size) in runs {
            map.add(address, size);
        }
        let holds_code = |byte: u32| {
            runs.iter()
                .any(|&(address, size)| (address..address + size).contains(&byte))
        };
        for address in (0xFC0..0x2040).chain(0x4FF0..0x5020) {
            for size in [1, 2, 4, 8, 60] {
                let expected = (address..address + size).any(holds_code);
                assert_eq!(map.covers(address, size), expected, "{address:#x}, {size}");
            }
        }
    }
}
