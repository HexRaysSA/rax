//! What a chunk knows about guest memory.
//!
//! The shadow starts empty with every chunk. A read whose bytes are all known
//! and unchanged costs nothing in the recording.

use crate::spans::{Bits, mark};

/// Bytes of a shadow page.
const PAGE: usize = 1 << PAGE_BITS;
const PAGE_BITS: u32 = 12;
/// Marks a free entry of the page table. No page has this number, because
/// page numbers have at most 52 bits.
const FREE: u64 = u64::MAX;

#[derive(Clone)]
struct Page {
    bytes: [u8; PAGE],
    /// One bit for every byte.
    known: Bits,
    /// Bytes that were known and are not any more.
    forgotten: Bits,
    number: u64,
    /// [`READ`] and [`WRITTEN`].
    uses: u8,
}

/// The chunk read from the page.
pub const READ: u8 = 1;
/// The page changed during the chunk.
pub const WRITTEN: u8 = 2;

/// What the shadow knew about the place of a read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Found {
    /// The value that was read.
    Same = 0,
    Other = 1,
    /// At least one byte was not known.
    Nothing = 2,
}

/// Memory contents that the instructions of a chunk have shown so far.
#[derive(Clone)]
pub struct Shadow {
    /// Open-addressed table of page numbers and positions in `pages`.
    table: Vec<(u64, u32)>,
    pages: Vec<Box<Page>>,
    /// Pages in use; the others wait for the next chunk.
    used: usize,
    /// Entries that were used last, by the low bits of the page number.
    recent: [(u64, u32); RECENT],
}

const RECENT: usize = 16;

impl Default for Shadow {
    fn default() -> Self {
        Self {
            table: vec![(FREE, 0); 256],
            pages: Vec::new(),
            used: 0,
            recent: [(FREE, 0); RECENT],
        }
    }
}

impl Shadow {
    /// Forgets everything.
    pub fn clear(&mut self) {
        self.table.fill((FREE, 0));
        self.used = 0;
        self.recent = [(FREE, 0); RECENT];
    }

    fn probe(table: &[(u64, u32)], number: u64) -> usize {
        let mask = table.len() - 1;
        let mut slot = (number.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as usize & mask;
        while table[slot].0 != number && table[slot].0 != FREE {
            slot = (slot + 1) & mask;
        }
        slot
    }

    #[inline]
    fn find(&mut self, number: u64) -> Option<usize> {
        let recent = self.recent[number as usize % RECENT];
        if recent.0 == number {
            return Some(recent.1 as usize);
        }
        self.find_in_table(number)
    }

    fn find_in_table(&mut self, number: u64) -> Option<usize> {
        let entry = self.table[Self::probe(&self.table, number)];
        if entry.0 == FREE {
            return None;
        }
        self.recent[number as usize % RECENT] = entry;
        Some(entry.1 as usize)
    }

    #[inline]
    fn find_or_add(&mut self, number: u64) -> usize {
        match self.find(number) {
            Some(index) => index,
            None => self.add(number),
        }
    }

    #[cold]
    fn add(&mut self, number: u64) -> usize {
        if self.used * 2 >= self.table.len() {
            let mut table = vec![(FREE, 0); self.table.len() * 2];
            for entry in self.table.iter().filter(|entry| entry.0 != FREE) {
                let slot = Self::probe(&table, entry.0);
                table[slot] = *entry;
            }
            self.table = table;
        }
        let index = self.used;
        if index == self.pages.len() {
            self.pages.push(Box::new(Page {
                bytes: [0; PAGE],
                known: [0; PAGE / 64],
                forgotten: [0; PAGE / 64],
                number,
                uses: 0,
            }));
        } else {
            let page = &mut self.pages[index];
            page.known.fill(0);
            page.forgotten.fill(0);
            page.number = number;
            page.uses = 0;
        }
        self.used += 1;
        let slot = Self::probe(&self.table, number);
        self.table[slot] = (number, index as u32);
        self.recent[number as usize % RECENT] = (number, index as u32);
        index
    }

    /// The `size` bytes at `address`, at most eight, when all are known.
    #[inline]
    pub fn load(&mut self, address: u64, size: u8) -> Option<u64> {
        let offset = address as usize & (PAGE - 1);
        let size = usize::from(size);
        if offset + 8 <= PAGE {
            let index = self.find(address >> PAGE_BITS)?;
            let page = &self.pages[index];
            let wanted = u64::MAX >> (64 - size);
            if known_bits(page, offset) & wanted != wanted {
                return None;
            }
            let bytes: [u8; 8] = page.bytes[offset..offset + 8].try_into().ok()?;
            return Some(u64::from_le_bytes(bytes) & byte_mask(size));
        }
        let mut value = 0;
        for index in 0..size {
            let address = address.wrapping_add(index as u64);
            let page = self.find(address >> PAGE_BITS)?;
            let offset = address as usize & (PAGE - 1);
            if self.pages[page].known[offset / 64] >> (offset % 64) & 1 == 0 {
                return None;
            }
            value |= u64::from(self.pages[page].bytes[offset]) << (8 * index);
        }
        Some(value)
    }

    /// Records that the low `size` bytes of `value`, at most eight, are at
    /// `address` because of `uses`.
    #[inline]
    pub fn store(&mut self, address: u64, size: u8, value: u64, uses: u8) {
        let offset = address as usize & (PAGE - 1);
        let size = usize::from(size);
        if offset + 8 <= PAGE {
            let index = self.find_or_add(address >> PAGE_BITS);
            let page = &mut self.pages[index];
            page.uses |= uses;
            let mask = byte_mask(size);
            let target = &mut page.bytes[offset..offset + 8];
            let mut word = [0; 8];
            word.copy_from_slice(target);
            let merged = u64::from_le_bytes(word) & !mask | value & mask;
            target.copy_from_slice(&merged.to_le_bytes());
            let bits = u64::MAX >> (64 - size);
            page.known[offset / 64] |= bits << (offset % 64);
            if offset % 64 + size > 64 {
                page.known[offset / 64 + 1] |= bits >> (64 - offset % 64);
            }
            return;
        }
        self.write(address, &value.to_le_bytes()[..size], uses);
    }

    /// Compares the low `size` bytes of `value`, at most eight, with what is
    /// known at `address`, and then records that they were read there.
    #[inline]
    pub fn read(&mut self, address: u64, size: u8, value: u64) -> Found {
        let offset = address as usize & (PAGE - 1);
        if offset + 8 <= PAGE
            && let Some(index) = self.find(address >> PAGE_BITS)
        {
            let page = &mut self.pages[index];
            let wanted = u64::MAX >> (64 - u32::from(size));
            let mut word = [0; 8];
            word.copy_from_slice(&page.bytes[offset..offset + 8]);
            let same = (u64::from_le_bytes(word) ^ value) & byte_mask(size.into()) == 0;
            if same && known_bits(page, offset) & wanted == wanted {
                page.uses |= READ;
                return Found::Same;
            }
        }
        let known = self.load(address, size);
        self.store(address, size, value, READ);
        match known {
            None => Found::Nothing,
            Some(known) if known == value => Found::Same,
            Some(_) => Found::Other,
        }
    }

    /// Records bytes of any length.
    pub fn write(&mut self, address: u64, bytes: &[u8], uses: u8) {
        for (address, bytes) in in_pages(address, bytes) {
            let index = self.find_or_add(address >> PAGE_BITS);
            let page = &mut self.pages[index];
            let offset = address as usize & (PAGE - 1);
            let end = offset + bytes.len();
            page.bytes[offset..end].copy_from_slice(bytes);
            mark(&mut page.known, offset, end);
            page.uses |= uses;
        }
    }

    /// Compares `bytes` at `address` with what is known. Returns the number of
    /// known bytes, and the address and the known contents of the first one that
    /// is different.
    pub fn compare(&mut self, address: u64, bytes: &[u8]) -> (u64, Option<(u64, u8)>) {
        let (mut count, mut different) = (0, None);
        for (address, bytes) in in_pages(address, bytes) {
            let Some(index) = self.find(address >> PAGE_BITS) else {
                continue;
            };
            let page = &self.pages[index];
            let offset = address as usize & (PAGE - 1);
            for (at, byte) in (offset..).zip(bytes) {
                if page.known[at / 64] >> (at % 64) & 1 == 0 {
                    continue;
                }
                count += 1;
                if page.bytes[at] != *byte && different.is_none() {
                    different = Some((address + (at - offset) as u64, page.bytes[at]));
                }
            }
        }
        (count, different)
    }

    /// The number of every page in the shadow, what the chunk did with it, and
    /// the bytes that the chunk used since the shadow was cleared.
    pub fn pages(&self) -> impl Iterator<Item = (u64, u8, Bits)> + '_ {
        self.pages[..self.used].iter().map(|page| {
            let used = std::array::from_fn(|word| page.known[word] | page.forgotten[word]);
            (page.number, page.uses, used)
        })
    }

    /// The numbers of these pages.
    pub fn numbers(&self) -> impl Iterator<Item = u64> + '_ {
        self.pages[..self.used].iter().map(|page| page.number)
    }

    /// All known bytes with their addresses, in no particular order.
    pub fn bytes(&self) -> impl Iterator<Item = (u64, u8)> + '_ {
        self.pages[..self.used].iter().flat_map(|page| {
            let known = (0..PAGE).filter(|at| page.known[at / 64] >> (at % 64) & 1 != 0);
            known.map(|at| ((page.number << PAGE_BITS) + at as u64, page.bytes[at]))
        })
    }

    /// Forgets `length` bytes whose new contents were not recorded.
    pub fn forget(&mut self, address: u64, length: u64) {
        let last = address.saturating_add(length);
        for index in 0..self.table.len() {
            let (number, page) = self.table[index];
            if number == FREE {
                continue;
            }
            let base = number << PAGE_BITS;
            let start = address.max(base);
            let end = last.min(base.saturating_add(PAGE as u64));
            if start >= end {
                continue;
            }
            let mut range = [0; PAGE / 64];
            mark(&mut range, (start - base) as usize, (end - base) as usize);
            let page = &mut self.pages[page as usize];
            for (word, bits) in range.into_iter().enumerate() {
                page.forgotten[word] |= page.known[word] & bits;
                page.known[word] &= !bits;
            }
        }
    }

    /// Whether the byte at `address` is known, and its value.
    pub fn byte(&mut self, address: u64) -> Option<u8> {
        self.load(address, 1).map(|value| value as u8)
    }
}

/// The parts of `bytes` that are in different pages, with their addresses.
fn in_pages(address: u64, mut bytes: &[u8]) -> impl Iterator<Item = (u64, &[u8])> {
    let mut address = address;
    std::iter::from_fn(move || {
        let room = PAGE - (address as usize & (PAGE - 1));
        let (part, rest) = bytes.split_at(room.min(bytes.len()));
        let start = address;
        bytes = rest;
        address = address.wrapping_add(part.len() as u64);
        (!part.is_empty()).then_some((start, part))
    })
}

#[inline]
fn byte_mask(size: usize) -> u64 {
    u64::MAX >> (64 - 8 * size)
}

/// Known bits of the bytes from `offset`, which lies at least eight bytes
/// before the end of the page.
#[inline]
fn known_bits(page: &Page, offset: usize) -> u64 {
    let word = offset / 64;
    let bit = offset % 64;
    let low = page.known[word] >> bit;
    if bit > 56 {
        low | page.known[word + 1] << (64 - bit)
    } else {
        low
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spans::from_bits;
    use std::collections::HashMap;

    #[test]
    fn the_shadow_matches_a_byte_map() {
        let mut shadow = Shadow::default();
        let mut state = 9u64;
        for round in 0..3 {
            let mut model: HashMap<u64, u8> = HashMap::new();
            for _ in 0..40_000 {
                state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(11);
                let random = state >> 20;
                // Few pages, so accesses overlap and cross page boundaries.
                let page = random % 600 * 0x1000;
                let address = page + 0xfe0 + (random >> 12) % 64;
                let size = 1 << (random >> 20 & 3);
                if random >> 30 & 1 == 0 {
                    shadow.store(address, size, state, WRITTEN);
                    for index in 0..u64::from(size) {
                        model.insert(address + index, (state >> (8 * index)) as u8);
                    }
                } else {
                    let expected = (0..u64::from(size)).try_fold(0, |value, index| {
                        let byte = model.get(&(address + index))?;
                        Some(value | u64::from(*byte) << (8 * index))
                    });
                    assert_eq!(shadow.load(address, size), expected, "round {round}");
                }
            }
            assert_eq!(shadow.bytes().collect::<HashMap<_, _>>(), model);
            shadow.clear();
            assert_eq!(shadow.load(0xfe0, 1), None);
            assert_eq!(shadow.bytes().next(), None);
        }
    }

    #[test]
    fn a_read_is_a_load_and_a_store() {
        let (mut shadow, mut other) = (Shadow::default(), Shadow::default());
        let mut random = crate::testing::Random(3);
        let mut found = [0; 3];
        for _ in 0..50_000 {
            let address = random.below(40) as u64 * 0x1000 + 0xfe0 + random.below(64) as u64;
            let size = 1 + random.below(8) as u8;
            // Few values, so that many reads find what they return.
            let value = (random.below(2) as u64 * 0x0101_0101_0101_0101) & byte_mask(size.into());
            if random.below(4) == 0 {
                shadow.store(address, size, value, WRITTEN);
                other.store(address, size, value, WRITTEN);
                continue;
            }
            let known = other.load(address, size);
            other.store(address, size, value, READ);
            let expected = match known {
                None => Found::Nothing,
                Some(known) if known == value => Found::Same,
                Some(_) => Found::Other,
            };
            assert_eq!(shadow.read(address, size, value), expected);
            found[expected as usize] += 1;
        }
        assert!(found.iter().all(|count| *count > 500), "{found:?}");
        assert!(shadow.pages().eq(other.pages()));
        assert!(shadow.bytes().eq(other.bytes()));
    }

    #[test]
    fn forgetting_keeps_the_neighbours() {
        let mut shadow = Shadow::default();
        shadow.write(0x1ff0, &[7; 0x40], READ);
        shadow.store(0x2000, 1, 7, WRITTEN);
        let used = |shadow: &Shadow| {
            let pages = shadow.pages();
            pages
                .map(|(page, uses, bits)| (page, uses, from_bits(&bits)))
                .collect::<Vec<_>>()
        };
        let expected = [
            (1, READ, vec![(0xff0, 0x1000)]),
            (2, READ | WRITTEN, vec![(0, 0x30)]),
        ];
        assert_eq!(used(&shadow), expected);
        shadow.forget(0x1ff8, 0x10);
        assert_eq!(used(&shadow), expected);
        assert_eq!(shadow.byte(0x1ff7), Some(7));
        assert_eq!(shadow.byte(0x1ff8), None);
        assert_eq!(shadow.byte(0x2007), None);
        assert_eq!(shadow.byte(0x2008), Some(7));
        shadow.forget(0, u64::MAX);
        assert_eq!(shadow.byte(0x2008), None);
    }

    #[test]
    fn accesses_wrap_around_the_address_space() {
        let mut shadow = Shadow::default();
        shadow.store(u64::MAX - 1, 4, 0x4433_2211, READ);
        assert_eq!(shadow.load(u64::MAX - 1, 4), Some(0x4433_2211));
        assert_eq!(shadow.byte(1), Some(0x44));
    }

    #[test]
    fn only_known_bytes_are_compared() {
        let mut shadow = Shadow::default();
        assert_eq!(shadow.compare(0, &[1; 0x3000]), (0, None));
        shadow.write(0x1ff0, &[7; 0x20], READ);
        shadow.write(0x5000, &[8], READ);
        assert_eq!(shadow.compare(0x1ff8, &[7; 4]), (4, None));
        let mut bytes = [7; 0x4001];
        assert_eq!(shadow.compare(0x1000, &bytes), (0x21, Some((0x5000, 8))));
        bytes[0x1003] = 6;
        assert_eq!(shadow.compare(0x1000, &bytes), (0x21, Some((0x2003, 7))));
    }
}
