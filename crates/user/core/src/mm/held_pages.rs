//! The pages that a CPU can use without another look at the page table.
//!
//! Most changes of an address space concern memory that only one thread has
//! used, such as its own stack and heap. A CPU notes the pages for which it
//! gets an address, and a change that takes pages away then concerns only the
//! CPUs that have noted them. The others keep their pointers and are not
//! interrupted.
//!
//! A CPU notes a page before it reads the page-table entry, and a change reads
//! the notes after it has written the entry. With a full barrier between the
//! two accesses of each side, either the CPU sees the new entry or the change
//! sees the note.

use std::sync::atomic::{AtomicU64, Ordering, fence};

/// Bytes that share a note, as a power of two.
const BLOCK_SHIFT: u32 = 14;
const BLOCKS_PER_WORD: u64 = 64;
const WORDS: usize = 128;

/// The notes of one CPU. Distant pages can share a note, so a CPU can seem to
/// have a page that it does not have.
#[derive(Debug)]
pub(super) struct HeldPages {
    /// How often a page that the CPU had noted was taken away.
    epoch: AtomicU64,
    blocks: [AtomicU64; WORDS],
}

impl HeldPages {
    pub(super) fn new() -> Self {
        HeldPages {
            epoch: AtomicU64::new(0),
            blocks: [const { AtomicU64::new(0) }; WORDS],
        }
    }

    pub(super) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Neighboring blocks are in one word, and distant ones spread over all.
    #[inline]
    fn word(&self, block: u64) -> &AtomicU64 {
        // The second multiplier of SplitMix64. It also separates addresses with
        // the regular distances of stacks and heaps, others do not.
        let hash = (block / BLOCKS_PER_WORD).wrapping_mul(0x94d0_49bb_1331_11eb);
        &self.blocks[(hash >> (u64::BITS - WORDS.ilog2())) as usize]
    }

    /// Notes the page at `address`. The caller reads its page-table entry
    /// afterwards.
    #[inline]
    pub(super) fn note(&self, address: u64) {
        let block = address >> BLOCK_SHIFT;
        let word = self.word(block);
        let bit = 1 << (block % BLOCKS_PER_WORD);
        // A note that exists was followed by the barrier when it was made.
        if word.load(Ordering::Relaxed) & bit == 0 {
            word.fetch_or(bit, Ordering::Relaxed);
            fence(Ordering::SeqCst);
        }
    }

    /// Whether the CPU can have an address in `[start, start + len)`. The caller
    /// has executed a full barrier after its change of the page table.
    fn overlaps(&self, start: u64, len: u64) -> bool {
        let first = start >> BLOCK_SHIFT;
        let last = start.saturating_add(len.saturating_sub(1)) >> BLOCK_SHIFT;
        if last - first >= WORDS as u64 * BLOCKS_PER_WORD {
            let mut words = self.blocks.iter();
            return words.any(|word| word.load(Ordering::Acquire) != 0);
        }
        let mut block = first;
        while block <= last {
            let end = (block | (BLOCKS_PER_WORD - 1)).min(last);
            let bits = u64::MAX >> (BLOCKS_PER_WORD - 1 - (end - block));
            let noted = self.word(block).load(Ordering::Acquire);
            if noted & bits << (block % BLOCKS_PER_WORD) != 0 {
                return true;
            }
            block = end + 1;
        }
        false
    }

    /// Accounts for a change that has ended the use of `[start, start + len)`,
    /// under the conditions of [`Self::overlaps`]. Returns whether it concerns
    /// the CPU, which then finds another epoch before it uses its pointers.
    pub(super) fn revoke(&self, start: u64, len: u64) -> bool {
        let is_concerned = self.overlaps(start, len);
        if is_concerned {
            self.epoch.fetch_add(1, Ordering::AcqRel);
        }
        is_concerned
    }

    /// Accounts for a change that can concern the CPU without a note.
    pub(super) fn revoke_all(&self) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Removes all notes. Only the CPU itself does this, after it has dropped
    /// its pointers: whoever finds no note sees its accesses through them.
    pub(super) fn clear(&self) {
        for word in &self.blocks {
            if word.load(Ordering::Relaxed) != 0 {
                word.store(0, Ordering::Release);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u64 = 4096;
    const BLOCK: u64 = 1 << BLOCK_SHIFT;

    #[test]
    fn a_change_concerns_only_noted_pages() {
        let held = HeldPages::new();
        assert!(!held.revoke(0, u64::MAX));
        for address in [0x7fff_1234_5000, 0x1_0000_0000, 0] {
            held.clear();
            held.note(address);
            let epoch = held.epoch();
            let block = address & !(BLOCK - 1);
            assert!(!held.revoke(block + BLOCK, PAGE));
            assert!(!held.revoke(block + BLOCK, 100 * BLOCK));
            assert!(block == 0 || !held.revoke(block - 63 * BLOCK, 63 * BLOCK));
            assert_eq!(held.epoch(), epoch);
            assert!(held.revoke(address, PAGE));
            assert!(held.revoke(address & !(256 * BLOCK - 1), 256 * BLOCK));
            assert!(held.revoke(0, 1 << 47));
            assert_eq!(held.epoch(), epoch + 3);
        }
        held.clear();
        assert!(!held.revoke(0, 1 << 47));
    }

    /// A range finds each block in it, wherever the words begin and end.
    #[test]
    fn a_range_finds_its_first_and_last_block() {
        let held = HeldPages::new();
        let base = 0x7000_0000_0000;
        for first in [0, 1, 62, 63, 64, 65] {
            for blocks in [1, 2, 63, 64, 65, 130] {
                for noted in [first, first + blocks / 2, first + blocks - 1] {
                    held.clear();
                    held.note(base + noted * BLOCK + PAGE);
                    let start = base + first * BLOCK;
                    let is_found = held.revoke(start, blocks * BLOCK);
                    assert!(is_found, "{first} {blocks} {noted}");
                }
            }
        }
    }

    /// The beginnings of thread stacks and heaps are far apart and have the same
    /// position in their blocks.
    #[test]
    fn regular_distances_rarely_share_a_note() {
        for shift in 18..33 {
            for distance in [1 << shift, (1 << shift) + PAGE] {
                let held = HeldPages::new();
                let stack = |thread: u64| 0x7000_0000_0000 + thread * distance;
                for thread in 0..8 {
                    held.note(stack(thread));
                }
                let others = 8..40;
                let shared = others.filter(|&thread| held.overlaps(stack(thread), PAGE));
                let shared = shared.count();
                assert!(shared <= 1, "{shared} of 32 with distance {distance:#x}");
            }
        }
    }
}
