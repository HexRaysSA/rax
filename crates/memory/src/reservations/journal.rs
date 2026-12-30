//! Where devices have stored something, for a tool that observes execution.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

/// More ranges than this are not kept apart.
const MOST: usize = 1 << 12;

/// The ranges of physical memory that devices and a debugger have changed. The
/// journal has no contents, because a later store can have replaced them when
/// somebody reads it.
#[derive(Debug, Default)]
pub struct DeviceJournal {
    is_on: AtomicBool,
    /// Whether there are ranges. An owner that asks after every instruction
    /// does not have to take the lock.
    has_some: AtomicBool,
    /// Address and length of each range.
    ranges: Mutex<Vec<(u64, u64)>>,
}

impl DeviceJournal {
    /// Starts an empty journal, or stops it.
    pub fn set(&self, is_on: bool) {
        self.is_on.store(is_on, Ordering::Release);
        self.take();
    }

    /// A store of `length` bytes at `address` is complete.
    #[inline]
    pub(super) fn add(&self, address: u64, length: usize) {
        if self.is_on.load(Ordering::Acquire) && length != 0 {
            self.add_now(address, length as u64);
        }
    }

    #[cold]
    fn add_now(&self, address: u64, length: u64) {
        let mut ranges = self.ranges.lock().unwrap_or_else(PoisonError::into_inner);
        self.has_some.store(true, Ordering::Release);
        if let Some(last) = ranges.last_mut()
            && last.0.checked_add(last.1) == Some(address)
        {
            // A device often transfers a block in several parts.
            last.1 += length;
        } else if ranges.len() == MOST {
            ranges.clear();
            ranges.push((0, u64::MAX));
        } else {
            ranges.push((address, length));
        }
    }

    /// The ranges since the last call, in the order of the stores. If there were
    /// too many, one range covers everything.
    #[inline]
    pub fn take(&self) -> Vec<(u64, u64)> {
        match self.has_some.load(Ordering::Acquire) {
            true => self.take_now(),
            false => Vec::new(),
        }
    }

    #[cold]
    fn take_now(&self) -> Vec<(u64, u64)> {
        let mut ranges = self.ranges.lock().unwrap_or_else(PoisonError::into_inner);
        self.has_some.store(false, Ordering::Release);
        std::mem::take(&mut ranges)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_journal_joins_the_parts_of_a_block() {
        let journal = DeviceJournal::default();
        journal.add(0x1000, 4);
        assert_eq!(journal.take(), []);
        journal.set(true);
        for (address, length) in [(0x1000, 0x200), (0x1200, 0x200), (0x3000, 0), (0x800, 1)] {
            journal.add(address, length);
        }
        assert_eq!(journal.take(), [(0x1000, 0x400), (0x800, 1)]);
        assert_eq!(journal.take(), []);
        journal.add(1, 1);
        journal.set(false);
        journal.add(1, 1);
        assert_eq!(journal.take(), []);
    }

    #[test]
    fn a_full_journal_covers_everything() {
        let journal = DeviceJournal::default();
        journal.set(true);
        for block in 0..=MOST as u64 {
            journal.add(block * 16, 8);
        }
        journal.add(8, 8);
        let ranges = journal.take();
        assert_eq!(ranges, [(0, u64::MAX), (8, 8)]);
    }
}
