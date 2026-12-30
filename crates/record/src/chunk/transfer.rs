//! Joins the accesses of an instruction that are too many or too large for a
//! form.

use super::event::Event;
use std::collections::VecDeque;

/// Runs that can grow at the same time. A copy has two of them, and so has a
/// comparison of two strings.
const RUNS: usize = 4;

/// Bytes that an instruction accesses one after the other, in either direction.
struct Run {
    write: bool,
    address: u64,
    bytes: VecDeque<u8>,
}

impl Run {
    fn overlaps(&self, address: u64, length: u64) -> bool {
        address.wrapping_sub(self.address) < self.bytes.len() as u64
            || self.address.wrapping_sub(address) < length
    }

    /// Adds an access that continues the run. Returns whether it does.
    fn extend(&mut self, write: bool, address: u64, bytes: &[u8]) -> bool {
        if self.write != write {
            return false;
        }
        if self.address.wrapping_add(self.bytes.len() as u64) == address {
            self.bytes.extend(bytes);
        } else if address.wrapping_add(bytes.len() as u64) == self.address {
            for byte in bytes.iter().rev() {
                self.bytes.push_front(*byte);
            }
            self.address = address;
        } else {
            return false;
        }
        true
    }
}

/// The accesses of one instruction as events.
#[derive(Default)]
pub(super) struct Transfers {
    /// None of them overlaps with a store that is older than itself.
    runs: Vec<Run>,
    events: Vec<Event>,
}

impl Transfers {
    /// Adds the next access.
    pub fn add(&mut self, write: bool, address: u64, bytes: &[u8]) {
        let length = bytes.len() as u64;
        // An event has either what the instruction finds or what it leaves.
        let is_newer = |run: &Run| run.write && run.overlaps(address, length);
        if self.runs.iter().any(is_newer) {
            self.flush();
        }
        let mut runs = self.runs.iter_mut();
        if runs.any(|run| run.extend(write, address, bytes)) {
            return;
        }
        if self.runs.len() == RUNS {
            self.flush();
        }
        self.runs.push(Run {
            write,
            address,
            bytes: bytes.iter().copied().collect(),
        });
    }

    /// Ends all runs. The loads come first, because none of them has seen one
    /// of the stores.
    fn flush(&mut self) {
        self.runs.sort_by_key(|run| run.write);
        let events = self.runs.drain(..).map(|run| Event::Transfer {
            write: run.write,
            address: run.address,
            bytes: run.bytes.into(),
        });
        self.events.extend(events);
    }

    pub fn finish(mut self) -> Vec<Event> {
        self.flush();
        self.events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joined(accesses: impl IntoIterator<Item = (bool, u64, Vec<u8>)>) -> Vec<Event> {
        let mut transfers = Transfers::default();
        for (write, address, bytes) in accesses {
            transfers.add(write, address, &bytes);
        }
        transfers.finish()
    }

    fn transfer(write: bool, address: u64, bytes: impl Into<Vec<u8>>) -> Event {
        Event::Transfer {
            write,
            address,
            bytes: bytes.into(),
        }
    }

    #[test]
    fn a_copy_has_one_load_and_one_store() {
        let copy = |index: u64| {
            let byte = vec![index as u8];
            [
                (false, 0x1000 + index, byte.clone()),
                (true, 0x2000 + index, byte),
            ]
        };
        let bytes: Vec<u8> = (0..100).collect();
        let expected = [
            transfer(false, 0x1000, bytes.clone()),
            transfer(true, 0x2000, bytes),
        ];
        assert_eq!(joined((0..100).flat_map(copy)), expected);
        assert_eq!(joined((0..100).rev().flat_map(copy)), expected);
    }

    #[test]
    fn two_strings_are_two_loads() {
        let compare = |index: u64| {
            let word = |base: u64| (false, base + 2 * index, vec![index as u8, base as u8]);
            [word(0x1000), word(0x2001)]
        };
        let found = joined((0..3).flat_map(compare));
        let expected = [
            transfer(false, 0x1000, [0, 0, 1, 0, 2, 0]),
            transfer(false, 0x2001, [0, 1, 1, 1, 2, 1]),
        ];
        assert_eq!(found, expected);
    }

    #[test]
    fn a_load_of_stored_bytes_follows_the_store() {
        // A copy to the next address repeats its first byte.
        let copy = |index: u64| {
            [
                (false, 0x1000 + index, vec![7]),
                (true, 0x1001 + index, vec![7]),
            ]
        };
        let found = joined((0..2).flat_map(copy));
        let expected = [
            transfer(false, 0x1000, [7]),
            transfer(true, 0x1001, [7]),
            transfer(false, 0x1001, [7]),
            transfer(true, 0x1002, [7]),
        ];
        assert_eq!(found, expected);
        // The second store replaces bytes of the first one.
        let stores = [(true, 0x10, vec![1, 2]), (true, 0x11, vec![3, 4])];
        let expected = [transfer(true, 0x10, [1, 2]), transfer(true, 0x11, [3, 4])];
        assert_eq!(joined(stores), expected);
    }

    #[test]
    fn scattered_accesses_remain_separate() {
        let access = |index: u64| (index == 3, 0x1000 * index, vec![index as u8]);
        let found = joined((0..6).map(access));
        let order = [0, 1, 2, 3, 4, 5];
        let expected = order.map(|index| transfer(index == 3, 0x1000 * index, [index as u8]));
        assert_eq!(found, expected);
        // A run can end with the last address.
        let accesses = [(false, u64::MAX, vec![1]), (false, 0, vec![2])];
        assert_eq!(joined(accesses), [transfer(false, u64::MAX, [1, 2])]);
    }
}
