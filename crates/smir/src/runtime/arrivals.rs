//! Registers that hold an address in another page at each arrival.
//!
//! A CPU sees the registers at every arrival at an address that is about to get a
//! region. The region then knows which of its accesses will not find their page
//! where the last arrival has left it, see
//! [`moving_objects`](crate::optimize::moving_objects).

use crate::hash::FastHashMap;

/// Targets that a CPU follows at once. Most of them never get a region.
const CAPACITY: usize = 4096;

/// A register moves if its page changes at least once in this many arrivals.
const ARRIVALS_PER_CHANGE: u32 = 8;

/// The pages in which the registers have pointed at the arrivals at one address.
#[derive(Clone, Copy)]
struct Arrivals<const REGISTERS: usize> {
    count: u32,
    pages: [u64; REGISTERS],
    changes: [u32; REGISTERS],
}

impl<const REGISTERS: usize> Arrivals<REGISTERS> {
    const NONE: Self = Self {
        count: 0,
        pages: [0; REGISTERS],
        changes: [0; REGISTERS],
    };

    fn add(&mut self, registers: &[u64; REGISTERS]) {
        let known = self.pages.iter_mut().zip(&mut self.changes);
        for ((page, changes), register) in known.zip(registers) {
            let previous = std::mem::replace(page, register >> 12);
            if self.count != 0 && previous != *page {
                *changes += 1;
            }
        }
        self.count += 1;
    }

    fn moving(&self) -> Vec<usize> {
        let changes = self.changes.iter().enumerate();
        changes
            .filter(|&(_, &changes)| changes != 0 && changes * ARRIVALS_PER_CHANGE >= self.count)
            .map(|(number, _)| number)
            .collect()
    }
}

/// The arrivals at all targets without a region, for a guest with this number of
/// general-purpose registers.
#[derive(Default)]
pub struct ArrivalTable<const REGISTERS: usize>(FastHashMap<u64, Arrivals<REGISTERS>>);

impl<const REGISTERS: usize> ArrivalTable<REGISTERS> {
    /// Note an arrival at `target` with these values in the registers.
    pub fn add(&mut self, target: u64, registers: &[u64; REGISTERS]) {
        if self.0.len() >= CAPACITY && !self.0.contains_key(&target) {
            self.0.clear();
        }
        let arrivals = self.0.entry(target).or_insert(Arrivals::NONE);
        arrivals.add(registers);
    }

    /// Numbers of the registers whose page has changed at many arrivals at `target`,
    /// which gets a region now.
    pub fn take_moving(&mut self, target: u64) -> Vec<usize> {
        let arrivals = self.0.remove(&target);
        arrivals.map_or_else(Vec::new, |arrivals| arrivals.moving())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moving(count: u64, page: impl Fn(u64) -> u64) -> Vec<usize> {
        let mut table = ArrivalTable::<16>::default();
        for arrival in 0..count {
            let mut registers = [0; 16];
            registers[6] = page(arrival) << 12 | arrival;
            table.add(0x1000, &registers);
        }
        let moving = table.take_moving(0x1000);
        assert!(table.take_moving(0x1000).is_empty());
        moving
    }

    #[test]
    fn a_register_moves_if_its_page_changes_often() {
        assert_eq!(moving(64, |arrival| arrival), [6]);
        assert_eq!(moving(64, |arrival| arrival / 7), [6]);
        assert!(moving(64, |arrival| arrival / 8).is_empty());
        assert!(moving(64, |_| 5).is_empty());
        assert!(moving(1, |_| 5).is_empty(), "nothing to compare it with");
    }

    #[test]
    fn the_table_starts_again_when_it_is_full() {
        let mut table = ArrivalTable::<2>::default();
        for target in 0..=CAPACITY as u64 {
            table.add(target, &[target; 2]);
        }
        assert_eq!(table.0.len(), 1);
    }
}
