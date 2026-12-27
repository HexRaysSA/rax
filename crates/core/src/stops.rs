//! Instruction addresses that somebody observes, for example with hooks or
//! breakpoints.

use std::sync::Arc;

/// A set of instruction addresses in front of which a run stops.
///
/// The set is a sorted list of ranges that neither overlap nor touch, so a
/// lookup takes O(log R) steps for R ranges.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StopRanges {
    /// First and last address of each range.
    ranges: Vec<(u64, u64)>,
}

impl StopRanges {
    /// The union of `ranges`, each given by its first and its last address. A
    /// range that ends before it begins contains nothing.
    pub fn new(ranges: impl IntoIterator<Item = (u64, u64)>) -> Self {
        let mut sorted: Vec<_> = ranges
            .into_iter()
            .filter(|(first, last)| first <= last)
            .collect();
        sorted.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(sorted.len());
        for (first, last) in sorted {
            match merged.last_mut() {
                Some((_, end)) if first <= end.saturating_add(1) => *end = last.max(*end),
                _ => merged.push((first, last)),
            }
        }
        Self { ranges: merged }
    }

    /// The set of `addresses`.
    pub fn of_addresses(addresses: impl IntoIterator<Item = u64>) -> Self {
        Self::new(addresses.into_iter().map(|address| (address, address)))
    }

    /// Whether nothing stops a run.
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// The ranges in ascending order, each with its first and last address.
    pub fn as_slice(&self) -> &[(u64, u64)] {
        &self.ranges
    }

    /// The number of ranges that start at or below `address`.
    fn started(&self, address: u64) -> usize {
        self.ranges.partition_point(|&(first, _)| first <= address)
    }

    /// Whether a run stops in front of the instruction at `address`.
    pub fn contains(&self, address: u64) -> bool {
        match self.started(address) {
            0 => false,
            count => address <= self.ranges[count - 1].1,
        }
    }

    /// Whether the set contains an address from `first` to `last`.
    pub fn meets(&self, first: u64, last: u64) -> bool {
        match self.started(last) {
            0 => false,
            count => first <= last && first <= self.ranges[count - 1].1,
        }
    }

    /// The addresses around `address` that are not in the set, as a half-open
    /// range. `None` if the set contains `address`. The address `u64::MAX` is
    /// never part of the result.
    pub fn gap_around(&self, address: u64) -> Option<(u64, u64)> {
        let count = self.started(address);
        let low = match count {
            0 => 0,
            _ => {
                let (_, last) = self.ranges[count - 1];
                if address <= last {
                    return None;
                }
                last + 1
            }
        };
        let high = self.ranges.get(count).map_or(u64::MAX, |&(first, _)| first);
        Some((low, high))
    }

    /// [`Self::gap_around`] in the union of the set with `until`, which is not
    /// `address`.
    pub fn gap_around_until(&self, address: u64, until: Option<u64>) -> Option<(u64, u64)> {
        let (low, high) = self.gap_around(address)?;
        Some(match until {
            Some(stop) if address < stop => (low, high.min(stop)),
            Some(stop) => (low.max(stop.saturating_add(1)), high),
            None => (low, high),
        })
    }
}

/// The stops of a CPU, to which each run can add one address.
#[derive(Clone, Debug, Default)]
pub struct RunStops {
    ranges: Arc<StopRanges>,
    /// The union with the address of an earlier run.
    union: Option<(u64, Arc<StopRanges>)>,
}

impl RunStops {
    /// Replace the stops that apply to all runs.
    pub fn set(&mut self, ranges: &Arc<StopRanges>) {
        self.ranges = Arc::clone(ranges);
        self.union = None;
    }

    /// The stops that apply to all runs.
    pub fn ranges(&self) -> &StopRanges {
        &self.ranges
    }

    /// The stops of a run that also ends in front of `until`.
    pub fn with(&mut self, until: Option<u64>) -> Arc<StopRanges> {
        let Some(address) = until else {
            return Arc::clone(&self.ranges);
        };
        if let Some((known, union)) = &self.union
            && *known == address
        {
            return Arc::clone(union);
        }
        let ranges = self.ranges.as_slice().iter().copied();
        let union = Arc::new(StopRanges::new(ranges.chain([(address, address)])));
        self.union = Some((address, Arc::clone(&union)));
        union
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_adds_one_address() {
        let mut stops = RunStops::default();
        assert!(stops.with(None).is_empty());
        assert_eq!(stops.with(Some(7)).as_slice(), [(7, 7)]);
        let ranges = Arc::new(StopRanges::new([(2, 3), (9, 9)]));
        stops.set(&ranges);
        assert!(Arc::ptr_eq(&stops.with(None), &ranges));
        let union = stops.with(Some(4));
        assert_eq!(union.as_slice(), [(2, 4), (9, 9)]);
        assert!(Arc::ptr_eq(&stops.with(Some(4)), &union));
        assert_eq!(stops.with(Some(5)).as_slice(), [(2, 3), (5, 5), (9, 9)]);
        assert_eq!(stops.ranges(), &*ranges);
    }

    #[test]
    fn ranges_are_merged_and_sorted() {
        let stops = StopRanges::new([(30, 39), (10, 19), (20, 20), (15, 17), (5, 4), (41, 41)]);
        assert_eq!(stops.as_slice(), [(10, 20), (30, 39), (41, 41)]);
        assert!(StopRanges::new([(1, 0)]).is_empty());
        let all = StopRanges::new([(7, 7), (0, u64::MAX), (u64::MAX, u64::MAX)]);
        assert_eq!(all.as_slice(), [(0, u64::MAX)]);
        assert_eq!(
            StopRanges::of_addresses([9, 2, 9]).as_slice(),
            [(2, 2), (9, 9)]
        );
    }

    #[test]
    fn lookups_agree_with_a_linear_search() {
        let ranges = [(0, 0), (3, 5), (9, 9), (12, 20), (u64::MAX - 1, u64::MAX)];
        let stops = StopRanges::new(ranges);
        let contains = |address: u64| ranges.iter().any(|&(a, b)| (a..=b).contains(&address));
        let addresses: Vec<u64> = (0..=24).chain(u64::MAX - 4..=u64::MAX).collect();
        for &address in &addresses {
            assert_eq!(stops.contains(address), contains(address), "{address}");
            for &last in &addresses {
                let meets = addresses
                    .iter()
                    .any(|&other| (address..=last).contains(&other) && contains(other));
                assert_eq!(stops.meets(address, last), meets, "{address} to {last}");
            }
            let gap = stops.gap_around(address);
            assert_eq!(gap.is_none(), contains(address), "{address}");
            if let Some((low, high)) = gap {
                assert!(low <= address && address < high, "{address}");
                assert!((low..high).take(32).all(|other| !contains(other)));
                assert!(low == 0 || contains(low - 1), "{address}");
                assert!(contains(high), "{address}");
            }
            for &until in addresses.iter().filter(|until| **until != address) {
                let union = StopRanges::new(ranges.into_iter().chain([(until, until)]));
                assert_eq!(
                    stops.gap_around_until(address, Some(until)),
                    union.gap_around(address),
                    "{address} until {until}"
                );
            }
        }
        assert_eq!(StopRanges::default().gap_around(7), Some((0, u64::MAX)));
    }
}
