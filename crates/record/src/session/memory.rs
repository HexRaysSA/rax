//! What the instructions of a lane do not tell about guest memory.
//!
//! A reader keeps what loads and stores have shown. This is only correct as
//! long as the recording also has everything else that changes the memory.

use crate::chunk::Event;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Counts changes by threads that have no lane.
#[derive(Clone, Debug, Default)]
pub(super) struct Elsewhere(Arc<AtomicU64>);

impl Elsewhere {
    pub fn change(&self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }

    #[inline]
    fn count(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }
}

pub(super) struct Memory {
    is_recorded: bool,
    /// Longer changes are recorded without their contents.
    longest: u64,
    /// The address spaces that the lane has recorded since its memory was last
    /// unknown, and whether one of them has changed since its last instruction.
    seen: HashMap<u64, bool>,
    /// Ranges of each address space about which the lane has told that they have
    /// only zeros, half-open. Nothing else tells when unused memory goes away.
    zeros: HashMap<u64, Vec<(u64, u64)>>,
    /// Whether instructions have run that are not recorded.
    is_lost: bool,
    elsewhere: Elsewhere,
    /// The changes elsewhere that the lane has taken into account.
    known: u64,
}

impl Memory {
    pub fn new(is_recorded: bool, longest: u64, elsewhere: Elsewhere) -> Self {
        Self {
            is_recorded,
            longest,
            seen: HashMap::new(),
            zeros: HashMap::new(),
            is_lost: false,
            known: elsewhere.count(),
            elsewhere,
        }
    }

    /// An instruction runs that is not recorded. It can change everything.
    #[inline]
    pub fn lose(&mut self) {
        self.is_lost = self.is_recorded;
    }

    /// Whether [`Self::resume`] is necessary before the next instruction in the
    /// same address space.
    #[inline]
    pub fn is_lost(&self) -> bool {
        self.is_lost || self.is_recorded && self.known != self.elsewhere.count()
    }

    /// A window or a gap begins, after which all memory is unknown.
    pub fn forget(&mut self) {
        self.seen.clear();
        self.zeros.clear();
        self.is_lost = false;
        self.known = self.elsewhere.count();
    }

    /// The next recorded instruction runs in `space`. Returns what has to be
    /// recorded before it.
    pub fn resume(&mut self, space: u64) -> Option<Event> {
        if !self.is_recorded {
            return None;
        }
        if self.is_lost() {
            self.is_lost = false;
            self.known = self.elsewhere.count();
            self.seen.values_mut().for_each(|is_stale| *is_stale = true);
        }
        let is_stale = self.seen.insert(space, false);
        (is_stale == Some(true)).then(|| {
            self.zeros.remove(&space);
            Event::MemoryUnknown {
                address: 0,
                length: u64::MAX,
            }
        })
    }

    /// Whether the lane can tell what is in the memory of `space` now, see
    /// [`Self::change`].
    pub fn knows(&self, (space, is_current): (u64, bool)) -> bool {
        is_current && self.seen.get(&space) == Some(&false)
    }

    /// The same for a change of the memory. If the lane cannot tell it, the rest
    /// of the memory is not known any more either.
    fn can_change(&mut self, space: u64, is_current: bool) -> bool {
        // What nobody has seen is unknown anyway.
        let Some(is_stale) = self.seen.get_mut(&space) else {
            return false;
        };
        if !is_current {
            *is_stale = true;
        }
        !*is_stale
    }

    /// The lane tells that memory of the address space `space` has only zeros.
    pub fn told_zeros(&mut self, space: u64, (address, length): (u64, u64)) {
        let zeros = self.zeros.entry(space).or_default();
        let (mut start, mut end) = (address, address.saturating_add(length));
        // A list of ranges that touch each other would grow with a heap.
        zeros.retain(|range| {
            let is_near = range.0 <= end && start <= range.1;
            if is_near {
                (start, end) = (start.min(range.0), end.max(range.1));
            }
            !is_near
        });
        zeros.push((start, end));
    }

    /// The memory from `address` on is new and has only zeros. Returns whether the
    /// lane has to tell it. The other parameters are those of [`Self::change`].
    pub fn clear(&mut self, place: (u64, bool), range: (u64, u64)) -> bool {
        let is_told = range.1 != 0 && self.knows(place);
        if is_told {
            self.told_zeros(place.0, range);
        }
        is_told
    }

    /// Memory without pages goes away. What is there later can have other contents
    /// than those that the lane has told, see [`Self::change`].
    pub fn release(
        &mut self,
        (space, is_current): (u64, bool),
        (address, length): (u64, u64),
    ) -> Option<Event> {
        let end = address.saturating_add(length);
        let zeros = self.zeros.get_mut(&space)?;
        let count = zeros.len();
        let mut parts = Vec::new();
        zeros.retain(|range| {
            let is_apart = range.1 <= address || end <= range.0;
            if !is_apart {
                parts.extend([(range.0, range.1.min(address)), (range.0.max(end), range.1)]);
            }
            is_apart
        });
        let has_told = zeros.len() != count;
        zeros.extend(parts.into_iter().filter(|part| part.0 < part.1));
        let is_change = has_told && self.can_change(space, is_current);
        is_change.then_some(Event::MemoryUnknown { address, length })
    }

    /// Something else than an instruction has changed `length` bytes at
    /// `address` of `space`. `is_current` tells whether the last instruction of
    /// the lane is recorded and belongs to that space. `read` gets the new
    /// contents, and returns whether they are known.
    pub fn change(
        &mut self,
        (space, is_current): (u64, bool),
        (address, length): (u64, u64),
        read: impl FnOnce(&mut [u8]) -> bool,
    ) -> Option<Event> {
        if !self.can_change(space, is_current) || length == 0 {
            return None;
        }
        if length <= self.longest {
            let mut bytes = vec![0; length as usize];
            if read(&mut bytes) {
                return Some(Event::Memory { address, bytes });
            }
        }
        Some(Event::MemoryUnknown { address, length })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: Option<Event> = Some(Event::MemoryUnknown {
        address: 0,
        length: u64::MAX,
    });

    fn memory(is_recorded: bool) -> Memory {
        Memory::new(is_recorded, 4, Elsewhere::default())
    }

    fn known(bytes: &mut [u8]) -> bool {
        bytes.fill(7);
        true
    }

    #[test]
    fn changes_after_a_recorded_instruction_are_events() {
        let mut memory = memory(true);
        assert_eq!(memory.change((1, true), (0x10, 2), known), None);
        assert_eq!(memory.resume(1), None);
        let written = Event::Memory {
            address: 0x10,
            bytes: vec![7; 4],
        };
        let unknown = |length| {
            Some(Event::MemoryUnknown {
                address: 0x10,
                length,
            })
        };
        assert_eq!(memory.change((1, true), (0x10, 4), known), Some(written));
        assert_eq!(memory.change((1, true), (0x10, 5), known), unknown(5));
        assert_eq!(memory.change((1, true), (0x10, 4), |_| false), unknown(4));
        assert_eq!(memory.change((1, true), (0x10, 0), known), None);
        assert_eq!(memory.resume(1), None);
    }

    #[test]
    fn unnoticed_changes_make_a_space_unknown() {
        let elsewhere = Elsewhere::default();
        elsewhere.change();
        let mut memory = Memory::new(true, 4, elsewhere.clone());
        assert_eq!((memory.resume(1), memory.resume(2)), (None, None));
        // Another process writes to the first one.
        assert_eq!(memory.change((1, false), (0x10, 4), known), None);
        assert_eq!((memory.resume(2), memory.resume(1)), (None, ALL));
        assert_eq!(memory.resume(1), None);
        memory.lose();
        assert!(memory.is_lost());
        assert_eq!((memory.resume(1), memory.resume(2)), (ALL, ALL));
        assert!(!memory.is_lost());
        elsewhere.change();
        assert!(memory.is_lost());
        assert_eq!((memory.resume(2), memory.resume(2)), (ALL, None));
        // Nothing is known after a gap.
        memory.lose();
        memory.forget();
        assert!(!memory.is_lost());
        assert_eq!((memory.resume(1), memory.resume(2)), (None, None));
    }

    #[test]
    fn zeros_go_away_with_their_memory() {
        let mut memory = memory(true);
        let place = (1, true);
        assert!(!memory.clear(place, (0x1000, 0x1000)));
        assert_eq!(memory.release(place, (0x1000, 0x1000)), None);
        assert_eq!(memory.resume(1), None);
        for start in [0x1000, 0x3000, 0x2000, 0x8000] {
            assert!(memory.clear(place, (start, 0x1000)));
        }
        assert_eq!(memory.zeros[&1], [(0x1000, 0x4000), (0x8000, 0x9000)]);
        let unknown = |address, length| Some(Event::MemoryUnknown { address, length });
        assert_eq!(memory.release(place, (0x4000, 0x4000)), None);
        let found = memory.release(place, (0x2000, 0x1000));
        assert_eq!(found, unknown(0x2000, 0x1000));
        assert_eq!(memory.release(place, (0x2000, 0x1000)), None);
        let found = memory.release(place, (0x3800, 0x5800));
        assert_eq!(found, unknown(0x3800, 0x5800));
        assert_eq!(memory.zeros[&1], [(0x1000, 0x2000), (0x3000, 0x3800)]);
        // Another process makes all of it unknown.
        assert_eq!(memory.release((1, false), (0x1000, 0x800)), None);
        assert!(!memory.clear(place, (0x9000, 0x1000)));
        assert_eq!(memory.resume(1), ALL);
        assert_eq!(memory.release(place, (0x1000, 0x1000)), None);
        assert!(memory.clear(place, (0x1000, 0x1000)));
        memory.forget();
        assert_eq!(memory.resume(1), None);
        assert_eq!(memory.release(place, (0x1000, 0x1000)), None);
    }

    #[test]
    fn memory_that_is_not_recorded_needs_no_events() {
        let mut memory = memory(false);
        assert_eq!(memory.resume(1), None);
        memory.lose();
        memory.elsewhere.change();
        assert!(!memory.is_lost());
        assert_eq!(memory.change((1, true), (0x10, 4), known), None);
        assert_eq!(memory.resume(1), None);
    }
}
