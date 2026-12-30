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
        (is_stale == Some(true)).then_some(Event::MemoryUnknown {
            address: 0,
            length: u64::MAX,
        })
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
        // What nobody has seen is unknown anyway.
        let is_stale = self.seen.get_mut(&space)?;
        if !is_current {
            *is_stale = true;
        }
        if *is_stale || length == 0 {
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
