//! The data accesses of single instructions with everything that they transfer,
//! for a tool that observes execution.
//!
//! [`MemRecord`](crate::access::MemRecord) describes a stream of accesses and
//! holds at most eight bytes of each. An [`AccessLog`] belongs to one step of a
//! CPU. It has all bytes, and it separates the accesses of the instruction from
//! those with which the CPU delivers an exception before or after it.

use std::ops::Range;
use std::sync::{Mutex, PoisonError};

/// What an access transfers, in the order of memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Contents<'a> {
    /// Up to eight bytes. The byte at the lowest address has the lowest bits,
    /// and the bits above the last byte are zero.
    Word {
        size: u8,
        value: u64,
    },
    Bytes(&'a [u8]),
}

/// A load or store that has completed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access<'a> {
    pub is_write: bool,
    /// The address that the CPU translates.
    pub address: u64,
    pub contents: Contents<'a>,
}

/// Which accesses of a step to read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// Those with which the CPU has delivered an interrupt before the
    /// instruction.
    Before,
    /// Those of the instruction.
    Instruction,
    /// Those with which the CPU has delivered an exception after the
    /// instruction, or without one.
    After,
}

/// The accesses of a CPU since the last [`Self::clear`].
///
/// While the log is on, the CPU does each access on its own, where it would
/// otherwise combine them. Instruction fetches and walks of translation tables
/// are not in the log.
#[derive(Debug, Default)]
pub struct AccessLog {
    is_on: bool,
    /// Some CPUs load with a shared reference. The others and the owner of the
    /// log never have to lock it.
    accesses: Mutex<Accesses>,
}

#[derive(Debug, Default)]
struct Accesses {
    entries: Vec<Entry>,
    bytes: Vec<u8>,
    /// Number of accesses before the instruction.
    first: usize,
    /// Number of accesses up to the end of the instruction, if others can
    /// follow.
    end: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    address: u64,
    /// The contents if they have at most eight bytes, or else their position.
    value: u64,
    size: u32,
    is_write: bool,
}

const WORD: usize = 8;

impl Accesses {
    #[inline]
    fn word(&mut self, is_write: bool, address: u64, size: u8, value: u64) {
        debug_assert!((1..=WORD as u8).contains(&size));
        self.entries.push(Entry {
            address,
            value: value & u64::MAX >> (64 - 8 * u32::from(size)),
            size: size.into(),
            is_write,
        });
    }

    fn add(&mut self, is_write: bool, address: u64, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let value = if bytes.len() <= WORD {
            let mut word = [0; WORD];
            word[..bytes.len()].copy_from_slice(bytes);
            u64::from_le_bytes(word)
        } else {
            let start = self.bytes.len() as u64;
            self.bytes.extend_from_slice(bytes);
            start
        };
        self.entries.push(Entry {
            address,
            value,
            size: bytes.len() as u32,
            is_write,
        });
    }

    fn range(&self, part: Part) -> Range<usize> {
        let end = self.end.unwrap_or(self.entries.len());
        // Without an instruction, the delivery has begun first.
        let first = self.first.min(end);
        match part {
            Part::Before => 0..first,
            Part::Instruction => first..end,
            Part::After => end..self.entries.len(),
        }
    }

    fn read(&self, entry: &Entry) -> Access<'_> {
        let size = entry.size as usize;
        let contents = match size {
            0..=WORD => Contents::Word {
                size: size as u8,
                value: entry.value,
            },
            _ => {
                let start = entry.value as usize;
                Contents::Bytes(&self.bytes[start..start + size])
            }
        };
        Access {
            is_write: entry.is_write,
            address: entry.address,
            contents,
        }
    }
}

impl AccessLog {
    /// Turns the log on or off. Its contents remain.
    pub fn set(&mut self, is_on: bool) {
        self.is_on = is_on;
    }

    #[inline(always)]
    pub fn is_on(&self) -> bool {
        self.is_on
    }

    #[inline]
    fn own(&mut self) -> &mut Accesses {
        let accesses = self.accesses.get_mut();
        accesses.unwrap_or_else(PoisonError::into_inner)
    }

    /// Forgets all accesses. Those that follow belong to the next instruction
    /// unless [`Self::begin`] says that it starts later.
    #[inline]
    pub fn clear(&mut self) {
        let accesses = self.own();
        accesses.entries.clear();
        accesses.bytes.clear();
        accesses.first = 0;
        accesses.end = None;
    }

    pub fn is_empty(&mut self) -> bool {
        self.own().entries.is_empty()
    }

    /// The instruction starts here.
    #[inline]
    pub fn begin(&mut self) {
        let accesses = self.own();
        accesses.first = accesses.entries.len();
        accesses.end = None;
    }

    /// The CPU begins to deliver an exception. If it has executed an
    /// instruction, that has ended.
    #[inline]
    pub fn leave(&mut self) {
        let accesses = self.own();
        accesses.end.get_or_insert(accesses.entries.len());
    }

    /// Adds an access of `size` bytes, at most eight. Only the low bits of
    /// `value` count.
    #[inline]
    pub fn word(&mut self, is_write: bool, address: u64, size: u8, value: u64) {
        self.own().word(is_write, address, size, value);
    }

    /// Adds an access of any size.
    pub fn add(&mut self, is_write: bool, address: u64, bytes: &[u8]) {
        self.own().add(is_write, address, bytes);
    }

    /// [`Self::word`] for a CPU that has only a shared reference.
    pub fn word_shared(&self, is_write: bool, address: u64, size: u8, value: u64) {
        let mut accesses = self.accesses.lock().unwrap_or_else(PoisonError::into_inner);
        accesses.word(is_write, address, size, value);
    }

    /// [`Self::add`] for a CPU that has only a shared reference.
    pub fn add_shared(&self, is_write: bool, address: u64, bytes: &[u8]) {
        let mut accesses = self.accesses.lock().unwrap_or_else(PoisonError::into_inner);
        accesses.add(is_write, address, bytes);
    }

    /// The accesses of `part` in their order.
    pub fn accesses(&mut self, part: Part) -> impl Iterator<Item = Access<'_>> {
        let accesses = &*self.own();
        let entries = accesses.entries[accesses.range(part)].iter();
        entries.map(|entry| accesses.read(entry))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(is_write: bool, address: u64, size: u8, value: u64) -> Access<'static> {
        Access {
            is_write,
            address,
            contents: Contents::Word { size, value },
        }
    }

    fn addresses(log: &mut AccessLog, part: Part) -> Vec<u64> {
        log.accesses(part).map(|access| access.address).collect()
    }

    #[test]
    fn small_accesses_are_words() {
        let mut log = AccessLog::default();
        log.word(false, 0x1000, 2, 0xffff_1234);
        log.add(true, 0x2000, &[1, 2, 3]);
        log.add(true, 0x3000, &[]);
        log.add_shared(false, 0x4000, &[7; 9]);
        log.add(false, 0x5000, &[8; 32]);
        log.word_shared(true, 0x6000, 8, u64::MAX);
        let bytes = |address, bytes| Access {
            is_write: false,
            address,
            contents: Contents::Bytes(bytes),
        };
        let expected = [
            word(false, 0x1000, 2, 0x1234),
            word(true, 0x2000, 3, 0x03_0201),
            bytes(0x4000, &[7; 9]),
            bytes(0x5000, &[8; 32]),
            word(true, 0x6000, 8, u64::MAX),
        ];
        let found: Vec<Access<'_>> = log.accesses(Part::Instruction).collect();
        assert_eq!(found, expected);
        assert!(addresses(&mut log, Part::Before).is_empty());
        assert!(addresses(&mut log, Part::After).is_empty());
        log.clear();
        assert!(log.is_empty());
        assert!(addresses(&mut log, Part::Instruction).is_empty());
    }

    #[test]
    fn deliveries_do_not_belong_to_the_instruction() {
        let mut log = AccessLog::default();
        log.set(true);
        // An interrupt, whose handler begins with a load that faults.
        log.leave();
        log.word(true, 1, 1, 1);
        log.begin();
        log.word(false, 2, 1, 2);
        log.leave();
        log.word(true, 3, 1, 3);
        // The delivery fails, which causes another exception.
        log.leave();
        log.word(true, 4, 1, 4);
        assert_eq!(addresses(&mut log, Part::Before), [1]);
        assert_eq!(addresses(&mut log, Part::Instruction), [2]);
        assert_eq!(addresses(&mut log, Part::After), [3, 4]);
        // An interrupt without an instruction.
        log.clear();
        log.leave();
        log.word(true, 5, 1, 5);
        assert!(addresses(&mut log, Part::Before).is_empty());
        assert!(addresses(&mut log, Part::Instruction).is_empty());
        assert_eq!(addresses(&mut log, Part::After), [5]);
        assert!(log.is_on());
    }
}
