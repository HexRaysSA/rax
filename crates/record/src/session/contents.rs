//! Records the whole memory of a guest at once.
//!
//! What instructions load and store tells only a part of the memory. A checkpoint
//! adds the rest, so that every byte is known from there on. Most pages are the
//! same as at the last checkpoint. The file has each contents of a page only once,
//! and events name their place.

use crate::file::contents::PAGE;
use crate::system::{Kept, PAGE_BITS, SystemEvent};
use rax_digest::Sha256;
use std::collections::{HashMap, HashSet};

/// Bytes that are compared with earlier ones.
const UNIT: usize = 1 << PAGE_BITS;

/// A half-open range of addresses at which a guest has memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    pub start: u64,
    pub end: u64,
    /// Nobody has used it yet, so that it has only zeros.
    pub is_zero: bool,
}

/// The memory of a guest, or that of one of its address spaces.
pub trait GuestMemory {
    /// All of it whose contents cannot change without the recorder noticing it, in
    /// ascending order.
    fn extents(&self) -> Vec<Extent>;

    /// Copies the contents at `address`, which are in one extent. Returns `false`
    /// if that is not possible.
    fn read(&self, address: u64, bytes: &mut [u8]) -> bool;
}

/// A part of a digest, which is long enough to tell pages apart.
type Digest = [u8; 16];

/// What a lane has stored of the memory so far.
#[derive(Default)]
pub(super) struct Contents {
    known: HashMap<Digest, Kept>,
    /// Bytes in the contents of the lane.
    length: u64,
    /// The last ones of them, which are not in a page yet.
    pending: Vec<u8>,
    /// The address spaces with a checkpoint since the last window began.
    done: HashSet<u64>,
}

/// Memory with contents that follow each other in the file.
struct Run {
    start: u64,
    end: u64,
    kept: Option<Kept>,
}

impl Run {
    /// Whether `next` has what follows.
    fn is_continued_by(&self, next: &Self) -> bool {
        let shift = |kept: Option<Kept>, by: u64| {
            kept.map(|kept| Kept {
                offset: kept.offset + by,
                ..kept
            })
        };
        self.end == next.start && shift(self.kept, self.end - self.start) == next.kept
    }
}

impl Contents {
    /// The next instruction of every address space needs a checkpoint.
    pub fn expire(&mut self) {
        self.done.clear();
    }

    pub fn is_done(&self, space: u64) -> bool {
        self.done.contains(&space)
    }

    /// The process continues as another lane, whose contents begin again. Those of
    /// the last lane stay where they are.
    pub fn separate(&mut self) {
        self.pending.clear();
        self.length = 0;
        self.done.clear();
    }

    /// Makes a checkpoint of these extents of the address space `space` for the
    /// lane `lane`. Returns the events that name them. `store` gets full pages of
    /// contents and their offsets, and [`Self::take`] returns the rest.
    pub fn save(
        &mut self,
        (lane, space): (u32, u64),
        memory: &dyn GuestMemory,
        extents: &[Extent],
        mut store: impl FnMut((u64, Vec<u8>)),
    ) -> Vec<SystemEvent> {
        self.done.insert(space);
        let mut runs: Vec<Run> = Vec::new();
        let mut add = |run: Run| match runs.last_mut() {
            Some(last) if last.is_continued_by(&run) => last.end = run.end,
            _ => runs.push(run),
        };
        let mut buffer = vec![0; UNIT];
        for extent in extents {
            if extent.is_zero {
                add(Run {
                    start: extent.start,
                    end: extent.end,
                    kept: None,
                });
                continue;
            }
            let mut start = extent.start;
            while start < extent.end {
                let rest = UNIT - start as usize % UNIT;
                let length = rest.min((extent.end - start) as usize);
                let bytes = &mut buffer[..length];
                let end = start + length as u64;
                if memory.read(start, bytes) {
                    let (kept, page) = self.keep(lane, bytes);
                    page.into_iter().for_each(&mut store);
                    add(Run { start, end, kept });
                }
                start = end;
            }
        }
        let events = runs.into_iter().map(|run| SystemEvent::Contents {
            address: run.start,
            length: run.end - run.start,
            kept: run.kept,
        });
        events.collect()
    }

    /// Where the file has `bytes`, at most [`UNIT`], possibly from now on. Returns
    /// `None` if they are all zero. If a page is full now, returns also that.
    pub fn keep(&mut self, lane: u32, bytes: &[u8]) -> (Option<Kept>, Option<(u64, Vec<u8>)>) {
        // This has no early exit, so that it uses vectors.
        if bytes.iter().fold(0, |all, byte| all | byte) == 0 {
            return (None, None);
        }
        let digest = digest(bytes);
        if let Some(kept) = self.known.get(&digest) {
            return (Some(*kept), None);
        }
        let kept = Kept {
            lane,
            offset: self.length,
        };
        self.known.insert(digest, kept);
        self.length += bytes.len() as u64;
        self.pending.extend_from_slice(bytes);
        let is_full = self.pending.len() + UNIT > PAGE;
        (Some(kept), is_full.then(|| self.take()).flatten())
    }

    /// The last contents and their offset. The file needs them before a chunk
    /// that names them.
    pub fn take(&mut self) -> Option<(u64, Vec<u8>)> {
        let bytes = std::mem::take(&mut self.pending);
        (!bytes.is_empty()).then(|| (self.length - bytes.len() as u64, bytes))
    }
}

fn digest(bytes: &[u8]) -> Digest {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let mut part = Digest::default();
    part.copy_from_slice(&hasher.finalize()[..16]);
    part
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Test(Vec<Extent>, Vec<u8>);

    impl GuestMemory for Test {
        fn extents(&self) -> Vec<Extent> {
            self.0.clone()
        }

        fn read(&self, address: u64, bytes: &mut [u8]) -> bool {
            let start = address as usize;
            let found = self.1.get(start..start + bytes.len());
            found.map(|found| bytes.copy_from_slice(found)).is_some()
        }
    }

    fn extent(start: u64, end: u64, is_zero: bool) -> Extent {
        Extent {
            start,
            end,
            is_zero,
        }
    }

    fn event(address: u64, length: u64, kept: Option<(u32, u64)>) -> SystemEvent {
        SystemEvent::Contents {
            address,
            length,
            kept: kept.map(|(lane, offset)| Kept { lane, offset }),
        }
    }

    /// The events of a checkpoint, and what it adds to the contents of the lane.
    fn save(
        contents: &mut Contents,
        lane: u32,
        memory: &Test,
        extents: &[Extent],
    ) -> (Vec<SystemEvent>, Vec<(u64, Vec<u8>)>) {
        let mut stored = Vec::new();
        let events = contents.save((lane, 7), memory, extents, |page| stored.push(page));
        stored.extend(contents.take());
        assert_eq!(contents.take(), None);
        (events, stored)
    }

    #[test]
    fn equal_pages_are_stored_once() {
        let mut memory = vec![0; 0x9000];
        memory[0x1000..0x2000].fill(1);
        memory[0x2000..0x3000].fill(2);
        memory[0x5000..0x6000].fill(1);
        memory[0x6000..0x7000].fill(3);
        memory[0x8000..].fill(4);
        let extents = vec![
            extent(0x800, 0x7000, false),
            extent(0x7000, 0x8000, true),
            extent(0x8000, 0x8800, false),
            // This cannot be read.
            extent(0x9000, 0xa000, false),
            extent(0x1_0000, 0x10_0000, true),
        ];
        let mut memory = Test(extents, memory);
        let mut contents = Contents::default();
        assert!(!contents.is_done(7));
        let extents = memory.extents();
        let (events, stored) = save(&mut contents, 5, &memory, &extents);
        assert!(contents.is_done(7) && !contents.is_done(8));
        let expected = [
            event(0x800, 0x800, None),
            event(0x1000, 0x2000, Some((5, 0))),
            event(0x3000, 0x2000, None),
            event(0x5000, 0x1000, Some((5, 0))),
            event(0x6000, 0x1000, Some((5, 0x2000))),
            event(0x7000, 0x1000, None),
            event(0x8000, 0x800, Some((5, 0x3000))),
            event(0x1_0000, 0xf_0000, None),
        ];
        assert_eq!(events, expected);
        let bytes: Vec<u8> = [(1, 0x1000), (2, 0x1000), (3, 0x1000), (4, 0x800)]
            .into_iter()
            .flat_map(|(byte, count)| vec![byte; count])
            .collect();
        assert_eq!(stored, [(0, bytes)]);

        // The child of a fork finds the same in the lane of its parent.
        contents.separate();
        assert!(!contents.is_done(7));
        memory.1[0x3000] = 9;
        let (events, stored) = save(&mut contents, 6, &memory, &extents[..1]);
        let expected = [
            event(0x800, 0x800, None),
            event(0x1000, 0x2000, Some((5, 0))),
            event(0x3000, 0x1000, Some((6, 0))),
            event(0x4000, 0x1000, None),
            event(0x5000, 0x1000, Some((5, 0))),
            event(0x6000, 0x1000, Some((5, 0x2000))),
        ];
        assert_eq!(events, expected);
        assert_eq!(stored.len(), 1);
        assert_eq!((stored[0].0, stored[0].1.len()), (0, 0x1000));
    }

    #[test]
    fn long_contents_fill_several_pages() {
        let bytes: Vec<u8> = (0..PAGE + 0x3000).map(|at| (at / 7 % 251) as u8).collect();
        let memory = Test(vec![extent(0, bytes.len() as u64, false)], bytes.clone());
        let extents = memory.extents();
        let (events, stored) = save(&mut Contents::default(), 0, &memory, &extents);
        assert_eq!(events, [event(0, bytes.len() as u64, Some((0, 0)))]);
        let offsets: Vec<u64> = stored.iter().map(|page| page.0).collect();
        assert_eq!(offsets, [0, PAGE as u64]);
        let stored: Vec<u8> = stored.into_iter().flat_map(|page| page.1).collect();
        assert!(stored == bytes);
    }
}
