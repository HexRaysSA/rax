//! Collects execution until there is enough for a chunk.

use super::event::Event;
use crate::form::{AccessShape, MAX_ACCESSES, Site};

/// Largest access in the shape of a form.
const MAX_ACCESS: usize = 64;

/// The accesses of an instruction, one byte each: the size, and bit 7 for a
/// write.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Shape(pub u64);

impl Shape {
    pub fn accesses(self) -> impl Iterator<Item = AccessShape> {
        let bytes = self.0.to_le_bytes().into_iter();
        bytes.take_while(|byte| *byte != 0).map(|byte| AccessShape {
            write: byte & 0x80 != 0,
            size: byte & 0x7f,
        })
    }
}

/// Execution that has not been encoded yet, stored by kind of value.
#[derive(Debug, Default)]
pub struct Capture {
    /// Static instructions that no earlier capture of the lane has used.
    pub(super) new_sites: Vec<Site>,
    /// The static instruction of each instruction.
    pub(super) sites: Vec<u32>,
    pub(super) shapes: Vec<Shape>,
    /// Address of every access.
    pub(super) addresses: Vec<u64>,
    /// Contents of every access in units of eight bytes.
    pub(super) data: Vec<u64>,
    /// Number of changed cells of each instruction.
    pub(super) changes: Vec<u16>,
    pub(super) cells: Vec<u16>,
    pub(super) values: Vec<u64>,
    pub(super) events: Vec<(u32, Event)>,
    event_weight: usize,
    /// Accesses of the open instruction.
    open: Vec<AccessShape>,
    /// Position of its first address, value and cell.
    start: (usize, usize, usize),
    /// Whether an access of the open instruction does not fit in a form.
    oversized: Vec<(usize, Vec<u8>)>,
}

impl Capture {
    /// Number of finished instructions.
    pub fn len(&self) -> usize {
        self.sites.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sites.is_empty() && self.events.is_empty()
    }

    /// Number of finished instructions that have retired.
    pub fn retired(&self) -> usize {
        let is_unfinished = |event: &Event| match event {
            Event::Outcome(outcome) => !outcome.has_retired(),
            _ => false,
        };
        let events = self.events.iter();
        self.len() - events.filter(|(_, event)| is_unfinished(event)).count()
    }

    /// Approximate bytes in memory.
    pub fn weight(&self) -> usize {
        self.sites.len() * 14
            + (self.addresses.len() + self.data.len()) * 8
            + self.cells.len() * 10
            + self.event_weight
    }

    /// Announces the static instruction with the next free number.
    pub fn site(&mut self, site: Site) {
        self.new_sites.push(site);
    }

    /// Adds an event before the next instruction, or to the open one.
    pub fn event(&mut self, event: Event) {
        self.event_weight += event.weight();
        self.events.push((self.sites.len() as u32, event));
    }

    /// Adds an access of the open instruction.
    pub fn access(&mut self, write: bool, address: u64, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        if bytes.len() > MAX_ACCESS {
            self.oversized.push((self.addresses.len(), bytes.to_vec()));
        }
        // An oversized access keeps its place until the instruction ends.
        let kept = &bytes[..bytes.len().min(MAX_ACCESS)];
        self.addresses.push(address);
        for part in kept.chunks(8) {
            let mut word = [0; 8];
            word[..part.len()].copy_from_slice(part);
            self.data.push(u64::from_le_bytes(word));
        }
        self.open.push(AccessShape {
            write,
            size: kept.len() as u8,
        });
    }

    /// Adds an access of at most eight bytes.
    #[inline]
    pub fn access_word(&mut self, write: bool, address: u64, size: u8, value: u64) {
        debug_assert!((1..=8).contains(&size));
        self.addresses.push(address);
        self.data
            .push(value & u64::MAX >> (64 - 8 * u32::from(size)));
        self.open.push(AccessShape { write, size });
    }

    /// Adds a register cell that the open instruction has changed.
    #[inline]
    pub fn cell(&mut self, cell: u16, value: u64) {
        self.cells.push(cell);
        self.values.push(value);
    }

    /// Ends the open instruction.
    #[inline]
    pub fn finish(&mut self, site: u32) {
        let mut shape = 0;
        if self.open.len() > MAX_ACCESSES || !self.oversized.is_empty() {
            self.transfer();
        }
        for (index, access) in self.open.drain(..).enumerate() {
            shape |= u64::from(access.size | u8::from(access.write) << 7) << (8 * index);
        }
        self.shapes.push(Shape(shape));
        self.changes.push((self.cells.len() - self.start.2) as u16);
        self.sites.push(site);
        self.start = (self.addresses.len(), self.data.len(), self.cells.len());
    }

    /// Turns the accesses of the open instruction into events.
    #[cold]
    fn transfer(&mut self) {
        let mut data = self.start.1;
        let mut oversized = std::mem::take(&mut self.oversized).into_iter().peekable();
        let mut transfers: Vec<(bool, u64, Vec<u8>)> = Vec::new();
        for (index, access) in std::mem::take(&mut self.open).into_iter().enumerate() {
            let position = self.start.0 + index;
            let address = self.addresses[position];
            let words = &self.data[data..data + access.lanes()];
            data += access.lanes();
            let bytes = match oversized.next_if(|entry| entry.0 == position) {
                Some((_, bytes)) => bytes,
                None => {
                    let bytes = words.iter().flat_map(|word| word.to_le_bytes());
                    bytes.take(usize::from(access.size)).collect()
                }
            };
            // Neighbours become one transfer.
            match transfers.last_mut() {
                Some((write, start, joined))
                    if *write == access.write
                        && start.wrapping_add(joined.len() as u64) == address =>
                {
                    joined.extend_from_slice(&bytes);
                }
                _ => transfers.push((access.write, address, bytes)),
            }
        }
        for (write, address, bytes) in transfers {
            self.event(Event::Transfer {
                write,
                address,
                bytes,
            });
        }
        self.addresses.truncate(self.start.0);
        self.data.truncate(self.start.1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_and_large_accesses_become_transfers() {
        let mut capture = Capture::default();
        for index in 0..9u64 {
            capture.access_word(false, 0x1000 + 4 * index, 4, index);
        }
        capture.finish(0);
        capture.access(true, 0x2000, &[7; 512]);
        capture.access_word(false, 0x3000, 1, 0xfff);
        capture.finish(1);
        capture.access(false, 0x4000, &[1; 20]);
        capture.finish(2);
        assert_eq!(capture.shapes, [Shape(0), Shape(0), Shape(20)]);
        assert_eq!(capture.addresses, [0x4000]);
        assert_eq!(capture.data.len(), 3);
        let bytes: Vec<u8> = (0..9u32).flat_map(u32::to_le_bytes).collect();
        let transfer = |write, address, bytes| Event::Transfer {
            write,
            address,
            bytes,
        };
        assert_eq!(
            capture.events,
            [
                (0, transfer(false, 0x1000, bytes)),
                (1, transfer(true, 0x2000, vec![7; 512])),
                (1, transfer(false, 0x3000, vec![0xff])),
            ]
        );
    }

    #[test]
    fn shapes_keep_the_order_of_accesses() {
        let mut capture = Capture::default();
        capture.access_word(false, 0, 8, 1);
        capture.access(true, 0, &[0; 64]);
        capture.finish(0);
        let accesses: Vec<AccessShape> = capture.shapes[0].accesses().collect();
        let expected = [(false, 8), (true, 64)];
        let expected = expected.map(|(write, size)| AccessShape { write, size });
        assert_eq!(accesses, expected);
    }
}
