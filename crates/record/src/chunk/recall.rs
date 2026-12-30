//! Second walk over a capture: what does a reader know about memory before each
//! access? This does not depend on registers.

use super::capture::Capture;
use super::encode::PageUse;
use super::event::Event;
use crate::shadow::{Found, READ, Shadow, WRITTEN};
use crate::spans::{Bits, from_bits, mark};

/// Pages that one change of unknown extent may add to an index.
const MAX_UNKNOWN_PAGES: u64 = 256;

#[derive(Default)]
pub(super) struct Recall {
    /// A [`Found`] for every word that the instructions read. Words that they
    /// write count as the same.
    pub found: Vec<u8>,
    /// Transfers that returned what the chunk already knew.
    pub known: Vec<bool>,
    /// Memory that was not observed may have changed.
    pub barrier: bool,
    /// Pages that the capture used, with [`READ`] and [`WRITTEN`] and the used
    /// bytes. A page can occur several times.
    pages: Vec<(u64, u8, Bits)>,
    shadow: Shadow,
}

impl Recall {
    #[inline(never)]
    pub fn run(&mut self, capture: &Capture) {
        let mut shadow = std::mem::take(&mut self.shadow);
        self.follow(capture, &mut shadow);
        self.shadow = shadow;
    }

    fn follow(&mut self, capture: &Capture, shadow: &mut Shadow) {
        self.found.clear();
        self.found.reserve(capture.data.len());
        self.known.clear();
        self.barrier = false;
        self.pages.clear();
        shadow.clear();
        let mut events = capture.events.iter().peekable();
        let mut addresses = capture.addresses.iter();
        let mut words = capture.data.iter();
        let mut index = 0;
        loop {
            while let Some((_, event)) = events.next_if(|event| event.0 as usize == index) {
                let known = self.apply(event, shadow);
                self.known.push(known);
            }
            if index == capture.len() {
                break;
            }
            let next = events
                .peek()
                .map_or(capture.len(), |event| event.0 as usize);
            let stop = next.clamp(index + 1, capture.len());
            for shape in &capture.shapes[index..stop] {
                for access in shape.accesses() {
                    let address = *addresses.next().expect("one address for each access");
                    for lane in 0..access.lanes() {
                        let place = address.wrapping_add(8 * lane as u64);
                        let value = *words.next().expect("the words of each access");
                        let size = access.lane_size(lane);
                        self.found.push(if access.write {
                            shadow.store(place, size, value, WRITTEN);
                            Found::Same as u8
                        } else {
                            shadow.read(place, size, value) as u8
                        });
                    }
                }
            }
            index = stop;
        }
        self.pages.extend(shadow.pages());
    }

    /// The pages that the capture used, in ascending order.
    pub fn take_pages(&mut self) -> Vec<PageUse> {
        let mut pages = std::mem::take(&mut self.pages);
        pages.sort_unstable_by_key(|page| page.0);
        pages.dedup_by(|page, kept| {
            let same = page.0 == kept.0;
            if same {
                kept.1 |= page.1;
                for (kept, bits) in kept.2.iter_mut().zip(page.2) {
                    *kept |= bits;
                }
            }
            same
        });
        let pages = pages.iter().map(|(number, uses, bits)| PageUse {
            number: *number,
            uses: *uses,
            spans: from_bits(bits),
        });
        pages.collect()
    }

    /// Lists the pages of a range that the shadow does not hold.
    fn use_pages(&mut self, address: u64, length: u64, uses: u8) {
        let end = address.saturating_add(length.saturating_sub(1));
        let (first, last) = (address >> 12, end >> 12);
        if last - first < MAX_UNKNOWN_PAGES {
            self.pages.extend((first..=last).map(|page| {
                let inside = |place: u64| (place.clamp(page << 12, page << 12 | 0xfff) & 0xfff);
                let mut bits = [0; 64];
                mark(
                    &mut bits,
                    inside(address) as usize,
                    inside(end) as usize + 1,
                );
                (page, uses, bits)
            }));
        } else {
            self.barrier = true;
        }
    }

    /// Applies an event to the shadow. Returns whether it is a read of known
    /// contents.
    fn apply(&mut self, event: &Event, shadow: &mut Shadow) -> bool {
        match event {
            Event::Memory { address, bytes } => shadow.write(*address, bytes, WRITTEN),
            Event::Transfer {
                write,
                address,
                bytes,
            } => {
                let known = !write
                    && bytes.iter().enumerate().all(|(index, byte)| {
                        shadow.byte(address.wrapping_add(index as u64)) == Some(*byte)
                    });
                shadow.write(*address, bytes, if *write { WRITTEN } else { READ });
                return known;
            }
            Event::MemoryUnknown { address, length }
            | Event::UnknownTransfer {
                write: true,
                address,
                length,
            } => {
                shadow.forget(*address, *length);
                self.use_pages(*address, *length, WRITTEN);
            }
            Event::UnknownTransfer {
                address, length, ..
            } => self.use_pages(*address, *length, READ),
            Event::Window { .. } | Event::Gap { .. } => {
                self.pages.extend(shadow.pages());
                shadow.clear();
                self.barrier = true;
            }
            _ => {}
        }
        false
    }
}
