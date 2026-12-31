//! Search of the translation buffer. The address space and the page of every
//! entry are kept once more in a form that a host compares in its vector
//! registers. An operating system uses most of the 128 entries, and its
//! handler for a miss tests all of them before it writes a new one.
use super::{COUNT, Entry};

const ENTRIES: usize = COUNT as usize;
/// Entries of one comparison.
const LANES: usize = 16;
/// Address space and page of a key.
const COMPARED: u32 = (1 << 27) - 1;
/// A bit that no key has.
const NEVER: u32 = 1 << 31;

/// The key of an entry in the bits of its mask.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Keys {
    values: [u32; ENTRIES],
    masks: [u32; ENTRIES],
}

impl Default for Keys {
    fn default() -> Self {
        Self {
            values: [NEVER; ENTRIES],
            masks: [NEVER; ENTRIES],
        }
    }
}

impl Keys {
    pub(super) fn new(entries: impl Iterator<Item = Entry>) -> Self {
        let mut keys = Self::default();
        for (index, entry) in entries.enumerate() {
            keys.set(index, entry);
        }
        keys
    }

    pub(super) fn set(&mut self, index: usize, entry: Entry) {
        let mask = entry.compared();
        (self.masks[index], self.values[index]) = match mask {
            Some(mask) => (mask, entry.key() & mask),
            None => (NEVER, NEVER),
        };
    }

    /// Indices of the entries that translate the page of the key, in their
    /// order.
    pub(super) fn matching(&self, key: u32) -> impl Iterator<Item = usize> + '_ {
        let key = key & COMPARED;
        let values = self.values.as_chunks::<LANES>().0.iter();
        let masks = self.masks.as_chunks::<LANES>().0.iter();
        values
            .zip(masks)
            .enumerate()
            .filter(move |(_, (values, masks))| {
                (0..LANES).fold(false, |found, lane| {
                    found | ((values[lane] ^ key) & masks[lane] == 0)
                })
            })
            .flat_map(move |(chunk, (values, masks))| {
                (0..LANES)
                    .filter(move |&lane| (values[lane] ^ key) & masks[lane] == 0)
                    .map(move |lane| chunk * LANES + lane)
            })
    }
}
