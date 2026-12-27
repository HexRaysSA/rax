//! RAM that begins at the start of a page in host memory.

use std::ops::{Deref, DerefMut};

/// Bytes whose first one is at a multiple of [`Self::ALIGNMENT`] in host memory.
///
/// A `Vec<u8>` promises no alignment, and some allocators begin it 16 bytes behind
/// the start of a page. Native code could not access such RAM directly, see
/// [`super::ArmMemory::jit_ram_page_host_ptr`].
#[derive(Debug)]
pub(super) struct PageAlignedBytes {
    /// Nothing changes its length, so its bytes stay where they are.
    storage: Vec<u8>,
    start: usize,
    length: usize,
}

impl PageAlignedBytes {
    const ALIGNMENT: usize = 4096;

    pub(super) fn zeroed(length: usize) -> Self {
        let storage = vec![0; length + Self::ALIGNMENT - 1];
        Self {
            start: Self::distance_to_page(&storage),
            storage,
            length,
        }
    }

    fn distance_to_page(bytes: &[u8]) -> usize {
        bytes.as_ptr().addr().wrapping_neg() % Self::ALIGNMENT
    }
}

impl From<Vec<u8>> for PageAlignedBytes {
    /// Keeps the allocation if it is aligned.
    fn from(bytes: Vec<u8>) -> Self {
        if Self::distance_to_page(&bytes) == 0 {
            return Self {
                start: 0,
                length: bytes.len(),
                storage: bytes,
            };
        }
        let mut aligned = Self::zeroed(bytes.len());
        aligned.copy_from_slice(&bytes);
        aligned
    }
}

impl Deref for PageAlignedBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.storage[self.start..][..self.length]
    }
}

impl DerefMut for PageAlignedBytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.storage[self.start..][..self.length]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ram_begins_at_the_start_of_a_host_page() {
        for length in [0, 1, 0x1000, 0x1234, 0x20_0000] {
            let zeroed = PageAlignedBytes::zeroed(length);
            assert_eq!(zeroed.as_ptr().addr() % 4096, 0, "{length}");
            assert_eq!(*zeroed, vec![0; length], "{length}");

            let bytes: Vec<u8> = (0..length).map(|index| (index * 7) as u8).collect();
            let mut copied = PageAlignedBytes::from(bytes.clone());
            assert_eq!(copied.as_ptr().addr() % 4096, 0, "{length}");
            assert_eq!(*copied, bytes, "{length}");
            copied.fill(0xff);
            assert_eq!(*copied, vec![0xff; length], "{length}");
        }
    }
}
