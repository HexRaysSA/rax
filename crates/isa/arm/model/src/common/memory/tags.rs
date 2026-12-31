//! Allocation tags of the Memory Tagging Extension, for native code.

use std::ptr::NonNull;

/// The allocation tags of one 4 KiB page of physical memory.
#[derive(Clone, Copy, Debug)]
pub struct TagPage {
    tags: NonNull<u8>,
    is_checked: bool,
}

impl TagPage {
    /// The number of tags in a page, which is also their alignment.
    pub const GRANULES: usize = 4096 / 16;

    /// The page whose tags start at `tags`, or `None` if the address is not a
    /// multiple of [`Self::GRANULES`]. `is_checked` tells whether an access to the
    /// page needs an address with the tag of each of its granules.
    ///
    /// Each granule has a byte with its tag in the low 4 bits and zeros above. Native
    /// code loads and stores these bytes as the threads of other CPUs do: each one
    /// is an atomic variable. They have to stay in place as long as a host pointer to
    /// the data of the page.
    pub fn new(tags: NonNull<u8>, is_checked: bool) -> Option<Self> {
        (tags.addr().get() % Self::GRANULES == 0).then_some(Self { tags, is_checked })
    }

    /// The address of the first tag, which is a multiple of [`Self::GRANULES`].
    pub fn address(&self) -> u64 {
        self.tags.addr().get() as u64
    }

    pub fn is_checked(&self) -> bool {
        self.is_checked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tags_of_a_page_are_aligned() {
        #[repr(align(256))]
        struct Tags([u8; TagPage::GRANULES + 1]);

        let mut tags = Tags([0; TagPage::GRANULES + 1]);
        for is_checked in [false, true] {
            let page = TagPage::new(NonNull::from(&mut tags.0[0]), is_checked).unwrap();
            assert_eq!(page.address(), &raw const tags as u64);
            assert_eq!(page.is_checked(), is_checked);
            for offset in [1, 16, 255] {
                assert!(TagPage::new(NonNull::from(&mut tags.0[offset]), is_checked).is_none());
            }
        }
    }
}
