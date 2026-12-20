//! Mapping policy for private, anonymous and shared ranges.

use std::sync::Arc;

use super::PAGE_SIZE;
use super::shared::SharedObject;

pub use rax_user_core::mm::{BytesSource, HostFileSource, PageSource, SourceIdentity};

/// Where a mapped range's page contents come from on first touch.
#[derive(Clone, Debug)]
pub enum Backing {
    /// Zero-filled anonymous memory.
    Anonymous,
    /// Bytes of `source`; the range's first byte maps `offset`.
    Source {
        source: Arc<dyn PageSource>,
        offset: u64,
    },
    /// The pages of a shared object themselves; the range's first byte is
    /// at `offset`.
    Shared {
        object: Arc<SharedObject>,
        offset: u64,
    },
}

impl Backing {
    /// The backing seen `delta` bytes further into the range.
    pub fn advanced(&self, delta: u64) -> Backing {
        match self {
            Backing::Anonymous => Backing::Anonymous,
            Backing::Source { source, offset } => Backing::Source {
                source: source.clone(),
                offset: offset + delta,
            },
            Backing::Shared { object, offset } => Backing::Shared {
                object: object.clone(),
                offset: offset + delta,
            },
        }
    }

    /// Whether `next`, placed directly after a range of `len` bytes with this
    /// backing, continues it.
    pub fn continues_into(&self, len: u64, next: &Backing) -> bool {
        match (self, next) {
            (Backing::Anonymous, Backing::Anonymous) => true,
            (
                Backing::Source { source, offset },
                Backing::Source {
                    source: next_source,
                    offset: next_offset,
                },
            ) => Arc::ptr_eq(source, next_source) && offset + len == *next_offset,
            // A System V segment's mappings are never merged: each is an
            // attach (Linux's is_mergeable_vma refuses VMAs with a close
            // operation, which shm's have).
            (
                Backing::Shared { object, offset },
                Backing::Shared {
                    object: next_object,
                    offset: next_offset,
                },
            ) => {
                Arc::ptr_eq(object, next_object)
                    && offset + len == *next_offset
                    && object.sysv_id().is_none()
            }
            _ => false,
        }
    }

    /// The object's size a page lies beyond when an access to it is a bus
    /// error: the source's or shared object's size, rounded up to a page.
    pub fn end(&self) -> Option<u64> {
        match self {
            Backing::Anonymous => None,
            Backing::Source { source, .. } => Some(source.len().div_ceil(PAGE_SIZE) * PAGE_SIZE),
            Backing::Shared { object, .. } => Some(object.page_end(object.len())),
        }
    }

    /// Fills `page` (one page) with the contents at `delta` bytes into the
    /// range. Returns `Ok(false)` when the page lies wholly past the end of
    /// the source (an access raises a bus error).
    pub fn fill_page(&self, delta: u64, page: &mut [u8]) -> std::io::Result<bool> {
        debug_assert_eq!(page.len() as u64, PAGE_SIZE);
        match self {
            Backing::Anonymous => {
                page.fill(0);
                Ok(true)
            }
            Backing::Source { source, offset } => {
                let file_offset = offset + delta;
                let len = source.len();
                if file_offset >= len.div_ceil(PAGE_SIZE) * PAGE_SIZE {
                    return Ok(false);
                }
                let n = source.read_at(file_offset, page)?;
                page[n..].fill(0);
                Ok(true)
            }
            Backing::Shared { object, offset } => {
                let file_offset = offset + delta;
                if file_offset >= object.page_end(object.len()) {
                    return Ok(false);
                }
                let n = object.read_at(file_offset, page)?;
                page[n..].fill(0);
                Ok(true)
            }
        }
    }

    /// Source identity for diagnostics.
    pub fn identity(&self) -> SourceIdentity {
        match self {
            Backing::Anonymous => SourceIdentity::default(),
            Backing::Source { source, .. } => source.identity(),
            Backing::Shared { object, .. } => object.identity(),
        }
    }

    /// Offset of the range start within the source (zero for anonymous).
    pub fn offset(&self) -> u64 {
        match self {
            Backing::Anonymous => 0,
            Backing::Source { offset, .. } | Backing::Shared { offset, .. } => *offset,
        }
    }
}
