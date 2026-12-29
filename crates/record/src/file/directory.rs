//! The list of all pages, which a finished recording has at its end.
//!
//! Pages follow each other without gaps, so the list needs no offsets. When
//! it is missing, as after an interruption, [`Directory::scan`] finds the same
//! information by following the page headers.

use crate::page::{
    FILE_HEADER, PAGE_HEADER, Page, PageBuilder, PageHeader, PageKind, STREAM_ENTRY,
};
use crate::wire::{Cursor, FormatError, Result, put_varint};
use rax_digest::Sha256;

mod stream {
    pub const KINDS: u16 = 1;
    pub const LANES: u16 = 2;
    pub const LENGTHS: u16 = 3;
    pub const BASES: u16 = 4;
    pub const IDENTITY: u16 = 5;
}

/// Last bytes of a finished recording.
const FOOTER_MAGIC: [u8; 8] = *b"RXTDONE\n";
/// Bytes of the footer: offset of the directory page, bytes of the page, a
/// reserved word and the marker.
pub const FOOTER: usize = 32;

/// A page of a recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageRef {
    pub offset: u64,
    /// Bytes including the header.
    pub length: u64,
    /// See [`PageKind`]. A newer writer may use kinds that are not known.
    pub kind: u8,
    pub lane: u32,
    pub base: u64,
}

/// The pages of a recording in the order of the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Directory {
    pub pages: Vec<PageRef>,
    /// SHA-256 of the digests of all pages in order. It identifies the
    /// recording by its content.
    pub identity: [u8; 32],
    /// End of the last page.
    pub end: u64,
    /// Whether the recording has its own directory, which only a finished
    /// one has.
    pub finished: bool,
}

/// Collects pages while they are written.
#[derive(Clone)]
pub struct DirectoryBuilder {
    pages: Vec<PageRef>,
    identity: Sha256,
    end: u64,
}

impl Default for DirectoryBuilder {
    fn default() -> Self {
        Self {
            pages: Vec::new(),
            identity: Sha256::new(),
            end: FILE_HEADER as u64,
        }
    }
}

impl DirectoryBuilder {
    /// Adds the page that follows the previous one.
    pub fn add(&mut self, header: &PageHeader) -> Result<()> {
        let length = header.total().ok_or(FormatError::Truncated)?;
        let end = self.end.checked_add(length).ok_or(FormatError::Truncated)?;
        self.pages.push(PageRef {
            offset: self.end,
            length,
            kind: header.kind,
            lane: header.lane,
            base: header.base,
        });
        self.identity.update(&header.digest);
        self.end = end;
        Ok(())
    }

    /// End of the last page.
    pub fn end(&self) -> u64 {
        self.end
    }

    pub fn finish(self) -> Directory {
        Directory {
            pages: self.pages,
            identity: self.identity.finalize(),
            end: self.end,
            finished: false,
        }
    }
}

impl Directory {
    /// Most bytes that [`Self::encode`] returns for this number of pages.
    pub fn bound(pages: u64) -> u64 {
        // The kind and three numbers of at most 32, 64 and 64 bits.
        const ENTRY: u64 = 1 + 5 + 10 + 10;
        const FIXED: usize = PAGE_HEADER + 5 * STREAM_ENTRY + 32 + FOOTER;
        pages.saturating_mul(ENTRY).saturating_add(FIXED as u64)
    }

    /// Follows the page headers of a file with `length` bytes and stops
    /// before the first page that is missing or cut off. `read` fills a
    /// buffer from an offset.
    pub fn scan(length: u64, mut read: impl FnMut(u64, &mut [u8]) -> Result<()>) -> Result<Self> {
        let mut builder = DirectoryBuilder::default();
        let mut header = [0; PAGE_HEADER];
        while length.saturating_sub(builder.end) >= PAGE_HEADER as u64 {
            read(builder.end, &mut header)?;
            let Ok(header) = PageHeader::decode(&header) else {
                break;
            };
            let end = header
                .total()
                .and_then(|total| builder.end.checked_add(total));
            if end.is_none_or(|end| end > length) || header.kind == PageKind::Directory as u8 {
                break;
            }
            builder.add(&header)?;
        }
        Ok(builder.finish())
    }

    /// The bytes that finish a recording: the directory page and the footer.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut page = PageBuilder::new(PageKind::Directory, 0, self.pages.len() as u64);
        let mut lanes = Vec::new();
        let mut lengths = Vec::new();
        let mut bases = Vec::new();
        for entry in &self.pages {
            put_varint(&mut lanes, entry.lane.into());
            put_varint(&mut lengths, entry.length);
            put_varint(&mut bases, entry.base);
        }
        let kinds = self.pages.iter().map(|entry| entry.kind).collect();
        page.stream(stream::KINDS, kinds);
        page.stream(stream::LANES, lanes);
        page.stream(stream::LENGTHS, lengths);
        page.stream(stream::BASES, bases);
        page.stream(stream::IDENTITY, self.identity.to_vec());
        let mut bytes = page.seal(crate::page::Compression::Balanced)?;
        let length = bytes.len() as u64;
        bytes.extend_from_slice(&self.end.to_le_bytes());
        bytes.extend_from_slice(&length.to_le_bytes());
        bytes.extend_from_slice(&[0; 8]);
        bytes.extend_from_slice(&FOOTER_MAGIC);
        Ok(bytes)
    }

    /// Reads the directory at the end of a finished recording. Returns `None`
    /// when there is none.
    pub fn read(file: &[u8]) -> Result<Option<Self>> {
        let Some(at) = file
            .len()
            .checked_sub(FOOTER)
            .filter(|at| *at >= FILE_HEADER)
        else {
            return Ok(None);
        };
        let (offset, length) = {
            let mut footer = Cursor::new(&file[at..]);
            let fields = (footer.u64()?, footer.u64()?);
            footer.u64()?;
            if footer.take(FOOTER_MAGIC.len())? != FOOTER_MAGIC {
                return Ok(None);
            }
            fields
        };
        if offset.checked_add(length) != Some(at as u64) || offset < FILE_HEADER as u64 {
            return Err(FormatError::Invalid("footer of a recording"));
        }
        let bytes = &file[offset as usize..at];
        Page::verify(bytes).map_err(|error| error.at(offset))?;
        let page = Page::parse(bytes)?;
        if page.header.kind != PageKind::Directory as u8 {
            return Err(FormatError::Invalid("footer of a recording"));
        }
        let lanes = page.stream(stream::LANES)?;
        let mut lanes = Cursor::new(&lanes);
        let lengths = page.stream(stream::LENGTHS)?;
        let mut lengths = Cursor::new(&lengths);
        let bases = page.stream(stream::BASES)?;
        let mut bases = Cursor::new(&bases);
        let mut end = FILE_HEADER as u64;
        let mut pages = Vec::new();
        for kind in page.stream(stream::KINDS)?.iter() {
            let entry = PageRef {
                offset: end,
                length: lengths.varint()?,
                kind: *kind,
                lane: lanes.below(1 << 32, "lane")? as u32,
                base: bases.varint()?,
            };
            end = end
                .checked_add(entry.length)
                .filter(|end| *end <= offset && entry.length >= PAGE_HEADER as u64)
                .ok_or(FormatError::Invalid("length of a page"))?;
            pages.push(entry);
        }
        lanes.finish()?;
        lengths.finish()?;
        bases.finish()?;
        if end != offset {
            return Err(FormatError::Invalid("directory that lacks pages"));
        }
        let identity = page.stream(stream::IDENTITY)?;
        Ok(Some(Self {
            pages,
            identity: identity[..]
                .try_into()
                .map_err(|_| FormatError::Truncated)?,
            end,
            finished: true,
        }))
    }
}
