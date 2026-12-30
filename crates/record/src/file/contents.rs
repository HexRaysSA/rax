//! Contents of memory that events name, see
//! [`SystemEvent::Contents`](crate::system::SystemEvent::Contents).
//!
//! The whole memory of a guest is much larger than what the instructions of a
//! chunk use. Its bytes therefore have pages of their own, so that a query pays
//! only for those that it needs. The contents of a lane are one sequence of
//! bytes. Each page continues it with blocks that are compressed one by one.

use super::directory::PageRef;
use super::reader::{Lane, Recording, load};
use crate::page::{Page, PageBuilder, PageKind};
use crate::wire::{FormatError, Result};
use std::borrow::Cow;

/// Bytes of a block. Only the last one of a page can be shorter.
pub const BLOCK: usize = 64 << 10;
/// Bytes of a page of this recorder. A reader checks the digest of a page before
/// it uses a block.
pub const PAGE: usize = 16 * BLOCK;

/// The page with `bytes`, at most [`PAGE`], which are at `offset` in the contents
/// of the lane.
pub fn encode(lane: u32, offset: u64, bytes: &[u8]) -> PageBuilder {
    debug_assert!(bytes.len() <= PAGE);
    let mut page = PageBuilder::new(PageKind::Contents, lane, offset);
    for (stream, block) in (1..).zip(bytes.chunks(BLOCK)) {
        page.stream(stream, block.to_vec());
    }
    page
}

/// Reads contents. It keeps the last block, because neighbours in memory are
/// often neighbours here.
pub struct Contents<'r, 'a> {
    recording: &'r Recording<'a>,
    page: Option<(PageRef, Page<'a>)>,
    /// A block and its offset in the contents of a lane.
    block: Option<(u32, u64, Cow<'a, [u8]>)>,
}

impl<'r, 'a> Contents<'r, 'a> {
    pub fn new(recording: &'r Recording<'a>) -> Self {
        Self {
            recording,
            page: None,
            block: None,
        }
    }

    /// Copies what the contents of `lane` have at `offset`. Returns `false` if
    /// the file does not have all of it, as when the recorder was interrupted.
    pub fn read(&mut self, lane: u32, mut offset: u64, mut bytes: &mut [u8]) -> Result<bool> {
        while !bytes.is_empty() {
            let Some(found) = self.find(lane, offset)? else {
                return Ok(false);
            };
            let length = found.len().min(bytes.len());
            let (part, rest) = bytes.split_at_mut(length);
            part.copy_from_slice(&found[..length]);
            bytes = rest;
            offset = offset.wrapping_add(length as u64);
        }
        Ok(true)
    }

    /// What follows `offset` in the block that has it.
    fn find(&mut self, number: u32, offset: u64) -> Result<Option<&[u8]>> {
        let has_byte = |block: &(u32, u64, Cow<'a, [u8]>)| {
            block.0 == number && offset.wrapping_sub(block.1) < block.2.len() as u64
        };
        if !self.block.as_ref().is_some_and(has_byte) {
            let recording = self.recording;
            let lane = recording.lane(number);
            let Some(place) = lane.and_then(|lane| lane.contents_page(offset)) else {
                return Ok(None);
            };
            if self.page.as_ref().is_none_or(|page| page.0 != *place) {
                self.page = Some((*place, load(recording.bytes(), place)?));
            }
            let (_, page) = self.page.as_ref().expect("a page was loaded");
            let block = (offset - place.base) / BLOCK as u64;
            // Streams have numbers from 1 on.
            let Ok(stream) = u16::try_from(block + 1) else {
                return Ok(None);
            };
            let start = place.base + block * BLOCK as u64;
            self.block = Some((number, start, page.stream(stream)?));
        }
        let (_, start, bytes) = self.block.as_ref().expect("a block was loaded");
        Ok(bytes
            .get((offset - start) as usize..)
            .filter(|rest| !rest.is_empty()))
    }
}

/// Reads all contents of a lane, and checks that they have no holes. `visit` gets
/// each block with its offset.
pub(crate) fn walk(
    recording: &Recording<'_>,
    lane: &Lane,
    mut visit: impl FnMut(u64, &[u8]),
) -> Result<()> {
    let mut end = 0;
    for place in lane.contents_pages() {
        if place.base != end {
            return Err(FormatError::Invalid("contents of memory out of order"));
        }
        let page = load(recording.bytes(), place)?;
        let mut is_last = false;
        for stream in 1..=page.header.streams {
            let stream = u16::try_from(stream);
            let stream = stream.map_err(|_| FormatError::Invalid("contents of memory"))?;
            let block = page.stream(stream)?;
            if is_last || block.is_empty() || block.len() > BLOCK {
                return Err(FormatError::Invalid("contents of memory"));
            }
            visit(end, &block);
            is_last = block.len() < BLOCK;
            end += block.len() as u64;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::Architecture;
    use crate::file::{Capabilities, Config, EndReason, LaneWriter, Profile, Writer};
    use crate::page::Compression;
    use crate::testing::Random;

    /// A recording whose lane has contents in pages of these lengths.
    fn record(lengths: &[usize]) -> (Vec<u8>, Vec<u8>) {
        let architecture = Architecture::x86_64();
        let config = Config {
            architecture: architecture.clone(),
            profile: Profile::Full,
            capabilities: Capabilities::default(),
            chunk_instructions: 1,
            properties: Vec::new(),
        };
        let compression = Compression::Fast;
        let mut writer = Writer::new(Vec::new(), &config, compression).unwrap();
        let (lane, pages) = LaneWriter::new(3, "", &architecture, compression).unwrap();
        writer.append(&pages).unwrap();
        let (mut random, mut all) = (Random(5), Vec::new());
        for length in lengths {
            // Some of it can be compressed, and some cannot.
            let bytes = (0..*length).map(|at| match at / 40_000 % 2 {
                0 => random.next() as u8,
                _ => 7,
            });
            let bytes: Vec<u8> = bytes.collect();
            let page = lane.contents(all.len() as u64, &bytes).unwrap();
            writer.append(&[page]).unwrap();
            all.extend(bytes);
        }
        let pages = lane.finish(EndReason::Completed, None, "").unwrap();
        writer.append(&pages).unwrap();
        (writer.finish().unwrap().0, all)
    }

    #[test]
    fn contents_are_read_at_any_place() {
        let (file, all) = record(&[PAGE, BLOCK + 9, 100, 3 * BLOCK]);
        let recording = Recording::open(&file).unwrap();
        recording.verify(|_| true).unwrap();
        let mut contents = Contents::new(&recording);
        let mut random = Random(9);
        for _ in 0..300 {
            let start = random.below(all.len());
            let length = match random.below(3) {
                0 => 1,
                1 => 4096,
                _ => 200_000,
            };
            let length = length.min(all.len() - start);
            let mut bytes = vec![0; length];
            assert_eq!(contents.read(3, start as u64, &mut bytes), Ok(true));
            assert!(bytes == all[start..start + length], "{start} {length}");
        }
        let mut read = |lane, offset, length| {
            let mut bytes = vec![0; length];
            contents.read(lane, offset, &mut bytes).unwrap()
        };
        let end = all.len() as u64;
        assert!(read(3, end, 0) && read(3, end - 1, 1));
        assert!(!read(3, end - 1, 2) && !read(3, end, 1) && !read(3, u64::MAX, 1));
        assert!(!read(4, 0, 1));
    }

    #[test]
    fn holes_are_errors() {
        let (file, _) = record(&[100, 100]);
        let recording = Recording::open(&file).unwrap();
        assert!(recording.verify(|_| true).is_ok());
        // Without its directory, the file ends with the last page of the lane,
        // before which another page is put.
        let last = recording.directory.pages.last().unwrap();
        let (last, end) = (last.offset as usize, (last.offset + last.length) as usize);
        let architecture = Architecture::x86_64();
        let (lane, _) = LaneWriter::new(3, "", &architecture, Compression::Fast).unwrap();
        let with_page = |offset| {
            let page = lane.contents(offset, &[1; 100]).unwrap();
            [&file[..last], &page, &file[last..end]].concat()
        };
        let check = |file: &[u8]| Recording::open(file)?.verify(|_| true);
        assert!(check(&with_page(200)).is_ok());
        for offset in [0, 100, 150, 201] {
            let expected = FormatError::Invalid("contents of memory out of order");
            assert_eq!(check(&with_page(offset)), Err(expected), "{offset}");
        }
    }
}
