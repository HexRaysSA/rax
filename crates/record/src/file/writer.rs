//! Writing recordings.

use super::config::Config;
use super::contents;
use super::directory::{Directory, DirectoryBuilder};
use super::index::IndexBuilder;
use super::lane::{EndReason, LaneEnd, LaneStart, Origin};
use crate::arch::Architecture;
use crate::chunk::{Capture, Encoder, Summary};
use crate::page::{Compression, FileHeader, MAJOR, MINOR, PageHeader};
use crate::wire::Result;
use std::io::Write;

/// The start of a recording: the file header and the configuration.
pub fn preamble(config: &Config, compression: Compression) -> Result<Vec<u8>> {
    let header = FileHeader {
        major: MAJOR,
        minor: MINOR,
        mandatory: 0,
        optional: 0,
    };
    let mut bytes = header.encode().to_vec();
    bytes.extend(config.encode().seal(compression)?);
    Ok(bytes)
}

/// Writes a recording from one process.
///
/// Processes that share a file append their pages themselves. The last one
/// finishes the file with [`Directory::scan`] and [`Directory::encode`].
pub struct Writer<W: Write> {
    out: W,
    directory: DirectoryBuilder,
}

impl<W: Write> Writer<W> {
    pub fn new(mut out: W, config: &Config, compression: Compression) -> Result<Self> {
        let bytes = preamble(config, compression)?;
        out.write_all(&bytes)?;
        let mut directory = DirectoryBuilder::default();
        directory.add(&PageHeader::decode(&bytes[crate::page::FILE_HEADER..])?)?;
        Ok(Self { out, directory })
    }

    /// Appends pages that a [`LaneWriter`] has made.
    pub fn append(&mut self, pages: &[Vec<u8>]) -> Result<()> {
        for page in pages {
            self.out.write_all(page)?;
            self.directory.add(&PageHeader::decode(page)?)?;
        }
        Ok(())
    }

    /// Bytes written so far.
    pub fn length(&self) -> u64 {
        self.directory.end()
    }

    /// Writes the directory. A recording without it is still readable, but
    /// counts as interrupted unless every lane has ended.
    pub fn finish(mut self) -> Result<(W, Directory)> {
        let directory = self.directory.finish();
        self.out.write_all(&directory.encode()?)?;
        self.out.flush()?;
        Ok((self.out, directory))
    }
}

/// What the last pages of a lane tell about its chunks.
#[derive(Clone, Default)]
struct Progress {
    index: IndexBuilder,
    chunks: u64,
    instructions: u64,
    forms: u64,
}

impl Progress {
    /// Counts the chunk that `encoder` has just encoded.
    fn add(&mut self, encoder: &Encoder, summary: &Summary) {
        self.index.add(summary);
        self.chunks += 1;
        self.instructions = encoder.instructions();
        self.forms = encoder.forms() as u64;
    }

    /// The pages that end the lane.
    fn finish(
        mut self,
        (lane, compression): (u32, Compression),
        reason: EndReason,
        omitted: Option<u64>,
        detail: &str,
    ) -> Result<Vec<Vec<u8>>> {
        let mut pages = Vec::new();
        if !self.index.is_empty() {
            pages.push(self.index.finish().encode(lane).seal(compression)?);
        }
        let end = LaneEnd {
            reason,
            instructions: self.instructions,
            forms: self.forms,
            chunks: self.chunks,
            omitted,
            detail: detail.into(),
        };
        pages.push(end.encode(lane).seal(compression)?);
        Ok(pages)
    }
}

/// Turns the captures of one lane into pages.
#[derive(Clone)]
pub struct LaneWriter {
    lane: u32,
    compression: Compression,
    encoder: Encoder,
    progress: Progress,
}

impl LaneWriter {
    /// Starts a lane. The pages have to be written before those of its
    /// chunks.
    pub fn new(
        lane: u32,
        name: &str,
        architecture: &Architecture,
        compression: Compression,
    ) -> Result<(Self, Vec<Vec<u8>>)> {
        let start = LaneStart {
            origin: None,
            name: name.into(),
        };
        let writer = Self {
            lane,
            compression,
            encoder: Encoder::new(lane, architecture),
            progress: Progress::default(),
        };
        Ok((writer, vec![start.encode(lane).seal(compression)?]))
    }

    /// Continues as another lane, for a process that was copied from the one
    /// that wrote this lane. Everything that was captured before must have
    /// been written.
    pub fn separate(self, lane: u32, name: &str) -> Result<(Self, Vec<Vec<u8>>)> {
        let forms = self.encoder.forms() as u64;
        let start = LaneStart {
            origin: Some(Origin {
                lane: self.lane,
                instruction: self.encoder.instructions(),
                forms,
            }),
            name: name.into(),
        };
        let writer = Self {
            lane,
            compression: self.compression,
            encoder: self.encoder.separate(lane),
            progress: Progress {
                forms,
                ..Progress::default()
            },
        };
        let page = start.encode(lane).seal(self.compression)?;
        Ok((writer, vec![page]))
    }

    /// Instructions written so far.
    pub fn instructions(&self) -> u64 {
        self.progress.instructions
    }

    /// Identifier of the lane.
    pub fn lane(&self) -> u32 {
        self.lane
    }

    /// The page with contents of memory that come after the first `offset` bytes
    /// of those that the lane already has. It has to be written before the chunks
    /// that name them.
    pub fn contents(&self, offset: u64, bytes: &[u8]) -> Result<Vec<u8>> {
        contents::encode(self.lane, offset, bytes).seal(self.compression)
    }

    /// Encodes a chunk. `epoch` orders the chunks of different lanes.
    pub fn write(&mut self, capture: Capture, epoch: u64) -> Result<Vec<Vec<u8>>> {
        let (mut pages, summary) = self.encode(capture, epoch)?;
        self.progress.add(&self.encoder, &summary);
        pages.extend(self.full_index()?);
        Ok(pages)
    }

    /// Encodes a chunk that may have no room. `append` gets the pages of the
    /// chunk and the number of bytes that the lane then needs for its last
    /// pages. If it returns `false`, the lane goes on without the chunk, and
    /// only [`Self::finish`] is allowed after that.
    pub fn offer(
        &mut self,
        capture: Capture,
        epoch: u64,
        append: impl FnOnce(&[Vec<u8>], Closing) -> Result<bool>,
    ) -> Result<bool> {
        let (mut pages, summary) = self.encode(capture, epoch)?;
        let before = self.progress.clone();
        self.progress.add(&self.encoder, &summary);
        pages.extend(self.full_index()?);
        let is_accepted = append(&pages, self.closing()?)?;
        if !is_accepted {
            self.progress = before;
        }
        Ok(is_accepted)
    }

    fn encode(&mut self, capture: Capture, epoch: u64) -> Result<(Vec<Vec<u8>>, Summary)> {
        let encoded = self.encoder.encode(capture, epoch)?;
        let mut pages = Vec::new();
        if let Some(code) = encoded.code {
            pages.push(code.seal(self.compression)?);
        }
        pages.push(encoded.chunk.seal(self.compression)?);
        Ok((pages, encoded.summary))
    }

    fn full_index(&mut self) -> Result<Option<Vec<u8>>> {
        let index = &mut self.progress.index;
        if !index.is_full() {
            return Ok(None);
        }
        let page = index.finish().encode(self.lane).seal(self.compression)?;
        Ok(Some(page))
    }

    /// What [`Self::finish`] needs at most if it gets no details.
    pub fn closing(&self) -> Result<Closing> {
        let settings = (self.lane, self.compression);
        // The reason has one byte, and this number is the longest one.
        let omitted = Some(u64::MAX);
        let progress = self.progress.clone();
        let pages = progress.finish(settings, EndReason::Completed, omitted, "")?;
        Ok(Closing {
            pages: pages.len() as u64,
            bytes: pages.iter().map(|page| page.len() as u64).sum(),
        })
    }

    /// Ends the lane. `omitted` counts instructions that ran without being
    /// recorded.
    pub fn finish(
        self,
        reason: EndReason,
        omitted: Option<u64>,
        detail: &str,
    ) -> Result<Vec<Vec<u8>>> {
        let settings = (self.lane, self.compression);
        self.progress.finish(settings, reason, omitted, detail)
    }
}

/// The size of the pages that end a lane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Closing {
    pub pages: u64,
    pub bytes: u64,
}
