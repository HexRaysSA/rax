//! Writing recordings.

use super::config::Config;
use super::directory::{Directory, DirectoryBuilder};
use super::index::IndexBuilder;
use super::lane::{EndReason, LaneEnd, LaneStart, Origin};
use crate::arch::Architecture;
use crate::chunk::{Capture, Encoder};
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

/// Turns the captures of one lane into pages.
#[derive(Clone)]
pub struct LaneWriter {
    lane: u32,
    compression: Compression,
    encoder: Encoder,
    index: IndexBuilder,
    chunks: u64,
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
            index: IndexBuilder::new(0),
            chunks: 0,
        };
        Ok((writer, vec![start.encode(lane).seal(compression)?]))
    }

    /// Continues as another lane, for a process that was copied from the one
    /// that wrote this lane. Everything that was captured before must have
    /// been written.
    pub fn separate(self, lane: u32, name: &str) -> Result<(Self, Vec<Vec<u8>>)> {
        let start = LaneStart {
            origin: Some(Origin {
                lane: self.lane,
                instruction: self.encoder.instructions(),
                forms: self.encoder.forms() as u64,
            }),
            name: name.into(),
        };
        let writer = Self {
            lane,
            compression: self.compression,
            encoder: self.encoder.separate(lane),
            index: IndexBuilder::new(0),
            chunks: 0,
        };
        let page = start.encode(lane).seal(self.compression)?;
        Ok((writer, vec![page]))
    }

    /// Instructions written so far.
    pub fn instructions(&self) -> u64 {
        self.encoder.instructions()
    }

    /// Encodes a chunk. `epoch` orders the chunks of different lanes.
    pub fn write(&mut self, capture: Capture, epoch: u64) -> Result<Vec<Vec<u8>>> {
        let encoded = self.encoder.encode(capture, epoch)?;
        let mut pages = Vec::new();
        if let Some(code) = encoded.code {
            pages.push(code.seal(self.compression)?);
        }
        pages.push(encoded.chunk.seal(self.compression)?);
        self.index.add(&encoded.summary);
        self.chunks += 1;
        if self.index.is_full() {
            pages.push(
                self.index
                    .finish()
                    .encode(self.lane)
                    .seal(self.compression)?,
            );
        }
        Ok(pages)
    }

    /// Ends the lane. `omitted` counts instructions that ran without being
    /// recorded.
    pub fn finish(
        mut self,
        reason: EndReason,
        omitted: Option<u64>,
        detail: &str,
    ) -> Result<Vec<Vec<u8>>> {
        let mut pages = Vec::new();
        if !self.index.is_empty() {
            pages.push(
                self.index
                    .finish()
                    .encode(self.lane)
                    .seal(self.compression)?,
            );
        }
        let end = LaneEnd {
            reason,
            instructions: self.encoder.instructions(),
            forms: self.encoder.forms() as u64,
            chunks: self.chunks,
            omitted,
            detail: detail.into(),
        };
        pages.push(end.encode(self.lane).seal(self.compression)?);
        Ok(pages)
    }
}
