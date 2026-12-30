//! The part of a lane that is in the file.

use super::Session;
use super::file::Reserve;
use crate::chunk::Capture;
use crate::file::{EndReason, LaneWriter};
use crate::wire::Result;
use std::sync::atomic::Ordering;

/// Writes the lane of a host thread, as long as the file has room for it.
///
/// A lane whose next chunk has no room ends before that chunk. Everything
/// after it is left out as well, so the lane has no holes.
pub(super) struct Track {
    writer: LaneWriter,
    reserve: Reserve,
    /// Whether the file has the first page of the lane.
    is_open: bool,
    is_full: bool,
    /// Retired instructions that had no room.
    refused: u64,
}

impl Track {
    /// Starts a lane.
    pub fn new(session: &Session, name: &str) -> Result<Self> {
        let (number, compression) = (next_lane(session), session.settings.compression);
        let (writer, pages) = LaneWriter::new(number, name, &session.architecture, compression)?;
        Self::open(session, writer, &pages)
    }

    /// Starts the lane of a process that was forked from the one of this lane.
    pub fn separate(self, session: &Session, name: &str) -> Result<Self> {
        if self.is_full {
            // The file lacks instructions that the new lane would refer to.
            return Ok(Self {
                reserve: Reserve::default(),
                is_open: false,
                refused: 0,
                ..self
            });
        }
        let (writer, pages) = self.writer.separate(next_lane(session), name)?;
        Self::open(session, writer, &pages)
    }

    fn open(session: &Session, writer: LaneWriter, pages: &[Vec<u8>]) -> Result<Self> {
        let (control, mut reserve) = (&session.control, Reserve::default());
        let closing = writer.closing()?;
        let is_open = session
            .output
            .offer(control, pages, &mut reserve, closing)?;
        if !is_open {
            control.overrun();
        }
        Ok(Self {
            writer,
            reserve,
            is_open,
            is_full: !is_open,
            refused: 0,
        })
    }

    /// Writes a chunk, or ends the recording if there is no room for it.
    pub fn write(&mut self, session: &Session, capture: Capture, epoch: u64) -> Result<()> {
        let encoding = &session.control.encoding;
        encoding.measure(|| self.write_now(session, capture, epoch))
    }

    fn write_now(&mut self, session: &Session, capture: Capture, epoch: u64) -> Result<()> {
        let (control, output) = (&session.control, &session.output);
        if !output.has_limit() {
            let pages = self.writer.write(capture, epoch)?;
            return output.append(control, &pages, Reserve::default());
        }
        let retired = capture.retired() as u64;
        let reserve = &mut self.reserve;
        let has_room = !self.is_full
            && self.writer.offer(capture, epoch, |pages, closing| {
                output.offer(control, pages, reserve, closing)
            })?;
        if !has_room {
            self.is_full = true;
            self.refused += retired;
            control.overrun();
        }
        Ok(())
    }

    /// Writes contents of memory, which begin at `offset` among those of the lane.
    /// If there is no room for them, the chunks that would name them have none
    /// either.
    pub fn write_contents(&mut self, session: &Session, offset: u64, bytes: &[u8]) -> Result<()> {
        if self.is_full {
            return Ok(());
        }
        let encoding = &session.control.encoding;
        encoding.measure(|| self.write_contents_now(session, offset, bytes))
    }

    fn write_contents_now(&mut self, session: &Session, offset: u64, bytes: &[u8]) -> Result<()> {
        let (control, output) = (&session.control, &session.output);
        let pages = [self.writer.contents(offset, bytes)?];
        if !output.has_limit() {
            return output.append(control, &pages, Reserve::default());
        }
        let closing = self.writer.closing()?;
        if !output.offer(control, &pages, &mut self.reserve, closing)? {
            self.is_full = true;
            control.overrun();
        }
        Ok(())
    }

    /// The number of the lane.
    pub fn lane(&self) -> u32 {
        self.writer.lane()
    }

    /// Instructions that the lane lacks because the file is full.
    pub fn refused(&self) -> u64 {
        self.refused
    }

    /// Ends the lane. `detail` explains the reason to people, and `omitted`
    /// counts instructions that were not selected. Returns the number of
    /// recorded instructions.
    pub fn finish(
        self,
        session: &Session,
        (reason, detail): (EndReason, &str),
        omitted: u64,
    ) -> Result<u64> {
        if !self.is_open {
            return Ok(0);
        }
        let (reason, detail) = match self.is_full {
            true => (EndReason::SizeLimit, ""),
            false => (reason, detail),
        };
        let instructions = self.writer.instructions();
        let omitted = Some(omitted + self.refused);
        let pages = self.writer.finish(reason, omitted, detail)?;
        session
            .output
            .append(&session.control, &pages, self.reserve)?;
        Ok(instructions)
    }
}

fn next_lane(session: &Session) -> u32 {
    session.control.lanes.fetch_add(1, Ordering::AcqRel)
}
