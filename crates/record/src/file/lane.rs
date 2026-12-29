//! Lanes: sequences of instructions with an exact order.

use crate::page::{Page, PageBuilder, PageKind};
use crate::wire::{Cursor, FormatError, Result, put_varint};
use std::fmt;

mod stream {
    pub const FIELDS: u16 = 1;
    /// Name of a lane, or details about its end.
    pub const TEXT: u16 = 2;
}

/// Where a lane separated from another one, as after a process fork.
///
/// The lane continues with the contexts, registers and first `forms` forms of
/// its origin. It counts its own instructions from zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Origin {
    pub lane: u32,
    /// Instructions of the origin that precede the separation.
    pub instruction: u64,
    pub forms: u64,
}

/// The first page of a lane.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LaneStart {
    pub origin: Option<Origin>,
    pub name: String,
}

impl LaneStart {
    pub fn encode(&self, lane: u32) -> PageBuilder {
        let mut page = PageBuilder::new(PageKind::Lane, lane, 0);
        let mut fields = Vec::new();
        if let Some(origin) = &self.origin {
            put_varint(&mut fields, origin.lane.into());
            put_varint(&mut fields, origin.instruction);
            put_varint(&mut fields, origin.forms);
        }
        page.stream(stream::FIELDS, fields);
        page.stream(stream::TEXT, self.name.clone().into_bytes());
        page
    }

    pub fn decode(page: &Page<'_>) -> Result<Self> {
        let fields = page.stream(stream::FIELDS)?;
        let mut fields = Cursor::new(&fields);
        let origin = match fields.is_empty() {
            true => None,
            false => Some(Origin {
                lane: fields.below(1 << 32, "lane")? as u32,
                instruction: fields.varint()?,
                forms: fields.varint()?,
            }),
        };
        fields.finish()?;
        Ok(Self {
            origin,
            name: text(page)?,
        })
    }
}

/// Why a lane ended. A lane without its last page was interrupted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum EndReason {
    /// The recorder was asked to finish.
    Completed = 1,
    EndAddress = 2,
    InstructionLimit = 3,
    SizeLimit = 4,
    WindowLimit = 5,
    Cancelled = 6,
    /// The guest or the recorded process ended.
    GuestExit = 7,
    /// The recorder failed. Everything before the end is valid.
    Failed = 8,
    /// The start condition was never met.
    NeverTriggered = 9,
    /// Execution continued in a way that cannot be recorded.
    Unsupported = 10,
    /// The recording was made from a trace that does not tell why it ends, so
    /// that a part may be missing.
    Unknown = 11,
}

impl EndReason {
    pub const ALL: [Self; 11] = [
        Self::Completed,
        Self::EndAddress,
        Self::InstructionLimit,
        Self::SizeLimit,
        Self::WindowLimit,
        Self::Cancelled,
        Self::GuestExit,
        Self::Failed,
        Self::NeverTriggered,
        Self::Unsupported,
        Self::Unknown,
    ];

    /// Whether the lane has all instructions that were asked for.
    pub fn is_complete(self) -> bool {
        !matches!(self, Self::Failed | Self::Unsupported | Self::Unknown)
    }
}

impl fmt::Display for EndReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Completed => "the recording is complete",
            Self::EndAddress => "the end address was reached",
            Self::InstructionLimit => "the instruction limit was reached",
            Self::SizeLimit => "the size limit was reached",
            Self::WindowLimit => "the window limit was reached",
            Self::Cancelled => "the recording was cancelled",
            Self::GuestExit => "the guest ended",
            Self::Failed => "the recorder failed",
            Self::NeverTriggered => "the start was never reached",
            Self::Unsupported => "execution continued in a way that cannot be recorded",
            Self::Unknown => "it is not known whether a part is missing",
        })
    }
}

/// The last page of a lane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneEnd {
    pub reason: EndReason,
    pub instructions: u64,
    /// Forms of the lane, including those of its origin.
    pub forms: u64,
    pub chunks: u64,
    /// Instructions that ran but were not recorded, where that is known.
    pub omitted: Option<u64>,
    /// Details for people, such as an exit status or an error.
    pub detail: String,
}

impl LaneEnd {
    pub fn encode(&self, lane: u32) -> PageBuilder {
        let mut page = PageBuilder::new(PageKind::LaneEnd, lane, self.instructions);
        let mut fields = vec![self.reason as u8];
        put_varint(&mut fields, self.forms);
        put_varint(&mut fields, self.chunks);
        if let Some(omitted) = self.omitted {
            put_varint(&mut fields, omitted);
        }
        page.stream(stream::FIELDS, fields);
        page.stream(stream::TEXT, self.detail.clone().into_bytes());
        page
    }

    pub fn decode(page: &Page<'_>) -> Result<Self> {
        let fields = page.stream(stream::FIELDS)?;
        let mut fields = Cursor::new(&fields);
        let code = fields.u8()?;
        let reason = EndReason::ALL
            .into_iter()
            .find(|known| *known as u8 == code);
        let end = Self {
            reason: reason.ok_or(FormatError::Invalid("reason for the end of a lane"))?,
            instructions: page.header.base,
            forms: fields.varint()?,
            chunks: fields.varint()?,
            omitted: match fields.is_empty() {
                true => None,
                false => Some(fields.varint()?),
            },
            detail: text(page)?,
        };
        fields.finish()?;
        Ok(end)
    }
}

fn text(page: &Page<'_>) -> Result<String> {
    let bytes = page.stream(stream::TEXT)?.into_owned();
    String::from_utf8(bytes).map_err(|_| FormatError::Invalid("text that is not UTF-8"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::Compression;

    #[test]
    fn lanes_round_trip() {
        let origin = Origin {
            lane: 3,
            instruction: u64::MAX,
            forms: 9,
        };
        for origin in [None, Some(origin)] {
            let start = LaneStart {
                origin,
                name: "worker".into(),
            };
            let page = start.encode(4).seal(Compression::None).unwrap();
            let page = Page::parse(&page).unwrap();
            assert_eq!(page.header.lane, 4);
            assert_eq!(LaneStart::decode(&page), Ok(start));
        }
        for (reason, omitted) in EndReason::ALL
            .into_iter()
            .zip([None, Some(0), Some(7)].into_iter().cycle())
        {
            let end = LaneEnd {
                reason,
                instructions: 1 << 40,
                forms: 3,
                chunks: 2,
                omitted,
                detail: String::new(),
            };
            let page = end.encode(1).seal(Compression::None).unwrap();
            assert_eq!(LaneEnd::decode(&Page::parse(&page).unwrap()), Ok(end));
        }
    }

    #[test]
    fn some_reasons_leave_a_lane_incomplete() {
        let incomplete = EndReason::ALL
            .into_iter()
            .filter(|reason| !reason.is_complete());
        let expected = [
            EndReason::Failed,
            EndReason::Unsupported,
            EndReason::Unknown,
        ];
        assert_eq!(incomplete.collect::<Vec<_>>(), expected);
    }
}
