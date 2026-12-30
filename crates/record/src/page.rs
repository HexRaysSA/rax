//! Pages: the unit of appending, checking and skipping.
//!
//! A recording is a file header followed by pages. Every page has a fixed
//! header, a table of streams and the bytes of the streams. Each stream is
//! compressed on its own, so a query unpacks only the streams that it needs.

use crate::wire::{Cursor, FormatError, Result};
use rax_digest::Sha256;

/// First bytes of a recording. The line endings and the control character
/// expose transfers that convert text.
pub const MAGIC: [u8; 8] = *b"\x89RXT\r\n\x1a\n";
/// Version of the format. Version 0 is not final and has no compatibility.
pub const MAJOR: u16 = 0;
pub const MINOR: u16 = 1;
/// Byte order marker as a little-endian writer stores it.
const BYTE_ORDER: u32 = 0x0102_0304;
/// Bytes of the file header.
pub const FILE_HEADER: usize = 32;

/// First bytes of a page.
const PAGE_MAGIC: u32 = u32::from_le_bytes(*b"RXTP");
/// Bytes of a page header.
pub const PAGE_HEADER: usize = 64;
/// Bytes of the page header that the digest covers.
const DIGESTED_HEADER: usize = 32;
/// Bytes of one entry in the stream table.
pub(crate) const STREAM_ENTRY: usize = 12;
/// Largest unpacked stream that a reader accepts.
pub const MAX_STREAM: usize = 1 << 28;

/// A page whose kind a reader does not know can be skipped when this bit of
/// the flags is clear.
const FLAG_MANDATORY: u8 = 1;

/// The file header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileHeader {
    pub major: u16,
    pub minor: u16,
    /// Features without which the recording would be misread.
    pub mandatory: u64,
    /// Features that a reader can ignore.
    pub optional: u64,
}

impl FileHeader {
    pub fn encode(&self) -> [u8; FILE_HEADER] {
        let mut bytes = [0; FILE_HEADER];
        bytes[0..8].copy_from_slice(&MAGIC);
        bytes[8..10].copy_from_slice(&self.major.to_le_bytes());
        bytes[10..12].copy_from_slice(&self.minor.to_le_bytes());
        bytes[12..16].copy_from_slice(&BYTE_ORDER.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.mandatory.to_le_bytes());
        bytes[24..32].copy_from_slice(&self.optional.to_le_bytes());
        bytes
    }

    /// Reads the header and rejects versions and features that `known` lacks.
    pub fn decode(bytes: &[u8], known: u64) -> Result<Self> {
        let mut cursor = Cursor::new(bytes);
        if cursor.take(8)? != MAGIC {
            return Err(FormatError::Invalid("not a RAX recording"));
        }
        let major = cursor.u16()?;
        let minor = cursor.u16()?;
        if cursor.u32()? != BYTE_ORDER {
            return Err(FormatError::Invalid("unknown byte order"));
        }
        let header = Self {
            major,
            minor,
            mandatory: cursor.u64()?,
            optional: cursor.u64()?,
        };
        if major != MAJOR || (MAJOR == 0 && minor != MINOR) {
            return Err(FormatError::Unsupported(format!(
                "format version {major}.{minor}"
            )));
        }
        let missing = header.mandatory & !known;
        if missing != 0 {
            return Err(FormatError::Unsupported(format!(
                "mandatory features {missing:#x}"
            )));
        }
        Ok(header)
    }
}

/// What a page holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PageKind {
    /// Architecture, registers and the effective capture configuration.
    Config = 1,
    /// Start of a lane.
    Lane = 2,
    /// Forms of static instructions.
    Code = 3,
    /// Recorded execution.
    Chunk = 4,
    /// Where the forms and memory pages of a group of chunks occur.
    Index = 5,
    /// The end of a lane and why it ended.
    LaneEnd = 6,
    /// Every page of a finished recording.
    Directory = 7,
    /// Contents of memory that events name.
    Contents = 8,
}

impl PageKind {
    /// Whether a reader that does not know the kind would misread the rest.
    fn is_mandatory(self) -> bool {
        self != Self::Contents
    }

    pub fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            1 => Self::Config,
            2 => Self::Lane,
            3 => Self::Code,
            4 => Self::Chunk,
            5 => Self::Index,
            6 => Self::LaneEnd,
            7 => Self::Directory,
            8 => Self::Contents,
            _ => return None,
        })
    }
}

/// The header of a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageHeader {
    pub kind: u8,
    pub mandatory: bool,
    pub lane: u32,
    /// Number of streams.
    pub streams: u32,
    /// Bytes after this header.
    pub length: u64,
    /// First instruction of the lane in a chunk, or first form in a code page.
    pub base: u64,
    pub digest: [u8; 32],
}

impl PageHeader {
    fn encode(&self) -> [u8; PAGE_HEADER] {
        let mut bytes = [0; PAGE_HEADER];
        bytes[0..4].copy_from_slice(&PAGE_MAGIC.to_le_bytes());
        bytes[4] = self.kind;
        bytes[5] = u8::from(self.mandatory) * FLAG_MANDATORY;
        bytes[8..12].copy_from_slice(&self.lane.to_le_bytes());
        bytes[12..16].copy_from_slice(&self.streams.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.length.to_le_bytes());
        bytes[24..32].copy_from_slice(&self.base.to_le_bytes());
        bytes[32..64].copy_from_slice(&self.digest);
        bytes
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut cursor = Cursor::new(bytes);
        if cursor.u32()? != PAGE_MAGIC {
            return Err(FormatError::Invalid("page without its marker"));
        }
        let kind = cursor.u8()?;
        let flags = cursor.u8()?;
        if flags & !FLAG_MANDATORY != 0 || cursor.u16()? != 0 {
            return Err(FormatError::Invalid("reserved page bits are set"));
        }
        let header = Self {
            kind,
            mandatory: flags & FLAG_MANDATORY != 0,
            lane: cursor.u32()?,
            streams: cursor.u32()?,
            length: cursor.u64()?,
            base: cursor.u64()?,
            digest: cursor.take(32)?.try_into().expect("32 bytes were read"),
        };
        if header.length < u64::from(header.streams) * STREAM_ENTRY as u64 {
            return Err(FormatError::Invalid("page shorter than its stream table"));
        }
        Ok(header)
    }

    /// Bytes of the page including this header.
    pub fn total(&self) -> Option<u64> {
        self.length.checked_add(PAGE_HEADER as u64)
    }
}

/// How the bytes of a stream are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Packing {
    Stored = 0,
    Zstd = 1,
}

/// Effort spent on compression. Every level is read by the same decoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
pub enum Compression {
    /// Streams are stored as they are, for tests and inspection.
    #[cfg_attr(feature = "cli", value(skip))]
    None,
    Fast,
    #[default]
    Balanced,
    /// The smallest files.
    Archive,
}

impl Compression {
    fn level(self) -> Option<i32> {
        match self {
            Self::None => None,
            Self::Fast => Some(1),
            Self::Balanced => Some(6),
            Self::Archive => Some(19),
        }
    }
}

/// Collects the streams of one page.
#[derive(Debug)]
pub struct PageBuilder {
    kind: PageKind,
    lane: u32,
    base: u64,
    streams: Vec<(u16, Vec<u8>)>,
}

impl PageBuilder {
    pub fn new(kind: PageKind, lane: u32, base: u64) -> Self {
        Self {
            kind,
            lane,
            base,
            streams: Vec::new(),
        }
    }

    /// Adds a stream. Empty streams are left out; a reader sees them as empty.
    pub fn stream(&mut self, id: u16, bytes: Vec<u8>) {
        debug_assert!(self.streams.iter().all(|stream| stream.0 != id));
        if !bytes.is_empty() {
            self.streams.push((id, bytes));
        }
    }

    /// Unpacked bytes collected so far.
    pub fn unpacked(&self) -> usize {
        self.streams.iter().map(|stream| stream.1.len()).sum()
    }

    /// Compresses the streams and returns the complete page.
    pub fn seal(self, compression: Compression) -> Result<Vec<u8>> {
        let mut table = Vec::with_capacity(self.streams.len() * STREAM_ENTRY);
        let mut body = Vec::new();
        for (id, bytes) in &self.streams {
            if bytes.len() > MAX_STREAM {
                return Err(FormatError::Invalid("stream exceeds the size limit"));
            }
            let packed = match compression.level() {
                Some(level) => Some(zstd::bulk::compress(bytes, level)?),
                None => None,
            };
            let (packing, stored) = match &packed {
                Some(packed) if packed.len() < bytes.len() => (Packing::Zstd, packed),
                _ => (Packing::Stored, bytes),
            };
            table.extend_from_slice(&id.to_le_bytes());
            table.push(packing as u8);
            table.push(0);
            table.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            table.extend_from_slice(&(stored.len() as u32).to_le_bytes());
            body.extend_from_slice(stored);
        }
        let mut header = PageHeader {
            kind: self.kind as u8,
            mandatory: self.kind.is_mandatory(),
            lane: self.lane,
            streams: self.streams.len() as u32,
            length: (table.len() + body.len()) as u64,
            base: self.base,
            digest: [0; 32],
        };
        header.digest = digest(&header.encode(), &[&table, &body]);
        let mut page = Vec::with_capacity(PAGE_HEADER + table.len() + body.len());
        page.extend_from_slice(&header.encode());
        page.extend_from_slice(&table);
        page.extend_from_slice(&body);
        Ok(page)
    }
}

fn digest(header: &[u8], payload: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(&header[..DIGESTED_HEADER]);
    for part in payload {
        hasher.update(part);
    }
    hasher.finalize()
}

#[derive(Clone, Copy, Debug)]
struct Stream<'a> {
    id: u16,
    packing: Packing,
    unpacked: usize,
    bytes: &'a [u8],
}

/// A page of a recording. Its streams are unpacked on request.
#[derive(Clone, Debug)]
pub struct Page<'a> {
    pub header: PageHeader,
    streams: Vec<Stream<'a>>,
}

impl<'a> Page<'a> {
    /// Reads the page at the start of `bytes` without checking its digest.
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let header = PageHeader::decode(bytes)?;
        let length = usize::try_from(header.length).map_err(|_| FormatError::Truncated)?;
        let payload = Cursor::new(&bytes[PAGE_HEADER..]).take(length)?;
        let (table, body) = payload.split_at(header.streams as usize * STREAM_ENTRY);
        let mut table = Cursor::new(table);
        let mut body = Cursor::new(body);
        let mut streams: Vec<Stream<'a>> = Vec::with_capacity(header.streams as usize);
        while !table.is_empty() {
            let id = table.u16()?;
            let packing = match table.u8()? {
                0 => Packing::Stored,
                1 => Packing::Zstd,
                _ => return Err(FormatError::Unsupported("stream packing".into())),
            };
            if table.u8()? != 0 {
                return Err(FormatError::Invalid("reserved stream bits are set"));
            }
            let unpacked = table.u32()? as usize;
            let bytes = body.take(table.u32()? as usize)?;
            if unpacked > MAX_STREAM || (packing == Packing::Stored && unpacked != bytes.len()) {
                return Err(FormatError::Invalid("stream length"));
            }
            if streams.iter().any(|stream| stream.id == id) {
                return Err(FormatError::Invalid("page with two streams of one kind"));
            }
            streams.push(Stream {
                id,
                packing,
                unpacked,
                bytes,
            });
        }
        body.finish()?;
        Ok(Self { header, streams })
    }

    /// Checks the digest of the page at the start of `bytes`.
    pub fn verify(bytes: &[u8]) -> Result<()> {
        let header = PageHeader::decode(bytes)?;
        let length = usize::try_from(header.length).map_err(|_| FormatError::Truncated)?;
        let payload = Cursor::new(&bytes[PAGE_HEADER..]).take(length)?;
        if digest(bytes, &[payload]) == header.digest {
            Ok(())
        } else {
            Err(FormatError::Digest { offset: 0 })
        }
    }

    /// The unpacked bytes of a stream; empty when the page has no such stream.
    pub fn stream(&self, id: u16) -> Result<std::borrow::Cow<'a, [u8]>> {
        let Some(stream) = self.streams.iter().find(|stream| stream.id == id) else {
            return Ok((&[][..]).into());
        };
        match stream.packing {
            Packing::Stored => Ok(stream.bytes.into()),
            Packing::Zstd => {
                let bytes = zstd::bulk::decompress(stream.bytes, stream.unpacked)
                    .map_err(|_| FormatError::Invalid("damaged compressed stream"))?;
                if bytes.len() != stream.unpacked {
                    return Err(FormatError::Invalid("stream length"));
                }
                Ok(bytes.into())
            }
        }
    }

    /// Identifier, stored length and unpacked length of every stream.
    pub fn sizes(&self) -> impl Iterator<Item = (u16, usize, usize)> + '_ {
        self.streams
            .iter()
            .map(|stream| (stream.id, stream.bytes.len(), stream.unpacked))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(compression: Compression) -> Vec<u8> {
        let mut page = PageBuilder::new(PageKind::Chunk, 3, 77);
        page.stream(1, vec![5; 4000]);
        page.stream(2, Vec::new());
        page.stream(9, vec![1, 2, 3]);
        page.seal(compression).unwrap()
    }

    #[test]
    fn pages_round_trip_at_every_level() {
        for compression in [
            Compression::None,
            Compression::Fast,
            Compression::Balanced,
            Compression::Archive,
        ] {
            let bytes = sample(compression);
            Page::verify(&bytes).unwrap();
            let page = Page::parse(&bytes).unwrap();
            assert_eq!((page.header.lane, page.header.base), (3, 77));
            assert_eq!(page.stream(1).unwrap().as_ref(), &[5; 4000]);
            assert!(page.stream(2).unwrap().is_empty());
            assert_eq!(page.stream(9).unwrap().as_ref(), &[1, 2, 3]);
        }
        assert!(sample(Compression::Fast).len() < sample(Compression::None).len());
    }

    #[test]
    fn every_changed_byte_is_noticed() {
        let bytes = sample(Compression::Balanced);
        for index in 0..bytes.len() {
            let mut damaged = bytes.clone();
            damaged[index] ^= 0x10;
            assert!(Page::verify(&damaged).is_err(), "byte {index}");
        }
    }

    #[test]
    fn truncated_pages_are_errors() {
        let bytes = sample(Compression::Balanced);
        for length in 0..bytes.len() {
            assert!(Page::parse(&bytes[..length]).is_err(), "length {length}");
        }
    }

    #[test]
    fn file_headers_reject_unknown_versions_and_features() {
        let header = FileHeader {
            major: MAJOR,
            minor: MINOR,
            mandatory: 1,
            optional: 2,
        };
        let bytes = header.encode();
        assert_eq!(FileHeader::decode(&bytes, 1), Ok(header));
        assert!(matches!(
            FileHeader::decode(&bytes, 0),
            Err(FormatError::Unsupported(_))
        ));
        let newer = FileHeader { major: 9, ..header }.encode();
        assert!(matches!(
            FileHeader::decode(&newer, 1),
            Err(FormatError::Unsupported(_))
        ));
    }
}
