//! Identifies the files that hold loaded code.
//!
//! A recording names each image so that an analysis tool can tell whether it
//! has the same one. This only needs the headers. The files belong to the
//! guest, so nothing in them is trusted.

mod elf;
mod macho;
mod pe;
#[cfg(test)]
mod tests;

use rax_digest::Sha256;

/// Larger files have no digest, because it would delay the guest too much.
const MAX_DIGEST: u64 = 256 << 20;
/// Largest table of a header that is read.
const MAX_TABLE: usize = 16 << 20;
const PAGE: u64 = 4096;

/// How an image is stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Format {
    /// The module has no file, or one that is not known here.
    #[default]
    Unknown = 0,
    Elf = 1,
    MachO = 2,
    Pe = 3,
    /// A file with many linked images, which macOS and iOS share between
    /// processes.
    DyldCache = 4,
}

impl Format {
    pub fn of(number: u64) -> Self {
        match number {
            1 => Self::Elf,
            2 => Self::MachO,
            3 => Self::Pe,
            4 => Self::DyldCache,
            _ => Self::Unknown,
        }
    }
}

/// Bytes of the file that are loaded together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Segment {
    offset: u64,
    length: u64,
    /// Distance from the first byte of the image.
    place: u64,
    is_code: bool,
}

/// An image in a file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Image {
    pub format: Format,
    /// What the linker has put into the image so that it can be told from
    /// others: the build ID of an ELF file, the UUID of a Mach-O file or a
    /// shared cache, or for a PE file the GUID and age of its debug
    /// information. A PE file without them has its time stamp and the size of
    /// the image. Empty if there is none.
    pub identity: Vec<u8>,
    /// SHA-256 of the whole file, unless it is very large or a cache.
    pub digest: Option<[u8; 32]>,
    /// Address of the first byte for which the image was linked.
    pub preferred: u64,
    /// Bytes from the first one to the last one when the image is loaded.
    pub size: u64,
    pub(crate) segments: Vec<Segment>,
}

impl Image {
    /// The images in a file with `length` bytes. `read` fills a buffer from a
    /// position in the file and tells whether that was possible.
    pub fn find(length: u64, read: &dyn Fn(u64, &mut [u8]) -> bool) -> Vec<Self> {
        let file = File { length, read };
        let Some(magic) = file.bytes(0, 4) else {
            return Vec::new();
        };
        let mut images = match magic[..] {
            [0x7f, b'E', b'L', b'F'] => elf::parse(&file).into_iter().collect(),
            [b'M', b'Z', ..] => pe::parse(&file).into_iter().collect(),
            _ => macho::parse(&file),
        };
        // The files of a cache are large, and their UUID is sufficient.
        if images.iter().any(|image| image.format != Format::DyldCache) {
            let digest = file.digest();
            for image in &mut images {
                image.digest = digest;
            }
        }
        images
    }

    /// Where the image begins if executable memory at `address` holds the
    /// bytes of the file from `offset` on.
    pub fn base(&self, address: u64, offset: u64) -> Option<u64> {
        let holds = |segment: &&Segment| {
            let end = segment.offset.saturating_add(segment.length);
            segment.is_code && (segment.offset & !(PAGE - 1)..end).contains(&offset)
        };
        let segment = self.segments.iter().find(holds)?;
        let start = address.wrapping_add(segment.offset.wrapping_sub(offset));
        Some(start.wrapping_sub(segment.place))
    }
}

/// A file of the guest.
struct File<'a> {
    length: u64,
    read: &'a dyn Fn(u64, &mut [u8]) -> bool,
}

impl File<'_> {
    fn bytes(&self, offset: u64, length: usize) -> Option<Vec<u8>> {
        let end = offset.checked_add(length as u64)?;
        if length > MAX_TABLE || end > self.length {
            return None;
        }
        let mut bytes = vec![0; length];
        (self.read)(offset, &mut bytes).then_some(bytes)
    }

    fn digest(&self) -> Option<[u8; 32]> {
        if self.length > MAX_DIGEST {
            return None;
        }
        let mut hash = Sha256::new();
        let mut buffer = vec![0; 1 << 20];
        let mut offset = 0;
        while offset < self.length {
            let length = (self.length - offset).min(buffer.len() as u64);
            let part = &mut buffer[..length as usize];
            if !(self.read)(offset, part) {
                return None;
            }
            hash.update(part);
            offset += length;
        }
        Some(hash.finalize())
    }
}

/// Reads a little-endian number of `width` bytes.
fn number(bytes: &[u8], at: usize, width: usize) -> Option<u64> {
    let bytes = bytes.get(at..at.checked_add(width)?)?;
    let digits = bytes.iter().rev();
    Some(digits.fold(0, |number, byte| number << 8 | u64::from(*byte)))
}

/// Preferred address, size and segments of an image whose parts are given with
/// their linked addresses and sizes in memory.
fn arrange(parts: &[(Segment, u64)]) -> Option<(u64, u64, Vec<Segment>)> {
    let first = parts.iter().map(|part| part.0.place).min()? & !(PAGE - 1);
    let end = |part: &(Segment, u64)| part.0.place.saturating_add(part.1);
    let last = parts.iter().map(end).max()?;
    let segments = parts.iter().map(|(segment, _)| Segment {
        place: segment.place - first,
        ..*segment
    });
    let size = (last - first).checked_next_multiple_of(PAGE)?;
    Some((first, size, segments.collect()))
}
