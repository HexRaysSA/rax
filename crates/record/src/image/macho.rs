//! Mach-O files, files with one for each architecture, and shared caches.

use super::{File, Format, Image, Segment, arrange, number};

const SEGMENT: u64 = 1;
const SEGMENT_64: u64 = 0x19;
const UUID: u64 = 0x1b;
const EXECUTABLE: u64 = 4;
/// Most architectures of a file. Java classes have the same magic number, and
/// their version is larger than this.
const MAX_SLICES: u32 = 30;

pub fn parse(file: &File<'_>) -> Vec<Image> {
    let Some(header) = file.bytes(0, 8) else {
        return Vec::new();
    };
    if header.starts_with(b"dyld_v") {
        return cache(file).into_iter().collect();
    }
    let big = |at: usize| u32::from_be_bytes([0, 1, 2, 3].map(|byte| header[at + byte]));
    let size = match big(0) {
        0xcafe_babe => 20,
        0xcafe_babf => 32,
        _ => return image(file, 0).into_iter().collect(),
    };
    let count = big(4);
    if count > MAX_SLICES {
        return Vec::new();
    }
    let table = file.bytes(8, size * count as usize).unwrap_or_default();
    let slices = table.chunks_exact(size).filter_map(|entry| {
        let width = if size == 32 { 8 } else { 4 };
        let offset = entry[8..8 + width].iter();
        image(
            file,
            offset.fold(0, |number, byte| number << 8 | u64::from(*byte)),
        )
    });
    slices.collect()
}

/// Reads the image whose header is at `start`.
fn image(file: &File<'_>, start: u64) -> Option<Image> {
    let header = file.bytes(start, 28)?;
    let (is_wide, length) = match number(&header, 0, 4)? {
        0xfeed_facf => (true, 32),
        0xfeed_face => (false, 28),
        _ => return None,
    };
    let count = number(&header, 16, 4)?;
    let commands = file.bytes(
        start.checked_add(length)?,
        number(&header, 20, 4)?.try_into().ok()?,
    )?;
    let mut parts = Vec::new();
    let mut identity = Vec::new();
    let mut at = 0usize;
    for _ in 0..count {
        let (kind, size) = (number(&commands, at, 4)?, number(&commands, at + 4, 4)?);
        let end = at.checked_add(size as usize)?;
        let command = commands.get(at..end)?;
        match kind {
            UUID => identity = command.get(8..24)?.to_vec(),
            SEGMENT | SEGMENT_64 if (kind == SEGMENT_64) == is_wide => {
                let width = if is_wide { 8 } else { 4 };
                let field = |index: usize| number(command, 24 + index * width, width);
                let protection = number(command, 24 + 4 * width + 4, 4)?;
                let (memory, offset, length) = (field(1)?, field(2)?, field(3)?);
                // The page at address zero is reserved, but not mapped.
                if length != 0 {
                    let segment = Segment {
                        offset: start.checked_add(offset)?,
                        length,
                        place: field(0)?,
                        is_code: protection & EXECUTABLE != 0,
                    };
                    parts.push((segment, memory));
                }
            }
            _ => {}
        }
        if size < 8 {
            return None;
        }
        at = end;
    }
    let (preferred, size, segments) = arrange(&parts)?;
    Some(Image {
        format: Format::MachO,
        identity,
        digest: None,
        preferred,
        size,
        segments,
    })
}

/// Reads a file of a shared cache. Its images keep their distances, so that the
/// cache is loaded like one of them.
fn cache(file: &File<'_>) -> Option<Image> {
    let header = file.bytes(0, 0x68)?;
    let (table, count) = (
        number(&header, 0x10, 4)?,
        number(&header, 0x14, 4)? as usize,
    );
    let table = file.bytes(table, count.checked_mul(32)?)?;
    let parts = table.chunks_exact(32).map(|entry| {
        let length = number(entry, 8, 8)?;
        let segment = Segment {
            offset: number(entry, 16, 8)?,
            length,
            place: number(entry, 0, 8)?,
            is_code: number(entry, 28, 4)? & EXECUTABLE != 0,
        };
        Some((segment, length))
    });
    let (preferred, size, segments) = arrange(&parts.collect::<Option<Vec<_>>>()?)?;
    Some(Image {
        format: Format::DyldCache,
        identity: header[0x58..0x68].to_vec(),
        digest: None,
        preferred,
        size,
        segments,
    })
}
