//! Portable Executable.

use super::{File, Format, Image, Segment, number};

const EXECUTABLE: u64 = 0x2000_0000;
/// Index of the debug directory, and the type of the entry that names the file
/// with the debug information.
const DEBUG: usize = 6;
const CODE_VIEW: u64 = 2;

pub fn parse(file: &File<'_>) -> Option<Image> {
    let start = number(&file.bytes(0, 64)?, 60, 4)?;
    let header = file.bytes(start, 24)?;
    if !header.starts_with(b"PE\0\0") {
        return None;
    }
    let sections = number(&header, 6, 2)? as usize;
    let time = number(&header, 8, 4)?;
    let length = number(&header, 20, 2)? as usize;
    let optional = file.bytes(start + 24, length)?;
    let (preferred, directories) = match number(&optional, 0, 2)? {
        0x10b => (number(&optional, 28, 4)?, 92),
        0x20b => (number(&optional, 24, 8)?, 108),
        _ => return None,
    };
    let size = number(&optional, 56, 4)?;
    let table = file.bytes(start + 24 + length as u64, sections * 40)?;
    let segment = |entry: &[u8]| {
        let field = |at| number(entry, at, 4);
        Some(Segment {
            offset: field(20)?,
            length: field(16)?,
            place: field(12)?,
            is_code: field(36)? & EXECUTABLE != 0,
        })
    };
    let segments = table.chunks_exact(40).filter_map(segment);
    let segments: Vec<Segment> = segments.collect();
    let has_debug = number(&optional, directories, 4)? as usize > DEBUG;
    let entry = directories + 4 + 8 * DEBUG;
    let identity = has_debug
        .then(|| {
            let place = number(&optional, entry, 4)?;
            let length = number(&optional, entry + 4, 4)? as usize;
            code_view(file, &segments, place, length)
        })
        .flatten();
    let identity = identity.unwrap_or_else(|| {
        let numbers = [time as u32, size as u32];
        numbers.into_iter().flat_map(u32::to_le_bytes).collect()
    });
    Some(Image {
        format: Format::Pe,
        identity,
        digest: None,
        preferred,
        size,
        segments,
    })
}

/// GUID and age of the debug information.
fn code_view(file: &File<'_>, segments: &[Segment], place: u64, length: usize) -> Option<Vec<u8>> {
    let holds = |segment: &&Segment| {
        (segment.place..segment.place.saturating_add(segment.length)).contains(&place)
    };
    let segment = segments.iter().find(holds)?;
    let directory = file.bytes(segment.offset + (place - segment.place), length)?;
    directory.chunks_exact(28).find_map(|entry| {
        if number(entry, 12, 4)? != CODE_VIEW {
            return None;
        }
        let content = file.bytes(number(entry, 24, 4)?, 24)?;
        let identity = content.strip_prefix(b"RSDS")?;
        Some(identity.to_vec())
    })
}
