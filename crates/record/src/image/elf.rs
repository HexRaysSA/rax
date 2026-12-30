//! Executable and Linkable Format.

use super::{File, Format, Image, Segment, arrange, number};

const LOAD: u64 = 1;
const NOTE: u64 = 4;
const EXECUTABLE: u64 = 1;
/// Type of the note with the build ID.
const BUILD_ID: u64 = 3;

/// Reads a little-endian program or library.
pub fn parse(file: &File<'_>) -> Option<Image> {
    let header = file.bytes(0, 64).or_else(|| file.bytes(0, 52))?;
    let is_wide = match header[4..6] {
        [1, 1] => false,
        [2, 1] if header.len() == 64 => true,
        _ => return None,
    };
    let field = |narrow: (usize, usize), wide: (usize, usize)| {
        let (at, width) = if is_wide { wide } else { narrow };
        number(&header, at, width)
    };
    if !matches!(number(&header, 16, 2)?, 2 | 3) {
        return None;
    }
    let table = field((28, 4), (32, 8))?;
    let size = field((42, 2), (54, 2))? as usize;
    let count = field((44, 2), (56, 2))? as usize;
    if size < if is_wide { 56 } else { 32 } {
        return None;
    }
    let table = file.bytes(table, size.checked_mul(count)?)?;
    let mut parts = Vec::new();
    let mut identity = Vec::new();
    for entry in table.chunks_exact(size) {
        let field = |narrow: usize, wide: usize| match is_wide {
            true => number(entry, wide, 8),
            false => number(entry, narrow, 4),
        };
        let (offset, length) = (field(4, 8)?, field(16, 32)?);
        match number(entry, 0, 4)? {
            LOAD => {
                let flags = number(entry, if is_wide { 4 } else { 24 }, 4)?;
                let segment = Segment {
                    offset,
                    length,
                    place: field(8, 16)?,
                    is_code: flags & EXECUTABLE != 0,
                };
                parts.push((segment, field(20, 40)?));
            }
            NOTE if identity.is_empty() => {
                let align = if field(28, 48)? == 8 { 8 } else { 4 };
                let notes = file.bytes(offset, usize::try_from(length).ok()?);
                identity = notes
                    .and_then(|notes| build_id(&notes, align))
                    .unwrap_or_default();
            }
            _ => {}
        }
    }
    let (preferred, size, segments) = arrange(&parts)?;
    Some(Image {
        format: Format::Elf,
        identity,
        digest: None,
        preferred,
        size,
        segments,
    })
}

fn build_id(notes: &[u8], align: usize) -> Option<Vec<u8>> {
    let mut at = 0;
    loop {
        let size = |at| {
            let size = usize::try_from(number(notes, at, 4)?).ok()?;
            (size <= notes.len()).then_some(size)
        };
        let (name, length) = (size(at)?, size(at + 4)?);
        let start = at + 12;
        let content = (start + name).next_multiple_of(align);
        let end = content + length;
        let is_build_id = number(notes, at + 8, 4)? == BUILD_ID;
        if is_build_id && notes.get(start..start + name)? == b"GNU\0" {
            return Some(notes.get(content..end)?.to_vec());
        }
        at = end.next_multiple_of(align);
    }
}
