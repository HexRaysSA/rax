//! Columns of 64-bit values that the rules could not compute.
//!
//! Three codecs remained after every candidate was removed in turn on real
//! recordings: plain bytes, a dictionary, and a differential context model.
//! Run lengths, strides, deltas and bit packing with exceptions gained nothing
//! once the stream around the columns is compressed.

use crate::wire::{Cursor, FormatError, Result, byte_width, put_varint, zigzag};

/// Codec of a column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Codec {
    /// A byte width, then every value.
    Plain = 0,
    /// The distinct values in ascending order, then an index for every value.
    Dictionary = 1,
    /// One bit for every value that a second-order differential context model
    /// predicts, then the differences that it does not.
    Context = 2,
}

/// Largest number of entries in the table of the context model.
const MAX_CONTEXTS: usize = 4096;
/// Columns shorter than this are not worth a table.
const MIN_CONTEXT_VALUES: usize = 16;

fn put_plain(out: &mut Vec<u8>, values: &[u64]) {
    let width = values.iter().copied().map(byte_width).max().unwrap_or(1);
    out.push(width as u8);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes()[..width]);
    }
}

fn take_plain(cursor: &mut Cursor<'_>, count: usize, out: &mut Vec<u64>) -> Result<()> {
    let width = usize::from(cursor.u8()?);
    if !(1..=8).contains(&width) {
        return Err(FormatError::Invalid("width of a column"));
    }
    let length = count.checked_mul(width).ok_or(FormatError::Truncated)?;
    let bytes = cursor.take(length)?;
    out.reserve(count);
    if width == 8 {
        let (words, _) = bytes.as_chunks::<8>();
        out.extend(words.iter().map(|word| u64::from_le_bytes(*word)));
        return Ok(());
    }
    for value in bytes.chunks_exact(width) {
        let mut word = [0; 8];
        word[..width].copy_from_slice(value);
        out.push(u64::from_le_bytes(word));
    }
    Ok(())
}

/// Predicts the next difference from the two before it.
struct ContextModel {
    table: Vec<u64>,
    last: u64,
    first: u64,
    second: u64,
}

impl ContextModel {
    fn new(count: usize) -> Self {
        Self {
            table: vec![0; count.next_power_of_two().min(MAX_CONTEXTS)],
            last: 0,
            first: 0,
            second: 0,
        }
    }

    fn slot(&self) -> usize {
        let mixed = self.first.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ self.second.rotate_left(29);
        let hash = mixed.wrapping_mul(0xd6e8_feb8_6659_fd93) >> 32;
        hash as usize & (self.table.len() - 1)
    }

    fn advance(&mut self, difference: u64) {
        self.last = self.last.wrapping_add(difference);
        self.second = self.first;
        self.first = difference;
    }
}

fn put_context(out: &mut Vec<u8>, values: &[u64]) {
    let mut model = ContextModel::new(values.len());
    let mut hits = vec![0u8; values.len().div_ceil(8)];
    let mut missed = Vec::new();
    for (index, value) in values.iter().enumerate() {
        let difference = value.wrapping_sub(model.last);
        let slot = model.slot();
        if model.table[slot] == difference {
            hits[index / 8] |= 1 << (index % 8);
        } else {
            missed.push(zigzag(difference as i64));
            model.table[slot] = difference;
        }
        model.advance(difference);
    }
    out.extend_from_slice(&hits);
    put_plain(out, &missed);
}

fn take_context(cursor: &mut Cursor<'_>, count: usize, out: &mut Vec<u64>) -> Result<()> {
    let hits = cursor.take(count.div_ceil(8))?;
    let predicted: usize = hits.iter().map(|byte| byte.count_ones() as usize).sum();
    let missing = count
        .checked_sub(predicted)
        .ok_or(FormatError::Invalid("bits after the end of a column"))?;
    let mut missed = Vec::new();
    take_plain(cursor, missing, &mut missed)?;
    let mut missed = missed.into_iter();
    let mut model = ContextModel::new(count);
    out.reserve(count);
    for index in 0..count {
        let slot = model.slot();
        let difference = if hits[index / 8] >> (index % 8) & 1 != 0 {
            model.table[slot]
        } else {
            let value = missed.next().ok_or(FormatError::Truncated)?;
            let difference = crate::wire::unzigzag(value) as u64;
            model.table[slot] = difference;
            difference
        };
        model.advance(difference);
        out.push(model.last);
    }
    Ok(())
}

fn put_dictionary(out: &mut Vec<u8>, values: &[u64], distinct: &[u64]) {
    put_varint(out, distinct.len() as u64);
    let mut previous = 0;
    for value in distinct {
        put_varint(out, value - previous);
        previous = *value;
    }
    // Whole bytes keep repetitions visible to the compressor.
    let wide = distinct.len() > 256;
    for value in values {
        let index = distinct.binary_search(value).expect("value is distinct") as u16;
        out.push(index as u8);
        if wide {
            out.push((index >> 8) as u8);
        }
    }
}

fn take_dictionary(cursor: &mut Cursor<'_>, count: usize, out: &mut Vec<u64>) -> Result<()> {
    let length = cursor.count(1)?;
    let mut distinct = Vec::with_capacity(length);
    let mut previous = 0u64;
    for _ in 0..length {
        previous = previous
            .checked_add(cursor.varint()?)
            .ok_or(FormatError::Invalid("dictionary of a column"))?;
        distinct.push(previous);
    }
    let wide = length > 256;
    let size = count
        .checked_mul(1 + usize::from(wide))
        .ok_or(FormatError::Truncated)?;
    let indices = cursor.take(size)?;
    out.reserve(count);
    let mut push = |index: usize| match distinct.get(index) {
        Some(value) => {
            out.push(*value);
            Ok(())
        }
        None => Err(FormatError::Invalid(
            "index into the dictionary of a column",
        )),
    };
    if wide {
        let (pairs, _) = indices.as_chunks::<2>();
        pairs
            .iter()
            .try_for_each(|pair| push(usize::from(u16::from_le_bytes(*pair))))
    } else {
        indices
            .iter()
            .try_for_each(|index| push(usize::from(*index)))
    }
}

/// Appends `values` in the smallest codec and returns that codec.
pub fn encode(values: &[u64], out: &mut Vec<u8>) -> Codec {
    let start = out.len();
    put_plain(out, values);
    let mut best = Codec::Plain;
    let mut length = out.len() - start;
    let mut offer = |codec: Codec, candidate: Vec<u8>, out: &mut Vec<u8>| {
        if candidate.len() < length {
            out.truncate(start);
            out.extend_from_slice(&candidate);
            length = candidate.len();
            best = codec;
        }
    };
    if values.len() > 2 {
        let mut distinct = values.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        if distinct.len() <= values.len() / 2 && distinct.len() <= 1 << 16 {
            let mut candidate = Vec::new();
            put_dictionary(&mut candidate, values, &distinct);
            offer(Codec::Dictionary, candidate, out);
        }
    }
    if values.len() > MIN_CONTEXT_VALUES {
        let mut candidate = Vec::new();
        put_context(&mut candidate, values);
        offer(Codec::Context, candidate, out);
    }
    best
}

/// Appends the `count` values of a column to `out`.
pub fn decode(codec: u8, bytes: &[u8], count: usize, out: &mut Vec<u64>) -> Result<()> {
    let mut cursor = Cursor::new(bytes);
    match codec {
        0 => take_plain(&mut cursor, count, out)?,
        1 => take_dictionary(&mut cursor, count, out)?,
        2 => take_context(&mut cursor, count, out)?,
        _ => return Err(FormatError::Unsupported("column codec".into())),
    }
    cursor.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn columns() -> Vec<Vec<u64>> {
        let mut state = 1u64;
        let mut random = move || {
            state = state
                .wrapping_mul(0x5851_f42d_4c95_7f2d)
                .wrapping_add(0x1405_7b7e_f767_814f);
            state ^ state >> 29
        };
        vec![
            vec![],
            vec![7],
            vec![0; 100],
            (0..1000).map(|index| 0x7fff_0000 + index * 24).collect(),
            (0..1000).map(|index| [3, u64::MAX, 0][index % 3]).collect(),
            (0..1000).map(|_| random()).collect(),
            (0..3000).map(|_| random() % 500 * 0x1_0000_0001).collect(),
            (0..5000)
                .map(|index| u64::MAX - index % 7 * (index / 100))
                .collect(),
        ]
    }

    #[test]
    fn columns_round_trip_and_use_every_codec() {
        let mut seen = [false; 3];
        for values in columns() {
            let mut bytes = vec![0xaa];
            let codec = encode(&values, &mut bytes);
            seen[codec as usize] = true;
            let mut read = vec![1];
            decode(codec as u8, &bytes[1..], values.len(), &mut read).unwrap();
            assert_eq!(read[1..], values);
        }
        assert_eq!(seen, [true; 3]);
    }

    #[test]
    fn damaged_columns_are_errors_or_other_values() {
        for values in columns() {
            let mut bytes = Vec::new();
            let codec = encode(&values, &mut bytes) as u8;
            for length in 0..bytes.len().min(200) {
                let mut read = Vec::new();
                assert!(decode(codec, &bytes[..length], values.len(), &mut read).is_err());
            }
            for index in 0..bytes.len().min(200) {
                let mut damaged = bytes.clone();
                damaged[index] ^= 0xff;
                let _ = decode(codec, &damaged, values.len(), &mut Vec::new());
            }
        }
    }

    #[test]
    fn a_forged_length_does_not_allocate() {
        for codec in 0..3 {
            assert!(decode(codec, &[8, 0, 0], usize::MAX / 16, &mut Vec::new()).is_err());
        }
    }
}
