//! Which bytes of a memory page a chunk uses.

use crate::wire::{Cursor, FormatError, Result, put_varint};

/// Bytes of a page.
const PAGE: u16 = 4096;
/// One bit for every byte of a page.
pub type Bits = [u64; PAGE as usize / 64];
/// The first byte and the one after the last.
pub type Span = (u16, u16);

/// Most spans that are listed as they are. Tables with random accesses have
/// more. They would need much space, but most of their bytes are used
/// anyway.
const MAX_EXACT: usize = 64;
/// Most spans that remain of longer lists.
const MAX_JOINED: usize = 4;

/// The spans of the set bits in ascending order. When there are many, those
/// with the shortest distances are joined, so that they have other bytes, too.
pub fn from_bits(bits: &Bits) -> Vec<Span> {
    let mut spans: Vec<Span> = Vec::new();
    for (index, word) in bits.iter().enumerate() {
        let mut word = *word;
        let base = 64 * index as u16;
        while word != 0 {
            let first = word.trailing_zeros() as u16;
            let length = (word >> first).trailing_ones() as u16;
            let (begin, end) = (base + first, base + first + length);
            match spans.last_mut() {
                Some(last) if last.1 == begin => last.1 = end,
                _ => spans.push((begin, end)),
            }
            if first + length == 64 {
                break;
            }
            word &= u64::MAX << (first + length);
        }
    }
    if spans.len() > MAX_EXACT {
        let mut gaps: Vec<u16> = spans.windows(2).map(|pair| pair[1].0 - pair[0].1).collect();
        gaps.sort_unstable();
        let joined = gaps[gaps.len() - MAX_JOINED];
        spans.dedup_by(|span, last| {
            let is_near = span.0 - last.1 <= joined;
            if is_near {
                last.1 = span.1;
            }
            is_near
        });
    }
    spans
}

/// Adds the bytes from `begin` to before `end`.
pub fn mark(bits: &mut Bits, begin: usize, end: usize) {
    for (index, word) in bits.iter_mut().enumerate() {
        let base = 64 * index;
        let (first, last) = (begin.max(base), end.min(base + 64));
        if first < last {
            *word |= u64::MAX >> (64 - (last - first)) << (first - base);
        }
    }
}

/// The spans of a page in several chunks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpanLists {
    spans: Vec<Span>,
    /// Where each list ends in `spans`.
    ends: Vec<u32>,
}

impl SpanLists {
    /// Lists for this many chunks that may use every byte.
    pub fn unknown(chunks: usize) -> Self {
        Self {
            spans: Vec::new(),
            ends: vec![0; chunks],
        }
    }

    /// Adds a list. An empty one stands for all bytes of the page.
    pub fn push(&mut self, spans: &[Span]) {
        self.spans.extend_from_slice(spans);
        self.ends.push(self.spans.len() as u32);
    }

    /// The spans of list `index`. None mean that the chunk may use every byte.
    pub fn get(&self, index: usize) -> &[Span] {
        let start = index
            .checked_sub(1)
            .map_or(0, |last| self.ends[last] as usize);
        &self.spans[start..self.ends[index] as usize]
    }

    /// Whether list `index` has all these bytes.
    pub fn covers(&self, index: usize, bits: &Bits) -> bool {
        let spans = self.get(index);
        let mut listed = [0; PAGE as usize / 64];
        for (begin, end) in spans {
            mark(&mut listed, (*begin).into(), (*end).into());
        }
        spans.is_empty()
            || bits
                .iter()
                .zip(&listed)
                .all(|(used, known)| used & !known == 0)
    }

    pub fn encode(&self, out: &mut Vec<u8>) {
        for index in 0..self.ends.len() {
            let spans = self.get(index);
            put_varint(out, spans.len() as u64);
            let mut last = 0;
            for (begin, end) in spans {
                put_varint(out, (begin - last).into());
                put_varint(out, (end - begin - 1).into());
                last = *end;
            }
        }
    }

    /// Reads this many lists.
    pub fn decode(cursor: &mut Cursor<'_>, lists: usize) -> Result<Self> {
        let page = usize::from(PAGE);
        let mut all = Self::default();
        for _ in 0..lists {
            let mut last = 0;
            for _ in 0..cursor.below(page + 1, "number of spans")? {
                let begin = last + cursor.below(page, "span of a memory page")?;
                let end = begin + 1 + cursor.below(page, "span of a memory page")?;
                if end > page {
                    return Err(FormatError::Invalid("span of a memory page"));
                }
                all.spans.push((begin as u16, end as u16));
                last = end;
            }
            all.ends.push(all.spans.len() as u32);
        }
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits_of(spans: &[Span]) -> Bits {
        let mut bits = [0; 64];
        for (begin, end) in spans {
            mark(&mut bits, (*begin).into(), (*end).into());
        }
        bits
    }

    #[test]
    fn spans_are_those_of_the_bits() {
        for spans in [
            &[][..],
            &[(0, 1)],
            &[(0, 4096)],
            &[(63, 65), (127, 128), (192, 256), (300, 700), (4095, 4096)],
        ] {
            let bits = bits_of(spans);
            let set = |at: u16| spans.iter().any(|span| (span.0..span.1).contains(&at));
            for at in 0..PAGE {
                let bit = bits[usize::from(at / 64)] >> (at % 64) & 1 != 0;
                assert_eq!(bit, set(at), "byte {at} of {spans:?}");
            }
            assert_eq!(from_bits(&bits), spans);
        }
    }

    #[test]
    fn long_lists_join_the_nearest_spans() {
        let exact: Vec<Span> = (0..64).map(|index| (index * 64, index * 64 + 60)).collect();
        assert_eq!(from_bits(&bits_of(&exact)), exact);

        // Every second byte, with three longer distances.
        let used = |at: u16| at % 2 == 0 && !matches!(at / 100, 3 | 7..=9 | 20);
        let spans: Vec<Span> = (0..PAGE)
            .filter(|at| used(*at))
            .map(|at| (at, at + 1))
            .collect();
        let expected = [(0, 299), (400, 699), (1000, 1999), (2100, 4095)];
        assert_eq!(from_bits(&bits_of(&spans)), expected);
        // All distances are the same.
        let spans: Vec<Span> = (0..200).map(|index| (index * 2, index * 2 + 1)).collect();
        assert_eq!(from_bits(&bits_of(&spans)), [(0, 399)]);
    }

    #[test]
    fn lists_round_trip() {
        let mut lists = SpanLists::default();
        let all: [&[Span]; 4] = [&[(0, 8), (8, 9)], &[], &[(5, 4096)], &[(0, 4096)]];
        for spans in all {
            lists.push(spans);
        }
        let mut bytes = Vec::new();
        lists.encode(&mut bytes);
        let mut cursor = Cursor::new(&bytes);
        assert_eq!(SpanLists::decode(&mut cursor, 4).as_ref(), Ok(&lists));
        cursor.finish().unwrap();
        for (index, spans) in all.into_iter().enumerate() {
            assert_eq!(lists.get(index), spans);
        }
        assert!(lists.covers(0, &bits_of(&[(2, 9)])));
        assert!(!lists.covers(0, &bits_of(&[(2, 10)])));
        assert!(lists.covers(1, &bits_of(&[(0, 4096)])));
        assert!(!lists.covers(2, &bits_of(&[(4, 5)])));
    }

    #[test]
    fn spans_outside_the_page_are_rejected() {
        let mut long = vec![1];
        put_varint(&mut long, 4095);
        long.push(1);
        for bytes in [&[1, 0][..], &long, &[0x81, 0x20]] {
            assert!(SpanLists::decode(&mut Cursor::new(bytes), 1).is_err());
        }
        long[3] = 0;
        assert!(SpanLists::decode(&mut Cursor::new(&long), 1).is_ok());
    }
}
