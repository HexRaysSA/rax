//! Index pages: in which chunks forms, memory pages and contexts occur.

use crate::chunk::{CONTEXTS, Summary};
use crate::page::{Page, PageBuilder, PageKind};
use crate::shadow::{READ, WRITTEN};
use crate::spans::{Bits, SpanLists};
use crate::wire::{Cursor, FormatError, Result, put_signed, put_varint};
use std::collections::HashMap;

/// Most chunks that an index page describes.
pub const GROUP: usize = 256;

mod stream {
    pub const CHUNKS: u16 = 1;
    pub const FORMS: u16 = 2;
    pub const FORM_COUNTS: u16 = 3;
    pub const FORM_CHUNKS: u16 = 4;
    pub const PAGES: u16 = 5;
    pub const PAGE_READS: u16 = 6;
    pub const PAGE_WRITES: u16 = 7;
    pub const CONTEXTS: u16 = 8;
    pub const CONTEXT_CHUNKS: u16 = 9;
    pub const PAGE_SPANS: u16 = 10;
}

/// A set of chunks of one index page.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Posting([u64; GROUP / 64]);

/// Encodings of a [`Posting`]. Codes up to the size of the bitmap are the
/// length of a list, one byte for each chunk.
const MAX_LIST: u8 = (GROUP / 8) as u8;
const BITMAP: u8 = MAX_LIST + 1;
/// First chunk, and the number of chunks after it.
const RUN: u8 = MAX_LIST + 2;
/// Every chunk of the page.
const ALL: u8 = MAX_LIST + 3;

impl Posting {
    pub fn insert(&mut self, chunk: usize) {
        self.0[chunk / 64] |= 1 << (chunk % 64);
    }

    pub fn contains(&self, chunk: usize) -> bool {
        self.0[chunk / 64] >> (chunk % 64) & 1 != 0
    }

    pub fn len(&self) -> usize {
        self.0.iter().map(|word| word.count_ones() as usize).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.0 == [0; GROUP / 64]
    }

    pub fn union(&self, other: &Self) -> Self {
        Self(std::array::from_fn(|word| self.0[word] | other.0[word]))
    }

    /// The first chunk of the set that is not below `from`.
    pub fn next(&self, from: usize) -> Option<usize> {
        let mut word = from / 64;
        let mut bits = self.0.get(word)? & u64::MAX << (from % 64);
        while bits == 0 {
            word += 1;
            bits = *self.0.get(word)?;
        }
        Some(word * 64 + bits.trailing_zeros() as usize)
    }

    /// The last chunk of the set below `end`.
    pub fn previous(&self, end: usize) -> Option<usize> {
        let mut word = end.min(GROUP).checked_sub(1)? / 64;
        let kept = (end.min(GROUP) - 1) % 64;
        let mut bits = self.0[word] & u64::MAX >> (63 - kept);
        while bits == 0 {
            word = word.checked_sub(1)?;
            bits = self.0[word];
        }
        Some(word * 64 + 63 - bits.leading_zeros() as usize)
    }

    /// How many chunks of the set come before `chunk`.
    pub fn rank(&self, chunk: usize) -> usize {
        let words = &self.0[..chunk / 64];
        let last = self.0.get(chunk / 64).unwrap_or(&0) & !(u64::MAX << (chunk % 64));
        words
            .iter()
            .chain([&last])
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(self.next(0), |last| self.next(last + 1))
    }

    fn encode(&self, chunks: usize, out: &mut Vec<u8>) {
        let count = self.len();
        let Some(first) = self.next(0) else {
            out.push(0);
            return;
        };
        let last = self.previous(GROUP).unwrap_or(first);
        if count == chunks {
            out.push(ALL);
        } else if last - first + 1 == count && count > 1 {
            out.extend([RUN, first as u8, (count - 1) as u8]);
        } else if count < chunks.div_ceil(8) {
            out.push(count as u8);
            out.extend(self.iter().map(|chunk| chunk as u8));
        } else {
            out.push(BITMAP);
            let bytes = self.0.iter().flat_map(|word| word.to_le_bytes());
            out.extend(bytes.take(chunks.div_ceil(8)));
        }
    }

    fn decode(cursor: &mut Cursor<'_>, chunks: usize) -> Result<Self> {
        let mut set = Self::default();
        let code = cursor.u8()?;
        match code {
            0..=MAX_LIST => {
                for chunk in cursor.take(code.into())? {
                    set.insert((*chunk).into());
                }
            }
            BITMAP => {
                for (index, byte) in cursor.take(chunks.div_ceil(8))?.iter().enumerate() {
                    set.0[index / 8] |= u64::from(*byte) << (index % 8 * 8);
                }
            }
            RUN => {
                let first = usize::from(cursor.u8()?);
                let last = first + usize::from(cursor.u8()?);
                if last >= chunks {
                    return Err(FormatError::Invalid("chunk in an index"));
                }
                (first..=last).for_each(|chunk| set.insert(chunk));
            }
            ALL => (0..chunks).for_each(|chunk| set.insert(chunk)),
            _ => return Err(FormatError::Invalid("list of chunks")),
        }
        match set.previous(GROUP) {
            Some(last) if last >= chunks => Err(FormatError::Invalid("chunk in an index")),
            _ => Ok(set),
        }
    }
}

/// What an index holds about one chunk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChunkEntry {
    pub instructions: u32,
    pub epoch: u64,
    /// Recording window at the start.
    pub window: u64,
    /// Memory that the chunk did not observe may have changed.
    pub barrier: bool,
}

/// Which chunks use a memory page.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PageEntry {
    pub number: u64,
    /// Chunks that read the page, and those that changed it.
    pub reads: Posting,
    pub writes: Posting,
    /// The bytes that each chunk of either set used, in the order of the
    /// chunks.
    pub spans: SpanLists,
}

impl PageEntry {
    /// Whether the index says that `chunk` uses all these bytes.
    pub fn covers(&self, chunk: usize, bits: &Bits) -> bool {
        let chunks = self.reads.union(&self.writes);
        chunks.contains(chunk) && self.spans.covers(chunks.rank(chunk), bits)
    }
}

/// The index of up to [`GROUP`] consecutive chunks of a lane.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Index {
    /// Number of the first chunk in the lane.
    pub first: u64,
    pub chunks: Vec<ChunkEntry>,
    /// Executions and chunks of each form, by ascending form.
    pub forms: Vec<(u32, u64, Posting)>,
    /// Memory pages in ascending order.
    pub pages: Vec<PageEntry>,
    /// Chunks in which each context ran, by ascending context.
    pub contexts: Vec<(u64, Posting)>,
}

impl Index {
    /// Number of executions of a form and the chunks that contain them.
    pub fn form(&self, form: u32) -> Option<(u64, &Posting)> {
        let at = self
            .forms
            .binary_search_by_key(&form, |entry| entry.0)
            .ok()?;
        Some((self.forms[at].1, &self.forms[at].2))
    }

    pub fn page(&self, page: u64) -> Option<&PageEntry> {
        let at = self
            .pages
            .binary_search_by_key(&page, |entry| entry.number)
            .ok()?;
        Some(&self.pages[at])
    }

    /// Whether both say the same, apart from the used bytes of the pages.
    pub fn agrees(&self, other: &Self) -> bool {
        let same = |(own, other): (&PageEntry, &PageEntry)| {
            (own.number, own.reads, own.writes) == (other.number, other.reads, other.writes)
        };
        (self.first, &self.chunks) == (other.first, &other.chunks)
            && (&self.forms, &self.contexts) == (&other.forms, &other.contexts)
            && self.pages.len() == other.pages.len()
            && self.pages.iter().zip(&other.pages).all(same)
    }

    pub fn context(&self, context: u64) -> Option<&Posting> {
        let at = self
            .contexts
            .binary_search_by_key(&context, |entry| entry.0);
        Some(&self.contexts[at.ok()?].1)
    }

    pub fn encode(&self, lane: u32) -> PageBuilder {
        let count = self.chunks.len();
        let mut page = PageBuilder::new(PageKind::Index, lane, self.first);
        let mut chunks = Vec::new();
        let mut previous = ChunkEntry::default();
        for chunk in &self.chunks {
            put_varint(&mut chunks, chunk.instructions.into());
            put_signed(&mut chunks, chunk.epoch.wrapping_sub(previous.epoch) as i64);
            put_signed(
                &mut chunks,
                chunk.window.wrapping_sub(previous.window) as i64,
            );
            chunks.push(chunk.barrier.into());
            previous = *chunk;
        }
        page.stream(stream::CHUNKS, chunks);
        let mut ids = Vec::new();
        let mut counts = Vec::new();
        let mut postings = Vec::new();
        let mut next = 0;
        for (form, executions, chunks) in &self.forms {
            put_varint(&mut ids, (form - next).into());
            next = form + 1;
            put_varint(&mut counts, *executions);
            chunks.encode(count, &mut postings);
        }
        page.stream(stream::FORMS, ids);
        page.stream(stream::FORM_COUNTS, counts);
        page.stream(stream::FORM_CHUNKS, postings);
        let mut ids = Vec::new();
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        let mut spans = Vec::new();
        let mut next = 0;
        for entry in &self.pages {
            put_varint(&mut ids, entry.number - next);
            next = entry.number + 1;
            entry.reads.encode(count, &mut reads);
            entry.writes.encode(count, &mut writes);
            entry.spans.encode(&mut spans);
        }
        page.stream(stream::PAGES, ids);
        page.stream(stream::PAGE_READS, reads);
        page.stream(stream::PAGE_WRITES, writes);
        page.stream(stream::PAGE_SPANS, spans);
        let mut ids = Vec::new();
        let mut postings = Vec::new();
        let mut next = 0;
        for (context, chunks) in &self.contexts {
            put_varint(&mut ids, *context - next);
            next = *context + 1;
            chunks.encode(count, &mut postings);
        }
        page.stream(stream::CONTEXTS, ids);
        page.stream(stream::CONTEXT_CHUNKS, postings);
        page
    }

    pub fn decode(page: &Page<'_>) -> Result<Self> {
        let bytes = page.stream(stream::CHUNKS)?;
        let mut cursor = Cursor::new(&bytes);
        let mut chunks: Vec<ChunkEntry> = Vec::new();
        let mut last = ChunkEntry::default();
        while !cursor.is_empty() {
            last = ChunkEntry {
                instructions: cursor.below(1 << 32, "number of instructions")? as u32,
                epoch: last.epoch.wrapping_add(cursor.signed()? as u64),
                window: last.window.wrapping_add(cursor.signed()? as u64),
                barrier: cursor.below(2, "barrier")? != 0,
            };
            chunks.push(last);
        }
        let count = chunks.len();
        if count > GROUP {
            return Err(FormatError::Invalid("index of too many chunks"));
        }

        let counts = page.stream(stream::FORM_COUNTS)?;
        let mut counts = Cursor::new(&counts);
        let postings = page.stream(stream::FORM_CHUNKS)?;
        let mut postings = Cursor::new(&postings);
        let ids = numbers(page, stream::FORMS, 1 << 32)?;
        let mut forms = Vec::with_capacity(ids.len());
        for form in ids {
            let executions = counts.varint()?;
            let chunks = Posting::decode(&mut postings, count)?;
            forms.push((form as u32, executions, chunks));
        }
        counts.finish()?;
        postings.finish()?;

        let reads = page.stream(stream::PAGE_READS)?;
        let mut reads = Cursor::new(&reads);
        let writes = page.stream(stream::PAGE_WRITES)?;
        let mut writes = Cursor::new(&writes);
        let spans = page.stream(stream::PAGE_SPANS)?;
        let mut spans = Cursor::new(&spans);
        // The first recorders did not list the used bytes.
        let has_spans = !spans.is_empty();
        let ids = numbers(page, stream::PAGES, 1 << 52)?;
        let mut pages = Vec::with_capacity(ids.len());
        for number in ids {
            let reads = Posting::decode(&mut reads, count)?;
            let writes = Posting::decode(&mut writes, count)?;
            let chunks = reads.union(&writes).len();
            let spans = match has_spans {
                true => SpanLists::decode(&mut spans, chunks)?,
                false => SpanLists::unknown(chunks),
            };
            pages.push(PageEntry {
                number,
                reads,
                writes,
                spans,
            });
        }
        reads.finish()?;
        writes.finish()?;
        spans.finish()?;

        let postings = page.stream(stream::CONTEXT_CHUNKS)?;
        let mut postings = Cursor::new(&postings);
        let mut contexts = Vec::new();
        for context in numbers(page, stream::CONTEXTS, CONTEXTS)? {
            contexts.push((context, Posting::decode(&mut postings, count)?));
        }
        postings.finish()?;
        Ok(Self {
            first: page.header.base,
            chunks,
            forms,
            pages,
            contexts,
        })
    }
}

/// Reads ascending numbers below `limit` that are stored as gaps.
fn numbers(page: &Page<'_>, id: u16, limit: u64) -> Result<Vec<u64>> {
    let bytes = page.stream(id)?;
    let mut cursor = Cursor::new(&bytes);
    let mut numbers = Vec::new();
    let mut next = 0u64;
    while !cursor.is_empty() {
        let number = next
            .checked_add(cursor.varint()?)
            .filter(|number| *number < limit);
        let number = number.ok_or(FormatError::Invalid("number in an index"))?;
        numbers.push(number);
        next = number + 1;
    }
    Ok(numbers)
}

const NO_PLACE: u32 = u32::MAX;

/// Collects the summaries of consecutive chunks.
#[derive(Clone, Debug, Default)]
pub struct IndexBuilder {
    first: u64,
    chunks: Vec<ChunkEntry>,
    /// See [`Index::forms`], but in any order.
    forms: Vec<(u32, u64, Posting)>,
    /// Where each form is in `forms`, or [`NO_PLACE`].
    places: Vec<u32>,
    pages: HashMap<u64, PageEntry>,
    contexts: HashMap<u64, Posting>,
}

impl IndexBuilder {
    /// Starts the index of the chunks from number `first` on.
    pub fn new(first: u64) -> Self {
        Self {
            first,
            ..Self::default()
        }
    }

    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Whether the index has to be written before the next chunk.
    pub fn is_full(&self) -> bool {
        self.chunks.len() == GROUP
    }

    /// Adds the next chunk. The memory that this takes grows with the largest
    /// form, so that forms from a file have to be checked before.
    pub fn add(&mut self, summary: &Summary) {
        let at = self.chunks.len();
        self.chunks.push(ChunkEntry {
            instructions: summary.instructions,
            epoch: summary.epoch,
            window: summary.window,
            barrier: summary.barrier,
        });
        let limit = summary.forms.last().map_or(0, |last| last.0 as usize + 1);
        if self.places.len() < limit {
            self.places.resize(limit, NO_PLACE);
        }
        for (form, count) in &summary.forms {
            let place = &mut self.places[*form as usize];
            if *place == NO_PLACE {
                *place = self.forms.len() as u32;
                self.forms.push((*form, 0, Posting::default()));
            }
            let entry = &mut self.forms[*place as usize];
            entry.1 += u64::from(*count);
            entry.2.insert(at);
        }
        for page in &summary.pages {
            let entry = self.pages.entry(page.number).or_default();
            entry.number = page.number;
            if page.uses & READ != 0 {
                entry.reads.insert(at);
            }
            if page.uses & WRITTEN != 0 {
                entry.writes.insert(at);
            }
            if page.uses & (READ | WRITTEN) != 0 {
                entry.spans.push(&page.spans);
            }
        }
        for context in &summary.contexts {
            self.contexts.entry(*context).or_default().insert(at);
        }
    }

    /// Returns the index and starts the next one.
    pub fn finish(&mut self) -> Index {
        let next = Self::new(self.first + self.chunks.len() as u64);
        let done = std::mem::replace(self, next);
        let mut index = Index {
            first: done.first,
            chunks: done.chunks,
            forms: done.forms,
            pages: done.pages.into_values().collect(),
            contexts: done.contexts.into_iter().collect(),
        };
        index.forms.sort_unstable_by_key(|entry| entry.0);
        index.pages.sort_unstable_by_key(|entry| entry.number);
        index.contexts.sort_unstable_by_key(|entry| entry.0);
        index
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::PageUse;
    use crate::page::Compression;
    use crate::spans::{Span, mark};

    fn sets() -> Vec<Posting> {
        let set = |chunks: &mut dyn Iterator<Item = usize>| {
            let mut set = Posting::default();
            chunks.for_each(|chunk| set.insert(chunk));
            set
        };
        vec![
            set(&mut std::iter::empty()),
            set(&mut (0..GROUP)),
            set(&mut std::iter::once(255)),
            set(&mut (3..90)),
            set(&mut (0..GROUP).step_by(7)),
            set(&mut (0..GROUP).step_by(31)),
            set(&mut [0, 63, 64, 128, 255].into_iter()),
        ]
    }

    #[test]
    fn postings_round_trip() {
        for set in sets() {
            for chunks in [256, set.previous(GROUP).map_or(1, |last| last + 1)] {
                let mut bytes = Vec::new();
                set.encode(chunks, &mut bytes);
                let mut cursor = Cursor::new(&bytes);
                assert_eq!(Posting::decode(&mut cursor, chunks), Ok(set));
                cursor.finish().unwrap();
            }
            let listed: Vec<usize> = (0..GROUP).filter(|chunk| set.contains(*chunk)).collect();
            assert_eq!(set.iter().collect::<Vec<_>>(), listed);
            assert_eq!(set.len(), listed.len());
            for at in 0..=GROUP {
                let before = listed.iter().filter(|chunk| **chunk < at).count();
                assert_eq!(set.rank(at), before);
                let next = listed.iter().copied().find(|chunk| *chunk >= at);
                assert_eq!(set.next(at), next);
                let previous = listed.iter().copied().rfind(|chunk| *chunk < at);
                assert_eq!(set.previous(at), previous);
            }
        }
    }

    #[test]
    fn chunks_outside_the_index_are_rejected() {
        for bytes in [&[1, 4][..], &[RUN, 2, 2], &[BITMAP, 0x10], &[ALL + 1]] {
            assert!(Posting::decode(&mut Cursor::new(bytes), 4).is_err());
        }
    }

    #[test]
    fn an_index_round_trips() {
        let page = |number, uses, spans: &[Span]| PageUse {
            number,
            uses,
            spans: spans.to_vec(),
        };
        let mut builder = IndexBuilder::new(512);
        for chunk in 0..200u32 {
            builder.add(&Summary {
                instructions: 1000 + chunk,
                epoch: u64::from(chunk) * 3,
                window: u64::from(chunk / 50),
                contexts: vec![1, CONTEXTS - 2 + u64::from(chunk / 100)],
                forms: vec![(chunk % 7, 5), (100 + chunk, 1)],
                pages: vec![
                    page(
                        9,
                        READ,
                        &[(chunk as u16, 300), (400, 500)][..chunk as usize % 3],
                    ),
                    page(u64::from(chunk) + 40, READ | WRITTEN, &[]),
                ],
                barrier: chunk == 60,
            });
        }
        let index = builder.finish();
        assert_eq!((builder.first, builder.len()), (712, 0));
        let bytes = index.encode(2).seal(Compression::Balanced).unwrap();
        let decoded = Index::decode(&Page::parse(&bytes).unwrap()).unwrap();
        assert_eq!(decoded, index);
        let (count, chunks) = decoded.form(3).unwrap();
        assert_eq!((count, chunks.len()), (29 * 5, 29));
        assert!(decoded.form(99).is_none());
        let entry = decoded.page(9).unwrap();
        assert_eq!((entry.reads.len(), entry.writes.len()), (200, 0));
        assert_eq!(entry.spans.get(5), [(5, 300), (400, 500)]);
        let used = |at: usize| {
            let mut bits = [0; 64];
            mark(&mut bits, at, at + 1);
            bits
        };
        assert!(entry.covers(5, &used(400)) && !entry.covers(5, &used(4)));
        assert!(entry.covers(6, &used(4000)) && !entry.covers(200, &used(400)));
        let last = decoded.context(CONTEXTS - 1).unwrap();
        assert_eq!(last.next(0), Some(100));

        // The first recorders did not list the bytes.
        let mut older = PageBuilder::new(PageKind::Index, 2, 512);
        let page = Page::parse(&bytes).unwrap();
        for (id, _, _) in page.sizes() {
            if id != stream::PAGE_SPANS {
                older.stream(id, page.stream(id).unwrap().into_owned());
            }
        }
        let older = older.seal(Compression::Fast).unwrap();
        let older = Index::decode(&Page::parse(&older).unwrap()).unwrap();
        assert!(older != index && older.agrees(&index));
        assert!(older.page(9).unwrap().covers(5, &used(4)));
    }
}
