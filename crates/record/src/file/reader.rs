//! Reading recordings.

use super::config::Config;
use super::contents;
use super::directory::{Directory, DirectoryBuilder, PageRef};
use super::index::{GROUP, Index, IndexBuilder};
use super::lane::{LaneEnd, LaneStart};
use crate::chunk::Chunk;
use crate::form::{self, Form};
use crate::page::{FileHeader, Page, PageKind};
use crate::wire::{FormatError, Result};
use std::collections::BTreeMap;

/// Mandatory features that this reader knows.
const FEATURES: u64 = 0;

/// The pages of one lane.
#[derive(Clone, Debug)]
pub struct Lane {
    pub id: u32,
    pub start: LaneStart,
    /// Missing when the recorder was interrupted.
    pub end: Option<LaneEnd>,
    code: Vec<PageRef>,
    chunks: Vec<PageRef>,
    indexes: Vec<PageRef>,
    contents: Vec<PageRef>,
}

impl Lane {
    pub fn chunks(&self) -> usize {
        self.chunks.len()
    }

    /// The pages with [contents of memory](contents).
    pub(super) fn contents_pages(&self) -> &[PageRef] {
        &self.contents
    }

    /// The page that has `offset` if the contents of the lane do.
    pub(super) fn contents_page(&self, offset: u64) -> Option<&PageRef> {
        let after = self.contents.partition_point(|page| page.base <= offset);
        self.contents.get(after.checked_sub(1)?)
    }

    /// The chunk that contains an instruction of the lane.
    pub fn chunk_of(&self, instruction: u64) -> Option<usize> {
        let after = |chunk: &PageRef| chunk.base <= instruction;
        self.chunks.partition_point(after).checked_sub(1)
    }

    /// First instruction of a chunk.
    pub fn base(&self, chunk: usize) -> Option<u64> {
        Some(self.chunks.get(chunk)?.base)
    }
}

/// An opened recording. `bytes` is the whole file, usually mapped into
/// memory; only pages that a query needs are touched.
#[derive(Clone, Debug)]
pub struct Recording<'a> {
    bytes: &'a [u8],
    pub config: Config,
    pub directory: Directory,
    /// In ascending order of their identifiers.
    pub lanes: Vec<Lane>,
}

impl<'a> Recording<'a> {
    pub fn open(bytes: &'a [u8]) -> Result<Self> {
        FileHeader::decode(bytes, FEATURES)?;
        // A damaged directory is not trusted, but the pages may be intact.
        let directory = match Directory::read(bytes) {
            Ok(Some(directory)) => directory,
            _ => recover(bytes)?,
        };
        let first = directory.pages.first().ok_or(FormatError::Truncated)?;
        if first.kind != PageKind::Config as u8 {
            return Err(FormatError::Invalid("recording without a configuration"));
        }
        let config = Config::decode(&load(bytes, first)?)?;
        let mut lanes: BTreeMap<u32, Lane> = BTreeMap::new();
        for page in &directory.pages[1..] {
            let Some(kind) = PageKind::from_code(page.kind) else {
                if load(bytes, page)?.header.mandatory {
                    return Err(FormatError::Unsupported(format!("page kind {}", page.kind)));
                }
                continue;
            };
            if kind == PageKind::Lane {
                let lane = Lane {
                    id: page.lane,
                    start: LaneStart::decode(&load(bytes, page)?)?,
                    end: None,
                    code: Vec::new(),
                    chunks: Vec::new(),
                    indexes: Vec::new(),
                    contents: Vec::new(),
                };
                if lanes.insert(page.lane, lane).is_some() {
                    return Err(FormatError::Invalid("lane that starts twice"));
                }
                continue;
            }
            let lane = lanes
                .get_mut(&page.lane)
                .filter(|lane| lane.end.is_none())
                .ok_or(FormatError::Invalid("page outside of its lane"))?;
            match kind {
                PageKind::Code => lane.code.push(*page),
                PageKind::Chunk => {
                    if lane.chunks.last().is_some_and(|last| last.base > page.base) {
                        return Err(FormatError::Invalid("chunks out of order"));
                    }
                    lane.chunks.push(*page);
                }
                PageKind::Index => lane.indexes.push(*page),
                PageKind::Contents => {
                    if lane
                        .contents
                        .last()
                        .is_some_and(|last| last.base >= page.base)
                    {
                        return Err(FormatError::Invalid("contents of memory out of order"));
                    }
                    lane.contents.push(*page);
                }
                PageKind::LaneEnd => lane.end = Some(LaneEnd::decode(&load(bytes, page)?)?),
                _ => return Err(FormatError::Invalid("page in the wrong place")),
            }
        }
        Ok(Self {
            bytes,
            config,
            directory,
            lanes: lanes.into_values().collect(),
        })
    }

    /// Whether every lane was recorded to its end. A recorder that finishes
    /// writes at least one lane.
    pub fn is_complete(&self) -> bool {
        let mut ends = self.lanes.iter().map(|lane| lane.end.as_ref());
        !self.lanes.is_empty() && ends.all(|end| end.is_some_and(|end| end.reason.is_complete()))
    }

    /// The whole file.
    pub(super) fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    pub fn lane(&self, id: u32) -> Option<&Lane> {
        let at = self.lanes.binary_search_by_key(&id, |lane| lane.id).ok()?;
        Some(&self.lanes[at])
    }

    /// The forms of a lane, starting with those of its origin.
    pub fn forms(&self, lane: &Lane) -> Result<Vec<Form>> {
        self.forms_below(lane, usize::MAX, 0)
    }

    fn forms_below(&self, lane: &Lane, limit: usize, depth: usize) -> Result<Vec<Form>> {
        if depth > self.lanes.len() {
            return Err(FormatError::Invalid("lane that is its own origin"));
        }
        let mut forms = match &lane.start.origin {
            Some(origin) => {
                let count = usize::try_from(origin.forms).map_err(|_| FormatError::Truncated)?;
                let parent = self.lane(origin.lane);
                let parent = parent.ok_or(FormatError::Invalid("origin of a lane"))?;
                let forms = self.forms_below(parent, count, depth + 1)?;
                if forms.len() != count {
                    return Err(FormatError::Invalid("origin with too few forms"));
                }
                forms
            }
            None => Vec::new(),
        };
        for page in &lane.code {
            if forms.len() >= limit {
                break;
            }
            if page.base != forms.len() as u64 {
                return Err(FormatError::Invalid("forms out of order"));
            }
            let page = load(self.bytes, page)?;
            forms.extend(form::decode(&page, self.config.architecture.cells)?);
        }
        forms.truncate(limit);
        Ok(forms)
    }

    pub fn chunk(&self, lane: &Lane, chunk: usize) -> Result<Chunk<'a>> {
        let page = lane.chunks.get(chunk);
        let page = page.ok_or(FormatError::Invalid("number of a chunk"))?;
        Chunk::parse(load(self.bytes, page)?, &self.config.architecture)
    }

    /// The index pages of a lane. Chunks that an interrupted recorder has not
    /// indexed are read instead.
    pub fn index(&self, lane: &Lane) -> Result<Vec<Index>> {
        let mut groups = Vec::with_capacity(lane.chunks.len().div_ceil(GROUP));
        let mut next = 0;
        for page in &lane.indexes {
            let index = Index::decode(&load(self.bytes, page)?)?;
            if index.first != next as u64 || next % GROUP != 0 || index.chunks.is_empty() {
                return Err(FormatError::Invalid("index of the wrong chunks"));
            }
            next += index.chunks.len();
            groups.push(index);
        }
        if next > lane.chunks.len() || (next < lane.chunks.len() && next % GROUP != 0) {
            return Err(FormatError::Invalid("index of the wrong chunks"));
        }
        let mut builder = IndexBuilder::new(next as u64);
        let known = match next < lane.chunks.len() {
            true => self.forms(lane)?.len(),
            false => 0,
        };
        for chunk in next..lane.chunks.len() {
            let chunk = self.chunk(lane, chunk)?;
            if chunk.forms.iter().any(|form| *form as usize >= known) {
                return Err(FormatError::Invalid("form that is not defined"));
            }
            builder.add(&chunk.summary()?);
            if builder.is_full() {
                groups.push(builder.finish());
            }
        }
        if !builder.is_empty() {
            groups.push(builder.finish());
        }
        Ok(groups)
    }

    /// Checks every digest and restores every instruction. `progress` gets
    /// the number of restored instructions and returns whether to go on.
    pub fn verify(&self, mut progress: impl FnMut(u64) -> bool) -> Result<()> {
        let mut directory = DirectoryBuilder::default();
        for page in &self.directory.pages {
            directory.add(&load(self.bytes, page)?.header)?;
        }
        if directory.finish().identity != self.directory.identity {
            return Err(FormatError::Invalid("identity of a recording"));
        }
        let mut done = 0;
        for lane in &self.lanes {
            contents::walk(self, lane, |_, _| {})?;
            let forms = self.forms(lane)?;
            let index = self.index(lane)?;
            let mut builder = IndexBuilder::new(0);
            let mut rebuilt = Vec::new();
            let mut base = 0;
            for number in 0..lane.chunks() {
                let chunk = self.chunk(lane, number)?;
                if chunk.base() != base {
                    return Err(FormatError::Invalid(
                        "chunk that does not follow the last one",
                    ));
                }
                base += u64::from(chunk.instructions);
                let mut replay = chunk.replay(&forms, &self.config.architecture)?;
                while replay.step()?.is_some() {}
                let pages = index.get(number / GROUP);
                let covered = replay.used_pages().all(|(page, bits)| {
                    let entry = pages.and_then(|index| index.page(page));
                    entry.is_some_and(|entry| entry.covers(number % GROUP, &bits))
                });
                if !covered {
                    return Err(FormatError::Invalid("index that does not match its chunks"));
                }
                replay.finish()?;
                builder.add(&chunk.summary()?);
                if builder.is_full() {
                    rebuilt.push(builder.finish());
                }
                done += u64::from(chunk.instructions);
                if !progress(done) {
                    return Err(FormatError::Io("the check was cancelled".into()));
                }
            }
            if !builder.is_empty() {
                rebuilt.push(builder.finish());
            }
            let mut pairs = index.iter().zip(&rebuilt);
            if index.len() != rebuilt.len() || !pairs.all(|(own, other)| own.agrees(other)) {
                return Err(FormatError::Invalid("index that does not match its chunks"));
            }
            if let Some(end) = &lane.end {
                let counts = (end.instructions, end.chunks, end.forms);
                if counts != (base, lane.chunks() as u64, forms.len() as u64) {
                    return Err(FormatError::Invalid("lane with the wrong length"));
                }
            }
        }
        Ok(())
    }
}

/// Finds the pages of an unfinished recording. Pages at the end whose
/// contents did not reach the disk are left out.
fn recover(bytes: &[u8]) -> Result<Directory> {
    let scan = |length: u64| {
        Directory::scan(length, |offset, buffer| {
            let start = offset as usize;
            buffer.copy_from_slice(&bytes[start..start + buffer.len()]);
            Ok(())
        })
    };
    let found = scan(bytes.len() as u64)?;
    let intact = |page: &PageRef| !matches!(load(bytes, page), Err(FormatError::Digest { .. }));
    let kept = found
        .pages
        .iter()
        .rposition(intact)
        .map_or(0, |last| last + 1);
    match found.pages.get(kept) {
        Some(torn) => scan(torn.offset),
        None => Ok(found),
    }
}

/// Reads a page and checks its digest.
pub(super) fn load<'a>(bytes: &'a [u8], page: &PageRef) -> Result<Page<'a>> {
    let end = page.offset + page.length;
    let bytes = bytes.get(page.offset as usize..end as usize);
    let bytes = bytes.ok_or(FormatError::Truncated)?;
    Page::verify(bytes).map_err(|error| error.at(page.offset))?;
    let parsed = Page::parse(bytes)?;
    let header = &parsed.header;
    if (header.kind, header.lane, header.base) != (page.kind, page.lane, page.base) {
        return Err(FormatError::Invalid(
            "directory that does not match its pages",
        ));
    }
    Ok(parsed)
}
