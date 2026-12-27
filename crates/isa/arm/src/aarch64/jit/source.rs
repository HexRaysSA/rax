//! The guest code that a native region is compiled from.
//!
//! A region may contain instructions of several pages. It keeps a copy of the
//! words between the first and the last instruction that it uses in each page,
//! with the physical page they came from. Both identify the code: a write or
//! cache maintenance names the physical page, and a mapping change is harmless
//! while every page still maps to the same frame.

use super::*;

/// Pages that one region may take instructions from.
const REGION_PAGES: usize = 4;
const PAGE_BYTES: usize = 4096;

/// Consecutive instructions of one page.
pub(crate) struct SourceSpan {
    /// Virtual address of the first instruction.
    start: u64,
    physical_page: u64,
    /// The GP attribute of the page, which the branch type of its `BR`
    /// instructions depends on.
    guarded: bool,
    bytes: Box<[u8]>,
}

impl SourceSpan {
    fn virtual_page(&self) -> u64 {
        self.start & !0xfff
    }

    fn end(&self) -> u64 {
        self.start.saturating_add(self.bytes.len() as u64)
    }
}

/// All instructions of one region, at most one span per page.
pub(crate) struct RegionSource(Vec<SourceSpan>);

impl RegionSource {
    /// The physical pages that the instructions were read from.
    pub(super) fn physical_pages(&self) -> impl Iterator<Item = u64> + '_ {
        self.0.iter().map(|span| span.physical_page)
    }

    /// Whether every instruction lies in `low..high`.
    pub(super) fn is_within(&self, low: u64, high: u64) -> bool {
        self.0
            .iter()
            .all(|span| low <= span.start && span.end() <= high)
    }

    /// Size of the copied guest code.
    pub(super) fn byte_count(&self) -> usize {
        self.0.iter().map(|span| span.bytes.len()).sum()
    }
}

struct LoadedPage {
    physical_page: u64,
    guarded: bool,
    bytes: Box<[u8; PAGE_BYTES]>,
    /// Offsets of the first instruction used and of the end of the last one.
    used: Option<(usize, usize)>,
}

/// Reads instructions from plain RAM and remembers which ones a region uses.
pub(super) struct SourceReader<'a> {
    cpu: &'a AArch64Cpu,
    /// Virtual pages in the order of their first use. `None` marks a page that
    /// native code cannot come from.
    pages: Vec<(u64, Option<LoadedPage>)>,
}

impl<'a> SourceReader<'a> {
    pub(super) fn new(cpu: &'a AArch64Cpu) -> Self {
        Self {
            cpu,
            pages: Vec::with_capacity(REGION_PAGES),
        }
    }

    /// Copy the page at `virtual_page` if it maps to plain executable RAM.
    fn load(&self, virtual_page: u64) -> Option<LoadedPage> {
        let (address, guarded) = self.cpu.jit_code_page(virtual_page)?;
        let physical_page = address & !0xfff;
        self.cpu.memory.jit_code_page_host_ptr(physical_page)?;
        let mut bytes = Box::new([0; PAGE_BYTES]);
        self.cpu
            .memory
            .jit_ram_snapshot(physical_page, &mut bytes[..])
            .then_some(LoadedPage {
                physical_page,
                guarded,
                bytes,
                used: None,
            })
    }

    fn page(&mut self, virtual_page: u64) -> Option<&mut LoadedPage> {
        let index = match self
            .pages
            .iter()
            .position(|&(page, _)| page == virtual_page)
        {
            Some(index) => index,
            None if self.pages.len() == REGION_PAGES => return None,
            None => {
                self.pages.push((virtual_page, self.load(virtual_page)));
                self.pages.len() - 1
            }
        };
        self.pages[index].1.as_mut()
    }

    /// Whether the region may contain the instruction at `pc`.
    pub(super) fn covers(&mut self, pc: u64) -> bool {
        let in_bounds = self
            .cpu
            .pc_bounds
            .is_none_or(|(low, high)| low <= pc && pc.saturating_add(4) <= high);
        pc & 3 == 0 && in_bounds && self.page(pc & !0xfff).is_some()
    }

    /// The instruction at `pc`, which becomes part of the region.
    pub(super) fn take(&mut self, pc: u64) -> Option<u32> {
        if !self.covers(pc) {
            return None;
        }
        let page = self.page(pc & !0xfff)?;
        let offset = (pc & 0xfff) as usize;
        let end = offset + 4;
        let (first, last) = page.used.unwrap_or((offset, end));
        page.used = Some((first.min(offset), last.max(end)));
        let word = page.bytes[offset..end].try_into().ok()?;
        Some(u32::from_le_bytes(word))
    }

    pub(super) fn finish(self) -> RegionSource {
        let spans = self.pages.into_iter().filter_map(|(virtual_page, page)| {
            let page = page?;
            let (first, end) = page.used?;
            Some(SourceSpan {
                start: virtual_page + first as u64,
                physical_page: page.physical_page,
                guarded: page.guarded,
                bytes: page.bytes[first..end].into(),
            })
        });
        RegionSource(spans.collect())
    }
}

impl AArch64Cpu {
    /// The physical address of the instruction page at `virtual_page`, and
    /// whether the page is guarded. The caller may rely on both until
    /// `Aarch64JitState::mapping_generation` changes.
    pub(super) fn jit_code_page(&self, virtual_page: u64) -> Option<(u64, bool)> {
        let privileged = self.current_el > 0;
        let (mapping, size) = self
            .translate_address_span(virtual_page, false, true, privileged)
            .ok()?;
        self.jit.note_mapping(virtual_page, &mapping, size);
        self.jit.note_code_page(virtual_page);
        Some((mapping.pa, mapping.gp))
    }

    /// Whether every page of `source` still maps to the frame it was read from
    /// and, with `verify_bytes`, still holds the same instructions.
    pub(super) fn jit_source_is_current(&self, source: &RegionSource, verify_bytes: bool) -> bool {
        source.0.iter().all(|span| {
            let mapped = self.jit_code_page(span.virtual_page());
            if mapped != Some((span.physical_page, span.guarded)) {
                return false;
            }
            if !verify_bytes {
                return true;
            }
            let Some(page) = self.memory.jit_code_page_host_ptr(span.physical_page) else {
                return false;
            };
            let offset = (span.start & 0xfff) as usize;
            // SAFETY: `jit_code_page_host_ptr` returns a readable 4 KiB page of
            // guest RAM, and a span never leaves its page. Another guest thread
            // may write the page at the same time; the comparison then sees old
            // or new bytes, as an instruction fetch would.
            let live = unsafe { std::slice::from_raw_parts(page.add(offset), span.bytes.len()) };
            live == &span.bytes[..]
        })
    }
}
