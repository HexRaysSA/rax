//! Guest memory and stack frames as native code addresses them.

use std::cmp::Reverse;

use rax_model_ebpf::EbpfConfig;
use rax_smir::abi::ebpf::{
    EbpfNativeState, EbpfRegionRow, EbpfRegionTable, EbpfSegmentRow, REGION_ROWS, SEGMENT_ROWS,
    WIDEST_ACCESS,
};
use rax_smir::lower::cross::ebpf::{EbpfFrameWindow, EbpfMemoryModel};
use rax_state::ebpf::MM_INPUT_START;

use super::program::CompiledProgram;
use crate::memory::{HostRegion, MemoryView, SEGMENTS};

const _: () = assert!(SEGMENTS == SEGMENT_ROWS);

/// Largest frame that native code addresses through a window.
const MAX_WINDOW_BYTES: u64 = 1 << 20;

/// Frame sizes whose gaps native code removes. The upper bound keeps the
/// address bits it tests and shifts within one segment.
const GAPPED_FRAME_BYTES: core::ops::RangeInclusive<u64> = WIDEST_ACCESS..=1 << 31;

/// Offsets that can start an access of the widest size in `len` bytes.
fn limit(len: u64) -> u64 {
    len.saturating_sub(WIDEST_ACCESS - 1)
}

/// Whether native code can use the region. Its atomics test the host address
/// for the natural alignment that the guest address needs.
fn is_usable(region: &HostRegion) -> bool {
    let bias = (region.host() as u64).wrapping_sub(region.guest());
    !region.is_empty() && bias % WIDEST_ACCESS == 0
}

/// Segment that contains the first byte of the region.
fn segment(region: &HostRegion) -> Option<usize> {
    let segment = region.guest() >> 32;
    (segment < SEGMENTS as u64).then_some(segment as usize)
}

/// The region with inline checks among several: the largest one.
fn primary<'a>(regions: impl Iterator<Item = &'a HostRegion>) -> Option<&'a HostRegion> {
    regions
        .filter(|region| is_usable(region))
        .max_by_key(|region| region.len())
}

/// The gapped stack of `view` and its frame size, when native code can remove
/// the gaps.
fn usable_gapped_stack(view: &MemoryView) -> Option<(Span, u64)> {
    let (stack, frame_size) = view.gapped_stack.as_ref()?;
    let usable = is_usable(stack)
        && stack.writable()
        && frame_size.is_power_of_two()
        && GAPPED_FRAME_BYTES.contains(frame_size);
    usable.then(|| (Span::of(stack), *frame_size))
}

/// The inline checks for memories like `view`.
fn memory_model(view: &MemoryView) -> EbpfMemoryModel {
    if view.segmented {
        let stack = usable_gapped_stack(view);
        if stack.is_none() && !view.regions.iter().any(is_usable) {
            return EbpfMemoryModel::Opaque;
        }
        return EbpfMemoryModel::Segmented {
            stack_gap: stack.map(|(_, frame_size)| frame_size.trailing_zeros()),
        };
    }
    match primary(view.regions.iter()) {
        Some(region) => EbpfMemoryModel::Flat {
            from_zero: region.guest() == 0,
        },
        None => EbpfMemoryModel::Opaque,
    }
}

/// Frame window that programs with `config` can use in a memory like `view`
/// with inline checks of `model`, before any check of the frame pointer itself.
pub(super) fn frame_window(
    view: &MemoryView,
    model: EbpfMemoryModel,
    config: &EbpfConfig,
) -> Option<EbpfFrameWindow> {
    let step = config.frame_pointer_step();
    let size = config.stack_frame_size;
    if step == 0 || !(WIDEST_ACCESS..=MAX_WINDOW_BYTES).contains(&size) {
        return None;
    }
    let host_step = match (model, usable_gapped_stack(view)) {
        (EbpfMemoryModel::Opaque, _) => return None,
        (_, Some((_, frame_size))) => {
            // Every other frame is a gap, so the backing advances by half.
            if frame_size != size || step != 2 * size {
                return None;
            }
            size as i64
        }
        (_, None) => step as i64,
    };
    Some(EbpfFrameWindow {
        bytes: size as u32,
        host_step,
    })
}

/// A guest range `[guest, guest + len)` at host address `host`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Span {
    guest: u64,
    len: u64,
    host: u64,
}

impl Span {
    fn of(region: &HostRegion) -> Self {
        Self {
            guest: region.guest(),
            len: region.len(),
            host: region.host() as u64,
        }
    }

    fn part(&self, start: u64, end: u64) -> Self {
        Self {
            guest: self.guest.wrapping_add(start),
            len: end - start,
            host: self.host.wrapping_add(start),
        }
    }

    /// Add the parts outside of `code`, given as ascending disjoint ranges.
    fn split(&self, code: &[(u64, u64)], parts: &mut Vec<Self>) {
        let inside = |address: u64| address.saturating_sub(self.guest).min(self.len);
        let mut start = 0;
        for &(code_start, code_end) in code {
            let (code_start, code_end) = (inside(code_start), inside(code_end));
            if code_start < code_end {
                parts.push(self.part(start, code_start));
                start = code_end;
            }
        }
        parts.push(self.part(start, self.len));
        parts.retain(|part| part.len != 0);
    }

    fn holds(&self, part: &Self) -> bool {
        let offset = part.guest.wrapping_sub(self.guest);
        offset <= self.len && part.len <= self.len - offset
    }

    fn row(&self) -> EbpfRegionRow {
        EbpfRegionRow {
            guest_base: self.guest,
            len: self.len,
            host_base: self.host,
        }
    }
}

/// Table of the largest `spans`, and of the ones that start at a row of
/// `segments` whatever their length. The largest one comes first.
fn table(spans: &mut [Span], segments: &[EbpfSegmentRow]) -> EbpfRegionTable {
    let is_primary = |span: &Span| {
        segments
            .iter()
            .any(|row| row.load_limit != 0 && row.guest_base == span.guest)
    };
    spans.sort_by_key(|span| (!is_primary(span), Reverse(span.len)));
    let count = spans.len().min(REGION_ROWS);
    let kept = &mut spans[..count];
    kept.sort_by_key(|span| Reverse(span.len));
    EbpfRegionTable::new(kept.iter().map(Span::row))
}

/// How the current stack frame is reached through a host pointer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Window {
    /// Host address of the lowest byte of the frame.
    pub base: u64,
    /// Lowest and highest base for which the whole frame is accessible.
    pub low: u64,
    pub high: u64,
}

/// Where a memory has its bytes, and the inline checks for it.
#[derive(Debug)]
struct Shape {
    regions: Vec<HostRegion>,
    segmented: bool,
    gapped_stack: Option<(HostRegion, u64)>,
    model: EbpfMemoryModel,
}

impl Shape {
    fn of(view: &MemoryView) -> Self {
        Self {
            regions: view.regions.clone(),
            segmented: view.segmented,
            gapped_stack: view.gapped_stack,
            model: memory_model(view),
        }
    }

    fn describes(&self, view: &MemoryView) -> bool {
        self.regions == view.regions
            && self.segmented == view.segmented
            && self.gapped_stack == view.gapped_stack
    }
}

/// What a layout depends on besides the shape of the memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Inputs {
    /// Version of the compiled program, unless stores never reach it.
    code: Option<u64>,
    direct_stores: bool,
}

/// Addresses for one combination of memory and compiled program.
#[derive(Debug, Default)]
pub(super) struct NativeLayout {
    /// The memory of the last run.
    shape: Option<Shape>,
    /// What the addresses belong to, unless the memory changed since then.
    inputs: Option<Inputs>,
    load: Span,
    store: Span,
    rows: [EbpfSegmentRow; SEGMENT_ROWS],
    load_regions: EbpfRegionTable,
    store_regions: EbpfRegionTable,
    /// Backing and frame size of a gapped stack.
    gapped_stack: Option<(Span, u64)>,
}

impl NativeLayout {
    /// Look at the memory of a run. Returns whether it is where the memory of
    /// the last run was.
    ///
    /// Programs often run once per event on the same memory, so this is the
    /// only comparison of its regions in a run.
    pub fn observe(&mut self, view: &MemoryView) -> bool {
        let shape = self.shape.as_ref();
        if shape.is_some_and(|shape| shape.describes(view)) {
            return true;
        }
        self.shape = Some(Shape::of(view));
        self.inputs = None;
        false
    }

    /// The inline checks for the memory that [`Self::observe`] saw last.
    pub fn model(&self) -> EbpfMemoryModel {
        let shape = self.shape.as_ref();
        shape.map_or(EbpfMemoryModel::Opaque, |shape| shape.model)
    }

    /// Make this the layout of `view`, which [`Self::observe`] saw last, for
    /// the code of `program`. Stores never reach that code directly, and
    /// without `direct_stores` nothing else. Returns whether the layout
    /// changed.
    pub fn update(
        &mut self,
        view: &MemoryView,
        program: &CompiledProgram,
        direct_stores: bool,
    ) -> bool {
        let inputs = Inputs {
            code: view.text.is_none().then(|| program.version()),
            direct_stores,
        };
        if self.inputs == Some(inputs) {
            return false;
        }
        let addresses = Self::new(view, program.writable_ranges(view), direct_stores);
        *self = Self {
            shape: self.shape.take(),
            inputs: Some(inputs),
            ..addresses
        };
        true
    }

    fn new(view: &MemoryView, code: &[(u64, u64)], direct_stores: bool) -> Self {
        let mut loads = Vec::new();
        let mut stores = Vec::new();
        for region in view.regions.iter().filter(|region| is_usable(region)) {
            let span = Span::of(region);
            loads.push(span);
            if direct_stores && region.writable() {
                span.split(code, &mut stores);
            }
        }
        let mut layout = Self {
            gapped_stack: usable_gapped_stack(view).filter(|_| direct_stores),
            ..Self::default()
        };
        if view.segmented {
            layout.set_segments(view, &stores);
        } else if let Some(region) = primary(view.regions.iter()) {
            layout.load = Span::of(region);
            layout.store = stores
                .iter()
                .filter(|part| layout.load.holds(part))
                .max_by_key(|part| part.len)
                .copied()
                .unwrap_or_default();
        }
        layout.load_regions = table(&mut loads, &layout.rows);
        layout.store_regions = table(&mut stores, &layout.rows);
        layout
    }

    fn set_segments(&mut self, view: &MemoryView, stores: &[Span]) {
        for (index, row) in self.rows.iter_mut().enumerate() {
            let regions = view.regions.iter();
            let Some(region) = primary(regions.filter(|region| segment(region) == Some(index)))
            else {
                continue;
            };
            // Both directions share the base of the row.
            let store = stores
                .iter()
                .find(|part| part.guest == region.guest())
                .map_or(0, |part| limit(part.len));
            *row = EbpfSegmentRow {
                guest_base: region.guest(),
                load_limit: limit(region.len()),
                store_limit: store,
                host_base: region.host() as u64,
            };
        }
    }

    /// Window of the frame below `frame_pointer`, when stores can reach all of
    /// it directly.
    pub fn window(&self, frame_pointer: u64, bytes: u32) -> Option<Window> {
        let bytes = u64::from(bytes);
        let lowest = frame_pointer.wrapping_sub(bytes);
        if let Some((stack, frame_size)) = self.gapped_stack {
            let offset = lowest.wrapping_sub(stack.guest);
            if offset % (2 * frame_size) != 0 {
                return None;
            }
            return window_in(&stack.row(), offset / 2, bytes);
        }
        self.store_regions
            .rows
            .iter()
            .find_map(|row| window_in(row, lowest.wrapping_sub(row.guest_base), bytes))
    }

    /// Write the memory fields of `state`.
    pub fn install(&self, state: &mut EbpfNativeState) {
        state.load_base = self.load.guest;
        state.load_limit = limit(self.load.len);
        state.host_bias = self.load.host.wrapping_sub(self.load.guest);
        state.store_base = self.store.guest;
        state.store_limit = limit(self.store.len);
        state.segments = self.rows;
        state.recent.iter_mut().for_each(|row| self.renew(row));
        let stack = self
            .gapped_stack
            .map_or(Span::default(), |(stack, _)| stack);
        state.stack_base = stack.guest;
        state.stack_limit = limit(stack.len);
        state.stack_host = stack.host;
        state.load_regions = self.load_regions;
        state.store_regions = self.store_regions;
    }

    /// Make a recent row of an earlier layout one of this layout. An access
    /// mostly stays in its segment when a program runs on another memory, and
    /// most accesses that are not to the stack are to the input.
    fn renew(&self, recent: &mut EbpfSegmentRow) {
        const INPUT: usize = (MM_INPUT_START >> 32) as usize;
        let is_mapped = |row: &&EbpfSegmentRow| row.load_limit != 0;
        let segment = Some(&*recent)
            .filter(is_mapped)
            .map(|row| (row.guest_base >> 32) as usize);
        let row = segment.and_then(|segment| self.rows.get(segment));
        *recent = *row.filter(is_mapped).unwrap_or(&self.rows[INPUT]);
    }
}

/// Window of the frame at `offset` in a region.
fn window_in(row: &EbpfRegionRow, offset: u64, bytes: u64) -> Option<Window> {
    let last = row.len.checked_sub(bytes)?;
    (offset <= last).then(|| Window {
        base: row.host_base.wrapping_add(offset),
        low: row.host_base,
        high: row.host_base.wrapping_add(last),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::FixedText;
    use rax_model_ebpf::SbpfVersion;
    use rax_state::ebpf::{MM_HEAP_START, MM_STACK_START};

    /// Region with a made-up host address; the tests never access it.
    fn region(guest: u64, len: u64, host: u64, writable: bool) -> HostRegion {
        // SAFETY: nothing dereferences the address.
        unsafe { HostRegion::new(guest, len, host as *mut u8, writable) }
    }

    fn flat(regions: &[HostRegion]) -> MemoryView {
        MemoryView {
            regions: regions.to_vec(),
            ..MemoryView::default()
        }
    }

    fn segments(regions: &[HostRegion]) -> MemoryView {
        MemoryView {
            segmented: true,
            ..flat(regions)
        }
    }

    fn frame_window(view: &MemoryView, config: &EbpfConfig) -> Option<EbpfFrameWindow> {
        super::frame_window(view, memory_model(view), config)
    }

    fn used(table: &EbpfRegionTable) -> Vec<(u64, u64, u64)> {
        let rows = table.rows.iter().filter(|row| row.len != 0);
        rows.map(|row| (row.guest_base, row.len, row.host_base))
            .collect()
    }

    #[test]
    fn stores_avoid_the_code_in_flat_memory() {
        let view = flat(&[region(0x1000, 0x10000, 0x7000_0000, true)]);
        let empty = NativeLayout::new(&view, &[], true);
        assert_eq!(empty.store, empty.load);
        let code = [(0x1100, 0x1200), (0x1400, 0x1500)];
        let split = NativeLayout::new(&view, &code, true);
        assert_eq!((split.store.guest, split.store.len), (0x1500, 0xfb00));
        assert_eq!(split.store.host, 0x7000_0500);
        let expected = [
            (0x1500, 0xfb00, 0x7000_0500),
            (0x1200, 0x200, 0x7000_0200),
            (0x1000, 0x100, 0x7000_0000),
        ];
        assert_eq!(used(&split.store_regions), expected);
        assert_eq!(used(&split.load_regions), [(0x1000, 0x10000, 0x7000_0000)]);
        let outside = NativeLayout::new(&view, &[(0, 0x1000), (0x20000, 0x20008)], true);
        assert_eq!(outside.store, outside.load);
        let whole = NativeLayout::new(&view, &[(0, 0x20000)], true);
        assert_eq!(whole.store, Span::default());
        assert_eq!(
            memory_model(&view),
            EbpfMemoryModel::Flat { from_zero: false }
        );
    }

    #[test]
    fn every_region_has_a_row() {
        let view = flat(&[
            region(0, 0x1000, 0x7000_0000, true),
            region(0x10000, 0x4000, 0x7100_0000, true),
            region(0x20000, 0x2000, 0x7200_0000, false),
            // The host address has another alignment than the guest address.
            region(0x30001, 0x8000, 0x7300_0000, true),
        ]);
        let model = EbpfMemoryModel::Flat { from_zero: false };
        assert_eq!(memory_model(&view), model);
        let layout = NativeLayout::new(&view, &[(0, 0x100)], true);
        assert_eq!((layout.load.guest, layout.load.len), (0x10000, 0x4000));
        assert_eq!(layout.store, layout.load);
        let large = (0x10000, 0x4000, 0x7100_0000);
        let constant = (0x20000, 0x2000, 0x7200_0000);
        let small = (0, 0x1000, 0x7000_0000);
        assert_eq!(used(&layout.load_regions), [large, constant, small]);
        let after_code = (0x100, 0xf00, 0x7000_0100);
        assert_eq!(used(&layout.store_regions), [large, after_code]);

        let observed = NativeLayout::new(&view, &[], false);
        assert_eq!(observed.store, Span::default());
        assert_eq!(observed.store_regions.bytes, 0);
        assert_eq!(observed.load_regions, layout.load_regions);
    }

    #[test]
    fn unusable_views_fall_back_to_callbacks() {
        let skewed = flat(&[region(0x1001, 0x1000, 0x7000_0000, true)]);
        for view in [skewed, flat(&[]), segments(&[])] {
            assert_eq!(memory_model(&view), EbpfMemoryModel::Opaque);
            assert_eq!(frame_window(&view, &EbpfConfig::default()), None);
        }
    }

    #[test]
    fn short_regions_have_no_direct_offsets() {
        assert_eq!((limit(0), limit(7), limit(8), limit(4096)), (0, 0, 1, 4089));
    }

    #[test]
    fn windows_cover_whole_frames_only() {
        let config = EbpfConfig::default();
        let view = flat(&[
            region(0, 0x10000, 0x7000_0000, true),
            region(0x40000, 0x2000, 0x7100_0000, true),
        ]);
        let window = frame_window(&view, &config).unwrap();
        assert_eq!((window.bytes, window.host_step), (4096, -4096));
        // The program is in the middle, and frames fit on both sides of it.
        let layout = NativeLayout::new(&view, &[(0x4000, 0x4100)], true);
        let above = layout.window(0x8000, 4096).unwrap();
        assert_eq!(above.base, 0x7000_7000);
        assert_eq!((above.low, above.high), (0x7000_4100, 0x7000_f000));
        let below = layout.window(0x4000, 4096).unwrap();
        assert_eq!(below.base, 0x7000_3000);
        assert_eq!((below.low, below.high), (0x7000_0000, 0x7000_3000));
        assert_eq!(layout.window(0x41000, 4096).unwrap().base, 0x7100_0000);
        assert_eq!(layout.window(0x5100, 4096).unwrap().base, 0x7000_4100);
        for outside in [0x4001, 0x50ff, 0x10001, 0x42001, 0, u64::MAX] {
            assert_eq!(layout.window(outside, 4096), None, "{outside:#x}");
        }
        let observed = NativeLayout::new(&view, &[], false);
        assert_eq!(observed.window(0x8000, 4096), None);
    }

    #[test]
    fn gapped_windows_need_an_aligned_mapped_frame() {
        let stack = region(MM_STACK_START, 0x4000, 0x7000_0000, true);
        let view = MemoryView {
            gapped_stack: Some((stack, 0x1000)),
            ..segments(&[region(MM_HEAP_START, 0x1000, 0x6000_0000, true)])
        };
        let layout = NativeLayout::new(&view, &[], true);
        let model = EbpfMemoryModel::Segmented {
            stack_gap: Some(12),
        };
        assert_eq!(memory_model(&view), model);
        let gapped = EbpfConfig::solana(SbpfVersion::V0);
        let window = frame_window(&view, &gapped).unwrap();
        assert_eq!((window.bytes, window.host_step), (0x1000, 0x1000));
        for (offset, base) in [(0x1000, 0), (0x3000, 0x1000), (0x7000, 0x3000)] {
            let found = layout.window(MM_STACK_START + offset, 0x1000).unwrap();
            assert_eq!(found.base, 0x7000_0000 + base);
        }
        for outside in [0, 0x2000, 0x1008, 0x9000] {
            assert_eq!(layout.window(MM_STACK_START + outside, 0x1000), None);
        }
        // Contiguous frames would alternate between mapped and gap frames.
        let contiguous = EbpfConfig {
            enable_stack_frame_gaps: false,
            ..gapped
        };
        assert_eq!(frame_window(&view, &contiguous), None);
        // The program moves the frame pointer itself in V1 and V2.
        let manual = EbpfConfig::solana(SbpfVersion::V1);
        assert_eq!(frame_window(&view, &manual), None);
    }

    #[test]
    fn segments_keep_direct_stores_apart_from_the_code() {
        let mut view = segments(&[
            region(MM_STACK_START, 0x2000, 0x7000_0000, true),
            region(MM_HEAP_START, 0x1000, 0x6000_0000, true),
            region(MM_HEAP_START + 0x8000, 0x100, 0x5000_0000, true),
        ]);
        let code = [(MM_HEAP_START + 0x800, MM_HEAP_START + 0x810)];
        let layout = NativeLayout::new(&view, &code, true);
        let limits = |row: &EbpfSegmentRow| (row.load_limit, row.store_limit);
        assert_eq!(limits(&layout.rows[2]), (0x1ff9, 0x1ff9));
        assert_eq!(limits(&layout.rows[3]), (0xff9, 0x7f9));
        let expected = [
            (MM_STACK_START, 0x2000, 0x7000_0000),
            (MM_HEAP_START, 0x800, 0x6000_0000),
            (MM_HEAP_START + 0x810, 0x7f0, 0x6000_0810),
            (MM_HEAP_START + 0x8000, 0x100, 0x5000_0000),
        ];
        assert_eq!(used(&layout.store_regions), expected);
        assert!(layout.window(MM_STACK_START + 0x1000, 0x1000).is_some());
        assert!(layout.window(MM_HEAP_START + 0x1000, 0x1000).is_none());

        let mut layout = NativeLayout::default();
        let mut program = CompiledProgram::default();
        assert!(!layout.observe(&view));
        assert!(layout.update(&view, &program, true));
        assert!(!layout.update(&view, &program, true));
        program.clear();
        assert!(layout.update(&view, &program, true));
        view.text = Some(FixedText::new());
        assert!(layout.observe(&view));
        assert!(layout.update(&view, &program, true));
        assert_eq!(layout.rows[3].store_limit, 0xff9);
        program.clear();
        assert!(!layout.update(&view, &program, true));
        assert!(layout.update(&view, &program, false));
        assert_eq!(layout.rows[3].store_limit, 0);
    }

    /// The table has the ranges that rows of the segments start with, and
    /// beside them the largest ones.
    #[test]
    fn a_full_table_keeps_the_segments() {
        let heap = region(MM_HEAP_START, 0x10, 0x6000_0000, true);
        let accounts: Vec<HostRegion> = (0..20)
            .map(|index| {
                let offset = index * 0x1_0000;
                let len = 0x1000 - 8 * index;
                region(MM_INPUT_START + offset, len, 0x7000_0000 + offset, true)
            })
            .collect();
        let view = segments(&[&[heap], &accounts[..]].concat());
        let layout = NativeLayout::new(&view, &[], true);
        let row = |region: &HostRegion| (region.guest(), region.len(), region.host() as u64);
        let mut expected: Vec<_> = accounts[..REGION_ROWS - 1].iter().map(row).collect();
        expected.push(row(&heap));
        assert_eq!(used(&layout.load_regions), expected);
        assert_eq!(used(&layout.store_regions), expected);
    }

    #[test]
    fn recent_rows_become_rows_of_the_layout() {
        let input = region(MM_INPUT_START, 0x100, 0x5000_0000, false);
        let heap = region(MM_HEAP_START, 0x200, 0x6000_0000, true);
        let layout = NativeLayout::new(&segments(&[input, heap]), &[], true);
        let earlier = |guest_base, load_limit| EbpfSegmentRow {
            guest_base,
            load_limit,
            store_limit: load_limit,
            host_base: 0x4000_0000,
        };
        let renewed = |mut row: EbpfSegmentRow| {
            layout.renew(&mut row);
            (row.guest_base, row.load_limit, row.store_limit)
        };
        let input = (MM_INPUT_START, 0xf9, 0);
        let heap = (MM_HEAP_START, 0x1f9, 0x1f9);
        assert_eq!(renewed(earlier(MM_INPUT_START + 0x1000, 0x1000)), input);
        assert_eq!(renewed(earlier(MM_HEAP_START + 0x1000, 0x1000)), heap);
        // The segment has no region any more, or never had one.
        assert_eq!(renewed(earlier(MM_STACK_START, 0x1000)), input);
        assert_eq!(renewed(earlier(u64::MAX - 0xffff, 0x1000)), input);
        assert_eq!(renewed(EbpfSegmentRow::default()), input);
    }

    /// Everything about the memory except its text belongs to the shape.
    #[test]
    fn a_layout_follows_every_change_of_the_memory() {
        let stack = region(MM_STACK_START, 0x4000, 0x7000_0000, true);
        let heap = |guest, len, host, writable| {
            [
                region(MM_HEAP_START, 0x100, 0x5000_0000, true),
                region(guest, len, host, writable),
            ]
        };
        const HEAP: u64 = MM_HEAP_START + 0x1000;
        let first = segments(&heap(HEAP, 0x1000, 0x6000_0000, true));
        let views = [
            first.clone(),
            segments(&heap(HEAP + 8, 0x1000, 0x6000_0000, true)),
            segments(&heap(HEAP, 0x1008, 0x6000_0000, true)),
            segments(&heap(HEAP, 0x1000, 0x6000_0008, true)),
            segments(&heap(HEAP, 0x1000, 0x6000_0000, false)),
            segments(&first.regions[..1]),
            flat(&first.regions),
            MemoryView {
                gapped_stack: Some((stack, 0x1000)),
                ..first.clone()
            },
            MemoryView {
                gapped_stack: Some((stack, 0x2000)),
                ..first.clone()
            },
            segments(&[]),
        ];
        let program = CompiledProgram::default();
        for before in &views {
            for after in &views {
                let mut layout = NativeLayout::default();
                assert_eq!(layout.model(), EbpfMemoryModel::Opaque);
                assert!(!layout.observe(before));
                assert!(layout.update(before, &program, true));
                assert!(layout.observe(before));
                assert!(!layout.update(before, &program, true));

                let same = std::ptr::eq(before, after);
                assert_eq!(layout.observe(after), same);
                assert_eq!(layout.model(), memory_model(after));
                assert_eq!(layout.update(after, &program, true), !same);
                let expected = NativeLayout::new(after, &[], true);
                assert_eq!(layout.rows, expected.rows);
                assert_eq!(layout.store_regions, expected.store_regions);
                assert_eq!(layout.gapped_stack, expected.gapped_stack);
            }
        }
    }
}
