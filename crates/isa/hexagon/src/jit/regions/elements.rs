//! Elements of gathers and scatters that have no entry in the page table of the
//! frame, because they cross a page or need the entry of another element.
//!
//! The vCPU translates each of them like the interpreter, whose functions also
//! find the exception of the first one that has one. It reads the elements of a
//! gather before their packet runs and writes those of a scatter behind it, so
//! no memory changes for a packet that does not retire.
use super::accesses::order_accesses;
use super::*;
use crate::memory_access::Target;
use rax_core::error::Error;
use rax_smir::lower::cross::hexagon::region::ElementAccess;
use std::ops::Range;

/// Bytes of one element in RAM.
struct Span {
    address: u32,
    logical: u64,
    /// Host address if the whole page is RAM.
    host: Option<*mut u8>,
    place: Range<usize>,
}

/// Page of plain RAM that an earlier element of the packet has used.
struct Known {
    page: u32,
    logical: u64,
    host: *mut u8,
}

/// Data for a packet that runs again, or what remains to do behind it.
pub(super) enum Elements {
    Loaded(Box<[u8; 128]>),
    Scatter(Scatter),
}

/// Elements that a packet stores behind its other effects.
pub(super) struct Scatter {
    add: bool,
    spans: Vec<Span>,
}

impl Scatter {
    /// Whether the elements are added to memory.
    pub(super) fn adds(&self) -> bool {
        self.add
    }

    /// Logical addresses and sizes of the spans, in the order of the stores.
    pub(super) fn ranges(&self) -> impl Iterator<Item = (u64, usize)> {
        (self.spans.iter()).map(|span| (span.logical, span.place.len()))
    }

    /// The bytes of each span in the source of the scatter.
    pub(super) fn data<'a>(&self, source: &'a [u8; 128]) -> impl Iterator<Item = &'a [u8]> {
        (self.spans.iter()).map(|span| &source[span.place.clone()])
    }
}

impl HexagonVcpu {
    /// Translate the elements of the packet at `at`, whose code has just
    /// stopped at one of them, and read those of a gather. None if the packet
    /// needs the transaction.
    pub(super) fn serve_elements(
        &mut self,
        regions: &Regions,
        at: Position,
    ) -> Option<Result<Elements>> {
        let region = regions.region(at.region);
        let request = region.elements(&regions.space.frame, at.packet)?;
        let located = self.locate_elements(request.access, &request.runs);
        // The access completes, but its packet has an exception behind it.
        if std::mem::take(self.effects.multiple.get_mut()) {
            return None;
        }
        let spans = match located {
            Ok(spans) => spans,
            Err(error) => return Some(Err(error)),
        };
        if request.access != ElementAccess::Load {
            let add = request.access == ElementAccess::Add;
            return Some(Ok(Elements::Scatter(Scatter { add, spans })));
        }
        let mut data = Box::new([0; 128]);
        order_accesses(regions.shared);
        for span in &spans {
            let data = &mut data[span.place.clone()];
            match span.host {
                // SAFETY: `locate_elements` found the whole page in readable
                // RAM, which the vCPU keeps alive.
                Some(host) => unsafe { atomic_ram::read_bytes_relaxed_ptr(host, data) },
                None => self.read_packet_ram(span.logical, data).ok()?,
            }
        }
        order_accesses(regions.shared);
        Some(Ok(Elements::Loaded(data)))
    }

    /// Translate all runs of enabled bytes in their order.
    fn locate_elements(
        &self,
        element: ElementAccess,
        runs: &[(u32, Range<usize>)],
    ) -> Result<Vec<Span>> {
        let mut spans = Vec::with_capacity(runs.len());
        let mut pages: Vec<Known> = Vec::new();
        for (address, place) in runs {
            let (address, bytes) = (*address, place.len());
            let offset = address & (PAGE - 1);
            let page = address - offset;
            if offset as usize + bytes > PAGE as usize {
                self.locate_crossing(element, address, place, &mut spans)?;
                continue;
            }
            let known = pages.iter().rev().find(|known| known.page == page);
            if let Some(known) = known {
                spans.push(Span {
                    address,
                    logical: known.logical + u64::from(offset),
                    host: Some(known.host.wrapping_add(offset as usize)),
                    place: place.clone(),
                });
                continue;
            }
            self.locate_crossing(element, address, place, &mut spans)?;
            let Some(span) = spans.last_mut() else {
                continue;
            };
            let logical = span.logical - u64::from(offset);
            if let Some(host) = self.element_page(logical, element) {
                span.host = Some(host.wrapping_add(offset as usize));
                pages.push(Known {
                    page,
                    logical,
                    host,
                });
            }
        }
        Ok(spans)
    }

    /// Translate one run without knowing its pages, with the checks of the
    /// interpreter.
    fn locate_crossing(
        &self,
        element: ElementAccess,
        address: u32,
        place: &Range<usize>,
        spans: &mut Vec<Span>,
    ) -> Result<()> {
        let mut push = |logical, span: Range<usize>| {
            spans.push(Span {
                address: address.wrapping_add(span.start as u32),
                logical,
                host: None,
                place: place.start + span.start..place.start + span.end,
            });
        };
        if element == ElementAccess::Add {
            let logical = self.rmw_address(address)?;
            self.require_ram_span(logical, place.len())?;
            reservations::preflight_read(&self.mem, logical, place.len())?;
            reservations::preflight_write(&self.mem, logical, place.len())?;
            push(logical, 0..place.len());
            return Ok(());
        }
        let (access, preflight): (_, fn(&_, _, _) -> _) = match element {
            ElementAccess::Load => (MemoryAccessKind::Read, reservations::preflight_read),
            _ => (MemoryAccessKind::Write, reservations::preflight_write),
        };
        let push_checked = |logical, span: Range<usize>| {
            self.require_ram_span(logical, span.len())?;
            preflight(&self.mem, logical, span.len())?;
            push(logical, span);
            Ok(())
        };
        self.mapped_spans(address, place.len(), access, Target::Vector, push_checked)
    }

    /// Store the elements of a packet that has retired. Returns whether the
    /// regions have to look at the memory again before they continue.
    pub(super) fn store_elements(
        &self,
        regions: &mut Regions,
        scatter: &Scatter,
        data: &[u8; 128],
    ) -> Result<bool> {
        let Scatter { add, spans } = scatter;
        let mut changed = false;
        order_accesses(regions.shared);
        for span in spans {
            let data = &data[span.place.clone()];
            match regions.space.frame.host(span.address, PageAccess::Write) {
                Some(host) if !add || !regions.shared => {
                    // SAFETY: The entry permits native stores to this page at
                    // this moment. A span does not leave its page.
                    unsafe { store_directly(host, data, *add) };
                }
                _ if !add => changed |= self.store_bytes(regions, span.logical, data),
                _ => {
                    self.publish_increment(span.logical, data)?;
                    changed = true;
                }
            }
        }
        order_accesses(regions.shared);
        Ok(changed)
    }
}

/// Store bytes, or add them to the element that is there. No other CPU changes
/// it during an addition.
///
/// # Safety
/// The bytes at `host` are in guest RAM that native code may read and write.
pub(super) unsafe fn store_directly(host: *mut u8, data: &[u8], add: bool) {
    if !add {
        // SAFETY: The caller permits the access.
        unsafe { atomic_ram::write_bytes_relaxed_ptr(host, data) };
        return;
    }
    let [mut old, mut addend] = [[0; 4]; 2];
    // SAFETY: The same.
    unsafe { atomic_ram::read_bytes_relaxed_ptr(host, &mut old[..data.len()]) };
    addend[..data.len()].copy_from_slice(data);
    let sum = u32::from_le_bytes(old).wrapping_add(u32::from_le_bytes(addend));
    // SAFETY: The same.
    unsafe { atomic_ram::write_bytes_relaxed_ptr(host, &sum.to_le_bytes()[..data.len()]) };
}
