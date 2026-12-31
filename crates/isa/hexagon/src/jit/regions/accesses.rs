//! Accesses that the vCPU does for a packet that runs alone.
//!
//! The page table of the frame has no entry for an access that crosses a page,
//! or for stores that somebody has to learn of: those to pages with code, page
//! tables or reserved bytes, and those to a page that cannot be read, because
//! an entry for stores also permits the load of a memory operation.
//!
//! The vCPU translates such an access like the interpreter, whose functions
//! also find its exception. It copies the memory of a load or of a memory
//! operation into the frame before the packet runs, and stores what the packet
//! left in its copy behind it. No memory changes for a packet that does not
//! retire. If no other CPU or thread of the core uses the memory and a store
//! changes neither a compiled instruction nor a word of a page table that a
//! translation was made from, nobody has to learn of it, and the regions
//! continue at once.
use super::*;
use crate::memory_access::{Target, vector_store_runs};
use rax_contracts::VCpu;
use std::ops::{Range, RangeInclusive};
use std::sync::atomic::{Ordering, fence};

/// Bytes between the copies of two accesses.
const COPY: usize = 128;

/// Bytes of an access in one page of RAM.
struct Span {
    logical: u64,
    place: Range<usize>,
}

/// Access of a packet that runs alone.
pub(super) struct Access {
    /// First byte of its copy (`RegionFrame::lend_copy`).
    copy: usize,
    /// None for a load.
    store: Option<Store>,
    spans: Vec<Span>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Store {
    /// The packet leaves all bytes in its copy.
    Whole,
    /// Vector, whose disabled bytes are not stored.
    Enabled,
    /// Store-conditional instruction. The packet changes the memory itself.
    Direct,
}

/// Copy of a store behind its packet, with one bit for each stored byte.
pub(super) struct StoredCopy {
    data: [u8; 128],
    enabled: u128,
}

/// Bytes of a page that a packet may have changed.
struct Written {
    /// Host address of the page.
    page: usize,
    first: usize,
    bytes: usize,
}

impl Written {
    fn new(host: *mut u8, bytes: usize) -> Self {
        let first = host as usize % PAGE as usize;
        Self {
            page: host as usize - first,
            first,
            bytes,
        }
    }

    fn words(&self) -> RangeInclusive<usize> {
        self.first / 4..=(self.first + self.bytes - 1) / 4
    }
}

impl Access {
    fn ranges(&self) -> impl Iterator<Item = (u64, usize)> {
        (self.spans.iter()).map(|span| (span.logical, span.place.len()))
    }

    fn overlaps(&self, other: &Self) -> bool {
        self.ranges().any(|(first, bytes)| {
            (other.ranges()).any(|(start, length)| {
                first < start + length as u64 && start < first + bytes as u64
            })
        })
    }

    /// What the packet left in the copy of a store.
    pub(super) fn copy(&self, frame: &RegionFrame) -> Option<StoredCopy> {
        let enabled = match self.store? {
            Store::Whole => u128::MAX,
            Store::Enabled => frame.stored_bytes(),
            Store::Direct => return None,
        };
        Some(StoredCopy {
            data: frame.copy(self.copy),
            enabled,
        })
    }

    /// Logical address and data of each run of stored bytes.
    pub(super) fn stores<'a>(
        &'a self,
        copy: &'a StoredCopy,
    ) -> impl Iterator<Item = (u64, &'a [u8])> {
        self.spans.iter().flat_map(move |Span { logical, place }| {
            let bytes = copy.enabled >> place.start & u128::MAX >> (128 - place.len());
            vector_store_runs(bytes).map(move |run| {
                let data = &copy.data[place.start + run.start..place.start + run.end];
                (logical + run.start as u64, data)
            })
        })
    }

    /// Bytes that the packet itself stores to memory.
    pub(super) fn direct(&self) -> Option<(u64, usize)> {
        let first = self.ranges().next()?;
        (self.store == Some(Store::Direct)).then_some(first)
    }

    /// Whether it stores to a page with code or page tables.
    pub(super) fn is_marked(&self, cpu: &HexagonVcpu, regions: &Regions) -> bool {
        self.store.is_some()
            && self.ranges().any(|(logical, bytes)| {
                atomic_ram::contiguous_host_ptr(&cpu.mem, logical, bytes)
                    .is_some_and(|host| regions.watched(host as usize & !(PAGE as usize - 1)))
            })
    }
}

impl Regions {
    /// Whether compiled code or a translation of any space depends on one of
    /// the bytes.
    fn depends_on(&mut self, written: &Written) -> bool {
        let code = self.pages.get(&written.page);
        code.is_some_and(|page| written.words().any(|index| page.has_code(index)))
            || self
                .spaces()
                .any(|space| space.has_descriptors(written.page, written.words()))
    }

    /// Report bytes that were stored without the monitor, while no other CPU
    /// uses the memory. Returns whether something depends on them.
    fn report(&mut self, host: *mut u8, bytes: usize) -> bool {
        let written = Written::new(host, bytes);
        if self.depends_on(&written) {
            // The own regions look at the count in the next refresh.
            (self.directory).notify_write_host(host as usize, bytes, None);
            return true;
        }
        // The other places that cached something of the page can keep it. The
        // next region of the page has to be compared with new contents.
        if let Some(page) = self.pages.get_mut(&written.page) {
            page.forget_contents();
        }
        false
    }
}

impl HexagonVcpu {
    /// Translate an access with the checks of the interpreter, and pass each
    /// part of it in one mapping on.
    pub(super) fn translate_access(
        &self,
        address: u32,
        probe: Probe,
        mut apply: impl FnMut(u64, Range<usize>),
    ) -> Result<()> {
        let access = match probe.access {
            PageAccess::Read | PageAccess::Locked => MemoryAccessKind::Read,
            PageAccess::Write => MemoryAccessKind::Write,
        };
        if address & probe.low_bits() != 0 {
            return Err(Error::AlignmentFault {
                pc: self.regs.pc().into(),
                address: address.into(),
                alignment: probe.bytes,
                access,
            });
        }
        let bytes = probe.bytes as usize;
        let mut pass = |logical, place: Range<usize>| {
            self.require_ram_span(logical, place.len())?;
            if access == MemoryAccessKind::Read || probe.purpose == Purpose::Modify {
                reservations::preflight_read(&self.mem, logical, place.len())?;
            }
            if access == MemoryAccessKind::Write {
                reservations::preflight_write(&self.mem, logical, place.len())?;
            }
            apply(logical, place);
            Ok(())
        };
        let width = match probe.bytes {
            1 => MemWidth::Byte,
            2 => MemWidth::Half,
            4 => MemWidth::Word,
            _ => MemWidth::Double,
        };
        let logical = match probe.purpose {
            Purpose::Scalar => self.scalar_address(address, access, width)?,
            Purpose::Bytes | Purpose::ZeroLine => self.logical_address(address, access)?,
            Purpose::Modify => self.modify_address(address, Some(width))?,
            Purpose::Exclusive => self.exclusive_address(address, access)?,
            Purpose::Line | Purpose::GatheredLine | Purpose::Element => {
                let target = if probe.purpose == Purpose::GatheredLine {
                    Target::Indexed
                } else {
                    Target::Vector
                };
                return self.mapped_spans(address, bytes, access, target, pass);
            }
        };
        pass(logical, 0..bytes)
    }

    /// Do the access at `address` for the packet that has just stopped at it.
    /// `earlier` ones precede it in the packet. None if the packet needs the
    /// transaction.
    pub(super) fn serve_access(
        &mut self,
        regions: &mut Regions,
        address: u32,
        probe: Probe,
        earlier: &[Access],
    ) -> Option<Result<Access>> {
        let mut spans = Vec::with_capacity(2);
        let located = self.translate_access(address, probe, |mut logical, place| {
            let (mut start, end) = (place.start, place.end);
            while start < end {
                let rest = PAGE as usize - (logical % u64::from(PAGE)) as usize;
                let next = end.min(start + rest);
                spans.push(Span {
                    logical,
                    place: start..next,
                });
                logical += (next - start) as u64;
                start = next;
            }
        });
        // The access completes, but its packet has an exception behind it.
        if std::mem::take(self.effects.multiple.get_mut()) {
            return None;
        }
        if let Err(error) = located {
            return Some(Err(error));
        }
        let store = match (probe.access, probe.purpose) {
            (PageAccess::Read | PageAccess::Locked, _) => None,
            (_, Purpose::Exclusive) => Some(Store::Direct),
            (_, Purpose::Line | Purpose::GatheredLine) => Some(Store::Enabled),
            _ => Some(Store::Whole),
        };
        let mut access = Access {
            copy: usize::from(probe.slot) * COPY,
            store,
            spans,
        };
        // Native code compares the addresses of a load and of the store in front
        // of it, whose value it has. Their copies therefore lie like the bytes
        // in memory.
        if store.is_none() {
            let is_stored = |other: &&Access| other.store.is_some() && other.overlaps(&access);
            if let Some(other) = earlier.iter().find(is_stored) {
                access.copy = other.copy / COPY * COPY;
            }
        }
        if probe.bytes < 8 {
            access.copy += address as usize % 8;
        }
        let frame = &mut regions.space.frame;
        if store == Some(Store::Direct) {
            let (logical, bytes) = access.ranges().next()?;
            let host = atomic_ram::contiguous_host_ptr(&self.mem, logical, bytes)?;
            if regions.shared || !self.permits_direct_stores(host as usize, false) {
                return None;
            }
            // SAFETY: `translate_access` found the bytes in writable RAM, which
            // the vCPU keeps alive. No other CPU uses it.
            unsafe { frame.lend_memory(probe.slot, host) };
            return Some(Ok(access));
        }
        let mut data = [0; 128];
        if store.is_none() || probe.purpose == Purpose::Modify {
            order_accesses(regions.shared);
            for span in &access.spans {
                self.read_packet_ram(span.logical, &mut data[span.place.clone()])
                    .ok()?;
            }
            order_accesses(regions.shared);
        }
        frame.lend_copy(probe.slot, access.copy, &data[..probe.bytes as usize]);
        Some(Ok(access))
    }

    /// Store what a packet that has retired left in its copies, in the order of
    /// its stores. Returns whether the regions have to look at the memory
    /// again before they continue.
    pub(super) fn store_accesses(&self, regions: &mut Regions, accesses: &[Access]) -> bool {
        if accesses.iter().all(|access| access.store.is_none()) {
            return false;
        }
        let mut changed = false;
        order_accesses(regions.shared);
        for access in accesses {
            if let Some((logical, bytes)) = access.direct() {
                let host = atomic_ram::contiguous_host_ptr(&self.mem, logical, bytes);
                changed |= regions.report(host.expect("bytes of RAM"), bytes);
            }
            let Some(copy) = access.copy(&regions.space.frame) else {
                continue;
            };
            for (logical, data) in access.stores(&copy) {
                changed |= self.store_bytes(regions, logical, data);
            }
        }
        order_accesses(regions.shared);
        changed
    }

    /// Store bytes that were found writable. Returns whether the regions have
    /// to look at the memory again.
    pub(super) fn store_bytes(&self, regions: &mut Regions, logical: u64, data: &[u8]) -> bool {
        // The peers of a thread wait, but they have regions of their own.
        let shared = regions.shared || self.shares_core();
        let host = atomic_ram::contiguous_host_ptr(&self.mem, logical, data.len());
        // `report` looks at one page.
        let host = host.filter(|host| *host as usize % PAGE as usize + data.len() <= PAGE as usize);
        match host {
            Some(host) if !shared && self.permits_direct_stores(host as usize, false) => {
                // SAFETY: The caller has found the bytes in writable RAM, which
                // the vCPU keeps alive. No other CPU uses it.
                unsafe { atomic_ram::write_bytes_relaxed_ptr(host, data) };
                regions.report(host, data.len())
            }
            _ => {
                let stored = self.monitor.write(&self.mem, logical, data);
                stored.expect("writable bytes");
                true
            }
        }
    }
}

/// V69 HVX section 3.7: All threads see the packets of a thread in their order.
pub(super) fn order_accesses(shared: bool) {
    if shared {
        fence(Ordering::SeqCst);
    }
}
