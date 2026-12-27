//! Stores to pages with code or page tables.
//!
//! No space has an entry for stores to such a page, so a region stops in front
//! of a packet with one. This packet then runs alone in native code. It gets
//! an entry for the page, which is taken back before the next packet, and the
//! page directory learns of the store. If no other CPU or thread of the core
//! uses the memory and the store changes neither a compiled instruction nor a
//! word of a page table that a translation was made from, nothing has to learn
//! of it, and the regions continue at once.
use super::super::pages::Installed;
use super::*;
use rax_smir::lower::cross::hexagon::region::{Miss, Need, PageAccess};
use std::ops::RangeInclusive;

/// Bytes of a marked page that a packet can have changed.
struct Written {
    /// Host address of the page.
    page: usize,
    first: usize,
    bytes: usize,
}

impl Written {
    /// `exact` if the packet has no other store than the one that missed.
    fn new(page: usize, miss: Miss, exact: bool) -> Self {
        match miss.need {
            Need::Page { bytes, aligned, .. } if exact => {
                let mask = if aligned { bytes - 1 } else { 0 };
                Self {
                    page,
                    first: (miss.address & (PAGE - 1) & !mask) as usize,
                    bytes: bytes as usize,
                }
            }
            _ => Self {
                page,
                first: 0,
                bytes: PAGE as usize,
            },
        }
    }

    fn words(&self) -> RangeInclusive<usize> {
        self.first / 4..=(self.first + self.bytes - 1) / 4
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

    /// The other places that cached something of the page can keep it. The
    /// next region of the page has to be compared with new contents.
    fn skip_report(&mut self, page: usize) {
        if let Some(page) = self.pages.get_mut(&page) {
            page.forget_contents();
        }
    }
}

impl HexagonVcpu {
    /// Execute the packet that has just missed a page for a store, if this is
    /// one with code or page tables. None if it still needs the vCPU, and no
    /// memory has changed then. Otherwise returns whether the regions have to
    /// look at the memory again before they continue.
    pub(super) fn store_alone(
        &mut self,
        regions: &mut Regions,
        at: Position,
        miss: Miss,
    ) -> Option<bool> {
        // A new region takes the entries for stores to its own pages away.
        let once = regions.region(at.region).stores_once(at.packet);
        let single = self.locate_single(regions, at)?;
        let mut pages = vec![(self.open_marked_page(regions, miss)?, miss)];
        let mut pc = None;
        // Another page of the packet can be missing.
        for _ in 0..=MISSES {
            self.stage(regions, single.region);
            let Some((last, retired, exit)) = regions.run(single, 1) else {
                break;
            };
            let (index, miss) = match exit {
                RegionExit::Leave { pc: next } | RegionExit::Budget { pc: next } => {
                    pc = Some(next);
                    break;
                }
                RegionExit::Packet { index, miss } => (index, miss),
            };
            if retired != 0 {
                pc = Some(regions.region(last).pc(index));
                break;
            }
            let Some(miss) = miss else {
                break;
            };
            if self.install(regions, miss).is_some() {
                continue;
            }
            let Some(page) = self.open_marked_page(regions, miss) else {
                break;
            };
            pages.push((page, miss));
        }
        // No other guest address had an entry for stores to a marked page.
        for (_, miss) in &pages {
            regions.space.frame.remove_writable_entry(miss.address);
        }
        self.regs.set_pc(pc?);
        let exact = pages.len() == 1 && once;
        // The peers of a thread wait, but they have regions of their own.
        let shared = regions.shared || self.shares_core();
        let mut reported = false;
        for (page, miss) in pages {
            let written = Written::new(page, miss, exact);
            if shared || regions.depends_on(&written) {
                // The own regions look at the count in the next refresh.
                (regions.directory).notify_write_host(page + written.first, written.bytes, None);
                reported = true;
            } else {
                regions.skip_report(page);
            }
        }
        self.retire_native(1);
        self.exchange_interrupts(regions);
        self.jit.stats.marked_stores += 1;
        Some(reported)
    }

    /// Let the next packet store to a page that is marked. The caller takes
    /// the entry back. Returns the host address of the page.
    fn open_marked_page(&self, regions: &mut Regions, miss: Miss) -> Option<usize> {
        let Need::Page {
            access: PageAccess::Write,
            ..
        } = miss.need
        else {
            return None;
        };
        match self.install_marked(regions, miss)? {
            Installed::Page { host, write: true } => Some(host as usize),
            _ => None,
        }
    }

    /// Find or compile a region that can stop behind this packet.
    fn locate_single(&mut self, regions: &mut Regions, at: Position) -> Option<Position> {
        let compiled = regions.compiled[at.region].as_ref()?;
        if compiled.tail {
            return Some(at);
        }
        let pc = compiled.region.pc(at.packet);
        let place = (pc, compiled.host(pc));
        if let Some(&Slot::Compiled(tail)) = regions.tails.get(&place) {
            match self.check_region(regions, tail.region) {
                Check::Current => return Some(tail),
                Check::Absent => return None,
                Check::Changed => {}
            }
        }
        if regions.compiled.len() >= CAPACITY {
            return None;
        }
        let tail = self.compile_region(regions, pc, Some(1))?;
        self.jit.stats.tails += 1;
        Some(regions.insert(self, tail))
    }
}
