//! Host pages that regions access without the vCPU.
//!
//! An entry covers one 4 KiB page of plain RAM in one address space. It stays
//! valid because of these rules:
//!
//! - The active map and the privilege of a virtual processor select the
//!   space. HVM walks its page tables on every access. The pages with the
//!   tables of a cached translation are therefore marked like code pages, and
//!   a store to a marked page drops the entries whose descriptors changed.
//!   The first use in a call of `run` compares them all.
//! - A Monitor processor translates with its translation buffer. Its address
//!   space and privilege select the space, which keeps a copy of the buffer
//!   and drops the entries for the pages of every changed line of it.
//! - The host does not remove guest RAM or its protection. On Windows, where
//!   it can change the protection, every call of `run` drops all entries.
//! - A page with code or page tables has no entry for stores. A packet with
//!   such a store runs alone, with an entry for this one packet, and
//!   `store_alone` or the vCPU reports the store.
//! - A store has to clear reservations of other CPUs and to notify write
//!   watches. An entry for stores therefore ends when a CPU reserves bytes of
//!   its page. This CPU drops its entry when it makes the reservation. A peer
//!   thread of the same core only makes one between two turns of this thread,
//!   whose next turn then drops the entry. All other CPUs use the protocol of
//!   `rax_memory::reservations`. It takes the entries of this CPU away and
//!   waits until its native code has stopped or has noticed that.
//! - A CPU takes the entries of the others in the same way before it compares
//!   a page of code or page tables that it has just marked.
//! - `vmclrmap`, `vmcache` and `icinva` end the use of old translations and
//!   of old code by other CPUs before their packet is complete.
//! - A load-locked instruction in native code only keeps its reservation in
//!   the frame. Regions compare the stores that can follow it with the
//!   reserved bytes. The monitor takes the reservation over when the vCPU
//!   continues, and holds none while native code can make one.
//! - A gather or a scatter also needs the range of one mapping, which its
//!   region must not leave. Every change of the entries drops the ranges.
//! - An entry for stores also permits loads.
//! - Pages with a device port, Comet timer registers or a device memory type
//!   never have an entry.
use super::regions::{Descriptor, Regions};
use crate::cpu::HexagonVcpu;
use crate::memory_access::Target;
use rax_core::error::MemoryAccessKind::{self, Read, Write};
use rax_memory::atomic_ram;
use rax_memory::reservations::{self, Monitor};
use rax_smir::lower::cross::hexagon::region::{Miss, Need, PAGE, PageAccess, Reservation};
use std::cell::RefCell;
use std::sync::atomic::{Ordering, fence};

/// Logical or physical memory of a page, with the words of the page tables
/// that map it.
pub(super) struct Mapping {
    logical: u64,
    descriptors: Vec<Descriptor>,
}

/// What was added to the frame.
pub(super) enum Installed {
    Page {
        host: *mut u8,
        write: bool,
    },
    /// Addresses that a gather or a scatter may use.
    Range,
}

impl HexagonVcpu {
    /// Translate a page address without any side effect.
    fn map_page(&self, page: u32, access: MemoryAccessKind) -> Option<Mapping> {
        let direct = |logical| Mapping {
            logical,
            descriptors: Vec::new(),
        };
        if let Some(hw) = self.hardware() {
            return Self::map_monitor_page(hw, page, access).map(direct);
        }
        let Some(vm) = &self.hvm else {
            return Some(direct(page.into()));
        };
        let descriptors = RefCell::new(Vec::new());
        let translation = vm
            .map
            .translate(page, access, vm.user, self.endian, |at, bytes| {
                // Descriptors are aligned, so their bytes are in one region.
                let Some(host) = atomic_ram::contiguous_host_ptr(&self.mem, at.into(), bytes.len())
                else {
                    return false;
                };
                if self.read_packet_ram(at.into(), bytes).is_err() {
                    return false;
                }
                let (words, _) = bytes.as_chunks::<4>();
                descriptors.borrow_mut().extend(
                    words.iter().enumerate().map(|(index, &word)| {
                        (host as usize + 4 * index, u32::from_le_bytes(word))
                    }),
                );
                true
            })
            .ok()?;
        const DEVICE: u8 = 4;
        (translation.cache != DEVICE).then(|| Mapping {
            logical: translation.logical.into(),
            descriptors: descriptors.into_inner(),
        })
    }

    /// Physical address of a page that scalar and vector accesses of the
    /// Monitor processor can use in the same way. Two matching entries of the
    /// translation buffer cause an exception, which the vCPU reports.
    fn map_monitor_page(
        hw: &crate::HexagonHardware,
        page: u32,
        access: MemoryAccessKind,
    ) -> Option<u64> {
        let physical = Self::map_monitor_target(hw, page, access, Target::Ordinary)?;
        // Without the MMU every vector access fails. Regions with vector
        // packets do not run then.
        let vectors = access != MemoryAccessKind::Fetch && hw.mmu_enabled();
        if vectors && Self::map_monitor_target(hw, page, access, Target::Vector) != Some(physical) {
            return None;
        }
        Some(physical)
    }

    fn map_monitor_target(
        hw: &crate::HexagonHardware,
        page: u32,
        access: MemoryAccessKind,
        target: Target,
    ) -> Option<u64> {
        if hw.mmu_enabled() {
            let hit = hw.translate(page, access, page, target).ok()?;
            (!hit.multiple && hit.remaining >= PAGE as usize).then_some(hit.physical)
        } else {
            let bytes = hw
                .device_extent(page.into(), PAGE as usize, target, access)
                .ok()?;
            (bytes >= PAGE as usize).then_some(u64::from(page))
        }
    }

    /// Whether load-locked instructions can use a readable page. The local
    /// memory of a Monitor processor has no reservations.
    fn lockable(&self, page: u32) -> bool {
        self.hardware()
            .is_none_or(|hw| Self::map_monitor_target(hw, page, Read, Target::Exclusive).is_some())
    }

    /// Host address of a whole page of RAM that has no device registers.
    fn host_page(&self, logical: u64) -> Option<*mut u8> {
        self.require_ram_span(logical, PAGE as usize).ok()?;
        atomic_ram::contiguous_host_ptr(&self.mem, logical, PAGE as usize)
    }

    fn accessible(&self, logical: u64, access: MemoryAccessKind) -> bool {
        let preflight = match access {
            Write => reservations::preflight_write,
            _ => reservations::preflight_read,
        };
        preflight(&self.mem, logical, PAGE as usize).is_ok()
    }

    /// Host address of the page that instructions at `page` come from.
    pub(super) fn code_page(&self, page: u32, regions: &mut Regions) -> Option<usize> {
        if let Some(host) = regions.space.code_page(page) {
            return Some(host);
        }
        let mapping = self.map_page(page, MemoryAccessKind::Fetch)?;
        let host = self.host_page(mapping.logical)? as usize;
        if !self.accessible(mapping.logical, Read)
            || !regions.watch(self, page, true, &mapping.descriptors)
        {
            return None;
        }
        regions.space.insert_code_page(page, host);
        Some(host)
    }

    /// Hand a reservation of native code to the monitor. No store has touched
    /// the bytes and their mapping has not changed since it was made.
    pub(super) fn keep_reservation(&self, regions: &mut Regions) {
        let frame = &mut regions.space.frame;
        let Some(reservation) = frame.take_reservation() else {
            return;
        };
        frame.admit_locks(false);
        frame.remove_writable_page(reservation.host);
        let page = reservation.address & !(PAGE - 1);
        if let Some(mapping) = self.map_page(page, Read) {
            let address = mapping.logical + u64::from(reservation.address - page);
            self.monitor.mark(address, reservation.bytes as u8);
        }
    }

    /// Host address and size of the bytes that this CPU reserves.
    pub(super) fn reserved_bytes(&self) -> Option<(usize, usize)> {
        self.bytes_reserved_by(&self.monitor)
    }

    /// The same for a monitor of this memory.
    pub(super) fn bytes_reserved_by(&self, monitor: &Monitor) -> Option<(usize, usize)> {
        if !reservations::reservations_active() {
            return None;
        }
        let reserved = monitor.get()?;
        let bytes = usize::from(reserved.size);
        // Aligned bytes of RAM never cross the end of a mapping.
        let host = atomic_ram::contiguous_host_ptr(&self.mem, reserved.address, bytes)?;
        Some((host as usize, bytes))
    }

    /// Give regions what a missed access needs. None if the vCPU has to do
    /// the access.
    pub(super) fn install(&self, regions: &mut Regions, miss: Miss) -> Option<Installed> {
        self.install_for(regions, miss, false)
    }

    /// The same, but also permit stores to a page with code or page tables.
    /// The caller takes this entry back behind the next packet, before
    /// another region runs, and reports the stores.
    pub(super) fn install_marked(&self, regions: &mut Regions, miss: Miss) -> Option<Installed> {
        self.install_for(regions, miss, true)
    }

    fn install_for(&self, regions: &mut Regions, miss: Miss, marked: bool) -> Option<Installed> {
        match miss.need {
            Need::Range { scatter } => {
                self.install_range(regions, miss.address, scatter)?;
                Some(Installed::Range)
            }
            Need::Page {
                access,
                bytes,
                aligned,
            } => {
                let last = miss.address.wrapping_add(bytes - 1);
                let misaligned = aligned && bytes < 128 && miss.address % bytes != 0;
                if misaligned || miss.address / PAGE != last / PAGE {
                    return None;
                }
                self.install_page(regions, miss.address & !(PAGE - 1), access, marked)
            }
        }
    }

    /// Let gathers or scatters use the mapping that contains an address. All
    /// their elements must be in one mapping, and in the local memory of a
    /// Monitor processor.
    fn install_range(&self, regions: &mut Regions, address: u32, scatter: bool) -> Option<()> {
        let access = if scatter { Write } else { Read };
        let page = address & !(PAGE - 1);
        let bytes = if let Some(hw) = self.hardware() {
            if !hw.mmu_enabled() {
                return None;
            }
            let hit = hw
                .translate(page, access, page, Target::Indexed)
                .ok()
                .filter(|hit| !hit.multiple)?;
            hit.remaining
        } else if self.hvm.is_some() {
            let mapping = self.map_page(page, access)?;
            if !regions.watch(self, page, false, &mapping.descriptors) {
                return None;
            }
            self.indexed_extent(page, access)?
        } else {
            // The flat address space ends with the last address.
            1 << 32
        };
        let last = u32::try_from(bytes - 1).unwrap_or(u32::MAX);
        let last = page.saturating_add(last);
        (regions.space.frame).insert_range(scatter, page, last);
        Some(())
    }

    fn install_page(
        &self,
        regions: &mut Regions,
        page: u32,
        needed: PageAccess,
        marked: bool,
    ) -> Option<Installed> {
        let lookup = |access| {
            let mapping = self.map_page(page, access)?;
            self.accessible(mapping.logical, access).then_some(mapping)
        };
        let read = lookup(Read);
        let write = if regions.stores() {
            lookup(Write)
        } else {
            None
        };
        let logical = read.as_ref().or(write.as_ref())?.logical;
        let host = self.host_page(logical)?;
        for mapping in [&read, &write].into_iter().flatten() {
            // Both walks read the same descriptors.
            if mapping.logical != logical || !regions.watch(self, page, false, &mapping.descriptors)
            {
                return None;
            }
        }
        // A memory operation only looks for permission to write, although it
        // reads first. The vCPU therefore does all stores to a page that
        // cannot be read.
        let mut write = write.is_some()
            && read.is_some()
            && self.permits_direct_stores(host as usize, regions.shared());
        if write && !marked {
            // Another CPU marks a page before it takes entries away. If its
            // mark is not visible here, it takes this entry as well.
            fence(Ordering::SeqCst);
            write = !regions.watched(host as usize);
        }
        let mut permitted = Vec::with_capacity(3);
        if read.is_some() {
            permitted.push(PageAccess::Read);
            if self.lockable(page) {
                permitted.push(PageAccess::Locked);
            }
        }
        if write {
            permitted.push(PageAccess::Write);
        }
        if !permitted.contains(&needed) {
            return None;
        }
        // SAFETY: `host_page` found all bytes of the page in one RAM region,
        // and `accessible` checked its protection. The vCPU keeps the RAM
        // alive and drops the entry under the conditions in the module
        // comment. Code for memory that other threads use at the same time
        // accesses it like the relaxed or stronger atomics of this crate.
        unsafe {
            (regions.space.frame).insert_page(page, host, &permitted);
        }
        Some(Installed::Page { host, write })
    }
}
