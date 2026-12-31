//! Memory that a region works on: register cells, vector lines and the table
//! of host pages for direct RAM accesses.
use super::*;
use crate::abi::hexagon::frame::PRED;
use crate::abi::hexagon::vectors::{
    load_predicate, load_vector, publish_predicate, publish_vector,
};
use rax_model_hexagon::hardware::Hardware;
use std::ops::RangeInclusive;

/// Bytes of one entry of the translation table.
pub const PAGE: u32 = 4096;

/// Unused entry. No access compares equal, because addresses have 32 bits.
const INVALID: u64 = u64::MAX;

/// GP, whose low bits read as zero.
const GP: usize = 11;
/// Control registers that the frame gets together with the others. The next
/// ones are counters.
const LOADED_CONTROLS: usize = 18;

/// Numbers of the set bits.
#[inline]
pub(super) fn bits(set: u128) -> impl Iterator<Item = usize> {
    let [mut low, mut high] = [set as u64, (set >> 64) as u64];
    std::iter::from_fn(move || {
        if low != 0 {
            let index = low.trailing_zeros();
            low &= low - 1;
            return Some(index as usize);
        }
        if high == 0 {
            return None;
        }
        let index = high.trailing_zeros();
        high &= high - 1;
        Some(64 + index as usize)
    })
}

/// Copy registers into the first of these cells. The length of the array lets
/// the compiler use vector instructions.
#[inline]
fn fill<T: Copy + Into<u64>, const N: usize>(cells: &mut [u64], values: &[T; N]) {
    let cells: &mut [u64; N] = cells.first_chunk_mut().expect("cells of the registers");
    for (index, cell) in cells.iter_mut().enumerate() {
        *cell = values[index].into();
    }
}

/// Bytes that a load-locked instruction reserved in native code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reservation {
    pub host: usize,
    pub address: u32,
    pub bytes: u32,
}

/// Pages by the entry of the translation table that they use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageSet([u64; TABLE_ENTRIES / 64]);

impl PageSet {
    /// Add the page of this address.
    pub fn insert(&mut self, address: u32) {
        let index = (address / PAGE) as usize % TABLE_ENTRIES;
        self.0[index / 64] |= 1 << (index % 64);
    }

    /// Add all pages with an address in this range.
    pub fn insert_range(&mut self, addresses: RangeInclusive<u32>) {
        let pages = addresses.start() / PAGE..=addresses.end() / PAGE;
        for page in pages.take(TABLE_ENTRIES) {
            self.insert(page * PAGE);
        }
    }

    pub fn extend(&mut self, other: &Self) {
        for (bits, more) in self.0.iter_mut().zip(other.0) {
            *bits |= more;
        }
    }
}

pub struct RegionFrame {
    cells: Vec<u64>,
}

impl Default for RegionFrame {
    fn default() -> Self {
        let mut cells = vec![0; FRAME_CELLS];
        cells[FIRST_TEMP..FIRST_TEMP + CABAC_ROWS].copy_from_slice(&scalar::CABAC_TABLE);
        let mut frame = Self { cells };
        frame.permit_system(false, false, false);
        frame.clear_pages();
        for entry in frame.cells[LINKS..COPIES].chunks_exact_mut(LINK_STRIDE) {
            entry[LINK_PC] = INVALID;
        }
        frame
    }
}

impl RegionFrame {
    pub(super) fn cells_mut(&mut self) -> &mut [u64] {
        &mut self.cells
    }

    pub(super) fn cell(&self, cell: usize) -> u64 {
        self.cells[cell]
    }

    /// Copy the general, predicate and control registers into the frame.
    #[inline]
    pub fn load(&mut self, registers: &HexagonRegisters) {
        // Nothing reads the cells of C4 and C9, because packets take C4 from the
        // predicates and know their PC.
        let controls = registers.c.first_chunk::<LOADED_CONTROLS>();
        fill(&mut self.cells, &registers.r);
        fill(&mut self.cells[PRED..], &registers.p);
        fill(&mut self.cells[CONTROL..], controls.expect("registers"));
        self.cells[CONTROL + GP] &= !0x3f;
    }

    /// Take the same registers from another frame that has them.
    pub fn copy_registers(&mut self, other: &Self) {
        let registers = 0..CONTROL + LOADED_CONTROLS;
        self.cells[registers.clone()].copy_from_slice(&other.cells[registers]);
    }

    /// Copy the registers back that code with these results may have changed.
    #[inline]
    pub fn store(&self, registers: &mut HexagonRegisters, changed: Registers) {
        let general: &[u64; PRED] = self.cells.first_chunk().expect("cells of the registers");
        for (value, cell) in registers.r.iter_mut().zip(general) {
            *value = *cell as u32;
        }
        if changed.predicates != 0 {
            // C4 has all of them.
            let mut bytes = registers.p;
            for (index, value) in bytes.iter_mut().enumerate() {
                if changed.predicates & 1 << index != 0 {
                    *value = self.cells[PRED + index] as u8;
                }
            }
            registers.set_control(4, u32::from_le_bytes(bytes));
        }
        for index in bits(changed.controls.into()) {
            registers.set_control(index, self.cells[CONTROL + index] as u32);
        }
    }

    /// Let packets access guest and supervisor registers. The vCPU executes
    /// them otherwise. `services` stands for the services of the virtual
    /// machine that only move registers.
    pub fn permit_system(&mut self, guest: bool, supervisor: bool, services: bool) {
        self.cells[GUEST_DENIED] = u64::from(!guest);
        self.cells[SUPERVISOR_DENIED] = u64::from(!supervisor);
        self.cells[SERVICES_DENIED] = u64::from(!services);
    }

    /// Let packets send requests to the translation buffer of a Monitor.
    ///
    /// # Safety
    /// Whenever a region runs on the frame, the hardware is still alive at the
    /// same address, and nothing changes it in the meantime.
    pub unsafe fn set_hardware(&mut self, hardware: *const Hardware) {
        self.cells[REQUEST] = hardware as usize as u64;
    }

    /// Note whether the virtual processor takes an interrupt when it enables
    /// them. The vCPU executes the service in that case.
    pub fn set_interrupt_ready(&mut self, ready: bool) {
        self.cells[READY] = ready.into();
    }

    /// Let the vCPU execute every FP packet that leaves a sticky flag set
    /// whose trap is enabled. `enables` has the bits 25 to 29 of USR as they
    /// are in effect, which can differ from the register until an `isync`.
    pub fn set_fp_traps(&mut self, enables: u8) {
        self.cells[FP_TRAPS] = u64::from(enables) << 1;
    }

    /// Set a counter for the next run, which starts with the packet that
    /// reads `value`. Every packet of the run adds `step`. `set_timer` is for
    /// `Counter::Timer`.
    pub fn set_counter(&mut self, counter: Counter, value: u64, step: u32) {
        debug_assert_ne!(counter, Counter::Timer);
        self.cells[counter.first()] = value;
        self.cells[counter.step()] = step.into();
    }

    /// Let packets write PKTCOUNT. The writes have no effect otherwise.
    pub fn permit_count_writes(&mut self, permitted: bool) {
        self.cells[PACKETS_WRITABLE] = if permitted { u64::MAX } else { 0 };
    }

    /// PKTCOUNT without the packets of the last run, for a run with regions
    /// that can write it. None if it did not change.
    pub fn written_count(&self) -> Option<u64> {
        (self.cells[PACKETS_WRITABLE] != 0).then(|| self.cells[Counter::PktCount.first()])
    }

    /// The same for the timer.
    pub fn set_timer(&mut self, timer: Timer) {
        let [step, phase] = timer.fractions();
        self.cells[Counter::Timer.first()] = timer.count;
        self.cells[Counter::Timer.step()] = step;
        self.cells[TIMER_PHASE] = phase;
        self.cells[TIMER_MASK] = timer.mask;
    }

    pub fn system(&self, register: SystemRegister) -> u32 {
        self.cells[register.cell()] as u32
    }

    pub fn set_system(&mut self, register: SystemRegister, value: u32) {
        self.cells[register.cell()] = value.into();
    }

    /// Copy the selected vector registers into their lines.
    pub fn load_vectors(&mut self, registers: &HexagonRegisters, selected: Registers) {
        for index in bits(selected.vectors.into()) {
            let start = VECTORS + index * VECTOR_CELLS;
            load_vector(
                &registers.v[index],
                &mut self.cells[start..start + VECTOR_CELLS],
            );
        }
        for index in bits(selected.vector_predicates.into()) {
            let start = PREDICATES + index * VECTOR_CELLS;
            load_predicate(
                &registers.q[index],
                &mut self.cells[start..start + VECTOR_CELLS],
            );
        }
    }

    pub fn store_vectors(&self, registers: &mut HexagonRegisters, selected: Registers) {
        for index in bits(selected.vectors.into()) {
            let start = VECTORS + index * VECTOR_CELLS;
            publish_vector(
                &self.cells[start..start + VECTOR_CELLS],
                &mut registers.v[index],
            );
        }
        for index in bits(selected.vector_predicates.into()) {
            let start = PREDICATES + index * VECTOR_CELLS;
            publish_predicate(
                &self.cells[start..start + VECTOR_CELLS],
                &mut registers.q[index],
            );
        }
    }

    fn entry(&mut self, address: u32) -> &mut [u64] {
        let index = (address / PAGE) as usize % TABLE_ENTRIES;
        let start = TABLE + index * TABLE_STRIDE;
        &mut self.cells[start..start + TABLE_STRIDE]
    }

    /// Let regions access the page of `address` at `host` directly.
    ///
    /// # Safety
    /// `host` is the host address of the first byte of the page, and all of
    /// it stays accessible in the permitted ways until the entry is removed.
    /// If another thread uses the page while a region runs, all regions that
    /// run on the frame have the option `ordered`. Nothing else has to be
    /// done for a store than to write the bytes.
    pub unsafe fn insert_page(&mut self, address: u32, host: *mut u8, permitted: &[PageAccess]) {
        let page = u64::from(address & !(PAGE - 1));
        let distance = (host as u64).wrapping_sub(page);
        let entry = self.entry(address);
        let moved = entry[TABLE_HOST] != distance;
        // The entry can be the one of another page, or lose a permission.
        let mut lost = [false; TABLE_STRIDE];
        for access in [PageAccess::Read, PageAccess::Write, PageAccess::Locked] {
            let tag = if permitted.contains(&access) {
                page
            } else {
                INVALID
            };
            let old = std::mem::replace(&mut entry[access.tag()], tag);
            lost[access.tag()] = old != INVALID && (moved || old != tag);
        }
        entry[TABLE_HOST] = distance;
        for access in [PageAccess::Read, PageAccess::Write] {
            if lost[access.tag()] {
                self.clear_streams(access);
            }
        }
    }

    /// Host address of a guest address whose page has an entry for `access`.
    /// It is valid for the other bytes of the page as well, as long as the entry
    /// exists.
    pub fn host(&self, address: u32, access: PageAccess) -> Option<*mut u8> {
        let index = (address / PAGE) as usize % TABLE_ENTRIES;
        let entry = &self.cells[TABLE + index * TABLE_STRIDE..][..TABLE_STRIDE];
        let page = u64::from(address & !(PAGE - 1));
        let host = entry[TABLE_HOST].wrapping_add(address.into());
        (entry[access.tag()] == page).then_some(host as usize as *mut u8)
    }

    /// Let gathers or scatters use the addresses from `first` to `last` if
    /// their pages have entries. Every change of the pages takes it back.
    pub fn insert_range(&mut self, scatter: bool, first: u32, last: u32) {
        let range = RANGES + if scatter { 2 } else { 0 };
        self.cells[range] = first.into();
        self.cells[range + 1] = last.into();
    }

    fn clear_ranges(&mut self) {
        self.cells[RANGES..RANGES + RANGE_CELLS].fill(0);
    }

    /// End the use of pages that accesses found in the table before.
    fn clear_streams(&mut self, access: PageAccess) {
        for cell in streams::page_cells(access) {
            self.cells[cell] = streams::NO_PAGE;
        }
    }

    pub fn clear_pages(&mut self) {
        self.clear_ranges();
        self.clear_streams(PageAccess::Read);
        self.clear_streams(PageAccess::Write);
        for entry in self.cells[TABLE..LINKS].chunks_exact_mut(TABLE_STRIDE) {
            entry[TABLE_READ] = INVALID;
            entry[TABLE_WRITE] = INVALID;
            entry[TABLE_LOCKED] = INVALID;
        }
    }

    /// Remove the pages in the set, and others that took over their entries.
    pub fn remove_pages(&mut self, pages: &PageSet) {
        if *pages == PageSet::default() {
            return;
        }
        self.clear_ranges();
        let mut removed = false;
        for (group, mut set) in pages.0.into_iter().enumerate() {
            while set != 0 {
                let index = 64 * group + set.trailing_zeros() as usize;
                set &= set - 1;
                let entry = self.entry(index as u32 * PAGE);
                removed |= entry[TABLE_READ] != INVALID || entry[TABLE_WRITE] != INVALID;
                entry[TABLE_READ] = INVALID;
                entry[TABLE_WRITE] = INVALID;
                entry[TABLE_LOCKED] = INVALID;
            }
        }
        if removed {
            self.clear_streams(PageAccess::Read);
            self.clear_streams(PageAccess::Write);
        }
    }

    /// Send all stores to the vCPU until their pages are inserted again.
    pub fn clear_writable_pages(&mut self) {
        self.clear_streams(PageAccess::Write);
        for entry in self.cells[TABLE..LINKS].chunks_exact_mut(TABLE_STRIDE) {
            entry[TABLE_WRITE] = INVALID;
        }
    }

    /// Send stores to the page with this host address to the vCPU, through
    /// every guest address of it.
    pub fn remove_writable_page(&mut self, host: usize) {
        let page = host as u64 & !u64::from(PAGE - 1);
        let mut removed = false;
        for entry in self.cells[TABLE..LINKS].chunks_exact_mut(TABLE_STRIDE) {
            if entry[TABLE_WRITE].wrapping_add(entry[TABLE_HOST]) == page {
                entry[TABLE_WRITE] = INVALID;
                removed = true;
            }
        }
        if removed {
            self.clear_streams(PageAccess::Write);
        }
    }

    fn link(&mut self, pc: u32) -> &mut [u64] {
        let index = pc as usize / 4 % LINK_ENTRIES;
        let start = LINKS + index * LINK_STRIDE;
        &mut self.cells[start..start + LINK_STRIDE]
    }

    /// Let regions that end at this packet continue there. The packet must
    /// have native code. Returns false if the link already exists.
    ///
    /// # Safety
    /// Until the link is removed, the region stays alive, its guest words
    /// stay equal to guest memory, its packets need no condition that the
    /// caller would have to check, and the frame holds all vector registers
    /// that it uses.
    pub unsafe fn insert_link(&mut self, region: &Region, index: usize) -> bool {
        let entry = &region.entries[index];
        assert_ne!(entry.charge, 0, "link to a packet without native code");
        let code = region.mapping.as_ptr() as u64;
        let link = self.link(entry.pc);
        if link[LINK_PC] == u64::from(entry.pc) && link[LINK_CODE] == code + entry.offset as u64 {
            return false;
        }
        link[LINK_PC] = entry.pc.into();
        link[LINK_LOADER] = code + region.loader as u64;
        link[LINK_CODE] = code + entry.offset as u64;
        link[LINK_CHARGE] = entry.charge.into();
        true
    }

    /// Remove the link to this address, or another one that uses its entry.
    pub fn remove_link(&mut self, pc: u32) {
        self.link(pc)[LINK_PC] = INVALID;
    }

    /// Let native code execute load-locked instructions. The caller holds no
    /// reservation, and no other processor can observe one.
    pub fn admit_locks(&mut self, admitted: bool) {
        self.cells[LOCKED] = u64::from(!admitted);
    }

    /// Take over the reservation that native code left behind.
    pub fn take_reservation(&mut self) -> Option<Reservation> {
        let host = std::mem::take(&mut self.cells[RESERVED_HOST]);
        let bytes = std::mem::take(&mut self.cells[RESERVED_BYTES]);
        (host != 0).then(|| Reservation {
            host: host as usize,
            address: self.cells[RESERVED_ADDRESS] as u32,
            bytes: bytes as u32,
        })
    }

    /// Give native code a reservation. The next packet must be one for which
    /// `Region::reserves` holds.
    pub fn set_reservation(&mut self, reservation: Reservation) {
        self.cells[RESERVED_HOST] = reservation.host as u64;
        self.cells[RESERVED_ADDRESS] = reservation.address.into();
        self.cells[RESERVED_BYTES] = reservation.bytes.into();
    }

    /// Vector registers that regions could change since the last call.
    pub fn take_changed_vectors(&mut self) -> Registers {
        let lines = std::mem::take(&mut self.cells[LINES]);
        Registers {
            vectors: lines as u32,
            vector_predicates: (lines >> 32) as u8,
            ..Registers::default()
        }
    }
}
