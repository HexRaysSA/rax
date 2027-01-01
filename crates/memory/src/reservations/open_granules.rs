//! Exclusive accesses that compiled code makes without a call.
//!
//! A reservation of a [`Monitor`] ends with the next store to its granule, because all
//! stores there are reported. That costs a call and the lock of the allocation for each
//! load-exclusive and each store-exclusive. Compiled code of a host whose processor has no
//! exclusive monitor can do without them while the granule is *open*.
//!
//! An open granule has a version, see [`OpenGranule`]. A load-exclusive reads the version
//! before the memory. The store-exclusive changes the same version to an odd one, stores,
//! and changes that to the next even one. It fails if the version is another one, so it
//! notices every store-exclusive that came in between, whatever it stored.
//!
//! The other stores are reported, as for a granule with a reservation, and take the lock of
//! the allocation. They close the granule before they change the memory. That changes the
//! version as well, and the next load-exclusive has to come to the [`Monitor`]. A granule
//! with a reservation is never open.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::processors::reserved_pages;
use super::{
    DomainGuards, GRANULE, MemoryDomain, Monitor, PhysicalReservation, Reservation, SlotEntry,
    notify_invalidated_kicks, preflight_write, write_watches_active,
};

const PAGE_SIZE: usize = 4096;
/// Only one granule at each offset in a page can be open.
const COUNT: usize = PAGE_SIZE / GRANULE;

/// The version of the open granule at one offset in a page. The table for a memory has one
/// for each offset, and compiled code finds it at [`Self::OFFSET_MASK`] of the address.
#[repr(C, align(64))]
#[derive(Debug, Default)]
pub struct OpenGranule {
    /// Odd while a store to the granule is in progress. It never repeats.
    version: AtomicU64,
    /// Host address of the granule, or 0 if none is open.
    address: AtomicU64,
}

impl OpenGranule {
    pub const VERSION_OFFSET: i32 = 0;
    pub const ADDRESS_OFFSET: i32 = 8;
    /// The bits of an address that are the offset of its granule in the page, which is also
    /// the offset of the version in the table.
    pub const OFFSET_MASK: u64 = (PAGE_SIZE - GRANULE) as u64;

    /// Wait for a store of compiled code, and keep others out until [`Self::unlock`] gets
    /// the result.
    fn lock(&self) -> u64 {
        const SPINS: u32 = 128;

        let mut attempts = 0;
        loop {
            let version = self.version.load(Ordering::Relaxed) & !1;
            if self.lock_unchanged(version) {
                return version;
            }
            if attempts < SPINS {
                attempts += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// Keep stores of compiled code out if there was none since `version`.
    fn lock_unchanged(&self, version: u64) -> bool {
        let locked = self.version.compare_exchange(
            version,
            version + 1,
            Ordering::SeqCst,
            Ordering::Relaxed,
        );
        locked.is_ok()
    }

    fn unlock(&self, version: u64) {
        self.version.store(version + 2, Ordering::Release);
    }
}

/// An open granule, and what sends the reported stores in its page to the lock of the
/// allocation.
struct Open {
    granule: usize,
    _reports: SlotEntry,
}

/// The open granules of one allocation, behind its lock.
#[derive(Default)]
pub(super) struct OpenGranules {
    /// Compiled code has its address. It lives as long as the lock.
    table: Option<Arc<[OpenGranule; COUNT]>>,
    open: Vec<Open>,
}

impl OpenGranules {
    fn table(&mut self) -> &Arc<[OpenGranule; COUNT]> {
        self.table
            .get_or_insert_with(|| Arc::new(std::array::from_fn(|_| OpenGranule::default())))
    }

    fn version_of(&mut self, granule: usize) -> &OpenGranule {
        &self.table()[granule / GRANULE % COUNT]
    }

    fn is_open(&self, granule: usize) -> bool {
        self.open.iter().any(|open| open.granule == granule)
    }

    fn open(&mut self, granule: usize, reports: SlotEntry) {
        self.close_where(|other| (other ^ granule) % PAGE_SIZE == 0);
        let version = self.version_of(granule);
        version.address.store(granule as u64, Ordering::Release);
        self.open.push(Open {
            granule,
            _reports: reports,
        });
    }

    fn close_where(&mut self, selects: impl Fn(usize) -> bool) {
        while let Some(index) = self.open.iter().position(|open| selects(open.granule)) {
            let version = self.version_of(self.open[index].granule).lock();
            self.close_locked(index, version);
        }
    }

    /// Close a granule for which [`OpenGranule::lock`] has returned `version`.
    fn close_locked(&mut self, index: usize, version: u64) {
        let closed = self.version_of(self.open[index].granule);
        closed.address.store(0, Ordering::Relaxed);
        closed.unlock(version);
        self.open.swap_remove(index);
    }

    /// Close the granules that contain some of the `count` bytes at the host address `start`.
    pub(super) fn close(&mut self, start: usize, count: usize) {
        if !self.open.is_empty() {
            self.close_where(|granule| granule < start + count && start < granule + GRANULE);
        }
    }

    pub(super) fn close_all(&mut self) {
        self.close_where(|_| true);
    }

    /// Close `granule` if its version is still `version`, after `reserve`. Returns whether it
    /// was.
    fn close_unchanged(&mut self, granule: usize, version: u64, reserve: impl FnOnce()) -> bool {
        let Some(index) = self.open.iter().position(|open| open.granule == granule) else {
            return false;
        };
        if !self.version_of(granule).lock_unchanged(version) {
            return false;
        }
        reserve();
        self.close_locked(index, version);
        true
    }
}

impl DomainGuards<'_> {
    /// Close the granules that contain some of the `count` bytes at the host address `start`.
    pub(super) fn close_granules_at(&mut self, start: usize, count: usize) {
        for state in self.states() {
            state.open.close(start, count);
        }
    }

    /// Close the granules of `reservation`.
    pub(super) fn close_granules_of(&mut self, reservation: &PhysicalReservation) {
        for &granule in &reservation.granules[..usize::from(reservation.count)] {
            self.close_granules_at(granule, reservation.granule);
        }
    }

    /// Close all granules in the pages of `reservation`.
    pub(super) fn close_pages_of(&mut self, reservation: &PhysicalReservation) {
        for page in reserved_pages(reservation) {
            self.close_granules_at(page, PAGE_SIZE);
        }
    }

    pub(super) fn close_all_granules(&mut self) {
        for state in self.states() {
            state.open.close_all();
        }
    }
}

/// What compiled code needs for the open granules of a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpenedGranule {
    /// Host address of the byte for which the granule was opened.
    pub host: usize,
    /// The table with an [`OpenGranule`] for each offset in the page. It lives as long as
    /// the memory of the monitor.
    pub table: *const OpenGranule,
}

impl Monitor {
    /// Open the granule at `address`, unless compiled code of a single processor can access
    /// it, a write watch has to see the stores, or the memory is not writable. The
    /// reservations in the granule end.
    ///
    /// Stores that take neither the lock of the domain nor [`MemoryDomain::write`] are not
    /// noticed. The caller makes sure that there are none until the page has no
    /// reservation, see [`MemoryDomain::has_page_reservation`].
    pub fn open_granule(&self, address: u64) -> Option<OpenedGranule> {
        let backing = &self.domain._backing;
        preflight_write(backing, address, 1).ok()?;
        let host = MemoryDomain::physical_address(backing, address)?;
        let byte = Reservation { address, size: 1 };
        let physical = self.domain.physical_reservation(byte, GRANULE)?;
        let granule = physical.granules[0];
        let mut wakes = Vec::new();
        let table = {
            let mut guards = self.domain.lock_reporting(Some(&self.slot), &physical);
            if write_watches_active() || guards.has_single_monitor() {
                return None;
            }
            let index = (self.domain.allocations.iter())
                .position(|allocation| (allocation.key.0..allocation.key.1).contains(&granule))?;
            if !guards.states()[index].open.is_open(granule) {
                self.domain.invalidate_physical_collecting(
                    &mut guards,
                    granule,
                    GRANULE,
                    &mut wakes,
                );
                let reports = self.domain.exclude_stores(physical);
                guards.states()[index].open.open(granule, reports);
            }
            guards.states()[index].open.table().as_ptr()
        };
        notify_invalidated_kicks(wakes);
        Some(OpenedGranule { host, table })
    }

    /// Whether the granule at `address` is open.
    #[doc(hidden)]
    pub fn has_open_granule(&self, address: u64) -> bool {
        let host = MemoryDomain::physical_address(&self.domain._backing, address);
        host.is_some_and(|host| {
            let mut guards = self.domain.lock();
            let mut states = guards.states().iter();
            states.any(|state| state.open.is_open(host & !(GRANULE - 1)))
        })
    }

    /// Reserve `size` bytes at `address` for a load-exclusive of compiled code, which found
    /// their granule open with `version`. Returns false if anything has been stored to the
    /// granule since then. The granule is closed otherwise.
    pub fn adopt_open_granule(&self, address: u64, size: u8, version: u64) -> bool {
        let logical = Reservation { address, size };
        let physical = self.domain.physical_reservation(logical, GRANULE);
        let Some(physical) = physical.filter(|physical| physical.count == 1) else {
            return false;
        };
        debug_assert_eq!(self.granule, GRANULE);
        let granule = physical.granules[0];
        let mut guards = self.domain.lock();
        guards.states().iter_mut().any(|state| {
            state.open.close_unchanged(granule, version, || {
                self.slot.set(Some(physical));
            })
        })
    }
}
