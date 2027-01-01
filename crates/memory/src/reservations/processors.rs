//! Direct stores of processors that share a memory.
//!
//! Compiled guest code stores through host pointers without reporting the
//! stores. A reservation of another processor would miss them, so a page is in
//! one of two modes: processors store to it directly, or every store to it goes
//! through [`MemoryDomain::write`]. The first reservation of a page by any
//! processor changes the mode. It asks the other processors to give up their
//! pointers and waits until none of them can use one. After many reported
//! stores without a new reservation the page can be written directly again.
//!
//! A processor owns pointers only between [`Monitor::begin_direct_stores`] and
//! [`Monitor::end_direct_stores`]. It announces itself before it looks at the
//! mode of a page, and a revocation changes the mode before it looks for active
//! processors, so one of the two always sees the other.
//!
//! Revocations wait without holding an allocation lock, because an active
//! processor can need that lock for a reported store before it answers.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};

use rax_core::sync::kick::{VcpuKick, kick_bits};
use vm_memory::{GuestMemoryError, GuestMemoryMmap};

use super::{
    Allocation, DomainGuards, MemoryDomain, Monitor, PhysicalKey, PhysicalReservation, Reservation,
    SlotEntry, write_watches_active,
};

const PAGE_SIZE: usize = 4096;

/// Processors may store to the page directly.
const DIRECT: u8 = 0;
/// A revocation for the page waits for other processors.
const REVOKING: u8 = 1;
/// Every store to the page is reported. Larger values count the reported stores
/// since the last reservation.
const REPORTED: u8 = 2;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Pages of one allocation that processors store to directly.
#[derive(Default)]
pub(super) struct DirectPages {
    /// Mode of every page. A processor that stores directly creates the table,
    /// so memories without such processors have none.
    modes: OnceLock<Box<[AtomicU8]>>,
    /// Held by the thread that revokes pointers.
    revocation: Mutex<()>,
    /// Observers that need reports of all stores.
    refusals: AtomicU32,
}

impl DirectPages {
    /// The mode of the page at `host`, which is part of the allocation `key`.
    fn mode(&self, key: PhysicalKey, host: usize) -> Option<&AtomicU8> {
        self.modes.get()?.get(page_index(key, host))
    }
}

fn page_index(key: PhysicalKey, host: usize) -> usize {
    host / PAGE_SIZE - key.0 / PAGE_SIZE
}

fn new_modes(key: PhysicalKey) -> Box<[AtomicU8]> {
    let pages = page_index(key, key.1 - 1) + 1;
    // Untouched pages of a large zeroed table need no host memory.
    let modes = Box::<[AtomicU8]>::new_zeroed_slice(pages);
    // SAFETY: `AtomicU8` has the representation of `u8`, for which zero is
    // valid.
    unsafe { modes.assume_init() }
}

/// Direct stores of the processor that owns a monitor.
#[derive(Default)]
pub(super) struct Processor {
    /// The processor can use pointers.
    active: AtomicBool,
    /// Number of revocations, and how many of them the processor has obeyed.
    requested: AtomicU64,
    obeyed: AtomicU64,
    /// Number of times that another processor has ended the use of cached
    /// address translations.
    translations: AtomicU64,
    kick: Mutex<Option<Arc<VcpuKick>>>,
}

impl Processor {
    /// Ask the processor to give up its pointers. Returns the count that it
    /// reaches in `obeyed`.
    fn request(&self) -> u64 {
        let ticket = self.requested.fetch_add(1, Ordering::SeqCst) + 1;
        if self.active.load(Ordering::SeqCst)
            && let Some(kick) = &*lock(&self.kick)
        {
            kick.raise(kick_bits::STORES);
        }
        ticket
    }

    /// Whether the processor can still use a pointer from before `ticket`.
    fn may_store(&self, ticket: u64) -> bool {
        self.active.load(Ordering::Acquire) && self.obeyed.load(Ordering::Acquire) < ticket
    }

    fn obey(&self) -> bool {
        let requested = self.requested.load(Ordering::SeqCst);
        let is_new = self.obeyed.load(Ordering::Relaxed) != requested;
        if is_new {
            // Direct stores before this point happen before what the revoking
            // thread does after its wait.
            self.obeyed.store(requested, Ordering::Release);
        }
        is_new
    }
}

/// The processors of an allocation except `own`.
fn processors_of(allocation: &Allocation, own: Option<&SlotEntry>) -> Vec<Arc<SlotEntry>> {
    MemoryDomain::allocation_lock(allocation)
        .monitors
        .iter()
        .filter_map(Weak::upgrade)
        .filter(|slot| own.is_none_or(|own| !std::ptr::eq(own, Arc::as_ptr(slot))))
        .collect()
}

/// Wait until no processor except `own` can use a pointer that it got earlier.
/// The caller has published what refuses new pointers.
fn revoke_pointers(allocation: &Allocation, own: Option<&SlotEntry>) {
    fence(Ordering::SeqCst);
    revoke_pointers_of(&processors_of(allocation, own));
}

fn revoke_pointers_of(processors: &[Arc<SlotEntry>]) {
    let tickets: Vec<_> = processors
        .iter()
        .map(|slot| slot.processor.request())
        .collect();
    for (slot, ticket) in processors.iter().zip(tickets) {
        let mut attempts = 0u32;
        while slot.processor.may_store(ticket) {
            attempts = attempts.saturating_add(1);
            if attempts < 128 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
}

/// Pages that contain granules of a reservation.
pub(super) fn reserved_pages(
    reservation: &PhysicalReservation,
) -> impl Iterator<Item = usize> + '_ {
    reservation.granules[..usize::from(reservation.count)]
        .iter()
        .map(|granule| granule & !(PAGE_SIZE - 1))
}

impl DomainGuards<'_> {
    /// Whether at most one live monitor can reserve bytes of the memory.
    pub(super) fn has_single_monitor(&mut self) -> bool {
        self.states().iter().all(|state| {
            let live = |slot: &&Weak<SlotEntry>| slot.strong_count() != 0;
            state.monitors.iter().filter(live).count() <= 1
        })
    }
}

impl MemoryDomain {
    fn allocations_of(&self, host: usize) -> impl Iterator<Item = &Allocation> {
        // The bounds are multiples of a granule, so the first bytes of a page
        // can belong to another allocation.
        self.allocations.iter().filter(move |allocation| {
            host < allocation.key.1 && allocation.key.0 < host + PAGE_SIZE
        })
    }

    /// Whether every store to the granules of `reservation` is reported, which
    /// stays true until the caller releases the locks of the domain and the
    /// reservation ends.
    fn reports_stores(&self, reservation: &PhysicalReservation) -> bool {
        reserved_pages(reservation).all(|page| {
            self.allocations_of(page).all(|allocation| {
                let Some(mode) = allocation.trackers.pages.mode(allocation.key, page) else {
                    return true;
                };
                let current = mode.load(Ordering::SeqCst);
                if current > REPORTED {
                    // Another processor may count a store at the same time.
                    let _ = mode.compare_exchange(
                        current,
                        REPORTED,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                }
                current >= REPORTED
            })
        })
    }

    /// Lock the domain while every store to `reservation` is reported, except
    /// direct ones of the processor `own`, which the caller runs on, when no
    /// other can make reservations.
    pub(super) fn lock_reporting(
        &self,
        own: Option<&SlotEntry>,
        reservation: &PhysicalReservation,
    ) -> DomainGuards<'_> {
        loop {
            let mut guards = self.lock();
            if own.is_some() && guards.has_single_monitor() || self.reports_stores(reservation) {
                return guards;
            }
            drop(guards);
            self.request_reports(own, reservation);
        }
    }

    /// Get all stores to the granules of `reservation` reported. The pointers of
    /// the processor `own` become invalid as well, and it has to take note of
    /// that before its next direct store. The caller holds no lock of the
    /// domain.
    fn request_reports(&self, own: Option<&SlotEntry>, reservation: &PhysicalReservation) {
        // Processors that revoke each other's pointers must not wait for each
        // other.
        let was_active = own.is_some_and(|own| {
            own.processor.requested.fetch_add(1, Ordering::SeqCst);
            own.processor.active.swap(false, Ordering::SeqCst)
        });
        for page in reserved_pages(reservation) {
            for allocation in self.allocations_of(page) {
                let pages = &allocation.trackers.pages;
                let Some(mode) = pages.mode(allocation.key, page) else {
                    continue;
                };
                let _revocation = lock(&pages.revocation);
                if mode.load(Ordering::SeqCst) < REPORTED {
                    mode.store(REVOKING, Ordering::SeqCst);
                    revoke_pointers(allocation, own);
                    mode.store(REPORTED, Ordering::SeqCst);
                }
            }
        }
        if let Some(own) = own.filter(|_| was_active) {
            own.processor.active.store(true, Ordering::SeqCst);
            fence(Ordering::SeqCst);
        }
    }

    /// Record that a reservation exists although no processor could store
    /// directly when it was made.
    pub(super) fn assume_reports(&self, reservation: &PhysicalReservation) {
        for page in reserved_pages(reservation) {
            for allocation in self.allocations_of(page) {
                if let Some(mode) = allocation.trackers.pages.mode(allocation.key, page) {
                    mode.store(REPORTED, Ordering::SeqCst);
                }
            }
        }
    }

    /// Refuse direct stores to the whole memory until
    /// [`Self::admit_direct_stores`].
    pub(super) fn refuse_direct_stores(&self) {
        for allocation in &self.allocations {
            let pages = &allocation.trackers.pages;
            pages.refusals.fetch_add(1, Ordering::SeqCst);
        }
        self.revoke_direct_stores();
    }

    pub(super) fn admit_direct_stores(&self) {
        for allocation in &self.allocations {
            let pages = &allocation.trackers.pages;
            pages.refusals.fetch_sub(1, Ordering::Release);
        }
    }

    /// Wait until no processor can use a pointer that it got earlier.
    pub(super) fn revoke_direct_stores(&self) {
        for allocation in &self.allocations {
            revoke_pointers(allocation, None);
        }
    }

    /// Count a reported store, and let processors store to the page directly
    /// again after enough of them.
    fn count_report(&self, memory: &GuestMemoryMmap, address: u64) {
        let Some(host) = Self::physical_address(memory, address) else {
            return;
        };
        let page = host & !(PAGE_SIZE - 1);
        for allocation in self.allocations_of(page) {
            let trackers = &allocation.trackers;
            let Some(mode) = trackers.pages.mode(allocation.key, page) else {
                continue;
            };
            let current = mode.load(Ordering::Relaxed);
            if current < REPORTED {
                continue;
            }
            if current < u8::MAX {
                // The page keeps its mode, so a lost count does no harm.
                let _ = mode.compare_exchange(
                    current,
                    current + 1,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
                continue;
            }
            // Reservations are made under this lock.
            let mut state = Self::allocation_lock(allocation);
            state.open.close(page, PAGE_SIZE);
            if !trackers.has_page_reservation(page) {
                let _ = mode.compare_exchange(u8::MAX, DIRECT, Ordering::SeqCst, Ordering::Relaxed);
            }
        }
    }
}

impl Monitor {
    /// Raise [`kick_bits::STORES`] in `kick` when the pointers of the processor
    /// become invalid while it can use them.
    pub fn set_store_kick(&self, kick: Arc<VcpuKick>) {
        *lock(&self.slot.processor.kick) = Some(kick);
    }

    /// Let the processor use pointers that [`Self::admits_direct_stores`]
    /// admitted, until [`Self::end_direct_stores`]. Returns whether the ones
    /// from earlier are invalid.
    ///
    /// Other threads can wait for the processor in the meantime. It has to
    /// call [`Self::take_revocation`] soon after its kick is raised, and must
    /// not wait for another processor.
    pub fn begin_direct_stores(&self) -> bool {
        let processor = &self.slot.processor;
        processor.active.store(true, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        processor.obey()
    }

    pub fn end_direct_stores(&self) {
        self.slot.processor.active.store(false, Ordering::Release);
    }

    /// Whether all pointers of the processor became invalid since the last
    /// call. The caller does not use them again.
    pub fn take_revocation(&self) -> bool {
        self.slot.processor.obey()
    }

    /// Whether the processor may store to the page at `host_page` without
    /// reporting it.
    pub fn admits_direct_stores(&self, host_page: usize) -> bool {
        if host_page % PAGE_SIZE != 0 || !self.slot.processor.active.load(Ordering::Relaxed) {
            return false;
        }
        let mut allocations = self.domain.allocations_of(host_page);
        let (Some(allocation), None) = (allocations.next(), allocations.next()) else {
            return false;
        };
        let trackers = &allocation.trackers;
        let modes = trackers.pages.modes.get().unwrap_or_else(|| {
            // A reservation is made under this lock. It finds the table, or
            // the check below finds the reservation.
            let _state = MemoryDomain::allocation_lock(allocation);
            trackers
                .pages
                .modes
                .get_or_init(|| new_modes(allocation.key))
        });
        modes[page_index(allocation.key, host_page)].load(Ordering::SeqCst) == DIRECT
            && trackers.pages.refusals.load(Ordering::SeqCst) == 0
            && !write_watches_active()
            && !trackers.has_page_reservation(host_page)
    }

    /// Let processors store to the page at `host_page` directly again at once, if
    /// no monitor has a reservation in it. Granules that are open there are closed.
    pub fn readmit_direct_stores(&self, host_page: usize) {
        for allocation in self.domain.allocations_of(host_page) {
            let trackers = &allocation.trackers;
            let mode = trackers.pages.mode(allocation.key, host_page);
            let is_reported = mode.is_some_and(|mode| mode.load(Ordering::Relaxed) >= REPORTED);
            if !is_reported && !trackers.has_page_reservation(host_page) {
                continue;
            }
            // Reservations are made under this lock.
            let mut state = MemoryDomain::allocation_lock(allocation);
            state.open.close(host_page, PAGE_SIZE);
            let Some(mode) = mode else {
                continue;
            };
            if !trackers.has_page_reservation(host_page) {
                // A revocation in progress sets the mode when it is complete.
                let readmit = |mode: u8| (mode >= REPORTED).then_some(DIRECT);
                let _ = mode.fetch_update(Ordering::SeqCst, Ordering::Relaxed, readmit);
            }
        }
    }

    /// Take the pointers to the page at `address` from all other processors,
    /// and wait until none of them can use one. Those of the owner become
    /// invalid as well.
    ///
    /// Processors can store to the page directly again after enough reported
    /// stores. A caller that needs reports for longer first publishes
    /// something that they look at after [`Self::admits_direct_stores`].
    pub fn end_direct_stores_to(&self, address: u64) {
        let byte = Reservation { address, size: 1 };
        if let Some(physical) = self.domain.physical_reservation(byte, self.granule) {
            self.domain.request_reports(Some(&self.slot), &physical);
        }
    }

    /// End the use of all address translations that the other processors of the
    /// memory have cached, as a broadcast TLB invalidation does. Waits until
    /// none of them can use a pointer that it got earlier.
    ///
    /// The others notice it in [`Self::translation_changes`]. The caller must
    /// not be between [`Self::begin_direct_stores`] and
    /// [`Self::end_direct_stores`], because another processor could wait for it
    /// in the same way.
    pub fn end_translations(&self) {
        fence(Ordering::SeqCst);
        for allocation in &self.domain.allocations {
            let processors = processors_of(allocation, Some(&self.slot));
            for slot in &processors {
                slot.processor.translations.fetch_add(1, Ordering::SeqCst);
            }
            revoke_pointers_of(&processors);
        }
    }

    /// Number of calls of [`Self::end_translations`] by other processors, each
    /// counted once or more. A processor that caches translations drops them
    /// when the number is different after [`Self::begin_direct_stores`] or
    /// [`Self::take_revocation`].
    pub fn translation_changes(&self) -> u64 {
        self.slot.processor.translations.load(Ordering::SeqCst)
    }

    /// [`MemoryDomain::write`] of the processor that owns the monitor.
    pub fn write(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        bytes: &[u8],
    ) -> Result<(), GuestMemoryError> {
        self.write_from(memory, address, bytes, None)
    }

    /// [`Self::write`] for the processor with the kick `origin`; see
    /// [`MemoryDomain::write_from`].
    pub fn write_from(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        bytes: &[u8],
        origin: Option<&Arc<VcpuKick>>,
    ) -> Result<(), GuestMemoryError> {
        self.domain.write_from(memory, address, bytes, origin)?;
        self.count_report(memory, address);
        Ok(())
    }

    /// Account for a store of the processor that was reported.
    pub(super) fn count_report(&self, memory: &GuestMemoryMmap, address: u64) {
        self.domain.count_report(memory, address);
    }
}
