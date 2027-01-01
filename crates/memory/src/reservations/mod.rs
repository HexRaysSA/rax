//! Shared physical-memory exclusive monitors.
//!
//! Views retain their own address maps but share allocation locks. Acquire those
//! locks in host-address order, then monitor slots. No device or translation
//! callback runs under these locks. External raw aliases remain caller-owned.
//! Compiled code can make exclusive accesses without the locks, see [`OpenGranule`].
use super::atomic_ram;
use super::code_pages::CodePageDirectory;
pub use rax_core::sync::kick::VcpuKick;
use rax_core::sync::kick::kick_bits;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};
use vm_memory::{GuestAddress, GuestMemory, GuestMemoryError, GuestMemoryMmap, GuestMemoryRegion};

mod atomic;
mod device;
mod direct;
mod journal;
mod open_granules;
mod processors;
mod write_watch;

pub use device::DeviceMemory;
pub(crate) use direct::DirectWriters;
pub use direct::DirectWrites;
pub use journal::DeviceJournal;
pub use open_granules::{OpenGranule, OpenedGranule};
pub use write_watch::{WriteSnapshot, WriteWatch};

/// Raw RAM fast paths use tracked stores while a stopped-writer-created
/// register-image observer is live. This also covers aliased memory views.
#[inline]
pub fn write_watches_active() -> bool {
    write_watch::active()
}

/// Process-wide count of armed exclusive monitor reservations.
static ACTIVE_RESERVATIONS: AtomicUsize = AtomicUsize::new(0);

/// Fast lock-free predicate indicating whether any exclusive reservation is
/// currently armed anywhere in the process.
#[inline]
pub fn reservations_active() -> bool {
    ACTIVE_RESERVATIONS.load(Ordering::Relaxed) != 0
}

const PAGE_RES_BUCKETS: usize = 4096;
const PAGE_RES_MASK: usize = PAGE_RES_BUCKETS - 1;

#[inline]
fn page_res_bucket(host_addr: usize) -> usize {
    let pfn = host_addr >> 12;
    (pfn ^ (pfn >> 12) ^ (pfn >> 24)) & PAGE_RES_MASK
}

// Even an unwinding host callback must release its writer count.
struct PageWriter<'a>(&'a AtomicU32);

impl Drop for PageWriter<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

struct AllocationTrackers {
    frozen: AtomicBool,
    has_registered_monitors: AtomicBool,
    /// Live monitors, whatever view of the allocation they belong to.
    monitors: AtomicU32,
    active_monitors: AtomicU32,
    page_res_counts: Box<[AtomicU32; PAGE_RES_BUCKETS]>,
    page_writers: Box<[AtomicU32; PAGE_RES_BUCKETS]>,
    direct_writers: DirectWriters,
    pages: processors::DirectPages,
}

impl AllocationTrackers {
    fn new() -> Self {
        let buckets: Box<[AtomicU32; PAGE_RES_BUCKETS]> = (0..PAGE_RES_BUCKETS)
            .map(|_| AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("exact bucket count"));
        let writers: Box<[AtomicU32; PAGE_RES_BUCKETS]> = (0..PAGE_RES_BUCKETS)
            .map(|_| AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("exact bucket count"));
        Self {
            frozen: AtomicBool::new(false),
            has_registered_monitors: AtomicBool::new(false),
            monitors: AtomicU32::new(0),
            active_monitors: AtomicU32::new(0),
            page_res_counts: buckets,
            page_writers: writers,
            direct_writers: DirectWriters::default(),
            pages: processors::DirectPages::default(),
        }
    }

    #[inline]
    fn has_page_reservation(&self, host_addr: usize) -> bool {
        self.active_monitors.load(Ordering::Relaxed) != 0
            && self.page_res_counts[page_res_bucket(host_addr)].load(Ordering::Acquire) != 0
    }
}

/// Matches AArch64 CTR_EL0.ERG=4; RISC-V uses the same 64-byte reservation set.
const GRANULE: usize = 64;
type Identity = Vec<(u64, u64, usize)>;
type PhysicalKey = (usize, usize);

#[derive(Clone)]
pub(super) struct MonitorWake {
    event: Arc<AtomicBool>,
    kick: Arc<VcpuKick>,
}

struct SlotEntry {
    reservation: Mutex<Option<PhysicalReservation>>,
    on_invalidate: OnceLock<MonitorWake>,
    trackers: Vec<(PhysicalKey, Arc<AllocationTrackers>)>,
    /// Set for the monitor of a processor.
    registration: OnceLock<Registration>,
    processor: processors::Processor,
}

/// Keeps a monitor in the numbers of live monitors.
struct Registration {
    allocations: Vec<Arc<AllocationTrackers>>,
    /// `MemoryDomain::monitors` of the domain that registered the monitor.
    view: Arc<AtomicU32>,
}

impl Registration {
    fn new(domain: &MemoryDomain) -> Self {
        let allocations = domain.allocations.iter();
        let registration = Self {
            allocations: allocations
                .map(|allocation| Arc::clone(&allocation.trackers))
                .collect(),
            view: Arc::clone(&domain.monitors),
        };
        for count in registration.counts() {
            count.fetch_add(1, Ordering::SeqCst);
        }
        registration
    }

    fn counts(&self) -> impl Iterator<Item = &AtomicU32> {
        let allocations = self.allocations.iter().map(|trackers| &trackers.monitors);
        allocations.chain(std::iter::once(&*self.view))
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        for count in self.counts() {
            count.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

impl SlotEntry {
    fn new(trackers: Vec<(PhysicalKey, Arc<AllocationTrackers>)>) -> Self {
        Self {
            reservation: Mutex::new(None),
            on_invalidate: OnceLock::new(),
            trackers,
            registration: OnceLock::new(),
            processor: processors::Processor::default(),
        }
    }

    fn increment_counts(&self, res: &PhysicalReservation) {
        ACTIVE_RESERVATIONS.fetch_add(1, Ordering::SeqCst);
        let mut seen_pages = [usize::MAX; 16];
        let mut page_count = 0usize;
        for &g in &res.granules[..usize::from(res.count)] {
            let page = g & !0xFFF;
            if !seen_pages[..page_count].contains(&page) {
                seen_pages[page_count] = page;
                page_count += 1;
            }
        }
        for (key, tr) in &self.trackers {
            let overlaps_alloc = res.granules[..usize::from(res.count)].iter().any(|&g| {
                (g as u128) < key.1 as u128 && (g as u128) + (res.granule as u128) > key.0 as u128
            });
            if !overlaps_alloc {
                continue;
            }
            tr.active_monitors.fetch_add(1, Ordering::SeqCst);
            for &page in &seen_pages[..page_count] {
                if (page as u128) < key.1 as u128 && (page as u128) + 4096 > key.0 as u128 {
                    let bucket = page_res_bucket(page);
                    tr.page_res_counts[bucket].fetch_add(1, Ordering::SeqCst);
                    // Wait for any lock-free fast-path writer on this page
                    // bucket that observed `page_res_counts == 0` to finish
                    // its RAM store before our exclusive load reads RAM.
                    while tr.page_writers[bucket].load(Ordering::SeqCst) != 0 {
                        std::hint::spin_loop();
                    }
                }
            }
        }
    }

    fn decrement_counts(&self, res: &PhysicalReservation) {
        let mut seen_pages = [usize::MAX; 16];
        let mut page_count = 0usize;
        for &g in &res.granules[..usize::from(res.count)] {
            let page = g & !0xFFF;
            if !seen_pages[..page_count].contains(&page) {
                seen_pages[page_count] = page;
                page_count += 1;
            }
        }
        for (key, tr) in &self.trackers {
            let overlaps_alloc = res.granules[..usize::from(res.count)].iter().any(|&g| {
                (g as u128) < key.1 as u128 && (g as u128) + (res.granule as u128) > key.0 as u128
            });
            if !overlaps_alloc {
                continue;
            }
            for &page in &seen_pages[..page_count] {
                if (page as u128) < key.1 as u128 && (page as u128) + 4096 > key.0 as u128 {
                    let _ = tr.page_res_counts[page_res_bucket(page)].try_update(
                        Ordering::AcqRel,
                        Ordering::Acquire,
                        |c| c.checked_sub(1),
                    );
                }
            }
            let _ = tr
                .active_monitors
                .try_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));
        }
        let _ = ACTIVE_RESERVATIONS
            .try_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));
    }

    fn set(&self, next: Option<PhysicalReservation>) -> Option<PhysicalReservation> {
        let mut guard = slot_lock(self);
        let prev = *guard;
        if let Some(ref old) = prev {
            self.decrement_counts(old);
        }
        if let Some(ref new_res) = next {
            self.increment_counts(new_res);
        }
        *guard = next;
        prev
    }

    fn take(&self) -> Option<PhysicalReservation> {
        let mut guard = slot_lock(self);
        let prev = guard.take();
        if let Some(ref old) = prev {
            self.decrement_counts(old);
        }
        prev
    }
}

impl Drop for SlotEntry {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.reservation.lock() {
            if let Some(old) = guard.take() {
                self.decrement_counts(&old);
            }
        }
    }
}

type Slot = SlotEntry;

pub(super) fn notify_invalidated_kicks(kicks: Vec<MonitorWake>) {
    for wake in kicks {
        // ARM ARM B2.9.5: clearing a PE's global exclusive monitor generates a
        // WFE wakeup event on that PE.
        // Publish the guest latch before waking a parked worker. The worker
        // may drain the host notification before the guest executes WFE.
        wake.event.store(true, Ordering::Release);
        wake.kick.raise(kick_bits::WAKE);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Reservation {
    pub address: u64,
    pub size: u8,
}
impl Reservation {
    /// Whether an access can make this reservation. Most are aligned. An AArch64
    /// CPU with `FEAT_LSE2` permits others in a block of 16 bytes, which is part
    /// of one granule and one page.
    pub fn valid(self) -> bool {
        const BLOCK: u64 = 16;

        matches!(self.size, 1 | 2 | 4 | 8 | 16)
            && self.address % BLOCK + u64::from(self.size) <= BLOCK
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PhysicalReservation {
    logical: Reservation,
    granule: usize,
    // At most 16 distinct allocations/granules for the largest 16-byte access.
    granules: [usize; 16],
    count: u8,
}
impl PhysicalReservation {
    fn overlaps(&self, address: usize, size: usize) -> bool {
        let start = address as u128;
        self.granules[..usize::from(self.count)]
            .iter()
            .any(|&granule| {
                start < granule as u128 + self.granule as u128
                    && start + size as u128 > granule as u128
            })
    }
}
fn slot_lock(slot: &Slot) -> MutexGuard<'_, Option<PhysicalReservation>> {
    match slot.reservation.lock() {
        Ok(guard) => guard,
        Err(error) => {
            let mut guard = error.into_inner();
            if let Some(old) = guard.take() {
                slot.decrement_counts(&old);
            }
            slot.reservation.clear_poison();
            guard
        }
    }
}
#[derive(Default)]
struct State {
    monitors: Vec<Weak<Slot>>,
    writes: Vec<Weak<write_watch::WatchedWrites>>,
    open: open_granules::OpenGranules,
}
struct Allocation {
    key: PhysicalKey,
    state: Arc<Mutex<State>>,
    trackers: Arc<AllocationTrackers>,
}
struct AllocationRange {
    end: usize,
    state: Weak<Mutex<State>>,
    trackers: Weak<AllocationTrackers>,
}
#[derive(Default)]
struct Registry {
    views: BTreeMap<Identity, Weak<MemoryDomain>>,
    allocations: BTreeMap<usize, AllocationRange>,
}
fn registry() -> &'static Mutex<Registry> {
    static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
    REGISTRY.get_or_init(Default::default)
}

impl std::fmt::Debug for MemoryDomain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryDomain")
            .field("allocations", &self.allocations.len())
            .finish()
    }
}

pub struct MemoryDomain {
    allocations: Vec<Allocation>,
    // Retaining every mapping prevents host-address reuse while locks are live.
    _backing: GuestMemoryMmap,
    /// Compiled pages of `_backing`, looked up by the first tracked store.
    code_pages: OnceLock<Arc<CodePageDirectory>>,
    /// Live monitors that this domain registered.
    monitors: Arc<AtomicU32>,
    device_journal: DeviceJournal,
}
enum DomainGuards<'a> {
    One(MutexGuard<'a, State>),
    Many(Vec<MutexGuard<'a, State>>),
}
impl<'a> DomainGuards<'a> {
    fn states(&mut self) -> &mut [MutexGuard<'a, State>] {
        match self {
            Self::One(state) => std::slice::from_mut(state),
            Self::Many(states) => states,
        }
    }
}
fn physical_key(region: &vm_memory::GuestRegionMmap) -> PhysicalKey {
    let start = region.as_ptr() as usize;
    // A live mapping cannot wrap the host address space. Round only lock
    // coverage, never a guest read/write, to include the reservation granule.
    let end = start
        .checked_add(region.len() as usize)
        .and_then(|end| end.checked_add(GRANULE - 1))
        .expect("live mapping fits the host address space")
        & !(GRANULE - 1);
    (start & !(GRANULE - 1), end)
}

fn regions(memory: &GuestMemoryMmap) -> impl Iterator<Item = (u64, u64, usize)> + '_ {
    memory.iter().map(|region| {
        (
            region.start_addr().0,
            region.len(),
            region.as_ptr() as usize,
        )
    })
}

fn identity(memory: &GuestMemoryMmap) -> Identity {
    regions(memory).collect()
}
impl MemoryDomain {
    pub fn for_memory(memory: &GuestMemoryMmap) -> Arc<Self> {
        let mut registry = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let key = identity(memory);
        if let Some(domain) = registry.views.get(&key).and_then(Weak::upgrade) {
            return domain;
        }
        registry.views.retain(|_, value| value.strong_count() != 0);
        registry
            .allocations
            .retain(|_, value| value.state.strong_count() != 0);
        let mut allocations = BTreeMap::new();
        for region in memory.iter() {
            let (start, end) = physical_key(region);
            // Existing ranges are disjoint and never resized while live.
            // A larger or sliced view reuses every overlapping range and adds
            // locks only for uncovered gaps; existing owners keep their locks.
            let existing: Vec<_> = registry
                .allocations
                .range(..end)
                .filter(|(_, range)| range.end > start)
                .filter_map(|(&base, range)| {
                    let state = range.state.upgrade()?;
                    let trackers = range.trackers.upgrade()?;
                    Some((base, range.end, state, trackers))
                })
                .collect();
            let mut cursor = start;
            for (base, limit, state, trackers) in existing {
                if cursor < base {
                    let fresh = Arc::new(Mutex::new(State::default()));
                    let fresh_tr = Arc::new(AllocationTrackers::new());
                    registry.allocations.insert(
                        cursor,
                        AllocationRange {
                            end: base,
                            state: Arc::downgrade(&fresh),
                            trackers: Arc::downgrade(&fresh_tr),
                        },
                    );
                    allocations.insert(cursor, (base, fresh, fresh_tr));
                }
                allocations.insert(base, (limit, state, trackers));
                cursor = cursor.max(limit.min(end));
            }
            if cursor < end {
                let fresh = Arc::new(Mutex::new(State::default()));
                let fresh_tr = Arc::new(AllocationTrackers::new());
                registry.allocations.insert(
                    cursor,
                    AllocationRange {
                        end,
                        state: Arc::downgrade(&fresh),
                        trackers: Arc::downgrade(&fresh_tr),
                    },
                );
                allocations.insert(cursor, (end, fresh, fresh_tr));
            }
        }
        let domain = Arc::new(Self {
            allocations: allocations
                .into_iter()
                .map(|(start, (end, state, trackers))| Allocation {
                    key: (start, end),
                    state,
                    trackers,
                })
                .collect(),
            _backing: memory.clone(),
            code_pages: OnceLock::new(),
            monitors: Arc::default(),
            device_journal: DeviceJournal::default(),
        });
        registry.views.insert(key, Arc::downgrade(&domain));
        domain
    }

    /// What [`DeviceMemory`], [`write_from_device`] and `write_scatter` store.
    pub fn device_journal(&self) -> &DeviceJournal {
        &self.device_journal
    }

    /// Report a finished store to the directory of compiled pages. `memory` is
    /// the memory of this domain or another view of it.
    fn notify_code_pages(&self, memory: &GuestMemoryMmap, address: u64, len: usize) {
        self.notify_code_pages_from(memory, address, len, None);
    }

    /// [`Self::notify_code_pages`] for a store of the processor with the kick
    /// `origin`, which finds changes of its own code by itself.
    fn notify_code_pages_from(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        len: usize,
        origin: Option<&Arc<VcpuKick>>,
    ) {
        if regions(memory).eq(regions(&self._backing)) {
            // The search takes much longer than the store.
            self.code_pages
                .get_or_init(|| CodePageDirectory::for_memory(memory))
                .notify_write_memory(memory, address, len, origin);
        } else {
            CodePageDirectory::for_memory(memory).notify_write_memory(memory, address, len, origin);
        }
    }

    /// Lock-free check whether any exclusive monitor is armed on the 4 KiB
    /// physical page containing `host_addr`. Used by JIT fast-TLBs to refuse
    /// caching direct-write host pointers to reserved pages.
    #[inline]
    pub fn has_page_reservation(&self, host_addr: usize) -> bool {
        if !reservations_active() {
            return false;
        }
        self.allocations.iter().any(|alloc| {
            host_addr >= alloc.key.0
                && host_addr < alloc.key.1
                && alloc.trackers.has_page_reservation(host_addr)
        })
    }

    #[inline]
    fn has_page_reservation_range(&self, host_addr: usize, len: usize) -> bool {
        if !reservations_active() || len == 0 {
            return false;
        }
        let first_page = host_addr & !0xFFF;
        let last_page = host_addr.saturating_add(len - 1) & !0xFFF;
        let mut page = first_page;
        loop {
            if self.has_page_reservation(page) {
                return true;
            }
            if page == last_page {
                return false;
            }
            page = page.saturating_add(4096);
        }
    }

    #[inline]
    pub fn has_registered_monitors(&self) -> bool {
        self.allocations
            .iter()
            .any(|a| a.trackers.has_registered_monitors.load(Ordering::Relaxed))
    }

    fn allocation_monitors(&self) -> impl Iterator<Item = u32> {
        self.allocations
            .iter()
            .map(|allocation| allocation.trackers.monitors.load(Ordering::SeqCst))
    }

    /// Number that changes when a processor registers a monitor for memory of
    /// this domain, also through another view of its allocations. A processor
    /// that is not registered yet has not accessed the memory. Callers poll this
    /// number often, so the load does not wait for their own stores.
    pub fn registrations(&self) -> usize {
        self.allocations
            .iter()
            .map(|allocation| allocation.trackers.monitors.load(Ordering::Acquire) as usize)
            .sum()
    }

    /// Whether another processor than the one with a monitor of this domain
    /// can access the memory, also through another view of it. This takes no
    /// lock.
    pub fn has_several_monitors(&self) -> bool {
        self.allocation_monitors().any(|count| count > 1)
    }

    /// Whether a processor accesses allocations of this memory through another
    /// view of them. Its stores are not reported to the directory of compiled
    /// pages of this view.
    pub fn has_monitors_of_other_views(&self) -> bool {
        let own = self.monitors.load(Ordering::SeqCst);
        self.allocation_monitors().any(|count| count > own)
    }

    /// Whether at most one live monitor can reserve bytes of this memory, also
    /// through other views of its allocations. The owner of that monitor can
    /// then store without a notification while it holds no reservation.
    pub fn has_single_monitor(&self) -> bool {
        self.lock().has_single_monitor()
    }

    /// Whether each live monitor that can reserve bytes of this memory, also
    /// through other views of its allocations, is one of `monitors`.
    pub fn has_only_monitors<'a>(
        &self,
        monitors: impl Iterator<Item = &'a Monitor> + Clone,
    ) -> bool {
        self.lock().states().iter().all(|state| {
            let known = |slot: &Weak<SlotEntry>| {
                slot.strong_count() == 0
                    || monitors
                        .clone()
                        .any(|monitor| std::ptr::eq(slot.as_ptr(), Arc::as_ptr(&monitor.slot)))
            };
            state.monitors.iter().all(known)
        })
    }

    fn allocation_lock(allocation: &Allocation) -> MutexGuard<'_, State> {
        match allocation.state.lock() {
            Ok(guard) => guard,
            Err(error) => {
                let mut guard = error.into_inner();
                guard.open.close_all();
                for monitor in guard.monitors.iter().filter_map(Weak::upgrade) {
                    monitor.take();
                }
                for writes in guard.writes.iter().filter_map(Weak::upgrade) {
                    writes.invalidate();
                }
                allocation.state.clear_poison();
                guard
            }
        }
    }
    fn lock(&self) -> DomainGuards<'_> {
        if let [allocation] = self.allocations.as_slice() {
            return DomainGuards::One(Self::allocation_lock(allocation));
        }
        DomainGuards::Many(self.allocations.iter().map(Self::allocation_lock).collect())
    }
    pub fn freeze(&self) -> FrozenDomain<'_> {
        self.exclude_direct_writes();
        self.refuse_direct_stores();
        let mut state = self.lock();
        state.close_all_granules();
        // Allocation identity spans aliased maps. Close admission before
        // draining writers. A writer either sees frozen and takes the lock,
        // or its SeqCst increment precedes our scan of the same bucket.
        for allocation in &self.allocations {
            allocation.trackers.frozen.store(true, Ordering::SeqCst);
            for writers in allocation.trackers.page_writers.iter() {
                while writers.load(Ordering::SeqCst) != 0 {
                    std::thread::yield_now();
                }
            }
        }
        FrozenDomain {
            domain: self,
            state,
        }
    }
    fn physical_address(memory: &GuestMemoryMmap, address: u64) -> Option<usize> {
        let region = memory.find_region(GuestAddress(address))?;
        (region.as_ptr() as usize).checked_add((address - region.start_addr().0) as usize)
    }
    fn physical_reservation(
        &self,
        logical: Reservation,
        granule: usize,
    ) -> Option<PhysicalReservation> {
        if !logical.valid() {
            return None;
        }
        let mut result = PhysicalReservation {
            logical,
            granule,
            granules: [0; 16],
            count: 0,
        };
        for offset in 0..u64::from(logical.size) {
            let physical =
                Self::physical_address(&self._backing, logical.address + offset)? & !(granule - 1);
            if !result.granules[..usize::from(result.count)].contains(&physical) {
                result.granules[usize::from(result.count)] = physical;
                result.count += 1;
            }
        }
        Some(result)
    }
    pub fn same_backing(&self, other: &GuestMemoryMmap, reservation: Reservation) -> bool {
        reservation.valid()
            && (0..u64::from(reservation.size)).all(|offset| {
                let address = reservation.address + offset;
                let ours = Self::physical_address(&self._backing, address);
                ours.is_some() && ours == Self::physical_address(other, address)
            })
    }
    pub fn register(self: &Arc<Self>) -> Monitor {
        self.register_with_granule(GRANULE)
    }

    /// The V68 monitor covers only the bytes of the reserved word or
    /// doubleword (PRM Table 5-15). It shares the allocation locks with
    /// wider monitors, including on aliased views and across mapping edges.
    pub fn register_exact(self: &Arc<Self>) -> Monitor {
        self.register_with_granule(1)
    }

    fn register_with_granule(self: &Arc<Self>, granule: usize) -> Monitor {
        let trackers: Vec<_> = self
            .allocations
            .iter()
            .map(|a| (a.key, a.trackers.clone()))
            .collect();
        let slot = Arc::new(SlotEntry::new(trackers));
        for alloc in &self.allocations {
            alloc
                .trackers
                .has_registered_monitors
                .store(true, Ordering::SeqCst);
        }
        self.drain_direct_writes();
        let mut guards = self.lock();
        for state in guards.states() {
            state.monitors.retain(|slot| slot.strong_count() != 0);
            state.monitors.push(Arc::downgrade(&slot));
        }
        // Whoever sees the new numbers also finds the monitor in the lists.
        let registration = Registration::new(self);
        assert!(slot.registration.set(registration).is_ok(), "new monitor");
        drop(guards);
        Monitor {
            domain: self.clone(),
            granule,
            slot,
        }
    }

    fn invalidate_collecting(
        &self,
        guards: &mut DomainGuards<'_>,
        address: u64,
        size: usize,
        wakes: &mut Vec<MonitorWake>,
    ) {
        let mut done = 0;
        while done < size {
            // Whole-range admission precedes every caller's invalidation.
            let current = address + done as u64;
            let region = self
                ._backing
                .find_region(GuestAddress(current))
                .expect("preflight admitted this immutable backing region");
            let offset = current - region.start_addr().0;
            let count = ((region.len() - offset) as usize).min(size - done);
            let physical = region.as_ptr() as usize + offset as usize;
            self.invalidate_physical_collecting(guards, physical, count, wakes);
            done += count;
        }
    }

    fn invalidate_physical_collecting(
        &self,
        guards: &mut DomainGuards<'_>,
        physical: usize,
        count: usize,
        wakes: &mut Vec<MonitorWake>,
    ) {
        for (index, allocation) in self.allocations.iter().enumerate() {
            if physical as u128 >= allocation.key.1 as u128
                || physical as u128 + count as u128 <= allocation.key.0 as u128
            {
                continue;
            }
            let state = &mut guards.states()[index];
            state.open.close(physical, count);
            state.monitors.retain(|monitor| {
                let Some(monitor) = monitor.upgrade() else {
                    return false;
                };
                let mut cleared = false;
                {
                    let mut slot = slot_lock(&monitor);
                    if slot
                        .as_ref()
                        .is_some_and(|reservation| reservation.overlaps(physical, count))
                    {
                        if let Some(old) = slot.take() {
                            monitor.decrement_counts(&old);
                            cleared = true;
                        }
                    }
                }
                if cleared && let Some(wake) = monitor.on_invalidate.get() {
                    wakes.push(wake.clone());
                }
                true
            });
            state.writes.retain(|writes| {
                let Some(writes) = writes.upgrade() else {
                    return false;
                };
                writes.record(physical, count);
                true
            });
        }
    }

    /// Notify overlapping exclusive monitors and write watches after a fast-path
    /// host-pointer store to `[host_addr, host_addr + len)`.
    ///
    /// Fast path is lock-free when no monitors or watches are active on this
    /// domain (and fence-free when no monitors have ever been registered).
    #[inline]
    pub fn notify_host_write(&self, host_addr: usize, len: usize) {
        if len == 0 {
            return;
        }
        if !write_watches_active() && !self.has_registered_monitors() {
            return;
        }
        self.notify_host_write_slow(host_addr, len);
    }

    #[cold]
    fn notify_host_write_slow(&self, host_addr: usize, len: usize) {
        if !write_watches_active() {
            // Dekker fence paired with Monitor::read_exclusive's SeqCst increment.
            fence(Ordering::SeqCst);
            if !self.has_page_reservation_range(host_addr, len) {
                return;
            }
        }
        let mut wakes = Vec::new();
        {
            let mut guards = self.lock();
            self.invalidate_physical_collecting(&mut guards, host_addr, len, &mut wakes);
        }
        notify_invalidated_kicks(wakes);
    }

    /// Announce a write within one page that no monitor, write watch or freezer
    /// has to see. New ones wait until the result is dropped. Returns `None`
    /// when the write needs the allocation locks.
    #[inline]
    fn begin_unobserved_write(&self, host_addr: usize, len: usize) -> Option<PageWriter<'_>> {
        if write_watches_active() || (host_addr & 0xFFF) + len > 4096 {
            return None;
        }
        let alloc = self.allocations.iter().find(|alloc| {
            (host_addr as u128) >= alloc.key.0 as u128
                && (host_addr as u128) + (len as u128) <= alloc.key.1 as u128
        })?;
        let bucket = page_res_bucket(host_addr);
        let writers = &alloc.trackers.page_writers[bucket];
        writers.fetch_add(1, Ordering::SeqCst);
        // Dropped before the caller waits on a freezer's lock.
        let writer = PageWriter(writers);
        let unobserved = !alloc.trackers.frozen.load(Ordering::SeqCst)
            && alloc.trackers.page_res_counts[bucket].load(Ordering::SeqCst) == 0;
        unobserved.then_some(writer)
    }

    /// Execute a host-pointer RAM write coherently with concurrent LL/SC
    /// exclusive monitors and write watches.
    ///
    /// Publish writers even before the first monitor is registered. Checkpoint
    /// publication must exclude writes through every alias of the allocation.
    /// The callback must only perform the RAM operation and never reenter
    /// the domain, since the slow path calls it under the allocation locks.
    #[inline]
    pub fn with_coherent_host_write<R>(
        &self,
        host_addr: usize,
        len: usize,
        write_fn: impl FnOnce() -> R,
    ) -> R {
        if len == 0 {
            return write_fn();
        }
        if let Some(_writer) = self.begin_unobserved_write(host_addr, len) {
            return write_fn();
        }
        let mut wakes = Vec::new();
        let result = {
            let mut guards = self.lock();
            self.invalidate_physical_collecting(&mut guards, host_addr, len, &mut wakes);
            write_fn()
        };
        notify_invalidated_kicks(wakes);
        result
    }

    /// Store `bytes` and tell the monitors, the write watches and the owners of
    /// compiled code.
    pub fn write(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        bytes: &[u8],
    ) -> Result<(), GuestMemoryError> {
        self.write_from(memory, address, bytes, None)
    }

    /// [`Self::write`] for the processor with the kick `origin`, which finds
    /// changes of its own code by itself and is not kicked for them.
    pub fn write_from(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        bytes: &[u8],
        origin: Option<&Arc<VcpuKick>>,
    ) -> Result<(), GuestMemoryError> {
        self.store(memory, address, bytes)?;
        self.notify_code_pages_from(memory, address, bytes.len(), origin);
        Ok(())
    }

    /// [`Self::write`] for something that is no processor. The
    /// [`Self::device_journal`] tells the store to a tool that observes
    /// execution, which only sees those of instructions otherwise.
    pub fn write_from_device(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        bytes: &[u8],
    ) -> Result<(), GuestMemoryError> {
        self.write(memory, address, bytes)?;
        self.device_journal.add(address, bytes.len());
        Ok(())
    }

    /// Store `bytes` for a caller that reports them to the owners of compiled
    /// code. Monitors and write watches are told here.
    fn store(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        bytes: &[u8],
    ) -> Result<(), GuestMemoryError> {
        preflight_write(memory, address, bytes.len())?;
        // Single-page coherent fast path: avoids `domain.lock()` when the target
        // page has no active reservation, while preserving strict linearizability
        // with concurrent `read_exclusive`/`write_exclusive`.
        if let Some(region) = memory.find_region(GuestAddress(address)) {
            let offset = (address - region.start_addr().0) as usize;
            if offset + bytes.len() <= region.len() as usize {
                let ptr = unsafe { region.as_ptr().add(offset) };
                self.with_coherent_host_write(ptr as usize, bytes.len(), || {
                    // SAFETY: preflight verified the single-region bounds.
                    unsafe { atomic_ram::write_bytes_relaxed_ptr(ptr, bytes) };
                });
                return Ok(());
            }
        }

        let mut wakes = Vec::new();
        let res = {
            let mut state = self.lock();
            self.invalidate_collecting(&mut state, address, bytes.len(), &mut wakes);
            atomic_ram::write_bytes_relaxed(memory, address, bytes)
        };
        notify_invalidated_kicks(wakes);
        res
    }

    pub fn read_modify_write(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        size: u8,
        operation: crate::mmio::MmioRmwOp,
    ) -> rax_core::error::Result<Vec<u8>> {
        operation.validate(size)?;
        preflight_write(memory, address, usize::from(size))?;
        let pages = self
            .spanned_pages(address, usize::from(size))
            .ok_or(GuestMemoryError::InvalidGuestAddress(GuestAddress(address)))?;
        let mut wakes = Vec::new();
        let old = {
            let mut state = self.lock_reporting(None, &pages);
            state.close_pages_of(&pages);
            let _excluded = self.exclude_stores(pages);
            let mut old = vec![0; usize::from(size)];
            atomic_ram::read_bytes_relaxed(memory, address, &mut old)?;
            let mut new = old.clone();
            operation.apply(&mut new)?;
            self.invalidate_collecting(&mut state, address, new.len(), &mut wakes);
            atomic_ram::write_bytes_relaxed(memory, address, &new)?;
            old
        };
        notify_invalidated_kicks(wakes);
        self.notify_code_pages(memory, address, usize::from(size));
        Ok(old)
    }
}

pub struct FrozenDomain<'a> {
    domain: &'a MemoryDomain,
    state: DomainGuards<'a>,
}
impl Drop for FrozenDomain<'_> {
    fn drop(&mut self) {
        for allocation in &self.domain.allocations {
            allocation.trackers.frozen.store(false, Ordering::Release);
        }
        self.domain.admit_direct_stores();
        self.domain.admit_direct_writes();
    }
}

impl FrozenDomain<'_> {
    pub fn owns(&self, monitor: &Monitor) -> bool {
        std::ptr::eq(self.domain, Arc::as_ptr(&monitor.domain))
    }
    pub fn admits(&self, reservation: Reservation) -> bool {
        if !reservation.valid() {
            return false;
        }
        for offset in 0..u64::from(reservation.size) {
            let Some(_region) = self
                .domain
                ._backing
                .find_region(GuestAddress(reservation.address + offset))
            else {
                return false;
            };
            #[cfg(unix)]
            if _region.prot() & libc::PROT_READ == 0 {
                return false;
            }
        }
        true
    }
    pub fn restore(&self, monitor: &Monitor, reservation: Option<Reservation>) {
        debug_assert!(self.owns(monitor));
        debug_assert!(reservation.is_none_or(|value| self.admits(value)));
        let next = reservation
            .and_then(|value| monitor.domain.physical_reservation(value, monitor.granule));
        if let Some(reservation) = &next {
            self.domain.assume_reports(reservation);
        }
        monitor.slot.set(next);
    }
    pub fn write(&mut self, address: u64, bytes: &[u8]) -> Result<(), GuestMemoryError> {
        // Validate the layout, but defer Windows commitment until the
        // comparison below finds bytes that actually need a store. Otherwise
        // restoring a sparse checkpoint materializes all 4 GiB of padding.
        preflight_access(&self.domain._backing, address, bytes.len(), Access::Restore)?;
        let mut wakes = Vec::new();
        self.domain
            .invalidate_collecting(&mut self.state, address, bytes.len(), &mut wakes);
        #[cfg(unix)]
        let readable = self
            .domain
            ._backing
            .iter()
            .all(|region| region.prot() & libc::PROT_READ != 0);
        #[cfg(not(unix))]
        let readable = true;
        const CHUNK: usize = 64 * 1024;
        let mut previous = [0; CHUNK];
        for (index, chunk) in bytes.chunks(CHUNK).enumerate() {
            let current = address + (index * CHUNK) as u64;
            if readable {
                super::read_checkpoint_memory(
                    &self.domain._backing,
                    current,
                    &mut previous[..chunk.len()],
                )?;
                if previous[..chunk.len()] == *chunk {
                    continue;
                }
            }
            atomic_ram::write_bytes_relaxed(&self.domain._backing, current, chunk)?;
            // Processors that stay alive over a restore keep compiled code.
            self.domain
                .notify_code_pages(&self.domain._backing, current, chunk.len());
        }
        notify_invalidated_kicks(wakes);
        Ok(())
    }
}

/// Write physical RAM while invalidating registered software exclusive monitors.
/// Raw mmap aliases require callers to provide equivalent writer coordination.
pub fn write(memory: &GuestMemoryMmap, address: u64, bytes: &[u8]) -> Result<(), GuestMemoryError> {
    MemoryDomain::for_memory(memory).write(memory, address, bytes)
}

/// [`write()`] for a device or for a service of the platform, see
/// [`MemoryDomain::write_from_device`].
pub fn write_from_device(
    memory: &GuestMemoryMmap,
    address: u64,
    bytes: &[u8],
) -> Result<(), GuestMemoryError> {
    MemoryDomain::for_memory(memory).write_from_device(memory, address, bytes)
}

#[cfg(feature = "debug")]
pub fn write_scatter(
    memory: &GuestMemoryMmap,
    pieces: &[(u64, &[u8])],
) -> Result<(), GuestMemoryError> {
    for &(address, bytes) in pieces {
        preflight_write(memory, address, bytes.len())?;
    }
    let domain = MemoryDomain::for_memory(memory);
    let mut wakes = Vec::new();
    {
        let mut state = domain.lock();
        for &(address, bytes) in pieces {
            domain.invalidate_collecting(&mut state, address, bytes.len(), &mut wakes);
        }
        for &(address, bytes) in pieces {
            atomic_ram::write_bytes_relaxed(memory, address, bytes)?;
        }
    }
    notify_invalidated_kicks(wakes);
    let cpd = CodePageDirectory::for_memory(memory);
    for &(address, bytes) in pieces {
        cpd.notify_write_memory(memory, address, bytes.len(), None);
        domain.device_journal.add(address, bytes.len());
    }
    Ok(())
}

pub fn preflight_write(
    memory: &GuestMemoryMmap,
    address: u64,
    size: usize,
) -> Result<(), GuestMemoryError> {
    preflight_access(memory, address, size, Access::Write)
}

pub fn preflight_read(
    memory: &GuestMemoryMmap,
    address: u64,
    size: usize,
) -> Result<(), GuestMemoryError> {
    preflight_access(memory, address, size, Access::Read)
}

enum Access {
    Read,
    Write,
    Restore,
}

fn preflight_access(
    memory: &GuestMemoryMmap,
    address: u64,
    size: usize,
    access: Access,
) -> Result<(), GuestMemoryError> {
    let mut done = 0;
    while done < size {
        let current = address
            .checked_add(done as u64)
            .ok_or(GuestMemoryError::InvalidGuestAddress(GuestAddress(address)))?;
        let region = memory
            .find_region(GuestAddress(current))
            .ok_or(GuestMemoryError::InvalidGuestAddress(GuestAddress(current)))?;
        #[cfg(unix)]
        {
            let required = match access {
                Access::Read => libc::PROT_READ,
                Access::Write | Access::Restore => libc::PROT_WRITE,
            };
            if region.prot() & required == 0 {
                return Err(GuestMemoryError::InvalidGuestAddress(GuestAddress(current)));
            }
        }
        let offset = current - region.start_addr().0;
        let count = ((region.len() - offset) as usize).min(size - done);
        #[cfg(windows)]
        if !matches!(access, Access::Restore) {
            region.get_slice(vm_memory::MemoryRegionAddress(offset), count)?;
        }
        done += count;
    }
    Ok(())
}

#[derive(Clone)]
pub struct Monitor {
    domain: Arc<MemoryDomain>,
    granule: usize,
    slot: Arc<Slot>,
}
impl std::fmt::Debug for Monitor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Monitor").finish_non_exhaustive()
    }
}

/// An in-process source reservation witness for address-map reconstruction.
/// This retains the source slot, so an intervening writer remains observable.
/// It is deliberately absent from serialized checkpoint formats.
#[derive(Clone)]
pub struct MappingReservation {
    monitor: Monitor,
}
impl Monitor {
    /// Bind a newly allocated cluster monitor to its PE before publication.
    pub fn bind_wfe(&self, event: Arc<AtomicBool>, kick: Arc<VcpuKick>) {
        assert!(
            self.slot
                .on_invalidate
                .set(MonitorWake { event, kick })
                .is_ok()
        );
    }

    pub fn domain(&self) -> &Arc<MemoryDomain> {
        &self.domain
    }

    pub fn mapping_witness(&self) -> MappingReservation {
        MappingReservation {
            monitor: self.clone(),
        }
    }
    pub fn same_backing(&self, other: &GuestMemoryMmap, reservation: Reservation) -> bool {
        self.domain.same_backing(other, reservation)
    }
    pub fn retain_from(&self, witness: &MappingReservation) -> bool {
        let _domain = self.domain.lock();
        let source = *slot_lock(&witness.monitor.slot);
        let mut current = slot_lock(&self.slot);
        let keep = current.is_some() && *current == source;
        if !keep {
            if let Some(old) = current.take() {
                self.slot.decrement_counts(&old);
            }
        }
        keep
    }
    pub fn read(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        buf: &mut [u8],
    ) -> Result<(), GuestMemoryError> {
        // Data-race-free atomic read without contending on the whole-domain lock.
        atomic_ram::read_bytes_relaxed(memory, address, buf)
    }
    /// Read RAM after checking every mapping that contributes bytes.
    pub fn read_protected(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        buf: &mut [u8],
    ) -> Result<(), GuestMemoryError> {
        let base = GuestAddress(address);
        if !buf.is_empty()
            && let Some(region) = memory.find_region(base)
        {
            let offset = address - region.start_addr().0;
            if buf.len() as u64 <= region.len() - offset {
                #[cfg(unix)]
                if region.prot() & libc::PROT_READ == 0 {
                    return Err(GuestMemoryError::InvalidGuestAddress(base));
                }
                #[cfg(windows)]
                region.get_slice(vm_memory::MemoryRegionAddress(offset), buf.len())?;
                let ptr = unsafe { region.as_ptr().add(offset as usize) } as *const u8;
                unsafe { atomic_ram::read_bytes_relaxed_ptr(ptr, buf) };
                return Ok(());
            }
        }
        // Admit the entire span before copying any part of a multi-region read.
        preflight_read(memory, address, buf.len())?;
        atomic_ram::read_bytes_relaxed(memory, address, buf)
    }
    pub fn get(&self) -> Option<Reservation> {
        slot_lock(&self.slot).as_ref().map(|value| value.logical)
    }
    pub fn clear(&self) {
        let _domain = self.domain.lock();
        self.slot.take();
    }
    pub fn mark(&self, address: u64, size: u8) {
        let next = self
            .domain
            .physical_reservation(Reservation { address, size }, self.granule);
        let _domain = self.lock_for(next.as_ref());
        self.slot.set(next);
    }

    /// Lock the domain for making `reservation`.
    fn lock_for(&self, reservation: Option<&PhysicalReservation>) -> DomainGuards<'_> {
        let Some(reservation) = reservation else {
            return self.domain.lock();
        };
        let mut guards = self.domain.lock_reporting(Some(&self.slot), reservation);
        guards.close_granules_of(reservation);
        guards
    }
    pub fn check(&self, address: u64, size: u8) -> bool {
        let _domain = self.domain.lock();
        self.slot
            .take()
            .is_some_and(|value| value.logical == Reservation { address, size })
    }
    pub fn read_exclusive(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        size: usize,
    ) -> Result<Vec<u8>, GuestMemoryError> {
        let logical = Reservation {
            address,
            size: u8::try_from(size).unwrap_or(0),
        };
        let physical = self.domain.physical_reservation(logical, self.granule);
        let _domain = self.lock_for(physical.as_ref());
        self.slot.take();
        let Some(physical) = physical else {
            return Err(GuestMemoryError::InvalidGuestAddress(GuestAddress(address)));
        };
        // Publish reservation counts with SeqCst BEFORE reading RAM (Dekker
        // symmetry with fast-path writers in MemoryDomain::write).
        self.slot.set(Some(physical));
        let mut bytes = vec![0; size];
        if let Err(err) = atomic_ram::read_bytes_relaxed(memory, address, &mut bytes) {
            self.slot.take();
            return Err(err);
        }
        Ok(bytes)
    }
    pub fn write_exclusive(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        bytes: &[u8],
    ) -> Result<bool, GuestMemoryError> {
        self.write_exclusive_from(memory, address, bytes, None)
    }

    /// [`Self::write_exclusive`] for the processor with the kick `origin`; see
    /// [`MemoryDomain::write_from`].
    pub fn write_exclusive_from(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        bytes: &[u8],
        origin: Option<&Arc<VcpuKick>>,
    ) -> Result<bool, GuestMemoryError> {
        let mut wakes = Vec::new();
        let written = {
            let mut domain = self.domain.lock();
            let expected = Reservation {
                address,
                size: u8::try_from(bytes.len()).unwrap_or(0),
            };
            if self.get() != Some(expected) {
                self.slot.take();
                return Ok(false);
            }
            // The domain lock excludes monitor changes, but a coherent writer
            // can bypass it as soon as the last page reservation disappears.
            // Keep our counts published through the RAM store so a racing byte
            // unlock cannot be overwritten by a stale word-sized STXR.
            let result = preflight_write(memory, address, bytes.len())
                .and_then(|()| atomic_ram::write_bytes_relaxed(memory, address, bytes));
            // Consume even on fault, without sending ourselves a monitor wake.
            self.slot.take();
            result?;
            self.domain
                .invalidate_collecting(&mut domain, address, bytes.len(), &mut wakes);
            true
        };
        notify_invalidated_kicks(wakes);
        if written {
            self.domain
                .notify_code_pages_from(memory, address, bytes.len(), origin);
        }
        Ok(written)
    }
}

#[cfg(test)]
mod tests {
    use super::{MemoryDomain, write};
    use std::sync::Arc;
    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

    fn memory() -> GuestMemoryMmap {
        GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap()
    }

    #[test]
    fn cloned_backings_share_monitors_but_equal_guest_addresses_do_not() {
        let memory = memory();
        let domain = MemoryDomain::for_memory(&memory);
        assert!(Arc::ptr_eq(
            &domain,
            &MemoryDomain::for_memory(&memory.clone())
        ));
        let other = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap();
        assert!(!Arc::ptr_eq(&domain, &MemoryDomain::for_memory(&other)));
        let monitor = domain.register();
        monitor.read_exclusive(&memory, 128, 8).unwrap();
        write(&other, 128, &[0; 8]).unwrap();
        assert!(monitor.write_exclusive(&memory, 128, &[1; 8]).unwrap());
    }

    #[test]
    fn identical_and_aba_writes_invalidate_without_value_comparison() {
        for writes in [vec![[0; 8]], vec![[9; 8], [0; 8]]] {
            let memory = memory();
            let monitor = MemoryDomain::for_memory(&memory).register();
            monitor.read_exclusive(&memory, 128, 8).unwrap();
            for bytes in writes {
                write(&memory.clone(), 128, &bytes).unwrap();
            }
            assert!(!monitor.write_exclusive(&memory, 128, &[1; 8]).unwrap());
            let mut bytes = [0; 8];
            memory.read_slice(&mut bytes, GuestAddress(128)).unwrap();
            assert_eq!(bytes, [0; 8]);
        }
    }

    #[test]
    fn collateral_ram_rmw_invalidates_identical_writes_and_preserves_failed_admission() {
        use crate::mmio::MmioRmwOp;
        let memory = memory();
        let domain = MemoryDomain::for_memory(&memory);
        let monitor = domain.register();
        for operation in [
            MmioRmwOp::Exchange(0),
            MmioRmwOp::CompareExchange {
                expected: 1,
                replacement: 9,
            },
        ] {
            monitor.read_exclusive(&memory, 128, 4).unwrap();
            assert_eq!(
                domain
                    .read_modify_write(&memory, 128, 4, operation)
                    .unwrap(),
                [0; 4]
            );
            assert!(!monitor.write_exclusive(&memory, 128, &[1; 4]).unwrap());
        }
        monitor.read_exclusive(&memory, 128, 4).unwrap();
        assert!(
            domain
                .read_modify_write(&memory, 128, 1, MmioRmwOp::BitSet(8))
                .is_err()
        );
        assert!(
            domain
                .read_modify_write(&memory, 4095, 4, MmioRmwOp::Not)
                .is_err()
        );
        assert!(monitor.write_exclusive(&memory, 128, &[1; 4]).unwrap());
    }

    #[test]
    fn collateral_ram_rmw_serializes_competing_tracked_writers() {
        let memory = Arc::new(memory());
        let domain = MemoryDomain::for_memory(&memory);
        let workers: Vec<_> = (0..4)
            .map(|_| {
                let memory = memory.clone();
                let domain = domain.clone();
                std::thread::spawn(move || {
                    for _ in 0..100 {
                        domain
                            .read_modify_write(
                                &memory,
                                128,
                                4,
                                crate::mmio::MmioRmwOp::Add {
                                    value: 1,
                                    carry: false,
                                },
                            )
                            .unwrap();
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
        let mut bytes = [0; 4];
        memory.read_slice(&mut bytes, GuestAddress(128)).unwrap();
        assert_eq!(u32::from_le_bytes(bytes), 400);
    }

    #[test]
    fn granule_boundaries_and_failed_crossing_store_preserve_unrelated_leases() {
        let memory = memory();
        let monitor = MemoryDomain::for_memory(&memory).register();
        monitor.read_exclusive(&memory, 128, 8).unwrap();
        write(&memory, 192, &[9]).unwrap();
        assert!(write(&memory, 4095, &[1, 2]).is_err());
        assert!(monitor.write_exclusive(&memory, 128, &[1; 8]).unwrap());
        monitor.read_exclusive(&memory, 128, 8).unwrap();
        write(&memory, 191, &[0]).unwrap();
        assert!(!monitor.write_exclusive(&memory, 128, &[2; 8]).unwrap());
    }

    fn rejected_first_write(expired_domain: bool) {
        let memory = memory();
        if expired_domain {
            drop(MemoryDomain::for_memory(&memory));
        }
        memory.write_slice(&[0x7b], GuestAddress(4095)).unwrap();
        assert!(write(&memory, 4095, &[1, 2]).is_err());
        let mut byte = [0];
        memory.read_slice(&mut byte, GuestAddress(4095)).unwrap();
        assert_eq!(byte, [0x7b], "failed first writer published a RAM prefix");
    }

    #[test]
    fn a_first_writer_without_any_monitor_preserves_ram_on_range_failure() {
        rejected_first_write(false);
    }

    #[test]
    fn a_first_writer_after_the_last_domain_drops_preserves_ram_on_failure() {
        rejected_first_write(true);
    }

    #[test]
    fn the_first_writer_spans_adjacent_regions_before_a_pe_registers() {
        let memory =
            GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096), (GuestAddress(4096), 4096)])
                .unwrap();
        write(&memory, 4094, &[1, 2, 3, 4]).unwrap();
        let monitor = MemoryDomain::for_memory(&memory).register();
        assert_eq!(monitor.read_exclusive(&memory, 4096, 2).unwrap(), [3, 4]);
        write(&memory.clone(), 4096, &[3, 4]).unwrap();
        assert!(!monitor.write_exclusive(&memory, 4096, &[9, 9]).unwrap());
        let mut bytes = [0; 4];
        memory.read_slice(&mut bytes, GuestAddress(4094)).unwrap();
        assert_eq!(bytes, [1, 2, 3, 4]);
    }

    #[test]
    fn one_successful_store_cannot_leave_a_second_pe_exclusive() {
        let memory = Arc::new(memory());
        let domain = MemoryDomain::for_memory(&memory);
        let a = domain.register();
        let b = domain.register();
        a.read_exclusive(&memory, 128, 8).unwrap();
        b.read_exclusive(&memory, 128, 8).unwrap();
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let mut threads = Vec::new();
        for (monitor, byte) in [(a, 1), (b, 2)] {
            let barrier = barrier.clone();
            let memory = memory.clone();
            threads.push(std::thread::spawn(move || {
                barrier.wait();
                monitor.write_exclusive(&memory, 128, &[byte; 8]).unwrap()
            }));
        }
        assert_eq!(
            threads
                .into_iter()
                .map(|thread| usize::from(thread.join().unwrap()))
                .sum::<usize>(),
            1
        );
    }

    #[test]
    fn peer_write_raises_wfe_wake_kick_and_clears_page_reservation_tracking() {
        use rax_core::sync::kick::{VcpuKick, kick_bits};
        use vm_memory::GuestMemory;
        let memory = memory();
        let domain = MemoryDomain::for_memory(&memory);
        let monitor = domain.register();
        let kick = Arc::new(VcpuKick::new());
        let event = Arc::new(super::AtomicBool::new(false));
        monitor.bind_wfe(event.clone(), kick.clone());

        let host_base = memory.find_region(GuestAddress(0)).unwrap().as_ptr() as usize;
        assert!(!domain.has_page_reservation(host_base + 128));

        monitor.read_exclusive(&memory, 128, 8).unwrap();
        assert!(domain.has_page_reservation(host_base + 128));
        assert_eq!(kick.peek(), 0);

        // Peer write clears the reservation AND triggers WFE WAKE kick.
        write(&memory, 128, &[7; 8]).unwrap();
        assert!(!domain.has_page_reservation(host_base + 128));
        assert_eq!(kick.take(kick_bits::WAKE), kick_bits::WAKE);
        assert!(event.load(super::Ordering::Acquire));
    }
}

#[cfg(all(test, feature = "debug"))]
mod scatter_tests;

#[cfg(test)]
mod open_granule_tests;

#[cfg(test)]
mod processor_tests;

#[cfg(test)]
mod view_tests;
