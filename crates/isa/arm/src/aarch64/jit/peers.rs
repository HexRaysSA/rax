//! Cached translations and compiled code of a CPU with peers.
//!
//! Every PE of a cluster has its own fast TLBs and regions. It only uses them
//! while its [`CacheUse`] is open, which is the case during an accelerated step.
//!
//! - To open it, a PE publishes the epoch of the latest broadcast and then
//!   applies the broadcasts that it has not seen. From then on, it uses nothing
//!   that is older than the published epoch.
//! - `TLBI` and `IC` raise the epoch and ask the other PEs to leave native code.
//! - `DSB` completes the broadcasts of its PE: it waits until every other PE
//!   either uses no cache or has opened its caches after the broadcast. Until
//!   then the other PEs may use old translations and old code, as the
//!   architecture permits.
//!
//! A PE that waits closes its own caches, so that two PEs can wait for each
//! other. It holds no lock of a device or the memory.
//!
//! # Stores and exclusive monitors
//!
//! A store through a cached translation does not reach the exclusive monitors of
//! the other PEs. The first load-exclusive from a page therefore makes it an
//! *observed* page. It completes a broadcast, after which no PE has a cached
//! translation for stores to the page, and no PE adds one. The stores to it go
//! through the shared memory, with a translation that only gives the physical
//! address.
//!
//! Compiled load-exclusives use the monitor of an AArch64 host, which notices
//! all stores. A page stops being an observed one when compiled code loads
//! exclusively from it and no PE has a reservation there.
//!
//! On x86-64 hosts, the compiled exclusive accesses of a sequence that accesses other
//! memory in between use open granules, see `exclusive`. A page with one stays an observed
//! page, and so does a page with a reservation. Enough other stores to the page close its
//! granules, see [`AArch64Cpu::jit_note_missed_store`].
//!
//! # Compiled code
//!
//! The PEs share what they compile, see `translations`. A PE closes its caches
//! while it compiles, so that no other PE waits for that, and compares the code
//! with the memory again before it uses the region.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{
    Arc, Mutex, MutexGuard, OnceLock, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard,
};

use rax_memory::reservations::OpenedGranule;

use super::translations::Translations;
use super::*;
use crate::aarch64::system::TlbInvalidation;

/// Number of pages that a [`PageSet`] tells apart: those of 4 GiB.
const PAGE_SET_BITS: usize = 1 << 20;
/// Pages above this physical address stay observed ones.
const OBSERVED_LIMIT: u64 = 1 << 40;

/// A set of physical 4 KiB pages. Pages that are 4 GiB apart count as one.
#[derive(Default)]
struct PageSet(OnceLock<Box<[AtomicU64]>>);

impl PageSet {
    fn word_and_bit(page: u64) -> (usize, u64) {
        let index = (page >> 12) as usize % PAGE_SET_BITS;
        (index / 64, 1 << (index % 64))
    }

    fn contains(&self, page: u64) -> bool {
        let (word, bit) = Self::word_and_bit(page);
        self.0
            .get()
            .is_some_and(|words| words[word].load(Ordering::SeqCst) & bit != 0)
    }

    fn insert(&self, page: u64) {
        let (word, bit) = Self::word_and_bit(page);
        let words = self.0.get_or_init(|| {
            let words = std::iter::repeat_with(AtomicU64::default);
            words.take(PAGE_SET_BITS / 64).collect()
        });
        words[word].fetch_or(bit, Ordering::SeqCst);
    }

    fn remove(&self, page: u64) {
        let (word, bit) = Self::word_and_bit(page);
        if let Some(words) = self.0.get() {
            words[word].fetch_and(!bit, Ordering::SeqCst);
        }
    }

    /// The physical pages below [`OBSERVED_LIMIT`] that count as one with `page`.
    fn pages_like(page: u64) -> impl Iterator<Item = u64> {
        const SPAN: u64 = (PAGE_SET_BITS as u64) << 12;
        (page % SPAN..OBSERVED_LIMIT).step_by(SPAN as usize)
    }
}

/// Whether a PE uses its cached translations and compiled code.
#[derive(Default)]
#[repr(align(128))]
pub(crate) struct CacheUse {
    /// 0 if it does not, otherwise one more than the epoch it applies first.
    opened: AtomicU64,
}

impl CacheUse {
    pub(super) fn is_open(&self) -> bool {
        self.opened.load(Ordering::Relaxed) != 0
    }

    /// The accesses through cached translations come before this.
    fn close(&self) {
        self.opened.store(0, Ordering::Release);
    }
}

/// Open caches. They are closed when this is dropped, also by unwinding.
pub(super) struct OpenCaches(Arc<CacheUse>);

impl Drop for OpenCaches {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// The latest `TLBI` operations of all PEs. A PE that has missed more of them
/// drops all its translations.
struct TlbiLog {
    /// The number of operations so far.
    epoch: u64,
    /// Each one at its epoch modulo the length.
    operations: [TlbInvalidation; Self::LENGTH],
}

impl TlbiLog {
    /// More than a kernel broadcasts for one mapping that it changes.
    const LENGTH: usize = 64;

    fn slot(epoch: u64) -> usize {
        (epoch % Self::LENGTH as u64) as usize
    }
}

impl Default for TlbiLog {
    fn default() -> Self {
        Self {
            epoch: 0,
            operations: [TlbInvalidation::All; Self::LENGTH],
        }
    }
}

/// The part of the cluster state that the caches need.
#[derive(Default)]
pub(crate) struct ClusterCaches {
    /// Raised after every broadcast.
    epoch: AtomicU64,
    tlbi_log: Mutex<TlbiLog>,
    members: Mutex<Vec<Arc<CacheUse>>>,
    /// Pages for which no PE has a cached translation for stores.
    observed: PageSet,
    /// Pages for which no PE adds one. They are in `observed` as soon as the
    /// broadcast that drops the existing ones is complete.
    becoming_observed: PageSet,
    /// Shared by the PEs that make a reservation in an observed page, so that it
    /// stays one until the memory system knows the reservation. Holds the number
    /// of pages that have stopped being observed ones.
    reserving: RwLock<u64>,
    /// Native code that the PEs have compiled.
    translations: Arc<Translations>,
}

impl ClusterCaches {
    /// The native code that all PEs of the cluster share.
    pub(super) fn translations(&self) -> Arc<Translations> {
        Arc::clone(&self.translations)
    }

    fn members(&self) -> MutexGuard<'_, Vec<Arc<CacheUse>>> {
        self.members.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The state of a new PE, whose caches are closed.
    pub(crate) fn join(&self) -> Arc<CacheUse> {
        let cache_use = Arc::new(CacheUse::default());
        let mut members = self.members();
        // Forget the PEs that no longer exist.
        members.retain(|member| Arc::strong_count(member) > 1);
        members.push(Arc::clone(&cache_use));
        cache_use
    }

    /// Publish `operation` for the other PEs. Returns its epoch, which `latest`
    /// shows to those that do not take the lock.
    pub(crate) fn log_tlbi(&self, operation: TlbInvalidation, latest: &AtomicU64) -> u64 {
        let mut log = self.tlbi_log.lock().unwrap_or_else(PoisonError::into_inner);
        log.epoch += 1;
        let epoch = log.epoch;
        log.operations[TlbiLog::slot(epoch)] = operation;
        latest.store(epoch, Ordering::Release);
        epoch
    }

    /// The latest epoch and the operations after the epoch `seen`, or `None` if
    /// they are no longer known.
    fn tlbi_since(&self, seen: u64) -> (u64, Option<Vec<TlbInvalidation>>) {
        let log = self.tlbi_log.lock().unwrap_or_else(PoisonError::into_inner);
        let missed = log.epoch.wrapping_sub(seen);
        let known = missed <= TlbiLog::LENGTH as u64;
        let operations = known.then(|| {
            let epochs = seen + 1..=log.epoch;
            epochs
                .map(|epoch| log.operations[TlbiLog::slot(epoch)])
                .collect()
        });
        (log.epoch, operations)
    }

    /// Make a change that the caller has published part of what a PE applies
    /// when it opens its caches.
    pub(crate) fn start_broadcast(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
    }

    /// Open `own`. The PE applies the broadcasts so far before it uses a cache.
    fn open(&self, own: &CacheUse) {
        let mut epoch = self.epoch.load(Ordering::Relaxed);
        loop {
            // Either the load below sees a broadcast, or the PE that waits for its
            // completion sees this store.
            own.opened.store(epoch + 1, Ordering::SeqCst);
            let current = self.epoch.load(Ordering::SeqCst);
            if current == epoch {
                return;
            }
            epoch = current;
        }
    }

    /// Wait until no PE but the one of `own`, whose caches are closed, uses what
    /// the broadcasts so far have invalidated.
    fn wait_for_others(&self, own: &Arc<CacheUse>) {
        const SPINS: u32 = 200;

        debug_assert!(!own.is_open());
        let epoch = self.epoch.load(Ordering::SeqCst);
        let members = self.members().clone();
        for other in members.iter().filter(|other| !Arc::ptr_eq(other, own)) {
            let mut spins = 0;
            while (1..=epoch).contains(&other.opened.load(Ordering::SeqCst)) {
                if spins < SPINS {
                    spins += 1;
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
    }

    /// Whether stores to the physical `page` must not use cached translations.
    pub(super) fn observes_stores(&self, page: u64) -> bool {
        self.becoming_observed.contains(page)
    }

    /// Keep all observed pages while the caller makes a reservation.
    fn keep_observed_pages(&self) -> RwLockReadGuard<'_, u64> {
        self.reserving
            .read()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn change_observed_pages(&self) -> RwLockWriteGuard<'_, u64> {
        self.reserving
            .write()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Let stores to the physical `page` use cached translations again, unless
    /// `is_reserved` finds a reservation in a page that counts as the same.
    fn stop_observing(&self, page: u64, is_reserved: impl Fn(u64) -> bool) {
        let mut stopped = self.change_observed_pages();
        // Another PE may be about to observe the page.
        if page >= OBSERVED_LIMIT
            || !self.observed.contains(page)
            || PageSet::pages_like(page).any(is_reserved)
        {
            return;
        }
        self.observed.remove(page);
        self.becoming_observed.remove(page);
        *stopped += 1;
    }
}

impl AArch64Cpu {
    /// Whether this CPU may use its cached translations now.
    #[inline]
    pub(super) fn may_use_caches(&self) -> bool {
        !self.is_smp() || self.jit.cache_use.is_open()
    }

    /// Whether stores to the physical `page` have to reach the memory system,
    /// because it is an observed page.
    #[inline]
    pub(super) fn observes_stores(&self, page: u64) -> bool {
        self.cluster_coherency
            .as_ref()
            .is_some_and(|coherency| coherency.caches.observes_stores(page))
    }

    /// Apply the `TLBI` operations that this CPU has not seen.
    #[cold]
    pub(super) fn apply_tlbi_of_peers(&mut self) {
        let Some(coherency) = self.cluster_coherency.clone() else {
            return;
        };
        let (epoch, operations) = coherency.caches.tlbi_since(self.seen_tlbi_epoch);
        self.seen_tlbi_epoch = epoch;
        let everything = vec![TlbInvalidation::All];
        for operation in operations.unwrap_or(everything) {
            self.jit_invalidate_translations(operation);
        }
    }

    /// Permit the use of cached translations and compiled code until the result
    /// is dropped. A CPU without peers needs no permission.
    #[inline]
    pub(super) fn jit_open_caches(&mut self) -> Option<OpenCaches> {
        let coherency = self.cluster_coherency.as_ref()?;
        if !coherency.is_smp() {
            return None;
        }
        coherency.caches.open(&self.jit.cache_use);
        let opened = OpenCaches(Arc::clone(&self.jit.cache_use));
        self.sync_cluster_coherency();
        Some(opened)
    }

    /// Do `work` without holding up the peers. It must not depend on a cached
    /// translation or on compiled code. The second result tells whether the
    /// caches were open and are open again: the CPU has then applied broadcasts
    /// of its peers, and the caller has to check what it knows about its code.
    pub(super) fn jit_with_closed_caches<R>(&mut self, work: impl FnOnce() -> R) -> (R, bool) {
        let was_open = self.jit.cache_use.is_open();
        if was_open {
            self.jit.cache_use.close();
        }
        let result = work();
        if was_open && let Some(coherency) = self.cluster_coherency.clone() {
            coherency.caches.open(&self.jit.cache_use);
            self.sync_cluster_coherency();
        }
        (result, was_open)
    }

    /// Complete the `TLBI` and `IC` operations that this CPU has broadcast.
    #[inline]
    pub(in crate::aarch64) fn complete_broadcasts(&mut self) {
        if std::mem::take(&mut self.jit.broadcasts_pending) {
            self.wait_for_peers();
        }
    }

    #[cold]
    fn wait_for_peers(&mut self) {
        let Some(coherency) = self.cluster_coherency.clone() else {
            return;
        };
        let cache_use = &self.jit.cache_use;
        let was_open = cache_use.is_open();
        cache_use.close();
        coherency.caches.wait_for_others(cache_use);
        if was_open {
            coherency.caches.open(cache_use);
            self.sync_cluster_coherency();
        }
    }

    /// Whether the stores of all CPUs to the page of the physical address `pa`
    /// reach the memory system, which has the exclusive monitors.
    #[inline]
    pub(super) fn stores_are_observed(&self, pa: u64) -> bool {
        self.cluster_coherency.as_ref().is_none_or(|coherency| {
            !coherency.is_smp() || coherency.caches.observed.contains(pa & !0xfff)
        })
    }

    /// Let the stores of all CPUs to the page of the physical address `pa` reach
    /// the memory system from now on.
    ///
    /// Returns false if they did not yet. The CPU has then applied broadcasts of
    /// its peers, and the caller has to translate its address again.
    #[inline]
    fn observe_stores(&mut self, pa: u64) -> bool {
        let observed = self.stores_are_observed(pa);
        if !observed {
            self.start_observing_stores(pa & !0xfff);
        }
        observed
    }

    #[cold]
    fn start_observing_stores(&mut self, page: u64) {
        let Some(coherency) = self.cluster_coherency.clone() else {
            return;
        };
        let stopped = {
            let stopped = coherency.caches.keep_observed_pages();
            coherency.caches.becoming_observed.insert(page);
            *stopped
        };
        self.jit.forget_stores();
        self.broadcast_tlbi(TlbInvalidation::Stores);
        self.complete_broadcasts();
        // Another CPU that finds the page here does not wait. If a page has
        // stopped being observed since then, that may have been this one, and a
        // CPU may have cached a translation again. The caller repeats this.
        let current = coherency.caches.keep_observed_pages();
        if *current == stopped {
            coherency.caches.observed.insert(page);
        }
    }

    /// Native code has called the CPU for a store to `address`, whose page has been added
    /// to the TLB. If it is not there, a CPU had a reservation in the page once. Every few
    /// such stores admit a page again, so that a program that keeps reserving in it does
    /// not wait for its peers all the time. Returns whether this one did.
    pub(super) fn jit_note_missed_store(&mut self, address: u64) -> bool {
        const MISSES_PER_PAGE: u32 = 64;

        let el = self.current_el;
        if self.jit.verify_mem_undo.is_some()
            || self.jit.fast_tlb.has_native_store(el, address, 1)
            || !self.jit_has_peers()
        {
            return false;
        }
        self.jit.repeated_misses += 1;
        let readmits = self.jit.repeated_misses == MISSES_PER_PAGE;
        if readmits {
            self.jit.repeated_misses = 0;
            self.jit_readmit_stores(address);
        }
        readmits
    }

    /// Let stores to the page of `address` use cached translations again, if no
    /// CPU has a reservation in it.
    pub(super) fn jit_readmit_stores(&mut self, address: u64) {
        let page = self.effective_data_address(address, self.current_el) & !0xfff;
        let Some(physical) = self.jit_translate_normal_page(page, true) else {
            return;
        };
        self.memory.readmit_direct_stores(physical);
        if self.is_smp()
            && let Some(coherency) = &self.cluster_coherency
        {
            let is_reserved = |page| self.memory.has_page_reservation(page);
            coherency.caches.stop_observing(physical, is_reserved);
            self.jit
                .fast_tlb
                .forget_observed_page(self.current_el, page);
        }
    }

    /// Read `bytes` bytes at `address` and arm the exclusive monitor of the memory
    /// system. All later stores to them reach it.
    pub(in crate::aarch64) fn jit_read_exclusive(
        &mut self,
        address: u64,
        bytes: usize,
    ) -> Result<Vec<u8>, ArmError> {
        loop {
            let pa = self.translate_address(address, false, false)?;
            if !self.observe_stores(pa) {
                continue;
            }
            if let Some(data) = self.read_observed_exclusive(pa, bytes)? {
                let va = self.effective_data_address(address, self.current_el);
                self.jit.fast_tlb.invalidate_write_page(va);
                self.jit.note_memory_monitor();
                return Ok(data);
            }
        }
    }

    /// Read `bytes` bytes at the physical address `pa` and make a reservation
    /// there. Returns nothing if the page is not an observed one.
    pub(super) fn read_observed_exclusive(
        &mut self,
        pa: u64,
        bytes: usize,
    ) -> Result<Option<Vec<u8>>, ArmError> {
        let read = |cpu: &mut Self| cpu.memory.read_exclusive(pa, bytes);
        Ok(self.while_observed(pa, read).transpose()?)
    }

    /// Open the granule at the physical address `pa` for native code, if the page is an
    /// observed one and the memory permits it.
    pub(super) fn open_observed_granule(&mut self, pa: u64) -> Option<OpenedGranule> {
        self.while_observed(pa, |cpu| cpu.memory.open_granule(pa))
            .flatten()
    }

    /// Do `work`, which reserves something in the page of the physical address `pa`, while
    /// all stores to the page reach the memory system. Returns nothing if they do not.
    fn while_observed<R>(&mut self, pa: u64, work: impl FnOnce(&mut Self) -> R) -> Option<R> {
        let coherency = self.cluster_coherency.clone();
        let _pages = coherency
            .as_ref()
            .filter(|coherency| coherency.is_smp())
            .map(|coherency| coherency.caches.keep_observed_pages());
        self.stores_are_observed(pa).then(|| work(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    #[test]
    fn a_page_set_holds_the_pages_of_4_gib() {
        let set = PageSet::default();
        assert!(!set.contains(0x5000));
        set.insert(0x5000);
        assert!(set.contains(0x5000), "inserted");
        assert!(set.contains(0x1_0000_5000), "4 GiB above it");
        for page in [0x4000, 0x6000, 0x4_5000] {
            assert!(!set.contains(page), "{page:#x}");
        }
    }

    #[test]
    fn a_page_is_observed_as_long_as_a_page_like_it_is_reserved() {
        const PAGE: u64 = 0x7000;
        let caches = ClusterCaches::default();
        let observe = |page| {
            caches.becoming_observed.insert(page);
            caches.observed.insert(page);
        };
        let is_observed = || caches.observes_stores(PAGE) || caches.observed.contains(PAGE);
        observe(PAGE);
        for reserved in [PAGE, PAGE + (1 << 32), PAGE + (3 << 32)] {
            caches.stop_observing(PAGE, |page| page == reserved);
            assert!(is_observed(), "reservation in {reserved:#x}");
        }
        assert_eq!(*caches.keep_observed_pages(), 0);
        caches.stop_observing(PAGE, |page| page == PAGE + 0x1000);
        assert!(!is_observed(), "no reservation");
        assert_eq!(*caches.keep_observed_pages(), 1);

        // Another CPU waits until no cached translation is left.
        caches.becoming_observed.insert(PAGE);
        caches.stop_observing(PAGE, |_| false);
        assert!(caches.observes_stores(PAGE), "about to be observed");
        // Nobody can tell whether all the pages like it are reserved.
        observe(OBSERVED_LIMIT + PAGE);
        caches.stop_observing(OBSERVED_LIMIT + PAGE, |_| false);
        assert!(is_observed(), "high address");
    }

    #[test]
    fn a_broadcast_waits_for_caches_that_were_open_before_it() {
        let caches = Arc::new(ClusterCaches::default());
        let [waiting, other] = [(); 2].map(|()| caches.join());
        caches.start_broadcast();
        caches.wait_for_others(&waiting);
        // These are opened after the broadcast.
        caches.open(&other);
        caches.wait_for_others(&waiting);

        caches.start_broadcast();
        let done = Arc::new(AtomicBool::new(false));
        let waiter = std::thread::spawn({
            let (caches, done) = (Arc::clone(&caches), Arc::clone(&done));
            move || {
                caches.wait_for_others(&waiting);
                done.store(true, Ordering::SeqCst);
            }
        });
        std::thread::sleep(Duration::from_millis(20));
        assert!(!done.load(Ordering::SeqCst), "the caches are in use");
        // The PE has left native code and enters it again.
        caches.open(&other);
        waiter.join().unwrap();
    }

    #[test]
    fn a_cluster_forgets_the_cpus_that_no_longer_exist() {
        let caches = ClusterCaches::default();
        let kept = caches.join();
        drop(caches.join());
        let last = caches.join();
        assert_eq!(caches.members().len(), 2);
        assert!(Arc::ptr_eq(&caches.members()[0], &kept));
        assert!(Arc::ptr_eq(&caches.members()[1], &last));
    }
}
