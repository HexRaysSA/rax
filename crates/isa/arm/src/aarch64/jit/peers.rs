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
//! translation for stores to the page, and no PE adds one again. The stores to
//! it go through the shared memory, with a translation that only gives the
//! physical address.
//!
//! # Compiled code
//!
//! The PEs share what they compile, see `translations`. A PE closes its caches
//! while it compiles, so that no other PE waits for that, and compares the code
//! with the memory again before it uses the region.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use super::translations::Translations;
use super::*;

/// Number of pages that a [`PageSet`] tells apart: those of 4 GiB.
const PAGE_SET_BITS: usize = 1 << 20;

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

/// The part of the cluster state that the caches need.
#[derive(Default)]
pub(crate) struct ClusterCaches {
    /// Raised after every broadcast.
    epoch: AtomicU64,
    members: Mutex<Vec<Arc<CacheUse>>>,
    /// Pages for which no PE has a cached translation for stores.
    observed: PageSet,
    /// Pages for which no PE adds one. They are in `observed` as soon as the
    /// broadcast that drops the existing ones is complete.
    becoming_observed: PageSet,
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
    pub(in crate::aarch64) fn observe_stores(&mut self, pa: u64) -> bool {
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
        coherency.caches.becoming_observed.insert(page);
        self.jit.fast_tlb.invalidate_writes();
        self.broadcast_tlbi();
        self.complete_broadcasts();
        // Another CPU that finds the page here does not wait.
        coherency.caches.observed.insert(page);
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
