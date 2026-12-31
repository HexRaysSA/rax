//! Global cross-vCPU physical code-page SMC (self-modifying code) directory.
//!
//! Tracks which 4 KiB physical host pages currently back compiled JIT blocks
//! across all vCPUs / guest threads sharing a [`GuestMemoryMmap`] backing:
//! - **Fast path (no compiled pages or non-code data page)**: a fence and one or
//!   two atomic loads (`total_compiled == 0` or `page_refs[page] == 0`) — zero
//!   mutex acquisitions on normal data stores. The fence orders the store before
//!   the loads, so that a thread that marks the page at the same time reads the
//!   new bytes or the store is reported.
//! - **Memory footprint**: a refcount and an epoch for every page of the guest
//!   memory, in zeroed tables. The host backs only the parts that are used, at
//!   12 bytes for 4 KiB of guest memory, so padding between RAM ranges is free.
//!   No two pages share an entry: a store to data never counts as a change of
//!   code in another page.
//! - **Cross-vCPU coherence**:
//!   - `mark_code_page(host_page)` increments `page_refs[page]` and broadcasts
//!     [`kick_bits::TLB`] to peers so they drop direct write fast-TLB pointers
//!     for that page.
//!   - `notify_write_host(host_addr, len)` checks touched pages; if any page
//!     has `page_refs != 0`, it bumps `page_epochs[page]` and global
//!     `smc_epoch` and broadcasts [`kick_bits::SMC`] to all registered peers.

use super::reservations::DirectWriters;
use rax_core::sync::kick::{VcpuKick, kick_bits};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use vm_memory::{GuestAddress, GuestMemory, GuestMemoryMmap, GuestMemoryRegion};

const PAGE_SHIFT: u32 = 12;
const CODE_PAGE_BUCKETS: usize = 4096;
const CODE_PAGE_MASK: usize = CODE_PAGE_BUCKETS - 1;

type BackingIdentity = Vec<(u64, u64, usize)>;

fn backing_identity(memory: &GuestMemoryMmap) -> BackingIdentity {
    memory
        .iter()
        .map(|r| (r.start_addr().0, r.len(), r.as_ptr() as usize))
        .collect()
}

fn directory_registry() -> &'static Mutex<BTreeMap<BackingIdentity, Weak<CodePageDirectory>>> {
    static REG: OnceLock<Mutex<BTreeMap<BackingIdentity, Weak<CodePageDirectory>>>> =
        OnceLock::new();
    REG.get_or_init(Default::default)
}

/// Host pages of one region of the guest memory.
struct RegionPages {
    first_page: usize,
    count: usize,
    first_slot: usize,
}

/// Assigns every page of the guest memory an entry of its own. A shared entry
/// would treat stores to unrelated data as changes of code. Host addresses
/// outside the memory share the first [`CODE_PAGE_BUCKETS`] entries.
struct PageSlots {
    regions: Box<[RegionPages]>,
    count: usize,
}

impl PageSlots {
    fn new(memory: Option<&GuestMemoryMmap>) -> Self {
        let mut count = CODE_PAGE_BUCKETS;
        let regions = memory
            .into_iter()
            .flat_map(GuestMemoryMmap::iter)
            .map(|region| {
                let host = region.as_ptr() as usize;
                let first_page = host >> PAGE_SHIFT;
                let last_page = (host + region.len() as usize - 1) >> PAGE_SHIFT;
                let pages = RegionPages {
                    first_page,
                    count: last_page - first_page + 1,
                    first_slot: count,
                };
                count += pages.count;
                pages
            })
            .collect();
        Self { regions, count }
    }

    #[inline]
    fn of(&self, host_addr: usize) -> usize {
        let page = host_addr >> PAGE_SHIFT;
        for region in &self.regions {
            let index = page.wrapping_sub(region.first_page);
            if index < region.count {
                return region.first_slot + index;
            }
        }
        // Mix upper bits to reduce collisions across large address ranges.
        (page ^ (page >> 12) ^ (page >> 24)) & CODE_PAGE_MASK
    }
}

/// Permission to store to a memory without telling its directory; see
/// [`CodePageDirectory::begin_direct_writes`].
#[derive(Debug)]
pub struct DirectCodeWrites<'a>(&'a CodePageDirectory);

impl Drop for DirectCodeWrites<'_> {
    fn drop(&mut self) {
        self.0.direct_writers.leave();
    }
}

/// Cross-vCPU physical code-page tracking and SMC broadcast directory.
pub struct CodePageDirectory {
    /// Total active compiled code-page references across all pages.
    total_compiled: AtomicUsize,
    /// Monotonic global SMC invalidation epoch (bumped on every write to a compiled page).
    smc_epoch: AtomicU64,
    /// Position of every page in the tables.
    slots: PageSlots,
    /// Count of compiled references of every page. Zero false negatives.
    page_refs: Box<[AtomicU32]>,
    /// Monotonic write epoch of every page.
    page_epochs: Box<[AtomicU64]>,
    /// Threads in [`Self::mark_code_page`].
    marks_in_progress: AtomicU32,
    /// Registered peer vCPU / worker kicks for TLB / SMC broadcast.
    kicks: RwLock<Vec<Weak<VcpuKick>>>,
    /// Writers that report no stores because no page was compiled.
    direct_writers: DirectWriters,
    /// Retain backing so host pointers remain unique for the directory's lifetime.
    _backing: Option<GuestMemoryMmap>,
}

impl std::fmt::Debug for CodePageDirectory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodePageDirectory")
            .field(
                "total_compiled",
                &self.total_compiled.load(Ordering::Relaxed),
            )
            .field("smc_epoch", &self.smc_epoch.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl CodePageDirectory {
    /// Create a standalone directory (for tests or isolated arenas).
    pub fn new_standalone() -> Arc<Self> {
        Self::allocate(None)
    }

    /// Return the [`CodePageDirectory`] that all memories with the regions of
    /// `memory` share. A memory with one region more has another directory, which
    /// does not learn of stores that are reported to this one.
    pub fn for_memory(memory: &GuestMemoryMmap) -> Arc<Self> {
        let mut reg = directory_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let key = backing_identity(memory);
        if let Some(dir) = reg.get(&key).and_then(Weak::upgrade) {
            return dir;
        }
        reg.retain(|_, v| v.strong_count() > 0);
        let dir = Self::allocate(Some(memory.clone()));
        reg.insert(key, Arc::downgrade(&dir));
        dir
    }

    fn allocate(backing: Option<GuestMemoryMmap>) -> Arc<Self> {
        let slots = PageSlots::new(backing.as_ref());
        // Untouched pages of a large zeroed table need no host memory.
        let refs = Box::<[AtomicU32]>::new_zeroed_slice(slots.count);
        let epochs = Box::<[AtomicU64]>::new_zeroed_slice(slots.count);
        // SAFETY: The atomics have the representation of `u32` and `u64`, for
        // which zero is valid.
        let (page_refs, page_epochs) = unsafe { (refs.assume_init(), epochs.assume_init()) };
        Arc::new(Self {
            total_compiled: AtomicUsize::new(0),
            smc_epoch: AtomicU64::new(1),
            slots,
            page_refs,
            page_epochs,
            marks_in_progress: AtomicU32::new(0),
            kicks: RwLock::new(Vec::new()),
            direct_writers: DirectWriters::default(),
            _backing: backing,
        })
    }

    /// Register a vCPU / guest thread's [`VcpuKick`] for TLB/SMC broadcasts.
    pub fn register_kick(&self, kick: &Arc<VcpuKick>) {
        let mut kicks = self
            .kicks
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        kicks.retain(|w| w.strong_count() > 0);
        let ptr = Arc::as_ptr(kick);
        if !kicks.iter().any(|w| w.as_ptr() == ptr) {
            kicks.push(Arc::downgrade(kick));
        }
    }

    /// Current global SMC epoch.
    #[inline]
    pub fn smc_epoch(&self) -> u64 {
        self.smc_epoch.load(Ordering::Acquire)
    }

    /// The word with [`Self::smc_epoch`], for generated code that compares it.
    #[inline]
    pub fn smc_epoch_counter(&self) -> &AtomicU64 {
        &self.smc_epoch
    }

    /// Current write epoch of the 4 KiB physical page containing `host_addr`.
    #[inline]
    pub fn page_write_epoch(&self, host_addr: usize) -> u64 {
        self.page_epochs[self.slots.of(host_addr)].load(Ordering::Acquire)
    }

    /// Whether any page backs compiled code, so that a writer of the whole
    /// memory has to report its stores.
    #[inline]
    pub fn has_compiled_pages(&self) -> bool {
        self.total_compiled.load(Ordering::Acquire) != 0
    }

    /// Start storing through host pointers without notifications. Returns
    /// `None` while any page backs compiled code. A thread that marks a page
    /// waits until the returned permission is dropped.
    pub fn begin_direct_writes(&self) -> Option<DirectCodeWrites<'_>> {
        self.direct_writers
            .enter(|| self.total_compiled.load(Ordering::SeqCst) != 0)
            .then_some(DirectCodeWrites(self))
    }

    /// Fast lock-free check used by JIT fast-TLBs before caching a direct
    /// write pointer to `host_page`.
    #[inline]
    pub fn is_code_page(&self, host_addr: usize) -> bool {
        if self.total_compiled.load(Ordering::Relaxed) == 0 {
            return false;
        }
        self.page_refs[self.slots.of(host_addr)].load(Ordering::Acquire) != 0
    }

    /// Mark the 4 KiB physical page containing `host_addr` as backing compiled
    /// JIT code. Returns the page's write epoch at the time of marking.
    ///
    /// When the page transitions from `0 -> 1` compiled refs, broadcasts
    /// [`kick_bits::TLB`] to all registered peer vCPUs (except `origin_kick`,
    /// if provided) so they evict any cached direct-write fast-TLB slot.
    pub fn mark_code_page(&self, host_addr: usize, origin_kick: Option<&Arc<VcpuKick>>) -> u64 {
        let slot = self.slots.of(host_addr);
        // Another thread that finds the page marked relies on the broadcast.
        self.marks_in_progress.fetch_add(1, Ordering::SeqCst);
        self.total_compiled.fetch_add(1, Ordering::AcqRel);
        let prev = self.page_refs[slot].fetch_add(1, Ordering::AcqRel);
        // Pair with writer's store + SeqCst fence so no concurrent write is missed.
        fence(Ordering::SeqCst);
        self.direct_writers.drain();
        let epoch = self.page_epochs[slot].load(Ordering::Acquire);
        if prev == 0 {
            self.broadcast(kick_bits::TLB, origin_kick);
        }
        self.marks_in_progress.fetch_sub(1, Ordering::SeqCst);
        epoch
    }

    /// Whether no vCPU but that of `origin_kick` can still store to the pages
    /// that the caller has marked without a report. Native code keeps the host
    /// pointers that it has looked up before the mark until it takes the kick.
    ///
    /// A caller that gets `false` has to compare its code with the memory where
    /// the guest may expect the stores, and once more after it got `true`.
    pub fn peers_report_stores(&self, origin_kick: Option<&Arc<VcpuKick>>) -> bool {
        if self.marks_in_progress.load(Ordering::SeqCst) != 0 {
            return false;
        }
        let origin = origin_kick.map(Arc::as_ptr);
        self.kicks
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|kick| Some(kick.as_ptr()) != origin)
            .filter_map(Weak::upgrade)
            .all(|kick| !kick.may_store_with_old_pointers())
    }

    /// Decrement compiled reference count for a physical page when a compiled
    /// region is evicted/reclaimed.
    pub fn unmark_code_page(&self, host_addr: usize) {
        let refs = &self.page_refs[self.slots.of(host_addr)];
        let _ = refs.try_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));
        let _ = self
            .total_compiled
            .try_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));
    }

    /// Notify the directory that a guest or DMA write modified
    /// `[host_addr, host_addr + len)`.
    ///
    /// Returns `true` if any touched page currently backs compiled JIT code
    /// (meaning `smc_epoch` was incremented and peers were kicked).
    #[inline]
    pub fn notify_write_host(
        &self,
        host_addr: usize,
        len: usize,
        origin_kick: Option<&Arc<VcpuKick>>,
    ) -> bool {
        if len == 0 || !self.has_code_after_store() {
            return false;
        }
        self.notify_write_host_slow(host_addr, len, origin_kick)
    }

    /// Whether any page backs compiled code, for a thread that has just stored
    /// to the memory.
    ///
    /// Another thread can compile the old bytes at this moment. It marks the
    /// page and then reads the bytes again. Without the fence, the store could
    /// become visible after the counter was read, and both threads would miss
    /// the change. The fence also comes before the look at the marks of pages.
    #[inline]
    fn has_code_after_store(&self) -> bool {
        // Pairs with the fence in `Self::mark_code_page`.
        fence(Ordering::SeqCst);
        self.total_compiled.load(Ordering::Relaxed) != 0
    }

    /// The part of [`Self::notify_write_host`] after
    /// [`Self::has_code_after_store`].
    #[cold]
    fn notify_write_host_slow(
        &self,
        host_addr: usize,
        len: usize,
        origin_kick: Option<&Arc<VcpuKick>>,
    ) -> bool {
        let first_page = host_addr & !0xFFF;
        let last_page = host_addr.saturating_add(len - 1) & !0xFFF;
        let mut hit = false;
        let mut page = first_page;
        loop {
            let slot = self.slots.of(page);
            if self.page_refs[slot].load(Ordering::Acquire) != 0 {
                self.page_epochs[slot].fetch_add(1, Ordering::AcqRel);
                hit = true;
            }
            if page == last_page {
                break;
            }
            page = page.wrapping_add(0x1000);
        }
        if hit {
            self.smc_epoch.fetch_add(1, Ordering::AcqRel);
            self.broadcast(kick_bits::SMC | kick_bits::TLB, origin_kick);
        }
        hit
    }

    /// Convenience helper resolving guest-physical ranges on `memory` and
    /// notifying `self`.
    pub fn notify_write_memory(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        len: usize,
        origin_kick: Option<&Arc<VcpuKick>>,
    ) -> bool {
        if len == 0 || !self.has_code_after_store() {
            return false;
        }
        let mut done = 0usize;
        let mut hit = false;
        while done < len {
            let Some(current) = address.checked_add(done as u64) else {
                break;
            };
            let Some(region) = memory.find_region(GuestAddress(current)) else {
                break;
            };
            let offset = (current - region.start_addr().0) as usize;
            let count = (region.len() as usize - offset).min(len - done);
            let host_addr = region.as_ptr() as usize + offset;
            if self.notify_write_host_slow(host_addr, count, origin_kick) {
                hit = true;
            }
            done += count;
        }
        hit
    }

    /// Broadcast an explicit cross-vCPU TLB or I-cache maintenance kick
    /// (e.g., `TLBI *IS`, `IC IALLUIS`, `FENCE.I`, `SFENCE.VMA`).
    pub fn broadcast_maintenance(&self, mask: u32, origin_kick: Option<&Arc<VcpuKick>>) {
        if mask & kick_bits::SMC != 0 {
            self.smc_epoch.fetch_add(1, Ordering::AcqRel);
        }
        self.broadcast(mask, origin_kick);
    }

    fn broadcast(&self, mask: u32, origin_kick: Option<&Arc<VcpuKick>>) {
        let targets: Vec<Arc<VcpuKick>> = {
            let kicks = self
                .kicks
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let origin_ptr = origin_kick.map(Arc::as_ptr);
            kicks
                .iter()
                .filter_map(Weak::upgrade)
                .filter(|k| origin_ptr != Some(Arc::as_ptr(k)))
                .collect()
        };
        for kick in targets {
            kick.raise(mask);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marking_and_writing_code_page_notifies_peer_kicks_and_bumps_epochs() {
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 8192)]).unwrap();
        let dir = CodePageDirectory::for_memory(&mem);
        let k0 = Arc::new(VcpuKick::new());
        let k1 = Arc::new(VcpuKick::new());
        dir.register_kick(&k0);
        dir.register_kick(&k1);

        let base = mem.find_region(GuestAddress(0)).unwrap().as_ptr() as usize;
        assert!(!dir.is_code_page(base));

        let ep0 = dir.mark_code_page(base, Some(&k0));
        assert!(dir.is_code_page(base));
        // Peer k1 gets TLB kick to evict direct write fast-TLB; originator k0 does not.
        assert_eq!(k0.peek(), 0);
        assert_eq!(k1.take(kick_bits::TLB), kick_bits::TLB);

        // Writing unrelated page 1 does NOT bump SMC epoch or kick.
        let smc_before = dir.smc_epoch();
        assert!(!dir.notify_write_host(base + 4096, 4, Some(&k1)));
        assert_eq!(dir.smc_epoch(), smc_before);
        assert_eq!(k0.peek(), 0);

        // Writing compiled page 0 DOES bump page & global SMC epochs and kicks k0.
        assert!(dir.notify_write_host(base + 16, 4, Some(&k1)));
        assert!(dir.page_write_epoch(base) > ep0);
        assert!(dir.smc_epoch() > smc_before);
        assert_eq!(
            k0.take(kick_bits::SMC | kick_bits::TLB),
            kick_bits::SMC | kick_bits::TLB
        );

        dir.unmark_code_page(base);
        assert!(!dir.is_code_page(base));
    }

    #[test]
    fn a_mark_holds_for_a_peer_when_its_old_pointers_are_gone() {
        let dir = CodePageDirectory::new_standalone();
        let [own, running, idle] = [(); 3].map(|()| Arc::new(VcpuKick::new()));
        for kick in [&own, &running, &idle] {
            dir.register_kick(kick);
            assert_eq!(kick.begin_direct_stores(), 0);
        }
        idle.end_direct_stores();
        assert!(dir.peers_report_stores(Some(&own)), "no code");

        dir.mark_code_page(0x1000, Some(&own));
        assert!(!dir.peers_report_stores(Some(&own)));
        running.take(kick_bits::TLB);
        // The idle vCPU sees the request before it stores.
        assert_eq!(idle.peek(), kick_bits::TLB);
        assert!(dir.peers_report_stores(Some(&own)));
        // Another vCPU that marks the page does not know its own pointers.
        dir.mark_code_page(0x1000, Some(&running));
        assert!(dir.peers_report_stores(Some(&running)));
        assert_eq!(idle.begin_direct_stores(), kick_bits::TLB);
        assert!(!dir.peers_report_stores(Some(&running)));
    }

    #[test]
    fn no_other_page_shares_the_entry_of_a_code_page() {
        let ranges = [
            (GuestAddress(0), 16 << 20),
            (GuestAddress(1 << 32), 48 << 20),
        ];
        let mem = GuestMemoryMmap::from_ranges(&ranges).unwrap();
        let dir = CodePageDirectory::for_memory(&mem);
        let hosts: Vec<_> = mem
            .iter()
            .flat_map(|region| {
                let host = region.as_ptr() as usize;
                (host..host + region.len() as usize).step_by(4096)
            })
            .collect();
        for &code in [hosts[0], hosts[4095], hosts[4096], hosts[16383]].iter() {
            dir.mark_code_page(code, None);
            let epoch = dir.smc_epoch();
            for &host in hosts.iter().filter(|&&host| host != code) {
                assert!(!dir.is_code_page(host));
                assert!(!dir.notify_write_host(host, 4096, None));
            }
            assert_eq!(dir.smc_epoch(), epoch);
            // One byte into the page after or before it.
            assert!(dir.notify_write_host(code + 4095, 1, None));
            dir.unmark_code_page(code);
        }
        // An address outside of the memory still has an entry.
        dir.mark_code_page(0x7000, None);
        assert!(dir.notify_write_host(0x7008, 8, None));
        dir.unmark_code_page(0x7000);
        assert!(!dir.has_compiled_pages());
    }

    /// Repeats that one processor marks the only page with code while another
    /// one stores to it. The first processor has to read the new value after
    /// the mark, or the page gets a new epoch.
    #[test]
    fn a_store_beside_the_first_mark_is_seen_or_reported() {
        const ROUNDS: u32 = 1_000_000;
        /// Each value has a cache line of its own, with a word that belongs to
        /// the first processor.
        #[derive(Default)]
        #[repr(align(128))]
        struct Line(AtomicU32, AtomicU32);
        let [code, start, ready, end]: [Line; 4] = Default::default();
        let dir = CodePageDirectory::new_standalone();
        let host = std::ptr::from_ref(&code) as usize;
        let wait = |line: &Line, round: u32| {
            let mut attempts = 0;
            while line.0.load(Ordering::Acquire) != round {
                attempts += 1;
                // The other thread can need this processor.
                if attempts % 4096 == 0 {
                    std::thread::yield_now();
                }
                std::hint::spin_loop();
            }
        };
        let mut lost = 0;
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for round in 1..=ROUNDS {
                    start.0.store(round, Ordering::Release);
                    wait(&ready, round);
                    // The counters are in the cache, as they are when a
                    // processor stores to data.
                    for _ in 0..8 {
                        std::hint::black_box(dir.is_code_page(host));
                    }
                    code.0.store(round, Ordering::Relaxed);
                    dir.notify_write_host(host, 4, None);
                    end.0.store(round, Ordering::Release);
                }
            });
            for round in 1..=ROUNDS {
                wait(&start, round);
                ready.0.store(round, Ordering::Release);
                // Let the two threads meet at different points. The store to
                // the code has to fetch the cache line from this processor.
                for count in 0..round % 100 {
                    code.1.store(count, Ordering::Relaxed);
                }
                let marked = dir.mark_code_page(host, None);
                let is_new = code.0.load(Ordering::Relaxed) == round;
                wait(&end, round);
                let is_reported = dir.page_write_epoch(host) != marked;
                lost += u32::from(!is_new && !is_reported);
                dir.unmark_code_page(host);
            }
        });
        assert_eq!(lost, 0, "of {ROUNDS} stores");
    }

    #[test]
    fn marking_a_page_waits_for_direct_writers() {
        let dir = CodePageDirectory::new_standalone();
        let writes = dir.begin_direct_writes().unwrap();
        let marked = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                dir.mark_code_page(0x1000, None);
                marked.store(1, Ordering::SeqCst);
            });
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert_eq!(marked.load(Ordering::SeqCst), 0);
            drop(writes);
        });
        assert_eq!(marked.load(Ordering::SeqCst), 1);
        assert!(dir.begin_direct_writes().is_none());
        dir.unmark_code_page(0x1000);
        assert!(dir.begin_direct_writes().is_some());
    }
}
