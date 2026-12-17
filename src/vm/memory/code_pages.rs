//! Global cross-vCPU physical code-page SMC (self-modifying code) directory.
//!
//! Tracks which 4 KiB physical host pages currently back compiled JIT blocks
//! across all vCPUs / guest threads sharing a [`GuestMemoryMmap`] backing:
//! - **Fast path (no compiled pages or non-code data page)**: a single relaxed
//!   atomic load (`total_compiled_pages == 0` or `page_refs[bucket] == 0`) —
//!   zero mutex acquisitions on normal data stores.
//! - **Memory footprint**: fixed 4096-bucket hashed refcount + epoch table
//!   (`~48 KiB` per directory, independent of 4 GiB–64 GiB guest RAM padding!),
//!   with zero false negatives.
//! - **Cross-vCPU coherence**:
//!   - `mark_code_page(host_page)` increments `page_refs[bucket]` and broadcasts
//!     [`kick_bits::TLB`] to peers so they drop direct write fast-TLB pointers
//!     for that page.
//!   - `notify_write_host(host_addr, len)` checks touched buckets; if any bucket
//!     has `page_refs != 0`, it bumps `page_epochs[bucket]` and global
//!     `smc_epoch` and broadcasts [`kick_bits::SMC`] to all registered peers.

use crate::vm::sync::kick::{VcpuKick, kick_bits};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use vm_memory::{GuestAddress, GuestMemory, GuestMemoryMmap, GuestMemoryRegion};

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

#[inline]
fn page_bucket(host_addr: usize) -> usize {
    // Mix upper bits to reduce collisions across large physical address ranges.
    let pfn = host_addr >> 12;
    (pfn ^ (pfn >> 12) ^ (pfn >> 24)) & CODE_PAGE_MASK
}

/// Cross-vCPU physical code-page tracking and SMC broadcast directory.
pub struct CodePageDirectory {
    /// Total active compiled code-page references across all buckets.
    total_compiled: AtomicUsize,
    /// Monotonic global SMC invalidation epoch (bumped on every write to a compiled page).
    smc_epoch: AtomicU64,
    /// Per-bucket count of compiled references. Zero false negatives.
    page_refs: Box<[AtomicU32; CODE_PAGE_BUCKETS]>,
    /// Per-bucket monotonic write epoch.
    page_epochs: Box<[AtomicU64; CODE_PAGE_BUCKETS]>,
    /// Registered peer vCPU / worker kicks for TLB / SMC broadcast.
    kicks: RwLock<Vec<Weak<VcpuKick>>>,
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

    /// Return the shared [`CodePageDirectory`] for `memory` (all clones and
    /// views of the same backing share one directory).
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
        let refs: Box<[AtomicU32; CODE_PAGE_BUCKETS]> = (0..CODE_PAGE_BUCKETS)
            .map(|_| AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("exact bucket count"));
        let epochs: Box<[AtomicU64; CODE_PAGE_BUCKETS]> = (0..CODE_PAGE_BUCKETS)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("exact bucket count"));
        Arc::new(Self {
            total_compiled: AtomicUsize::new(0),
            smc_epoch: AtomicU64::new(1),
            page_refs: refs,
            page_epochs: epochs,
            kicks: RwLock::new(Vec::new()),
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

    /// Current write epoch of the 4 KiB physical page containing `host_addr`.
    #[inline]
    pub fn page_write_epoch(&self, host_addr: usize) -> u64 {
        self.page_epochs[page_bucket(host_addr)].load(Ordering::Acquire)
    }

    /// Fast lock-free check used by JIT fast-TLBs before caching a direct
    /// write pointer to `host_page`.
    #[inline]
    pub fn is_code_page(&self, host_addr: usize) -> bool {
        if self.total_compiled.load(Ordering::Relaxed) == 0 {
            return false;
        }
        self.page_refs[page_bucket(host_addr)].load(Ordering::Acquire) != 0
    }

    /// Mark the 4 KiB physical page containing `host_addr` as backing compiled
    /// JIT code. Returns the page's write epoch at the time of marking.
    ///
    /// When the page transitions from `0 -> 1` compiled refs, broadcasts
    /// [`kick_bits::TLB`] to all registered peer vCPUs (except `origin_kick`,
    /// if provided) so they evict any cached direct-write fast-TLB slot.
    pub fn mark_code_page(&self, host_addr: usize, origin_kick: Option<&Arc<VcpuKick>>) -> u64 {
        let b = page_bucket(host_addr);
        self.total_compiled.fetch_add(1, Ordering::AcqRel);
        let prev = self.page_refs[b].fetch_add(1, Ordering::AcqRel);
        // Pair with writer's store + SeqCst fence so no concurrent write is missed.
        fence(Ordering::SeqCst);
        let epoch = self.page_epochs[b].load(Ordering::Acquire);
        if prev == 0 {
            self.broadcast(kick_bits::TLB, origin_kick);
        }
        epoch
    }

    /// Decrement compiled reference count for a physical page when a compiled
    /// region is evicted/reclaimed.
    pub fn unmark_code_page(&self, host_addr: usize) {
        let b = page_bucket(host_addr);
        let _ = self.page_refs[b].fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
            c.checked_sub(1)
        });
        let _ = self
            .total_compiled
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));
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
        if len == 0 || self.total_compiled.load(Ordering::Relaxed) == 0 {
            return false;
        }
        self.notify_write_host_slow(host_addr, len, origin_kick)
    }

    #[cold]
    fn notify_write_host_slow(
        &self,
        host_addr: usize,
        len: usize,
        origin_kick: Option<&Arc<VcpuKick>>,
    ) -> bool {
        fence(Ordering::SeqCst);
        let first_page = host_addr & !0xFFF;
        let last_page = host_addr.saturating_add(len - 1) & !0xFFF;
        let mut hit = false;
        let mut page = first_page;
        loop {
            let b = page_bucket(page);
            if self.page_refs[b].load(Ordering::Acquire) != 0 {
                self.page_epochs[b].fetch_add(1, Ordering::AcqRel);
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
        if len == 0 || self.total_compiled.load(Ordering::Relaxed) == 0 {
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
}
