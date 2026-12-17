//! Sharded thread-safe shared translation cache (`SharedCodeCache`) and
//! per-vCPU lock-free L1 cache (`L1CodeCache`) with `CodePageDirectory` SMC
//! epoch validation and single-flight compilation deduplication.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::{Arc, Condvar, Mutex};

use crate::vm::memory::code_pages::CodePageDirectory;
use crate::vm::sync::lock_order::{LockRank, RankedRwLock};

/// Number of independent cache shards (power of two).
const NUM_SHARDS: usize = 64;
/// Number of direct-mapped entries in a per-vCPU L1 cache (power of two).
const L1_SIZE: usize = 256;
const L1_MASK: usize = L1_SIZE - 1;

/// Physical-page epoch witness attached to one compiled region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageEpoch {
    /// Host virtual address of the 4 KiB physical guest RAM page (`ptr & !0xFFF`).
    pub host_page_addr: usize,
    /// `CodePageDirectory::page_write_epoch(host_page_addr)` captured before lifting bytes.
    pub write_epoch: u64,
}

struct SharedEntry<V> {
    value: Arc<V>,
    pages: Box<[PageEpoch]>,
}

impl<V> SharedEntry<V> {
    #[inline]
    fn is_fresh(&self, code_pages: &CodePageDirectory) -> bool {
        self.pages
            .iter()
            .all(|pe| code_pages.page_write_epoch(pe.host_page_addr) == pe.write_epoch)
    }
}

struct Shard<K, V> {
    entries: RankedRwLock<HashMap<K, SharedEntry<V>>>,
}

struct InFlightEntry {
    done: bool,
}

/// 64-shard concurrent JIT translation cache shared across all vCPUs in a VM.
///
/// Each compiled region records the `(pfn, write_epoch)` witnesses of every
/// guest code page it covers and registers those pages in [`CodePageDirectory`]
/// so any peer write to a compiled page triggers immediate SMC invalidation.
pub struct SharedCodeCache<K, V> {
    shards: Box<[Shard<K, V>]>,
    code_pages: Arc<CodePageDirectory>,
    per_shard_cap: usize,
    in_flight: Mutex<HashMap<K, Arc<(Mutex<InFlightEntry>, Condvar)>>>,
}

impl<K, V> SharedCodeCache<K, V>
where
    K: Eq + Hash + Clone,
{
    /// Create a shared translation cache bound to `code_pages` with an
    /// approximate total capacity `max_entries`.
    pub fn new(code_pages: Arc<CodePageDirectory>, max_entries: usize) -> Self {
        let per_shard_cap = (max_entries / NUM_SHARDS).max(8);
        let shards = (0..NUM_SHARDS)
            .map(|i| Shard {
                entries: RankedRwLock::new(
                    HashMap::new(),
                    LockRank::CodeCacheOrSlab,
                    i as u64,
                    "shared_code_cache_shard",
                ),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            shards,
            code_pages,
            per_shard_cap,
            in_flight: Mutex::new(HashMap::new()),
        }
    }

    /// Reference to the bound [`CodePageDirectory`].
    #[inline]
    pub fn code_pages(&self) -> &Arc<CodePageDirectory> {
        &self.code_pages
    }

    #[inline]
    fn shard_index(&self, key: &K) -> usize {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        // Use a deterministic mixing hash so identical keys always hit the same shard.
        let _ = &mut h;
        let mut hasher = FnvHasher::default();
        key.hash(&mut hasher);
        (hasher.finish() as usize) & (NUM_SHARDS - 1)
    }

    /// Fast read-only lookup validated against `CodePageDirectory` page epochs.
    pub fn get(&self, key: &K) -> Option<Arc<V>> {
        let shard = &self.shards[self.shard_index(key)];
        let guard = shard.entries.read().unwrap_or_else(|e| e.into_inner());
        let entry = guard.get(key)?;
        if entry.is_fresh(&self.code_pages) {
            Some(Arc::clone(&entry.value))
        } else {
            None
        }
    }

    /// Insert a freshly compiled region along with the `(host_page_addr, write_epoch)`
    /// witnesses captured BEFORE lifting its guest bytes.
    ///
    /// Automatically marks each covered page in `CodePageDirectory` and unmarks
    /// pages of any evicted entry.
    pub fn insert(&self, key: K, value: Arc<V>, pages: Vec<PageEpoch>) -> Arc<V> {
        for pe in &pages {
            self.code_pages.mark_code_page(pe.host_page_addr, None);
        }
        let shard = &self.shards[self.shard_index(&key)];
        let mut guard = shard.entries.write().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= self.per_shard_cap && !guard.contains_key(&key) {
            // Evict stale entries first; if still full, drop the shard cleanly.
            let mut evicted_pages = Vec::new();
            guard.retain(|_, e| {
                if e.is_fresh(&self.code_pages) {
                    true
                } else {
                    for pe in e.pages.iter() {
                        evicted_pages.push(pe.host_page_addr);
                    }
                    false
                }
            });
            if guard.len() >= self.per_shard_cap {
                for (_, e) in guard.drain() {
                    for pe in e.pages.iter() {
                        evicted_pages.push(pe.host_page_addr);
                    }
                }
            }
            drop(guard);
            for page in evicted_pages {
                self.code_pages.unmark_code_page(page);
            }
            guard = shard.entries.write().unwrap_or_else(|e| e.into_inner());
        }
        let old = guard.insert(
            key,
            SharedEntry {
                value: Arc::clone(&value),
                pages: pages.into_boxed_slice(),
            },
        );
        drop(guard);
        if let Some(prev) = old {
            for pe in prev.pages.iter() {
                self.code_pages.unmark_code_page(pe.host_page_addr);
            }
        }
        value
    }

    /// Look up `key`, or compile it with single-flight deduplication so when
    /// multiple cores simultaneously miss on the same cold hot loop, only one
    /// core compiles while peers wait and reuse the resulting `Arc<V>`.
    pub fn get_or_compile<F>(&self, key: K, compile: F) -> Option<Arc<V>>
    where
        F: FnOnce() -> Option<(V, Vec<PageEpoch>)>,
    {
        if let Some(hit) = self.get(&key) {
            return Some(hit);
        }

        // Single-flight coordination.
        let waiter = {
            let mut inflight = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = inflight.get(&key) {
                Some(Arc::clone(existing))
            } else {
                inflight.insert(
                    key.clone(),
                    Arc::new((Mutex::new(InFlightEntry { done: false }), Condvar::new())),
                );
                None
            }
        };

        if let Some(gate) = waiter {
            let (lock, cvar) = &*gate;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !st.done {
                st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            return self.get(&key);
        }

        // We are the single compiler for `key`. Ensure the gate is ALWAYS
        // signaled even if `compile()` panics.
        struct FlightGuard<'a, K: Eq + Hash + Clone, V> {
            cache: &'a SharedCodeCache<K, V>,
            key: K,
        }
        impl<K: Eq + Hash + Clone, V> Drop for FlightGuard<'_, K, V> {
            fn drop(&mut self) {
                let gate = {
                    let mut inflight = self
                        .cache
                        .in_flight
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    inflight.remove(&self.key)
                };
                if let Some(gate) = gate {
                    let (lock, cvar) = &*gate;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    st.done = true;
                    cvar.notify_all();
                }
            }
        }
        let _guard = FlightGuard {
            cache: self,
            key: key.clone(),
        };

        // Re-check cache after claiming flight in case a peer just finished.
        if let Some(hit) = self.get(&key) {
            return Some(hit);
        }

        let (compiled, pages) = compile()?;
        // Verify none of the source pages were modified mid-compile.
        let still_fresh = pages
            .iter()
            .all(|pe| self.code_pages.page_write_epoch(pe.host_page_addr) == pe.write_epoch);
        let arc = Arc::new(compiled);
        if still_fresh {
            Some(self.insert(key, arc, pages))
        } else {
            // Do not publish stale bytes to the shared cache; let caller retry.
            None
        }
    }

    /// Clear all cached regions and release their `CodePageDirectory` refs.
    pub fn clear(&self) {
        let mut pages = Vec::new();
        for shard in self.shards.iter() {
            let mut guard = shard.entries.write().unwrap_or_else(|e| e.into_inner());
            for (_, entry) in guard.drain() {
                for pe in entry.pages.iter() {
                    pages.push(pe.host_page_addr);
                }
            }
        }
        for page in pages {
            self.code_pages.unmark_code_page(page);
        }
    }

    /// Total number of cached regions across all shards.
    pub fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.entries.read().unwrap_or_else(|e| e.into_inner()).len())
            .sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Lock-free 256-entry direct-mapped per-vCPU L1 cache sitting in front of
/// [`SharedCodeCache`]. Validated in 1 relaxed/acquire atomic load against
/// `CodePageDirectory::smc_epoch()`.
pub struct L1CodeCache<K, V> {
    entries: Box<[Option<(K, Arc<V>)>]>,
    observed_smc_epoch: u64,
}

impl<K, V> L1CodeCache<K, V>
where
    K: Eq + Hash + Copy,
{
    pub fn new() -> Self {
        Self {
            entries: (0..L1_SIZE)
                .map(|_| None)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            observed_smc_epoch: 0,
        }
    }

    #[inline]
    fn slot(key: &K) -> usize {
        let mut h = FnvHasher::default();
        key.hash(&mut h);
        (h.finish() as usize) & L1_MASK
    }

    /// Look up `key` in L1; flushes L1 lazily if `code_pages.smc_epoch()` advanced.
    #[inline]
    pub fn get(&mut self, key: &K, code_pages: &CodePageDirectory) -> Option<&Arc<V>> {
        let epoch = code_pages.smc_epoch();
        if epoch != self.observed_smc_epoch {
            self.clear();
            self.observed_smc_epoch = epoch;
            return None;
        }
        let slot = Self::slot(key);
        match &self.entries[slot] {
            Some((k, v)) if k == key => Some(v),
            _ => None,
        }
    }

    /// Insert into L1 at `smc_epoch`.
    #[inline]
    pub fn insert(&mut self, key: K, value: Arc<V>, code_pages: &CodePageDirectory) {
        let epoch = code_pages.smc_epoch();
        if epoch != self.observed_smc_epoch {
            self.clear();
            self.observed_smc_epoch = epoch;
        }
        let slot = Self::slot(&key);
        self.entries[slot] = Some((key, value));
    }

    /// Drop all L1 entries (e.g. on CR3 switch / TLB flush / SMC).
    pub fn clear(&mut self) {
        for slot in self.entries.iter_mut() {
            *slot = None;
        }
    }
}

impl<K: Eq + Hash + Copy, V> Default for L1CodeCache<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

/// Fast deterministic FNV-1a 64-bit hasher for cache shard / L1 indexing.
struct FnvHasher(u64);

impl Default for FnvHasher {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for FnvHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn single_flight_deduplicates_concurrent_compilation_and_smc_invalidates() {
        let dir = CodePageDirectory::new_standalone();
        let cache: Arc<SharedCodeCache<u64, u32>> =
            Arc::new(SharedCodeCache::new(dir.clone(), 256));
        let compile_calls = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(std::sync::Barrier::new(8));
        const TEST_PAGE: usize = 0x1000;

        std::thread::scope(|s| {
            for _ in 0..8 {
                let c = cache.clone();
                let d = dir.clone();
                let calls = compile_calls.clone();
                let b = barrier.clone();
                s.spawn(move || {
                    b.wait();
                    let val = c
                        .get_or_compile(0x1000, || {
                            let epoch = d.page_write_epoch(TEST_PAGE);
                            calls.fetch_add(1, Ordering::Relaxed);
                            std::thread::sleep(std::time::Duration::from_millis(5));
                            Some((
                                42u32,
                                vec![PageEpoch {
                                    host_page_addr: TEST_PAGE,
                                    write_epoch: epoch,
                                }],
                            ))
                        })
                        .expect("compiled value");
                    assert_eq!(*val, 42);
                });
            }
        });

        assert_eq!(compile_calls.load(Ordering::Relaxed), 1);
        assert!(dir.is_code_page(TEST_PAGE));

        // L1 hit before SMC, miss after SMC write to TEST_PAGE.
        let mut l1 = L1CodeCache::new();
        let entry = cache.get(&0x1000).unwrap();
        l1.insert(0x1000, entry, &dir);
        assert_eq!(**l1.get(&0x1000, &dir).unwrap(), 42);

        dir.notify_write_host(TEST_PAGE, 4, None);
        assert!(l1.get(&0x1000, &dir).is_none());
        assert!(cache.get(&0x1000).is_none());
    }
}
