//! Sharded thread-safe shared translation cache (`SharedCodeCache`) and
//! per-vCPU lock-free L1 cache (`L1CodeCache`) with `CodePageDirectory` SMC
//! epoch validation and single-flight compilation deduplication.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use rax_core::sync::lock_order::{LockRank, RankedRwLock};
use rax_memory::code_pages::CodePageDirectory;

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

/// Page marks held continuously from before the first read until eviction.
/// Dropping an unsuccessful compilation releases all marks, even on unwind.
pub struct CompilationPages {
    directory: Arc<CodePageDirectory>,
    pages: Vec<PageEpoch>,
}

impl CompilationPages {
    /// Call before reading bytes from each source page.
    pub fn mark(&mut self, host_page_addr: usize) {
        let write_epoch = self.directory.mark_code_page(host_page_addr, None);
        self.pages.push(PageEpoch {
            host_page_addr,
            write_epoch,
        });
    }

    fn is_fresh(&self) -> bool {
        self.pages
            .iter()
            .all(|pe| self.directory.page_write_epoch(pe.host_page_addr) == pe.write_epoch)
    }
}

impl Drop for CompilationPages {
    fn drop(&mut self) {
        for page in &self.pages {
            self.directory.unmark_code_page(page.host_page_addr);
        }
    }
}

struct SharedEntry<V> {
    live: Arc<AtomicBool>,
    pages: CompilationPages,
    value: Arc<V>,
}

impl<V> Drop for SharedEntry<V> {
    fn drop(&mut self) {
        // Invalidate all L1 copies before the field destructors unmark pages.
        self.live.store(false, Ordering::Release);
    }
}

/// A checked publication. The key and cache identity cannot be substituted.
pub struct CacheHit<K, V> {
    owner: Arc<()>,
    key: K,
    value: Arc<V>,
    live: Arc<AtomicBool>,
    epoch: u64,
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
    owner: Arc<()>,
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
            owner: Arc::new(()),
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
        let mut hasher = FnvHasher::default();
        key.hash(&mut hasher);
        (hasher.finish() as usize) & (NUM_SHARDS - 1)
    }

    /// Fast read-only lookup validated against `CodePageDirectory` page epochs.
    pub fn get(&self, key: &K) -> Option<Arc<V>> {
        let shard = &self.shards[self.shard_index(key)];
        let guard = shard.entries.read().unwrap_or_else(|e| e.into_inner());
        let entry = guard.get(key)?;
        entry.pages.is_fresh().then(|| Arc::clone(&entry.value))
    }

    /// Capture the epoch before checking witnesses. A concurrent write cannot
    /// be hidden by stamping an old value with the newer epoch at L1 insertion.
    pub fn lookup(&self, key: &K) -> Option<CacheHit<K, V>> {
        let shard = &self.shards[self.shard_index(key)];
        let guard = shard.entries.read().unwrap_or_else(|e| e.into_inner());
        let entry = guard.get(key)?;
        let epoch = self.code_pages.smc_epoch();
        entry.pages.is_fresh().then(|| CacheHit {
            owner: self.owner.clone(),
            key: key.clone(),
            value: entry.value.clone(),
            live: entry.live.clone(),
            epoch,
        })
    }

    /// Publish only if the compiler held every source page continuously.
    fn publish(&self, key: K, value: V, pages: CompilationPages) -> Option<Arc<V>> {
        let shard = &self.shards[self.shard_index(&key)];
        let value = Arc::new(value);
        let mut guard = shard.entries.write().unwrap_or_else(|e| e.into_inner());
        if !Arc::ptr_eq(&pages.directory, &self.code_pages)
            || pages.pages.is_empty()
            || !pages.is_fresh()
        {
            return None;
        }
        let mut retired = Vec::new();
        if guard.len() >= self.per_shard_cap && !guard.contains_key(&key) {
            retired.extend(
                guard
                    .extract_if(|_, entry| !entry.pages.is_fresh())
                    .map(|(_, entry)| entry),
            );
            if guard.len() >= self.per_shard_cap {
                retired.extend(guard.drain().map(|(_, entry)| entry));
            }
        }
        let old = guard.insert(
            key,
            SharedEntry {
                value: value.clone(),
                live: Arc::new(AtomicBool::new(true)),
                pages,
            },
        );
        retired.extend(old);
        for entry in &retired {
            entry.live.store(false, Ordering::Release);
        }
        drop(guard);
        // User values may have reentrant destructors.
        drop(retired);
        Some(value)
    }

    /// Compile a replacement even if the key already exists. The callback
    /// must mark every source page before reading it.
    pub fn insert<F>(&self, key: K, compile: F) -> Option<Arc<V>>
    where
        F: FnOnce(&mut CompilationPages) -> Option<V>,
    {
        let mut pages = CompilationPages {
            directory: self.code_pages.clone(),
            pages: Vec::new(),
        };
        let value = compile(&mut pages)?;
        self.publish(key, value, pages)
    }

    /// Look up `key`, or compile it with single-flight deduplication so when
    /// multiple cores simultaneously miss on the same cold hot loop, only one
    /// core compiles while peers wait and reuse the resulting `Arc<V>`.
    pub fn get_or_compile<F>(&self, key: K, compile: F) -> Option<Arc<V>>
    where
        F: FnOnce(&mut CompilationPages) -> Option<V>,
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

        self.insert(key, compile)
    }

    /// Clear all cached regions and release their code page references.
    pub fn clear(&self) {
        for shard in self.shards.iter() {
            let mut guard = shard.entries.write().unwrap_or_else(|e| e.into_inner());
            let retired = std::mem::take(&mut *guard);
            for entry in retired.values() {
                entry.live.store(false, Ordering::Release);
            }
            drop(guard);
            drop(retired);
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

/// Direct-mapped per-vCPU cache. A hit checks ownership, publication lifetime
/// and the directory SMC epoch without taking a shard lock.
pub struct L1CodeCache<K, V> {
    entries: Box<[Option<CacheHit<K, V>>]>,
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
        }
    }

    #[inline]
    fn slot(key: &K) -> usize {
        let mut h = FnvHasher::default();
        key.hash(&mut h);
        (h.finish() as usize) & L1_MASK
    }

    #[inline]
    fn current(hit: &CacheHit<K, V>, cache: &SharedCodeCache<K, V>) -> bool {
        Arc::ptr_eq(&hit.owner, &cache.owner)
            && hit.epoch == cache.code_pages.smc_epoch()
            && hit.live.load(Ordering::Acquire)
    }

    #[inline]
    pub fn get(&self, key: &K, cache: &SharedCodeCache<K, V>) -> Option<&Arc<V>> {
        let hit = self.entries[Self::slot(key)].as_ref()?;
        (hit.key == *key && Self::current(hit, cache)).then_some(&hit.value)
    }

    /// Reject a delayed fill from a replaced entry or a different cache.
    #[inline]
    pub fn insert(&mut self, hit: CacheHit<K, V>, cache: &SharedCodeCache<K, V>) -> bool {
        if !Self::current(&hit, cache) {
            return false;
        }
        let slot = Self::slot(&hit.key);
        self.entries[slot] = Some(hit);
        true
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
                let calls = compile_calls.clone();
                let b = barrier.clone();
                s.spawn(move || {
                    b.wait();
                    let val = c
                        .get_or_compile(0x1000, |pages| {
                            pages.mark(TEST_PAGE);
                            calls.fetch_add(1, Ordering::Relaxed);
                            std::thread::sleep(std::time::Duration::from_millis(5));
                            Some(42u32)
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
        let entry = cache.lookup(&0x1000).unwrap();
        assert!(l1.insert(entry, &cache));
        assert_eq!(**l1.get(&0x1000, &cache).unwrap(), 42);

        dir.notify_write_host(TEST_PAGE, 4, None);
        assert!(l1.get(&0x1000, &cache).is_none());
        assert!(cache.get(&0x1000).is_none());
    }

    #[test]
    fn retired_publications_cannot_survive_or_refill_l1() {
        let dir = CodePageDirectory::new_standalone();
        let cache = SharedCodeCache::new(dir.clone(), 1);
        let other = SharedCodeCache::new(dir.clone(), 1);
        let mut l1 = L1CodeCache::new();
        let page = 0x1000;
        let fill = |key: u64, addr| {
            cache
                .insert(key, |pages| {
                    pages.mark(addr);
                    Some(key)
                })
                .unwrap()
        };
        fill(0, page);
        assert!(l1.insert(cache.lookup(&0).unwrap(), &cache));
        assert!(l1.get(&0, &other).is_none());
        assert!(!l1.insert(cache.lookup(&0).unwrap(), &other));
        let delayed = cache.lookup(&0).unwrap();
        let epoch = dir.smc_epoch();
        for key in (1..)
            .filter(|key| cache.shard_index(key) == cache.shard_index(&0))
            .take(cache.per_shard_cap)
        {
            fill(key, 0x2000);
        }
        assert!(!dir.is_code_page(page));
        dir.notify_write_host(page, 4, None);
        assert_eq!(dir.smc_epoch(), epoch);
        assert!(l1.get(&0, &cache).is_none());
        assert!(!l1.insert(delayed, &cache));
        fill(0, page);
        fill(1, page);
        assert!(l1.insert(cache.lookup(&0).unwrap(), &cache));
        fill(0, 0x3000);
        assert!(dir.is_code_page(page));
        assert!(l1.get(&0, &cache).is_none());
        assert!(l1.insert(cache.lookup(&0).unwrap(), &cache));
        cache.clear();
        assert!(l1.get(&0, &cache).is_none());
        assert!(!dir.has_compiled_pages());
        fill(0, page);
        let old = cache.lookup(&0).unwrap();
        drop(cache);
        assert!(!old.live.load(Ordering::Acquire));
        assert!(!dir.has_compiled_pages());
    }

    #[test]
    fn failed_or_racing_compilations_release_marks() {
        let dir = CodePageDirectory::new_standalone();
        let cache = SharedCodeCache::<u64, u64>::new(dir.clone(), 1);
        assert!(
            cache
                .get_or_compile(0, |pages| {
                    pages.mark(0x1000);
                    pages.mark(0x2000);
                    dir.notify_write_host(0x1000, 1, None);
                    Some(1)
                })
                .is_none()
        );
        assert!(!dir.has_compiled_pages());
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cache.get_or_compile(0, |pages| {
                pages.mark(0x1000);
                panic!("failed translation");
            })
        }));
        assert!(failed.is_err());
        assert!(!dir.has_compiled_pages());
        cache
            .get_or_compile(0, |pages| {
                pages.mark(0x1000);
                Some(2)
            })
            .unwrap();
        let delayed = cache.lookup(&0).unwrap();
        dir.notify_write_host(0x1000, 1, None);
        assert!(!L1CodeCache::new().insert(delayed, &cache));
    }
}
