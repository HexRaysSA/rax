//! Profiler singleton and thread-local sharded data collection logic.

use rax_core::time::Instant;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use super::memory;
use super::stats::{OpcodeKey, OpcodeStats};

/// Number of samples accumulated per thread-local shard before merging into
/// the global [`Profiler`] (eliminates per-instruction global mutex contention).
const SHARD_FLUSH_THRESHOLD: u64 = 256;

struct ProfileShard {
    entries: HashMap<usize, OpcodeStats>,
    pending: u64,
}

impl ProfileShard {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            pending: 0,
        }
    }

    fn record(&mut self, idx: usize, elapsed: u64, mem_stats: &super::stats::MemoryAccessStats) {
        self.entries
            .entry(idx)
            .or_default()
            .record(elapsed, mem_stats);
        self.pending += 1;
        if self.pending >= SHARD_FLUSH_THRESHOLD {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if self.pending == 0 {
            return;
        }
        if let Some(profiler) = PROFILER.get() {
            let mut profiler = lock(profiler);
            for (idx, stats) in self.entries.drain() {
                if idx < OpcodeKey::MAX_INDEX {
                    profiler.stats[idx].merge(&stats);
                }
            }
        } else {
            self.entries.clear();
        }
        self.pending = 0;
    }
}

impl Drop for ProfileShard {
    fn drop(&mut self) {
        self.flush();
    }
}

// Thread-local storage for the current instruction's OpcodeKey and per-thread
// statistics shard.
thread_local! {
    static CURRENT_OPCODE_KEY: Cell<Option<OpcodeKey>> = const { Cell::new(None) };
    static PROFILE_SHARD: RefCell<ProfileShard> = RefCell::new(ProfileShard::new());
}

/// Global profiler instance.
static PROFILER: OnceLock<Mutex<Profiler>> = OnceLock::new();

/// Lock the profiler. Its samples are still good after a thread has panicked
/// with the profiler locked.
fn lock(profiler: &Mutex<Profiler>) -> MutexGuard<'_, Profiler> {
    profiler.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Flag indicating profiling is active (for fast path check).
static PROFILING_ENABLED: AtomicBool = AtomicBool::new(false);

/// Cached live-output interval (avoids locking `PROFILER` on every instruction).
static LIVE_INTERVAL: AtomicU64 = AtomicU64::new(0);

/// Decode cache hit counter.
static CACHE_HITS: AtomicU64 = AtomicU64::new(0);

/// Decode cache miss counter.
static CACHE_MISSES: AtomicU64 = AtomicU64::new(0);

/// Total instructions profiled.
static TOTAL_INSTRUCTIONS: AtomicU64 = AtomicU64::new(0);

/// Last instruction count when live stats were output.
static LAST_LIVE_OUTPUT: AtomicU64 = AtomicU64::new(0);

/// Configuration for the profiling system.
#[derive(Clone)]
pub struct ProfilingConfig {
    /// Enable memory access tracking (adds slight overhead).
    pub track_memory: bool,
    /// Interval for live stats output (number of instructions, 0 = disabled).
    pub live_interval: u64,
    /// Path for JSON export (None = no export).
    pub json_path: Option<PathBuf>,
}

impl Default for ProfilingConfig {
    fn default() -> Self {
        Self {
            track_memory: true,
            live_interval: 10_000_000, // Every 10M instructions
            json_path: None,
        }
    }
}

/// The profiler collects per-opcode statistics.
pub struct Profiler {
    /// Per-opcode statistics array, indexed by OpcodeKey::to_index().
    stats: Box<[OpcodeStats; OpcodeKey::MAX_INDEX]>,
    /// Start time for IPS calculation.
    start_time: Instant,
    /// Configuration.
    config: ProfilingConfig,
}

impl Profiler {
    /// Create a new profiler with the given configuration.
    fn new(config: ProfilingConfig) -> Self {
        // Use a Vec and convert to boxed array to avoid stack overflow
        let stats_vec: Vec<OpcodeStats> = (0..OpcodeKey::MAX_INDEX)
            .map(|_| OpcodeStats::default())
            .collect();
        let stats: Box<[OpcodeStats; OpcodeKey::MAX_INDEX]> = stats_vec
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| panic!("stats array size mismatch"));

        Self {
            stats,
            start_time: Instant::now(),
            config,
        }
    }

    /// Get a reference to the stats array.
    pub fn stats(&self) -> &[OpcodeStats; OpcodeKey::MAX_INDEX] {
        &self.stats
    }

    /// Get the elapsed time since profiling started.
    pub fn elapsed(&self) -> std::time::Duration {
        self.start_time.elapsed()
    }

    /// Get the configuration.
    pub fn config(&self) -> &ProfilingConfig {
        &self.config
    }
}

/// Initialize the profiling system with the given configuration.
pub fn init(config: ProfilingConfig) {
    let interval = config.live_interval;
    let profiler = Profiler::new(config);
    if PROFILER.set(Mutex::new(profiler)).is_err() {
        eprintln!("[profiling] Warning: profiler already initialized");
        return;
    }
    LIVE_INTERVAL.store(interval, Ordering::Release);
    PROFILING_ENABLED.store(true, Ordering::Release);
    eprintln!("[profiling] Instruction profiling enabled");
}

/// Flush the calling thread's local profile shard into the global [`Profiler`].
pub fn flush_current_thread() {
    let _ = PROFILE_SHARD.try_with(|shard| shard.borrow_mut().flush());
}

/// Check if profiling is enabled (fast path).
#[inline(always)]
pub fn is_enabled() -> bool {
    PROFILING_ENABLED.load(Ordering::Relaxed)
}

/// Set the current instruction's OpcodeKey for profiling.
/// Call this from dispatch functions that know the precise opcode type.
#[inline(always)]
pub fn set_current_opcode_key(key: OpcodeKey) {
    CURRENT_OPCODE_KEY.set(Some(key));
}

/// Take the current OpcodeKey, clearing it for the next instruction.
#[inline(always)]
pub fn take_current_opcode_key() -> Option<OpcodeKey> {
    CURRENT_OPCODE_KEY.take()
}

/// Shutdown the profiler and export results if configured.
///
/// The JSON profile is written before anything is printed, and a failure to
/// print is ignored. When several threads call this, one of them exports the
/// results and the others return after it has finished.
pub fn shutdown() {
    let Some(profiler) = PROFILER.get() else {
        return;
    };
    flush_current_thread();

    // Held until the results are out.
    let profiler = lock(profiler);
    if !PROFILING_ENABLED.swap(false, Ordering::AcqRel) {
        return;
    }

    let export = profiler
        .config
        .json_path
        .as_deref()
        .map(|path| (path, super::reporter::write_json(&profiler, path)));

    // Print final summary
    super::reporter::print_summary(&profiler);

    match export {
        Some((path, Ok(()))) => {
            log_line!("[profiling] JSON report exported to: {}", path.display());
        }
        Some((_, Err(e))) => log_line!("[profiling] Error exporting JSON: {}", e),
        None => {}
    }
}

/// Record a decode cache hit.
#[inline(always)]
pub fn record_cache_hit() {
    CACHE_HITS.fetch_add(1, Ordering::Relaxed);
}

/// Record a decode cache miss.
#[inline(always)]
pub fn record_cache_miss() {
    CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
}

/// Get decode cache statistics.
pub fn cache_stats() -> (u64, u64) {
    (
        CACHE_HITS.load(Ordering::Relaxed),
        CACHE_MISSES.load(Ordering::Relaxed),
    )
}

/// Get total instructions profiled.
pub fn total_instructions() -> u64 {
    TOTAL_INSTRUCTIONS.load(Ordering::Relaxed)
}

/// Record the end of an instruction execution (lock-free thread-local shard).
#[inline]
pub fn end_instruction(key: OpcodeKey, start: Instant) {
    // Even a discarded sample would update floating-point statistics and
    // could set the host's inexact flag during instruction verification.
    if !is_enabled() {
        memory::reset();
        return;
    }

    let elapsed = start.elapsed().as_nanos() as u64;

    // Get memory stats (resets thread-local counters)
    let mem_stats = memory::take_stats();

    let idx = key.to_index();
    if idx < OpcodeKey::MAX_INDEX {
        let _ = PROFILE_SHARD.try_with(|shard| {
            shard.borrow_mut().record(idx, elapsed, &mem_stats);
        });
    }

    // Update total count
    let total = TOTAL_INSTRUCTIONS.fetch_add(1, Ordering::Relaxed) + 1;

    // Lock-free interval check + CAS so concurrent threads never underflow
    // `total - last` or emit duplicate live reports.
    let interval = LIVE_INTERVAL.load(Ordering::Relaxed);
    if interval > 0 {
        let last = LAST_LIVE_OUTPUT.load(Ordering::Relaxed);
        if total.saturating_sub(last) >= interval
            && LAST_LIVE_OUTPUT
                .compare_exchange(last, total, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        {
            flush_current_thread();
            super::reporter::print_live_stats();
            let export = with_profiler(|profiler| match &profiler.config.json_path {
                // After a shutdown, which clears the flag with the profiler
                // locked, the process may end while the file is written.
                Some(path) if is_enabled() => super::reporter::write_json(profiler, path),
                _ => Ok(()),
            });
            if let Some(Err(e)) = export {
                log_line!("[profiling] Error exporting JSON: {}", e);
            }
        }
    }
}

/// Check if live stats should be output (for integration in run loop).
pub fn should_output_live(total_insns: u64) -> bool {
    if !is_enabled() {
        return false;
    }

    let interval = LIVE_INTERVAL.load(Ordering::Relaxed);
    if interval > 0 {
        let last = LAST_LIVE_OUTPUT.load(Ordering::Relaxed);
        return total_insns.saturating_sub(last) >= interval;
    }
    false
}

/// Access the profiler for reporting (internal use).
pub(super) fn with_profiler<F, R>(f: F) -> Option<R>
where
    F: FnOnce(&Profiler) -> R,
{
    PROFILER.get().map(|profiler| f(&lock(profiler)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiling::build_simple_opcode_key;

    #[test]
    fn disabled_profiler_discards_samples_and_resets_memory_counters() {
        assert!(!is_enabled());
        let before = total_instructions();

        memory::record_read(8);
        memory::record_write(4);
        end_instruction(build_simple_opcode_key(0x90), Instant::now());

        let stats = memory::take_stats();
        assert_eq!(stats.reads, 0);
        assert_eq!(stats.writes, 0);
        assert_eq!(total_instructions(), before);
        PROFILE_SHARD.with(|shard| assert!(shard.borrow().entries.is_empty()));
    }
}
