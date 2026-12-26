//! Writers that report none of their stores.
//!
//! Compiled guest code can store through host pointers without a check per
//! store, as long as nobody has to hear about the stores. The writer announces
//! itself before it looks for observers, and an observer publishes itself
//! before it looks for such writers and waits for them. One of the two always
//! sees the other, so no store after a registration goes unnoticed.
//!
//! Observers wait before they take the allocation locks. A direct writer can
//! therefore still use the tracked operations, which take these locks.

use super::MemoryDomain;
use std::sync::atomic::{AtomicU32, Ordering, fence};

/// Writers that report no stores, and the threads that keep them out.
#[derive(Debug, Default)]
pub(crate) struct DirectWriters {
    writers: AtomicU32,
    exclusions: AtomicU32,
}

impl DirectWriters {
    /// Announce a writer, unless one is excluded or `is_observed` finds an
    /// observer.
    pub(crate) fn enter(&self, is_observed: impl FnOnce() -> bool) -> bool {
        self.writers.fetch_add(1, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        if self.exclusions.load(Ordering::SeqCst) != 0 || is_observed() {
            self.leave();
            return false;
        }
        true
    }

    pub(crate) fn leave(&self) {
        self.writers.fetch_sub(1, Ordering::Release);
    }

    /// Refuse new writers until [`Self::admit`].
    pub(super) fn exclude(&self) {
        self.exclusions.fetch_add(1, Ordering::SeqCst);
    }

    pub(super) fn admit(&self) {
        self.exclusions.fetch_sub(1, Ordering::Release);
    }

    /// Wait until every writer has left. The caller has published what keeps
    /// others out, and holds no lock that a writer can wait for.
    pub(crate) fn drain(&self) {
        fence(Ordering::SeqCst);
        while self.writers.load(Ordering::Acquire) != 0 {
            std::thread::yield_now();
        }
    }
}

/// Permission to store to a memory without reporting it.
///
/// While it exists, threads that register a monitor or a write watch, or that
/// freeze the memory, wait. The owner therefore drops it soon, and before it
/// runs code that can do one of these.
#[derive(Debug)]
pub struct DirectWrites<'a> {
    domain: &'a MemoryDomain,
}

impl Drop for DirectWrites<'_> {
    fn drop(&mut self) {
        for allocation in &self.domain.allocations {
            allocation.trackers.direct_writers.leave();
        }
    }
}

impl MemoryDomain {
    /// Start storing through host pointers without notifications. Returns
    /// `None` while a monitor, a write watch or a checkpoint has to observe
    /// stores.
    pub fn begin_direct_writes(&self) -> Option<DirectWrites<'_>> {
        for (index, allocation) in self.allocations.iter().enumerate() {
            let trackers = &allocation.trackers;
            let entered = trackers.direct_writers.enter(|| {
                super::write_watches_active()
                    || trackers.has_registered_monitors.load(Ordering::SeqCst)
            });
            if !entered {
                for entered in &self.allocations[..index] {
                    entered.trackers.direct_writers.leave();
                }
                return None;
            }
        }
        Some(DirectWrites { domain: self })
    }

    /// Wait for the writers that did not see a new observer.
    pub(super) fn drain_direct_writes(&self) {
        for allocation in &self.allocations {
            allocation.trackers.direct_writers.drain();
        }
    }

    /// Keep direct writers out until [`Self::admit_direct_writes`].
    pub(super) fn exclude_direct_writes(&self) {
        for allocation in &self.allocations {
            allocation.trackers.direct_writers.exclude();
        }
        self.drain_direct_writes();
    }

    pub(super) fn admit_direct_writes(&self) {
        for allocation in &self.allocations {
            allocation.trackers.direct_writers.admit();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;
    use vm_memory::{GuestAddress, GuestMemoryMmap};

    fn memory() -> GuestMemoryMmap {
        let ranges = [(GuestAddress(0), 0x1000), (GuestAddress(0x10000), 0x1000)];
        GuestMemoryMmap::from_ranges(&ranges).unwrap()
    }

    /// Whether `observe` waits for a direct writer of `domain`, which goes on
    /// using tracked stores in the meantime.
    fn waits(
        memory: &GuestMemoryMmap,
        domain: &Arc<MemoryDomain>,
        observe: impl FnOnce() + Send,
    ) -> bool {
        // A write watch of another test keeps direct writers out.
        let writes = loop {
            match domain.begin_direct_writes() {
                Some(writes) => break writes,
                None => std::thread::yield_now(),
            }
        };
        let observed = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                observe();
                observed.store(true, Ordering::SeqCst);
            });
            std::thread::sleep(Duration::from_millis(20));
            domain.write(memory, 0x10, &[1]).unwrap();
            let waited = !observed.load(Ordering::SeqCst);
            drop(writes);
            waited
        })
    }

    #[test]
    fn observers_wait_for_direct_writers_and_then_keep_them_out() {
        let memory = memory();
        let domain = MemoryDomain::for_memory(&memory);
        assert!(waits(&memory, &domain, || drop(domain.freeze())));

        let frozen = domain.freeze();
        assert!(domain.begin_direct_writes().is_none());
        drop(frozen);

        let mut watch = None;
        assert!(waits(&memory, &domain, || {
            watch = Some(domain.watch_writes(0x100, 8).unwrap());
        }));
        assert!(domain.begin_direct_writes().is_none());
        drop(watch);

        assert!(waits(&memory, &domain, || drop(domain.register())));
        assert!(domain.begin_direct_writes().is_none());
        // A refused writer leaves nothing behind that others wait for.
        drop(domain.register());
        drop(domain.freeze());
    }
}
