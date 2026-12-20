//! Linux and Darwin check the same worker count before attempting a host fork.
//! The counter records active pools. It does not synchronize worker startup
//! with a concurrent fork or account for unrelated host threads.

use std::sync::atomic::{AtomicUsize, Ordering};

static PARALLEL_WORKERS_ACTIVE: AtomicUsize = AtomicUsize::new(0);

/// Returns `true` while any host-parallel user-mode worker pool is running.
#[inline]
pub fn is_parallel_active() -> bool {
    PARALLEL_WORKERS_ACTIVE.load(Ordering::Acquire) > 0
}

/// RAII guard marking a host-parallel user-mode worker pool as active.
pub struct ParallelForkGuard {
    _private: (),
}

impl ParallelForkGuard {
    /// Increment the active parallel-worker count.
    pub fn enter() -> Self {
        PARALLEL_WORKERS_ACTIVE.fetch_add(1, Ordering::AcqRel);
        Self { _private: () }
    }
}

impl Drop for ParallelForkGuard {
    fn drop(&mut self) {
        PARALLEL_WORKERS_ACTIVE.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn overlapping_pools_keep_the_process_active_until_the_last_drop() {
        assert!(!is_parallel_active());
        let pool = ParallelForkGuard::enter();
        let rendezvous = Barrier::new(2);

        let still_active = std::thread::scope(|scope| {
            scope.spawn(|| {
                let _other_pool = ParallelForkGuard::enter();
                rendezvous.wait();
                rendezvous.wait();
            });

            rendezvous.wait();
            drop(pool);
            let active = is_parallel_active();
            rendezvous.wait();
            active
        });

        assert!(still_active);
        assert!(!is_parallel_active());
    }
}
