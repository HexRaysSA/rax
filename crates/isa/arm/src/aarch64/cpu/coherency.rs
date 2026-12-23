//! Cross-PE `TLBI` and `IC` broadcasts within an SMP cluster.

use super::AArch64Cpu;

/// Lock-free cross-PE broadcast state for AArch64 SMP `TLBI *IS` and `IC *IS`
/// maintenance instructions so peer PEs flush cached JIT fast-TLB entries and
/// self-modified native blocks promptly.
pub struct Aarch64ClusterCoherency {
    tlbi_epoch: std::sync::atomic::AtomicU64,
    ic_epoch: std::sync::atomic::AtomicU64,
    /// Serialized `(epoch, last_page)` pair for `IC` invalidations so concurrent
    /// writers cannot tear `(epoch, page)` observations. Fast-path readers only
    /// check `ic_epoch` lock-free and take this lock only when `ic_epoch` changed.
    /// `last_page == u64::MAX` denotes a full `IC IALLU*` flush.
    ic_state: std::sync::Mutex<(u64, u64)>,
    cpu_count: u8,
    kicks: Vec<std::sync::OnceLock<std::sync::Arc<rax_core::sync::kick::VcpuKick>>>,
}

impl Aarch64ClusterCoherency {
    pub fn new(cpu_count: u8) -> Self {
        Self {
            tlbi_epoch: std::sync::atomic::AtomicU64::new(0),
            ic_epoch: std::sync::atomic::AtomicU64::new(0),
            ic_state: std::sync::Mutex::new((0, u64::MAX)),
            cpu_count,
            kicks: (0..cpu_count).map(|_| std::sync::OnceLock::new()).collect(),
        }
    }

    pub fn register_kick(&self, id: usize, kick: std::sync::Arc<rax_core::sync::kick::VcpuKick>) {
        if let Some(slot) = self.kicks.get(id) {
            let _ = slot.set(kick);
        }
    }

    #[inline]
    pub(crate) fn is_smp(&self) -> bool {
        self.cpu_count > 1
    }

    #[inline]
    pub(crate) fn tlbi_epoch(&self) -> u64 {
        self.tlbi_epoch.load(std::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn ic_epoch(&self) -> u64 {
        self.ic_epoch.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Cold-path read of the paired `(ic_epoch, last_page)` after observing
    /// `ic_epoch() != seen_ic_epoch`.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    #[cold]
    pub(crate) fn ic_epoch_and_page(&self) -> (u64, u64) {
        self.ic_state
            .lock()
            .map(|guard| *guard)
            .unwrap_or_else(|e| *e.into_inner())
    }

    pub(crate) fn broadcast_tlbi(&self, origin: usize) {
        if self.cpu_count <= 1 {
            return;
        }
        self.tlbi_epoch
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        for (id, slot) in self.kicks.iter().enumerate() {
            if id != origin
                && let Some(kick) = slot.get()
            {
                kick.raise(rax_core::sync::kick_bits::TLB);
            }
        }
    }

    /// Broadcast an instruction-cache invalidation (`IC IALLU*` when `page` is
    /// `None`, or `IC IVAU` for the 4 KiB page at a physical address).
    pub(crate) fn broadcast_ic(&self, origin: usize, page: Option<u64>) {
        if self.cpu_count <= 1 {
            return;
        }
        let encoded = page.map_or(u64::MAX, |pa| pa & !0xFFF);
        {
            let mut guard = self.ic_state.lock().unwrap_or_else(|e| e.into_inner());
            let next_epoch = guard.0.wrapping_add(1);
            *guard = (next_epoch, encoded);
            self.ic_epoch
                .store(next_epoch, std::sync::atomic::Ordering::Release);
        }
        for (id, slot) in self.kicks.iter().enumerate() {
            if id != origin
                && let Some(kick) = slot.get()
            {
                kick.raise(rax_core::sync::kick_bits::SMC);
            }
        }
    }
}

impl AArch64Cpu {
    /// Bind shared SMP cluster coherency state for cross-PE TLBI/IC broadcasts.
    pub fn bind_cluster_coherency(&mut self, coherency: std::sync::Arc<Aarch64ClusterCoherency>) {
        self.seen_tlbi_epoch = coherency.tlbi_epoch();
        self.seen_ic_epoch = coherency.ic_epoch();
        self.cluster_coherency = Some(coherency);
        self.invalidate_cached_translations();
    }

    #[inline]
    pub(crate) fn is_smp(&self) -> bool {
        self.cluster_coherency.as_ref().is_some_and(|c| c.is_smp())
    }
}
