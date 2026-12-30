//! Cross-PE `TLBI` and `IC` broadcasts within an SMP cluster.
//!
//! `aarch64::jit::peers` describes how a `DSB` completes them.

use super::AArch64Cpu;
use rax_core::sync::kick::VcpuKick;
use rax_model_arm::common::cpu::ArmError;

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use crate::aarch64::jit::peers::ClusterCaches;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use crate::aarch64::system::TlbInvalidation;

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
    /// Who uses cached translations and compiled code.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(in crate::aarch64) caches: ClusterCaches,
}

impl Aarch64ClusterCoherency {
    pub fn new(cpu_count: u8) -> Self {
        Self {
            tlbi_epoch: std::sync::atomic::AtomicU64::new(0),
            ic_epoch: std::sync::atomic::AtomicU64::new(0),
            ic_state: std::sync::Mutex::new((0, u64::MAX)),
            cpu_count,
            kicks: (0..cpu_count).map(|_| std::sync::OnceLock::new()).collect(),
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "aarch64", target_arch = "x86_64")
            ))]
            caches: ClusterCaches::default(),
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

    /// Have the other PEs apply the change of an epoch before they use their
    /// caches again, and leave native code for `reason`.
    /// `origin` is the kick of the PE that has made the change.
    fn notify_peers(&self, origin: &std::sync::Arc<VcpuKick>, reason: u32) {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        self.caches.start_broadcast();
        for kick in self.kicks.iter().filter_map(std::sync::OnceLock::get) {
            if !std::sync::Arc::ptr_eq(kick, origin) {
                kick.raise(reason);
            }
        }
    }

    /// Broadcast a `TLBI`. Returns its epoch.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(in crate::aarch64) fn broadcast_tlbi(
        &self,
        origin: &std::sync::Arc<VcpuKick>,
        operation: TlbInvalidation,
    ) -> u64 {
        let epoch = self.caches.log_tlbi(operation, &self.tlbi_epoch);
        self.notify_peers(origin, rax_core::sync::kick_bits::TLB);
        epoch
    }

    /// Broadcast an instruction-cache invalidation (`IC IALLU*` when `page` is
    /// `None`, or `IC IVAU` for the 4 KiB page at a physical address). Returns
    /// its epoch.
    pub(crate) fn broadcast_ic(&self, origin: &std::sync::Arc<VcpuKick>, page: Option<u64>) -> u64 {
        let encoded = page.map_or(u64::MAX, |pa| pa & !0xFFF);
        let epoch = {
            let mut guard = self.ic_state.lock().unwrap_or_else(|e| e.into_inner());
            let next_epoch = guard.0.wrapping_add(1);
            *guard = (next_epoch, encoded);
            self.ic_epoch
                .store(next_epoch, std::sync::atomic::Ordering::Release);
            next_epoch
        };
        self.notify_peers(origin, rax_core::sync::kick_bits::SMC);
        epoch
    }
}

impl AArch64Cpu {
    /// Bind shared SMP cluster coherency state for cross-PE TLBI/IC broadcasts.
    pub fn bind_cluster_coherency(&mut self, coherency: std::sync::Arc<Aarch64ClusterCoherency>) {
        self.seen_tlbi_epoch = coherency.tlbi_epoch();
        self.seen_ic_epoch = coherency.ic_epoch();
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        {
            self.jit.cache_use = coherency.caches.join();
        }
        self.cluster_coherency = Some(coherency);
        // Compiled code depends on whether there are peers.
        self.clear_jit_cache();
        self.invalidate_cached_translations();
    }

    /// Become PE `index` of the cluster of `coherency`, whose other PEs can then
    /// make this one leave native code.
    pub fn join_cluster(
        &mut self,
        coherency: std::sync::Arc<Aarch64ClusterCoherency>,
        index: usize,
    ) {
        coherency.register_kick(index, self.kick.clone());
        self.bind_cluster_coherency(coherency);
    }

    #[inline]
    pub(crate) fn is_smp(&self) -> bool {
        self.cluster_coherency.as_ref().is_some_and(|c| c.is_smp())
    }

    /// Tell the other PEs to apply a `TLBI`, which the next `DSB` completes. This
    /// PE has applied it.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(in crate::aarch64) fn broadcast_tlbi(&mut self, operation: TlbInvalidation) {
        if let Some(coherency) = self.cluster_coherency.as_ref().filter(|c| c.is_smp()) {
            let epoch = coherency.broadcast_tlbi(&self.kick, operation);
            note_own_epoch(&mut self.seen_tlbi_epoch, epoch);
            self.note_broadcast();
        }
    }

    /// Tell the other PEs to apply an `IC` operation for the physical `page` or,
    /// without one, for all code. The next `DSB` completes it. This PE has
    /// applied it.
    pub(in crate::aarch64) fn broadcast_ic(&mut self, page: Option<u64>) {
        if let Some(coherency) = self.cluster_coherency.as_ref().filter(|c| c.is_smp()) {
            let epoch = coherency.broadcast_ic(&self.kick, page);
            note_own_epoch(&mut self.seen_ic_epoch, epoch);
            self.note_broadcast();
        }
    }

    /// Read `bytes` bytes at `address` and arm the exclusive monitor of the memory
    /// system. All later stores to them reach it.
    pub(in crate::aarch64) fn read_exclusive(
        &mut self,
        address: u64,
        bytes: usize,
    ) -> Result<Vec<u8>, ArmError> {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        let data = self.jit_read_exclusive(address, bytes)?;
        // Without native code, all stores reach the monitors.
        #[cfg(not(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        )))]
        let data = {
            let pa = self.translate_address(address, false, false)?;
            self.memory.read_exclusive(pa, bytes)?
        };
        self.log_bytes(false, address, &data);
        Ok(data)
    }

    /// Complete the `TLBI` and `IC` operations of this CPU, as a `DSB` does.
    #[inline]
    pub(in crate::aarch64) fn complete_maintenance(&mut self) {
        // Without native code, a CPU caches neither translations nor code.
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        self.complete_broadcasts();
    }

    fn note_broadcast(&mut self) {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        {
            self.jit.broadcasts_pending = true;
        }
    }
}

/// Count the broadcast `epoch` of this PE as seen, unless there are others of its
/// peers before it that this PE has yet to apply.
fn note_own_epoch(seen: &mut u64, epoch: u64) {
    if seen.wrapping_add(1) == epoch {
        *seen = epoch;
    }
}
