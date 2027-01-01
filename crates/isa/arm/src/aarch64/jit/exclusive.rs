//! The exclusive monitor of native code.
//!
//! Without other CPUs on the same memory, a load-exclusive in native code only
//! records its address and value, and the store-exclusive compares them, see
//! [`A64ExclusiveMonitor`]. A pair of words has the record of a doubleword. The
//! interpreter and the callbacks use the monitor of the memory system. At most
//! one of the two is armed: arming one of them clears the other, and the
//! interpreter passes an armed record on to the memory system before it executes
//! a store-exclusive.
//!
//! With other CPUs, only a load immediately before the store-exclusive makes the comparison
//! exact. Where native code of an x86-64 host accesses memory in between, it uses the
//! version of an open granule instead, see
//! [`Monitor::open_granule`](rax_memory::reservations::Monitor::open_granule). The memory
//! system makes the first exclusive accesses to a granule. If the store-exclusive succeeds
//! there, the granule is opened. When native code leaves with an armed monitor or calls the
//! CPU, it passes the monitor on to the memory system.
//!
//! With other CPUs, native code of an AArch64 host uses the exclusive monitor of
//! the host. It is lost whenever the runtime executes, and the store-exclusive
//! then fails. A guest that repeats the sequence would never succeed if that
//! happened each time, so after a number of failures the monitor of the memory
//! system takes over until a store-exclusive has succeeded.
//!
//! A checkpoint does not contain the record. The store-exclusive of a restored
//! CPU then fails, as it may for any reason.

use std::sync::atomic::Ordering;

use super::*;
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::abi::aarch64::exclusive_monitor::{A64ExclusiveMonitor, A64FrameMonitor};
use rax_smir::abi::aarch64::open_pages::A64OpenPage;

/// The state in which native code leaves exclusive accesses to the CPU.
pub(super) const MONITOR_IN_MEMORY: A64ExclusiveMonitor = A64ExclusiveMonitor {
    size: 0,
    address: 0,
    value: [0; 2],
    in_memory: 1,
    failures: 0,
};

impl Aarch64JitState {
    /// The monitor of the memory system may be armed. That of native code is
    /// not.
    pub(in crate::aarch64) fn note_memory_monitor(&mut self) {
        self.monitor = A64ExclusiveMonitor {
            failures: self.monitor.failures,
            ..MONITOR_IN_MEMORY
        };
    }

    /// Neither monitor is armed.
    pub(in crate::aarch64) fn note_clear_monitor(&mut self) {
        self.set_clear_monitor(self.monitor.failures);
    }

    /// Neither monitor is armed, after a store-exclusive that the memory system
    /// has decided.
    pub(in crate::aarch64) fn note_store_exclusive(&mut self, succeeded: bool) {
        self.set_clear_monitor(if succeeded { 0 } else { self.monitor.failures });
    }

    /// The next load-exclusive arms the monitor of the memory system if there
    /// were too many `failures` of the one of the host.
    fn set_clear_monitor(&mut self, failures: u64) {
        self.monitor = A64ExclusiveMonitor {
            in_memory: u64::from(failures >= A64ExclusiveMonitor::FAILURE_LIMIT),
            failures,
            ..Default::default()
        };
    }

    /// The recorded address may belong to other memory now. A store-exclusive
    /// may fail for any reason.
    pub(super) fn forget_monitored_address(&mut self) {
        self.monitor.size = 0;
    }

    /// The runtime executes, which can clear the exclusive monitor of the host or
    /// arm it for another address.
    #[inline]
    pub(super) fn lose_host_monitor(&mut self) {
        if self.uses_host_monitor && self.monitor.size != 0 {
            self.monitor.size = A64ExclusiveMonitor::LOST;
        }
    }

    /// Count something that native code cannot do with the monitor of the host,
    /// and that would be too much if it happened `limit` times in a row.
    fn note_monitor_failure(&mut self, limit: u64) {
        let monitor = &mut self.monitor;
        monitor.failures += A64ExclusiveMonitor::FAILURE_LIMIT / limit;
        if monitor.failures >= A64ExclusiveMonitor::FAILURE_LIMIT {
            monitor.in_memory = 1;
        }
    }
}

/// The size and the value that the load-exclusive `word` has just loaded into the
/// registers `x`, if native code has an inline form of it and the registers hold
/// everything it loaded.
fn exclusive_load(word: u32, x: &[u64]) -> Option<(u64, [u64; 2])> {
    let register = |shift: u32| x.get((word >> shift & 31) as usize).copied();
    let (rt, rt2) = (register(0)?, register(10));
    // LDXR and LDAXR, then LDXP and LDAXP of doublewords and of words.
    if word & 0x3fe0_7c00 == 0x0840_7c00 {
        Some((1 << (word >> 30), [rt, 0]))
    } else if word & 0xffe0_0000 == 0xc860_0000 {
        Some((16, [rt, rt2?]))
    } else if word & 0xffe0_0000 == 0x8860_0000 {
        Some((8, [rt | rt2? << 32, 0]))
    } else {
        None
    }
}

impl AArch64Cpu {
    /// Whether compiled code has to expect stores of other CPUs or threads.
    pub(super) fn jit_has_peers(&self) -> bool {
        // The monitor of an AArch64 host suits both cases, and a process keeps its
        // code when it starts a second thread. An x86-64 host has no such monitor, and
        // in the second case, its code passes the one in its frame on to the memory
        // system before other accesses.
        let has_other_writers = if cfg!(target_arch = "aarch64") {
            self.memory.has_unknown_writers()
        } else {
            self.memory.has_concurrent_writers()
        };
        self.is_smp() || has_other_writers
    }

    /// Give native code its own monitor. The code for x86-64 hosts has one in its
    /// frame.
    pub(super) fn jit_provide_monitor(&mut self, registers: &mut Aarch64GuestRegs) {
        let is_native = cfg!(target_arch = "aarch64");
        self.jit.uses_host_monitor = is_native && self.jit_has_peers();
        registers.exclusive_monitor_ptr = if is_native {
            &raw mut self.jit.monitor as u64
        } else {
            0
        };
    }

    /// Prepare for native code to repeat a load-exclusive from the `bytes` bytes
    /// at `address` with the monitor of the host. Returns whether it can, which
    /// needs a translation for stores to the page.
    pub(super) fn jit_prepare_host_monitor(
        &mut self,
        registers: &Aarch64GuestRegs,
        address: u64,
        bytes: u64,
    ) -> bool {
        /// Repetitions before a store-exclusive has to succeed.
        const MOST_REPETITIONS: u64 = 16;

        let has_failed = self.jit.monitor.failures >= A64ExclusiveMonitor::FAILURE_LIMIT;
        if !self.jit.uses_host_monitor
            || registers.exclusive_monitor_ptr == 0
            || has_failed
            || address % bytes != 0
        {
            return false;
        }
        if self.jit.monitor.in_memory != 0 {
            // The new load takes the place of the one that armed this monitor.
            self.memory.clear_exclusive();
            self.jit.note_clear_monitor();
        }
        self.jit.note_monitor_failure(MOST_REPETITIONS);
        let el = self.current_el;
        let bytes = bytes as usize;
        self.jit_cache_page(address, true, false);
        if !self.jit.fast_tlb.has_native_store(el, address, bytes) {
            self.jit_readmit_stores(address);
            self.jit_cache_page(address, true, false);
        }
        self.jit.fast_tlb.has_native_store(el, address, bytes)
    }

    /// Whether `WFE` completes at once because native code has executed a
    /// load-exclusive: no event tells the CPU that another one has stored there.
    /// After a number of these, the monitor of the memory system wakes the CPU.
    pub(in crate::aarch64) fn jit_skips_event_wait(&mut self) -> bool {
        const MOST_SKIPS: u64 = 32;

        let skips = self.jit.uses_host_monitor && self.jit.monitor.size != 0;
        if skips {
            self.jit.note_monitor_failure(MOST_SKIPS);
            if self.jit.monitor.in_memory != 0 {
                self.jit.monitor.size = 0;
            }
        }
        skips
    }

    /// Arm the monitor of native code in place of the one in the memory system,
    /// after the CPU executed the instruction at `pc`, an access to `address`,
    /// for native code.
    pub(super) fn jit_take_over_monitor(
        &mut self,
        registers: &Aarch64GuestRegs,
        pc: u64,
        address: u64,
    ) {
        if registers.exclusive_monitor_ptr == 0
            || self.jit.uses_host_monitor
            || self.jit.monitor.in_memory == 0
        {
            return;
        }
        let word = self.jit_peek_word(pc);
        let Some((size, value)) = word.and_then(|word| exclusive_load(word, &self.x)) else {
            return;
        };
        self.memory.clear_exclusive();
        self.jit.monitor = A64ExclusiveMonitor {
            size,
            address,
            value,
            ..Default::default()
        };
    }

    /// Pass the monitor of native code on to the memory system before the CPU
    /// stores exclusively to `bytes` bytes at `address`, which is `pa` in
    /// physical memory. The memory system then decides whether the store
    /// succeeds.
    pub(in crate::aarch64) fn jit_hand_off_monitor(&mut self, address: u64, pa: u64, bytes: usize) {
        /// Losses after which a store-exclusive has to succeed.
        const MOST_LOSSES: u64 = 2;

        let monitor = self.jit.monitor;
        if monitor.size == 0 {
            return;
        }
        if self.jit.uses_host_monitor {
            // Nothing knows about the stores since the load.
            self.jit.note_monitor_failure(MOST_LOSSES);
        }
        self.jit.note_clear_monitor();
        if self.jit.uses_host_monitor {
            return;
        }
        // Two addresses with different tags or mappings may name one location.
        let is_monitored = monitor.size == bytes as u64
            && (monitor.address == address
                || self.translate_address(monitor.address, false, false).ok() == Some(pa));
        if is_monitored {
            self.arm_memory_monitor(&monitor, pa);
        }
    }

    /// Pass the monitor of native code on to the memory system, because others
    /// can store there from now on.
    pub(super) fn jit_publish_monitor(&mut self) {
        self.jit.lose_host_monitor();
        let monitor = self.jit.monitor;
        if monitor.size == 0 || self.jit.uses_host_monitor {
            return;
        }
        self.jit.note_clear_monitor();
        if let Ok(pa) = self.translate_address(monitor.address, false, false) {
            self.arm_memory_monitor(&monitor, pa);
        }
    }

    /// Pass the `monitor` in the frame of native code for an x86-64 host on to the memory
    /// system. Returns false if the location has changed since the load-exclusive, or if
    /// that cannot be found out. No monitor may stay armed then.
    ///
    /// The load has compared the tags of its address and has taken its exceptions.
    pub(super) fn jit_pass_on_monitor(&mut self, monitor: &A64FrameMonitor) -> bool {
        self.jit_count(|stats| stats.exclusives += 1);
        // The exception that native code leaves for may still have to be reported.
        let tag = self.tbi_tag.load(Ordering::Relaxed);
        let fault_level = self.last_fault_level.load(Ordering::Relaxed);
        let translation = self.translate_address(monitor.address, false, false);
        self.tbi_tag.store(tag, Ordering::Relaxed);
        self.last_fault_level.store(fault_level, Ordering::Relaxed);
        let Ok(pa) = translation else {
            return false;
        };
        let is_current = if monitor.host != 0 {
            let size = monitor.size as u8;
            self.memory.adopt_open_granule(pa, size, monitor.version)
        } else {
            // Loads of the CPU from other pages wait for its peers, after which the region
            // with this monitor may be stale.
            let loaded = self.read_observed_exclusive(pa, monitor.size as usize);
            self.jit_drop_revoked_stores();
            let recorded = monitor.value.map(u64::to_le_bytes);
            matches!(loaded, Ok(Some(loaded)) if recorded.as_flattened().starts_with(&loaded))
        };
        if is_current {
            let address = self.effective_data_address(monitor.address, self.current_el);
            self.jit.fast_tlb.invalidate_write_page(address);
            self.jit.note_memory_monitor();
            self.jit.verify_earlier_reservation = false;
        }
        is_current
    }

    /// Open the granule at `address`, to which native code for an x86-64 host has just
    /// stored exclusively, for its next exclusive accesses. The location is `pa` in physical
    /// memory. Returns whether they find it.
    pub(super) fn jit_open_granule(&mut self, address: u64, pa: u64) -> bool {
        let page = address & !0xfff;
        if self.jit.verify_mem_undo.is_some()
            || !self.may_use_caches()
            || !self.jit_fast_tlb_allowed()
            || self.memory.has_allocation_tags()
            || self.effective_data_address(address, self.current_el) != address
            || self.jit_translate_normal_page(page, true) != Some(pa & !0xfff)
            || self.jit_has_code_of(pa & !0xfff)
        {
            return false;
        }
        let Some(opened) = self.open_observed_granule(pa) else {
            return false;
        };
        self.jit_drop_revoked_stores();
        // Native code finds the version at the offset of the guest address.
        if (opened.host as u64 ^ address) & 0xfff != 0 {
            return false;
        }
        let page = A64OpenPage {
            page,
            host_addend: (opened.host as u64).wrapping_sub(address),
            granules: opened.table as u64,
            reserved: 0,
        };
        self.jit.fast_tlb.insert_open_page(self.current_el, page);
        true
    }

    /// Arm the monitor of the memory system for the location of `monitor`, which
    /// is `pa` in physical memory, if it still has the recorded value.
    fn arm_memory_monitor(&mut self, monitor: &A64ExclusiveMonitor, pa: u64) {
        let recorded = monitor.value.map(u64::to_le_bytes).concat();
        self.jit.note_memory_monitor();
        let current = self.memory.read_exclusive(pa, monitor.size as usize);
        if !current.is_ok_and(|current| recorded.starts_with(&current)) {
            self.memory.clear_exclusive();
        }
    }
}
