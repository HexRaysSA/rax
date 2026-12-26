//! The exclusive monitor of native code.
//!
//! Without other CPUs on the same memory, a load-exclusive in native code only
//! records its address and value, and the store-exclusive compares them, see
//! [`A64ExclusiveMonitor`]. The interpreter and the callbacks use the monitor of
//! the memory system. At most one of the two is armed: arming one of them clears
//! the other, and the interpreter passes an armed record on to the memory system
//! before it executes a store-exclusive.
//!
//! A checkpoint does not contain the record. The store-exclusive of a restored
//! CPU then fails, as it may for any reason.

use super::*;
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::abi::aarch64::exclusive_monitor::A64ExclusiveMonitor;

/// The state in which native code leaves exclusive accesses to the CPU.
pub(super) const MONITOR_IN_MEMORY: A64ExclusiveMonitor = A64ExclusiveMonitor {
    size: 0,
    address: 0,
    value: [0; 2],
    in_memory: 1,
};

impl Aarch64JitState {
    /// The monitor of the memory system may be armed. That of native code is
    /// not.
    pub(in crate::aarch64) fn note_memory_monitor(&mut self) {
        self.monitor = MONITOR_IN_MEMORY;
    }

    /// Neither monitor is armed.
    pub(in crate::aarch64) fn note_clear_monitor(&mut self) {
        self.monitor = Default::default();
    }

    /// The recorded address may belong to other memory now. A store-exclusive
    /// may fail for any reason.
    pub(super) fn forget_monitored_address(&mut self) {
        self.monitor.size = 0;
    }
}

/// The registers that the load-exclusive `word` writes and its size, if native
/// code has an inline form of it and the registers hold everything it loaded.
fn exclusive_load(word: u32) -> Option<(u32, Option<u32>, u64)> {
    let (rt, rt2) = (word & 31, word >> 10 & 31);
    // LDXR and LDAXR, then LDXP and LDAXP of doublewords.
    if word & 0x3fe0_7c00 == 0x0840_7c00 {
        (rt != 31).then_some((rt, None, 1 << (word >> 30)))
    } else if word & 0xffe0_0000 == 0xc860_0000 {
        (rt != 31 && rt2 != 31).then_some((rt, Some(rt2), 16))
    } else {
        None
    }
}

impl AArch64Cpu {
    /// Whether other CPUs or threads store to the memory of this one.
    pub(super) fn jit_has_peers(&self) -> bool {
        self.is_smp() || self.memory.has_unknown_writers()
    }

    /// Give native code its own monitor if it may use one. The code for x86-64
    /// hosts calls the monitor of the memory system.
    pub(super) fn jit_provide_monitor(&mut self, registers: &mut Aarch64GuestRegs) {
        registers.exclusive_monitor_ptr = if cfg!(target_arch = "aarch64") && !self.jit_has_peers()
        {
            &raw mut self.jit.monitor as u64
        } else {
            0
        };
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
        if registers.exclusive_monitor_ptr == 0 || self.jit.monitor.in_memory == 0 {
            return;
        }
        let Some((rt, rt2, size)) = self.jit_peek_word(pc).and_then(exclusive_load) else {
            return;
        };
        self.memory.clear_exclusive();
        self.jit.monitor = A64ExclusiveMonitor {
            size,
            address,
            value: [
                self.x[rt as usize],
                rt2.map_or(0, |rt2| self.x[rt2 as usize]),
            ],
            in_memory: 0,
        };
    }

    /// Pass the monitor of native code on to the memory system before the CPU
    /// stores exclusively to `bytes` bytes at `address`, which is `pa` in
    /// physical memory. The memory system then decides whether the store
    /// succeeds.
    pub(in crate::aarch64) fn jit_hand_off_monitor(&mut self, address: u64, pa: u64, bytes: usize) {
        let monitor = self.jit.monitor;
        if monitor.size == 0 {
            return;
        }
        self.jit.note_clear_monitor();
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
        let monitor = self.jit.monitor;
        if monitor.size == 0 {
            return;
        }
        self.jit.note_clear_monitor();
        if let Ok(pa) = self.translate_address(monitor.address, false, false) {
            self.arm_memory_monitor(&monitor, pa);
        }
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
