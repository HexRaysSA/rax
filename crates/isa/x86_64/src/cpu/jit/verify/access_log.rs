//! Bounded memory trace and store undo log kept while a region is verified.

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use std::ops::Range;

use crate::cpu::X86_64Vcpu;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use crate::linear::crossing_next;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use crate::memory::AccessType;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use rax_core::error::Error;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64", not(test)))]
pub(in crate::cpu::jit) const JIT_VERIFY_MEM_LOG_LIMIT: usize = 1_000_000;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64", not(test)))]
pub(in crate::cpu::jit) const JIT_VERIFY_MEM_TRACE_LIMIT: usize = 1_000_000;

/// Tests fill the log. It has room for the stores of most regions, because a run
/// that needs more of it is not compared.
#[cfg(all(feature = "smir-jit", target_arch = "x86_64", test))]
pub(in crate::cpu::jit) const JIT_VERIFY_MEM_LOG_LIMIT: usize = 48;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64", test))]
pub(in crate::cpu::jit) const JIT_VERIFY_MEM_TRACE_LIMIT: usize = 48;

/// The memory that a recorded store has changed. The physical addresses still tell
/// it when the region has changed the translation of the linear ones afterwards.
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct StoredPlace {
    /// Addresses of the first and of the last byte.
    linear: [u64; 2],
    physical: [u64; 2],
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
impl StoredPlace {
    /// The physical address and the bytes of each part of the operand, which has
    /// two if it is in two pages.
    fn parts(&self, size: u8) -> impl Iterator<Item = (u64, Range<usize>)> {
        const PAGE_MASK: u64 = 0xFFF;
        let size = usize::from(size);
        let [first, last] = self.physical;
        let in_last_page = if self.linear[0] & !PAGE_MASK == self.linear[1] & !PAGE_MASK {
            0
        } else {
            (last & PAGE_MASK) as usize + 1
        };
        let start = size - in_last_page;
        [(first, 0..start), (last & !PAGE_MASK, start..size)]
            .into_iter()
            .filter(|(_, part)| !part.is_empty())
    }
}

impl X86_64Vcpu {
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(crate) fn push_jit_mem_trace(&mut self, access: (u8, u64, u8, u64)) {
        let over_limit = match self.jit_mem_trace.as_ref() {
            Some(trace) => trace.len() >= JIT_VERIFY_MEM_TRACE_LIMIT,
            None => false,
        };
        if over_limit {
            self.jit_mem_trace = None;
            return;
        }
        if let Some(trace) = self.jit_mem_trace.as_mut() {
            trace.push(access);
        }
    }

    #[inline(always)]
    pub(crate) fn jit_mem_trace_active(&self) -> bool {
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        {
            self.jit_mem_trace.is_some()
        }
        #[cfg(not(all(feature = "smir-jit", target_arch = "x86_64")))]
        {
            false
        }
    }

    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(crate) fn push_jit_mem_log(&mut self, access: (u64, u8, u64)) {
        let over_limit = match self.jit_mem_log.as_ref() {
            Some(log) => log.len() >= JIT_VERIFY_MEM_LOG_LIMIT,
            None => false,
        };
        if over_limit {
            self.jit_mem_log = None;
            return;
        }
        let Some(index) = self.jit_mem_log.as_ref().map(Vec::len) else {
            return;
        };
        let (address, size, _) = access;
        let Some(place) = self.stored_place(address, size) else {
            // Nothing can undo this store.
            self.jit_mem_log = None;
            return;
        };
        self.jit_mem_log_places.resize(index, None);
        self.jit_mem_log_places.push(Some(place));
        if let Some(log) = self.jit_mem_log.as_mut() {
            log.push(access);
        }
    }

    /// The place of the store of `size` bytes at `address` that has just ended.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    fn stored_place(&mut self, address: u64, size: u8) -> Option<StoredPlace> {
        let last = crossing_next(address, address, u64::from(size) - 1, &self.sregs);
        let mut translate = |address| {
            self.mmu
                .translate(address, AccessType::Read, &self.sregs)
                .ok()
        };
        Some(StoredPlace {
            linear: [address, last],
            physical: [translate(address)?, translate(last)?],
        })
    }

    /// The `size` bytes that are at `place` now.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    pub(super) fn read_stored(&self, place: &StoredPlace, size: u8) -> Option<u64> {
        let mut bytes = [0; 8];
        for (address, part) in place.parts(size) {
            self.mmu.read_phys(address, &mut bytes[part]).ok()?;
        }
        Some(u64::from_le_bytes(bytes))
    }

    /// Give the `size` bytes at `place` the value that they had before or behind a
    /// store.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    pub(super) fn restore_stored(&mut self, place: &StoredPlace, size: u8, value: u64) {
        for address in place.linear {
            if self.mmu.is_code_page(address) {
                self.mmu.journal_code_page(address & !0xFFF);
            }
        }
        let bytes = value.to_le_bytes();
        for (address, part) in place.parts(size) {
            let _ = self.mmu.write_phys(address, &bytes[part]);
        }
    }

    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(crate) fn jit_mem_log_active(&self) -> bool {
        self.jit_mem_log.is_some()
    }

    /// How many of the last stores of a native run belong to the instruction at which
    /// it has stopped. `VMASKMOVPS`, `VMASKMOVPD` and `VPMASKMOV` store one element
    /// after the other, so the elements in front of a fault are in the memory (Intel
    /// SDM 086 Vol. 3A, Section 10.1.1). The interpreter, whose replay has stopped
    /// there as well, executes the complete instruction next.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    pub(super) fn stores_of_unfinished_instruction(
        &mut self,
        native: &[(u8, u64, u8, u64)],
        interpreted: &[(u8, u64, u8, u64)],
    ) -> usize {
        const MOST_ELEMENTS: usize = 8;
        /// Segment overrides and the address size.
        const PREFIXES: [u8; 7] = [0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x67];

        let stores =
            |trace: &[(u8, u64, u8, u64)]| trace.iter().filter(|entry| entry.0 == 1).count();
        let surplus = stores(native).saturating_sub(stores(interpreted));
        if surplus == 0 {
            return 0;
        }
        let Ok((bytes, ..)) = self.fetch() else {
            return 0;
        };
        let opcode = bytes.iter().position(|byte| !PREFIXES.contains(byte));
        match opcode.map(|start| &bytes[start..]) {
            Some([0xC4, map, _, 0x2E | 0x2F | 0x8E, ..]) if map & 0x1F == 2 => {
                surplus.min(MOST_ELEMENTS)
            }
            _ => 0,
        }
    }

    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    pub(in crate::cpu) fn record_jit_step_undo_scalar(
        &mut self,
        addr: u64,
        size: u8,
    ) -> Option<(u64, u8, u64)> {
        if !self.jit_step_undo_log || self.jit_mem_log.is_none() {
            return None;
        }
        let saved_trace = self.jit_mem_trace.take();
        let old = match size {
            1 => self.mmu.read_u8(addr, &self.sregs).map(u64::from),
            2 => self.mmu.read_u16(addr, &self.sregs).map(u64::from),
            4 => self.mmu.read_u32(addr, &self.sregs).map(u64::from),
            8 => self.mmu.read_u64(addr, &self.sregs),
            _ => Err(Error::Emulator(format!("invalid undo size {size}"))),
        };
        self.jit_mem_trace = saved_trace;
        match old {
            Ok(v) => Some((addr, size, v)),
            Err(_) => {
                self.jit_mem_log = None;
                None
            }
        }
    }
}
