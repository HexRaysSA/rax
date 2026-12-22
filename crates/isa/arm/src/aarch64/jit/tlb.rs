//! Direct-mapped 1024-entry read/write fast TLB for AArch64 JIT memory ops.
//!
//! Each entry maps a verified 4 KiB plain-RAM guest virtual page (`vpage_tag =
//! va & !0xFFF`) to a contiguous host RAM page via `host_addend = host_base -
//! vpage_tag`, so a hit computes `host_addr = va.wrapping_add(host_addend)`.
//!
//! Soundness invariants:
//! - Entries are only populated when `AArch64Cpu` has no active watchpoints,
//!   little-endian data access (`!is_big_endian()`), no alignment checking
//!   (`SCTLR.A == 0`), no MTE tag checking, and no TBI tag stripping mismatch
//!   (TBI-enabled ranges only cache untagged `top_byte == 0` pages where VA
//!   bits `[63:56] == 0` match `vpage_tag` directly).
//! - Pages with a Device memory type are never populated, even when RAM backs
//!   them: a misaligned access to them faults, which the inline path does not
//!   check.
//! - Write-TLB entries are never populated for pages present in
//!   `jit.code_pages`; `jit_register_code_page` adds a page and immediately
//!   evicts its write-TLB slot so self-modifying writes always hit the slow
//!   helper and journal SMC invalidation.
//! - The entire fast TLB is flushed on any MMU config change (`TTBR*`, `TCR`,
//!   `SCTLR`, `MAIR`), `TLBI`, EL switch, exception entry/return, or
//!   `clear_jit_cache`.

use super::*;
use crate::aarch64::memory::mmu::MemoryType;
use rax_model_arm::aarch64::control::sctlr;
use rax_smir::abi::aarch64::{A64_FAST_TLB_MASK, A64_FAST_TLB_SIZE, A64FastTlbEntry};

/// Direct-mapped read and write fast TLBs owned by [`Aarch64JitState`].
pub(crate) struct A64FastTlb {
    read: Box<[A64FastTlbEntry; A64_FAST_TLB_SIZE]>,
    write: Box<[A64FastTlbEntry; A64_FAST_TLB_SIZE]>,
}

impl Default for A64FastTlb {
    fn default() -> Self {
        Self {
            read: vec![A64FastTlbEntry::INVALID; A64_FAST_TLB_SIZE]
                .into_boxed_slice()
                .try_into()
                .expect("fast TLB size matches constant"),
            write: vec![A64FastTlbEntry::INVALID; A64_FAST_TLB_SIZE]
                .into_boxed_slice()
                .try_into()
                .expect("fast TLB size matches constant"),
        }
    }
}

impl A64FastTlb {
    #[inline]
    pub(crate) fn read_ptr(&self) -> u64 {
        self.read.as_ptr() as u64
    }

    #[inline]
    pub(crate) fn write_ptr(&self) -> u64 {
        self.write.as_ptr() as u64
    }

    #[inline]
    pub(crate) fn invalidate_all(&mut self) {
        self.read.fill(A64FastTlbEntry::INVALID);
        self.write.fill(A64FastTlbEntry::INVALID);
    }

    #[inline]
    pub(crate) fn invalidate_write_page(&mut self, va: u64) {
        let idx = ((va >> 12) & A64_FAST_TLB_MASK) as usize;
        if self.write[idx].vpage_tag == (va & !0xFFF) {
            self.write[idx] = A64FastTlbEntry::INVALID;
        }
    }

    #[inline]
    pub(crate) fn insert_read(&mut self, va_page: u64, host_page: *mut u8) {
        debug_assert_eq!(va_page & 0xFFF, 0);
        let idx = ((va_page >> 12) & A64_FAST_TLB_MASK) as usize;
        self.read[idx] = A64FastTlbEntry {
            vpage_tag: va_page,
            host_addend: (host_page as u64).wrapping_sub(va_page),
        };
    }

    #[inline]
    pub(crate) fn insert_write(&mut self, va_page: u64, host_page: *mut u8) {
        debug_assert_eq!(va_page & 0xFFF, 0);
        let idx = ((va_page >> 12) & A64_FAST_TLB_MASK) as usize;
        self.write[idx] = A64FastTlbEntry {
            vpage_tag: va_page,
            host_addend: (host_page as u64).wrapping_sub(va_page),
        };
    }

    #[cfg(test)]
    pub(crate) fn lookup_read(&self, va: u64) -> Option<u64> {
        let page = va & !0xFFF;
        let idx = ((va >> 12) & A64_FAST_TLB_MASK) as usize;
        let entry = self.read[idx];
        (entry.vpage_tag == page).then(|| va.wrapping_add(entry.host_addend))
    }

    #[cfg(test)]
    pub(crate) fn lookup_write(&self, va: u64) -> Option<u64> {
        let page = va & !0xFFF;
        let idx = ((va >> 12) & A64_FAST_TLB_MASK) as usize;
        let entry = self.write[idx];
        (entry.vpage_tag == page).then(|| va.wrapping_add(entry.host_addend))
    }
}

impl AArch64Cpu {
    /// Whether the inline fast TLB can be armed for the current CPU state.
    pub(crate) fn jit_fast_tlb_allowed(&self) -> bool {
        (self.execution.mem || self.jit.multi_block_active)
            && self.watchpoints.is_empty()
            && !self.is_big_endian_data()
            && !self.alignment_check_enabled()
            && !self.sp_alignment_enabled()
            && !self.memory.requires_alignment()
            && !self.memory.is_big_endian()
    }

    /// True if data accesses are big-endian at the current exception level.
    fn is_big_endian_data(&self) -> bool {
        const SCTLR_E0E: u64 = 1 << 24;
        const SCTLR_EE: u64 = 1 << 25;
        let controls = self.pauth_controls();
        let sctlr_val = controls.sctlr[controls.regime_el()];
        if self.current_el == 0 {
            sctlr_val & SCTLR_E0E != 0
        } else {
            sctlr_val & SCTLR_EE != 0
        }
    }

    /// True if strict alignment checking (`SCTLR_ELx.A`) is enabled.
    fn alignment_check_enabled(&self) -> bool {
        let controls = self.pauth_controls();
        controls.sctlr[controls.regime_el()] & sctlr::A != 0
    }

    /// Invalidate all inline fast-TLB entries. Must be called whenever MMU
    /// translations, permissions, EL, or endian/alignment controls change.
    #[inline]
    pub fn invalidate_jit_fast_tlb(&mut self) {
        self.jit.fast_tlb.invalidate_all();
        self.jit.mmu_gen = self.jit.mmu_gen.wrapping_add(1).max(1);
    }

    /// Flush only the inline fast-TLB entries (used on user-mode syscall/thread
    /// entry so data `mmap`/`munmap`/`mprotect`/COW changes never hit stale
    /// fast-TLB entries while keeping compiled code cache valid).
    pub(crate) fn flush_jit_fast_tlb(&mut self) {
        self.jit.fast_tlb.invalidate_all();
    }

    /// Track `va_page` as a page with compiled code, so that a store to it
    /// invalidates that code. The page may hold data that native code has
    /// already written, so its write-TLB entry must go at the same time.
    pub(super) fn jit_register_code_page(&mut self, va_page: u64) {
        self.jit.code_pages.insert(va_page);
        self.jit.fast_tlb.invalidate_write_page(va_page);
    }

    /// Physical address of `va_page` for a data access, or `None` if the
    /// translation faults or gives the page a Device memory type.
    pub(super) fn jit_translate_normal_page(&self, va_page: u64, write: bool) -> Option<u64> {
        let privileged = self.current_el > 0;
        let (mapping, _) = self
            .translate_address_span(va_page, write, false, privileged)
            .ok()?;
        let device = matches!(mapping.attributes.mem_type, MemoryType::Device(_));
        (!device).then_some(mapping.pa)
    }

    /// Populate one 4 KiB page into the fast read or write TLB after a verified
    /// slow-path helper access succeeded at `va`.
    pub(crate) fn populate_jit_fast_tlb(&mut self, va: u64, write: bool) {
        if !self.jit_fast_tlb_allowed() {
            return;
        }
        // Reject tagged addresses whose top byte is ignored by TBI: the inline
        // fast-TLB matches raw VAs directly without stripping bits [63:56] or
        // recording `tbi_tag` for fault reporting.
        if self.effective_data_address(va, self.current_el) != va {
            return;
        }
        let va_page = va & !0xFFF;
        if write && self.jit.code_pages.contains(&va_page) {
            return;
        }
        // Only cache a page when translating its page base succeeds cleanly to
        // Normal memory and the underlying ArmMemory confirms a contiguous
        // 4 KiB plain-RAM host pointer for that page.
        let Some(pa_page) = self.jit_translate_normal_page(va_page, write) else {
            return;
        };
        if pa_page & 0xFFF != 0 {
            return;
        }
        if write && self.jit.code_pages.contains(&pa_page) {
            return;
        }
        let Some(host_ptr) = self.memory.jit_ram_page_host_ptr(pa_page, write) else {
            return;
        };
        if write {
            self.jit.fast_tlb.insert_write(va_page, host_ptr);
        } else {
            self.jit.fast_tlb.insert_read(va_page, host_ptr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aarch64::cpu::AArch64Config;
    use rax_model_arm::common::cpu::ArmCpu;
    use rax_model_arm::common::memory::FlatMemory;

    #[test]
    fn fast_tlb_populates_plain_ram_and_blocks_code_page_writes() {
        let mut cpu = AArch64Cpu::new(
            AArch64Config::default(),
            Box::new(FlatMemory::new(0, 0x10000)),
        );
        cpu.set_jit_mem(true);
        cpu.write_memory(0x2000, &0x1122_3344_5566_7788u64.to_le_bytes())
            .unwrap();

        cpu.populate_jit_fast_tlb(0x2008, false);
        let host_ptr = cpu
            .jit
            .fast_tlb
            .lookup_read(0x2000)
            .expect("read fast TLB should populate plain RAM");
        let val = unsafe { core::ptr::read_unaligned(host_ptr as *const u64) };
        assert_eq!(val, 0x1122_3344_5566_7788);

        cpu.populate_jit_fast_tlb(0x2008, true);
        assert!(cpu.jit.fast_tlb.lookup_write(0x2000).is_some());

        // Marking 0x2000 as a compiled code page must evict and block write TLB.
        cpu.jit_register_code_page(0x2000);
        assert!(cpu.jit.fast_tlb.lookup_write(0x2000).is_none());
        cpu.populate_jit_fast_tlb(0x2008, true);
        assert!(cpu.jit.fast_tlb.lookup_write(0x2000).is_none());

        // Invalidate-all clears read entries too.
        cpu.invalidate_jit_fast_tlb();
        assert!(cpu.jit.fast_tlb.lookup_read(0x2000).is_none());
    }

    #[test]
    fn fast_tlb_rejects_tbi0_tagged_addresses() {
        let mut cpu = AArch64Cpu::new(
            AArch64Config::default(),
            Box::new(FlatMemory::new(0, 0x10000)),
        );
        cpu.enter_el0();
        cpu.set_el0_top_byte_ignore(true, false);
        cpu.set_jit_mem(true);

        let tagged = 0xAB00_0000_0000_2008u64;
        cpu.populate_jit_fast_tlb(tagged, false);
        cpu.populate_jit_fast_tlb(tagged, true);
        assert!(cpu.jit.fast_tlb.lookup_read(tagged).is_none());
        assert!(cpu.jit.fast_tlb.lookup_write(tagged).is_none());

        // Untagged EL0 VA still populates cleanly.
        cpu.populate_jit_fast_tlb(0x2008, false);
        assert!(cpu.jit.fast_tlb.lookup_read(0x2000).is_some());
    }
}
