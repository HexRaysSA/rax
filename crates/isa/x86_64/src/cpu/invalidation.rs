//! Invalidation of decoded instructions and native regions.
//!
//! Guest and remote code writes, translation changes, resets and debugger
//! requests each drop a different part of the derived code state. This module
//! owns the decode cache, the native lookup tables and the stale marks on
//! running regions, so every event has one named operation. It compiles without
//! `smir-jit` because direct execution uses the decode cache alone.

use super::{DECODE_PAGE_BANK_SIZE, X86_64Vcpu};
use rax_core::sync::kick::kick_bits;

impl X86_64Vcpu {
    /// Drain the MMU's self-modifying-code journal (code pages written by ANY
    /// store, including the ~39 handlers that call `mmu.write_u*` directly) and
    /// invalidate the decode + JIT caches for each. Called at every instruction
    /// boundary so a modified instruction is always re-decoded before it next
    /// executes. The `has_smc_dirty` guard keeps the hot path free of work when
    /// no code page has been written.
    #[inline(always)]
    pub(super) fn drain_smc(&mut self) {
        if self.mmu.sync_firmware_epoch() {
            self.clear_decode_cache();
            self.mmu.clear_code_pages();
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                self.clear_jit_lookup_tables();
                if self.jit_active_source_range.is_some() {
                    self.jit_active_region_stale = true;
                }
            }
        }
        if self.mmu.has_smc_dirty() {
            for page_base in self.mmu.take_smc_dirty() {
                self.invalidate_code_page(page_base);
            }
        }
        if self.kick.is_pending() {
            self.drain_remote_changes();
        }
    }

    /// Apply the changes of other processors. A kick does not tell what has
    /// changed. An embedder that reports changes knows it, so its run ends
    /// instead, see [`Self::is_called_by_owner`].
    #[cold]
    fn drain_remote_changes(&mut self) {
        if self.mmu.owner_reports_mappings() {
            return;
        }
        let remote = self.kick.take(kick_bits::SMC | kick_bits::TLB);
        if remote & kick_bits::TLB != 0 {
            self.mmu.flush_tlb();
            let _ = self.mmu.sync_firmware_epoch();
        }
        if remote & kick_bits::SMC != 0 {
            self.clear_decode_cache();
            self.mmu.clear_code_pages();
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                self.clear_jit_lookup_tables();
                if self.jit_active_source_range.is_some() {
                    self.jit_active_region_stale = true;
                }
            }
        }
    }

    /// Whether a run in user mode has to end before the next instruction,
    /// because another thread has kicked the CPU. The embedder has stated that
    /// it reports changes, and accounts for them before it runs the CPU again.
    #[inline(always)]
    pub(super) fn is_called_by_owner(&self) -> bool {
        self.kick.is_pending() && self.mmu.owner_reports_mappings()
    }

    /// Invalidate every cached decode and JIT region overlapping the 4 KiB page
    /// at `page_base`. Each page's decodes reside in one bank.
    /// Runnable JIT regions retain their exact source-page
    /// sets; hotness and ineligible memos retain the conservative entry-page or
    /// preceding-page test implied by the lift window.
    pub(crate) fn invalidate_code_page(&mut self, page_base: u64) {
        let start = Self::decode_cache_index(page_base);
        for entry in &mut self.decode_cache[start..start + DECODE_PAGE_BANK_SIZE] {
            // Use bytes_len (not rip) as the validity sentinel — matching the
            // cache-hit guard — so a legitimately-cached instruction at RIP 0 is
            // still invalidated when its page is written. (#77)
            if entry.bytes_len != 0 && (entry.rip & !0xFFF) == page_base {
                entry.rip = 0; // Invalidate
                entry.bytes_len = 0; // mark empty so a real rip==0 can't false-hit
            }
        }

        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            if self
                .jit_active_source_range
                .is_some_and(|(first, last)| page_base >= first && page_base <= last)
            {
                self.jit_active_region_stale = true;
                #[cfg(target_arch = "aarch64")]
                self.jit_host.invalidate_code();
            }
            for &mut ((first, last), ref mut stale) in &mut self.jit_active_frames {
                if page_base >= first && page_base <= last {
                    *stale = true;
                }
            }
            #[cfg(target_arch = "x86_64")]
            self.jit_chain.clear();
            let prev_page = page_base.wrapping_sub(0x1000);
            let overlaps = |rip: u64| {
                let p = rip & !0xFFF;
                p == page_base || p == prev_page
            };
            let overlaps_key = |pc_key: u64, mode_tag: u64| {
                // Bit 0 of `mode_tag` is `cs.l`. Outside 64-bit mode, `pc_key`
                // packs `(cs_base << 32) | (rip & 0xFFFF_FFFF)`.
                let linear = if (mode_tag & 1) == 0 {
                    ((pc_key >> 32).wrapping_add(pc_key & 0xFFFF_FFFF)) & 0xFFFF_FFFF
                } else {
                    pc_key
                };
                overlaps(linear)
            };
            if !self.jit_cache.is_empty() || !self.jit_hot.is_empty() {
                #[cfg(target_arch = "aarch64")]
                let regions = self.jit_cache.len();
                self.jit_cache
                    .retain(|&(rip, mode_tag), region| match region {
                        Some(region) if !region.source_pages.is_empty() => {
                            !region.source_pages.contains(&page_base)
                        }
                        _ => !overlaps_key(rip, mode_tag),
                    });
                self.jit_hot.retain(|&rip, _| !overlaps(rip));
                // Native code can enter cached regions without the dispatcher.
                #[cfg(target_arch = "aarch64")]
                {
                    let dropped = regions - self.jit_cache.len();
                    self.jit_host.count_code_write(page_base, dropped);
                    if dropped != 0 {
                        self.jit_host.invalidate_code();
                    }
                }
            }
            for &(rip, mode_tag) in self.jit_ineligible.keys() {
                if overlaps_key(rip, mode_tag) {
                    self.jit_ineligible_dirty.insert((rip, mode_tag));
                }
            }
        }
        // Nothing depends on the page until the CPU executes code there again,
        // which marks it. A page that has become data is written at full speed.
        self.mmu.unmark_code_page(page_base);
    }

    /// Complete a serializing instruction (Intel SDM Vol. 3A, "Serializing
    /// Instructions"). Behind it, the CPU has to execute code that the host or a
    /// device has stored before. The interpreter compares a decoded instruction
    /// with the memory at each fetch.
    #[inline]
    pub(crate) fn serialize_instructions(&mut self) {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        self.mmu.serialize_native_code();
    }

    /// The owner of the CPU gets control or has had it. It can store to code
    /// without a report, and remove the cause of a fault that the run loop has
    /// not reported yet.
    #[inline]
    pub(super) fn owner_may_store(&mut self) {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            self.jit_fault = None;
            self.mmu.owner_may_store();
        }
    }

    /// Apply one architectural INVLPG invalidation to every translation-
    /// dependent software cache. Callers must already have handled the 64-bit
    /// non-canonical-address no-op rule.
    pub(crate) fn invalidate_linear_translation(&mut self, addr: u64) {
        self.mmu.invlpg(addr);
        self.invalidate_code_translations();
    }

    /// Apply one validated INVPCID request. RAX does not keep the PCID of a
    /// translation, so every defined type uses the architecturally permitted
    /// conservative full flush, which includes global translations.
    pub(crate) fn invalidate_process_context(
        &mut self,
        _invpcid_type: u64,
        _pcid: u16,
        _linear: u64,
    ) {
        self.mmu.flush_tlb();
        self.invalidate_code_translations();
    }

    /// Make decoded instructions and regions observe changed translations.
    ///
    /// The interpreter compares a decoded instruction with the bytes that it
    /// fetches. A region checks the physical pages of its code after each flush
    /// of the TLB, and their contents after a serializing instruction.
    pub(crate) fn invalidate_code_translations(&mut self) {
        self.serialize_instructions();
    }

    /// Drop every decode, region, hotness counter and ineligibility memo. A
    /// region that is already running keeps its current marks.
    pub(crate) fn invalidate_translation_dependent_caches(&mut self) {
        self.clear_decode_cache();
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        self.clear_jit_lookup_tables();
    }

    fn clear_decode_cache(&mut self) {
        self.decode_cache.iter_mut().for_each(|entry| {
            entry.rip = 0;
            entry.bytes_len = 0;
        });
    }

    /// The regions of `jit_translations` stay: promotion establishes that their
    /// code is the same before it installs one.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(super) fn clear_jit_lookup_tables(&mut self) {
        self.jit_cache.clear();
        self.jit_hot.clear();
        self.jit_ineligible.clear();
        self.jit_ineligible_dirty.clear();
        #[cfg(target_arch = "x86_64")]
        self.jit_chain.clear();
        #[cfg(target_arch = "aarch64")]
        self.jit_host.invalidate_code();
    }

    /// Forget the running region and its callers. RESET and INIT abandon the
    /// native frames that these fields describe.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(super) fn reset_active_jit_regions(&mut self) {
        self.jit_active_source_range = None;
        self.jit_active_region_stale = false;
        self.jit_active_frames.clear();
        #[cfg(target_arch = "x86_64")]
        {
            self.jit_call_depth = 0;
        }
    }

    /// Drop runnable regions and hotness when a debugger attaches. Decodes and
    /// ineligibility memos depend only on guest bytes, which stay the same.
    #[cfg(all(
        feature = "debug",
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(super) fn discard_jit_regions_for_debugger(&mut self) {
        self.jit_cache.clear();
        self.jit_hot.clear();
        #[cfg(target_arch = "x86_64")]
        self.jit_chain.clear();
        // The jump caches have to learn about writes to the code of these
        // regions from the region table.
        #[cfg(target_arch = "aarch64")]
        self.jit_host.invalidate_code();
    }

    /// Mark the running region and all its callers stale. A debugger write can
    /// alias any of their source pages through another virtual address.
    #[cfg(all(
        feature = "debug",
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(super) fn mark_active_jit_regions_stale(&mut self) {
        self.jit_active_region_stale = true;
        #[cfg(target_arch = "aarch64")]
        self.jit_host.invalidate_code();
        for &mut (_, ref mut stale) in &mut self.jit_active_frames {
            *stale = true;
        }
    }
}
