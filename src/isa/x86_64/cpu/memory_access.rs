use super::*;

impl X86_64Vcpu {
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(in crate::isa::x86_64) fn push_jit_mem_trace(&mut self, access: (u8, u64, u8, u64)) {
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
    pub(in crate::isa::x86_64) fn jit_mem_trace_active(&self) -> bool {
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
    pub(in crate::isa::x86_64) fn push_jit_mem_log(&mut self, access: (u64, u8, u64)) {
        let over_limit = match self.jit_mem_log.as_ref() {
            Some(log) => log.len() >= JIT_VERIFY_MEM_LOG_LIMIT,
            None => false,
        };
        if over_limit {
            self.jit_mem_log = None;
            return;
        }
        if let Some(log) = self.jit_mem_log.as_mut() {
            log.push(access);
        }
    }

    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(in crate::isa::x86_64) fn jit_mem_log_active(&self) -> bool {
        self.jit_mem_log.is_some()
    }

    #[inline(always)]
    pub(in crate::isa::x86_64) fn read_mem(&mut self, addr: u64, size: u8) -> Result<u64> {
        let val = match size {
            1 => self.mmu.read_u8(addr, &self.sregs)? as u64,
            2 => self.mmu.read_u16(addr, &self.sregs)? as u64,
            4 => self.mmu.read_u32(addr, &self.sregs)? as u64,
            8 => self.mmu.read_u64(addr, &self.sregs)?,
            _ => {
                return Err(Error::Emulator(format!(
                    "invalid memory access size: {}",
                    size
                )));
            }
        };
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        self.push_jit_mem_trace((0, addr, size, val));
        Ok(val)
    }

    /// Read the two adjacent qwords of an aligned APX POP2 as one MMU
    /// transaction. The caller performs the architectural register/RSP commit
    /// only after this returns successfully.
    #[inline]
    pub(in crate::isa::x86_64) fn read_mem_pair(&mut self, addr: u64) -> Result<(u64, u64)> {
        let (low, high) = self.mmu.read_aligned_u64_pair(addr, &self.sregs)?;
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        {
            self.push_jit_mem_trace((0, addr, 8, low));
            self.push_jit_mem_trace((0, addr.wrapping_add(8), 8, high));
        }
        Ok((low, high))
    }

    /// Drain the MMU's self-modifying-code journal (code pages written by ANY
    /// store, including the ~39 handlers that call `mmu.write_u*` directly) and
    /// invalidate the decode + JIT caches for each. Called at every instruction
    /// boundary so a modified instruction is always re-decoded before it next
    /// executes. The `has_smc_dirty` guard keeps the hot path free of work when
    /// no code page has been written.
    #[inline(always)]
    pub(super) fn drain_smc(&mut self) {
        if self.mmu.has_smc_dirty() {
            for page_base in self.mmu.take_smc_dirty() {
                self.invalidate_code_page(page_base);
            }
        }
        let remote = self
            .kick
            .take(crate::vm::sync::kick::kick_bits::SMC | crate::vm::sync::kick::kick_bits::TLB);
        if remote != 0 {
            if remote & crate::vm::sync::kick::kick_bits::TLB != 0 {
                self.mmu.flush_tlb();
            }
            if remote & crate::vm::sync::kick::kick_bits::SMC != 0 {
                for entry in self.decode_cache.iter_mut() {
                    entry.bytes_len = 0;
                    entry.rip = 0;
                }
                self.mmu.clear_code_pages();
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                {
                    self.jit_cache.clear();
                    self.jit_ineligible.clear();
                    self.jit_ineligible_dirty.clear();
                    self.jit_hot.clear();
                    if self.jit_active_source_range.is_some() {
                        self.jit_active_region_stale = true;
                    }
                }
            }
        }
    }

    /// Invalidate every cached decode and JIT region overlapping the 4 KiB page
    /// at `page_base`. Each page's decodes reside in one bank.
    /// Runnable JIT regions retain their exact source-page
    /// sets; hotness and ineligible memos retain the conservative entry-page or
    /// preceding-page test implied by the lift window.
    pub(in crate::isa::x86_64) fn invalidate_code_page(&mut self, page_base: u64) {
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
            }
            for &mut ((first, last), ref mut stale) in &mut self.jit_active_frames {
                if page_base >= first && page_base <= last {
                    *stale = true;
                }
            }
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
                self.jit_cache
                    .retain(|&(rip, mode_tag), region| match region {
                        Some(region) if !region.source_pages.is_empty() => {
                            !region.source_pages.contains(&page_base)
                        }
                        _ => !overlaps_key(rip, mode_tag),
                    });
                self.jit_hot.retain(|&rip, _| !overlaps(rip));
            }
            for &(rip, mode_tag) in self.jit_ineligible.keys() {
                if overlaps_key(rip, mode_tag) {
                    self.jit_ineligible_dirty.insert((rip, mode_tag));
                }
            }
        }
    }

    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    pub(super) fn record_jit_step_undo_scalar(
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

    #[inline(always)]
    pub(in crate::isa::x86_64) fn write_mem(
        &mut self,
        addr: u64,
        value: u64,
        size: u8,
    ) -> Result<()> {
        // Self-modifying-code is handled by the MMU's write journal (`note_smc`
        // in every `write_u*`) drained once per instruction in `run()` BEFORE the
        // next fetch — so no per-store invalidation is needed here. (An immediate
        // `check_smc` used to run a full decode-cache scan PER store; for code
        // pages that meant N redundant scans per multi-store instruction on top
        // of the drain's single deduplicated one. Removed — see `drain_smc`.)
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        let undo_entry = self.record_jit_step_undo_scalar(addr, size);
        let r = match size {
            1 => self.mmu.write_u8(addr, value as u8, &self.sregs),
            2 => self.mmu.write_u16(addr, value as u16, &self.sregs),
            4 => self.mmu.write_u32(addr, value as u32, &self.sregs),
            8 => self.mmu.write_u64(addr, value, &self.sregs),
            _ => Err(Error::Emulator(format!(
                "invalid memory access size: {}",
                size
            ))),
        };
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        if r.is_ok() {
            if let Some(entry) = undo_entry {
                self.push_jit_mem_log(entry);
            }
            let mask = match size {
                1 => 0xFFu64,
                2 => 0xFFFF,
                4 => 0xFFFF_FFFF,
                _ => u64::MAX,
            };
            self.push_jit_mem_trace((1, addr, size, value & mask));
        }
        r
    }

    /// Write the two adjacent qwords of an aligned APX PUSH2 as one MMU
    /// transaction. At the architectural 16-byte alignment required by APX,
    /// the transfer cannot cross a 4 KiB page, so translation and permission
    /// checking precede the complete physical write.
    #[inline]
    pub(in crate::isa::x86_64) fn write_mem_pair(
        &mut self,
        addr: u64,
        low: u64,
        high: u64,
    ) -> Result<()> {
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        let undo_lo = self.record_jit_step_undo_scalar(addr, 8);
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        let undo_hi = self.record_jit_step_undo_scalar(addr.wrapping_add(8), 8);
        let result = self
            .mmu
            .write_aligned_u64_pair(addr, low, high, &self.sregs);
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        if result.is_ok() {
            if let Some(entry) = undo_lo {
                self.push_jit_mem_log(entry);
            }
            if let Some(entry) = undo_hi {
                self.push_jit_mem_log(entry);
            }
            self.push_jit_mem_trace((1, addr, 8, low));
            self.push_jit_mem_trace((1, addr.wrapping_add(8), 8, high));
        }
        result
    }

    // FPU memory access helpers
    #[inline(always)]
    pub(in crate::isa::x86_64) fn read_mem16(&mut self, addr: u64) -> Result<u16> {
        self.mmu.read_u16(addr, &self.sregs)
    }

    #[inline(always)]
    pub(in crate::isa::x86_64) fn write_mem16(&mut self, addr: u64, value: u16) -> Result<()> {
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        let undo = self.record_jit_step_undo_scalar(addr, 2);
        let r = self.mmu.write_u16(addr, value, &self.sregs);
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        if r.is_ok() {
            if let Some(entry) = undo {
                self.push_jit_mem_log(entry);
            }
        }
        r
    }

    #[inline(always)]
    pub(in crate::isa::x86_64) fn read_mem32(&mut self, addr: u64) -> Result<u32> {
        self.mmu.read_u32(addr, &self.sregs)
    }

    #[inline(always)]
    pub(in crate::isa::x86_64) fn write_mem32(&mut self, addr: u64, value: u32) -> Result<()> {
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        let undo = self.record_jit_step_undo_scalar(addr, 4);
        let r = self.mmu.write_u32(addr, value, &self.sregs);
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        if r.is_ok() {
            if let Some(entry) = undo {
                self.push_jit_mem_log(entry);
            }
        }
        r
    }

    #[inline(always)]
    pub(in crate::isa::x86_64) fn read_mem64(&mut self, addr: u64) -> Result<u64> {
        self.mmu.read_u64(addr, &self.sregs)
    }

    #[inline(always)]
    pub(in crate::isa::x86_64) fn write_mem64(&mut self, addr: u64, value: u64) -> Result<()> {
        // Use the generic write_mem which has watchpoints
        self.write_mem(addr, value, 8)
    }

    #[inline(always)]
    pub(in crate::isa::x86_64) fn read_f32(&mut self, addr: u64) -> Result<f32> {
        let bits = self.mmu.read_u32(addr, &self.sregs)?;
        Ok(f32::from_bits(bits))
    }

    #[inline(always)]
    pub(in crate::isa::x86_64) fn write_f32(&mut self, addr: u64, value: f32) -> Result<()> {
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        let undo = self.record_jit_step_undo_scalar(addr, 4);
        let r = self.mmu.write_u32(addr, value.to_bits(), &self.sregs);
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        if r.is_ok() {
            if let Some(entry) = undo {
                self.push_jit_mem_log(entry);
            }
        }
        r
    }

    #[inline(always)]
    pub(in crate::isa::x86_64) fn read_f64(&mut self, addr: u64) -> Result<f64> {
        let bits = self.mmu.read_u64(addr, &self.sregs)?;
        Ok(f64::from_bits(bits))
    }

    #[inline(always)]
    pub(in crate::isa::x86_64) fn write_f64(&mut self, addr: u64, value: f64) -> Result<()> {
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        let undo = self.record_jit_step_undo_scalar(addr, 8);
        let r = self.mmu.write_u64(addr, value.to_bits(), &self.sregs);
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        if r.is_ok() {
            if let Some(entry) = undo {
                self.push_jit_mem_log(entry);
            }
        }
        r
    }

    #[inline]
    pub(in crate::isa::x86_64) fn read_bytes(&mut self, addr: u64, len: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; len];
        self.mmu.read(addr, &mut buf, &self.sregs)?;
        Ok(buf)
    }

    #[inline]
    pub(in crate::isa::x86_64) fn write_bytes(&mut self, addr: u64, data: &[u8]) -> Result<()> {
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        let old_buf = if self.jit_step_undo_log && self.jit_mem_log.is_some() {
            let mut buf = vec![0u8; data.len()];
            if self.mmu.read(addr, &mut buf, &self.sregs).is_ok() {
                Some(buf)
            } else {
                self.jit_mem_log = None;
                None
            }
        } else {
            None
        };
        let r = self.mmu.write(addr, data, &self.sregs);
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        if r.is_ok() {
            if let Some(old) = old_buf {
                let mut off = 0usize;
                while off < old.len() {
                    let rem = old.len() - off;
                    let chunk = if rem >= 8 {
                        8
                    } else if rem >= 4 {
                        4
                    } else if rem >= 2 {
                        2
                    } else {
                        1
                    };
                    let mut raw = [0u8; 8];
                    raw[..chunk].copy_from_slice(&old[off..off + chunk]);
                    self.push_jit_mem_log((
                        addr.wrapping_add(off as u64),
                        chunk as u8,
                        u64::from_le_bytes(raw),
                    ));
                    off += chunk;
                }
            }
        }
        r
    }
}
