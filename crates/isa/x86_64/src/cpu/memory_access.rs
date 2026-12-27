//! Guest data accesses issued by direct instruction handlers.

use super::*;

/// Quadwords of the largest component in an XSAVE area, which are ZMM16 to ZMM31.
const MAX_QUADWORDS: usize = 128;

impl X86_64Vcpu {
    /// Read an operand of 1, 2, 4 or 8 bytes. It must be aligned if alignment
    /// checks are enabled.
    #[inline(always)]
    pub(crate) fn read_mem(&mut self, addr: u64, size: u8) -> Result<u64> {
        self.check_alignment(addr, size, MemoryAccessKind::Read)?;
        self.read_mem_part(addr, size)
    }

    /// Raise #AC for an operand whose address is no multiple of `alignment`, if
    /// alignment checks are enabled.
    #[inline(always)]
    pub(crate) fn check_alignment(
        &self,
        addr: u64,
        alignment: u8,
        access: MemoryAccessKind,
    ) -> Result<()> {
        self.mmu
            .check_alignment(addr, u64::from(alignment), access, &self.sregs)
    }

    /// Read 1, 2, 4 or 8 bytes of an operand with more than 8 bytes, which needs
    /// no alignment, or of an operand that [`Self::check_alignment`] has checked.
    #[inline(always)]
    pub(crate) fn read_mem_part(&mut self, addr: u64, size: u8) -> Result<u64> {
        let val = match size {
            1 => self.mmu.read_u8(addr, &self.sregs)? as u64,
            2 => self.mmu.read_part_u16(addr, &self.sregs)? as u64,
            4 => self.mmu.read_part_u32(addr, &self.sregs)? as u64,
            8 => self.mmu.read_part_u64(addr, &self.sregs)?,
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
    pub(crate) fn read_mem_pair(&mut self, addr: u64) -> Result<(u64, u64)> {
        let (low, high) = self.mmu.read_aligned_u64_pair(addr, &self.sregs)?;
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        {
            self.push_jit_mem_trace((0, addr, 8, low));
            self.push_jit_mem_trace((0, addr.wrapping_add(8), 8, high));
        }
        Ok((low, high))
    }

    /// Write an operand of 1, 2, 4 or 8 bytes. It must be aligned if alignment
    /// checks are enabled.
    #[inline(always)]
    pub(crate) fn write_mem(&mut self, addr: u64, value: u64, size: u8) -> Result<()> {
        self.check_alignment(addr, size, MemoryAccessKind::Write)?;
        self.write_mem_part(addr, value, size)
    }

    /// Write 1, 2, 4 or 8 bytes, as [`Self::read_mem_part`] describes.
    #[inline(always)]
    pub(crate) fn write_mem_part(&mut self, addr: u64, value: u64, size: u8) -> Result<()> {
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
            2 => self.mmu.write_part_u16(addr, value as u16, &self.sregs),
            4 => self.mmu.write_part_u32(addr, value as u32, &self.sregs),
            8 => self.mmu.write_part_u64(addr, value, &self.sregs),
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
    pub(crate) fn write_mem_pair(&mut self, addr: u64, low: u64, high: u64) -> Result<()> {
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
    pub(crate) fn read_mem16(&mut self, addr: u64) -> Result<u16> {
        self.mmu.read_u16(addr, &self.sregs)
    }

    #[inline(always)]
    pub(crate) fn write_mem16(&mut self, addr: u64, value: u16) -> Result<()> {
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
    pub(crate) fn read_mem32(&mut self, addr: u64) -> Result<u32> {
        self.mmu.read_u32(addr, &self.sregs)
    }

    #[inline(always)]
    pub(crate) fn write_mem32(&mut self, addr: u64, value: u32) -> Result<()> {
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
    pub(crate) fn read_mem64(&mut self, addr: u64) -> Result<u64> {
        self.mmu.read_u64(addr, &self.sregs)
    }

    #[inline(always)]
    pub(crate) fn write_mem64(&mut self, addr: u64, value: u64) -> Result<()> {
        // Use the generic write_mem which has watchpoints
        self.write_mem(addr, value, 8)
    }

    #[inline(always)]
    pub(crate) fn read_f32(&mut self, addr: u64) -> Result<f32> {
        let bits = self.mmu.read_u32(addr, &self.sregs)?;
        Ok(f32::from_bits(bits))
    }

    #[inline(always)]
    pub(crate) fn write_f32(&mut self, addr: u64, value: f32) -> Result<()> {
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
    pub(crate) fn read_f64(&mut self, addr: u64) -> Result<f64> {
        let bits = self.mmu.read_u64(addr, &self.sregs)?;
        Ok(f64::from_bits(bits))
    }

    #[inline(always)]
    pub(crate) fn write_f64(&mut self, addr: u64, value: f64) -> Result<()> {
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

    /// Read consecutive quadwords, at most [`MAX_QUADWORDS`]. RAM is accessed as
    /// one block. A device, a watch or a recording gets each quadword.
    pub(crate) fn read_quadwords(&mut self, addr: u64, words: &mut [u64]) -> Result<()> {
        let mut block = [0; MAX_QUADWORDS * 8];
        let block = &mut block[..words.len() * 8];
        if self.mmu.mem_rec_on()
            || !self
                .mmu
                .read_range_is_plain_ram(addr, block.len(), &self.sregs)
        {
            for (index, word) in words.iter_mut().enumerate() {
                *word = self.read_mem64(self.segment_linear(addr, index as u64 * 8))?;
            }
            return Ok(());
        }
        self.mmu.read(addr, block, &self.sregs)?;
        for (word, bytes) in words.iter_mut().zip(block.as_chunks().0) {
            *word = u64::from_le_bytes(*bytes);
        }
        Ok(())
    }

    /// Write consecutive quadwords as [`Self::read_quadwords`] reads them, so
    /// that the other CPUs get one report of the store and not one for each
    /// quadword.
    pub(crate) fn write_quadwords(&mut self, addr: u64, words: &[u64]) -> Result<()> {
        let mut block = [0; MAX_QUADWORDS * 8];
        let block = &mut block[..words.len() * 8];
        if self.mmu.mem_rec_on()
            || !self
                .mmu
                .write_range_is_plain_ram(addr, block.len(), &self.sregs)
        {
            for (index, &word) in words.iter().enumerate() {
                self.write_mem64(self.segment_linear(addr, index as u64 * 8), word)?;
            }
            return Ok(());
        }
        for (bytes, word) in block.as_chunks_mut().0.iter_mut().zip(words) {
            *bytes = word.to_le_bytes();
        }
        self.write_bytes(addr, block)
    }

    #[inline]
    pub(crate) fn read_bytes(&mut self, addr: u64, len: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; len];
        self.mmu.read(addr, &mut buf, &self.sregs)?;
        Ok(buf)
    }

    #[inline]
    pub(crate) fn write_bytes(&mut self, addr: u64, data: &[u8]) -> Result<()> {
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
