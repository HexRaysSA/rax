//! Guest data accesses issued by direct instruction handlers.

use super::*;

impl X86_64Vcpu {
    #[inline(always)]
    pub(crate) fn read_mem(&mut self, addr: u64, size: u8) -> Result<u64> {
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
    pub(crate) fn read_mem_pair(&mut self, addr: u64) -> Result<(u64, u64)> {
        let (low, high) = self.mmu.read_aligned_u64_pair(addr, &self.sregs)?;
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        {
            self.push_jit_mem_trace((0, addr, 8, low));
            self.push_jit_mem_trace((0, addr.wrapping_add(8), 8, high));
        }
        Ok((low, high))
    }

    #[inline(always)]
    pub(crate) fn write_mem(&mut self, addr: u64, value: u64, size: u8) -> Result<()> {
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
