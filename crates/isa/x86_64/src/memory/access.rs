//! Virtual memory reads and writes across translated pages.

use super::*;

impl Mmu {
    /// Read bytes from guest memory (virtual address).
    /// Fast path for single-page access, handles page crossing.
    #[inline]
    pub fn read(&mut self, vaddr: u64, buf: &mut [u8], sregs: &SystemRegisters) -> Result<()> {
        let len = buf.len();

        // Fast path: access doesn't cross page boundary
        let page_offset = (vaddr & 0xFFF) as usize;
        if page_offset + len <= 0x1000 {
            let paddr = self.translate(vaddr, AccessType::Read, sregs)?;
            self.read_phys(paddr, buf)?;
        } else {
            // Slow path: handle page boundary crossing
            self.read_crossing(vaddr, buf, sregs)?;
        }
        // Record the access (suppressed during instruction fetch, which is
        // reported once via record_fetch). Zero cost when recording is off.
        if self.mem_rec_on && !self.fetch_active {
            self.record(
                rax_contracts::MemAccess::Read,
                vaddr,
                len.min(255) as u8,
                Self::le_value(buf),
            );
        }
        Ok(())
    }

    /// Read bytes from guest memory with supervisor privilege.
    /// Used for exception/interrupt delivery where the CPU always accesses
    /// kernel data structures (IDT, TSS, etc.) as supervisor, regardless of CPL.
    #[inline]
    pub fn read_supervisor(
        &mut self,
        vaddr: u64,
        buf: &mut [u8],
        sregs: &SystemRegisters,
    ) -> Result<()> {
        if self.user_table_read(vaddr, buf).is_some() {
            return Ok(());
        }
        let supervisor_sregs = privilege::supervisor(sregs);
        self.implicit_system_access(|mmu| mmu.read(vaddr, buf, &supervisor_sregs))
    }

    /// Read a u64 from guest memory with supervisor privilege.
    pub fn read_u64_supervisor(&mut self, vaddr: u64, sregs: &SystemRegisters) -> Result<u64> {
        let mut buf = [0u8; 8];
        self.read_supervisor(vaddr, &mut buf, sregs)?;
        Ok(u64::from_le_bytes(buf))
    }

    /// Write bytes to guest memory with supervisor privilege.
    /// Used for exception/interrupt delivery.
    #[inline]
    pub fn write_supervisor(
        &mut self,
        vaddr: u64,
        buf: &[u8],
        sregs: &SystemRegisters,
    ) -> Result<()> {
        if self.user_table_write(vaddr, buf).is_some() {
            return Ok(());
        }
        let supervisor_sregs = privilege::supervisor(sregs);
        self.implicit_system_access(|mmu| mmu.write(vaddr, buf, &supervisor_sregs))
    }

    /// Write a u64 to guest memory with supervisor privilege.
    pub fn write_u64_supervisor(
        &mut self,
        vaddr: u64,
        value: u64,
        sregs: &SystemRegisters,
    ) -> Result<()> {
        self.write_supervisor(vaddr, &value.to_le_bytes(), sregs)
    }

    /// Slow path for reads that cross page boundaries
    #[cold]
    fn read_crossing(&mut self, vaddr: u64, buf: &mut [u8], sregs: &SystemRegisters) -> Result<()> {
        let mut offset = 0;
        let mut remaining = buf.len();
        let mut addr = vaddr;

        while remaining > 0 {
            let paddr = self.translate(addr, AccessType::Read, sregs)?;
            let page_offset = (paddr & 0xFFF) as usize;
            let bytes_in_page = std::cmp::min(remaining, 0x1000 - page_offset);

            self.read_phys(paddr, &mut buf[offset..offset + bytes_in_page])?;

            offset += bytes_in_page;
            remaining -= bytes_in_page;
            addr = crossing_next(vaddr, addr, bytes_in_page as u64, sregs);
        }

        Ok(())
    }

    /// Write bytes to guest memory (virtual address).
    /// Fast path for single-page access, handles page crossing.
    #[inline]
    pub fn write(&mut self, vaddr: u64, buf: &[u8], sregs: &SystemRegisters) -> Result<()> {
        self.write_with_progress(vaddr, buf, sregs, &mut 0)
    }

    /// Resume an already issued store after the last committed page chunk.
    pub(crate) fn write_with_progress(
        &mut self,
        vaddr: u64,
        buf: &[u8],
        sregs: &SystemRegisters,
        written: &mut usize,
    ) -> Result<()> {
        let len = buf.len();
        self.note_smc(vaddr);
        if len > 1 {
            // A multi-byte write may straddle into the next page.
            self.note_smc(vaddr.wrapping_add(len as u64 - 1));
        }

        // Fast path: access doesn't cross page boundary
        let page_offset = (vaddr & 0xFFF) as usize;
        if page_offset + len <= 0x1000 {
            let paddr = self.translate(vaddr, AccessType::Write, sregs)?;
            self.write_phys(paddr, buf)?;
            *written = len;
        } else {
            // Slow path: handle page boundary crossing
            self.write_crossing(vaddr, buf, sregs, written)?;
        }
        if self.mem_rec_on && !self.fetch_active {
            self.record(
                rax_contracts::MemAccess::Write,
                vaddr,
                len.min(255) as u8,
                Self::le_value(buf),
            );
        }
        Ok(())
    }

    /// Slow path for writes that cross page boundaries
    #[cold]
    fn write_crossing(
        &mut self,
        vaddr: u64,
        buf: &[u8],
        sregs: &SystemRegisters,
        written: &mut usize,
    ) -> Result<()> {
        // Fault-class exceptions restore the instruction's pre-execution
        // machine state. Preflight every translated physical chunk before the
        // first write so a later page fault or unmapped physical range cannot
        // expose a partially completed ordinary store.
        let mut chunks = Vec::new();
        let mut offset = *written;
        let mut remaining = buf.len() - offset;
        let mut addr = crossing_next(vaddr, vaddr, offset as u64, sregs);

        while remaining > 0 {
            let paddr = self.translate(addr, AccessType::Write, sregs)?;
            let page_offset = (paddr & 0xFFF) as usize;
            let bytes_in_page = std::cmp::min(remaining, 0x1000 - page_offset);
            self.preflight_write_phys(paddr, bytes_in_page)?;
            chunks.push((paddr, offset, bytes_in_page));

            offset += bytes_in_page;
            remaining -= bytes_in_page;
            addr = crossing_next(vaddr, addr, bytes_in_page as u64, sregs);
        }

        for (paddr, offset, bytes_in_page) in chunks {
            self.write_phys(paddr, &buf[offset..offset + bytes_in_page])?;
            *written = offset + bytes_in_page;
        }

        Ok(())
    }

    /// Read a u8 from virtual address.
    #[inline(always)]
    pub fn read_u8(&mut self, vaddr: u64, sregs: &SystemRegisters) -> Result<u8> {
        #[cfg(feature = "profiling")]
        profiling::memory::record_read(1);

        let paddr = self.translate(vaddr, AccessType::Read, sregs)?;
        let v = if let Some(p) = self.ram_ptr::<1>(paddr) {
            // SAFETY: ram_ptr verified [paddr, paddr+1) is in the RAM region and
            // not in MMIO; p is the corresponding host address.
            unsafe { atomic_ram::read_u8_relaxed_ptr(p as *const u8) }
        } else {
            let mut buf = [0u8; 1];
            self.read_phys(paddr, &mut buf)?;
            buf[0]
        };
        self.order_after_load();
        self.record(rax_contracts::MemAccess::Read, vaddr, 1, v as u64);
        Ok(v)
    }

    /// Read a u16 from virtual address.
    #[inline(always)]
    pub fn read_u16(&mut self, vaddr: u64, sregs: &SystemRegisters) -> Result<u16> {
        self.check_alignment(vaddr, 2, MemoryAccessKind::Read, sregs)?;
        self.read_part_u16(vaddr, sregs)
    }

    /// Read a u32 from virtual address.
    #[inline(always)]
    pub fn read_u32(&mut self, vaddr: u64, sregs: &SystemRegisters) -> Result<u32> {
        self.check_alignment(vaddr, 4, MemoryAccessKind::Read, sregs)?;
        self.read_part_u32(vaddr, sregs)
    }

    /// Read a u64 from virtual address.
    #[inline(always)]
    pub fn read_u64(&mut self, vaddr: u64, sregs: &SystemRegisters) -> Result<u64> {
        self.check_alignment(vaddr, 8, MemoryAccessKind::Read, sregs)?;
        self.read_part_u64(vaddr, sregs)
    }

    /// Read 2 bytes of a larger operand, which raises no #AC.
    #[inline(always)]
    pub(crate) fn read_part_u16(&mut self, vaddr: u64, sregs: &SystemRegisters) -> Result<u16> {
        #[cfg(feature = "profiling")]
        profiling::memory::record_read(2);

        // Fast path if not crossing page boundary
        if (vaddr & 0xFFF) <= 0xFFE {
            let paddr = self.translate(vaddr, AccessType::Read, sregs)?;
            let v = if let Some(p) = self.ram_ptr::<2>(paddr) {
                // SAFETY: ram_ptr verified [paddr, paddr+2) is in-RAM, non-MMIO.
                unsafe { atomic_ram::read_u16_le_relaxed_ptr(p as *const u8) }
            } else {
                let mut buf = [0u8; 2];
                self.read_phys(paddr, &mut buf)?;
                u16::from_le_bytes(buf)
            };
            self.order_after_load();
            self.record(rax_contracts::MemAccess::Read, vaddr, 2, v as u64);
            Ok(v)
        } else {
            let mut buf = [0u8; 2];
            self.read(vaddr, &mut buf, sregs)?;
            Ok(u16::from_le_bytes(buf))
        }
    }

    /// Read 4 bytes of a larger operand, which raises no #AC.
    #[inline(always)]
    pub(crate) fn read_part_u32(&mut self, vaddr: u64, sregs: &SystemRegisters) -> Result<u32> {
        #[cfg(feature = "profiling")]
        profiling::memory::record_read(4);

        // Fast path if not crossing page boundary
        if (vaddr & 0xFFF) <= 0xFFC {
            let paddr = self.translate(vaddr, AccessType::Read, sregs)?;
            let v = if let Some(p) = self.ram_ptr::<4>(paddr) {
                // SAFETY: ram_ptr verified [paddr, paddr+4) is in-RAM, non-MMIO.
                unsafe { atomic_ram::read_u32_le_relaxed_ptr(p as *const u8) }
            } else {
                let mut buf = [0u8; 4];
                self.read_phys(paddr, &mut buf)?;
                u32::from_le_bytes(buf)
            };
            self.order_after_load();
            self.record(rax_contracts::MemAccess::Read, vaddr, 4, v as u64);
            Ok(v)
        } else {
            let mut buf = [0u8; 4];
            self.read(vaddr, &mut buf, sregs)?;
            Ok(u32::from_le_bytes(buf))
        }
    }

    /// Read 8 bytes of a larger operand, which raises no #AC.
    #[inline(always)]
    pub(crate) fn read_part_u64(&mut self, vaddr: u64, sregs: &SystemRegisters) -> Result<u64> {
        #[cfg(feature = "profiling")]
        profiling::memory::record_read(8);

        // Fast path if not crossing page boundary
        if (vaddr & 0xFFF) <= 0xFF8 {
            let paddr = self.translate(vaddr, AccessType::Read, sregs)?;
            let v = if let Some(p) = self.ram_ptr::<8>(paddr) {
                // SAFETY: ram_ptr verified [paddr, paddr+8) is in-RAM, non-MMIO.
                unsafe { atomic_ram::read_u64_le_relaxed_ptr(p as *const u8) }
            } else {
                let mut buf = [0u8; 8];
                self.read_phys(paddr, &mut buf)?;
                u64::from_le_bytes(buf)
            };
            self.order_after_load();
            self.record(rax_contracts::MemAccess::Read, vaddr, 8, v);
            Ok(v)
        } else {
            let mut buf = [0u8; 8];
            self.read(vaddr, &mut buf, sregs)?;
            Ok(u64::from_le_bytes(buf))
        }
    }

    /// Read two adjacent qwords through one aligned 16-byte MMU transaction.
    ///
    /// APX POP2 requires a single both-or-neither fault boundary, while the
    /// embedder-facing memory recorder represents values as `u64`. Record the
    /// successful transfer as two logical qword reads so neither value is lost.
    #[inline]
    pub fn read_aligned_u64_pair(
        &mut self,
        vaddr: u64,
        sregs: &SystemRegisters,
    ) -> Result<(u64, u64)> {
        debug_assert_eq!(vaddr & 0xF, 0);
        let mut bytes = [0u8; 16];
        let paddr = self.translate(vaddr, AccessType::Read, sregs)?;
        let paddr_high = paddr.wrapping_add(8);
        if Self::is_lapic_addr(paddr)
            || Self::is_lapic_addr(paddr_high)
            || self.overlaps_pci_aperture(paddr, 16)
            || self.overlaps_ioapic(paddr, 16)
            || self.overlaps_hpet(paddr, 16)
            || self.pc_firmware_blocks_fast_ram(paddr, 16)
        {
            // MMIO models expose qword semantics; permission checking has
            // already succeeded for the containing aligned virtual page.
            self.read_phys(paddr, &mut bytes[..8])?;
            self.read_phys(paddr_high, &mut bytes[8..])?;
        } else {
            self.read_phys(paddr, &mut bytes)?;
        }
        let low = u64::from_le_bytes(bytes[..8].try_into().expect("low paired qword"));
        let high = u64::from_le_bytes(bytes[8..].try_into().expect("high paired qword"));
        self.record(rax_contracts::MemAccess::Read, vaddr, 8, low);
        self.record(
            rax_contracts::MemAccess::Read,
            vaddr.wrapping_add(8),
            8,
            high,
        );
        Ok((low, high))
    }

    /// Write a u8 to virtual address.
    #[inline(always)]
    pub fn write_u8(&mut self, vaddr: u64, value: u8, sregs: &SystemRegisters) -> Result<()> {
        self.note_smc(vaddr);
        #[cfg(feature = "profiling")]
        profiling::memory::record_write(1);

        let paddr = self.translate(vaddr, AccessType::Write, sregs)?;
        if let Some(p) = self.ram_write_ptr::<1>(paddr) {
            self.order_before_store();
            // SAFETY: ram_ptr verified [paddr, paddr+1) is in-RAM, non-MMIO.
            unsafe { atomic_ram::write_u8_relaxed_ptr(p as *mut u8, value) };
            self.memory_domain.notify_host_write(p, 1);
            self.notify_code_write(p, 1);
        } else {
            self.write_phys(paddr, &[value])?;
        }
        self.record(rax_contracts::MemAccess::Write, vaddr, 1, value as u64);
        Ok(())
    }

    /// Write a u16 to virtual address.
    #[inline(always)]
    pub fn write_u16(&mut self, vaddr: u64, value: u16, sregs: &SystemRegisters) -> Result<()> {
        self.check_alignment(vaddr, 2, MemoryAccessKind::Write, sregs)?;
        self.write_part_u16(vaddr, value, sregs)
    }

    /// Write a u32 to virtual address.
    #[inline(always)]
    pub fn write_u32(&mut self, vaddr: u64, value: u32, sregs: &SystemRegisters) -> Result<()> {
        self.check_alignment(vaddr, 4, MemoryAccessKind::Write, sregs)?;
        self.write_part_u32(vaddr, value, sregs)
    }

    /// Write a u64 to virtual address.
    #[inline(always)]
    pub fn write_u64(&mut self, vaddr: u64, value: u64, sregs: &SystemRegisters) -> Result<()> {
        self.check_alignment(vaddr, 8, MemoryAccessKind::Write, sregs)?;
        self.write_part_u64(vaddr, value, sregs)
    }

    /// Write 2 bytes of a larger operand, which raises no #AC.
    #[inline(always)]
    pub(crate) fn write_part_u16(
        &mut self,
        vaddr: u64,
        value: u16,
        sregs: &SystemRegisters,
    ) -> Result<()> {
        self.note_smc(vaddr);
        #[cfg(feature = "profiling")]
        profiling::memory::record_write(2);

        if (vaddr & 0xFFF) <= 0xFFE {
            let paddr = self.translate(vaddr, AccessType::Write, sregs)?;
            if let Some(p) = self.ram_write_ptr::<2>(paddr) {
                self.order_before_store();
                // SAFETY: ram_ptr verified [paddr, paddr+2) is in-RAM, non-MMIO.
                unsafe { atomic_ram::write_u16_le_relaxed_ptr(p as *mut u8, value) };
                self.memory_domain.notify_host_write(p, 2);
                self.notify_code_write(p, 2);
            } else {
                self.write_phys(paddr, &value.to_le_bytes())?;
            }
            self.record(rax_contracts::MemAccess::Write, vaddr, 2, value as u64);
            Ok(())
        } else {
            self.write(vaddr, &value.to_le_bytes(), sregs)
        }
    }

    /// Write 4 bytes of a larger operand, which raises no #AC.
    #[inline(always)]
    pub(crate) fn write_part_u32(
        &mut self,
        vaddr: u64,
        value: u32,
        sregs: &SystemRegisters,
    ) -> Result<()> {
        self.note_smc(vaddr);
        #[cfg(feature = "profiling")]
        profiling::memory::record_write(4);

        if (vaddr & 0xFFF) <= 0xFFC {
            let paddr = self.translate(vaddr, AccessType::Write, sregs)?;
            if let Some(p) = self.ram_write_ptr::<4>(paddr) {
                self.order_before_store();
                // SAFETY: ram_ptr verified [paddr, paddr+4) is in-RAM, non-MMIO.
                unsafe { atomic_ram::write_u32_le_relaxed_ptr(p as *mut u8, value) };
                self.memory_domain.notify_host_write(p, 4);
                self.notify_code_write(p, 4);
            } else {
                self.write_phys(paddr, &value.to_le_bytes())?;
            }
            self.record(rax_contracts::MemAccess::Write, vaddr, 4, value as u64);
            Ok(())
        } else {
            self.write(vaddr, &value.to_le_bytes(), sregs)
        }
    }

    /// Write 8 bytes of a larger operand, which raises no #AC.
    #[inline(always)]
    pub(crate) fn write_part_u64(
        &mut self,
        vaddr: u64,
        value: u64,
        sregs: &SystemRegisters,
    ) -> Result<()> {
        self.note_smc(vaddr);
        #[cfg(feature = "profiling")]
        profiling::memory::record_write(8);

        if (vaddr & 0xFFF) <= 0xFF8 {
            let paddr = self.translate(vaddr, AccessType::Write, sregs)?;
            if let Some(p) = self.ram_write_ptr::<8>(paddr) {
                self.order_before_store();
                // SAFETY: ram_ptr verified [paddr, paddr+8) is in-RAM, non-MMIO.
                unsafe { atomic_ram::write_u64_le_relaxed_ptr(p as *mut u8, value) };
                self.memory_domain.notify_host_write(p, 8);
                self.notify_code_write(p, 8);
            } else {
                self.write_phys(paddr, &value.to_le_bytes())?;
            }
            self.record(rax_contracts::MemAccess::Write, vaddr, 8, value);
            Ok(())
        } else {
            self.write(vaddr, &value.to_le_bytes(), sregs)
        }
    }

    /// Write two adjacent qwords through one aligned 16-byte MMU transaction.
    ///
    /// The translation and complete physical write precede both logical memory
    /// records. Consequently a fault records and commits neither qword, while a
    /// successful APX PUSH2 remains observable as its two architectural stores.
    #[inline]
    pub fn write_aligned_u64_pair(
        &mut self,
        vaddr: u64,
        low: u64,
        high: u64,
        sregs: &SystemRegisters,
    ) -> Result<()> {
        debug_assert_eq!(vaddr & 0xF, 0);
        self.note_smc(vaddr);
        self.note_smc(vaddr.wrapping_add(15));
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&low.to_le_bytes());
        bytes[8..].copy_from_slice(&high.to_le_bytes());
        let paddr = self.translate(vaddr, AccessType::Write, sregs)?;
        let paddr_high = paddr.wrapping_add(8);
        if Self::is_lapic_addr(paddr)
            || Self::is_lapic_addr(paddr_high)
            || self.overlaps_pci_aperture(paddr, 16)
            || self.overlaps_ioapic(paddr, 16)
            || self.overlaps_hpet(paddr, 16)
            || self.pc_firmware_blocks_fast_ram(paddr, 16)
        {
            // Preserve the two architectural qword MMIO operations. These
            // device dispatch paths are non-faulting after translation.
            self.write_phys(paddr, &bytes[..8])?;
            self.write_phys(paddr_high, &bytes[8..])?;
        } else {
            self.write_phys(paddr, &bytes)?;
        }
        self.record(rax_contracts::MemAccess::Write, vaddr, 8, low);
        self.record(
            rax_contracts::MemAccess::Write,
            vaddr.wrapping_add(8),
            8,
            high,
        );
        Ok(())
    }
}
