//! Access to the area in memory that FXSAVE, FXRSTOR and the XSAVE family
//! transfer in many parts.

use std::ops::Range;

use crate::cpu::X86_64Vcpu;
use crate::memory::AccessType;
use crate::memory::area::AreaWindow;
use rax_core::error::Result;

/// The area of one instruction.
///
/// In plain RAM, the pages of the area are translated once for all parts.
/// Elsewhere, each part is an access of its own. The area wraps at the end of
/// the linear address space.
pub(super) struct SaveArea {
    address: u64,
    /// Offset of the first byte in `window`.
    first: u64,
    /// The bytes of the range that [`X86_64Vcpu::open_save_area`] got, unless
    /// each part is accessed on its own.
    window: Option<AreaWindow>,
}

impl SaveArea {
    /// Whether no access to the area faults, because its pages are translated.
    #[inline]
    pub(super) fn is_translated(&self) -> bool {
        self.window.is_some()
    }

    /// Offset of the byte `offset` of the area in the window.
    #[inline]
    fn offset_in_window(&self, offset: u64) -> usize {
        (offset - self.first) as usize
    }

    /// Load the quadwords at `offset` if no part is an access of its own.
    #[inline]
    pub(super) fn read_words(&self, offset: u64, words: &mut [u64]) -> bool {
        let Some(window) = &self.window else {
            return false;
        };
        // SAFETY: the instruction has opened the window, and it does not change
        // the memory map of the guest.
        unsafe { window.read_words(self.offset_in_window(offset), words) };
        true
    }

    /// Store the quadwords at `offset` if no part is an access of its own. The
    /// area must be open for stores.
    #[inline]
    pub(super) fn write_words(&self, offset: u64, words: &[u64]) -> bool {
        let Some(window) = &self.window else {
            return false;
        };
        // SAFETY: as in `read_words`, and the window is open for stores.
        unsafe { window.write_words(self.offset_in_window(offset), words) };
        true
    }
}

impl X86_64Vcpu {
    /// The area at `address`. The instruction makes no access outside of `range`,
    /// at most one page. If `access` is a store, it writes the first and the last
    /// byte of the range, because the pages of both become dirty here.
    ///
    /// This raises no fault. If a part of the range faults, the checks of the
    /// parts raise it.
    pub(super) fn open_save_area(
        &mut self,
        address: u64,
        range: Range<u64>,
        access: AccessType,
    ) -> SaveArea {
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        let is_recorded = self.jit_step_undo_log && self.jit_mem_log.is_some();
        #[cfg(not(all(feature = "smir-jit", target_arch = "x86_64")))]
        let is_recorded = false;
        let start = self.segment_linear(address, range.start);
        let wraps = self.segment_linear(address, range.end - 1) < start;
        let window = if is_recorded || wraps {
            None
        } else {
            let length = (range.end - range.start) as usize;
            self.mmu.area_window(start, length, access, &self.sregs)
        };
        SaveArea {
            address,
            first: range.start,
            window,
        }
    }

    /// Report the stores to an area that was opened for stores to the other CPUs.
    pub(super) fn close_save_area(&mut self, area: &SaveArea) {
        if let Some(window) = &area.window {
            self.mmu.report_area_store(window);
        }
    }

    /// Raise the page fault of a store of `length` bytes at `offset`.
    pub(super) fn check_area_is_writable(
        &mut self,
        area: &SaveArea,
        offset: u64,
        length: u64,
    ) -> Result<()> {
        if area.window.is_some() {
            return Ok(());
        }
        let address = self.segment_linear(area.address, offset);
        self.mmu
            .preflight_operand_write(address, length as usize, &self.sregs)
    }

    /// Raise the page fault of a load of `length` bytes at `offset`, at most one
    /// page.
    pub(super) fn check_area_is_readable(
        &mut self,
        area: &SaveArea,
        offset: u64,
        length: u64,
    ) -> Result<()> {
        if area.window.is_some() || length == 0 {
            return Ok(());
        }
        let first = self.segment_linear(area.address, offset);
        let last = self.segment_linear(area.address, offset + length - 1);
        self.mmu.translate(first, AccessType::Read, &self.sregs)?;
        if first >> 12 != last >> 12 {
            // The first byte that is missing.
            self.mmu
                .translate(last & !0xFFF, AccessType::Read, &self.sregs)?;
        }
        Ok(())
    }

    /// Read the quadwords at `offset`.
    #[inline]
    pub(super) fn read_area_words(
        &mut self,
        area: &SaveArea,
        offset: u64,
        words: &mut [u64],
    ) -> Result<()> {
        if area.read_words(offset, words) {
            return Ok(());
        }
        self.read_quadwords(self.segment_linear(area.address, offset), words)
    }

    /// Read the quadword at `offset`.
    #[inline]
    pub(super) fn read_area(&mut self, area: &SaveArea, offset: u64) -> Result<u64> {
        let mut words = [0];
        if area.read_words(offset, &mut words) {
            return Ok(words[0]);
        }
        self.read_mem64(self.segment_linear(area.address, offset))
    }

    /// Read the doubleword at `offset`.
    #[inline]
    pub(super) fn read_area_doubleword(&mut self, area: &SaveArea, offset: u64) -> Result<u32> {
        let Some(window) = &area.window else {
            return self.read_mem32(self.segment_linear(area.address, offset));
        };
        let mut bytes = [0; 4];
        // SAFETY: as in `SaveArea::read_words`.
        unsafe { window.read(area.offset_in_window(offset), &mut bytes) };
        Ok(u32::from_le_bytes(bytes))
    }

    /// Write the quadwords at `offset`.
    #[inline]
    pub(super) fn write_area_words(
        &mut self,
        area: &SaveArea,
        offset: u64,
        words: &[u64],
    ) -> Result<()> {
        if area.write_words(offset, words) {
            return Ok(());
        }
        self.write_quadwords(self.segment_linear(area.address, offset), words)
    }

    /// Write the quadword at `offset`.
    #[inline]
    pub(super) fn write_area(&mut self, area: &SaveArea, offset: u64, value: u64) -> Result<()> {
        if area.write_words(offset, &[value]) {
            return Ok(());
        }
        self.write_mem64(self.segment_linear(area.address, offset), value)
    }

    /// Write `parts`, each with its offset. The bytes between them keep their
    /// values.
    pub(super) fn write_area_parts(
        &mut self,
        area: &SaveArea,
        parts: &[(u64, &[u8])],
    ) -> Result<()> {
        for &(offset, bytes) in parts {
            match &area.window {
                // SAFETY: as in `SaveArea::write_words`.
                Some(window) => unsafe { window.write(area.offset_in_window(offset), bytes) },
                None => self.write_bytes(self.segment_linear(area.address, offset), bytes)?,
            }
        }
        Ok(())
    }
}
