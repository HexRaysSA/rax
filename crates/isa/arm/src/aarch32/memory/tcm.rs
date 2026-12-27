//! ARM926EJ-S Tightly Coupled Memory (`DTCM` and `ITCM`) controller
//! (`ARM DDI 0198E` §2.3.10 & Chapter 4).
//!
//! Models the CP15 `c9, c1, 0` (DTCM Region Register) and `c9, c1, 1`
//! (ITCM Region Register) along with lazily allocated SRAM backing:
//! - Bits `[31:12]`: physical/MVA base address (aligned to the configured TCM size).
//! - Bits `[5:2]`: read-only size encoding (`0b0011` = 4 KiB .. `0b1011` = 1 MiB;
//!   defaults to `0b0110` = 32 KiB per typical ARM926EJ-S macrocell synthesis).
//! - Bit `[0]`: enable (`1` = active, `0` = disabled; ITCM resets disabled unless
//!   `INITRAM` strap is selected, DTCM resets disabled).
//!
//! Priority rules (`ARM DDI 0198E` §4.2):
//! - Instruction fetches inspect ITCM only (never DTCM).
//! - Data loads/stores inspect DTCM first, then ITCM (so code/literal pools in
//!   enabled ITCM are readable/writable as data unless shadowed by DTCM).

use serde::{Deserialize, Serialize};

/// Default synthesized TCM size code: `0b0110` = 32 KiB (`4 KiB << (6 - 3)`).
pub const DEFAULT_TCM_SIZE_CODE: u8 = 0b0110;

/// Decode an ARM926EJ-S TCM `Size[5:2]` field into bytes (`ARM DDI 0198E` Table 2-15).
#[inline]
pub const fn tcm_size_bytes(size_code: u8) -> usize {
    match size_code & 0xF {
        0b0000 => 0,
        0b0011 => 4 * 1024,
        0b0100 => 8 * 1024,
        0b0101 => 16 * 1024,
        0b0110 => 32 * 1024,
        0b0111 => 64 * 1024,
        0b1000 => 128 * 1024,
        0b1001 => 256 * 1024,
        0b1010 => 512 * 1024,
        0b1011 => 1024 * 1024,
        _ => 0,
    }
}

/// A count that is no part of the state, so that all counts are equal.
#[derive(Clone, Copy, Debug, Default)]
struct WriteCount(u64);

impl PartialEq for WriteCount {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for WriteCount {}

/// Single ARM926EJ-S TCM bank (`DTCM` or `ITCM`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TcmBank {
    /// Base address masked to `!(size_bytes - 1)`.
    base: u32,
    /// Synthesized read-only size code (`0b0011..=0b1011`, or `0` if absent).
    size_code: u8,
    /// Region enable bit (`bit 0` of `CP15 c9, c1, 0/1`).
    enabled: bool,
    /// Backing SRAM bytes; allocated lazily on first enable/write.
    sram: Vec<u8>,
    /// Calls of [`Self::try_write`] that hit the bank.
    #[serde(skip)]
    writes: WriteCount,
}

impl Default for TcmBank {
    fn default() -> Self {
        Self::with_size_code(DEFAULT_TCM_SIZE_CODE)
    }
}

impl TcmBank {
    /// Create a TCM bank with the specified synthesized `size_code` (`0b0011..=0b1011`).
    pub const fn with_size_code(size_code: u8) -> Self {
        Self {
            base: 0,
            size_code: size_code & 0xF,
            enabled: false,
            sram: Vec::new(),
            writes: WriteCount(0),
        }
    }

    /// Returns `true` when this bank holds its power-on reset state (disabled, base 0, no SRAM).
    pub fn is_reset_default(&self) -> bool {
        self.base == 0
            && self.size_code == DEFAULT_TCM_SIZE_CODE
            && !self.enabled
            && self.sram.is_empty()
    }

    /// Configured capacity of this TCM bank in bytes.
    #[inline]
    pub const fn size_bytes(&self) -> usize {
        tcm_size_bytes(self.size_code)
    }

    /// Whether this TCM bank is currently enabled.
    #[inline]
    pub const fn is_enabled(&self) -> bool {
        self.enabled && self.size_bytes() != 0
    }

    /// Base address of this TCM bank.
    #[inline]
    pub const fn base(&self) -> u32 {
        self.base
    }

    /// Read the architectural `CP15 c9, c1, 0/1` TCM Region Register value.
    #[inline]
    pub const fn read_region_reg(&self) -> u32 {
        self.base | ((self.size_code as u32) << 2) | (self.enabled as u32)
    }

    /// Write the architectural `CP15 c9, c1, 0/1` TCM Region Register value.
    ///
    /// Per `ARM DDI 0198E` §2.3.10, `Size[5:2]` is read-only hardware configuration,
    /// `Base` is aligned to the TCM size boundary (at least 4 KiB), and bit 0 enables
    /// the TCM bank.
    pub fn write_region_reg(&mut self, value: u32) {
        let cap = self.size_bytes();
        if cap == 0 {
            self.base = 0;
            self.enabled = false;
            return;
        }
        let align_mask = !((cap as u32) - 1) & 0xFFFF_F000;
        self.base = value & align_mask;
        self.enabled = (value & 1) != 0;
        if self.enabled && self.sram.len() != cap {
            self.sram.resize(cap, 0);
        }
    }

    /// Check whether `mva..mva + len` falls completely inside this enabled TCM bank,
    /// returning the byte offset within the bank if so.
    #[inline]
    pub fn offset_of(&self, mva: u32, len: usize) -> Option<usize> {
        if !self.is_enabled() || len == 0 {
            return None;
        }
        let cap = self.size_bytes();
        let offset = mva.checked_sub(self.base)? as usize;
        let end = offset.checked_add(len)?;
        (end <= cap).then_some(offset)
    }

    /// Read `buf` from TCM SRAM if `mva..mva + buf.len()` hits this bank.
    pub fn try_read(&self, mva: u32, buf: &mut [u8]) -> bool {
        let Some(offset) = self.offset_of(mva, buf.len()) else {
            return false;
        };
        if self.sram.len() >= offset + buf.len() {
            buf.copy_from_slice(&self.sram[offset..offset + buf.len()]);
        } else {
            buf.fill(0);
        }
        true
    }

    /// Write `data` into TCM SRAM if `mva..mva + data.len()` hits this bank.
    pub fn try_write(&mut self, mva: u32, data: &[u8]) -> bool {
        let Some(offset) = self.offset_of(mva, data.len()) else {
            return false;
        };
        let cap = self.size_bytes();
        if self.sram.len() != cap {
            self.sram.resize(cap, 0);
        }
        self.sram[offset..offset + data.len()].copy_from_slice(data);
        self.writes.0 = self.writes.0.wrapping_add(1);
        true
    }

    /// The host address of the 4 KiB page that contains `mva`, with its
    /// offset in the bank. It is valid until [`Self::sram_address`] changes.
    pub(crate) fn host_page(&mut self, mva: u32) -> Option<(u32, *mut u8)> {
        const PAGE_SIZE: usize = 0x1000;

        let page = mva & !(PAGE_SIZE as u32 - 1);
        let offset = self.offset_of(page, PAGE_SIZE)?;
        if self.sram.len() < offset + PAGE_SIZE {
            return None;
        }
        // The pointer of the vector itself stays valid when others borrow
        // the bytes later.
        let host = self.sram.as_mut_ptr().wrapping_add(offset);
        Some((offset as u32, host))
    }

    /// The host address of the bank, or an address without memory if it has
    /// none.
    fn sram_address(&self) -> usize {
        self.sram.as_ptr() as usize
    }
}

/// Combined ARM926EJ-S DTCM + ITCM subsystem + CP15 `c9, c0, 0/1` cache lockdown shadow.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TcmState {
    pub dtcm: TcmBank,
    pub itcm: TcmBank,
    /// CP15 `c9, c0, 0`: Data Cache Lockdown Register shadow.
    pub dcache_lockdown: u32,
    /// CP15 `c9, c0, 1`: Instruction Cache Lockdown Register shadow.
    pub icache_lockdown: u32,
}

impl TcmState {
    pub fn is_reset_default(&self) -> bool {
        self.dtcm.is_reset_default()
            && self.itcm.is_reset_default()
            && self.dcache_lockdown == 0
            && self.icache_lockdown == 0
    }

    /// Try to service an instruction fetch from ITCM (`ARM DDI 0198E` §4.2: fetches never read DTCM).
    #[inline]
    pub fn try_fetch(&self, mva: u32, buf: &mut [u8]) -> bool {
        self.itcm.try_read(mva, buf)
    }

    /// Try to service a data read (DTCM has priority over ITCM when overlapping).
    #[inline]
    pub fn try_read_data(&self, mva: u32, buf: &mut [u8]) -> bool {
        self.dtcm.try_read(mva, buf) || self.itcm.try_read(mva, buf)
    }

    pub fn contains_data(&self, mva: u32, len: usize) -> bool {
        self.dtcm.offset_of(mva, len).is_some() || self.itcm.offset_of(mva, len).is_some()
    }

    /// Try to service a data write (DTCM has priority over ITCM when overlapping).
    #[inline]
    pub fn try_write_data(&mut self, mva: u32, data: &[u8]) -> bool {
        self.dtcm.try_write(mva, data) || self.itcm.try_write(mva, data)
    }

    /// Counts the calls of [`Self::try_write_data`] that hit a bank. The
    /// count does not belong to the state and starts anew in a copy that was
    /// serialized.
    pub fn writes(&self) -> u64 {
        self.dtcm.writes.0.wrapping_add(self.itcm.writes.0)
    }

    /// The host addresses of the banks. While they stay the same, the banks
    /// have the same memory.
    pub fn sram_addresses(&self) -> [usize; 2] {
        [&self.dtcm, &self.itcm].map(TcmBank::sram_address)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tcm_region_register_preserves_size_aligns_base_and_prioritizes_dtcm_over_itcm() {
        let mut tcm = TcmState::default();
        assert!(tcm.is_reset_default());
        // Default size code 0b0110 = 32 KiB -> read_region_reg() == 0x18.
        assert_eq!(tcm.dtcm.read_region_reg(), 0x0000_0018);
        assert_eq!(tcm.itcm.read_region_reg(), 0x0000_0018);

        // Enable ITCM at 0x2000_0000 (attempting to overwrite read-only size bits and unaligned 0x1000).
        tcm.itcm.write_region_reg(0x2000_10FF);
        assert_eq!(tcm.itcm.base(), 0x2000_0000);
        assert_eq!(tcm.itcm.read_region_reg(), 0x2000_0019);
        assert!(!tcm.is_reset_default());

        // Write instruction word into ITCM via data path and fetch it back.
        assert!(tcm.try_write_data(0x2000_0000, &0xE1A0_0000u32.to_le_bytes()));
        let mut fetched = [0u8; 4];
        assert!(tcm.try_fetch(0x2000_0000, &mut fetched));
        assert_eq!(u32::from_le_bytes(fetched), 0xE1A0_0000);

        // Map DTCM overlapping at 0x2000_0000: data accesses hit DTCM, instruction fetches still hit ITCM!
        tcm.dtcm.write_region_reg(0x2000_0001);
        assert!(tcm.try_write_data(0x2000_0000, &0xDEAD_BEEFu32.to_le_bytes()));
        let mut data_word = [0u8; 4];
        assert!(tcm.try_read_data(0x2000_0000, &mut data_word));
        assert_eq!(u32::from_le_bytes(data_word), 0xDEAD_BEEF);

        let mut itcm_word = [0u8; 4];
        assert!(tcm.try_fetch(0x2000_0000, &mut itcm_word));
        assert_eq!(u32::from_le_bytes(itcm_word), 0xE1A0_0000);
    }
}
