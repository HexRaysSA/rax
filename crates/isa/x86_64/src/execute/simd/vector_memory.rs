//! Memory operands of vector moves and masked stores.
//!
//! A store larger than a quadword can fault on its second page. The Intel SDM
//! leaves open whether the part before the fault is visible (Vol. 3A, 10.1.1).
//! These stores check both pages first and then write everything or nothing, so
//! that the outcome does not depend on how an execution tier divides the store.
//! A masked store checks only its selected elements, because the others must
//! not fault.

use crate::cpu::X86_64Vcpu;
use rax_core::error::{MemoryAccessKind, Result};

/// Whether `length` bytes at `address` are in more than one page.
#[inline]
fn crosses_page(address: u64, length: usize) -> bool {
    (address & 0xFFF) + length as u64 > 0x1000
}

/// The bit of each `element_bytes`-wide element of `words` whose sign is set,
/// which is how the VEX masked moves select elements.
#[inline]
pub(crate) fn sign_mask(words: [u64; 4], length: usize, element_bytes: usize) -> u64 {
    let mut selected = 0;
    for element in 0..length / element_bytes {
        let last_byte = (element + 1) * element_bytes - 1;
        let sign = words[last_byte / 8] >> (last_byte % 8 * 8 + 7) & 1;
        selected |= sign << element;
    }
    selected
}

impl X86_64Vcpu {
    /// The low 256 bits of vector register `register`, one of the first 16.
    #[inline]
    pub(crate) fn ymm_words(&self, register: usize) -> [u64; 4] {
        let [low, middle] = self.regs.xmm[register];
        let [high, top] = self.regs.ymm_high[register];
        [low, middle, high, top]
    }

    /// Check that `length` bytes at `address` can be written.
    #[inline]
    pub(crate) fn preflight_vector_store(&mut self, address: u64, length: usize) -> Result<()> {
        self.mmu
            .preflight_operand_write(address, length, &self.sregs)
    }

    /// Raise #AC for a memory operand of `length` bytes if alignment checks are
    /// enabled. They apply to operands of 2, 4 and 8 bytes (Intel SDM Vol. 1,
    /// Table 14-21 and 15.7). Compressed elements can have any length, also none.
    #[inline(always)]
    pub(crate) fn check_operand_alignment(
        &self,
        address: u64,
        length: usize,
        access: MemoryAccessKind,
    ) -> Result<()> {
        if !matches!(length, 2 | 4 | 8) {
            return Ok(());
        }
        self.check_alignment(address, length as u8, access)
    }

    /// Read `N` quadwords. The caller changes its destination register only
    /// after all of them arrived.
    #[inline]
    pub(crate) fn load_words<const N: usize>(&mut self, address: u64) -> Result<[u64; N]> {
        self.check_operand_alignment(address, N * 8, MemoryAccessKind::Read)?;
        let mut words = [0; N];
        for (index, word) in words.iter_mut().enumerate() {
            *word = self.read_mem_part(self.segment_linear(address, index as u64 * 8), 8)?;
        }
        Ok(words)
    }

    /// Read the 128 bits at `address` as their low and high quadword.
    #[inline]
    pub(crate) fn load_xmm(&mut self, address: u64) -> Result<(u64, u64)> {
        let [low, high] = self.load_words(address)?;
        Ok((low, high))
    }

    /// Read bits 128 to 255 of the 256-bit operand at `address` as their low and
    /// high quadword.
    #[inline]
    pub(crate) fn load_ymm_high(&mut self, address: u64) -> Result<(u64, u64)> {
        self.load_xmm(self.segment_linear(address, 16))
    }

    /// Read the 128 bits at `address`, or 256 bits if `vex_l` is set. The upper
    /// half of 128 bits is zero.
    #[inline]
    pub(crate) fn load_ymm(&mut self, address: u64, vex_l: u8) -> Result<[u64; 4]> {
        if vex_l != 0 {
            return self.load_words(address);
        }
        let [low, high] = self.load_words(address)?;
        Ok([low, high, 0, 0])
    }

    /// [`Self::load_ymm`] as doublewords.
    #[inline]
    pub(crate) fn load_dwords(&mut self, address: u64, vex_l: u8) -> Result<[u32; 8]> {
        let words = self.load_ymm(address, vex_l)?;
        Ok(std::array::from_fn(|index| {
            (words[index / 2] >> (index % 2 * 32)) as u32
        }))
    }

    /// Read the low `length` bytes of a 128-bit operand, 2, 4, 8 or 16. The
    /// others are zero.
    #[inline]
    pub(crate) fn load_part_of_xmm(&mut self, address: u64, length: usize) -> Result<[u64; 2]> {
        if length == 16 {
            return self.load_words(address);
        }
        Ok([self.read_mem(address, length as u8)?, 0])
    }

    /// Replace the low 256 bits of vector register `register`, one of the first
    /// 16.
    #[inline]
    pub(crate) fn set_ymm_words(&mut self, register: usize, words: [u64; 4]) {
        let [low, middle, high, top] = words;
        self.regs.xmm[register] = [low, middle];
        self.regs.ymm_high[register] = [high, top];
    }

    /// Write all of `words`, or nothing when a page of the operand faults.
    #[inline]
    pub(crate) fn store_words<const N: usize>(
        &mut self,
        address: u64,
        words: [u64; N],
    ) -> Result<()> {
        self.check_operand_alignment(address, N * 8, MemoryAccessKind::Write)?;
        if crosses_page(address, N * 8) {
            self.preflight_vector_store(address, N * 8)?;
        }
        for (index, word) in words.into_iter().enumerate() {
            self.write_mem_part(self.segment_linear(address, index as u64 * 8), word, 8)?;
        }
        Ok(())
    }

    /// Write the elements of `data` whose bit in `selected` is set, or nothing
    /// when one of them faults. The other elements are neither written nor
    /// checked.
    pub(crate) fn store_elements(
        &mut self,
        address: u64,
        element_bytes: usize,
        selected: u64,
        data: &[u8],
    ) -> Result<()> {
        self.check_operand_alignment(address, data.len(), MemoryAccessKind::Write)?;
        let (element_bytes, selected) = widest_elements(element_bytes, selected, data.len());
        if crosses_page(address, data.len()) {
            for element in selected_elements(selected, data.len() / element_bytes) {
                let offset = (element * element_bytes) as u64;
                self.preflight_vector_store(self.segment_linear(address, offset), element_bytes)?;
            }
        }
        for element in selected_elements(selected, data.len() / element_bytes) {
            let start = element * element_bytes;
            let mut bytes = [0; 8];
            bytes[..element_bytes].copy_from_slice(&data[start..start + element_bytes]);
            self.write_mem_part(
                self.segment_linear(address, start as u64),
                u64::from_le_bytes(bytes),
                element_bytes as u8,
            )?;
        }
        Ok(())
    }
}

/// Quadwords instead of the elements when all of them are selected, which
/// needs fewer accesses, and otherwise the elements themselves. Returns the
/// element size and the selection.
#[inline]
pub(crate) fn widest_elements(element_bytes: usize, selected: u64, length: usize) -> (usize, u64) {
    let all = u64::MAX >> (64 - length / element_bytes).min(63);
    if length % 8 == 0 && selected & all == all {
        (8, u64::MAX)
    } else {
        (element_bytes, selected)
    }
}

/// The numbers of the set bits of `selected` below `count`.
fn selected_elements(selected: u64, count: usize) -> impl Iterator<Item = usize> {
    (0..count).filter(move |element| selected >> element & 1 != 0)
}

#[cfg(test)]
mod tests {
    use super::{sign_mask, widest_elements};

    #[test]
    fn only_a_complete_selection_becomes_quadwords() {
        assert_eq!(widest_elements(1, u64::MAX, 64), (8, u64::MAX));
        assert_eq!(widest_elements(4, 0b1111, 16), (8, u64::MAX));
        assert_eq!(widest_elements(4, 0b0111, 16), (4, 0b0111));
        assert_eq!(widest_elements(1, u64::MAX >> 1, 64), (1, u64::MAX >> 1));
        // 4 bytes, and no element at all.
        assert_eq!(widest_elements(2, 0b11, 4), (2, 0b11));
        assert_eq!(widest_elements(4, 0, 0), (4, 0));
    }

    #[test]
    fn the_sign_of_each_element_selects_it() {
        let words = [
            0x8000_0000_7FFF_FFFF,
            0x0000_0000_8000_0000,
            0xFFFF_FFFF_FFFF_FFFF,
            0x8000_0000_0000_0000,
        ];

        assert_eq!(sign_mask(words, 16, 4), 0b0110);
        assert_eq!(sign_mask(words, 32, 4), 0b1011_0110);
        assert_eq!(sign_mask(words, 16, 8), 0b01);
        assert_eq!(sign_mask(words, 32, 8), 0b1101);
        // The bytes FF, FF, FF, 7F, 00, 00, 00, 80.
        assert_eq!(sign_mask(words, 8, 1), 0b1000_0111);
    }
}
