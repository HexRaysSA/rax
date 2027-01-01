//! Loads and stores of two general-purpose registers or of two S registers.
//!
//! `FEAT_LSE2` makes such a pair one single-copy atomic access if all its bytes
//! are in 16 aligned ones. Other pairs are an access for each register. That is
//! the accessor `Mem` in
//! `docs/specifications/arm/pauth/shared_pseudocode-2025-12.xml`, which has two D
//! registers as two accesses in any case. An acquire or release applies to both
//! registers either way.

use std::sync::atomic::{Ordering, fence};

use rax_model_arm::common::cpu::{AccessType, ArmError};
use rax_model_arm::common::features::ArmFeatures;

use super::atomic::leaves_block;
use super::range::AlignedUnit;
use crate::aarch64::cpu::AArch64Cpu;

const WORD: usize = 4;
const DOUBLEWORD: usize = 8;
const QUADWORD: usize = 16;

/// The register at the lower address and the other one.
type Pair = (u64, u64);

impl AArch64Cpu {
    /// Whether a pair with `element` bytes in each register is one access.
    fn is_single_pair(&self, va: u64, element: usize) -> bool {
        self.config.features.contains(ArmFeatures::LSE2)
            && matches!(element, WORD | DOUBLEWORD)
            && !leaves_block(va, 2 * element)
            && !self.memory.is_big_endian()
    }

    /// Log an access to two registers of `element` bytes as one to each.
    pub(super) fn log_pair(&self, write: bool, va: u64, element: usize, pair: Pair) {
        self.log_value(write, va, element, pair.0);
        self.log_value(write, va.wrapping_add(element as u64), element, pair.1);
    }

    /// Load two registers of `element` bytes, which are 4 or 8, with the
    /// permissions of the current exception level or with those of EL0.
    pub(in crate::aarch64) fn read_pair(
        &self,
        va: u64,
        element: usize,
        privileged: bool,
    ) -> Result<Pair, ArmError> {
        if !self.is_single_pair(va, element) {
            let second = va.wrapping_add(element as u64);
            return Ok((
                self.read_data_value(va, element, privileged)?,
                self.read_data_value(second, element, privileged)?,
            ));
        }
        let pair = if element == WORD {
            let unit = AlignedUnit { va, width: element };
            let both = self.load_data_part(va, DOUBLEWORD, unit, privileged)?;
            (both & u64::from(u32::MAX), both >> 32)
        } else {
            self.load_quadword(va, privileged)?
        };
        self.log_pair(false, va, element, pair);
        Ok(pair)
    }

    /// Store the low `element` bytes of two registers; see [`Self::read_pair`].
    pub(in crate::aarch64) fn write_pair(
        &mut self,
        va: u64,
        element: usize,
        pair: Pair,
        privileged: bool,
    ) -> Result<(), ArmError> {
        if !self.is_single_pair(va, element) {
            let second = va.wrapping_add(element as u64);
            self.write_data_value(va, pair.0, element, privileged)?;
            return self.write_data_value(second, pair.1, element, privileged);
        }
        if element == WORD {
            let unit = AlignedUnit { va, width: element };
            let both = pair.0 & u64::from(u32::MAX) | pair.1 << 32;
            self.without_log(|cpu| cpu.write_data_part(va, both, DOUBLEWORD, unit, privileged))?;
        } else {
            self.store_quadword(va, pair, privileged)?;
        }
        self.log_pair(true, va, element, pair);
        Ok(())
    }

    /// Load the quadword at `va`, a multiple of 16.
    fn load_quadword(&self, va: u64, privileged: bool) -> Result<Pair, ArmError> {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        if self.tlb_serves_access(privileged) {
            if let Some(pair) = self.tlb_read_quadword(va) {
                return Ok(pair);
            }
            self.tlb_note_miss(va, false);
        }
        let (mapping, _) = self.translate_address_span(va, false, false, privileged)?;
        let pa = mapping.pa;
        self.check_tags(va, pa, QUADWORD, false)?;
        if !self.memory.has_single_quadword(pa) {
            let half = |offset| self.read_scalar(va + offset, pa + offset, DOUBLEWORD);
            return Ok((half(0)?, half(8)?));
        }
        let mut bytes = [0; QUADWORD];
        self.memory.read(pa, &mut bytes).map_err(|error| {
            self.physical_memory_error(error, va, pa, QUADWORD, AccessType::Read)
        })?;
        let block = u128::from_le_bytes(bytes);
        Ok((block as u64, (block >> 64) as u64))
    }

    /// Store the quadword at `va`, a multiple of 16.
    fn store_quadword(&mut self, va: u64, pair: Pair, privileged: bool) -> Result<(), ArmError> {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        if self.tlb_serves_access(privileged) {
            if self.tlb_write_quadword(va, pair) {
                return Ok(());
            }
            self.tlb_note_miss(va, true);
        }
        let (mapping, _) = self.translate_address_span(va, true, false, privileged)?;
        let pa = mapping.pa;
        self.check_tags(va, pa, QUADWORD, true)?;
        if !self.memory.has_single_quadword(pa) {
            self.write_scalar(va, pa, DOUBLEWORD, pair.0)?;
            return self.write_scalar(va + 8, pa + 8, DOUBLEWORD, pair.1);
        }
        let block = u128::from(pair.0) | u128::from(pair.1) << 64;
        self.memory
            .write(pa, &block.to_le_bytes())
            .map_err(|error| {
                self.physical_memory_error(error, va, pa, QUADWORD, AccessType::Write)
            })?;
        self.note_physical_write(pa, QUADWORD);
        Ok(())
    }

    /// Load two registers of `element` bytes with acquire semantics.
    pub(in crate::aarch64) fn read_ordered_pair(
        &self,
        va: u64,
        element: usize,
    ) -> Result<Pair, ArmError> {
        self.check_ordered_pair(va, element, AccessType::Read)?;
        if self.is_single_pair(va, element) {
            let pair = self.read_pair(va, element, self.current_el > 0)?;
            fence(Ordering::Acquire);
            return Ok(pair);
        }
        let first = self.read_ordered(va, element)?;
        let second = self.read_ordered(va.wrapping_add(element as u64), element)?;
        Ok((first, second))
    }

    /// Store two registers of `element` bytes with release semantics, the one at
    /// the higher address first if `descending` and if they are two accesses. A
    /// later load with acquire semantics stays behind both.
    pub(in crate::aarch64) fn write_ordered_pair(
        &mut self,
        va: u64,
        element: usize,
        pair: Pair,
        descending: bool,
    ) -> Result<(), ArmError> {
        self.check_ordered_pair(va, element, AccessType::Write)?;
        if self.is_single_pair(va, element) {
            fence(Ordering::Release);
            self.write_pair(va, element, pair, self.current_el > 0)?;
            fence(Ordering::SeqCst);
            return Ok(());
        }
        let mut stores = [(va, pair.0), (va.wrapping_add(element as u64), pair.1)];
        if descending {
            stores.reverse();
        }
        for (address, value) in stores {
            self.write_ordered(address, element, value)?;
        }
        Ok(())
    }
}
