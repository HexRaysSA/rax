//! Lookups in the fast TLB for one operand.
//!
//! Most operands have natural alignment and get a short test, which fails for all
//! others. They then get the complete one out of line.

use crate::abi::aarch64::{A64_FAST_TLB_BITS, A64FastTlbEntry};

use super::super::ResolvedTsoStrategy;
use super::asm::{Label, Logic};
use super::memory::{EffectiveAddress, HostAddress, PAGE_BITS, PAGE_MASK};
use super::{READ_TLB, RegionEmitter, S0, S1, S2, WRITE_TLB};

impl RegionEmitter<'_> {
    /// Translate an operand of `1 << size` bytes, or branch to `miss`. The
    /// result uses `S2` and one of `S0` and the guest register that holds the
    /// address. `S1` is free afterwards. The entry `recent` of the recent pages gets
    /// the page, for the instruction of `record`.
    pub(super) fn emit_complete_translation(
        &mut self,
        record: usize,
        address: &EffectiveAddress,
        size: u32,
        write: bool,
        recent: Option<usize>,
        miss: Label,
    ) -> HostAddress {
        match recent {
            Some(place) => self.emit_other_page(record, address, size, write, place, miss),
            None => self.emit_translation_with(address, size, write, miss, false),
        }
    }

    /// Like [`Self::emit_complete_translation`], which has to follow at `other` for an
    /// operand without natural alignment, and for one that is not in the page of
    /// the entry `recent`.
    pub(super) fn emit_likely_translation(
        &mut self,
        address: &EffectiveAddress,
        size: u32,
        write: bool,
        recent: Option<usize>,
        other: Label,
    ) -> HostAddress {
        match recent {
            Some(place) => self.emit_recent_translation(address, size, write, place, other),
            None => self.emit_translation_with(address, size, write, other, true),
        }
    }

    fn emit_translation_with(
        &mut self,
        address: &EffectiveAddress,
        size: u32,
        write: bool,
        miss: Label,
        only_aligned: bool,
    ) -> HostAddress {
        let linear = self.emit_address(address, S0);
        self.emit_entry(linear, write, S2);
        if size == 0 || only_aligned {
            // The operand does not cross into the next page. A tag has no bits
            // below the page number, so what is left of the address there tells
            // whether the operand is aligned. This keeps `S0`.
            let mask = PAGE_MASK | ((1 << size) - 1);
            self.asm.eor(true, S1, S1, linear);
            let encoded = self.asm.try_logic_imm(true, Logic::And, S1, S1, mask);
            debug_assert!(encoded);
            self.asm.cbnz(true, S1, miss);
            if let Some(slot) = self.expected_distance(address).filter(|_| !write) {
                self.emit_expected_distance(slot);
            }
            return HostAddress::sum(S2, linear);
        }
        let host = if linear == S0 {
            self.asm.add(true, S2, S2, S0);
            HostAddress::register(S2)
        } else {
            HostAddress::sum(S2, linear)
        };
        self.emit_page_test(linear, 1 << size, miss);
        host
    }

    /// Whether most operands of `1 << size` bytes get a shorter test than the
    /// complete one. With software TSO, the access tests the alignment itself.
    pub(super) fn tests_alignment_first(&self, size: u32) -> bool {
        let is_plain = matches!(
            self.options.tso,
            ResolvedTsoStrategy::Relaxed | ResolvedTsoStrategy::HardwareAppleTso
        );
        is_plain && size != 0
    }

    /// Load the entry for the page of a linear address, its tag to `S1`.
    pub(super) fn emit_entry(&mut self, linear: u8, write: bool, distance: u8) {
        let asm = &mut self.asm;
        let tlb = if write { WRITE_TLB } else { READ_TLB };
        let entry_shift = A64FastTlbEntry::SIZE.trailing_zeros();
        asm.ubfx(true, S1, linear, PAGE_BITS, A64_FAST_TLB_BITS);
        asm.addsub(true, false, false, S1, tlb, S1, entry_shift);
        asm.ldp(S1, distance, S1, 0);
    }

    /// Branch to `miss` unless `bytes` bytes from `linear` are in the page whose
    /// tag is in `S1`. `linear` can be `S0`, which this writes. It has the page if there
    /// is no branch.
    pub(super) fn emit_page_test(&mut self, linear: u8, bytes: u32, miss: Label) {
        let asm = &mut self.asm;
        // The entry describes the page of the first byte. Comparing it with the
        // page of the last byte also rejects operands that cross into the next
        // page, because that page has a different index.
        let mut last = linear;
        if bytes != 1 {
            let encoded = asm.try_addsub_imm(true, false, false, S0, linear, u64::from(bytes) - 1);
            debug_assert!(encoded);
            last = S0;
        }
        let encoded = asm.try_logic_imm(true, Logic::And, S0, last, PAGE_MASK);
        debug_assert!(encoded);
        asm.eor(true, S1, S1, S0);
        asm.cbnz(true, S1, miss);
    }
}
