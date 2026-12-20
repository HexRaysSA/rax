//! RISC-V state, helper operations and fast address translation.

pub mod helpers;
pub mod registers;

/// Number of entries (`2^10 = 1024`) in the direct-mapped RISC-V fast TLB.
pub const RV_FAST_TLB_BITS: u32 = 10;
pub const RV_FAST_TLB_SIZE: usize = 1 << RV_FAST_TLB_BITS;
pub const RV_FAST_TLB_MASK: u64 = (RV_FAST_TLB_SIZE as u64) - 1;

/// One 16-byte direct-mapped RISC-V fast-TLB entry (`host_ptr = va + host_addend`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RvFastTlbEntry {
    pub vpage_tag: u64,
    pub host_addend: u64,
}

impl RvFastTlbEntry {
    pub const INVALID: Self = Self {
        vpage_tag: u64::MAX,
        host_addend: 0,
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn fast_tlb_entry_layout() {
        assert_eq!(size_of::<RvFastTlbEntry>(), 16);
        assert_eq!(offset_of!(RvFastTlbEntry, vpage_tag), 0);
        assert_eq!(offset_of!(RvFastTlbEntry, host_addend), 8);
        assert_eq!(RV_FAST_TLB_SIZE, 1024);
        assert_eq!(RV_FAST_TLB_MASK, 0x3ff);
    }
}
