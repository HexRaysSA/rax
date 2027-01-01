//! RISC-V state, helper operations and fast address translation.

pub mod address_space;
pub mod helpers;
pub mod registers;

use super::recent_pages::RecentPagesTable;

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

/// A fast TLB for native code that looks at recent pages first.
pub type RvFastTlbTable = RecentPagesTable<[RvFastTlbEntry; RV_FAST_TLB_SIZE]>;

/// Sticky exception flags in MXCSR.
pub const MXCSR_FLAGS: u32 = 0x3f;

/// `fflags` for the sticky exception flags of an x86-64 host. MXCSR has invalid
/// in bit 0, then denormal operand, divide by zero, overflow, underflow and
/// inexact. RISC-V has no flag for denormal operands and orders the others from
/// inexact in bit 0 to invalid in bit 4.
pub const fn fflags_of_mxcsr(mxcsr: u32) -> u8 {
    let invalid = (mxcsr & 1) << 4;
    let divide_by_zero = (mxcsr >> 2 & 1) << 3;
    let overflow = (mxcsr >> 3 & 1) << 2;
    let underflow = (mxcsr >> 4 & 1) << 1;
    let inexact = mxcsr >> 5 & 1;
    (invalid | divide_by_zero | overflow | underflow | inexact) as u8
}

/// The callout ended native execution: the callback published `pc` and
/// `exit_reason`, and `retired_count` excludes the instruction unless the
/// callback added it.
pub const RV_CALLOUT_LEAVE: u64 = 0;
/// The instruction completed and execution continues at the next instruction.
/// Native code counts it as retired.
pub const RV_CALLOUT_NEXT: u64 = 1;
/// The instruction completed at another PC or changed the execution context.
/// The callback published `pc`, cleared `exit_reason` and counted the
/// instruction, so the exit may enter the next region directly.
pub const RV_CALLOUT_CHAIN: u64 = 2;

/// Number of positions (`2^12 = 4096`) that the PC and the context select in the
/// table of regions a chained exit can enter. The position is the exclusive or
/// of bits 12:1 of the PC and the bits of the context from
/// [`RV_CHAIN_INDEX_SHIFT`] on.
pub const RV_CHAIN_BITS: u32 = 12;
/// Lowest of the bits of a context that change the position of its regions.
/// Address spaces whose programs have the same addresses then keep their
/// regions apart.
pub const RV_CHAIN_INDEX_SHIFT: u32 = u64::BITS - RV_CHAIN_BITS;
pub const RV_CHAIN_SIZE: usize = 1 << RV_CHAIN_BITS;
pub const RV_CHAIN_MASK: u64 = (RV_CHAIN_SIZE as u64) - 1;
/// Length of that table. An exit searches the entry at the position of its PC
/// and the next one, so the last position has a neighbor as well.
pub const RV_CHAIN_ENTRIES: usize = RV_CHAIN_SIZE + 1;

/// One 32-byte entry of the region table searched by chained exits.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RvChainEntry {
    /// Guest PC of the region entry.
    pub pc: u64,
    /// [`registers::RiscVGuestRegs::chain_context`] the entry is valid for, or
    /// [`registers::RiscVGuestRegs::global_context`] with the kind of a context.
    pub context: u64,
    /// Host address of the first byte of the region's code. A chained exit
    /// continues there; the function for the runtime is at the entry offset.
    pub code: u64,
    /// Value stored in [`registers::RiscVGuestRegs::region_token`].
    pub region: u64,
}

impl RvChainEntry {
    /// An entry no exit matches: context 0 is never in force.
    pub const INVALID: Self = Self {
        pc: u64::MAX,
        context: 0,
        code: 0,
        region: 0,
    };

    /// First of the two table entries that can hold the region at `pc` for
    /// `context`.
    #[inline]
    pub const fn index(pc: u64, context: u64) -> usize {
        (((pc >> 1) ^ (context >> RV_CHAIN_INDEX_SHIFT)) & RV_CHAIN_MASK) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn chain_entry_layout_and_index() {
        assert_eq!(size_of::<RvChainEntry>(), 32);
        assert_eq!(offset_of!(RvChainEntry, pc), 0);
        assert_eq!(offset_of!(RvChainEntry, context), 8);
        assert_eq!(offset_of!(RvChainEntry, code), 16);
        assert_eq!(offset_of!(RvChainEntry, region), 24);
        assert_eq!(RvChainEntry::index(0x8000_0002, 7), 1);
        assert_eq!(RvChainEntry::index(0x8000_1fff, 0), 0xfff);
        assert_eq!(RvChainEntry::index(0x8000_2002, 0), 1);
        assert_eq!(RvChainEntry::index(0x8000_1fff, 0x8030 << 48), 0x7fc);
        assert_eq!(RV_CHAIN_ENTRIES, 4097);
    }

    #[test]
    fn mxcsr_flags_become_fflags() {
        // Intel SDM volume 1, figure 10-3, and the RISC-V floating-point
        // chapter, table of accrued exception flags.
        for (mxcsr, fflags) in [
            (1, 0x10),
            (2, 0),
            (4, 0x08),
            (8, 0x04),
            (0x10, 0x02),
            (0x20, 0x01),
            (0x1f80, 0),
            (0x7fbf, 0x1f),
        ] {
            assert_eq!(fflags_of_mxcsr(mxcsr), fflags, "{mxcsr:#x}");
        }
    }

    #[test]
    fn fast_tlb_entry_layout() {
        assert_eq!(size_of::<RvFastTlbEntry>(), 16);
        assert_eq!(offset_of!(RvFastTlbEntry, vpage_tag), 0);
        assert_eq!(offset_of!(RvFastTlbEntry, host_addend), 8);
        assert_eq!(RV_FAST_TLB_SIZE, 1024);
        assert_eq!(RV_FAST_TLB_MASK, 0x3ff);
    }
}
