//! What generated code needs to enter a privilege mode or an address space.
//!
//! The runtime keeps a table with one entry for each recent value of `satp`. An
//! entry has everything that depends on the page tables: the fast TLBs of both
//! modes that translate addresses, and the contexts of their code. Generated
//! code then changes the mode or the address space with a few loads.
//!
//! The fields of an entry depend only on `satp`, on SUM and on MXR, so generated
//! code reads them and never writes them.

use std::mem::offset_of;

/// Number of entries (`2^6 = 64`) in the table of address spaces.
pub const RV_SPACE_BITS: u32 = 6;
pub const RV_SPACES: usize = 1 << RV_SPACE_BITS;
/// Position of the address space identifier in `satp` of an RV64 hart.
pub const RV_ASID_SHIFT: u32 = 44;
pub const RV_ASID_MASK: u64 = 0xffff;

/// Values of the fields of
/// [`RiscVGuestRegs`](super::registers::RiscVGuestRegs) with the same names in a
/// privilege mode.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RiscVModeFields {
    pub read_tlb_ptr: u64,
    pub write_tlb_ptr: u64,
    /// The TLBs for the other value of SUM, which matter in supervisor mode
    /// only.
    pub other_read_tlb_ptr: u64,
    pub other_write_tlb_ptr: u64,
    pub chain_context: u64,
}

/// Entry of the table of address spaces.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RvAddressSpace {
    /// Value of `satp`, or [`Self::UNKNOWN`].
    pub satp: u64,
    /// SUM and MXR in `mstatus` for which the other fields are right, or
    /// [`Self::UNKNOWN`]. The fields of user mode do not depend on SUM.
    pub access: u64,
    pub user: RiscVModeFields,
    pub supervisor: RiscVModeFields,
}

/// A table without address spaces, for a hart whose runtime changes them.
pub static NO_ADDRESS_SPACES: [RvAddressSpace; RV_SPACES] = [RvAddressSpace::INVALID; RV_SPACES];

impl RvAddressSpace {
    /// Not a value of `satp`, because its mode is reserved, and not one of
    /// `access`.
    pub const UNKNOWN: u64 = u64::MAX;
    /// An entry that no value of `satp` and no rules of access match.
    pub const INVALID: Self = Self {
        satp: Self::UNKNOWN,
        access: Self::UNKNOWN,
        user: RiscVModeFields {
            read_tlb_ptr: 0,
            write_tlb_ptr: 0,
            other_read_tlb_ptr: 0,
            other_write_tlb_ptr: 0,
            chain_context: 0,
        },
        supervisor: RiscVModeFields {
            read_tlb_ptr: 0,
            write_tlb_ptr: 0,
            other_read_tlb_ptr: 0,
            other_write_tlb_ptr: 0,
            chain_context: 0,
        },
    };

    pub const SATP_OFFSET: i32 = offset_of!(Self, satp) as i32;
    pub const ACCESS_OFFSET: i32 = offset_of!(Self, access) as i32;
    pub const USER_OFFSET: i32 = offset_of!(Self, user) as i32;
    pub const SUPERVISOR_OFFSET: i32 = offset_of!(Self, supervisor) as i32;

    /// Position of the only entry for `satp`. It is the low part of the
    /// identifier, because kernels number their address spaces. Without an
    /// identifier it is that of the page number of the root table.
    #[inline]
    pub const fn index(satp: u64) -> usize {
        let asid = satp >> RV_ASID_SHIFT & RV_ASID_MASK;
        let number = if asid != 0 { asid } else { satp };
        (number & (RV_SPACES as u64 - 1)) as usize
    }
}

/// Kind of a chain context in its low bits: how the hart finds instructions.
pub const RV_CONTEXT_KINDS: u64 = 4;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn address_space_layout_and_index() {
        assert_eq!(size_of::<RiscVModeFields>(), 40);
        assert_eq!(offset_of!(RiscVModeFields, chain_context), 32);
        assert_eq!(size_of::<RvAddressSpace>(), 128);
        assert_eq!(RvAddressSpace::SATP_OFFSET, 0);
        assert_eq!(RvAddressSpace::ACCESS_OFFSET, 8);
        assert_eq!(RvAddressSpace::USER_OFFSET, 16);
        assert_eq!(RvAddressSpace::SUPERVISOR_OFFSET, 56);
        let satp = |asid: u64, table: u64| 8 << 60 | asid << RV_ASID_SHIFT | table;
        assert_eq!(RvAddressSpace::index(satp(3, 0x8_0005)), 3);
        assert_eq!(RvAddressSpace::index(satp(0, 0x8_0005)), 5);
        assert_eq!(RvAddressSpace::index(satp(0x41, 0x8_0002)), 1);
        assert_eq!(RvAddressSpace::index(satp(0x40, 0x8_0002)), 0);
        assert_eq!(RvAddressSpace::index(0), 0);
    }
}
