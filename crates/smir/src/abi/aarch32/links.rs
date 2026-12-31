//! How native AArch32 code changes the mode and the address translation.
//!
//! Each pair of a CPU configuration and a state of the translation has its own
//! tables. An [`A32StateLink`] leads from the tables of one pair to those of
//! another, for a change that native code makes: an exception entry, an
//! exception return, or a write of a CP15 register that selects translations.
//! The runtime makes a link after it has executed such a change itself.

use core::mem::offset_of;

use super::region::{A32JumpTable, A32TranslationTable};

/// Sets of two entries in an [`A32LinkTable`].
pub const A32_LINK_SETS: usize = 64;

/// What a link is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum A32Change {
    /// The status that an exception entry or return gives the CPU. The value is
    /// its bits [`A32_LINKED_STATUS`].
    Mode = 0,
    /// The value of the DACR.
    DomainAccess = 1,
    /// The value of TTBR0.
    TranslationTable = 2,
    /// The value of CONTEXTIDR.
    ContextId = 3,
}

/// CPSR.M and CPSR.E, and the bits that no link has: J and IL.
pub const A32_LINKED_STATUS: u32 = 0x0110_021f;

/// The CPSR bits in [`A32NativeState::status`](super::region::A32NativeState):
/// SSBS, PAN, DIT, E, A, I, F and M.
pub const A32_NATIVE_STATUS: u32 = 0x00e0_03df;

/// The tables of the state that a change leads to.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct A32StateLink {
    /// [`Self::key`], or [`u64::MAX`] when the entry is empty.
    pub key: u64,
    pub read_table: *const A32TranslationTable,
    pub write_table: *const A32TranslationTable,
    pub jump_table: *const A32JumpTable,
    pub exclusive_table: *const A32TranslationTable,
    pub user_tables: [*const A32TranslationTable; 2],
    /// The new state as the origin of further changes.
    pub origin: u32,
    pub reserved: u32,
}

impl A32StateLink {
    pub const EMPTY: Self = A32StateLink {
        key: u64::MAX,
        read_table: core::ptr::null(),
        write_table: core::ptr::null(),
        jump_table: core::ptr::null(),
        exclusive_table: core::ptr::null(),
        user_tables: [core::ptr::null(); 2],
        origin: 0,
        reserved: 0,
    };

    pub const READ_TABLE_OFFSET: u32 = offset_of!(Self, read_table) as u32;
    pub const JUMP_TABLE_OFFSET: u32 = offset_of!(Self, jump_table) as u32;
    pub const USER_TABLES_OFFSET: u32 = offset_of!(Self, user_tables) as u32;
    pub const ORIGIN_OFFSET: u32 = offset_of!(Self, origin) as u32;

    /// The key of the link for `change` to `value`. `origin` is that of the
    /// state before it. Its two low bits are zero.
    pub fn key(origin: u32, change: A32Change, value: u32) -> u64 {
        u64::from(origin | change as u32) << 32 | u64::from(value)
    }
}

/// 2^32 divided by the golden ratio.
pub const A32_LINK_FACTOR: u32 = 0x9e37_79b9;
/// The upper half of a key is shifted by this before it is added to the lower
/// one, so that the modes of two states with successive origins do not meet.
pub const A32_LINK_SHIFT: u32 = 5;

/// A table of links, two of which have the same hash.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct A32LinkTable {
    pub sets: [[A32StateLink; 2]; A32_LINK_SETS],
}

impl A32LinkTable {
    pub const EMPTY: Self = A32LinkTable {
        sets: [[A32StateLink::EMPTY; 2]; A32_LINK_SETS],
    };

    /// The set of a key: the top bits of the sum of its halves times
    /// [`A32_LINK_FACTOR`].
    pub fn set(key: u64) -> usize {
        let upper = ((key >> 32) as u32) << A32_LINK_SHIFT;
        let sum = (key as u32).wrapping_add(upper);
        (sum.wrapping_mul(A32_LINK_FACTOR) >> (u32::BITS - A32_LINK_SETS.ilog2())) as usize
    }
}

/// SP, LR and SPSR of a mode.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct A32Bank {
    pub sp: u32,
    pub lr: u32,
    pub status: u32,
    pub reserved: u32,
}

impl A32Bank {
    pub const STATUS_OFFSET: u32 = offset_of!(Self, status) as u32;
}

/// Native code has changed the mode, so the banks and the status of the CPU
/// are not current.
pub const A32_CHANGED_MODE: u32 = 1;
/// Native code has returned from an exception, which sets the event register.
pub const A32_CHANGED_EVENT: u32 = 2;
/// Native code has changed a CP15 register that selects translations. The
/// register itself is current.
pub const A32_CHANGED_TRANSLATION: u32 = 4;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn link_layout_is_stable() {
        assert_eq!(size_of::<A32StateLink>(), 64);
        assert_eq!(A32StateLink::READ_TABLE_OFFSET, 8);
        assert_eq!(A32StateLink::JUMP_TABLE_OFFSET, 24);
        assert_eq!(A32StateLink::USER_TABLES_OFFSET, 40);
        assert_eq!(A32StateLink::ORIGIN_OFFSET, 56);
        assert_eq!(size_of::<A32Bank>(), 16);
        assert_eq!(A32Bank::STATUS_OFFSET, 8);
    }

    #[test]
    fn the_exceptions_of_a_kernel_have_room_for_their_links() {
        // The kernel enters each mode from two others and returns to them, and
        // changes the DACR in Supervisor mode. The states have successive
        // numbers in the order in which the kernel reaches them.
        const MODES: [u32; 5] = [0x10, 0x13, 0x17, 0x12, 0x1b];
        for first in (0..64).map(|epoch: u32| epoch << 12) {
            let origins = [0, 1, 2, 3, 4].map(|number| first | number << 2);
            let mut keys = Vec::new();
            for (origin, mode) in origins.into_iter().zip(MODES).skip(1) {
                for (source, source_mode) in origins.into_iter().zip(MODES).take(2) {
                    if source != origin {
                        keys.push(A32StateLink::key(source, A32Change::Mode, mode));
                        keys.push(A32StateLink::key(origin, A32Change::Mode, source_mode));
                    }
                }
            }
            for value in [0x51, 0x55] {
                keys.push(A32StateLink::key(
                    origins[1],
                    A32Change::DomainAccess,
                    value,
                ));
            }
            keys.sort_unstable();
            keys.dedup();
            let mut used = [0; A32_LINK_SETS];
            for key in keys {
                used[A32LinkTable::set(key)] += 1;
            }
            let largest = used.into_iter().max();
            assert!(largest <= Some(2), "{first:#x}: {used:?}");
        }
    }
}
