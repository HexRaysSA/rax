//! Accesses that look at the last page of their base register first.
//!
//! Most accesses through a register are to the page that the last one through it was
//! to. The [entry](A32RecentPages) for that page has a fixed place, so the code needs no
//! slot of the table and compares only the address. The host also knows the distance
//! to the host address before it has the guest address, and can start a load that waits
//! for nothing else.
//!
//! An access to another page looks into the table out of line, and leaves the entry it
//! finds there for the next one. The code counts these accesses. One that changes the
//! page most of the time is [scattered](crate::runtime::page_changes), and the next
//! code for its region has it look into the table at once.

use super::op::Value;
use crate::abi::aarch32::recent_pages::A32RecentPages;
use crate::abi::aarch32::region::A32_PAGE_SHIFT;

/// Where the code of an access looks for the translation of its page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lookup {
    /// In the table. A load can expect the [distance](super::deciding_loads) with this
    /// number.
    Table { distance: Option<usize> },
    /// At the last page of the base register, and then in the table. `pc` is the address
    /// of the instruction, for the reports of changes.
    Recent { pc: u32 },
}

impl Default for Lookup {
    fn default() -> Self {
        Lookup::Table { distance: None }
    }
}

/// What the comparison with a recent page has to find out about the address of some
/// bytes, which form aligned units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PageCheck {
    /// The size of a unit less one. An address with one of these bits is not aligned,
    /// or the bytes might be in two pages.
    pub(super) unit_mask: u32,
    /// The distance of the last unit from the first one in bytes.
    pub(super) last_unit: u32,
}

impl PageCheck {
    /// The check for `size` bytes at an address that must have none of the bits of
    /// `align_mask`. A number of bytes that a register can have is one unit, so the
    /// comparison fails for an address that is not aligned, even if the bytes are in one
    /// page.
    pub(super) fn new(size: u32, align_mask: u32) -> Self {
        let is_unit = size <= 8 && size.is_power_of_two();
        let unit_mask = if is_unit {
            align_mask | (size - 1)
        } else {
            align_mask
        };
        PageCheck {
            unit_mask,
            last_unit: size.next_multiple_of(unit_mask + 1) - (unit_mask + 1),
        }
    }

    /// The bits that an offset in the page can have if a unit starts there. The offset
    /// of the last unit is `(address ^ page) + last_unit`.
    pub(super) fn offset_bits(self) -> u32 {
        ((1 << A32_PAGE_SHIFT) - 1) & !self.unit_mask
    }
}

/// The offset of the recent page for the accesses through a base register or a constant.
pub(super) fn recent_page_of(base: Value) -> u32 {
    A32RecentPages::offset(match base {
        Value::Reg(register) => A32RecentPages::of_register(register),
        Value::Const(address) => A32RecentPages::of_constant(address),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u32 = 1 << A32_PAGE_SHIFT;

    /// Whether host code goes on without the table.
    fn passes(check: PageCheck, page: u32, address: u32) -> bool {
        let last = u64::from(address ^ page) + u64::from(check.last_unit);
        last & !u64::from(check.offset_bits()) == 0
    }

    #[test]
    fn all_bytes_are_aligned_and_in_the_page() {
        let sizes = [1, 2, 3, 4, 6, 8, 12, 13, 16, 32, 60, 64, 1021, 1024];
        for page in [0, PAGE, u32::MAX - (PAGE - 1)] {
            for (size, align_mask) in sizes.into_iter().flat_map(|size| [(size, 0), (size, 3)]) {
                let check = PageCheck::new(size, align_mask);
                let first = page.wrapping_sub(PAGE + 16);
                for address in (0..3 * PAGE).map(|offset| first.wrapping_add(offset)) {
                    let offset = address.wrapping_sub(page);
                    let is_inside = offset < PAGE && offset + size <= PAGE;
                    let is_aligned = address & align_mask == 0;
                    // A register's worth of bytes looks into the table if it is not aligned.
                    let is_split = size <= 8 && size.is_power_of_two() && address % size != 0;
                    assert_eq!(
                        passes(check, page, address),
                        is_inside && is_aligned && !is_split,
                        "{size} bytes at {address:#x} with the mask {align_mask}"
                    );
                }
            }
        }
    }
}
