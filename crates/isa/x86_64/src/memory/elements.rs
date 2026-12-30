//! Comparison of consecutive string elements in plain RAM.
//!
//! Every element of a repeated SCAS or CMPS needs the same checks as long as it
//! stays in its page. This makes them once for all elements in the page.

use super::{AccessType, Mmu};
use rax_state::snapshot::SystemRegisters;

const PAGE_SIZE: u64 = 0x1000;

/// What the elements of a string are compared with.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Comparand {
    /// The elements of a string that starts at this linear address.
    Memory(u64),
    /// One value for all elements, extended with zeros.
    Value(u64),
}

/// How the elements follow one another.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ElementOrder {
    /// Bytes of an element: 1, 2, 4 or 8.
    pub(crate) size: u8,
    pub(crate) forward: bool,
}

/// Elements that a comparison has completed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ComparedElements {
    /// At least one.
    pub(crate) count: u64,
    /// The last comparand and the last element.
    pub(crate) last: (u64, u64),
}

impl ElementOrder {
    /// Number of elements from `address` on that lie completely in its page.
    fn elements_in_page(self, address: u64) -> u64 {
        let size = u64::from(self.size);
        let offset = address % PAGE_SIZE;
        if self.forward {
            (PAGE_SIZE - offset) / size
        } else if offset + size > PAGE_SIZE {
            0
        } else {
            offset / size + 1
        }
    }
}

impl Mmu {
    /// Compare up to `limit` elements of the string at `address` with
    /// `comparand`, in this order of the accesses. The comparison ends behind
    /// the first pair that is equal if `until_equal` is set, or else behind the
    /// first one that is not.
    ///
    /// It ends as well where an operand leaves its page. Returns `None` without
    /// a comparison if the first element crosses a page, does not lie in plain
    /// RAM or faults, or if somebody observes each access. The caller has
    /// checked that the addresses are canonical.
    pub(crate) fn compare_elements(
        &mut self,
        comparand: Comparand,
        address: u64,
        order: ElementOrder,
        limit: u64,
        until_equal: bool,
        sregs: &SystemRegisters,
    ) -> Option<ComparedElements> {
        if self.observes_accesses()
            || self.protection.is_implicit()
            || (self.flat.is_none() && self.user_tables.is_some())
        {
            return None;
        }
        let mut count = limit.min(order.elements_in_page(address));
        if let Comparand::Memory(other) = comparand {
            count = count.min(order.elements_in_page(other));
        }
        if count == 0 {
            return None;
        }

        let (left, value) = match comparand {
            Comparand::Memory(other) => (Some(self.first_element(other, order, count, sregs)?), 0),
            Comparand::Value(value) => (None, value),
        };
        let right = self.first_element(address, order, count, sregs)?;
        let size = isize::from(order.size as i8);
        let step = if order.forward { size } else { -size };
        // SAFETY: `first_element` guarantees that `count` elements with this
        // distance are readable RAM of the guest at each pointer.
        Some(unsafe {
            match order.size {
                1 => compare::<1>(left, value, right, step, count, until_equal),
                2 => compare::<2>(left, value, right, step, count, until_equal),
                4 => compare::<4>(left, value, right, step, count, until_equal),
                8 => compare::<8>(left, value, right, step, count, until_equal),
                _ => return None,
            }
        })
    }

    /// Host address of the element at `address`, which lies in one page of plain
    /// RAM with the `count - 1` elements behind it.
    fn first_element(
        &mut self,
        address: u64,
        order: ElementOrder,
        count: u64,
        sregs: &SystemRegisters,
    ) -> Option<*const u8> {
        let size = u64::from(order.size);
        let below = if order.forward { 0 } else { (count - 1) * size };
        let lowest = address - below;
        if !self.read_range_is_plain_ram(lowest, (count * size) as usize, sregs) {
            return None;
        }
        let physical = self.translate(lowest, AccessType::Read, sregs).ok()?;
        let host = self.ram_ptr::<1>(physical)?;
        Some((host + below as usize) as *const u8)
    }
}

/// Compare elements of `SIZE` bytes. The first ones are at `left`, or `value`
/// stands for all of them, and at `right`.
///
/// # Safety
/// `count` elements with a distance of `step` bytes must be readable at `left`
/// and at `right`. Other CPUs can change them at the same time.
unsafe fn compare<const SIZE: usize>(
    left: Option<*const u8>,
    value: u64,
    right: *const u8,
    step: isize,
    count: u64,
    until_equal: bool,
) -> ComparedElements {
    let read = |first: *const u8, index: u64| {
        let mut bytes = [0u8; 8];
        // SAFETY: the caller guarantees `count` elements, and `index` is below
        // that. The copy has the size of an element and needs no alignment.
        unsafe {
            let element = first.offset(index as isize * step);
            std::ptr::copy_nonoverlapping(element, bytes.as_mut_ptr(), SIZE);
        }
        u64::from_le_bytes(bytes)
    };
    let mut index = 0;
    loop {
        let comparand = left.map_or(value, |first| read(first, index));
        let element = read(right, index);
        index += 1;
        if index == count || (comparand == element) == until_equal {
            return ComparedElements {
                count: index,
                last: (comparand, element),
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elements_end_at_the_boundary_of_the_page_in_both_directions() {
        for (size, forward, offset, expected) in [
            (1, true, 0, 0x1000),
            (1, true, 0xFFF, 1),
            (4, true, 0xFFC, 1),
            (4, true, 0xFFD, 0),
            (8, true, 0xFF1, 1),
            (1, false, 0, 1),
            (1, false, 0xFFF, 0x1000),
            (4, false, 0, 1),
            (4, false, 3, 1),
            (4, false, 4, 2),
            (4, false, 0xFFC, 0x400),
            (4, false, 0xFFD, 0),
        ] {
            let order = ElementOrder { size, forward };
            assert_eq!(
                order.elements_in_page(0x7000 + offset),
                expected,
                "{order:?} {offset:#x}"
            );
        }
    }
}
