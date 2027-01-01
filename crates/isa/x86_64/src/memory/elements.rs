//! Comparison of consecutive string elements in plain RAM.
//!
//! Every element of a repeated SCAS or CMPS needs the same checks as long as it
//! stays in its page. This makes them once for all elements in the page.

use super::{AccessType, Mmu};
use rax_memory::ordering::HostOrdering;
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
        if self.needs_each_access() {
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
        // The bytes of a word have no order if it lies in two cache lines.
        let has_words = order.forward && self.host_ordering() == HostOrdering::Relaxed;
        // SAFETY: `first_element` guarantees that `count` elements with this
        // distance are readable RAM of the guest at each pointer.
        Some(unsafe {
            match order.size {
                1 => compare::<1>(left, value, right, step, count, until_equal, has_words),
                2 => compare::<2>(left, value, right, step, count, until_equal, has_words),
                4 => compare::<4>(left, value, right, step, count, until_equal, has_words),
                8 => compare::<8>(left, value, right, step, count, until_equal, has_words),
                _ => return None,
            }
        })
    }

    /// Number of elements of the string at `address`, at most `limit`, that lie in its
    /// page and in plain RAM. Zero if a read of the first one can fault or has an
    /// effect, or if somebody observes each access. The caller has checked that the
    /// address is canonical.
    pub(crate) fn readable_elements(
        &mut self,
        address: u64,
        order: ElementOrder,
        limit: u64,
        sregs: &SystemRegisters,
    ) -> u64 {
        let count = limit.min(order.elements_in_page(address));
        if count == 0 || self.needs_each_access() {
            return 0;
        }
        match self.first_element(address, order, count, sregs) {
            Some(_) => count,
            None => 0,
        }
    }

    /// Whether the accesses to the elements of a page have to go one by one through the
    /// translation.
    fn needs_each_access(&self) -> bool {
        self.observes_accesses()
            || self.protection.is_implicit()
            || (self.flat.is_none() && self.user_tables.is_some())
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

/// Number of elements at the start of a word that do not end a comparison.
/// `difference` is the exclusive disjunction of the words of both operands.
fn continuing_elements<const SIZE: usize>(difference: u64, until_equal: bool) -> usize {
    const WORD: usize = size_of::<u64>();
    let ends = if until_equal {
        // The lowest element that is zero leaves the lowest bit, which is its highest.
        let lowest_bits = u64::MAX / (u64::MAX >> (64 - 8 * SIZE));
        let highest_bits = lowest_bits << (8 * SIZE - 1);
        difference.wrapping_sub(lowest_bits) & !difference & highest_bits
    } else {
        difference
    };
    (ends.trailing_zeros() as usize / 8).min(WORD) / SIZE
}

/// Number of elements in front of the one that ends the comparison of
/// [`compare`], in complete words of the first `count` elements.
///
/// # Safety
/// `count` elements must be readable at `left` and at `right`.
unsafe fn leading_elements<const SIZE: usize>(
    left: Option<*const u8>,
    value: u64,
    right: *const u8,
    count: u64,
    until_equal: bool,
) -> u64 {
    const WORD: usize = size_of::<u64>();
    let in_word = WORD / SIZE;
    let copies = value.wrapping_mul(u64::MAX / (u64::MAX >> (64 - 8 * SIZE)));
    let words = count as usize / in_word;
    for word in 0..words {
        // SAFETY: the words have the first `count` elements, which the caller
        // guarantees. They need no alignment.
        let [left, right] = unsafe {
            let read = |first: *const u8| first.add(word * WORD).cast::<u64>().read_unaligned();
            [left.map_or(copies, read), read(right)]
        };
        let continuing = continuing_elements::<SIZE>(u64::from_le(left ^ right), until_equal);
        if continuing < in_word {
            return (word * in_word + continuing) as u64;
        }
    }
    (words * in_word) as u64
}

/// Compare elements of `SIZE` bytes. The first ones are at `left`, or `value`
/// stands for all of them, and at `right`. With `has_words`, which needs an
/// ascending order, the comparison reads several elements at once before it reads
/// the one that ends it.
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
    has_words: bool,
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
    if has_words {
        debug_assert!(step == SIZE as isize);
        // SAFETY: the elements are a part of those that the caller guarantees.
        index = unsafe { leading_elements::<SIZE>(left, value, right, count - 1, until_equal) };
    }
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

    /// Elements that differ in their highest or lowest bit, and equal ones, at every
    /// place of a word and behind it.
    fn check_words<const SIZE: usize>() {
        const COUNT: usize = 24;
        for until_equal in [false, true] {
            for end in 0..COUNT {
                for second in end..COUNT {
                    for bit in [0, 1, 8 * SIZE - 1] {
                        let value = 0x8181_0101_8000_7F01_u64;
                        let bytes = &value.to_le_bytes()[..SIZE];
                        let left = bytes.repeat(COUNT);
                        let mut other = bytes.to_vec();
                        other[bit / 8] ^= 1 << (bit % 8);
                        let (usual, ending) = if until_equal {
                            (other.as_slice(), bytes)
                        } else {
                            (bytes, other.as_slice())
                        };
                        let right: Vec<u8> = (0..COUNT)
                            .flat_map(|index| {
                                if [end, second].contains(&index) {
                                    ending
                                } else {
                                    usual
                                }
                            })
                            .copied()
                            .collect();
                        let value = value & (u64::MAX >> (64 - 8 * SIZE));
                        for count in 1..=COUNT {
                            for left in [Some(left.as_ptr()), None] {
                                let compared = [false, true].map(|has_words| {
                                    // SAFETY: both operands have `COUNT` elements.
                                    unsafe {
                                        compare::<SIZE>(
                                            left,
                                            value,
                                            right.as_ptr(),
                                            SIZE as isize,
                                            count as u64,
                                            until_equal,
                                            has_words,
                                        )
                                    }
                                });
                                let case = (SIZE, until_equal, end, second, bit, count);
                                assert_eq!(compared[0], compared[1], "{case:?}");
                                let expected = count.min(end + 1) as u64;
                                assert_eq!(compared[1].count, expected, "{case:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn words_end_at_the_same_element_as_single_elements() {
        check_words::<1>();
        check_words::<2>();
        check_words::<4>();
        check_words::<8>();
    }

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
