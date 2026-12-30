//! Where the pages are that the loads and stores of a board use, for an owner
//! that observes execution.
//!
//! The interpreter keeps no translations, so the tables in the memory tell what
//! the next access finds.

use rax_core::attempt::{Frame, PAGE_BITS, Reach};
use rax_isa_arm::aarch32::memory::mmu_v5::{self, V5Access, V5MmuConfig, V5Translation};
use rax_isa_arm::aarch32::memory::mmu_v6::{self, V6Access, V6MmuConfig};
use rax_isa_arm::aarch32::system::cp15::Cp15State;

const PAGE_SIZE: u32 = 1 << PAGE_BITS;

/// The rights to all domains. No access depends on the permissions of its page
/// then.
const MANAGER: u32 = u32::MAX;

/// Address of the first byte of a page, if the CPU has such addresses.
fn page(address: u64) -> Option<u32> {
    let address = u32::try_from(address).ok()?;
    Some(address & !(PAGE_SIZE - 1))
}

/// Where the tables of an ARMv6 CPU put the page of `address`. `read` returns a
/// word of the physical memory, and `is_device` tells whether a device answers at
/// a physical address.
pub(super) fn find_v6(
    cp15: &Cp15State,
    address: u64,
    read: impl Fn(u32) -> Option<u32>,
    is_device: impl Fn(u32) -> bool,
) -> Option<Frame> {
    let address = page(address)?;
    let mmu = V6MmuConfig {
        dacr: MANAGER,
        ..V6MmuConfig::of(cp15)
    };
    let found = mmu_v6::translate_v6(&mmu, address, true, V6Access::Read, read).ok()?;
    Some(Frame {
        number: u64::from(found.pa >> PAGE_BITS),
        reach: match found.global_domain {
            Some(_) => Reach::Everywhere,
            None if mmu.uses_ttbr1(address) => Reach::Upper,
            None => Reach::Root,
        },
        is_device: is_device(found.pa),
    })
}

/// How an ARMv5 CPU with the settings `mmu` translates the first address of the
/// page of `address`. There is no answer if tiny pages put the parts of this page
/// in different places.
pub(super) fn find_v5(
    mmu: V5MmuConfig,
    address: u64,
    read: impl Fn(u32) -> Option<u32>,
) -> Option<V5Translation> {
    let address = page(address)?;
    let mmu = V5MmuConfig {
        dacr: MANAGER,
        ..mmu
    };
    let find =
        |address| mmu_v5::translate_v5(&mmu, address, true, V5Access::Read, |place| read(place));
    let first = find(address).ok()?;
    let is_whole = first.is_uniform_page
        || (0..PAGE_SIZE).step_by(0x400).all(|offset| {
            find(address + offset).is_ok_and(|part| part.pa == first.pa.wrapping_add(offset))
        });
    (is_whole && first.pa.is_multiple_of(PAGE_SIZE)).then_some(first)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_isa_arm::aarch32::cpu::Armv7Cpu;
    use rax_isa_arm::aarch32::system::cp15::Sctlr;
    use std::collections::HashMap;

    const FIRST: u32 = 0x1_0000;
    const SECOND: u32 = 0x2_0000;

    fn cp15(is_enabled: bool) -> Cp15State {
        let mut cp15 = Armv7Cpu::new().cp15;
        cp15.sctlr = Sctlr::from_bits(u32::from(is_enabled));
        cp15.ttbr0 = u64::from(FIRST);
        // No domain is accessible.
        cp15.dacr = 0;
        cp15
    }

    /// Words of the physical memory by their address.
    fn memory(words: &[(u32, u32)]) -> impl Fn(u32) -> Option<u32> {
        let words: HashMap<u32, u32> = words.iter().copied().collect();
        move |address| words.get(&address).copied()
    }

    fn frame(number: u64, reach: Reach, is_device: bool) -> Option<Frame> {
        Some(Frame {
            number,
            reach,
            is_device,
        })
    }

    #[test]
    fn armv6_pages_belong_to_one_table_or_to_all() {
        // A table for the first MiB, a section of the current address space, a
        // global one, and a supersection.
        let table = 0x3_0000;
        let words = [
            (FIRST, table | 0b01),
            (FIRST + 4, 0x8000_0000 | 1 << 17 | 0b10),
            (FIRST + 8, 0x4000_0000 | 0b10),
            (FIRST + 0x100, 0x5100_0000 | 1 << 18 | 0b10),
            // A small page, and a large one with a global mapping.
            (table, 0x7000_0000 | 1 << 11 | 0b10),
            (table + 0x10 * 4, 0x7001_0000 | 0b01),
            (table + 0x11 * 4, 0x7001_0000 | 0b01),
        ];
        let read = memory(&words);
        let is_device = |address: u32| address >> 28 == 4;
        let mut cp15 = cp15(true);
        let find = |cp15: &Cp15State, address: u64| find_v6(cp15, address, &read, is_device);
        assert_eq!(find(&cp15, 0xfff), frame(0x7_0000, Reach::Root, false));
        assert_eq!(find(&cp15, 0x1000), None);
        let large = frame(0x7_0011, Reach::Everywhere, false);
        assert_eq!(find(&cp15, 0x1_1234), large);
        let section = frame(0x8_00ff, Reach::Root, false);
        assert_eq!(find(&cp15, 0x1f_f000), section);
        let device = frame(0x4_0000, Reach::Everywhere, true);
        assert_eq!(find(&cp15, 0x20_0000), device);
        let supersection = frame(0x5_1012, Reach::Everywhere, false);
        assert_eq!(find(&cp15, 0x401_2000), supersection);
        assert_eq!(find(&cp15, 0x1_0000_0000), None);
        // The highest addresses have another table now.
        cp15.ttbcr = 1;
        cp15.ttbr1 = u64::from(SECOND);
        let words = [(SECOND + (0xc00 << 2), 0x9000_0000 | 1 << 17 | 0b10)];
        let read = memory(&words);
        let upper = frame(0x9_0001, Reach::Upper, false);
        assert_eq!(find_v6(&cp15, 0xc000_1000, &read, is_device), upper);
        // Without translation, there is only one address space.
        cp15.sctlr = Sctlr::from_bits(0);
        let physical = frame(0xc_0001, Reach::Root, false);
        assert_eq!(find_v6(&cp15, 0xc000_1000, &read, is_device), physical);
    }

    #[test]
    fn armv5_pages_can_have_parts() {
        let process = 1 << 25;
        let (coarse, fine) = (0x3_0000, 0x4_0000);
        let tiny = |address: u32| address | 0b11;
        let words = [
            (FIRST, coarse | 0b01),
            (FIRST + 4, fine | 0b11),
            (FIRST + (process >> 20) * 4, 0x6000_0000 | 0b10),
            // A small page whose parts have different rights.
            (coarse, 0x7000_0000 | 0b0001_1011 << 4 | 0b10),
            // Four tiny pages that are together, and four that are not.
            (fine, tiny(0x7000_1000)),
            (fine + 4, tiny(0x7000_1400)),
            (fine + 8, tiny(0x7000_1800)),
            (fine + 12, tiny(0x7000_1c00)),
            (fine + 16, tiny(0x7000_2000)),
            (fine + 20, tiny(0x7000_2400)),
            (fine + 24, tiny(0x7000_2400)),
            (fine + 28, tiny(0x7000_2c00)),
        ];
        let read = memory(&words);
        let mut mmu = V5MmuConfig::of(&cp15(true));
        let find = |mmu: V5MmuConfig, address: u64| {
            find_v5(mmu, address, &read).map(|page| (page.mva, page.pa))
        };
        assert_eq!(find(mmu, 0x123), Some((0, 0x7000_0000)));
        assert_eq!(find(mmu, 0x10_0c00), Some((0x10_0000, 0x7000_1000)));
        assert_eq!(find(mmu, 0x10_1000), None);
        assert_eq!(find(mmu, 0x10_2000), None);
        assert_eq!(find(mmu, 0x1_0000_0000), None);
        // The lowest addresses are those of a process.
        mmu.fcseidr = process;
        let moved = Some((process + 0x4000, 0x6000_4000));
        assert_eq!(find(mmu, 0x4567), moved);
        mmu.enabled = false;
        let physical = Some((process + 0x4000, process + 0x4000));
        assert_eq!(find(mmu, 0x4567), physical);
    }
}
