//! Page masks from Linux v6.12 arch/hexagon/include/asm/vm_mmu.h;
//! table and list encodings from HVM Tables 9-1 through 9-4.
use super::mmu::{AddressSpace, Fault};
use rax_core::error::MemoryAccessKind::{Fetch, Read, Write};
use rax_core::guest::Endianness::{self, Big, Little};

fn word(value: u32, order: Endianness) -> [u8; 4] {
    match order {
        Little => value.to_le_bytes(),
        Big => value.to_be_bytes(),
    }
}

fn double(value: u64, order: Endianness) -> [u8; 8] {
    match order {
        Little => value.to_le_bytes(),
        Big => value.to_be_bytes(),
    }
}

#[test]
fn page_geometry_and_software_bits_in_both_byte_orders() {
    // Use the narrowest possible alignment at each level, choose the
    // last entry, and set every unused LPN bit. Test a nonzero offset in
    // the first and last pages of the segment.
    for (size, table_mask, page_mask, count) in [
        (0u32, 0xffff_f000u32, 0xffff_f000u32, 1024),
        (1, 0xffff_fc00, 0xffff_c000, 256),
        (2, 0xffff_ff00, 0xffff_0000, 64),
        (3, 0xffff_ffc0, 0xfffc_0000, 16),
        (4, 0xffff_fff0, 0xfff0_0000, 4),
    ] {
        for order in [Little, Big] {
            for index in [0, count - 1] {
                for offset in [0, 0x123, !page_mask] {
                    let va = 0xc000_0000 + index * (!page_mask + 1) + offset;
                    let directory = 0x1234_5ff8 | size;
                    let leaf = 0x83ff_ffff;
                    let mut reads = Vec::new();
                    let t = AddressSpace::Table(0x8000)
                        .translate(va, Read, true, order, |address, out| {
                            reads.push(address);
                            out.copy_from_slice(&word(
                                if reads.len() == 1 { directory } else { leaf },
                                order,
                            ));
                            true
                        })
                        .unwrap();
                    assert_eq!(reads, [0x8c00, (directory & table_mask) + 4 * index]);
                    assert_eq!(t.logical, (leaf & page_mask) + offset);
                    assert_eq!(t.remaining(), (!page_mask - offset + 1) as usize);
                    assert_eq!(t.cache, 7);
                }
            }
        }
    }
}

#[test]
fn comet_boot_and_replicated_large_directory_entries() {
    // head.S writes 0x0000_0fc5 at offsets 0 and 0xc00, invalidates the
    // low mapping after its jump to PAGE_OFFSET and reissues vmnewmap.
    let mut map = AddressSpace::Bootstrap;
    assert_eq!(map.new_map(0x1c000, 1), 0);
    for (va, slot) in [(0x1b24c, 0x1c000), (0xc001_b24c, 0x1cc00)] {
        let t = map
            .translate(va, Fetch, false, Little, |address, out| {
                assert_eq!(address, slot);
                out.copy_from_slice(&0xfc5u32.to_le_bytes());
                true
            })
            .unwrap();
        assert_eq!((t.logical, t.page_shift, t.cache), (0x1b24c, 22, 7));
    }
    for i in 0..4 {
        let va = 0xc000_0abc + (i << 22);
        let t = map
            .translate(va, Write, false, Little, |address, out| {
                assert_eq!(address, 0x1cc00 + i * 4);
                out.copy_from_slice(&0x91ff_0fc6u32.to_le_bytes());
                true
            })
            .unwrap();
        assert_eq!((t.logical, t.page_shift), (0x9100_0abc + (i << 22), 24));
    }
    assert_eq!(
        map.translate(0, Fetch, false, Little, |_, out| {
            out.copy_from_slice(&7u32.to_le_bytes());
            true
        }),
        Err(Fault::Access {
            address: 0,
            cause: 0x11
        })
    );
}

#[test]
fn table_and_list_use_the_same_access_causes() {
    for xwru in 0..16u32 {
        let pte = ((xwru & 0xe) << 8) | ((xwru & 1) << 5) | 5;
        let list = 0x0050_0000_0000_0000 | (u64::from(xwru) << 28);
        for (access, bit, denied, no_user) in [
            (Fetch, 8, 0x11, 0x14),
            (Read, 2, 0x22, 0x24),
            (Write, 4, 0x23, 0x25),
        ] {
            for user in [false, true] {
                for map in [AddressSpace::Linear(0), AddressSpace::Table(0)] {
                    let result = map
                        .translate(0x1234, access, user, Little, |addr, out| {
                            assert_eq!(addr, 0);
                            match out.len() {
                                4 => out.copy_from_slice(&pte.to_le_bytes()),
                                8 => out.copy_from_slice(&list.to_le_bytes()),
                                _ => unreachable!(),
                            }
                            true
                        })
                        .map(|t| t.logical);
                    let cause = if xwru & 14 == 0 {
                        denied
                    } else if user && xwru & 1 == 0 {
                        no_user
                    } else if xwru & bit == 0 {
                        denied
                    } else {
                        0
                    };
                    let expected = if cause == 0 {
                        Ok(0x1234)
                    } else {
                        Err(Fault::Access {
                            address: 0x1234,
                            cause,
                        })
                    };
                    assert_eq!(
                        result, expected,
                        "{map:?} {access:?} {xwru:04b} user={user}"
                    );
                }
            }
        }
    }
}

#[test]
fn ordered_linked_lists_stop_without_reading_past_a_match() {
    for order in [Little, Big] {
        for (size, bytes) in [4096u32, 16384, 65536, 262144, 1048576, 4194304, 16777216]
            .into_iter()
            .enumerate()
        {
            let mut observed = Vec::new();
            let entry = 0x0008_0000_f702_0000u64 | ((size as u64) << 52);
            let va = 0x8000_0000 + bytes - 1;
            let t = AddressSpace::Linear(0x1000)
                .translate(va, Read, true, order, |addr, out| {
                    observed.push(addr);
                    let raw = match addr {
                        0x1000 => 0x0000_0000_f000_0123,
                        0x1008 => 0xffff_ffff_0000_2000,
                        0x2000 => entry,
                        _ => panic!("read past match at {addr:#x}"),
                    };
                    out.copy_from_slice(&double(raw, order));
                    true
                })
                .unwrap();
            assert_eq!(observed, [0x1000, 0x1008, 0x2000]);
            assert_eq!(
                (t.logical, t.remaining(), t.cache),
                (0x2000_0000 + bytes - 1, 1, 7)
            );
        }
    }
}

#[test]
fn invalid_roots_malformed_lists_and_unmapped_ranges() {
    let mut map = AddressSpace::Bootstrap;
    assert_eq!(map.new_map(0x1000, 0), 0);
    for (root, kind) in [(0, 2), (0x2001, 1), (0x1002, 0), (0, u32::MAX)] {
        assert_eq!(map.new_map(root, kind), u32::MAX);
        assert_eq!(map, AddressSpace::Linear(0x1000));
    }
    for raw in [
        0x8000_0000_0000_1000u64,
        0x0070_0000_0000_0001,
        0x8000_0000_0000_1001,
    ] {
        let mut reads = 0;
        assert!(matches!(
            map.translate(0, Fetch, false, Little, |_, out| {
                reads += 1;
                assert_eq!(reads, 1);
                out.copy_from_slice(&raw.to_le_bytes());
                true
            }),
            Err(Fault::InvalidMap { .. })
        ));
    }
    let mut reads = 0;
    assert!(matches!(
        map.translate(0, Fetch, false, Little, |addr, out| {
            reads += 1;
            assert!(reads < 10);
            let target = if addr == 0x3000 {
                0x2000
            } else {
                addr + 0x1000
            };
            out.copy_from_slice(&(0x8000_0000_0000_0000 | u64::from(target)).to_le_bytes());
            true
        }),
        Err(Fault::InvalidMap { .. })
    ));
    assert_eq!(
        map.translate(0x40, Write, false, Little, |_, _| true),
        Err(Fault::Access {
            address: 0x40,
            cause: 0x23
        })
    );
    for (bad, va) in [
        (AddressSpace::Linear(0xffff_fffc), 0),
        (AddressSpace::Table(0xffff_fffc), 0x0040_0000),
    ] {
        assert!(matches!(
            bad.translate(va, Read, false, Little, |_, _| panic!("descriptor wrapped")),
            Err(Fault::InvalidMap { .. })
        ));
    }
    for va in [0xff00_0000, u32::MAX] {
        assert_eq!(
            map.translate(va, Read, false, Little, |_, _| panic!("reserved VA")),
            Err(Fault::Access {
                address: va,
                cause: 0x22
            })
        );
    }
    assert_eq!(
        map.translate(0xfeff_ffff, Read, false, Little, |_, _| false),
        Err(Fault::InvalidMap { descriptor: 0x1000 })
    );
}

#[test]
fn cache_permissions_visit_every_directory_replica_and_no_target_data() {
    // §9.4.2 replicates a 16 MiB PTE in four 4 MiB directory slots.
    // The second slot can independently deny a new walk. Do not grant
    // permission for it by looking only at the first page shift.
    for endian in [Little, Big] {
        let map = AddressSpace::Table(0x1000);
        let mut descriptors = Vec::new();
        let result = map.check_cache_range(0x003f_ffff, 2, endian, |at, bytes| {
            descriptors.push(at);
            bytes.copy_from_slice(&word(if at == 0x1000 { 0xfc6 } else { 0xa06 }, endian));
            true
        });
        assert_eq!(
            result,
            Err(Fault::Access {
                address: 0x0040_0000,
                cause: 0x23
            })
        );
        assert_eq!(descriptors, [0x1000, 0x1004]);

        let mut count = 0;
        map.check_cache_range(0, 0x0100_0000, endian, |at, bytes| {
            assert_eq!(at, 0x1000 + count * 4);
            count += 1;
            bytes.copy_from_slice(&word(0xfc6, endian));
            true
        })
        .unwrap();
        assert_eq!(count, 4);
        assert_eq!(
            map.check_cache_range(0x0040_0000, 1, endian, |_, _| false),
            Err(Fault::InvalidMap { descriptor: 0x1004 })
        );
    }
}

#[test]
fn cache_walk_stops_at_reserved_window_and_checks_list_continuations() {
    let map = AddressSpace::Bootstrap;
    let no_read = |_: u32, _: &mut [u8]| panic!("identity walk read a descriptor");
    map.check_cache_range(0xfeff_fffc, 4, Little, no_read)
        .unwrap();
    assert_eq!(
        map.check_cache_range(0xfeff_fffc, u32::MAX, Little, no_read),
        Err(Fault::Access {
            address: 0xff00_0000,
            cause: 0x23
        })
    );
    for endian in [Little, Big] {
        let entries = [0x0000_0000_4000_0000, 0x0000_0001_2000_0000];
        let result =
            AddressSpace::Linear(0x4000).check_cache_range(0xfff, 2, endian, |at, bytes| {
                let index = ((at - 0x4000) / 8) as usize;
                bytes.copy_from_slice(&double(entries[index], endian));
                true
            });
        assert_eq!(
            result,
            Err(Fault::Access {
                address: 0x1000,
                cause: 0x23
            })
        );
    }
}
