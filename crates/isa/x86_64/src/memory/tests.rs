//! x86-64 MMU fault-boundary tests.

use super::{AccessType, Mmu, cr0, cr4, efer, flags};
use rax_core::attempt::Reach;
use rax_memory::log::{Contents, Part};
use rax_state::snapshot::SystemRegisters;
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

/// Bytes at the start of the memory that have all translation tables.
const TABLES: usize = 0x8000;
const PRESENT: u64 = flags::PRESENT | flags::WRITABLE;
const LARGE: u64 = PRESENT | flags::HUGE_PAGE;

/// A CPU with the root of its tables at 0x1000, whose entries are `entries`.
fn paged<T: vm_memory::ByteValued>(
    entries: &[(u64, T)],
    sregs: SystemRegisters,
) -> (Mmu, Arc<GuestMemoryMmap>, SystemRegisters) {
    let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x100_0000)]);
    let memory = Arc::new(memory.unwrap());
    for (address, entry) in entries {
        memory.write_obj(*entry, GuestAddress(*address)).unwrap();
    }
    let sregs = SystemRegisters {
        cr0: cr0::PE | cr0::PG,
        cr3: 0x1000,
        ..sregs
    };
    (Mmu::new(memory.clone()), memory, sregs)
}

/// Pages of 4 KiB at 0, one of 2 MiB behind them, and one of 1 GiB. The last
/// entry of the root has the same tables as the first one.
fn long_mode() -> (Mmu, Arc<GuestMemoryMmap>, SystemRegisters) {
    let entries = [
        (0x1000, 0x2000 | PRESENT),
        (0x1000 + 511 * 8, 0x2000 | PRESENT),
        (0x2000, 0x3000 | PRESENT),
        (0x2008, LARGE),
        (0x2010, 0xc000_0000 | LARGE),
        (0x3000, 0x4000 | PRESENT),
        (0x3008, 0x60_0000 | LARGE | flags::GLOBAL),
        (0x4000, 0x9000 | PRESENT),
        (0x4008, 0xa000 | PRESENT | flags::GLOBAL),
        (0x4010, 0xb000 | flags::PRESENT),
    ];
    let sregs = SystemRegisters {
        cr4: cr4::PAE | cr4::PGE,
        efer: efer::LME | efer::LMA,
        ..SystemRegisters::default()
    };
    paged(&entries, sregs)
}

/// Pages of 4 KiB at 0 and one of 4 MiB behind them.
fn legacy_mode() -> (Mmu, Arc<GuestMemoryMmap>, SystemRegisters) {
    let entries = [
        (0x1000, 0x4000 | PRESENT),
        (0x1004, 0x40_0000 | LARGE | flags::GLOBAL),
        (0x4000, 0x9000 | PRESENT),
        (0x4004, 0xa000 | PRESENT | flags::GLOBAL),
        (0x4008, 0xb000 | flags::PRESENT),
    ];
    let sregs = SystemRegisters {
        cr4: cr4::PGE | 1 << 4,
        ..SystemRegisters::default()
    };
    paged(&entries.map(|(at, entry)| (at, entry as u32)), sregs)
}

fn tables(memory: &GuestMemoryMmap) -> Vec<u8> {
    let mut bytes = vec![0; TABLES];
    memory.read_slice(&mut bytes, GuestAddress(0)).unwrap();
    bytes
}

#[test]
fn a_frame_is_where_an_access_goes() {
    use Reach::{Everywhere, Root};
    let long = [
        (0x123, Some(Root)),
        (0x1fff, Some(Everywhere)),
        (0x2000, Some(Root)),
        (0x3000, None),
        (0x21_2345, Some(Everywhere)),
        (0x40_0000, None),
        (0x4012_3456, Some(Root)),
        (0xffff_ff80_0000_1008, Some(Everywhere)),
        (0x8000_0000_0000, None),
    ];
    let legacy = [
        (0x123, Some(Root)),
        (0x1fff, Some(Everywhere)),
        (0x2000, Some(Root)),
        (0x3000, None),
        (0x61_2345, Some(Everywhere)),
        (0x80_0000, None),
        // Only 32 bits of an address count.
        (0x1_0000_0123, Some(Root)),
    ];
    for (mmu, cases) in [(long_mode(), &long[..]), (legacy_mode(), &legacy[..])] {
        let (mut mmu, memory, mut sregs) = mmu;
        mmu.access_log().set(true);
        for is_global in [true, false] {
            sregs.cr4 = sregs.cr4 & !cr4::PGE | u64::from(is_global) * cr4::PGE;
            for &(address, reach) in cases {
                mmu.access_log().clear();
                let before = tables(&memory);
                let frame = mmu.find_frame(address, &sregs);
                assert_eq!(tables(&memory), before);
                assert_eq!(mmu.access_log().flushes(), []);

                let found = mmu.translate(address, AccessType::Read, &sregs);
                let number = found.ok().map(|physical| physical >> 12);
                assert_eq!(frame.map(|frame| frame.number), number, "{address:#x}");
                let reach = reach.map(|reach| if is_global { reach } else { Root });
                assert_eq!(frame.map(|frame| frame.reach), reach, "{address:#x}");
                assert!(!frame.is_some_and(|frame| frame.is_device));
            }
        }
    }
}

#[test]
fn a_frame_of_a_device_is_no_memory() {
    let (mmu, _, sregs) = long_mode();
    let frame = mmu.find_frame(0x8000_0000 + 0x3ee0_0010, &sregs).unwrap();
    assert_eq!((frame.number, frame.is_device), (0xfee00, true));

    // Without paging, an address is a physical one.
    let sregs = SystemRegisters::default();
    let frame = mmu.find_frame(0xfee0_0010, &sregs).unwrap();
    assert_eq!((frame.number, frame.is_device), (0xfee00, true));
    let frame = mmu.find_frame(0x9123, &sregs).unwrap();
    assert_eq!((frame.number, frame.is_device), (9, false));

    // The CPU does not support these tables.
    let sregs = SystemRegisters {
        cr0: cr0::PE | cr0::PG,
        cr4: cr4::PAE,
        ..SystemRegisters::default()
    };
    assert_eq!(mmu.find_frame(0x9123, &sregs), None);
}

#[test]
fn the_log_has_the_status_bits_that_a_walk_sets() {
    // The address of a small page, and the sizes of an entry and of the walk.
    for ((mut mmu, memory, sregs), size, levels) in [(long_mode(), 8, 4), (legacy_mode(), 4, 2)] {
        // The first load marks all entries, the first store only the last one,
        // and the others change nothing.
        for (access, count) in [
            (AccessType::Read, levels),
            (AccessType::Read, 0),
            (AccessType::Write, 1),
            (AccessType::Write, 0),
        ] {
            mmu.access_log().set(true);
            mmu.access_log().clear();
            let mut expected = tables(&memory);
            mmu.flush_tlb();
            mmu.translate(0x123, access, &sregs).unwrap();
            assert!(
                mmu.access_log()
                    .accesses(Part::Instruction)
                    .next()
                    .is_none()
            );
            let mut entries = 0;
            for entry in mmu.access_log().table_entries(Part::Instruction) {
                let Contents::Word { size: found, value } = entry.contents else {
                    panic!("an entry is a word");
                };
                assert_eq!(found, size);
                let place = entry.address as usize..entry.address as usize + usize::from(size);
                expected[place].copy_from_slice(&value.to_le_bytes()[..size.into()]);
                entries += 1;
            }
            assert_eq!(entries, count);
            assert_eq!(tables(&memory), expected);
        }
    }
}

#[test]
fn physical_access_fault_names_the_unmapped_address_once() {
    let memory =
        Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x1000)]).unwrap());
    let mut mmu = Mmu::new(memory);
    let mut byte = [0u8; 1];
    for (operation, result) in [
        ("read", mmu.read_phys(0x2000, &mut byte)),
        ("write", mmu.write_phys(0x2000, &byte)),
    ] {
        let error = result.unwrap_err().to_string();
        assert!(
            error.contains(&format!(
                "failed to {operation} at 0x2000: physical range is unmapped"
            )),
            "{error}"
        );
        assert_eq!(error.matches("0x2000").count(), 1, "{error}");
        assert!(!error.contains("8192"), "{error}");
    }
}

#[test]
fn crossing_write_preflights_all_pages_before_committing_ram() {
    let memory =
        Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x1000)]).unwrap());
    let mut mmu = Mmu::new(memory.clone());
    let sregs = SystemRegisters::default();
    memory
        .write_slice(&[0xA5, 0xA5], GuestAddress(0x0FFE))
        .unwrap();

    assert!(
        mmu.write_u32(0x0FFE, 0x1122_3344, &sregs).is_err(),
        "second page is unmapped"
    );

    let mut tail = [0u8; 2];
    memory.read_slice(&mut tail, GuestAddress(0x0FFE)).unwrap();
    assert_eq!(tail, [0xA5, 0xA5]);
}

#[test]
fn crossing_write_preflights_later_virtual_page_before_committing_ram() {
    const PML4: u64 = 0x1000;
    const PDPT: u64 = 0x2000;
    const PD: u64 = 0x3000;
    const PT: u64 = 0x4000;
    const DATA: u64 = 0x6000;
    const PRESENT_WRITABLE: u64 = 0x3;

    let memory =
        Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x8000)]).unwrap());
    for (entry_address, entry_value) in [
        (PML4, PDPT | PRESENT_WRITABLE),
        (PDPT, PD | PRESENT_WRITABLE),
        (PD, PT | PRESENT_WRITABLE),
        (PT, DATA | PRESENT_WRITABLE),
    ] {
        memory
            .write_slice(&entry_value.to_le_bytes(), GuestAddress(entry_address))
            .unwrap();
    }
    memory
        .write_slice(&[0xA5, 0xA5], GuestAddress(DATA + 0x0FFE))
        .unwrap();
    let mut mmu = Mmu::new(memory.clone());
    let mut sregs = SystemRegisters {
        cr0: 0x8000_0001,
        cr3: PML4,
        efer: 0x500,
        ..SystemRegisters::default()
    };
    sregs.cs.l = true;

    let error = mmu.write_u32(0x0FFE, 0x1122_3344, &sregs).unwrap_err();
    assert!(
        matches!(
            error,
            rax_core::error::Error::PageFault {
                vaddr: 0x1000,
                error_code: 0x2,
            }
        ),
        "later non-present page must fault as a write: {error:?}"
    );

    let mut tail = [0u8; 2];
    memory
        .read_slice(&mut tail, GuestAddress(DATA + 0x0FFE))
        .unwrap();
    assert_eq!(tail, [0xA5, 0xA5]);
}

#[test]
fn crossing_write_commits_every_chunk_after_successful_preflight() {
    let memory =
        Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x2000)]).unwrap());
    let mut mmu = Mmu::new(memory.clone());
    let sregs = SystemRegisters::default();
    let value = 0x0123_4567_89AB_CDEFu64;

    mmu.write_u64(0x0FFC, value, &sregs).unwrap();

    let mut bytes = [0u8; 8];
    memory.read_slice(&mut bytes, GuestAddress(0x0FFC)).unwrap();
    assert_eq!(bytes, value.to_le_bytes());
}
