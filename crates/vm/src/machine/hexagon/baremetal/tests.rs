use rax_elf::{EM_HEXAGON, ElfClass};

use super::*;
use crate::config::{ArchKind, BackendKind, CliConfig};
use crate::machine::common::elf::fixture::{self, Damage};

fn config(endian: Endianness) -> VmConfig {
    // Configuration requires an existing file. `load_elf` receives the image
    // bytes and never opens it.
    let kernel = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
    VmConfig::from_sources(
        CliConfig {
            arch: Some(ArchKind::Hexagon),
            backend: Some(BackendKind::Emulator),
            kernel: Some(kernel.into()),
            hexagon_endian: Some(endian),
            ..Default::default()
        },
        None,
    )
    .unwrap()
}

fn memory() -> GuestMemoryMmap {
    GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap()
}

#[test]
fn damaged_metadata_does_not_change_how_an_elf_loads() {
    let config = config(Endianness::Little);
    for damage in [None].into_iter().chain(Damage::ALL.map(Some)) {
        let image = fixture::image(ElfClass::Elf32, EM_HEXAGON, 0x1000, damage);
        let mem = memory();
        let info = HexagonBaremetalMachine::load_elf(&mem, &config, &image)
            .unwrap_or_else(|error| panic!("{damage:?}: {error}"));
        assert_eq!(info.entry_point, 0x1000, "{damage:?}");
        assert_eq!(info.load_addr, 0x1000, "{damage:?}");
        assert_eq!(info.image_size, fixture::MEMORY_SIZE, "{damage:?}");
        let mut loaded = [0; fixture::CODE.len()];
        mem.read_slice(&mut loaded, GuestAddress(0x1000)).unwrap();
        assert_eq!(loaded, fixture::CODE, "{damage:?}");
    }
}

#[test]
fn elf_class_and_byte_order_must_match_the_machine() {
    for (class, endian, message) in [
        (ElfClass::Elf64, Endianness::Little, "must be 32-bit"),
        (ElfClass::Elf32, Endianness::Big, "endianness mismatch"),
    ] {
        let image = fixture::image(class, EM_HEXAGON, 0x1000, None);
        let error = HexagonBaremetalMachine::load_elf(&memory(), &config(endian), &image)
            .err()
            .unwrap();
        assert!(error.to_string().contains(message), "{error}");
    }
}
