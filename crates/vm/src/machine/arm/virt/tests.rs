use rax_elf::{EM_AARCH64, EM_RISCV, ElfClass};

use super::*;
use crate::machine::common::elf::fixture::{self, Damage};

fn memory() -> GuestMemoryMmap {
    GuestMemoryMmap::from_ranges(&[(GuestAddress(AARCH64_RAM_BASE), 0x10000)]).unwrap()
}

#[test]
fn damaged_metadata_does_not_change_how_an_elf_loads() {
    let address = AARCH64_RAM_BASE + 0x1000;
    for damage in [None].into_iter().chain(Damage::ALL.map(Some)) {
        let image = fixture::image(ElfClass::Elf64, EM_AARCH64, address, damage);
        let mem = memory();
        let info = Aarch64VirtMachine::load_elf(&mem, &image)
            .unwrap_or_else(|error| panic!("{damage:?}: {error}"));
        assert_eq!(info.entry_point, address, "{damage:?}");
        assert_eq!(info.load_addr, address, "{damage:?}");
        assert_eq!(info.image_size, fixture::MEMORY_SIZE, "{damage:?}");
        let mut loaded = [0; fixture::CODE.len()];
        mem.read_slice(&mut loaded, GuestAddress(address)).unwrap();
        assert_eq!(loaded, fixture::CODE, "{damage:?}");
    }
}

#[test]
fn foreign_elf_classes_and_machines_are_rejected() {
    let address = AARCH64_RAM_BASE;
    for (class, machine, message) in [
        (ElfClass::Elf32, EM_AARCH64, "must be 64-bit"),
        (ElfClass::Elf64, EM_RISCV, "Expected AArch64 ELF"),
    ] {
        let image = fixture::image(class, machine, address, None);
        let error = Aarch64VirtMachine::load_elf(&memory(), &image).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
}
