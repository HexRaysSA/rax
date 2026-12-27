//! Allocation tags of the Memory Tagging Extension.

use std::collections::BTreeMap;

use super::*;
use rax_model_arm::common::memory::MemResult;

const TAG_SHIFT: u32 = 56;
const GRANULE: u64 = 16;

fn tag_of(address: u64) -> u64 {
    address >> TAG_SHIFT & 0xf
}

fn tagging_setup() -> Setup {
    let mut setup = Setup::at(1);
    setup.features = ArmFeatures::armv8_5_base() | ArmFeatures::MTE2;
    setup
}

/// Memory that stores an allocation tag for each granule.
#[derive(Debug)]
struct TaggedMemory {
    ram: Box<dyn ArmMemory>,
    tags: BTreeMap<u64, u8>,
}

impl ArmMemory for TaggedMemory {
    fn allocation_tag(&self, address: u64) -> Result<u8, rax_model_arm::common::cpu::ArmError> {
        let granule = address / GRANULE;
        Ok(self.tags.get(&granule).copied().unwrap_or(0))
    }

    fn set_allocation_tag(
        &mut self,
        address: u64,
        tag: u8,
    ) -> Result<(), rax_model_arm::common::cpu::ArmError> {
        self.tags.insert(address / GRANULE, tag);
        Ok(())
    }

    fn read(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        self.ram.read(address, bytes)
    }

    fn write(&mut self, address: u64, bytes: &[u8]) -> MemResult<()> {
        self.ram.write(address, bytes)
    }

    fn mark_exclusive(&mut self, address: u64, size: u8) {
        self.ram.mark_exclusive(address, size);
    }

    fn check_exclusive(&mut self, address: u64, size: u8) -> bool {
        self.ram.check_exclusive(address, size)
    }

    fn clear_exclusive(&mut self) {
        self.ram.clear_exclusive();
    }

    fn requires_alignment(&self) -> bool {
        self.ram.requires_alignment()
    }

    fn jit_ram_snapshot(&self, address: u64, bytes: &mut [u8]) -> bool {
        self.ram.jit_ram_snapshot(address, bytes)
    }

    fn jit_code_page_host_ptr(&self, page: u64) -> Option<*mut u8> {
        self.ram.jit_code_page_host_ptr(page)
    }

    fn register_mmio(
        &mut self,
        base: u64,
        size: u64,
        handler: Box<dyn rax_model_arm::common::memory::MmioHandler>,
    ) {
        self.ram.register_mmio(base, size, handler);
    }

    fn unregister_mmio(&mut self, base: u64) {
        self.ram.unregister_mmio(base);
    }
}

#[test]
fn irg_picks_the_lowest_tag_that_is_not_excluded() {
    const SP: u8 = 31;
    // irg x1, x5, x6; irg x5, x5, x6; irg x6, x5, x6; irg x1, x5; irg sp, x5, x6;
    // irg x1, sp, x6
    for (word, destination, source, uses_mask) in [
        (0x9ac6_10a1_u32, 1, 5, true),
        (0x9ac6_10a5, 5, 5, true),
        (0x9ac6_10a6, 6, 5, true),
        (0x9adf_10a1, 1, 5, false),
        (0x9ac6_10bf, SP, 5, true),
        (0x9ac6_13e1, 1, SP, true),
    ] {
        for (excluded, lowest) in [
            (0_u64, 0_u64),
            (1, 1),
            (0x7fff, 15),
            (0xffff, 0),
            (0xfff7, 3),
            (0xffff_ffff_fff0_ffff, 0),
            (0xabcd_0000_0000_0003, 2),
        ] {
            let name = format!("{word:#010x} with {excluded:#x} excluded");
            let address = 0xfa12_3456_789a_bcd0;
            let cpu = compare(&name, tagging_setup(), &[word, ADD_X0_1], |cpu| {
                cpu.set_x(5, address);
                cpu.set_x(6, excluded);
                if source == SP {
                    cpu.set_current_sp(address);
                }
            });
            let tag = if uses_mask { lowest } else { 0 };
            let expected = address & !(0xf << TAG_SHIFT) | tag << TAG_SHIFT;
            let result = if destination == SP {
                cpu.current_sp()
            } else {
                cpu.get_x(destination)
            };
            assert_eq!(result, expected, "{name}");
            assert_eq!(native_instructions(&cpu), 2, "{name}: native");
        }
    }
}

#[test]
fn irg_picks_tag_zero_without_the_extension() {
    let name = "irg x1, x5, x6";
    let cpu = compare(name, Setup::at(1), &[0x9ac6_10a1, ADD_X0_1], |cpu| {
        cpu.set_x(5, 0xfa12_3456_789a_bcd0);
        cpu.set_x(6, 1);
    });
    assert_eq!(cpu.get_x(1), 0xf012_3456_789a_bcd0);
    assert_eq!(native_instructions(&cpu), 2, "{name}: native");
}

/// Native code must not skip the tags of a memory that has them.
#[test]
fn tag_accesses_reach_a_memory_with_tags() {
    let program = [
        0x9ac6_10a1, // irg x1, x5, x6
        0xd920_08a1, // stg x1, [x5]
        0xd960_00a2, // ldg x2, [x5]
        0xd9a0_18a1, // st2g x1, [x5, #16]
        0xd960_20a3, // ldg x3, [x5, #32]
        0xd960_38a1, // stzg x1, [x5, #48]
        0xd960_30a4, // ldg x4, [x5, #48]
        0xd9e0_4ca1, // stz2g x1, [x5, #64]!
        0xd960_10a7, // ldg x7, [x5, #16]
        0x6900_0ca2, // stgp x2, x3, [x5]
        0xd960_00a8, // ldg x8, [x5]
        0xd920_14a1, // stg x1, [x5], #16
        0xf940_00a9, // ldr x9, [x5]
        ADD_X0_1,
    ];
    let run = |has_tags: bool| {
        let name = format!("tags {has_tags}");
        let cpu = compare(&name, tagging_setup(), &program, |cpu| {
            for register in 1..=9 {
                cpu.set_x(register, 0);
            }
            cpu.set_x(5, USER_DATA);
            cpu.set_x(6, 0x1f); // the lowest tag is 5
            if has_tags {
                let ram = std::mem::replace(&mut cpu.memory, Box::new(FlatMemory::new(0, 0)));
                cpu.memory = Box::new(TaggedMemory {
                    ram,
                    tags: BTreeMap::new(),
                });
            }
        });
        assert_eq!(tag_of(cpu.get_x(1)), 5, "{name}");
        assert_eq!(cpu.get_x(5), USER_DATA + 80, "{name}");
        assert_eq!(cpu.get_x(9), 0, "{name}: second granule of STZ2G");
        assert!(native_instructions(&cpu) > 0, "{name}: native");
        [2, 3, 4, 7, 8].map(|register| tag_of(cpu.get_x(register)))
    };
    assert_eq!(run(false), [0; 5]);
    // STGP stores the tag of its address, which is zero.
    assert_eq!(run(true), [5, 5, 5, 5, 0]);
}
