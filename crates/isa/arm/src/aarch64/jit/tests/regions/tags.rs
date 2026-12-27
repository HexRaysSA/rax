//! Allocation tags of the Memory Tagging Extension.

use std::collections::BTreeMap;

use super::alignment::{
    PERMISSION_LEVEL_3, TIERS, TRANSLATION_LEVEL_3, WRITE_NOT_READ, run_both, syndrome,
};
use super::encodings::{Side, difference, run_instruction, run_region};
use super::*;
use rax_model_arm::aarch64::control::sctlr;
use rax_model_arm::common::cpu::{AccessType, ArmError, MemoryFaultInfo, MemoryFaultType};
use rax_model_arm::common::memory::MemResult;

const TAG_SHIFT: u32 = 56;
const GRANULE: u64 = 16;
/// `TCR_EL1.TBI0`: the top byte of an address is not part of the translation.
const TOP_BYTE_IGNORED: u64 = 1 << 37;

fn tag_of(address: u64) -> u64 {
    address >> TAG_SHIFT & 0xf
}

fn untagged(address: u64) -> u64 {
    address & (1 << TAG_SHIFT) - 1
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
    /// Whether accesses fail if their address has another tag.
    is_checked: bool,
    /// Whether native code may access the memory without a host pointer.
    is_admitted: bool,
}

/// Put the memory of `cpu` behind one that has tags and no host pointers.
pub(super) fn add_tags(
    cpu: &mut AArch64Cpu,
    tags: BTreeMap<u64, u8>,
    is_checked: bool,
    is_admitted: bool,
) {
    let ram = std::mem::replace(&mut cpu.memory, Box::new(FlatMemory::new(0, 0)));
    cpu.memory = Box::new(TaggedMemory {
        ram,
        tags,
        is_checked,
        is_admitted,
    });
}

impl ArmMemory for TaggedMemory {
    fn allocation_tag(&self, address: u64) -> Result<u8, ArmError> {
        let granule = untagged(address) / GRANULE;
        Ok(self.tags.get(&granule).copied().unwrap_or(0))
    }

    fn set_allocation_tag(&mut self, address: u64, tag: u8) -> Result<(), ArmError> {
        self.tags.insert(untagged(address) / GRANULE, tag);
        Ok(())
    }

    fn check_tags(&self, address: u64, bytes: usize, write: bool) -> Result<(), ArmError> {
        for byte in 0..bytes as u64 {
            let address = address.wrapping_add(byte);
            let is_wrong = u64::from(self.allocation_tag(address)?) != tag_of(address);
            if self.is_checked && is_wrong {
                return Err(ArmError::MemoryError(MemoryFaultInfo {
                    address,
                    access: if write {
                        AccessType::Write
                    } else {
                        AccessType::Read
                    },
                    fault_type: MemoryFaultType::External,
                    stage2: false,
                }));
            }
        }
        Ok(())
    }

    fn jit_admits_access(&self, _address: u64, _length: usize, _write: bool) -> Option<bool> {
        self.is_admitted.then_some(true)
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
                add_tags(cpu, BTreeMap::new(), false, false);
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

#[test]
fn tag_blocks_leave_their_base_register_alone() {
    let program = [
        0xd9a0_0022, // stgm x2, [x1]
        0xd9e0_0023, // ldgm x3, [x1]
        0xd960_0024, // ldg x4, [x1]
        0xd920_0026, // stzgm x6, [x1]
        0xd9e0_0025, // ldgm x5, [x1]
        0xd9e0_003f, // ldgm xzr, [x1]
        0xd920_03e6, // stzgm x6, [sp]
        0xd9e0_03e7, // ldgm x7, [sp]
        ADD_X0_1,
    ];
    // Granule 3 of a block of 256 bytes. STZGM uses a block of 64 bytes.
    const BLOCK: u64 = USER_DATA + 0x200;
    const ADDRESS: u64 = BLOCK + 0x38;
    const TAGS: u64 = 0xfedc_ba98_7654_3210;
    for has_tags in [false, true] {
        let name = format!("tags {has_tags}");
        let cpu = compare(&name, tagging_setup(), &program, |cpu| {
            cpu.set_x(1, ADDRESS);
            cpu.set_x(2, TAGS);
            cpu.set_x(4, ADDRESS | 9 << TAG_SHIFT);
            cpu.set_x(6, 0xf5);
            if has_tags {
                add_tags(cpu, BTreeMap::new(), false, false);
            }
        });
        assert!(!took_exception(&cpu), "{name}");
        assert_eq!(cpu.get_x(1), ADDRESS, "{name}: base");
        assert_eq!(cpu.current_sp(), STACK + 0x800, "{name}: SP");
        let expected = if has_tags {
            [
                TAGS,
                ADDRESS | 3 << TAG_SHIFT,
                TAGS & !0xffff | 0x5555,
                0x5555,
            ]
        } else {
            [0, ADDRESS, 0, 0]
        };
        let loaded = [3, 4, 5, 7].map(|register| cpu.get_x(register));
        assert_eq!(loaded, expected, "{name}");
        let mut data = [1; 66];
        cpu.memory.read(PHYSICAL + BLOCK - 1, &mut data).unwrap();
        assert_eq!(data[1..65], [0; 64], "{name}: data");
        assert!(data[0] != 0 && data[65] != 0, "{name}: other data");
        if !has_tags {
            // The interpreter executes the first load and the first store of each
            // of the two pages, which then are in the inline TLB.
            let native = native_instructions(&cpu);
            assert_eq!(native, program.len() as u64 - 4, "{name}: native");
        }
    }
}

#[test]
fn tag_blocks_have_the_size_in_gmid() {
    const MRS_X2_GMID_EL1: u32 = 0xd539_0082;
    for (setup, size) in [(tagging_setup(), 6), (Setup::at(1), 0)] {
        let cpu = compare("GMID_EL1", setup, &[MRS_X2_GMID_EL1, ADD_X0_1], |_| ());
        assert_eq!(cpu.get_x(2), size);
    }
}

/// The memory compares the tag of the address with the one that `STZG`, `STZ2G`
/// and `STGP` have just stored. For `STZGM`, it compares none.
#[test]
fn the_data_behind_a_tag_store_needs_the_new_tag() {
    const ADDRESS: u64 = USER_DATA + 0x100;
    let new_tag = |cpu: &AArch64Cpu, at: u64| cpu.memory.allocation_tag(at).unwrap();
    for (word, source_tag, tag, granules, faults, name) in [
        (0xd960_0822, 3, 3, 1, false, "stzg x2, [x1]"),
        (0xd960_0822, 7, 7, 1, true, "stzg x2, [x1]"),
        (0xd9e0_0822, 3, 3, 2, false, "stz2g x2, [x1]"),
        (0xd9e0_0822, 7, 7, 1, true, "stz2g x2, [x1]"),
        (0x6900_0c22, 7, 3, 1, false, "stgp x2, x3, [x1]"),
        (0xd920_0022, 7, 2, 4, false, "stzgm x2, [x1]"),
    ] {
        let name = format!("{name} with tag {source_tag}");
        let cpu = compare(&name, tagging_setup(), &[ADD_X0_1, word], |cpu| {
            cpu.sysregs.el1.tcr |= TOP_BYTE_IGNORED;
            cpu.set_x(1, ADDRESS | 3 << TAG_SHIFT);
            cpu.set_x(2, 2 | source_tag << TAG_SHIFT);
            cpu.set_x(3, 0);
            let tags = BTreeMap::from([(ADDRESS / GRANULE, 5)]);
            add_tags(cpu, tags, true, false);
        });
        assert_eq!(took_exception(&cpu), faults, "{name}");
        for index in 0..granules + 1 {
            let expected = if index < granules { tag } else { 0 };
            let actual = new_tag(&cpu, ADDRESS + index * GRANULE);
            assert_eq!(actual, expected, "{name}: granule {index}");
        }
    }
}

/// How a tag access uses memory.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TagAccess {
    /// Loads or stores the tags of one or two granules and accesses no data.
    Tags,
    /// Stores the tags and the data of this many granules.
    Data(u64),
    LoadBlock,
    StoreBlock,
}

/// The base register is X1.
const TAG_ACCESSES: [(u32, TagAccess, &str); 17] = [
    (0xd960_0022, TagAccess::Tags, "ldg x2, [x1]"),
    (0xd960_0021, TagAccess::Tags, "ldg x1, [x1]"),
    (0xd920_0822, TagAccess::Tags, "stg x2, [x1]"),
    (0xd920_1422, TagAccess::Tags, "stg x2, [x1], #16"),
    (0xd920_0c22, TagAccess::Tags, "stg x2, [x1, #0]!"),
    (0xd960_0822, TagAccess::Data(1), "stzg x2, [x1]"),
    (0xd960_1422, TagAccess::Data(1), "stzg x2, [x1], #16"),
    (0xd9a0_0822, TagAccess::Tags, "st2g x2, [x1]"),
    (0xd9bf_f422, TagAccess::Tags, "st2g x2, [x1], #-16"),
    (0xd9e0_0822, TagAccess::Data(2), "stz2g x2, [x1]"),
    (0xd9ff_f422, TagAccess::Data(2), "stz2g x2, [x1], #-16"),
    (0x6900_0c22, TagAccess::Data(1), "stgp x2, x3, [x1]"),
    (0x6880_8c22, TagAccess::Data(1), "stgp x2, x3, [x1], #16"),
    (0xd9e0_0022, TagAccess::LoadBlock, "ldgm x2, [x1]"),
    (0xd9e0_0021, TagAccess::LoadBlock, "ldgm x1, [x1]"),
    (0xd9a0_0022, TagAccess::StoreBlock, "stgm x2, [x1]"),
    (0xd920_0022, TagAccess::StoreBlock, "stzgm x2, [x1]"),
];

/// The data of these instructions and the tags of a block have the faults of an
/// ordinary access. The tags of a block are undefined at EL0. No instruction
/// needs the address of a granule.
#[test]
fn tag_accesses_fault_for_their_data_and_for_blocks() {
    const UNDEFINED: (u64, u64) = (EC_UNKNOWN, 0);
    for has_tags in [false, true] {
        let mut sides = [true, false].map(|jit| {
            let mut side = Side::new(tagging_setup(), jit);
            if has_tags {
                add_tags(&mut side.cpu, BTreeMap::new(), false, false);
            }
            side
        });
        for ((tier, run_native), (word, access, name)) in TIERS
            .into_iter()
            .flat_map(|tier| TAG_ACCESSES.map(|access| (tier, access)))
        {
            let is_block = matches!(access, TagAccess::LoadBlock | TagAccess::StoreBlock);
            let stores = matches!(access, TagAccess::Data(_) | TagAccess::StoreBlock);
            let two_granules = access == TagAccess::Data(2);
            let can_fault = access != TagAccess::Tags;
            for (el, address, fault) in [
                (0, USER_DATA + 0x100, None),
                (1, USER_DATA + 0x100, None),
                (1, USER_DATA + 0x108, None),
                (1, UNMAPPED + 0x40, can_fault.then_some(TRANSLATION_LEVEL_3)),
                (
                    0,
                    KERNEL_DATA + 0x40,
                    can_fault.then_some(PERMISSION_LEVEL_3),
                ),
                (
                    1,
                    USER_READ_ONLY + 0x40,
                    stores.then_some(PERMISSION_LEVEL_3),
                ),
                (
                    1,
                    USER_READ_ONLY - GRANULE,
                    two_granules.then_some(PERMISSION_LEVEL_3),
                ),
            ] {
                let context = format!("{tier}, {name} at {address:#x}, EL{el}, tags {has_tags}");
                let cpu = run_both(&mut sides, run_native, word, el, address, &context);
                let write = if stores { WRITE_NOT_READ } else { 0 };
                let data_abort = EC_DATA_ABORT_LOWER + u64::from(el);
                let expected = if is_block && el == 0 {
                    Some(UNDEFINED)
                } else {
                    fault.map(|fault| (data_abort, fault | write))
                };
                assert_eq!(took_exception(cpu), expected.is_some(), "{context}");
                if let Some(expected) = expected {
                    let actual = (exception_class(cpu), syndrome(cpu));
                    assert_eq!(actual, expected, "{context}: ESR");
                }
                let faults = expected.is_some_and(|expected| expected != UNDEFINED);
                if faults && !is_block {
                    let second = address == USER_READ_ONLY - GRANULE;
                    let wrong = address + if second { GRANULE } else { 0 };
                    assert_eq!(cpu.sysregs.el1.far, wrong, "{context}: FAR");
                }
            }
        }
    }
}

/// (word, bytes, whether the memory checks the tag, name). The base register is
/// X1, and all addresses are permitted.
const ACCESSES: [(u32, u64, bool, &str); 41] = [
    (0x3940_0022, 1, true, "ldrb w2, [x1]"),
    (0x7940_0022, 2, true, "ldrh w2, [x1]"),
    (0xb940_0022, 4, true, "ldr w2, [x1]"),
    (0xb980_0022, 4, true, "ldrsw x2, [x1]"),
    (0xf940_0022, 8, true, "ldr x2, [x1]"),
    (0xf840_8422, 8, true, "ldr x2, [x1], #8"),
    (0xf85f_8c22, 8, true, "ldr x2, [x1, #-8]!"),
    (0xf87f_6822, 8, true, "ldr x2, [x1, xzr]"),
    (0x3900_0022, 1, true, "strb w2, [x1]"),
    (0x7900_0022, 2, true, "strh w2, [x1]"),
    (0xb900_0022, 4, true, "str w2, [x1]"),
    (0xf900_0022, 8, true, "str x2, [x1]"),
    (0xf800_8422, 8, true, "str x2, [x1], #8"),
    (0x2940_0c22, 8, true, "ldp w2, w3, [x1]"),
    (0x6940_0c22, 8, true, "ldpsw x2, x3, [x1]"),
    (0xa940_0c22, 16, true, "ldp x2, x3, [x1]"),
    (0x2900_0c22, 8, true, "stp w2, w3, [x1]"),
    (0xa900_0c22, 16, true, "stp x2, x3, [x1]"),
    (0xf840_0822, 8, true, "ldtr x2, [x1]"),
    (0xb800_0822, 4, true, "sttr w2, [x1]"),
    (0xd940_0022, 8, true, "ldapur x2, [x1]"),
    (0x9980_0022, 4, true, "ldapursw x2, [x1]"),
    (0x5900_0022, 2, true, "stlurh w2, [x1]"),
    (0x3d40_0022, 1, true, "ldr b2, [x1]"),
    (0xbd40_0022, 4, true, "ldr s2, [x1]"),
    (0x3dc0_0022, 16, true, "ldr q2, [x1]"),
    (0xfd00_0022, 8, true, "str d2, [x1]"),
    (0x3d80_0022, 16, true, "str q2, [x1]"),
    (0xad40_0c22, 32, true, "ldp q2, q3, [x1]"),
    (0x6d00_0c22, 16, true, "stp d2, d3, [x1]"),
    (0x4c40_7822, 16, true, "ld1 {v2.4s}, [x1]"),
    (0x4c00_8c22, 32, true, "st2 {v2.2d, v3.2d}, [x1]"),
    // The interpreter does not have the memory check these.
    (0xc8df_fc22, 8, false, "ldar x2, [x1]"),
    (0x889f_fc22, 4, false, "stlr w2, [x1]"),
    (0x38bf_c022, 1, false, "ldaprb w2, [x1]"),
    (0xf8e4_0022, 8, false, "ldaddal x4, x2, [x1]"),
    (0x0824_7c22, 8, false, "casp w4, w5, w2, w3, [x1]"),
    (0xc8e4_fc22, 8, false, "casal x4, x2, [x1]"),
    (0x085f_7c22, 1, false, "ldxrb w2, [x1]"),
    (0xc85f_fc22, 8, false, "ldaxr x2, [x1]"),
    (0x8804_7c22, 4, false, "stxr w4, w2, [x1]"),
];

/// Accesses of native code to a memory without host pointers show it the same
/// addresses as those of the interpreter, including the tag in the top byte.
#[test]
fn an_access_with_a_wrong_tag_faults_as_in_the_interpreter() {
    const TAG: u64 = 5;
    const START: u64 = USER_DATA + 0x100;
    // Two granules have the tag, and all others have other ones.
    let tags = BTreeMap::from([(START / GRANULE, 5), (START / GRANULE + 1, 5)]);
    let setup = Setup {
        features: ArmFeatures::armv9_0_base() | ArmFeatures::MTE2,
        // Accesses with acquire or release semantics may cross granules.
        sctlr: SCTLR_M | sctlr::NAA,
        ..Setup::at(1)
    };
    for is_admitted in [false, true] {
        let mut sides = [true, false].map(|jit| {
            let mut side = Side::new(setup, jit);
            side.cpu.sysregs.el1.tcr |= TOP_BYTE_IGNORED;
            add_tags(&mut side.cpu, tags.clone(), true, is_admitted);
            side.permit_vectors();
            side
        });
        for (tier, run_native) in [
            ("region", run_region as fn(&mut AArch64Cpu) -> u64),
            ("instruction", run_instruction),
        ] {
            for (word, bytes, is_checked, name) in ACCESSES {
                for (tag, offset) in [
                    (TAG, 0),
                    (TAG, 32 - bytes),
                    (TAG, 32),
                    (TAG, 16 - bytes % 16),
                    (TAG, 33 - bytes),
                    (TAG + 1, 0),
                    (0, 0),
                ] {
                    // Some accesses have an aligned address or are atomic only in
                    // a block of 16 bytes.
                    if !is_checked && offset % bytes != 0 {
                        continue;
                    }
                    let is_pre_indexed = word & 0x3b20_0c00 == 0x3800_0c00;
                    let address = START + offset | tag << TAG_SHIFT;
                    let base = address + if is_pre_indexed { 8 } else { 0 };
                    let el = (offset & 1) as u8;
                    let context =
                        format!("{tier}, {name} at {address:#x}, EL{el}, admitted: {is_admitted}");
                    for side in &mut sides {
                        side.prepare(word, el, address);
                        side.cpu.set_x(1, base);
                    }
                    let [native, direct] = &mut sides;
                    for _ in 0..run_native(&mut native.cpu) {
                        direct.cpu.step_system().unwrap();
                    }
                    assert_eq!(difference(native, direct), None, "{context}");
                    if direct.cpu.get_pc() == CODE {
                        for side in &mut sides {
                            side.cpu.step_system().unwrap();
                        }
                    }
                    let direct = &sides[1].cpu;
                    let is_wrong = tag != TAG || offset + bytes > 32;
                    assert_eq!(took_exception(direct), is_checked && is_wrong, "{context}");
                    if took_exception(direct) {
                        let first_wrong = if tag == TAG {
                            address.max(START + 32 | tag << TAG_SHIFT)
                        } else {
                            address
                        };
                        assert_eq!(direct.sysregs.el1.far, first_wrong, "{context}: FAR");
                    }
                }
            }
        }
    }
}
