//! Allocation tags of the Memory Tagging Extension.

use std::collections::BTreeMap;
use std::ops::RangeInclusive;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use super::alignment::{
    ALIGNMENT, PERMISSION_LEVEL_3, TIERS, TRANSLATION_LEVEL_3, WRITE_NOT_READ, run_both_after,
    syndrome,
};
use super::encodings::{Side, difference, run_instruction, run_region};
use super::*;
use rax_model_arm::aarch64::control::sctlr;
use rax_model_arm::common::cpu::{AccessType, ArmError, MemoryFaultInfo, MemoryFaultType};
use rax_model_arm::common::memory::{MemResult, TagPage};

pub(super) const TAG_SHIFT: u32 = 56;
pub(super) const GRANULE: u64 = 16;
/// `TCR_EL1.TBI0`: the top byte of an address is not part of the translation.
pub(super) const TOP_BYTE_IGNORED: u64 = 1 << 37;

pub(super) fn tag_of(address: u64) -> u64 {
    address >> TAG_SHIFT & 0xf
}

pub(super) fn tagging_setup() -> Setup {
    let mut setup = Setup::at(1);
    setup.features = ArmFeatures::armv8_5_base() | ArmFeatures::MTE2;
    setup
}

/// Who accesses a memory with tags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Route {
    /// The interpreter.
    Interpreter,
    /// The callbacks of native code.
    Callbacks,
    /// Native code, which gets host pointers to the data and to the tags.
    Inline,
}

impl Route {
    pub(super) const ALL: [Self; 3] = [Self::Interpreter, Self::Callbacks, Self::Inline];
}

/// The tags of 4 KiB, aligned as [`TagPage`] needs it.
#[derive(Debug)]
#[repr(align(256))]
struct TagBytes([AtomicU8; TagPage::GRANULES]);

/// The allocation tags of the physical memory, which several CPUs may share.
#[derive(Debug)]
pub(super) struct TagStore {
    pages: Vec<TagBytes>,
    /// How often a CPU asked for a tag, stored one or had some compared. Native code
    /// does it without a call.
    calls: AtomicU64,
}

impl TagStore {
    /// `tags` has the tag of each granule of the virtual pages that are mapped to
    /// [`PHYSICAL`]. The other granules have tag zero.
    pub(super) fn new(tags: BTreeMap<u64, u8>) -> Arc<Self> {
        let pages = (0..RAM_BYTES / 4096).map(|_| TagBytes([const { AtomicU8::new(0) }; _]));
        let store = Self {
            pages: pages.collect(),
            calls: AtomicU64::new(0),
        };
        for (granule, tag) in tags {
            store.set_tag(granule * GRANULE, tag.into());
        }
        Arc::new(store)
    }

    fn at(&self, physical: u64) -> &AtomicU8 {
        &self.pages[(physical >> 12) as usize].0[(physical >> 4) as usize % TagPage::GRANULES]
    }

    /// The tag of the granule of the virtual address `address`.
    pub(super) fn tag(&self, address: u64) -> u64 {
        self.at(PHYSICAL + address).load(Ordering::Relaxed).into()
    }

    pub(super) fn set_tag(&self, address: u64, tag: u64) {
        self.at(PHYSICAL + address)
            .store(tag as u8, Ordering::Relaxed);
    }

    pub(super) fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    fn count_call(&self) {
        self.calls.fetch_add(1, Ordering::Relaxed);
    }
}

/// Memory that has an allocation tag for each granule.
#[derive(Debug)]
struct TaggedMemory {
    ram: Box<dyn ArmMemory>,
    tags: Arc<TagStore>,
    /// Whether accesses fail if their address has another tag.
    is_checked: bool,
    route: Route,
}

/// Put the memory of `cpu` behind one that has tags. An access needs the tag of its
/// granules if the memory `is_checked`.
pub(super) fn add_tags(
    cpu: &mut AArch64Cpu,
    tags: BTreeMap<u64, u8>,
    is_checked: bool,
    route: Route,
) -> Arc<TagStore> {
    let tags = TagStore::new(tags);
    share_tags(cpu, &tags, is_checked, route);
    tags
}

/// As [`add_tags`] with tags that another CPU may have too.
pub(super) fn share_tags(
    cpu: &mut AArch64Cpu,
    tags: &Arc<TagStore>,
    is_checked: bool,
    route: Route,
) {
    let ram = std::mem::replace(&mut cpu.memory, Box::new(FlatMemory::new(0, 0)));
    cpu.memory = Box::new(TaggedMemory {
        ram,
        tags: Arc::clone(tags),
        is_checked,
        route,
    });
}

impl ArmMemory for TaggedMemory {
    fn allocation_tag(&self, address: u64) -> Result<u8, ArmError> {
        self.tags.count_call();
        Ok(self.tags.at(address).load(Ordering::Relaxed))
    }

    fn set_allocation_tag(&mut self, address: u64, tag: u8) -> Result<(), ArmError> {
        self.tags.count_call();
        self.tags.at(address).store(tag, Ordering::Relaxed);
        Ok(())
    }

    fn check_tags(
        &self,
        address: u64,
        physical: u64,
        bytes: usize,
        write: bool,
    ) -> Result<(), ArmError> {
        self.tags.count_call();
        for byte in 0..bytes as u64 {
            let address = address.wrapping_add(byte);
            let tag = self.tags.at(physical + byte).load(Ordering::Relaxed);
            if self.is_checked && u64::from(tag) != tag_of(address) {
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
        (self.route != Route::Interpreter).then_some(true)
    }

    fn jit_ram_page_host_ptr(&self, page: u64, write: bool) -> Option<*mut u8> {
        if self.route != Route::Inline {
            return None;
        }
        self.ram.jit_ram_page_host_ptr(page, write)
    }

    fn jit_tag_page(&self, page: u64) -> Option<TagPage> {
        let tags = NonNull::from(&self.tags.pages[(page >> 12) as usize].0);
        TagPage::new(tags.cast(), self.is_checked)
    }

    fn has_unknown_writers(&self) -> bool {
        self.ram.has_unknown_writers()
    }

    fn has_concurrent_writers(&self) -> bool {
        self.ram.has_concurrent_writers()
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

/// Give all granules of the data pages `tag`, and the addresses in the registers
/// `bases` as well.
pub(super) fn tag_data(cpu: &mut AArch64Cpu, bases: RangeInclusive<u32>, tag: u64) {
    for address in (USER_DATA..VECTORS + 0x1000).step_by(GRANULE as usize) {
        let physical = PHYSICAL + address;
        cpu.memory.set_allocation_tag(physical, tag as u8).unwrap();
    }
    for base in bases {
        let address = cpu.get_x(base as u8);
        cpu.set_x(base as u8, address | tag << TAG_SHIFT);
    }
}

/// Let native code access the pages of the `length` bytes at `address` as far as they
/// are permitted.
pub(super) fn fill_tlb(cpu: &mut AArch64Cpu, address: u64, length: u64) {
    if cpu.execution.disabled {
        return;
    }
    // The first code in a page takes the permission for all stores back.
    cpu.jit_register_code_page(PHYSICAL + CODE);
    let last = address + length - 1;
    let pages = if address >> 12 == last >> 12 { 1 } else { 2 };
    for &address in &[address, last][..pages] {
        for write in [false, true] {
            for unprivileged in [false, true] {
                cpu.jit_cache_page(address, write, unprivileged);
            }
        }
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
    let run = |route: Option<Route>| {
        let name = format!("tags {route:?}");
        let cpu = compare(&name, tagging_setup(), &program, |cpu| {
            for register in 1..=9 {
                cpu.set_x(register, 0);
            }
            cpu.set_x(5, USER_DATA);
            cpu.set_x(6, 0x1f); // the lowest tag is 5
            if let Some(route) = route {
                add_tags(cpu, BTreeMap::new(), false, route);
            }
        });
        assert_eq!(tag_of(cpu.get_x(1)), 5, "{name}");
        assert_eq!(cpu.get_x(5), USER_DATA + 80, "{name}");
        assert_eq!(cpu.get_x(9), 0, "{name}: second granule of STZ2G");
        let native = native_instructions(&cpu);
        if matches!(route, None | Some(Route::Inline)) {
            // The first load and the first store of the page fill the TLB.
            assert_eq!(native, program.len() as u64 - 2, "{name}: native");
        } else {
            assert!(native > 0, "{name}: native");
        }
        [2, 3, 4, 7, 8].map(|register| tag_of(cpu.get_x(register)))
    };
    assert_eq!(run(None), [0; 5]);
    for route in Route::ALL {
        // STGP stores the tag of its address, which is zero.
        assert_eq!(run(Some(route)), [5, 5, 5, 5, 0]);
    }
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
    for route in [None].into_iter().chain(Route::ALL.map(Some)) {
        let has_tags = route.is_some();
        let name = format!("tags {route:?}");
        let cpu = compare(&name, tagging_setup(), &program, |cpu| {
            cpu.set_x(1, ADDRESS);
            cpu.set_x(2, TAGS);
            cpu.set_x(4, ADDRESS | 9 << TAG_SHIFT);
            cpu.set_x(6, 0xf5);
            if let Some(route) = route {
                add_tags(cpu, BTreeMap::new(), false, route);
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
        if matches!(route, None | Some(Route::Inline)) {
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

/// The instructions that store tags compare none, not even that of their address
/// with the one before the store or behind it.
#[test]
fn an_instruction_that_stores_tags_compares_none() {
    const ADDRESS: u64 = USER_DATA + 0x100;
    const ADDRESS_TAG: u64 = 3;
    for (word, tag, granules, zeroed, name) in [
        (0xd920_0822_u32, 7_u8, 1_u64, 0_u64, "stg x2, [x1]"),
        (0xd9a0_0822, 7, 2, 0, "st2g x2, [x1]"),
        (0xd960_0822, 7, 1, 16, "stzg x2, [x1]"),
        (0xd9e0_0822, 7, 2, 32, "stz2g x2, [x1]"),
        (0x6900_0c22, 3, 1, 0, "stgp x2, x3, [x1]"),
        (0xd920_0022, 2, 4, 64, "stzgm x2, [x1]"),
        (0xd50b_7461, 3, 4, 0, "dc gva, x1"),
        (0xd50b_7481, 3, 4, 64, "dc gzva, x1"),
    ] {
        for route in Route::ALL {
            const OTHER_BLOCK: u64 = ADDRESS + 0x200;
            let name = format!("{name}, {route:?}");
            // The first of the two stores lets native code do the second one.
            let program = [
                ADD_X0_1,
                word,
                0xaa04_03e1, // mov x1, x4
                word,
            ];
            let cpu = compare(&name, tagging_setup(), &program, |cpu| {
                cpu.sysregs.el1.tcr |= TOP_BYTE_IGNORED;
                cpu.set_x(1, OTHER_BLOCK | ADDRESS_TAG << TAG_SHIFT);
                cpu.set_x(2, 2 | 7 << TAG_SHIFT);
                cpu.set_x(3, 0x33);
                cpu.set_x(4, ADDRESS | ADDRESS_TAG << TAG_SHIFT);
                let tags = BTreeMap::from([(ADDRESS / GRANULE, 5)]);
                add_tags(cpu, tags, true, route);
            });
            assert!(!took_exception(&cpu), "{name}");
            let tag_at = |address| cpu.memory.allocation_tag(PHYSICAL + address).unwrap();
            for index in 0..granules + 1 {
                let expected = if index < granules { tag } else { 0 };
                for block in [ADDRESS, OTHER_BLOCK] {
                    let actual = tag_at(block + index * GRANULE);
                    assert_eq!(actual, expected, "{name}: granule {index} of {block:#x}");
                }
            }
            let mut data = [0; 65];
            cpu.memory.read(PHYSICAL + ADDRESS, &mut data).unwrap();
            let zeros = data.iter().take_while(|&&byte| byte == 0).count() as u64;
            assert_eq!(zeros, zeroed, "{name}: zeroed bytes");
            if route == Route::Inline {
                assert_eq!(native_instructions(&cpu), 3, "{name}: native");
            }
        }
    }
}

/// `DC ZVA` compares the tags of its whole block.
#[test]
fn dc_zva_needs_the_tags_of_its_block() {
    const DC_ZVA_X1: u32 = 0xd50b_7421;
    const BLOCK: u64 = USER_DATA + 0x100;
    const TAG: u64 = 3;
    // A block whose granules have the right tag lets native code do the next one.
    let program = [
        ADD_X0_1,
        DC_ZVA_X1,
        0xaa04_03e1, // mov x1, x4
        DC_ZVA_X1,
    ];
    let blocks = [BLOCK + 0x80, BLOCK];
    let wrong_granules = [None, Some(0), Some(1), Some(2), Some(3)];
    for (route, wrong_granule) in Route::ALL
        .into_iter()
        .flat_map(|route| wrong_granules.map(|granule| (route, granule)))
    {
        let name = format!("dc zva, granule {wrong_granule:?} has another tag, {route:?}");
        let cpu = compare(&name, tagging_setup(), &program, |cpu| {
            cpu.sysregs.el1.tcr |= TOP_BYTE_IGNORED;
            let [first, second] = blocks.map(|block| block + 0x18 | TAG << TAG_SHIFT);
            cpu.set_x(1, first);
            cpu.set_x(4, second);
            let tags = (0..4)
                .flat_map(|granule| blocks.map(|block| block / GRANULE + granule))
                .filter(|&granule| {
                    wrong_granule.is_none_or(|wrong| granule != BLOCK / GRANULE + wrong)
                })
                .map(|granule| (granule, TAG as u8));
            add_tags(cpu, tags.collect(), true, route);
        });
        assert_eq!(took_exception(&cpu), wrong_granule.is_some(), "{name}");
        if took_exception(&cpu) {
            assert_eq!(syndrome(&cpu) & WRITE_NOT_READ, WRITE_NOT_READ, "{name}");
        } else if route == Route::Inline {
            assert_eq!(native_instructions(&cpu), 3, "{name}: native");
        }
    }
}

/// How a tag access uses memory.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TagAccess {
    Load,
    /// Stores the tags of this many granules, and perhaps their data.
    Store(u64),
    LoadBlock,
    StoreBlock,
}

/// The base register is X1.
const TAG_ACCESSES: [(u32, TagAccess, &str); 17] = [
    (0xd960_0022, TagAccess::Load, "ldg x2, [x1]"),
    (0xd960_0021, TagAccess::Load, "ldg x1, [x1]"),
    (0xd920_0822, TagAccess::Store(1), "stg x2, [x1]"),
    (0xd920_1422, TagAccess::Store(1), "stg x2, [x1], #16"),
    (0xd920_0c22, TagAccess::Store(1), "stg x2, [x1, #0]!"),
    (0xd960_0822, TagAccess::Store(1), "stzg x2, [x1]"),
    (0xd960_1422, TagAccess::Store(1), "stzg x2, [x1], #16"),
    (0xd9a0_0822, TagAccess::Store(2), "st2g x2, [x1]"),
    (0xd9bf_f422, TagAccess::Store(2), "st2g x2, [x1], #-16"),
    (0xd9e0_0822, TagAccess::Store(2), "stz2g x2, [x1]"),
    (0xd9ff_f422, TagAccess::Store(2), "stz2g x2, [x1], #-16"),
    (0x6900_0c22, TagAccess::Store(1), "stgp x2, x3, [x1]"),
    (0x6880_8c22, TagAccess::Store(1), "stgp x2, x3, [x1], #16"),
    (0xd9e0_0022, TagAccess::LoadBlock, "ldgm x2, [x1]"),
    (0xd9e0_0021, TagAccess::LoadBlock, "ldgm x1, [x1]"),
    (0xd9a0_0022, TagAccess::StoreBlock, "stgm x2, [x1]"),
    (0xd920_0022, TagAccess::StoreBlock, "stzgm x2, [x1]"),
];

/// A tag has the faults of data at its granule (`AArch64.TranslateAddress` in
/// `MemTag[]`), whether the memory has tags or not. A store needs the address of
/// a granule. The tags of a block are undefined at EL0.
#[test]
fn tag_accesses_have_the_faults_of_data() {
    const UNDEFINED: (u64, u64) = (EC_UNKNOWN, 0);
    for route in [None].into_iter().chain(Route::ALL.map(Some)) {
        let mut sides = [true, false].map(|jit| {
            let mut side = Side::new(tagging_setup(), jit);
            if let Some(route) = route {
                add_tags(&mut side.cpu, BTreeMap::new(), false, route);
            }
            side
        });
        for ((tier, run_native), (word, access, name)) in TIERS
            .into_iter()
            .flat_map(|tier| TAG_ACCESSES.map(|access| (tier, access)))
        {
            let is_block = matches!(access, TagAccess::LoadBlock | TagAccess::StoreBlock);
            let stores = matches!(access, TagAccess::Store(_) | TagAccess::StoreBlock);
            let two_granules = access == TagAccess::Store(2);
            let needs_granule = matches!(access, TagAccess::Store(_));
            for (el, address, fault) in [
                (0, USER_DATA + 0x100, None),
                (1, USER_DATA + 0x100, None),
                (1, USER_DATA + 0x108, needs_granule.then_some(ALIGNMENT)),
                (0, USER_DATA + 0x101, needs_granule.then_some(ALIGNMENT)),
                (1, UNMAPPED + 0x40, Some(TRANSLATION_LEVEL_3)),
                (0, KERNEL_DATA + 0x40, Some(PERMISSION_LEVEL_3)),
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
                let context = format!("{tier}, {name} at {address:#x}, EL{el}, tags {route:?}");
                let warm_up = |cpu: &mut AArch64Cpu| fill_tlb(cpu, address, 32);
                let cpu =
                    run_both_after(&mut sides, warm_up, run_native, word, el, address, &context);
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

/// (word, bytes, whether the access is atomic, name). The base register is X1. All
/// addresses are permitted, or those in a block of 16 bytes for an atomic access.
const ACCESSES: [(u32, u64, bool, &str); 41] = [
    (0x3940_0022, 1, false, "ldrb w2, [x1]"),
    (0x7940_0022, 2, false, "ldrh w2, [x1]"),
    (0xb940_0022, 4, false, "ldr w2, [x1]"),
    (0xb980_0022, 4, false, "ldrsw x2, [x1]"),
    (0xf940_0022, 8, false, "ldr x2, [x1]"),
    (0xf840_8422, 8, false, "ldr x2, [x1], #8"),
    (0xf85f_8c22, 8, false, "ldr x2, [x1, #-8]!"),
    (0xf87f_6822, 8, false, "ldr x2, [x1, xzr]"),
    (0x3900_0022, 1, false, "strb w2, [x1]"),
    (0x7900_0022, 2, false, "strh w2, [x1]"),
    (0xb900_0022, 4, false, "str w2, [x1]"),
    (0xf900_0022, 8, false, "str x2, [x1]"),
    (0xf800_8422, 8, false, "str x2, [x1], #8"),
    (0x2940_0c22, 8, false, "ldp w2, w3, [x1]"),
    (0x6940_0c22, 8, false, "ldpsw x2, x3, [x1]"),
    (0xa940_0c22, 16, false, "ldp x2, x3, [x1]"),
    (0x2900_0c22, 8, false, "stp w2, w3, [x1]"),
    (0xa900_0c22, 16, false, "stp x2, x3, [x1]"),
    (0xf840_0822, 8, false, "ldtr x2, [x1]"),
    (0xb800_0822, 4, false, "sttr w2, [x1]"),
    (0xd940_0022, 8, false, "ldapur x2, [x1]"),
    (0x9980_0022, 4, false, "ldapursw x2, [x1]"),
    (0x5900_0022, 2, false, "stlurh w2, [x1]"),
    (0x3d40_0022, 1, false, "ldr b2, [x1]"),
    (0xbd40_0022, 4, false, "ldr s2, [x1]"),
    (0x3dc0_0022, 16, false, "ldr q2, [x1]"),
    (0xfd00_0022, 8, false, "str d2, [x1]"),
    (0x3d80_0022, 16, false, "str q2, [x1]"),
    (0xad40_0c22, 32, false, "ldp q2, q3, [x1]"),
    (0x6d00_0c22, 16, false, "stp d2, d3, [x1]"),
    (0x4c40_7822, 16, false, "ld1 {v2.4s}, [x1]"),
    (0x4c00_8c22, 32, false, "st2 {v2.2d, v3.2d}, [x1]"),
    (0xc8df_fc22, 8, false, "ldar x2, [x1]"),
    (0x889f_fc22, 4, false, "stlr w2, [x1]"),
    (0x38bf_c022, 1, false, "ldaprb w2, [x1]"),
    (0xf8e4_0022, 8, true, "ldaddal x4, x2, [x1]"),
    (0x0824_7c22, 8, true, "casp w4, w5, w2, w3, [x1]"),
    (0xc8e4_fc22, 8, true, "casal x4, x2, [x1]"),
    (0x085f_7c22, 1, true, "ldxrb w2, [x1]"),
    (0xc85f_fc22, 8, true, "ldaxr x2, [x1]"),
    (0x8804_7c22, 4, true, "stxr w4, w2, [x1]"),
];

/// Whether native code has to call the runtime, which gets its monitor at the end of a
/// region.
fn is_exclusive(name: &str) -> bool {
    name.contains("xr")
}

/// Native code compares tags itself if the memory lets it. Otherwise its accesses show
/// the memory the same addresses as those of the interpreter, including the tag in the
/// top byte.
#[test]
fn an_access_with_a_wrong_tag_faults_as_in_the_interpreter() {
    const TAG: u64 = 5;
    const START: u64 = USER_DATA + 0x100;
    // Two granules have the tag, and all others have other ones.
    let tags = BTreeMap::from([(START / GRANULE, 5), (START / GRANULE + 1, 5)]);
    let setup = Setup {
        features: ArmFeatures::armv9_0_base() | ArmFeatures::MTE2 | ArmFeatures::LSE2,
        // Accesses with acquire or release semantics may cross granules.
        sctlr: SCTLR_M | sctlr::NAA,
        ..Setup::at(1)
    };
    for route in Route::ALL {
        let mut stores = Vec::new();
        let mut sides = [true, false].map(|jit| {
            let mut side = Side::new(setup, jit);
            side.cpu.sysregs.el1.tcr |= TOP_BYTE_IGNORED;
            stores.push(add_tags(&mut side.cpu, tags.clone(), true, route));
            side.permit_vectors();
            side
        });
        let native_tags = &stores[0];
        for (tier, run_native) in [
            ("region", run_region as fn(&mut AArch64Cpu) -> u64),
            ("instruction", run_instruction),
        ] {
            for (word, bytes, is_atomic, name) in ACCESSES {
                for (tag, offset) in [
                    (TAG, 0),
                    (TAG, 32 - bytes),
                    (TAG, 32),
                    (TAG, 16 - bytes % 16),
                    (TAG, 33 - bytes),
                    (TAG + 1, 0),
                    (0, 0),
                ] {
                    if is_atomic && offset % GRANULE + bytes > GRANULE {
                        continue;
                    }
                    let is_pre_indexed = word & 0x3b20_0c00 == 0x3800_0c00;
                    let address = START + offset | tag << TAG_SHIFT;
                    let base = address + if is_pre_indexed { 8 } else { 0 };
                    let el = (offset & 1) as u8;
                    let context = format!("{tier}, {name} at {address:#x}, EL{el}, {route:?}");
                    for side in &mut sides {
                        side.prepare(word, el, address);
                        side.cpu.set_x(1, base);
                        fill_tlb(&mut side.cpu, address, bytes);
                    }
                    let [native, direct] = &mut sides;
                    let calls = native_tags.calls();
                    let attempts = run_native(&mut native.cpu);
                    if route == Route::Inline
                        && attempts > 1
                        && !is_exclusive(name)
                        && !took_exception(&native.cpu)
                    {
                        let calls = native_tags.calls() - calls;
                        assert_eq!(calls, 0, "{context}: calls for tags");
                    }
                    for _ in 0..attempts {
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
                    assert_eq!(took_exception(direct), is_wrong, "{context}");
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

/// The top byte of an address only counts for the tag while `TCR_ELx.TBI` is set, and
/// an address with a tag follows the changes of the page table like one without.
#[test]
fn an_address_with_a_tag_uses_the_current_translation() {
    const LDR_X9: u32 = 0xf940_0029; // ldr x9, [x1]
    const STR_X10: u32 = 0xf900_002a; // str x10, [x1]
    const STORE_DESCRIPTOR: u32 = 0xf900_00c8; // str x8, [x6]
    const MSR_TCR_X7: u32 = 0xd518_2047;
    const TLBI_VMALLE1: u32 = 0xd508_871f;
    const TLBI_VAAE1_X7: u32 = 0xd508_8767;
    const TABLE: u64 = 0xb000;
    const ADDRESS: u64 = USER_DATA + 0x100;
    const TAG: u64 = 5;
    const VALUE: u64 = 0x5678;
    const TRANSLATION_LEVEL_0: u64 = 0b00_0100;
    const EXTERNAL: u64 = 0b01_0000;
    let own = PHYSICAL | PAGE;
    let by_address = (TLBI_VAAE1_X7, ADDRESS >> 12);
    let all = (TLBI_VMALLE1, 0);
    for (change, name, descriptor, word, fault) in [
        (
            all,
            "the same page",
            USER_DATA | own | READ_WRITE,
            LDR_X9,
            None,
        ),
        (
            by_address,
            "another page",
            OTHER_DATA | own | READ_WRITE,
            LDR_X9,
            None,
        ),
        (
            by_address,
            "a page with other tags",
            KERNEL_DATA | own | READ_WRITE,
            LDR_X9,
            Some(EXTERNAL),
        ),
        (
            by_address,
            "read-only",
            USER_DATA | own | READ_ONLY,
            STR_X10,
            Some(PERMISSION_LEVEL_3 | WRITE_NOT_READ),
        ),
        (all, "unmapped", 0, LDR_X9, Some(TRANSLATION_LEVEL_3)),
        (
            (MSR_TCR_X7, 0),
            "without TBI",
            USER_DATA | own | READ_WRITE,
            LDR_X9,
            Some(TRANSLATION_LEVEL_0),
        ),
    ] {
        let (change, operand) = change;
        let program = [
            LDR_X9,
            STR_X10,
            STORE_DESCRIPTOR,
            change,
            0xd503_3b9f, // dsb ish
            0xd503_3fdf, // isb
            word,
            ADD_X0_1,
        ];
        for (route, is_checked) in Route::ALL
            .into_iter()
            .flat_map(|route| [true, false].map(|is_checked| (route, is_checked)))
        {
            let context = format!("{name}, {route:?}, checked {is_checked}");
            let cpu = compare(&context, tagging_setup(), &program, |cpu| {
                let table = LEVEL3_TABLE | PAGE | KERNEL_READ_WRITE;
                map_page(cpu.memory.as_mut(), TABLE, table);
                let other = PHYSICAL + OTHER_DATA + (ADDRESS & 0xfff);
                cpu.memory.write_u64(other, VALUE).unwrap();
                cpu.sysregs.el1.tcr |= TOP_BYTE_IGNORED;
                cpu.update_mmu_config();
                let tags = [USER_DATA, OTHER_DATA]
                    .map(|page| ((page | ADDRESS & 0xfff) / GRANULE, TAG as u8));
                add_tags(cpu, BTreeMap::from(tags), is_checked, route);
                cpu.set_x(1, ADDRESS | TAG << TAG_SHIFT);
                cpu.set_x(6, TABLE + (USER_DATA >> 12) * 8);
                cpu.set_x(7, operand);
                if change == MSR_TCR_X7 {
                    cpu.set_x(7, cpu.sysregs.el1.tcr & !TOP_BYTE_IGNORED);
                }
                cpu.set_x(8, descriptor);
                fill_tlb(cpu, ADDRESS | TAG << TAG_SHIFT, 8);
                if !cpu.execution.disabled {
                    let tlb = &cpu.jit.fast_tlb;
                    let is_native = tlb.has_native_store(1, cpu.get_x(1), 8);
                    assert_eq!(is_native, route == Route::Inline, "{context}");
                }
            });
            let fault = fault.filter(|&fault| fault != EXTERNAL || is_checked);
            assert_eq!(took_exception(&cpu), fault.is_some(), "{context}");
            if let Some(fault) = fault {
                assert_eq!(syndrome(&cpu), fault, "{context}: ESR");
                assert_eq!(cpu.sysregs.el1.far, cpu.get_x(1), "{context}: FAR");
            } else if name == "another page" {
                assert_eq!(cpu.get_x(9), VALUE, "{context}");
            }
        }
    }
}

/// (word, whether it compares tags, name). The base register is SP, which no key has
/// signed if the CPU does not use any.
const STACK_ACCESSES: [(u32, bool, &str); 19] = [
    (0xf820_07e2, false, "ldraa x2, [sp]"),
    (0xf820_0fe2, true, "ldraa x2, [sp]!"),
    (0xf940_03e2, false, "ldr x2, [sp]"),
    (0xf900_07e2, false, "str x2, [sp, #8]"),
    (0xf841_0fe2, true, "ldr x2, [sp, #16]!"),
    (0xf863_6be2, true, "ldr x2, [sp, x3]"),
    (0xa940_0fe2, false, "ldp x2, x3, [sp]"),
    (0xa8c1_0fe2, true, "ldp x2, x3, [sp], #16"),
    (0xa9bf_0fe2, true, "stp x2, x3, [sp, #-16]!"),
    (0xc8df_ffe2, false, "ldar x2, [sp]"),
    (0xc89f_ffe2, false, "stlr x2, [sp]"),
    (0xc85f_7fe2, false, "ldxr x2, [sp]"),
    (0xf8e4_03e2, false, "ldaddal x4, x2, [sp]"),
    (0x3dc0_03e2, false, "ldr q2, [sp]"),
    (0x4c40_7be2, false, "ld1 {v2.4s}, [sp]"),
    (0x4cdf_7be2, true, "ld1 {v2.4s}, [sp], #16"),
    (0x8580_43e2, false, "ldr z2, [sp]"),
    (0xe580_43e2, false, "str z2, [sp]"),
    (0x5800_0082, false, "ldr x2, .+16"),
];

/// A constant offset from SP or the PC cannot leave the object that it belongs
/// to, so these accesses compare no tags (`tag_checked` in
/// `docs/architecture/arm/asl/arm_instrs.asl`).
#[test]
fn constant_offsets_from_the_stack_pointer_compare_no_tags() {
    let setup = Setup {
        features: ArmFeatures::armv9_0_base() | ArmFeatures::MTE2,
        ..Setup::at(1)
    };
    for route in Route::ALL {
        let mut stores = Vec::new();
        let mut sides = [true, false].map(|jit| {
            let mut side = Side::new(setup, jit);
            side.cpu.sysregs.el1.tcr |= TOP_BYTE_IGNORED;
            // Each address has a wrong tag.
            let pages = (0..0x1000 / GRANULE)
                .flat_map(|granule| [STACK, CODE].map(|page| (page / GRANULE + granule, 1)));
            stores.push(add_tags(&mut side.cpu, pages.collect(), true, route));
            side.permit_vectors();
            side
        });
        let native_tags = &stores[0];
        for (tier, run_native) in [
            ("region", run_region as fn(&mut AArch64Cpu) -> u64),
            ("instruction", run_instruction),
        ] {
            for (word, compares, name) in STACK_ACCESSES {
                let context = format!("{tier}, {name}, {route:?}");
                for side in &mut sides {
                    side.prepare(word, 1, 1);
                    side.cpu.set_x(3, 0x20);
                    for page in [STACK + 0x800, CODE] {
                        fill_tlb(&mut side.cpu, page, 1);
                    }
                }
                let [native, direct] = &mut sides;
                let calls = native_tags.calls();
                let attempts = run_native(&mut native.cpu);
                if route == Route::Inline
                    && attempts > 1
                    && !is_exclusive(name)
                    && !took_exception(&native.cpu)
                {
                    let calls = native_tags.calls() - calls;
                    assert_eq!(calls, 0, "{context}: calls for tags");
                }
                for _ in 0..attempts {
                    direct.cpu.step_system().unwrap();
                }
                assert_eq!(difference(native, direct), None, "{context}");
                if direct.cpu.get_pc() == CODE {
                    for side in &mut sides {
                        side.cpu.step_system().unwrap();
                    }
                }
                assert_eq!(took_exception(&sides[1].cpu), compares, "{context}");
                assert_eq!(difference(&sides[0], &sides[1]), None, "{context}");
            }
        }
    }
}
