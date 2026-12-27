//! Tests of the byte order of data, which CPSR.E selects.
//!
//! The expected values follow the pseudocode in
//! `docs/architecture/arm/asl`: `MemA` and `MemU` reverse the bytes of each
//! access of big-endian data, and an access has the size of an element. A
//! doubleword of a floating-point register has the word at the lower address
//! in its upper half then, and LDRD and LDREXD load two words.

use super::differential::{check, interpret};
use super::env::{CODE, RAM_BASE, TestEnv};
use super::pairs::sharing;
use super::sync::{DATA, OTHER_PAGE, looping, v7};
use crate::aarch32::system::cp15::Sctlr;
use Place::{Core, Double, Single};
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

/// Bytes at [`DATA`] with known values.
const SIZE: u32 = 72;

/// A register of the CPU.
#[derive(Clone, Copy, Debug)]
enum Place {
    Core(usize),
    Single(usize),
    Double(usize),
}

impl Place {
    fn read(self, env: &TestEnv) -> u64 {
        let single = |register: usize| {
            let double = env.cpu.vfp.dregs[register / 2];
            double >> (32 * (register % 2)) & 0xffff_ffff
        };
        match self {
            Core(register) => env.cpu.regs[register].into(),
            Single(register) => single(register),
            Double(register) => env.cpu.vfp.dregs[register],
        }
    }
}

/// The byte at `DATA + offset`. Those with an even offset are negative.
fn byte(offset: u32) -> u8 {
    offset as u8 | if offset % 2 == 0 { 0x80 } else { 0 }
}

/// The byte order of one test.
#[derive(Clone, Copy, Debug)]
struct Order {
    big_endian: bool,
}

impl Order {
    /// The element of `size` bytes at `DATA + offset`.
    fn element(self, offset: u32, size: u32) -> u64 {
        let mut bytes: Vec<u8> = (offset..offset + size).map(byte).collect();
        if !self.big_endian {
            bytes.reverse();
        }
        bytes
            .iter()
            .fold(0, |value, &byte| value << 8 | u64::from(byte))
    }

    /// The same with its sign extended to 32 bits.
    fn signed_halfword(self, offset: u32) -> u64 {
        u64::from(self.element(offset, 2) as u16 as i16 as u32)
    }

    /// A D register with the elements of `size` bytes from these offsets, the
    /// lowest element first.
    fn elements(self, size: u32, offsets: &[u32]) -> u64 {
        assert_eq!(offsets.len() as u32 * size, 8);
        offsets.iter().enumerate().fold(0, |value, (index, &at)| {
            value | self.element(at, size) << (8 * size * index as u32)
        })
    }

    /// D registers from consecutive elements of `size` bytes.
    fn array(self, size: u32, registers: std::ops::Range<usize>) -> Vec<(Place, u64)> {
        let first = registers.start;
        let elements = 8 / size;
        registers
            .map(|register| {
                let start = (register - first) as u32 * 8;
                let offsets: Vec<u32> = (0..elements)
                    .map(|element| start + element * size)
                    .collect();
                (Double(register), self.elements(size, &offsets))
            })
            .collect()
    }

    /// D registers from structures of one element of `size` bytes for each.
    fn structures(self, size: u32, registers: std::ops::Range<usize>) -> Vec<(Place, u64)> {
        let first = registers.start;
        let distance = registers.len() as u32 * size;
        registers
            .map(|register| {
                let start = (register - first) as u32 * size;
                let offsets: Vec<u32> = (0..8 / size)
                    .map(|element| start + element * distance)
                    .collect();
                (Double(register), self.elements(size, &offsets))
            })
            .collect()
    }
}

/// A load from [R8], and a store of the same `bytes` to [R10].
struct Transfer {
    name: &'static str,
    load: u32,
    store: u32,
    bytes: u32,
    loaded: Vec<(Place, u64)>,
}

fn transfers(order: Order) -> Vec<Transfer> {
    let word = |offset| order.element(offset, 4);
    let transfer = |name, load, store, bytes, loaded| Transfer {
        name,
        load,
        store,
        bytes,
        loaded,
    };
    // VLD2.32 {d0-d3} has two registers for each element of a structure.
    let pairs = [
        (Double(0), order.elements(4, &[0, 8])),
        (Double(1), order.elements(4, &[16, 24])),
        (Double(2), order.elements(4, &[4, 12])),
        (Double(3), order.elements(4, &[20, 28])),
    ];
    let words = |registers: std::ops::Range<usize>, place: fn(usize) -> Place| {
        let first = registers.start;
        registers
            .map(|register| (place(register), word((register - first) as u32 * 4)))
            .collect::<Vec<_>>()
    };
    vec![
        // ldr r0, [r8]; str r0, [r10]
        transfer("word", 0xe598_0000, 0xe58a_0000, 4, words(0..1, Core)),
        // ldrh r1, [r8]; strh r1, [r10]
        transfer(
            "halfword",
            0xe1d8_10b0,
            0xe1ca_10b0,
            2,
            vec![(Core(1), order.element(0, 2))],
        ),
        // ldrsh r2, [r8]; strh r2, [r10]
        transfer(
            "signed halfword",
            0xe1d8_20f0,
            0xe1ca_20b0,
            2,
            vec![(Core(2), order.signed_halfword(0))],
        ),
        // ldrb r3, [r8]; strb r3, [r10]
        transfer(
            "byte",
            0xe5d8_3000,
            0xe5ca_3000,
            1,
            vec![(Core(3), order.element(0, 1))],
        ),
        // ldrd r4, r5, [r8]; strd r4, r5, [r10]
        transfer("two words", 0xe1c8_40d0, 0xe1ca_40f0, 8, words(4..6, Core)),
        // ldm r8, {r0-r5}; stm r10, {r0-r5}
        transfer(
            "register list",
            0xe898_003f,
            0xe88a_003f,
            24,
            words(0..6, Core),
        ),
        // vldr s1, [r8]; vstr s1, [r10]
        transfer("single", 0xedd8_0a00, 0xedca_0a00, 4, words(1..2, Single)),
        // vldr d1, [r8]; vstr d1, [r10]
        transfer("double", 0xed98_1b00, 0xed8a_1b00, 8, order.array(8, 1..2)),
        // vldm r8, {s4-s7}; vstm r10, {s4-s7}
        transfer(
            "four singles",
            0xec98_2a04,
            0xec8a_2a04,
            16,
            words(4..8, Single),
        ),
        // vldm r8, {s1-s13}; vstm r10, {s1-s13}
        transfer(
            "singles",
            0xecd8_0a0d,
            0xecca_0a0d,
            52,
            words(1..14, Single),
        ),
        // vldm r8, {d8-d10}; vstm r10, {d8-d10}
        transfer(
            "three doubles",
            0xec98_8b06,
            0xec8a_8b06,
            24,
            order.array(8, 8..11),
        ),
        // vldm r8, {d0-d7}; vstm r10, {d0-d7}
        transfer(
            "doubles",
            0xec98_0b10,
            0xec8a_0b10,
            64,
            order.array(8, 0..8),
        ),
        // vld1.8 {d0}, [r8]; vst1.8 {d0}, [r10]
        transfer("VLD1.8", 0xf428_070f, 0xf40a_070f, 8, order.array(1, 0..1)),
        // vld1.16 {d1}, [r8]; vst1.16 {d1}, [r10]
        transfer("VLD1.16", 0xf428_174f, 0xf40a_174f, 8, order.array(2, 1..2)),
        // vld1.16 {d0-d2}, [r8]; vst1.16 {d0-d2}, [r10]
        transfer(
            "VLD1.16 of three",
            0xf428_064f,
            0xf40a_064f,
            24,
            order.array(2, 0..3),
        ),
        // vld1.32 {d2, d3}, [r8]; vst1.32 {d2, d3}, [r10]
        transfer(
            "VLD1.32",
            0xf428_2a8f,
            0xf40a_2a8f,
            16,
            order.array(4, 2..4),
        ),
        // vld1.64 {d4-d7}, [r8]; vst1.64 {d4-d7}, [r10]
        transfer(
            "VLD1.64",
            0xf428_42cf,
            0xf40a_42cf,
            32,
            order.array(8, 4..8),
        ),
        // vld2.16 {d0, d1}, [r8]; vst2.16 {d0, d1}, [r10]
        transfer(
            "VLD2.16",
            0xf428_084f,
            0xf40a_084f,
            16,
            order.structures(2, 0..2),
        ),
        // vld2.32 {d0-d3}, [r8]; vst2.32 {d0-d3}, [r10]
        transfer("VLD2.32", 0xf428_038f, 0xf40a_038f, 32, pairs.to_vec()),
        // vld3.16 {d0-d2}, [r8]; vst3.16 {d0-d2}, [r10]
        transfer(
            "VLD3.16",
            0xf428_044f,
            0xf40a_044f,
            24,
            order.structures(2, 0..3),
        ),
        // vld3.32 {d0-d2}, [r8]; vst3.32 {d0-d2}, [r10]
        transfer(
            "VLD3.32",
            0xf428_048f,
            0xf40a_048f,
            24,
            order.structures(4, 0..3),
        ),
        // vld4.16 {d0-d3}, [r8]; vst4.16 {d0-d3}, [r10]
        transfer(
            "VLD4.16",
            0xf428_004f,
            0xf40a_004f,
            32,
            order.structures(2, 0..4),
        ),
        // vld4.32 {d0-d3}, [r8]; vst4.32 {d0-d3}, [r10]
        transfer(
            "VLD4.32",
            0xf428_008f,
            0xf40a_008f,
            32,
            order.structures(4, 0..4),
        ),
        // vld2.32 {d0[1], d1[1]}, [r8]; vst2.32 {d0[1], d1[1]}, [r10]
        transfer(
            "lanes of VLD2.32",
            0xf4a8_098f,
            0xf48a_098f,
            8,
            vec![(Single(1), word(0)), (Single(3), word(4))],
        ),
        // vld1.32 {d0[], d1[]}, [r8]; vst1.32 {d0[0]}, [r10]
        transfer(
            "all lanes of VLD1.32",
            0xf4a8_0caf,
            0xf48a_080f,
            4,
            (0..4).map(|register| (Single(register), word(0))).collect(),
        ),
        // vld1.16 {d0[2]}, [r8]; vst1.16 {d0[2]}, [r10]
        transfer("lane of VLD1.16", 0xf4a8_048f, 0xf48a_048f, 2, Vec::new()),
    ]
}

/// A CPU with known bytes at [R8] that is about to run `code`.
fn start(profile: Aarch32CoreProfile, order: Order, code: &[u32]) -> TestEnv {
    let mut env = looping(profile, code);
    env.cpu.cpsr.e = order.big_endian;
    let bytes: Vec<u8> = (0..SIZE).map(byte).collect();
    env.load(DATA, &bytes);
    env
}

fn bytes_at(env: &mut TestEnv, address: u32, size: u32) -> Vec<u8> {
    (0..size)
        .map(|offset| env.memory.bytes[(address + offset - RAM_BASE) as usize])
        .collect()
}

/// Checks that native code and the interpreter do the same without a
/// callout, and returns the state after `count` instructions.
fn run(env: &TestEnv, count: u32, label: &str) -> TestEnv {
    let stats = check(env, count, &|| label.to_string());
    assert_eq!(stats.callouts, 0, "{label}: {stats:?}");
    // The other iterations use the translations that the first one filled.
    let stats = check(env, 200, &|| label.to_string());
    assert_eq!(stats.callouts, 0, "{label}: {stats:?}");
    let mut after = env.clone();
    interpret(&mut after, count);
    after
}

#[test]
fn transfers_reverse_the_bytes_of_each_element() {
    for big_endian in [false, true] {
        let order = Order { big_endian };
        for transfer in transfers(order) {
            let label = format!("{} with {order:?}", transfer.name);
            let env = start(v7(), order, &[transfer.load, transfer.store]);
            let mut after = run(&env, 2, &label);
            for (place, value) in transfer.loaded {
                assert_eq!(
                    place.read(&after),
                    value,
                    "{label}: {place:?}, expected {value:#x}"
                );
            }
            let stored = bytes_at(&mut after, OTHER_PAGE, transfer.bytes);
            let loaded: Vec<u8> = (0..transfer.bytes).map(byte).collect();
            assert_eq!(stored, loaded, "{label}");
        }
    }
}

#[test]
fn the_first_byte_of_a_big_endian_halfword_has_the_sign() {
    // ldrsh r2, [r8, #1], which is not aligned
    let env = start(v7(), Order { big_endian: true }, &[0xe1d8_20f1]);
    let after = run(&env, 1, "ldrsh");
    assert_eq!(after.cpu.regs[2], 0x0182);
}

#[test]
fn ordered_accesses_and_swaps_reverse_bytes() {
    let v8 = Aarch32CoreProfile::cortex_a32_v8a32();
    let order = Order { big_endian: true };
    // lda r0, [r8]; stl r0, [r10]; ldah r0, [r8]; stlh r0, [r10]
    let env = start(
        v8,
        order,
        &[0xe198_0c9f, 0xe18a_fc90, 0xe1f8_0c9f, 0xe1ea_fc90],
    );
    let mut words = run(&env, 2, "word");
    assert_eq!(u64::from(words.cpu.regs[0]), order.element(0, 4));
    assert_eq!(bytes_at(&mut words, OTHER_PAGE, 4), [0x80, 1, 0x82, 3]);
    let mut halfwords = run(&env, 4, "halfword");
    assert_eq!(u64::from(halfwords.cpu.regs[0]), order.element(0, 2));
    assert_eq!(bytes_at(&mut halfwords, OTHER_PAGE, 4), [0x80, 1, 0x82, 3]);

    // swp r0, r1, [r8]; swpb r2, r1, [r9]
    let v5 = Aarch32CoreProfile::for_isa(Aarch32Isa::V6K);
    let mut env = start(v5, order, &[0xe108_0091, 0xe149_2091]);
    env.cpu.regs[1] = 0x1122_3344;
    let mut after = run(&env, 2, "swaps");
    assert_eq!(u64::from(after.cpu.regs[0]), order.element(0, 4));
    assert_eq!(after.cpu.regs[2], 0x88);
    assert_eq!(bytes_at(&mut after, DATA, 4), [0x11, 0x22, 0x33, 0x44]);
    assert_eq!(bytes_at(&mut after, DATA + 8, 2), [0x44, 9]);
}

#[test]
fn exclusive_accesses_reverse_the_bytes_of_each_word() {
    let order = Order { big_endian: true };
    // ldrexd r0, r1, [r8]; strexd r3, r4, r5, [r8]
    let doubleword = [0xe1b8_0f9f, 0xe1a8_3f94];
    // ldrexh r0, [r8]; strexh r3, r4, [r8]
    let halfword = [0xe1f8_0f9f, 0xe1e8_3f94];
    for shared in [false, true] {
        let with_new_values = |code: &[u32]| {
            let mut env = start(v7(), order, code);
            env.shared = shared;
            env.cpu.regs[4] = 0x1122_3344;
            env.cpu.regs[5] = 0x5566_7788;
            env
        };
        let env = with_new_values(&doubleword);
        let mut after = run(&env, 2, "doubleword");
        assert_eq!(u64::from(after.cpu.regs[0]), order.element(0, 4));
        assert_eq!(u64::from(after.cpu.regs[1]), order.element(4, 4));
        assert_eq!(after.cpu.regs[3], 0);
        let stored = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        assert_eq!(bytes_at(&mut after, DATA, 8), stored);

        let env = with_new_values(&halfword);
        let mut after = run(&env, 2, "halfword");
        assert_eq!(u64::from(after.cpu.regs[0]), order.element(0, 2));
        assert_eq!(bytes_at(&mut after, DATA, 4), [0x33, 0x44, 0x82, 3]);
    }
}

#[test]
fn setend_continues_in_code_for_the_other_order() {
    let order = Order { big_endian: true };
    // setend be; ldr r0, [r8]; setend be; strh r0, [r10]; setend le;
    // ldr r1, [r8]; strh r1, [r10, #2]
    let words = [
        0xf101_0200,
        0xe598_0000,
        0xf101_0200,
        0xe1ca_00b0,
        0xf101_0000,
        0xe598_1000,
        0xe1ca_10b2,
    ];
    let env = start(v7(), Order { big_endian: false }, &words);
    // The runtime executes the two that change the order, and nothing else.
    let stats = check(&env, 900, &|| "A32".to_string());
    assert!(stats.native_instructions > 800, "{stats:?}");
    assert!((180..220).contains(&stats.system), "{stats:?}");
    assert_eq!(stats.callouts, 0, "{stats:?}");
    let mut after = env;
    interpret(&mut after, 7);
    assert_eq!(u64::from(after.cpu.regs[0]), order.element(0, 4));
    assert_eq!(after.cpu.regs[1], 0x0382_0180);
    assert_eq!(bytes_at(&mut after, OTHER_PAGE, 4), [0x82, 3, 0x80, 1]);

    let mut env = TestEnv::new(Aarch32Isa::V7A);
    env.cpu.cpsr.t = true;
    env.cpu.regs[2] = DATA;
    env.cpu.regs[4] = 100;
    env.load(DATA, &[0x80, 1, 0x82, 3]);
    // loop: setend be; ldr r0, [r2]; setend le; ldr r1, [r2]; subs r4, r4, #1;
    // bne loop; b .
    let halfwords = [0xb658, 0x6810, 0xb650, 0x6811, 0x3c01, 0xd1f9, 0xe7fe];
    env.load_halfwords(CODE, &halfwords);
    let stats = check(&env, 600, &|| "T16".to_string());
    assert!(stats.native_instructions > 350, "{stats:?}");
    interpret(&mut env, 4);
    assert_eq!(env.cpu.regs[..2], [0x8001_8203, 0x0382_0180]);
}

#[test]
fn a_disabled_setend_is_undefined_in_native_code() {
    let v8 = Aarch32CoreProfile::cortex_a32_v8a32();
    // setend le
    let mut env = start(v8, Order { big_endian: false }, &[0xf101_0000]);
    check(&env, 100, &|| "enabled".to_string());
    assert_eq!(env.event, None);
    env.cpu.cp15.sctlr = Sctlr::from_bits(env.cpu.cp15.sctlr.bits() | 1 << 8);
    check(&env, 100, &|| "disabled".to_string());
    interpret(&mut env, 1);
    assert!(env.event.is_some_and(|event| event.contains("Undefined")));
}

/// The runtime makes the store of a pair if native code has no translation
/// for it, here because the page has compiled code.
#[test]
fn a_pair_that_the_runtime_stores_compares_values_of_the_data_order() {
    // ldrexd r0, r1, [r8]; add r1, r1, #1; strexd r3, r0, r1, [r8]
    let body = [0xe1b8_0f9f, 0xe281_1001, 0xe1a8_3f90];
    let mut env = sharing(v7(), &body);
    env.cpu.cpsr.e = true;
    env.exchanges = true;
    env.cpu.regs[8] = CODE + 0x800;
    env.load(CODE + 0x800, &[0, 0, 0, 1, 0, 0, 0, 0xfe]);
    check(&env, 300, &|| "exchange".to_string());
    let mut after = env.clone();
    interpret(&mut after, 5 * 60);
    let stored = bytes_at(&mut after, CODE + 0x800, 8);
    assert_eq!(stored, [0, 0, 0, 1, 0, 0, 1, 0x3a]);
}

#[test]
fn a_table_of_big_endian_halfwords_selects_the_branch() {
    let mut env = TestEnv::new(Aarch32Isa::V7A);
    env.cpu.cpsr.t = true;
    env.cpu.cpsr.e = true;
    env.cpu.regs[1] = 1;
    env.cpu.regs[8] = DATA;
    env.load(DATA, &[0xff, 0xff, 0, 0x10]);
    // tbh [r8, r1, lsl #1]
    env.load_halfwords(CODE, &[0xe8d8, 0xf011]);
    env.load_halfwords(CODE + 4 + 0x20, &[0xe7fe]);
    let after = run(&env, 1, "tbh");
    assert_eq!(after.cpu.regs[15], CODE + 4 + 0x20);
}
