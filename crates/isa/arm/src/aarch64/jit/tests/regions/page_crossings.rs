//! Loads and stores of 16 and more bytes that start in one page and end in the next
//! one.
//!
//! Native code uses the entries of both pages in the fast TLB. The pages can follow
//! each other in the host or be apart, and each of them can be missing there.

use super::*;
use crate::aarch64::jit::page_crossing::ACCESSES;

const PAGE_BYTES: u64 = 0x1000;

/// `ldrb w3, [xN]` and `strb w3, [xN]`, which give the fast TLB the page at XN.
const fn touch(base: u32) -> [u32; 2] {
    [0x3940_0003 | base << 5, 0x3900_0003 | base << 5]
}

/// Which accesses do not call back if the pages are apart in the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Split {
    /// All of them.
    Anywhere,
    /// Those whose second register is in the second page.
    BetweenRegisters,
}

struct Case {
    name: &'static str,
    word: u32,
    bytes: u64,
    /// Bytes from X1 to the access.
    offset: i64,
    split: Split,
}

const fn case(name: &'static str, word: u32, bytes: u64, offset: i64, split: Split) -> Case {
    Case {
        name,
        word,
        bytes,
        offset,
        split,
    }
}

const LOADS: &[Case] = &[
    case("ldr q0, [x1]", 0x3dc0_0020, 16, 0, Split::Anywhere),
    case("ldur q0, [x1, #-7]", 0x3cdf_9020, 16, -7, Split::Anywhere),
    case("ldr q0, [x1, x9]", 0x3ce9_6820, 16, 0x40, Split::Anywhere),
    case("ldp q0, q1, [x1]", 0xad40_0420, 32, 0, Split::Anywhere),
    case("ldp q0, q1, [x1], #32", 0xacc1_0420, 32, 0, Split::Anywhere),
    case(
        "ldp q2, q3, [x1, #64]",
        0xad42_0c22,
        32,
        64,
        Split::Anywhere,
    ),
    case(
        "ldp d0, d1, [x1]",
        0x6d40_0420,
        16,
        0,
        Split::BetweenRegisters,
    ),
    case(
        "ldp x10, x11, [x1]",
        0xa940_2c2a,
        16,
        0,
        Split::BetweenRegisters,
    ),
    case(
        "ldp x1, x11, [x1]",
        0xa940_2c21,
        16,
        0,
        Split::BetweenRegisters,
    ),
    case(
        "ldp x10, x1, [x1]",
        0xa940_042a,
        16,
        0,
        Split::BetweenRegisters,
    ),
];

const STORES: &[Case] = &[
    case("str q0, [x1]", 0x3d80_0020, 16, 0, Split::Anywhere),
    case("stur q0, [x1, #-7]", 0x3c9f_9020, 16, -7, Split::Anywhere),
    case("str q0, [x1, x9]", 0x3ca9_6820, 16, 0x40, Split::Anywhere),
    case("stp q0, q1, [x1]", 0xad00_0420, 32, 0, Split::Anywhere),
    case("stp q0, q0, [x1]", 0xad00_0020, 32, 0, Split::Anywhere),
    case("stp q0, q1, [x1], #32", 0xac81_0420, 32, 0, Split::Anywhere),
    case(
        "stp q2, q3, [x1, #64]",
        0xad02_0c22,
        32,
        64,
        Split::Anywhere,
    ),
    case(
        "stp d0, d1, [x1]",
        0x6d00_0420,
        16,
        0,
        Split::BetweenRegisters,
    ),
    case(
        "stp x10, x11, [x1]",
        0xa900_2c2a,
        16,
        0,
        Split::BetweenRegisters,
    ),
    case(
        "stp xzr, x1, [x1]",
        0xa900_043f,
        16,
        0,
        Split::BetweenRegisters,
    ),
];

fn cases() -> impl Iterator<Item = &'static Case> {
    LOADS.iter().chain(STORES)
}

/// Vector registers with a different value in each byte.
fn prepare(cpu: &mut AArch64Cpu) {
    cpu.sysregs.el1.cpacr |= 3 << 20;
    for register in 0..32 {
        let bytes = std::array::from_fn(|lane| (register * 16 + lane) as u8 ^ 0x5a);
        cpu.set_simd(register as u8, u128::from_le_bytes(bytes));
    }
    cpu.set_x(9, 0x40);
}

/// Put `OTHER_DATA`, the page behind `STACK`, in front of it in physical memory.
fn move_second_page(cpu: &mut AArch64Cpu) {
    let descriptor = (PHYSICAL + USER_DATA) | PAGE | READ_WRITE;
    map_page(cpu.memory.as_mut(), OTHER_DATA, descriptor);
}

/// The accesses of native code that called back although both pages had an entry.
fn callbacks(run: impl FnOnce()) -> u64 {
    let before = ACCESSES.get();
    run();
    ACCESSES.get() - before
}

/// Each access with each number of bytes in the second page, as the first access
/// through its base register and behind another one to its first page.
#[test]
fn accesses_to_two_pages_use_both_entries() {
    for case in cases() {
        for apart in [false, true] {
            for before in 1..case.bytes {
                for looks_at_first_page in [false, true] {
                    let context = format!(
                        "{}, {before} bytes in the first page, apart {apart}, \
                         recent page {looks_at_first_page}",
                        case.name
                    );
                    let mut program = [touch(2), touch(4)].concat();
                    if looks_at_first_page {
                        program.push(touch(1)[0]);
                    }
                    program.push(case.word);
                    let called = callbacks(|| {
                        let cpu = compare(&context, Setup::at(1), &program, |cpu| {
                            prepare(cpu);
                            if apart {
                                move_second_page(cpu);
                            }
                            cpu.set_x(1, (OTHER_DATA - before).wrapping_sub_signed(case.offset));
                            cpu.set_x(2, STACK);
                            cpu.set_x(4, OTHER_DATA);
                        });
                        assert!(!took_exception(&cpu), "{context}: exception");
                        let native = native_instructions(&cpu);
                        assert_eq!(native, program.len() as u64, "{context}: native");
                    });
                    let split = match case.split {
                        Split::Anywhere => true,
                        Split::BetweenRegisters => before == case.bytes / 2,
                    };
                    // An x86-64 host divides every operand.
                    let split = split || cfg!(target_arch = "x86_64");
                    let expected = u64::from(apart && !split);
                    assert_eq!(called, expected, "{context}: callbacks");
                }
            }
        }
    }
}

/// The fast TLB has only one of the pages, or none.
#[test]
fn a_page_without_an_entry_gets_one() {
    for case in cases() {
        for pages in [&[][..], &[2], &[4]] {
            for before in [1, case.bytes / 2, case.bytes - 1] {
                let context = format!("{}, {before} bytes in front, {pages:?}", case.name);
                let mut program: Vec<u32> = pages.iter().copied().flat_map(touch).collect();
                program.push(case.word);
                let cpu = compare(&context, Setup::at(1), &program, |cpu| {
                    prepare(cpu);
                    move_second_page(cpu);
                    cpu.set_x(1, (OTHER_DATA - before).wrapping_sub_signed(case.offset));
                    cpu.set_x(2, STACK);
                    cpu.set_x(4, OTHER_DATA);
                });
                assert!(!took_exception(&cpu), "{context}: exception");
            }
        }
    }
}

/// An access faults with the address in the page that does not permit it, and stores
/// nothing.
#[test]
fn accesses_to_two_pages_fault_in_the_right_one() {
    // The first and the second page, the exception level, and the page that faults
    // for loads and for stores.
    for (first, el, loads, stores) in [
        (USER_DATA, 0, Some(KERNEL_DATA), Some(KERNEL_DATA)),
        (KERNEL_DATA, 0, Some(KERNEL_DATA), Some(KERNEL_DATA)),
        (KERNEL_DATA, 1, None, Some(USER_READ_ONLY)),
        (USER_READ_ONLY, 1, None, Some(USER_READ_ONLY)),
        (VECTORS, 1, Some(MAPPED_END), Some(VECTORS)),
        (MAPPED_END, 1, Some(MAPPED_END), Some(MAPPED_END)),
    ] {
        let second = first + PAGE_BYTES;
        for (cases, fault) in [(LOADS, loads), (STORES, stores)] {
            for case in cases {
                for before in [1, case.bytes / 2, case.bytes - 1] {
                    let context = format!("{}, EL{el}, {before} bytes at {first:#x}", case.name);
                    // Both pages have the entries that they can have.
                    let readable = |page| el == 1 && page < MAPPED_END || page == USER_DATA;
                    let writable = |page| readable(page) && page < USER_READ_ONLY;
                    let mut program = Vec::new();
                    for (page, base) in [(first, 2), (second, 4)] {
                        if readable(page) {
                            program.push(touch(base)[0]);
                        }
                        if writable(page) {
                            program.push(touch(base)[1]);
                        }
                    }
                    program.push(case.word);
                    let start = first + PAGE_BYTES - before;
                    let cpu = compare(&context, Setup::at(el), &program, |cpu| {
                        prepare(cpu);
                        cpu.set_x(1, start.wrapping_sub_signed(case.offset));
                        cpu.set_x(2, first);
                        cpu.set_x(4, second);
                    });
                    assert_eq!(took_exception(&cpu), fault.is_some(), "{context}");
                    if let Some(page) = fault {
                        let address = page.max(start);
                        assert_eq!(cpu.sysregs.el1.far, address, "{context}: address");
                    }
                }
            }
        }
    }
}

/// An entry without a page has the tag of all ones. The last byte of all addresses is
/// that far above it that it could look like a byte of its page.
#[test]
fn the_last_address_has_no_entry() {
    for case in LOADS {
        for before in 1..case.bytes {
            let context = format!("{}, {before} bytes before the end", case.name);
            let program = [touch(2)[0], case.word];
            let cpu = compare(&context, Setup::at(1), &program, |cpu| {
                prepare(cpu);
                cpu.set_x(
                    1,
                    0u64.wrapping_sub(before).wrapping_sub_signed(case.offset),
                );
                cpu.set_x(2, CODE);
            });
            assert!(took_exception(&cpu), "{context}: no exception");
            let address = 0u64.wrapping_sub(before);
            assert_eq!(cpu.sysregs.el1.far, address, "{context}: address");
        }
    }
}

/// The addresses of the first page follow the tag of all ones. An access there, such as
/// one through a null pointer, finds no entry. EL0 can read that page, but not write it.
#[test]
fn the_first_page_has_no_entry() {
    for (cases, faults) in [(LOADS, false), (STORES, true)] {
        for case in cases {
            for address in [0, 1, 0xf, 0x7f8, PAGE_BYTES - case.bytes] {
                let context = format!("{} at {address:#x}", case.name);
                let cpu = compare(&context, Setup::at(0), &[case.word], |cpu| {
                    prepare(cpu);
                    cpu.set_x(1, address.wrapping_sub_signed(case.offset));
                });
                assert_eq!(took_exception(&cpu), faults, "{context}");
                if faults {
                    assert_eq!(cpu.sysregs.el1.far, address, "{context}: address");
                }
            }
        }
    }
}

/// A loop that copies a page and a half with pairs of Q registers, from and to
/// addresses that are not aligned to its 32 bytes.
#[test]
fn a_copy_of_several_pages_does_not_call_back_for_each_page() {
    const ROUNDS: u64 = 192;
    let program = [
        touch(1)[0],
        touch(4)[0],
        touch(2)[1],
        touch(5)[1],
        0xacc1_0420, // ldp q0, q1, [x1], #32
        0xac81_0440, // stp q0, q1, [x2], #32
        0xf100_075a, // subs x26, x26, #1
        0x54ff_ffa1, // b.ne -3
    ];
    for apart in [false, true] {
        for misaligned in [1, 8, 16, 24, 31] {
            let context = format!("{misaligned} bytes, apart {apart}");
            let called = callbacks(|| {
                let cpu = compare(&context, Setup::at(1), &program, |cpu| {
                    prepare(cpu);
                    if apart {
                        move_second_page(cpu);
                    }
                    cpu.set_x(1, STACK + misaligned);
                    cpu.set_x(4, OTHER_DATA);
                    cpu.set_x(2, USER_DATA + 32 - misaligned);
                    cpu.set_x(5, KERNEL_DATA);
                    cpu.set_x(26, ROUNDS);
                });
                assert!(!took_exception(&cpu), "{context}: exception");
            });
            assert_eq!(called, 0, "{context}: callbacks");
        }
    }
}
