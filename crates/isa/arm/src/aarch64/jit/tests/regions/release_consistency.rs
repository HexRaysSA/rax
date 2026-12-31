//! The loads and stores of `FEAT_LRCPC3`.

use super::alignment::{
    PERMISSION_LEVEL_3, TIERS, TRANSLATION_LEVEL_3, WRITE_NOT_READ, run_both, syndrome,
};
use super::encodings::Side;
use super::*;
use rax_model_arm::aarch64::control::sctlr;

const PAGE_BYTES: u64 = 0x1000;
/// Level 1 may write the page before this address and only read the one after it.
const WRITABLE_END: u64 = KERNEL_DATA + PAGE_BYTES;

fn rcpc3_setup() -> Setup {
    Setup {
        features: ArmFeatures::armv9_0_base() | ArmFeatures::RCPC3,
        ..Setup::at(1)
    }
}

/// (word, bytes of one access, number of accesses, whether a load, bytes that
/// the base register moves by, name). The base register is X1.
const TRANSFERS: [(u32, u64, u64, bool, i64, &str); 18] = [
    (0x99c0_0822, 4, 1, true, 4, "ldapr w2, [x1], #4"),
    (0xd9c0_0822, 8, 1, true, 8, "ldapr x2, [x1], #8"),
    (0x9980_0822, 4, 1, false, -4, "stlr w2, [x1, #-4]!"),
    (0xd980_0822, 8, 1, false, -8, "stlr x2, [x1, #-8]!"),
    (0x9943_1822, 4, 2, true, 0, "ldiapp w2, w3, [x1]"),
    (0xd943_0822, 8, 2, true, 16, "ldiapp x2, x3, [x1], #16"),
    (0x9903_1822, 4, 2, false, 0, "stilp w2, w3, [x1]"),
    (0xd903_1822, 8, 2, false, 0, "stilp x2, x3, [x1]"),
    (0x9903_0822, 4, 2, false, -8, "stilp w2, w3, [x1, #-8]!"),
    (0xd903_0822, 8, 2, false, -16, "stilp x2, x3, [x1, #-16]!"),
    (0x1d40_0822, 1, 1, true, 0, "ldapur b2, [x1]"),
    (0x5d00_0822, 2, 1, false, 0, "stlur h2, [x1]"),
    (0x9d40_0822, 4, 1, true, 0, "ldapur s2, [x1]"),
    (0xdd00_0822, 8, 1, false, 0, "stlur d2, [x1]"),
    (0x1dc0_0822, 8, 2, true, 0, "ldapur q2, [x1]"),
    (0x1d80_0822, 8, 2, false, 0, "stlur q2, [x1]"),
    (0x4d41_8422, 8, 1, true, 0, "ldap1 {v2.d}[1], [x1]"),
    (0x4d01_8422, 8, 1, false, 0, "stl1 {v2.d}[1], [x1]"),
];

/// An instruction with two accesses makes the first one before the second one
/// faults. A store with writeback starts at the higher address.
#[test]
fn a_faulting_second_access_leaves_the_effect_of_the_first_one() {
    // A transfer of a Q register may only cross 16 bytes with SCTLR_EL1.nAA.
    let setup = Setup {
        sctlr: SCTLR_M | sctlr::NAA,
        ..rcpc3_setup()
    };
    let mut sides = [true, false].map(|jit| Side::new(setup, jit));
    for (tier, run_native) in TIERS {
        for (word, bytes, accesses, loads, moves, name) in TRANSFERS {
            // The last access is at the start of a page that does not permit it.
            let end = if loads { MAPPED_END } else { WRITABLE_END };
            let start = end - bytes * (accesses - 1);
            let base = if loads {
                start
            } else {
                start.wrapping_add_signed(-moves)
            };
            let context = format!("{tier}, {name} at {start:#x}");
            let block = start & !15;
            let before = sides[1].bytes_at(block);
            let cpu = run_both(&mut sides, run_native, word, 1, base, &context);

            assert!(took_exception(cpu), "{context}");
            assert_eq!(exception_class(cpu), EC_DATA_ABORT_SAME, "{context}");
            let fault = if loads {
                TRANSLATION_LEVEL_3
            } else {
                PERMISSION_LEVEL_3 | WRITE_NOT_READ
            };
            assert_eq!(syndrome(cpu), fault, "{context}: ESR");
            assert_eq!(cpu.sysregs.el1.far, end, "{context}: FAR");
            assert_eq!(cpu.get_x(1), base, "{context}: base");
            if !loads {
                let mut after = [0; 16];
                cpu.memory.read(PHYSICAL + block, &mut after).unwrap();
                let is_changed = u128::from_le_bytes(after) != before;
                let starts_below = accesses == 2 && moves == 0;
                assert_eq!(is_changed, starts_below, "{context}: first access");
            }
        }
    }
}

/// In a loop, native code finds the page of the transfers in the inline TLB.
#[test]
fn transfers_are_native_and_reach_their_registers() {
    const ROUNDS: u64 = 8;
    const FIRST: u64 = 0x0123_4567_89ab_cdef;
    const SECOND: u64 = 0xfedc_ba98_7654_3210;
    const ADDRESS: u64 = USER_DATA + 0x40;
    let program = [
        0xd903_1822, // stilp x2, x3, [x1]
        0xd947_0826, // ldiapp x6, x7, [x1], #16
        0xd906_0827, // stilp x7, x6, [x1, #-16]!
        0x1dc0_0823, // ldapur q3, [x1]
        0x1d81_0823, // stlur q3, [x1, #16]
        0x4d41_8424, // ldap1 {v4.d}[1], [x1]
        0x0d01_8424, // stl1 {v4.d}[0], [x1]
        0xd9c0_0828, // ldapr x8, [x1], #8
        0xd980_0826, // stlr x6, [x1, #-8]!
        0x994a_1829, // ldiapp w9, w10, [x1]
        ADD_X0_1,    //
        0xf100_201f, // cmp x0, #8
        0x54ff_fe81, // b.ne <start>
    ];
    let cpu = compare("round trips", rcpc3_setup(), &program, |cpu| {
        cpu.set_x(0, 0);
        cpu.set_x(1, ADDRESS);
        cpu.set_x(2, FIRST);
        cpu.set_x(3, SECOND);
        cpu.set_simd(4, 7);
    });
    let registers = [1, 6, 7, 8, 9, 10].map(|register| cpu.get_x(register));
    let halves = [FIRST & u64::from(u32::MAX), FIRST >> 32];
    assert_eq!(registers, [ADDRESS, FIRST, SECOND, 7, halves[0], halves[1]]);
    let swapped = u128::from(FIRST) << 64 | u128::from(SECOND);
    assert_eq!(cpu.get_simd(3), swapped);
    assert_eq!(cpu.get_simd(4), u128::from(SECOND) << 64 | 7);
    let mut stored = [0; 32];
    cpu.memory.read(PHYSICAL + ADDRESS, &mut stored).unwrap();
    let stored = [&stored[..16], &stored[16..]];
    let stored = stored.map(|bytes| u128::from_le_bytes(bytes.try_into().unwrap()));
    let first = u128::from(FIRST);
    assert_eq!(stored, [first << 64 | first, swapped]);

    let interpreted = ROUNDS * program.len() as u64 - native_instructions(&cpu);
    assert!(interpreted <= 2, "{interpreted} interpreted instructions");
}
