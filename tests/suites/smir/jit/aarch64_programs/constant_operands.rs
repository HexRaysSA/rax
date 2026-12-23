//! ADD and SUB (shifted register) of a constant that the same block builds.
//!
//! At O1 and O2 constant propagation replaces the register with the constant,
//! which need not have an immediate encoding on an AArch64 host. Expected
//! results follow `aarch64_integer_arithmetic_add_sub_shiftedreg` in
//! `docs/architecture/arm/asl/arm_instrs.asl`.

use super::expected_states::{check, is_reserved};
use super::initial_state;

/// Instructions that build a constant in X1, from `llvm-mc -triple=aarch64`.
const CONSTANTS: &[(u64, &[u32])] = &[
    (0xfff, &[0xd281_ffe1]),                              // movz x1, #0xfff
    (0x1001, &[0xd282_0021]),                             // movz x1, #0x1001
    (0x1790, &[0xd282_f201]),                             // movz x1, #0x1790
    (0xffff, &[0xd29f_ffe1]),                             // movz x1, #0xffff
    (0x1234_5678, &[0xd28a_cf01, 0xf2a2_4681]),           // movz, movk lsl #16
    (0x8000_0000_0000_0001, &[0xd280_0021, 0xf2f0_0001]), // movz, movk lsl #48
    (!0x1001, &[0x9282_0021]),                            // movn x1, #0x1001
];

/// `AddWithCarry` in `docs/architecture/arm/asl/arm_defs.asl` with the operands
/// of ADD and SUB: the result and NZCV.
fn add_with_carry(first: u64, second: u64, subtract: bool, bits: u32) -> (u64, u32) {
    let mask = u64::MAX >> (64 - bits);
    let signed = |value: u64| i128::from((value << (64 - bits)) as i64 >> (64 - bits));
    let operand = if subtract { !second } else { second };
    let (first, second) = (first & mask, operand & mask);
    let carry_in = u8::from(subtract);
    let unsigned_sum = u128::from(first) + u128::from(second) + u128::from(carry_in);
    let signed_sum = signed(first) + signed(second) + i128::from(carry_in);
    let result = unsigned_sum as u64 & mask;
    let flags = [
        (31, signed(result) < 0),
        (30, result == 0),
        (29, u128::from(result) != unsigned_sum),
        (28, signed(result) != signed_sum),
    ];
    let nzcv = flags
        .into_iter()
        .fold(0, |nzcv, (bit, set)| nzcv | u32::from(set) << bit);
    (result, nzcv)
}

#[test]
fn a_constant_moved_into_an_addition_keeps_the_result_and_the_native_code() {
    for &(constant, build) in CONSTANTS {
        for operation in 0..8 {
            let is_64bit = operation & 4 != 0;
            let subtract = operation & 2 != 0;
            let set_flags = operation & 1 != 0;
            let bits = if is_64bit { 64 } else { 32 };
            for (rd, rn) in [
                (21, 11),
                (11, 11),
                (1, 11),
                (21, 1),
                (1, 1),
                (31, 11),
                (18, 28),
                (30, 30),
            ] {
                // add/sub{s} rd, rn, x1
                let instruction = (operation << 29) | 0x0b01_0000 | (rn << 5) | rd;
                let program = [build, &[instruction]].concat();
                let runs: Vec<_> = [0, u64::MAX, 0x8080_7f7f_ffff_0001, 0x8123_abcd_4567_fedc]
                    .into_iter()
                    .map(|pattern| {
                        let initial = initial_state(pattern);
                        let mut expected = initial.clone();
                        expected.x[1] = constant;
                        let first = expected.x[rn as usize];
                        let (result, nzcv) = add_with_carry(first, constant, subtract, bits);
                        if rd != 31 {
                            expected.x[rd as usize] = result;
                        }
                        if set_flags {
                            expected.nzcv = nzcv;
                        }
                        (initial, expected)
                    })
                    .collect();
                let reserved = is_reserved(rd as usize) || is_reserved(rn as usize);
                let case = format!("{instruction:#010x} with {constant:#x}");
                check(&program, &runs, reserved, &case);
            }
        }
    }
}
