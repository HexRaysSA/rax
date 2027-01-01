//! AES and carry-less multiplication without AES-NI and PCLMULQDQ.
//!
//! The substitution of AES is an inversion in GF(2^8) and an affine map. PSHUFB inverts in
//! the subfield GF(2^4), where a table has 16 elements (M. Hamburg, "Accelerating AES with
//! Vector Permute Instructions", CHES 2009). No step has an address that depends on the
//! data.
//!
//! PMULUDQ multiplies polynomials over GF(2) if the factors have only every fourth bit: a
//! sum of at most eight products does not reach the next one of these bits.

use super::sequence::Sequence;
use super::steps::*;
use super::{PSHUFB, Replacement, Source, VexInstruction};

const PADDB: Insn = insn(1, 1, 0xFC);
const PCMPGTB: Insn = insn(1, 1, 0x64);
const PMULUDQ: Insn = insn(1, 1, 0xF4);

const AESIMC: Insn = insn(2, 1, 0xDB);
const AESENC: Insn = insn(2, 1, 0xDC);
const AESENCLAST: Insn = insn(2, 1, 0xDD);
const AESDEC: Insn = insn(2, 1, 0xDE);
const AESDECLAST: Insn = insn(2, 1, 0xDF);
const AESKEYGENASSIST: Insn = insn(3, 1, 0xDF);
const PCLMULQDQ: Insn = insn(3, 1, 0x44);

/// The replacement for an instruction of AES-NI or PCLMULQDQ, or `None` for any other one.
/// The first source of a legacy instruction is its register.
pub fn replace_cipher(instruction: VexInstruction) -> Option<Replacement> {
    let VexInstruction {
        insn,
        register,
        first,
        immediate,
        ..
    } = instruction;
    let mut code = Sequence::begin(instruction);
    let free = code.spares();
    let [state, ..] = free;
    let first = Value::Register(first);
    let second = Value::Register(code.operand());
    match insn {
        PCLMULQDQ => {
            let product = carryless_product(&mut code, [first, second], immediate?);
            return Some(code.finish(register, product));
        }
        AESIMC => {
            code.get(state, second);
            inverse_mix_columns(&mut code, free);
        }
        AESKEYGENASSIST => {
            code.get(state, second);
            substitute(&mut code, &FORWARD, free);
            // The words 1 and 3, each as it is and then rotated by a byte.
            let order = [4, 5, 6, 7, 5, 6, 7, 4, 12, 13, 14, 15, 13, 14, 15, 12];
            code.step(PSHUFB, state, Value::Constant(order), None);
            let round = qwords(u64::from(immediate?) << 32);
            code.step(PXOR, state, round, None);
        }
        AESENC | AESENCLAST => {
            code.get(state, first);
            code.step(PSHUFB, state, shifted_rows(1), None);
            substitute(&mut code, &FORWARD, free);
            if insn == AESENC {
                mix_columns(&mut code, free);
            }
            code.step(PXOR, state, second, None);
        }
        AESDEC | AESDECLAST => {
            code.get(state, first);
            code.step(PSHUFB, state, shifted_rows(3), None);
            substitute(&mut code, &INVERSE, free);
            if insn == AESDEC {
                inverse_mix_columns(&mut code, free);
            }
            code.step(PXOR, state, second, None);
        }
        _ => return None,
    }
    Some(code.finish(register, state))
}

/// MixColumns of AES from `source` to `register`. AES-NI has AESDECLAST and then AESENC
/// for it, whose substitutions cancel each other.
pub fn replace_mix_columns(register: u8, source: u8) -> Replacement {
    let mut code = Sequence::begin(VexInstruction {
        insn: AESIMC,
        register,
        first: register,
        source: Source::Register(source),
        immediate: None,
    });
    let free = code.spares();
    code.get(free[0], Value::Register(source));
    mix_columns(&mut code, free);
    code.finish(register, free[0])
}

/// The order of the bytes after a step that moves row `r` left by `distance * r` columns.
fn shifted_rows(distance: usize) -> Value {
    bytes(|index| {
        let (row, column) = (index % 4, index / 4);
        (row + 4 * ((column + distance * row) % 4)) as u8
    })
}

/// The order of the bytes after a rotation of each column by `distance` rows.
fn rotated_columns(distance: usize) -> Value {
    bytes(|index| (index / 4 * 4 + (index + distance) % 4) as u8)
}

/// Tables for the substitution of a byte or its inverse. Bytes are in the order of the
/// memory.
struct Substitution {
    /// Exclusive or with the operand.
    before: u8,
    /// The elements of the subfield for the lower and for the upper half of the operand.
    operand: [u128; 2],
    /// The parts of the result for the two elements of the inverse.
    result: [u128; 2],
    /// Exclusive or with the result.
    after: u8,
}

/// The constant of the affine map of AES.
const AFFINE: u8 = 0x63;

const FORWARD: Substitution = Substitution {
    before: 0,
    operand: [
        0xCABA_E090_5222_7808_C2B2_E898_5A2A_7000,
        0xCD80_B1FC_B0FD_CC81_4C01_307D_317C_4D00,
    ],
    result: [
        0x15AA_BF7A_C502_A878_D0D2_6D17_6FBD_C700,
        0x8E1E_90D1_412B_35FA_CFE4_74A5_5FBB_6A00,
    ],
    after: AFFINE,
};

const INVERSE: Substitution = Substitution {
    before: AFFINE,
    operand: [
        0x154A_411E_114E_451A_0F50_5B04_0B54_5F00,
        0x1277_1772_F491_F194_86E3_83E6_6005_6500,
    ],
    result: [
        0xC7AA_6DB9_D494_3E2D_1387_EA53_7EF9_4000,
        0xCA4B_8159_D8C5_8E9C_12D7_560F_9344_1D00,
    ],
    after: 0,
};

/// The inverses in the subfield, and their products with a constant. Zero has none. Its
/// element has bit 7 set, for which PSHUFB gives zero.
const INVERSES: u128 = 0x0407_0309_0A0B_0C02_0E05_060F_0D08_0180;
const SCALED_INVERSES: u128 = 0x030D_0E0C_0205_0809_0104_0A06_0F0B_0780;

/// Replace each byte of the first register by the one that `tables` have for it.
fn substitute(code: &mut Sequence, tables: &Substitution, free: [u8; 5]) {
    const LOWER_HALVES: u8 = 0x0F;
    let [a, b, c, d, e] = free;
    let table = |value: u128| Value::Constant(value.to_le_bytes());
    let halves = bytes(|_| LOWER_HALVES);
    if tables.before != 0 {
        code.step(PXOR, a, bytes(|_| tables.before), None);
    }
    code.get(b, Value::Register(a));
    code.shift(SHIFT_DWORDS, RIGHT, b, 4);
    code.step(PAND, a, halves, None);
    code.step(PAND, b, halves, None);
    code.get(c, table(tables.operand[0]));
    code.registers(PSHUFB, c, a);
    code.get(d, table(tables.operand[1]));
    code.registers(PSHUFB, d, b);
    code.registers(PXOR, c, d);

    // The operand is `upper * t + lower` in the larger field.
    let (upper, lower) = (b, c);
    code.get(upper, Value::Register(c));
    code.shift(SHIFT_DWORDS, RIGHT, upper, 4);
    code.step(PAND, upper, halves, None);
    code.step(PAND, lower, halves, None);
    code.get(d, table(SCALED_INVERSES));
    code.registers(PSHUFB, d, lower);
    let sum = lower;
    code.registers(PXOR, sum, upper);
    code.get(e, table(INVERSES));
    code.registers(PSHUFB, e, upper);
    code.registers(PXOR, e, d);
    code.get(a, table(INVERSES));
    code.registers(PSHUFB, a, sum);
    code.registers(PXOR, a, d);
    code.get(d, table(INVERSES));
    code.registers(PSHUFB, d, e);
    code.registers(PXOR, d, sum);
    code.get(e, table(INVERSES));
    code.registers(PSHUFB, e, a);
    code.registers(PXOR, e, upper);

    code.get(a, table(tables.result[0]));
    code.registers(PSHUFB, a, d);
    code.get(b, table(tables.result[1]));
    code.registers(PSHUFB, b, e);
    code.registers(PXOR, a, b);
    if tables.after != 0 {
        code.step(PXOR, a, bytes(|_| tables.after), None);
    }
}

/// Multiply the bytes of `register` by 2 in GF(2^8). `free` changes.
fn double(code: &mut Sequence, register: u8, free: u8) {
    /// The polynomial of AES without its highest term.
    const POLYNOMIAL: u8 = 0x1B;
    code.get(free, ZERO);
    code.registers(PCMPGTB, free, register);
    code.step(PAND, free, bytes(|_| POLYNOMIAL), None);
    code.registers(PADDB, register, register);
    code.registers(PXOR, register, free);
}

/// MixColumns for the first register: `2 * s0 + 3 * s1 + s2 + s3` for each byte and the
/// next three of its column.
fn mix_columns(code: &mut Sequence, [state, sum, other, ..]: [u8; 5]) {
    code.get(sum, Value::Register(state));
    double(code, sum, other);
    code.get(other, Value::Register(state));
    code.registers(PXOR, other, sum);
    code.step(PSHUFB, other, rotated_columns(1), None);
    code.registers(PXOR, sum, other);
    code.get(other, Value::Register(state));
    code.step(PSHUFB, other, rotated_columns(2), None);
    code.registers(PXOR, sum, other);
    code.step(PSHUFB, state, rotated_columns(3), None);
    code.registers(PXOR, state, sum);
}

/// InvMixColumns for the first register. Its matrix is the one of MixColumns times
/// `s + 4 * (s + s2)`.
fn inverse_mix_columns(code: &mut Sequence, free: [u8; 5]) {
    let [state, sum, other, ..] = free;
    code.get(sum, Value::Register(state));
    code.step(PSHUFB, sum, rotated_columns(2), None);
    code.registers(PXOR, sum, state);
    double(code, sum, other);
    double(code, sum, other);
    code.registers(PXOR, state, sum);
    mix_columns(code, free);
}

/// The product over GF(2) of the quadwords that bits 0 and 4 of `immediate` select.
fn carryless_product(code: &mut Sequence, factors: [Value; 2], immediate: u8) -> u8 {
    /// Slots with the parts of the two factors.
    const PARTS: [i32; 2] = [0, 4];
    /// Slot with the products of the halves of equal significance.
    const OUTER: i32 = 8;
    /// Orders of the doublewords in which PMULUDQ multiplies the lower halves in the lower
    /// quadword and the upper ones in the upper quadword, or the other way around.
    const SAME: u8 = 0b01_01_00_00;
    const OTHER: u8 = 0b00_00_01_01;
    /// The halves of the register in the order of the upper one of a factor.
    const FROM_UPPER: u8 = 0b10_10_10_10;

    let [result, other, ..] = code.spares();
    let [first, second] = [0, 4].map(|bit| {
        if immediate >> bit & 1 != 0 {
            FROM_UPPER
        } else {
            0
        }
    });
    split(code, factors[0], SAME + first, PARTS[0]);
    split(code, factors[1], SAME + second, PARTS[1]);
    multiply(code, PARTS);
    code.put(OUTER, result);
    split(code, factors[1], OTHER + second, PARTS[1]);
    multiply(code, PARTS);

    // The sum of the two mixed products belongs between the others.
    code.step(PSHUFD, other, Value::Register(result), Some(0b01_00_11_10));
    code.registers(PXOR, other, result);
    code.step(PSHUFD, other, Value::Register(other), Some(0b01_01_00_00));
    let middle = qwords_of(0xFFFF_FFFF_0000_0000, 0xFFFF_FFFF);
    code.step(PAND, other, middle, None);
    code.get(result, slot(OUTER));
    code.registers(PXOR, result, other);
    result
}

/// A constant from its lower and its upper quadword.
fn qwords_of(lower: u64, upper: u64) -> Value {
    Value::Constant((u128::from(upper) << 64 | u128::from(lower)).to_le_bytes())
}

/// The bits 0, 4, 8 and so on.
const EVERY_FOURTH: u64 = 0x1111_1111_1111_1111;

/// Put the doublewords of `factor` in this order and then every fourth bit of them in each
/// of four slots from `place`.
fn split(code: &mut Sequence, factor: Value, order: u8, place: i32) {
    let [part, _, ordered, ..] = code.spares();
    code.step(PSHUFD, ordered, factor, Some(order));
    for bit in 0..4 {
        code.get(part, Value::Register(ordered));
        code.step(PAND, part, qwords(EVERY_FOURTH << bit), None);
        code.put(place + bit, part);
    }
}

/// The products over GF(2) of the lower doublewords in both quadwords. The first spare
/// register has the result.
fn multiply(code: &mut Sequence, [first, second]: [i32; 2]) {
    let [result, sum, product, factor, _] = code.spares();
    code.get(result, ZERO);
    for bit in 0..4 {
        for part in 0..4 {
            code.get(product, slot(first + part));
            code.get(factor, slot(second + (bit - part).rem_euclid(4)));
            code.registers(PMULUDQ, product, factor);
            if part == 0 {
                code.get(sum, Value::Register(product));
            } else {
                code.registers(PXOR, sum, product);
            }
        }
        code.step(PAND, sum, qwords(EVERY_FOURTH << bit), None);
        code.registers(POR, result, sum);
    }
}
