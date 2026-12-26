//! Programs whose floating-point, vector and atomic instructions use the
//! results of each other.
//!
//! The other pools choose registers independently, so a value rarely stays in a
//! host register from one of these instructions to the next. Here a few
//! registers carry all values while faults, traps and budgets end regions at
//! arbitrary instructions.

use rax_model_riscv::Csr;

use super::*;

/// Integer registers for values, which [`access_word`] uses too.
const FIRST_VALUE: u32 = 5;
const VALUES: u64 = 5;
/// Pointers from [`POINTER`].
const POINTERS: u64 = 4;
const FIRST_FLOAT: u32 = 5;
const FLOATS: u64 = 6;

/// A lane of memory with numbers around one in one of the formats.
pub(super) fn typical_lane(random: u64) -> u64 {
    match random >> 61 {
        0 => random,
        1..=4 => (random & 0x800f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000,
        5 | 6 => (random & 0x807f_ffff_807f_ffff) | 0x3f80_0000_3f80_0000,
        _ => (random & 0x83ff_83ff_83ff_83ff) | 0x3c00_3c00_3c00_3c00,
    }
}

fn pick<T: Copy>(random: &mut Random, values: &[T]) -> T {
    values[random.below(values.len() as u64) as usize]
}

fn value(random: &mut Random) -> u32 {
    FIRST_VALUE + random.below(VALUES) as u32
}

fn pointer(random: &mut Random) -> u32 {
    POINTER + random.below(POINTERS) as u32
}

fn float(random: &mut Random) -> u32 {
    FIRST_FLOAT + random.below(FLOATS) as u32
}

fn system(csr: Csr, funct3: u32, rd: u32, source: u32) -> u32 {
    (csr as u32) << 20 | source << 15 | funct3 << 12 | rd << 7 | 0x73
}

/// Reads and writes of the floating-point and vector state, and of CSRs that
/// generated code accesses in the hart.
fn status_word(random: &mut Random) -> u32 {
    const WRITE: u32 = 1;
    const READ: u32 = 2;
    const WRITE_IMMEDIATE: u32 = 5;
    const SET_IMMEDIATE: u32 = 6;
    const CLEAR_IMMEDIATE: u32 = 7;
    let rd = pick(random, &[0, FIRST_VALUE, FIRST_VALUE + 1]);
    let operand = random.below(32) as u32;
    match random.below(16) {
        0..=2 => system(Csr::Frm, WRITE_IMMEDIATE, rd, random.below(5) as u32),
        3 => system(Csr::Frm, WRITE, rd, value(random)),
        4 => system(Csr::Fflags, WRITE_IMMEDIATE, rd, operand),
        5 => system(Csr::Fflags, CLEAR_IMMEDIATE, rd, operand),
        6 => system(Csr::Fcsr, READ, FIRST_VALUE, 0),
        7 => system(Csr::Fcsr, WRITE, rd, value(random)),
        8 => system(Csr::Vcsr, WRITE_IMMEDIATE, rd, operand & 7),
        9 => system(Csr::Vxsat, READ, FIRST_VALUE, 0),
        10 => system(Csr::Vl, READ, FIRST_VALUE, 0),
        11 => system(Csr::Vstart, WRITE_IMMEDIATE, rd, operand & 3),
        12 => system(Csr::Sscratch, WRITE, rd, value(random)),
        13 => system(Csr::Sstatus, SET_IMMEDIATE, rd, 2),
        14 => system(Csr::Sstatus, CLEAR_IMMEDIATE, rd, 2),
        _ => system(Csr::Instret, READ, FIRST_VALUE, 0),
    }
}

fn float_word(random: &mut Random) -> u32 {
    let format = pick(random, &[0, 0, 1, 1, 1, 2]);
    let rounding = pick(random, &[7, 7, 7, 7, 7, 0, 1, 2, 3, 4]);
    let (rd, rs1, rs2) = (float(random), float(random), float(random));
    let operation = |funct5: u32, funct3: u32, rd: u32, rs1: u32, rs2: u32| {
        funct5 << 27 | format << 25 | rs2 << 20 | rs1 << 15 | funct3 << 12 | rd << 7 | 0x53
    };
    match random.below(24) {
        0..=5 => operation(random.below(4) as u32, rounding, rd, rs1, rs2),
        6 => operation(0b01011, rounding, rd, rs1, 0),
        7..=9 => {
            let opcode = pick(random, &[0x43, 0x47, 0x4b, 0x4f]);
            let word = operation(float(random), rounding, rd, rs1, rs2);
            word & !0x7f | opcode
        }
        10 => operation(0b00100, random.below(3) as u32, rd, rs1, rs2),
        11 => operation(0b00100, 0, rd, rs1, rs1),
        12 => operation(0b00101, random.below(4) as u32, rd, rs1, rs2),
        13 | 14 => operation(0b01000, rounding, rd, rs1, random.below(6) as u32),
        15 => operation(0b10100, random.below(6) as u32, value(random), rs1, rs2),
        16 => {
            let kind = random.below(4) as u32;
            operation(0b11000, rounding, value(random), rs1, kind)
        }
        17 | 18 => {
            let kind = random.below(4) as u32;
            operation(0b11010, rounding, rd, value(random), kind)
        }
        19 => operation(0b11100, random.below(2) as u32, value(random), rs1, 0),
        20 => operation(0b11110, 0, rd, value(random), 0),
        21 => andi(value(random), value(random), random.below(64) as i32),
        _ => float_access_word(random),
    }
}

/// A load or store of 2, 4 or 8 bytes. A few are misaligned or cross a page.
fn float_access_word(random: &mut Random) -> u32 {
    let mut offset = 8 * random.below(64) as u32;
    if random.one_in(8) {
        offset += random.below(8) as u32;
    }
    let funct3 = 1 + random.below(3) as u32;
    let base = pointer(random);
    let common = base << 15 | funct3 << 12;
    if random.one_in(2) {
        offset << 20 | common | float(random) << 7 | 0x07
    } else {
        (offset >> 5) << 25 | float(random) << 20 | common | (offset & 0x1f) << 7 | 0x27
    }
}

/// A register that starts a group, mostly for every multiplier.
fn group(random: &mut Random) -> u32 {
    match random.below(8) {
        0 => random.below(32) as u32,
        1 | 2 => random.below(16) as u32 * 2,
        _ => random.below(4) as u32 * 8,
    }
}

fn configuration_word(random: &mut Random) -> u32 {
    // m1, m2, m4, m8, mf8, mf4 and mf2.
    let lmul = pick(random, &[0, 0, 0, 1, 1, 2, 3, 5, 6, 7]);
    let vtype = (random.below(4) << 6 | random.below(4) << 3) as u32 | lmul;
    match random.below(6) {
        0 | 1 => vsetvli(value(random), 0, vtype),
        2 => vsetvli(0, 0, vtype),
        3 | 4 => vsetvli(0, value(random), vtype),
        // VSETIVLI
        _ => 0xc000_0000 | vsetvli(value(random), random.below(32) as u32, vtype),
    }
}

fn vector_access_word(random: &mut Random) -> u32 {
    let opcode = pick(random, &[0x07, 0x27]);
    let width = pick(random, &[0, 5, 6, 7]);
    let segments = if random.one_in(6) {
        random.below(8) as u32
    } else {
        0
    };
    let masked = u32::from(!random.one_in(3)) << 25;
    // Unit stride, strided or indexed.
    let (mode, operand) = match random.below(8) {
        0..=4 => (0, pick(random, &[0, 0, 0, 0b01000, 0b01011, 0b10000])),
        5 | 6 => (2, pick(random, &[0, FIRST_VALUE])),
        _ => (pick(random, &[1, 3]), group(random)),
    };
    segments << 29
        | mode << 26
        | masked
        | operand << 20
        | pointer(random) << 15
        | width << 12
        | group(random) << 7
        | opcode
}

fn vector_word(random: &mut Random) -> u32 {
    match random.below(16) {
        0 | 1 => configuration_word(random),
        2 | 3 => vector_access_word(random),
        // Small numbers for lengths and strides.
        4 => addi(value(random), 0, random.below(33) as i32),
        _ => {
            let funct3 = random.below(7) as u32;
            let source = match funct3 {
                3 => random.below(32) as u32,
                4 | 6 => value(random),
                5 => float(random),
                // The operand of some opcodes selects an operation.
                _ if random.one_in(3) => random.below(32) as u32,
                _ => group(random),
            };
            let masked = u32::from(!random.one_in(3)) << 25;
            (random.below(64) as u32) << 26
                | masked
                | group(random) << 20
                | source << 15
                | funct3 << 12
                | group(random) << 7
                | 0x57
        }
    }
}

fn atomic_word(random: &mut Random) -> u32 {
    const LOAD_RESERVED: u32 = 0b00010;
    const STORE_CONDITIONAL: u32 = 0b00011;
    const OPERATIONS: [u32; 10] = [0, 1, 4, 5, 8, 12, 16, 20, 24, 28];
    let width = 2 + random.below(2) as u32;
    let order = random.below(4) as u32;
    let encode = |funct5: u32, rd: u32, base: u32, rs2: u32| {
        funct5 << 27 | order << 25 | rs2 << 20 | base << 15 | width << 12 | rd << 7 | 0x2f
    };
    match random.below(16) {
        0..=3 => encode(LOAD_RESERVED, value(random), pointer(random), 0),
        4..=7 => {
            let operand = value(random);
            encode(STORE_CONDITIONAL, value(random), pointer(random), operand)
        }
        8 | 9 => {
            let operand = value(random);
            let operation = pick(random, &OPERATIONS);
            encode(operation, value(random), pointer(random), operand)
        }
        // Pointers that are close to each other and mostly aligned.
        10 | 11 => addi(pointer(random), POINTER, 4 * random.below(6) as i32 - 8),
        12 => bne(value(random), 0, 8),
        13 => addi(value(random), value(random), 1),
        _ => access_word(random),
    }
}

/// Floating-point programs with accesses, status changes and integer results.
fn float_mixture(random: &mut Random) -> u32 {
    match random.below(12) {
        0 => status_word(random),
        1 => access_word(random),
        _ => float_word(random),
    }
}

fn vector_mixture(random: &mut Random) -> u32 {
    match random.below(16) {
        0 => status_word(random),
        1 => access_word(random),
        2 => float_word(random),
        _ => vector_word(random),
    }
}

fn atomic_mixture(random: &mut Random) -> u32 {
    match random.below(12) {
        0 => status_word(random),
        1 => float_word(random),
        _ => atomic_word(random),
    }
}

/// Every kind of instruction next to every other one.
fn full_mixture(random: &mut Random) -> u32 {
    match random.below(12) {
        0 => status_word(random),
        1 | 2 => atomic_word(random),
        3..=6 => float_word(random),
        7..=9 => vector_word(random),
        10 => access_word(random),
        _ => integer_word(random),
    }
}

fn compare_mixture(encode: fn(&mut Random) -> u32, seed: u64) {
    let seed = seed_or(seed);
    for (xlen, privilege, sv39, driver, modifies_code) in [
        (Xlen::Rv64, Priv::Machine, false, Driver::Run, false),
        (Xlen::Rv64, Priv::Supervisor, true, Driver::Slices, false),
        (Xlen::Rv64, Priv::User, true, Driver::Run, false),
        (Xlen::Rv64, Priv::Machine, false, Driver::Verified, false),
        (Xlen::Rv64, Priv::Machine, false, Driver::Slices, true),
        (Xlen::Rv32, Priv::Machine, false, Driver::Slices, false),
    ] {
        for typical in [false, true] {
            let setup = Setup {
                config: config(xlen, full_isa(false)),
                privilege,
                sv39,
                driver,
                level: OptLevel::O2,
                modifies_code,
            };
            let mut pool = Pool::generated(&setup.config, &mut Random::new(seed), encode);
            pool.typical = typical;
            compare_programs_of(&pool, setup, seed ^ u64::from(typical), 6);
        }
    }
}

#[test]
fn float_programs_match_direct_execution() {
    compare_mixture(float_mixture, 0x9_0009);
}

#[test]
fn vector_programs_match_direct_execution() {
    compare_mixture(vector_mixture, 0xa_000a);
}

#[test]
fn atomic_programs_match_direct_execution() {
    compare_mixture(atomic_mixture, 0xb_000b);
}

#[test]
fn mixed_programs_match_direct_execution() {
    compare_mixture(full_mixture, 0xc_000c);
}
