//! Loops that move pointers through several pages.
//!
//! Native code translates the addresses of such a loop once and uses the result
//! until an access can leave its page. These programs have accesses on some
//! paths only, steps of both signs, indices, tables, pointers that memory
//! replaces, and pages without permissions.

use super::*;

const COUNT: u32 = 5;
const ADDRESS: u32 = 6;
/// Pointers from [`FIRST_POINTER`].
const FIRST_POINTER: u32 = 10;
const POINTERS: u64 = 3;
const INDEX: u32 = 15;
/// Registers for loaded values, integer and floating-point.
const FIRST_VALUE: u32 = 16;
const VALUES: u64 = 4;
const FFLAGS: u32 = 0x001;
const STEPS: [i32; 14] = [0, 0, 1, -1, 2, 4, 4, -4, 8, 8, -8, 24, -40, 300];

fn pick<T: Copy>(random: &mut Random, values: &[T]) -> T {
    values[random.below(values.len() as u64) as usize]
}

fn pointer(random: &mut Random) -> u32 {
    FIRST_POINTER + random.below(POINTERS) as u32
}

fn value(random: &mut Random) -> u32 {
    FIRST_VALUE + random.below(VALUES) as u32
}

/// A scalar load or store at `base`.
fn access(random: &mut Random, xlen: Xlen, base: u32) -> u32 {
    let is_wide = xlen == Xlen::Rv64;
    let mut offset = 4 * (random.below(24) as i32 - 8);
    if random.one_in(6) {
        offset += random.below(4) as i32;
    }
    if random.one_in(24) {
        offset *= 12;
    }
    let immediate = offset as u32;
    let stored = (immediate >> 5 & 0x7f) << 25 | (immediate & 0x1f) << 7;
    let register = value(random);
    match random.below(10) {
        0..=4 => {
            let formats: &[u32] = if is_wide {
                &[0, 1, 2, 3, 4, 5, 6]
            } else {
                &[0, 1, 2, 4, 5]
            };
            // A pointer from memory rarely has steps.
            let rd = if random.one_in(40) { base } else { register };
            0x03 | immediate << 20 | base << 15 | pick(random, formats) << 12 | rd << 7
        }
        5..=7 => {
            let formats: &[u32] = if is_wide { &[0, 1, 2, 3] } else { &[0, 1, 2] };
            0x23 | stored | register << 20 | base << 15 | pick(random, formats) << 12
        }
        8 => {
            let format = pick(random, &[2, 3]);
            0x07 | immediate << 20 | base << 15 | format << 12 | register << 7
        }
        _ => {
            let format = pick(random, &[2, 3]);
            0x27 | stored | register << 20 | base << 15 | format << 12
        }
    }
}

/// One or a few instructions of a loop body.
fn item(random: &mut Random, xlen: Xlen, code: &mut Vec<u32>) {
    match random.below(19) {
        16..=18 => {
            // An element of a table, which can lie in two pages.
            let base = pointer(random);
            let mask = pick(random, &[3, 15, 63, 127, 255, 255, 511]);
            let shift = random.below(4) as i32;
            code.push(andi(ADDRESS, value(random), mask));
            code.push(slli(ADDRESS, ADDRESS, shift));
            code.push(add(ADDRESS, ADDRESS, base));
            code.push(access(random, xlen, ADDRESS));
        }
        0..=8 => {
            let base = pointer(random);
            code.push(access(random, xlen, base));
        }
        9..=11 => {
            let base = pointer(random);
            let shift = random.below(4) as u32;
            if shift == 0 || random.one_in(2) {
                code.push(slli(ADDRESS, INDEX, shift as i32));
                code.push(add(ADDRESS, ADDRESS, base));
            } else {
                // SH1ADD, SH2ADD or SH3ADD.
                code.push(0x2000_0033 | base << 20 | INDEX << 15 | shift << 13 | ADDRESS << 7);
            }
            code.push(access(random, xlen, ADDRESS));
        }
        12 | 13 => {
            let mut skipped = Vec::new();
            for _ in 0..1 + random.below(3) {
                if random.one_in(6) {
                    let register = pointer(random);
                    skipped.push(addi(register, register, pick(random, &STEPS)));
                } else {
                    let base = pointer(random);
                    skipped.push(access(random, xlen, base));
                }
            }
            code.push(andi(ADDRESS, value(random), 1 << random.below(8)));
            code.push(beq(ADDRESS, 0, 4 * (skipped.len() as i32 + 1)));
            code.append(&mut skipped);
        }
        14 => {
            let (rd, left, right) = (value(random), value(random), value(random));
            code.push(match random.below(4) {
                0 | 1 => add(rd, left, right),
                // FADD, FSUB, FMUL or FDIV with the dynamic rounding mode.
                2 => {
                    let format = random.below(2) as u32;
                    let operation = random.below(4) as u32;
                    let registers = right << 20 | left << 15 | rd << 7;
                    operation << 27 | format << 25 | registers | 7 << 12 | 0x53
                }
                _ => csrr(rd, FFLAGS),
            });
        }
        _ => {
            let register = pointer(random);
            code.push(addi(register, register, pick(random, &STEPS)));
        }
    }
}

fn add_loop(random: &mut Random, xlen: Xlen, code: &mut Vec<u32>) {
    for n in 0..POINTERS as u32 {
        let register = FIRST_POINTER + n;
        let page = 0x1000 * (random.below(6) as u32);
        let distance = (DATA - PROGRAM) as u32 - 0x3000 + page;
        code.push(auipc(register, distance));
        let mut offset = random.below(0x1000) as i32 - 0x800;
        if !random.one_in(4) {
            offset &= !7;
        }
        code.push(addi(register, register, offset));
    }
    code.push(addi(INDEX, 0, random.below(256) as i32 - 128));
    code.push(addi(COUNT, 0, 1 + random.below(1500) as i32));
    let head = code.len();
    for _ in 0..1 + random.below(6) {
        item(random, xlen, code);
    }
    if random.one_in(12) {
        // AMOADD.W, whose callback can take translations back.
        code.push(0x2f | value(random) << 20 | pointer(random) << 15 | 2 << 12);
    }
    for n in 0..POINTERS as u32 {
        let register = FIRST_POINTER + n;
        code.push(addi(register, register, pick(random, &STEPS)));
    }
    code.push(addi(INDEX, INDEX, pick(random, &[1, 1, -1, 4])));
    code.push(addi(COUNT, COUNT, -1));
    let distance = 4 * (head as i32 - code.len() as i32);
    code.push(bne(COUNT, 0, distance));
}

/// Three loops that run again and again.
pub(super) fn program(random: &mut Random, xlen: Xlen) -> Vec<u8> {
    let mut code = Vec::new();
    for _ in 0..3 {
        add_loop(random, xlen, &mut code);
    }
    code.push(jal(0, -4 * code.len() as i32));
    assemble(&code)
}

#[test]
fn loops_over_pages_match_direct_execution() {
    let seed = seed_or(0xd_000d);
    for (xlen, privilege, driver, level) in [
        (Xlen::Rv64, Priv::Machine, Driver::Run, OptLevel::O2),
        (Xlen::Rv64, Priv::User, Driver::Run, OptLevel::O2),
        (Xlen::Rv64, Priv::Supervisor, Driver::Run, OptLevel::O0),
        (Xlen::Rv64, Priv::User, Driver::Slices, OptLevel::O2),
        (Xlen::Rv64, Priv::User, Driver::Verified, OptLevel::O2),
        (Xlen::Rv32, Priv::Machine, Driver::Run, OptLevel::O2),
    ] {
        let setup = Setup {
            config: config(xlen, full_isa(false)),
            privilege,
            sv39: privilege != Priv::Machine,
            driver,
            level,
            modifies_code: false,
        };
        compare_programs_of(&Pool::programs(program, xlen), setup, seed, 30);
    }
}
