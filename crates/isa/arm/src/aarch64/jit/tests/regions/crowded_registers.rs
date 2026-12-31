//! Loops in regions that name every register.
//!
//! Native code leaves registers that only the code around a loop names in the
//! register file, and uses their host registers for the loop. The instructions of
//! these programs name them in all roles, also in the loop.

use super::programs::{BASES, STATUS_VALUES, compare_programs_with};
use super::*;
use crate::aarch64::jit::tests::walker::Random;

/// Counts the iterations of the inner loop. No instruction of a generated program
/// writes it.
const COUNT: u32 = STATUS_VALUES[0];

/// An instruction that names `first` and maybe `second`.
fn name_registers(random: &mut Random, first: u32, second: u32) -> u32 {
    let base = BASES.start() + random.below(4) as u32;
    let slots = (random.below(64) as u32) << 15 | second << 10 | base << 5 | first;
    match random.below(7) {
        // casp of the pairs that contain first and second, [base]
        6 => 0x4820_7c00 | (first & !1) << 16 | base << 5 | second & !1,
        0 => 0xa900_0000 | slots, // stp first, second, [base, #]
        1 => 0xa940_0000 | slots, // ldp first, second, [base, #]
        // cinc first, second, ne
        2 => 0x9a80_0400 | second << 16 | second << 5 | first,
        // extr first, first, second, #7
        3 => 0x93c0_1c00 | second << 16 | first << 5 | first,
        _ => 0x9100_0400 | first << 5 | first, // add first, first, #1
    }
}

/// Put the instructions of `body` in a loop of their own, behind instructions that
/// name the registers which generated programs may change.
fn surround(random: &mut Random, body: &mut Vec<u32>) {
    let inner = std::mem::take(body);
    let mut register = 0;
    while register < COUNT {
        body.push(name_registers(random, register, (register + 1) % COUNT));
        register += 1 + random.below(2) as u32;
    }
    let iterations = 1 + random.below(6) as u32;
    body.push(0xd280_0000 | iterations << 5 | COUNT); // mov count, #iterations
    let length = inner.len() as u32;
    body.extend(inner);
    body.push(0xd100_0400 | COUNT << 5 | COUNT); // sub count, count, #1
    let back = (length + 1).wrapping_neg() & 0x7_ffff;
    body.push(0xb500_0000 | back << 5 | COUNT); // cbnz count, inner
}

/// A computation that writes one of `registers` and mostly reads them as well. Some of
/// them need several host instructions or a temporary value.
fn compute(random: &mut Random, registers: &[u32]) -> u32 {
    let mut source = || match random.below(12) {
        0 => 31,
        1 => BASES.start() + random.below(4) as u32,
        _ => random.pick(registers),
    };
    let [first, second, third] = std::array::from_fn(|_| source());
    let target = random.pick(registers);
    let operands = second << 16 | first << 5 | target;
    match random.below(20) {
        0 => 0x8b00_0000 | operands,               // add x
        1 => 0x2b00_0000 | operands,               // adds w
        2 => 0xba00_0000 | operands,               // adcs x
        3 => 0x1a00_0000 | operands,               // adc w
        4 => 0xfa00_0000 | operands,               // sbcs x
        5 => 0x9bc0_7c00 | operands,               // umulh
        6 => 0x9b40_7c00 | operands,               // smulh
        7 => 0x9b00_0000 | third << 10 | operands, // madd x
        8 => 0x9b00_8000 | third << 10 | operands, // msub x
        9 => 0x9ba0_0000 | third << 10 | operands, // umaddl
        10 => 0xca00_0c00 | operands,              // eor x, lsl #3
        11 => 0x8ae0_1400 | operands,              // bic x, ror #5
        12 => 0x6a00_0000 | operands,              // ands w
        13 => 0x9a80_1000 | operands,              // csel x, ne
        14 => 0x93c0_1c00 | operands,              // extr x, #7
        15 => 0x9ac0_2000 | operands,              // lsl x, by a register
        16 => 0x9ac0_0800 | operands,              // udiv x
        17 => 0xb340_1c00 | first << 5 | target,   // bfxil x, #0, #8
        18 => 0xfa43_1801 | first << 5,            // ccmp x, #3, #1, ne
        _ => {
            let other = random.pick(registers);
            name_registers(random, target, other)
        }
    }
}

#[test]
fn programs_that_name_every_register_match_the_interpreter() {
    compare_programs_with(Setup::at(1).sctlr, |_| {}, surround);
}

/// Computations with registers that the loop behind them does not name, so that they are
/// in the file. A scratch register keeps a value from one computation to the next.
#[test]
fn computations_with_registers_in_the_file_match_the_interpreter() {
    let replace = |random: &mut Random, body: &mut Vec<u32>| {
        let registers: [u32; 4] = std::array::from_fn(|_| random.below(COUNT.into()) as u32);
        let others: Vec<u32> = (0..COUNT)
            .filter(|register| !registers.contains(register))
            .collect();
        let name = |pair: &[u32]| name_registers(random, pair[0], pair[1]);
        *body = others.windows(2).step_by(2).map(name).collect();
        surround(random, body);
        let length = 5 + random.below(40);
        let computations = (0..length).map(|_| compute(random, &registers));
        body.splice(..0, computations.collect::<Vec<_>>());
    };
    compare_programs_with(Setup::at(1).sctlr, |_| {}, replace);
}
