//! Generated programs under conditions that real code creates and that random
//! instructions rarely do: no free host register, addresses with a tag, and
//! accesses that have to be aligned.

use super::programs::{BASES, compare_programs_with, is_exclusive};
use super::*;
use crate::aarch64::jit::tests::walker::Random;

const SCTLR_A: u64 = 1 << 1;
/// TCR_EL1.TBI0, and TBI of the other levels.
const TCR_TBI0: u64 = 1 << 37;
const TCR_TBI: u64 = 1 << 20;

/// Registers below this one may change without an effect on the loop.
const FREE_REGISTERS: u64 = 23;

/// A position in `body` that does not separate an exclusive sequence.
fn position(random: &mut Random, body: &[u32]) -> usize {
    loop {
        let position = random.below(body.len() as u64 + 1) as usize;
        let before = &body[position.saturating_sub(2)..position];
        if !before.iter().any(|&word| is_exclusive(word)) {
            return position;
        }
    }
}

/// Add instructions that read every general-purpose register and write most of
/// them, so that a region has no host register for its own values.
fn name_every_register(random: &mut Random, body: &mut Vec<u32>) {
    let mut sources: Vec<u32> = (0..32).collect();
    for index in (1..sources.len()).rev() {
        sources.swap(index, random.below(index as u64 + 1) as usize);
    }
    for pair in sources.chunks_exact(2) {
        let result = random.below(FREE_REGISTERS) as u32;
        let operation = random.pick(&[
            0xca00_0000, // eor
            0x8b00_0000, // add
            0xab00_0000, // adds
            0xeb00_0000, // subs
            0x9a00_0000, // adc
            0x1a80_0400, // csinc w, eq
        ]);
        let word = operation | pair[0] << 16 | pair[1] << 5 | result;
        body.insert(position(random, body), word);
    }
    // The registers that have no host register of the same name.
    for register in [18, 28, 30] {
        let word = 0x9100_0000 | random.below(16) as u32 * 8 << 10 | register << 5 | register;
        body.insert(position(random, body), word); // add register, register, #amount
    }
}

#[test]
fn programs_that_name_every_register_match_the_interpreter() {
    compare_programs_with(Setup::at(1).sctlr, |_| {}, name_every_register);
}

/// Put a tag into some data addresses and into the targets of branches.
fn tag_addresses(random: &mut Random, body: &mut Vec<u32>) {
    const ADR_X9: u32 = 0x1000_0009;
    let tag = |random: &mut Random, register: u32| {
        let tag = random.pick(&[0x01, 0x55, 0x80, 0xff]) as u32;
        0xf2e0_0000 | tag << 13 | register // movk register, #tag << 8, lsl #48
    };
    let mut index = 0;
    while index < body.len() {
        if body[index] & 0xffff_ff1f == ADR_X9 && random.below(2) == 0 {
            body[index] += 1 << 5;
            body.insert(index + 1, tag(random, 9));
        }
        index += 1;
    }
    for base in BASES {
        if random.below(4) != 0 {
            body.insert(0, tag(random, base));
        }
    }
}

#[test]
fn programs_with_tagged_addresses_match_the_interpreter() {
    let ignore_tags = |cpu: &mut AArch64Cpu| {
        cpu.sysregs.el1.tcr |= TCR_TBI0;
        cpu.sysregs.el2.tcr |= TCR_TBI;
        cpu.sysregs.el3.tcr |= TCR_TBI;
    };
    compare_programs_with(Setup::at(1).sctlr, ignore_tags, tag_addresses);
}

#[test]
fn programs_with_checked_alignment_match_the_interpreter() {
    compare_programs_with(Setup::at(1).sctlr | SCTLR_A, |_| {}, |_, _| {});
}
