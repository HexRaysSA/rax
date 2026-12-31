//! Generated programs under conditions that real code creates and that random
//! instructions rarely do: no free host register, addresses with a tag, a memory
//! with allocation tags, and accesses that have to be aligned.

use std::collections::BTreeMap;

use super::programs::{
    BASES, access_neighbours, add_extensions, compare_programs_with, is_exclusive,
};
use super::tags::{Route, add_tags};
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

fn ignore_tags(cpu: &mut AArch64Cpu) {
    cpu.sysregs.el1.tcr |= TCR_TBI0;
    cpu.sysregs.el2.tcr |= TCR_TBI;
    cpu.sysregs.el3.tcr |= TCR_TBI;
}

#[test]
fn programs_with_tagged_addresses_match_the_interpreter() {
    compare_programs_with(Setup::at(1).sctlr, ignore_tags, tag_addresses);
}

/// An instruction for allocation tags whose base is a data address. The other
/// operand mostly has the tag of the data.
fn tag_instruction(random: &mut Random) -> u32 {
    let base = BASES.start() + random.below(4) as u32;
    let other = match random.below(8) {
        0 => random.below(8) as u32,
        _ => BASES.start() + random.below(4) as u32,
    };
    let operands = base << 5 | other;
    let offset = (random.below(9) as u32).wrapping_sub(4) & 0x1ff;
    let mode = random.pick(&[1, 2, 2, 2, 3]);
    match random.below(24) {
        // STG, STZG, ST2G and STZ2G.
        0..=8 => {
            let operation = random.below(4) as u32;
            0xd920_0000 | operation << 22 | offset << 12 | mode << 10 | operands
        }
        9..=11 => 0xd960_0000 | offset << 12 | base << 5 | random.below(16) as u32, // ldg
        // STGP of two registers without the address.
        12 | 13 => {
            let values = [random.below(16), random.below(16)].map(|value| value as u32);
            let registers = values[0] << 10 | base << 5 | values[1];
            0x6800_0000 | mode << 23 | (offset & 0x7f) << 15 | registers
        }
        14 => 0xd9e0_0000 | base << 5 | random.below(16) as u32, // ldgm
        // STGM and STZGM.
        15 => 0xd9a0_0000 | operands,
        16 => 0xd920_0000 | operands,
        // DC GVA, DC GZVA and DC ZVA.
        17 => 0xd50b_7460 | base,
        18 => 0xd50b_7480 | base,
        19 | 20 => 0xd50b_7420 | base,
        // ADDG and SUBG, which seldom change the tag.
        21 | 22 => {
            let operation = random.pick(&[0x9180_0000, 0xd180_0000]);
            let tag = u32::from(random.below(8) == 0);
            operation | (random.below(4) as u32) << 16 | tag << 10 | base << 5 | base
        }
        _ => 0x9ac0_1000 | random.below(8) as u32 | base << 5, // irg
    }
}

/// Programs in a memory with allocation tags. Accesses that are close to each other
/// share a lookup in other memories.
fn compare_programs_with_tags(is_checked: bool) {
    let configure = |cpu: &mut AArch64Cpu| {
        add_extensions(cpu);
        ignore_tags(cpu);
        add_tags(cpu, BTreeMap::new(), is_checked, Route::Inline);
    };
    compare_programs_with(Setup::at(1).sctlr, configure, |random, body| {
        for _ in 0..random.below(12) {
            body.insert(position(random, body), tag_instruction(random));
        }
        if random.below(2) == 0 {
            access_neighbours(random, body);
        }
    });
}

#[test]
fn programs_with_allocation_tags_match_the_interpreter() {
    compare_programs_with_tags(false);
}

#[test]
fn programs_that_compare_allocation_tags_match_the_interpreter() {
    compare_programs_with_tags(true);
}

#[test]
fn programs_with_checked_alignment_match_the_interpreter() {
    compare_programs_with(Setup::at(1).sctlr | SCTLR_A, |_| {}, |_, _| {});
}
