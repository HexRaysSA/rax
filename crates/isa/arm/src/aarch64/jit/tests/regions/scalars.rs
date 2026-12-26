//! Generated programs of integer instructions over five registers and SP,
//! compared with the interpreter.
//!
//! The optimizer looks through the operations that computed an operand. The few
//! registers and the boundary immediates give it a chain of definitions for most
//! operands, and the programs copy SP and use it as an operand, because SP has no
//! encoding in many of the instructions that a rewritten chain could become.
//! Accesses use an index register, a write-back or the stack.

use super::encodings::Side;
use super::programs::{BASES, compare_program, program, reduce};
use super::*;
use crate::aarch64::jit::plan::{Execution, Planner};
use crate::aarch64::jit::tests::walker::Random;
use rax_smir::lift::ControlFlow;

/// Programs per run, unless `RAX_A64_JIT_PROGRAMS` is set.
const PROGRAMS: u64 = 3000;
/// The host reserves X18, so its value lives in memory during a region.
const REGISTERS: [u32; 5] = [0, 1, 2, 3, 18];
const SP: u32 = 31;
const SIXTY_FOUR: u32 = 1 << 31;

fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |value| value.parse().unwrap())
}

/// Draws instruction words. An access brings the words that prepare its index.
struct Generator<'a> {
    random: &'a mut Random,
}

impl Generator<'_> {
    fn below(&mut self, limit: u32) -> u32 {
        self.random.below(limit.into()) as u32
    }

    fn register(&mut self) -> u32 {
        self.random.pick(&REGISTERS)
    }

    /// The Rm, Rn and Rd fields.
    fn registers(&mut self) -> u32 {
        self.register() << 16 | self.source_and_destination()
    }

    fn source_and_destination(&mut self) -> u32 {
        self.register() << 5 | self.register()
    }

    /// The `sf` bit.
    fn width(&mut self) -> u32 {
        self.below(5).min(1) * SIXTY_FOUR
    }

    fn is_wide(word: u32) -> bool {
        word & SIXTY_FOUR != 0
    }

    /// A shift or bit position below the width of `word`.
    fn position(&mut self, word: u32) -> u32 {
        let position = self
            .random
            .pick(&[0, 1, 2, 3, 4, 7, 8, 15, 16, 24, 31, 32, 48, 56, 60, 63]);
        if Self::is_wide(word) {
            position
        } else {
            position & 31
        }
    }

    fn add_immediate(&mut self) -> u32 {
        let base = 0x1100_0000 | self.width() | self.below(2) << 30;
        let immediate = self.random.pick(&[0, 1, 7, 8, 16, 0xff, 0x100, 0xfff]);
        let shifted = u32::from(self.below(8) == 0) << 22;
        let source = if self.below(3) == 0 {
            SP
        } else {
            self.register()
        };
        let sets_flags = u32::from(self.below(6) == 0) << 29;
        base | sets_flags | shifted | immediate << 10 | source << 5 | self.register()
    }

    fn logic_immediate(&mut self) -> u32 {
        let base = 0x1200_0000 | self.width() | self.below(4) << 29;
        let element = if Self::is_wide(base) { 1 << 22 } else { 0 };
        let ones = self.position(base).min(if element != 0 { 62 } else { 30 });
        let rotation = if self.below(2) == 0 {
            0
        } else {
            self.position(base)
        };
        base | element | rotation << 16 | ones << 10 | self.source_and_destination()
    }

    fn shifted_register(&mut self) -> u32 {
        let is_logic = self.below(2) == 0;
        let mut word = self.width() | self.registers();
        word |= if is_logic {
            0x0a00_0000 | self.below(4) << 29 | self.below(2) << 21 | self.below(4) << 22
        } else {
            0x0b00_0000 | self.below(2) << 30 | self.below(3) << 22
        };
        if !is_logic && self.below(6) == 0 {
            word |= 1 << 29;
        }
        let amount = if self.below(2) == 0 {
            0
        } else {
            self.position(word)
        };
        word | amount << 10
    }

    fn extended_register(&mut self) -> u32 {
        let mut word = 0x0b20_0000 | self.width() | self.below(2) << 30 | self.registers();
        if self.below(3) == 0 {
            word |= SP << 5;
        }
        word | self.below(8) << 13 | self.below(5) << 10
    }

    fn bit_field(&mut self) -> u32 {
        let base = 0x1300_0000 | self.width();
        let size = if Self::is_wide(base) { 1 << 22 } else { 0 };
        let fields = self.position(base) << 16 | self.position(base) << 10;
        if self.below(5) == 0 {
            // EXTR, which is a rotate for equal sources.
            let amount = self.position(base) << 10;
            return base | 0x0080_0000 | size | amount | self.registers();
        }
        base | size | self.below(3) << 29 | fields | self.source_and_destination()
    }

    fn move_immediate(&mut self) -> u32 {
        let base = 0x1280_0000 | self.width() | self.random.pick(&[0, 2, 3]) << 29;
        let halfwords = if Self::is_wide(base) { 4 } else { 2 };
        let values = [0, 1, 2, 3, 5, 7, 8, 9, 0x10, 0x3f, 0xff, 0x8000, 0xffff];
        let value = self.random.pick(&values);
        base | self.below(halfwords) << 21 | value << 5 | self.register()
    }

    fn multiply_or_divide(&mut self) -> u32 {
        let accumulator = if self.below(2) == 0 {
            31
        } else {
            self.register()
        };
        match self.below(4) {
            0 | 1 => {
                let subtract = self.below(2) << 15;
                0x1b00_0000 | self.width() | subtract | accumulator << 10 | self.registers()
            }
            2 => {
                let signedness = self.random.pick(&[1, 5]) << 21;
                0x9b00_0000 | signedness | accumulator << 10 | self.registers()
            }
            _ => 0x1ac0_0800 | self.width() | self.below(2) << 10 | self.registers(),
        }
    }

    fn variable_shift(&mut self) -> u32 {
        0x1ac0_2000 | self.width() | self.below(4) << 10 | self.registers()
    }

    /// RBIT, REV16, REV32, REV, CLZ or CLS.
    fn one_source(&mut self) -> u32 {
        0x5ac0_0000 | self.width() | self.below(6) << 10 | self.source_and_destination()
    }

    fn conditional(&mut self) -> u32 {
        let condition = self.below(14) << 12;
        match self.below(3) {
            0 => {
                // CMP, CMN or TST of two registers.
                let form = self.random.pick(&[0x6b00_0000, 0x2b00_0000, 0x6a00_0000]);
                form | self.width() | self.registers() | 31
            }
            1 => {
                let zero = if self.below(3) == 0 { 31 << 16 } else { 0 };
                let form = self.below(2) << 30 | self.below(2) << 10;
                0x1a80_0000 | self.width() | form | condition | self.registers() | zero
            }
            // CSET
            _ => 0x1a9f_07e0 | self.width() | condition | self.register(),
        }
    }

    /// An access, after the words that bring its index into range.
    fn access(&mut self) -> Vec<u32> {
        let base = BASES.start() + self.below(4);
        let on_stack = self.below(4) == 0;
        let base = if on_stack { SP } else { base };
        let is_load = self.below(2);
        match self.below(6) {
            5 => {
                // LD1 or ST1 of a vector, which adds the index to the base.
                let index = self.register();
                // and index, index, #0x70, which keeps SP aligned.
                let mask = 0x927c_0800 | index << 5 | index;
                let form = 0x4c80_7000 | is_load << 22 | index << 16;
                vec![mask, form | base << 5 | self.below(4)]
            }
            0 | 1 => {
                let index = self.register();
                // and index, index, #0x7f
                let mask = 0x9240_1800 | index << 5 | index;
                let option = self.random.pick(&[2, 3, 6, 7]);
                let scaled = self.below(2);
                let size = self.below(4);
                let form = 0x3820_0800 | size << 30 | is_load << 22 | index << 16;
                let access = form | option << 13 | scaled << 12 | base << 5 | self.register();
                vec![mask, access]
            }
            2 => {
                // Pre- or post-indexed. SP stays aligned.
                let offset = (self.below(3) * 16).wrapping_sub(16) & 0x1ff;
                let mode = self.random.pick(&[0x400, 0xc00]);
                let form = 0x3800_0000 | self.below(4) << 30 | is_load << 22;
                vec![form | offset << 12 | mode | base << 5 | self.register()]
            }
            3 => {
                let mode = self.random.pick(&[0x2880_0000, 0x2900_0000, 0x2980_0000]);
                let offset = (self.below(3) * 2).wrapping_sub(2) & 0x7f;
                let first = self.register();
                let second = REGISTERS[(first as usize + 1) % 4];
                let form = mode | 1 << 31 | is_load << 22 | offset << 15;
                vec![form | second << 10 | base << 5 | first]
            }
            _ => {
                let form = 0x3900_0000 | self.below(4) << 30 | is_load << 22;
                vec![form | self.below(16) << 10 | base << 5 | self.register()]
            }
        }
    }

    fn words(&mut self) -> Vec<u32> {
        vec![match self.below(20) {
            0..=3 => self.add_immediate(),
            4..=6 => self.logic_immediate(),
            7..=9 => self.shifted_register(),
            10 => self.extended_register(),
            11 | 12 => self.bit_field(),
            13 => self.move_immediate(),
            14 => self.multiply_or_divide(),
            15 => self.variable_shift(),
            16 => self.one_source(),
            17 | 18 => self.conditional(),
            _ => return self.access(),
        }]
    }
}

/// Whether a region runs `word` natively and continues after it.
fn is_native(cpu: &AArch64Cpu, word: u32) -> bool {
    let planned = Planner::new(cpu).plan(CODE, word);
    planned.execution == Execution::Native
        && matches!(
            planned.flow,
            ControlFlow::NextInsn | ControlFlow::Fallthrough
        )
}

#[test]
fn integer_programs_match_the_interpreter() {
    let programs = setting("RAX_A64_JIT_PROGRAMS", PROGRAMS);
    let first = setting("RAX_A64_JIT_SWEEP_SEED", 0);
    let new_sides = || [true, false].map(|jit| Side::new(Setup::at(1), jit));
    let mut sides = new_sides();
    let mut executed = 0;
    let mut failures = Vec::new();
    for index in 0..programs {
        let seed = first + index;
        let random = &mut Random(seed);
        let el = random.below(2) as u8;
        let mut pending = Vec::new();
        let body = program(random, |random| {
            loop {
                if let Some(word) = pending.pop() {
                    return word;
                }
                pending = Generator { random }.words();
                pending.retain(|&word| is_native(&sides[0].cpu, word));
                pending.reverse();
            }
        });
        let (instructions, failure) = compare_program(&mut sides, &body, el, seed);
        executed += instructions;
        if failure.is_some() {
            let (body, failure) = reduce(&mut sides, &body, el, seed);
            failures.push(format!("seed {seed} at EL{el}: {body:#010x?}: {failure}"));
            sides = new_sides();
        }
        if failures.len() == 10 {
            break;
        }
    }
    println!("{executed} instructions of {programs} programs");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(executed > 40 * programs, "only {executed} instructions ran");
}
