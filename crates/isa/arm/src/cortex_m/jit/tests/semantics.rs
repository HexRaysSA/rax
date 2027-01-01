//! Random programs with branches, loops and conditional blocks.

use super::encodings::{Encoding, VARIANTS, is_straight, narrow_encodings, wide_encodings};
use super::*;
use crate::cortex_m::jit::kind::Kind;

const PROGRAMS: u32 = 400;
/// The instructions of a program.
const LENGTH: usize = 40;

/// The straight-line instructions of a variant, half of them 16 bits wide.
pub(super) struct Pool {
    variant: CortexMVariant,
    narrow: Vec<Encoding>,
    wide: Vec<Encoding>,
}

impl Pool {
    pub fn new(variant: CortexMVariant, random: &mut Random) -> Self {
        let useful = |encoding: &Encoding| {
            let kind = encoding.kind(CODE, 0, variant);
            is_straight(&kind)
                // The tests of special registers need chosen values.
                && !matches!(kind, Kind::Msr { .. } | Kind::Cps { .. })
        };
        Pool {
            variant,
            narrow: narrow_encodings().filter(useful).collect(),
            wide: wide_encodings(random, 8).filter(useful).collect(),
        }
    }

    /// An instruction for ITSTATE `it`.
    pub fn pick(&self, random: &mut Random, it: u32) -> Encoding {
        loop {
            let from = if self.wide.is_empty() || random.below(2) == 0 {
                &self.narrow
            } else {
                &self.wide
            };
            let encoding = from[random.below(from.len() as u32) as usize];
            if is_straight(&encoding.kind(CODE, it, self.variant)) {
                return encoding;
            }
        }
    }

    /// A program whose branches stay inside it.
    fn program(&self, random: &mut Random) -> Vec<u16> {
        let mut code: Vec<u16> = Vec::new();
        // The branches as their index in the code. Targets are instruction
        // starts, which are known at the end.
        let mut branches = Vec::new();
        let mut starts = Vec::new();
        while starts.len() < LENGTH {
            starts.push(code.len());
            match random.below(12) {
                // b<cond>, or b.
                0 | 1 => {
                    let cond = random.below(15) as u16;
                    branches.push(code.len());
                    code.push(if cond == 14 {
                        0xE000
                    } else {
                        0xD000 | cond << 8
                    });
                }
                // cbz and cbnz, forward only.
                2 => code.push(0xB100 | (random.next() & 0x0817) as u16),
                3 if self.variant.has_thumb2() => {
                    let length = 1 + random.below(4);
                    let mask = 1 << (4 - length);
                    let firstcond = random.below(14);
                    let choices = random.next() & 0xF & !(2 * mask - 1);
                    code.push((0xBF00 | firstcond << 4 | choices | mask) as u16);
                    for index in 0..length {
                        // Not the last in the block, and the last.
                        let it = if index + 1 == length { 0x08 } else { 0x04 };
                        code.extend(self.pick(random, it).halfwords());
                    }
                }
                _ => code.extend(self.pick(random, 0).halfwords()),
            }
        }
        // cbz can jump over the last instruction.
        code.extend([BKPT; 4]);
        for index in branches {
            // Branches that jump back make loops.
            let target = starts[random.below(starts.len() as u32) as usize];
            let offset = target as i32 - (index as i32 + 2);
            let bits = if code[index] == 0xE000 { 0x7FF } else { 0xFF };
            code[index] |= offset as u16 & bits;
        }
        code
    }
}

#[test]
fn random_programs_agree_with_the_interpreter() {
    let mut random = Random::new(0x5E3A_17C5);
    for variant in VARIANTS {
        let pool = Pool::new(variant, &mut random);
        let mut pair = Pair::new(variant);
        for number in 0..PROGRAMS {
            let code = pool.program(&mut random);
            pair.prepare(&mut random, &code);
            pair.enter(CODE, 0);
            let mut left = 600u64;
            while left != 0 {
                let limit = left.min(u64::from(random.below(200)) + 1);
                left -= limit;
                let progress = pair
                    .run_described(limit, || format!("{variant:?} program {number}: {code:x?}"));
                if let Some(stop) = progress.stop {
                    if stop.result.is_ok() {
                        break;
                    }
                    // A fault ends the run in front of the instruction. New
                    // values give the program another chance.
                    let (pc, it) = (pair.native.pc, pair.native.it_state());
                    pair.randomize(&mut random);
                    pair.enter(pc, it);
                }
            }
        }
        let stats = stats(&pair.native);
        println!("{variant:?}: {stats:?}");
        // With some seeds of `RAX_A32_JIT_SEED`, few programs of the Cortex-M0 have loops.
        assert!(stats.native > u64::from(PROGRAMS) * 20);
        assert_eq!(stats.failed, 0);
    }
}
