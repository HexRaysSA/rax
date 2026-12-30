//! One rule and many executions.

use super::eval::{compute, evaluate};
use super::{Extend, FlagLayout, IMMEDIATE, Op, Rule, Width};

/// Executions of an instruction, each with the operands of its rules and the
/// values that they should have.
#[derive(Clone, Copy, Debug)]
pub struct Executions<'a> {
    pub values: &'a [u64],
    /// Values of each execution.
    pub width: usize,
    /// Where the recorded value is.
    pub target: usize,
    /// Bits of the value that exist.
    pub mask: u64,
    /// Where the previous value of the target is; see [`Rule::reads_old`].
    pub old: Option<usize>,
    /// Where the previous flags are; see [`Rule::reads_flags`].
    pub flags: Option<usize>,
}

impl Executions<'_> {
    /// Calls `value` with the operands, the previous value and the flags of
    /// each execution. Lists those where it does not return the target.
    #[inline(always)]
    fn compare(&self, misses: &mut Vec<u32>, value: impl Fn(&[u64], u64, u64) -> u64) {
        for (execution, row) in self.values.chunks_exact(self.width).enumerate() {
            let old = self.old.map_or(0, |at| row[at]);
            let flags = self.flags.map_or(0, |at| row[at]);
            if value(row, old, flags) & self.mask != row[self.target] {
                misses.push(execution as u32);
            }
        }
    }
}

/// Appends the executions in which `rule` computes another value than the
/// recorded one. Its operands are positions in a row.
pub fn scan(rule: &Rule, executions: &Executions<'_>, layout: FlagLayout, misses: &mut Vec<u32>) {
    // The frequent operations have loops of their own, which know them.
    macro_rules! scan_with {
        ($($op:ident)*) => {
            match rule.op {
                $(Op::$op => {
                    let rule = Rule { op: Op::$op, ..*rule };
                    let value = |row: &[u64], old, flags| compute(&rule, row, old, flags, layout);
                    executions.compare(misses, value);
                })*
                _ => {
                    let value = |row: &[u64], old, flags| evaluate(rule, row, old, flags, layout);
                    executions.compare(misses, value);
                }
            }
        };
    }
    let is_copy = rule.op == Op::Add && rule.y == IMMEDIATE;
    if is_copy && rule.width == Width::W64 && rule.extend_x == Extend::None {
        let (x, constant) = (usize::from(rule.x), rule.constant);
        return executions.compare(misses, |row, _, _| row[x].wrapping_add(constant));
    }
    scan_with! {
        Const Add Sub And Or Xor ShiftLeft ShiftRight Field Select FlagsAdd FlagsSub FlagsAnd
    }
}

#[cfg(test)]
mod tests {
    use super::super::{OPS, Shift};
    use super::*;
    use crate::testing::Random;

    fn random_rule(random: &mut Random, code: u8, operands: u16) -> Rule {
        let mut operand = || random.below(usize::from(operands)) as u16;
        let (x, y, z) = (operand(), operand(), operand());
        Rule {
            op: Op::from_code(code).unwrap(),
            width: Width::ALL[random.below(Width::ALL.len())],
            x,
            extend_x: Extend::ALL[random.below(Extend::ALL.len())],
            y: if random.below(3) == 0 { IMMEDIATE } else { y },
            extend_y: Extend::ALL[random.below(Extend::ALL.len())],
            shift_y: Shift {
                kind: random.below(4) as u8,
                amount: random.below(64) as u8,
            },
            z,
            constant: random.next() >> random.below(64),
        }
    }

    #[test]
    fn a_scan_finds_the_same_misses_as_single_evaluations() {
        const LAYOUTS: [FlagLayout; 3] = [FlagLayout::None, FlagLayout::X86, FlagLayout::Arm];
        let mut random = Random(5);
        for round in 0..200 * usize::from(OPS) {
            let rule = random_rule(&mut random, (round % usize::from(OPS)) as u8, 3);
            let layout = LAYOUTS[random.below(3)];
            // Three operands, the previous value, the flags and the target.
            let mut values = Vec::new();
            let mut expected = Vec::new();
            let mask = u64::MAX >> [0, 32, 48, 56][random.below(4)];
            for execution in 0..random.below(20) as u32 {
                let row: [u64; 5] = std::array::from_fn(|_| random.next() >> random.below(64));
                let mut target = evaluate(&rule, &row[..3], row[3], row[4], layout) & mask;
                if random.below(3) == 0 {
                    target ^= 1;
                    expected.push(execution);
                }
                values.extend(row);
                values.push(target);
            }
            let executions = Executions {
                values: &values,
                width: 6,
                target: 5,
                mask,
                old: Some(3),
                flags: Some(4),
            };
            let mut misses = Vec::new();
            scan(&rule, &executions, layout, &mut misses);
            assert_eq!(misses, expected, "{rule:?}");
        }
    }

    #[test]
    fn a_rule_tells_what_else_it_reads() {
        let mut random = Random(9);
        for round in 0..2000 * usize::from(OPS) {
            let rule = random_rule(&mut random, (round % usize::from(OPS)) as u8, 3);
            let operands: [u64; 3] = std::array::from_fn(|_| random.next() >> random.below(64));
            for layout in [FlagLayout::X86, FlagLayout::Arm] {
                let value = |old, flags| evaluate(&rule, &operands, old, flags, layout);
                let (old, flags) = (random.next(), random.next());
                if !rule.reads_old() {
                    assert_eq!(value(old, flags), value(0, flags), "{rule:?}");
                }
                if !rule.reads_flags() {
                    assert_eq!(value(old, flags), value(old, 0), "{rule:?}");
                }
            }
        }
    }

    #[test]
    fn a_moved_rule_computes_the_same() {
        let mut random = Random(13);
        for round in 0..100 * usize::from(OPS) {
            let rule = random_rule(&mut random, (round % usize::from(OPS)) as u8, 3);
            let operands: [u64; 3] = std::array::from_fn(|_| random.next());
            let elsewhere = [0, operands[2], operands[0], 0, operands[1]];
            let moved = rule.moved(|at| [2, 4, 1][usize::from(at)]);
            let value = |rule: &Rule, operands: &[u64]| {
                evaluate(rule, operands, 1, u64::MAX, FlagLayout::X86)
            };
            assert_eq!(value(&rule, &operands), value(&moved, &elsewhere));
            let places: Vec<u16> = rule
                .operands()
                .map(|at| [2, 4, 1][usize::from(at)])
                .collect();
            assert!(moved.operands().eq(places));
        }
    }
}
