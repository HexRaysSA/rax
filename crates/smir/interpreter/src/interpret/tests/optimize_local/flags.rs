//! Comparisons that repeat what the flags or an older comparison already tell.

use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{Condition, OpWidth, SrcOperand};
use rax_smir::optimize::{RegionContract, run_passes};

use super::{ALL_WIDTHS, BOUNDARIES, Guest, I, Ops, R, WORD_WIDTHS, execute, function};

const CONDITIONS: [Condition; 14] = [
    Condition::Eq,
    Condition::Ne,
    Condition::Ult,
    Condition::Ule,
    Condition::Ugt,
    Condition::Uge,
    Condition::Slt,
    Condition::Sle,
    Condition::Sgt,
    Condition::Sge,
    Condition::Negative,
    Condition::Positive,
    Condition::Overflow,
    Condition::NoOverflow,
];

/// Run `passes` over a function of one block and compare the runs before and
/// after them. Returns the remaining operations.
pub(super) fn run_and_compare(guest: Guest, kinds: &[OpKind], passes: &[&str]) -> Vec<OpKind> {
    let original = function(kinds);
    let mut optimized = original.clone();
    let changes = run_passes(&mut optimized, passes, &RegionContract::default())
        .expect("the passes are registered");
    let result: Vec<OpKind> = optimized.blocks[0]
        .ops
        .iter()
        .map(|op| op.kind.clone())
        .collect();
    if changes != 0 {
        for (position, &first) in BOUNDARIES.iter().enumerate() {
            for (offset, &second) in BOUNDARIES.iter().enumerate() {
                let third = BOUNDARIES[(position + offset) % BOUNDARIES.len()];
                let inputs = [first, second, third];
                let mut expected = execute(guest, &original, inputs);
                let mut actual = execute(guest, &optimized, inputs);
                if guest == Guest::RiscV {
                    // RISC-V has no status flags.
                    expected.rflags = 0;
                    actual.rflags = 0;
                }
                assert_eq!(
                    actual, expected,
                    "{guest:?} inputs {inputs:x?}\n{kinds:#?}\nbecame\n{result:#?}"
                );
            }
        }
    }
    result
}

impl Ops {
    fn cmp(self, a: u8, b: super::Operand) -> OpKind {
        OpKind::Cmp {
            src1: self.r(a),
            src2: self.operand(b),
            width: self.width,
        }
    }

    fn test(self, a: u8) -> OpKind {
        OpKind::Test {
            src1: self.r(a),
            src2: SrcOperand::Reg(self.r(a)),
            width: self.width,
        }
    }

    fn set(self, d: u8, cond: Condition) -> OpKind {
        OpKind::SetCC {
            dst: self.r(d),
            cond,
            width: self.width,
        }
    }
}

/// `kind` with a full flag update.
fn with_flags(mut kind: OpKind) -> OpKind {
    if let Some(flags) = kind.flags_written_mut() {
        *flags = FlagUpdate::All;
    }
    kind
}

#[track_caller]
fn assert_ops(actual: &[OpKind], expected: &[OpKind]) {
    assert_eq!(format!("{actual:#?}"), format!("{expected:#?}"));
}

fn compares(kinds: &[OpKind]) -> usize {
    kinds
        .iter()
        .filter(|kind| matches!(kind, OpKind::Cmp { .. } | OpKind::Test { .. }))
        .count()
}

/// Which conditions need no comparison after each kind of operation.
#[test]
fn a_result_is_not_compared_with_zero_again() {
    let of_logic = |_: Condition| true;
    let of_difference = |condition: Condition| {
        matches!(
            condition,
            Condition::Eq | Condition::Ne | Condition::Negative | Condition::Positive
        )
    };
    let without_carry = |condition: Condition| {
        !matches!(condition, Condition::Ult | Condition::Uge)
            && !matches!(condition, Condition::Ule | Condition::Ugt)
    };
    for guest in [Guest::X86, Guest::Arm] {
        let widths: &[OpWidth] = if guest == Guest::X86 {
            &ALL_WIDTHS
        } else {
            &WORD_WIDTHS
        };
        for &width in widths {
            let o = Ops { guest, width };
            let logic = [o.and(0, 0, R(1)), o.or(0, 0, R(1)), o.xor(0, 0, R(1))];
            let sums = [o.add(0, 0, R(1)), o.sub(0, 0, R(1)), o.sub(0, 0, I(1))];
            for condition in CONDITIONS {
                for test in [o.cmp(0, I(0)), o.test(0)] {
                    let is_subtraction = matches!(test, OpKind::Cmp { .. });
                    let sequence = |producer: &OpKind| {
                        [
                            producer.clone(),
                            test.clone(),
                            o.set(3, condition),
                            o.cmp(1, R(2)),
                        ]
                    };
                    for producer in &logic {
                        let kinds = sequence(&with_flags(producer.clone()));
                        let result = run_and_compare(guest, &kinds, &["redundant-compares"]);
                        let removed = if guest == Guest::Arm && is_subtraction {
                            without_carry(condition)
                        } else {
                            of_logic(condition)
                        };
                        assert_eq!(
                            compares(&result),
                            2 - usize::from(removed),
                            "{guest:?} {condition:?}\n{kinds:#?}"
                        );
                    }
                    for producer in &sums {
                        for producer in [producer.clone(), with_flags(producer.clone())] {
                            let kinds = sequence(&producer);
                            let result = run_and_compare(guest, &kinds, &["redundant-compares"]);
                            // A narrow x86 result without flags has no
                            // two-address form that the lowerers admit.
                            let expected = 2 - usize::from(of_difference(condition));
                            assert_eq!(
                                compares(&result),
                                expected,
                                "{guest:?} {condition:?}\n{kinds:#?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_comparison_whose_flags_leave_the_block_stays() {
    for (guest, removed) in [(Guest::X86, true), (Guest::Arm, true)] {
        for width in WORD_WIDTHS {
            let o = Ops { guest, width };
            // Every flag is observed: only a logical result has all of them.
            let logic = [with_flags(o.and(0, 0, R(1))), o.test(0)];
            let result = run_and_compare(guest, &logic, &["redundant-compares"]);
            assert_eq!(compares(&result), 1 - usize::from(removed));
            let sum = [with_flags(o.add(0, 0, R(1))), o.test(0)];
            let result = run_and_compare(guest, &sum, &["redundant-compares"]);
            assert_eq!(compares(&result), 1);
        }
    }
}

#[test]
fn an_operation_sets_flags_only_when_nothing_uses_the_older_ones() {
    for guest in [Guest::X86, Guest::Arm] {
        for width in WORD_WIDTHS {
            let o = Ops { guest, width };
            let end = [o.set(3, Condition::Eq), o.cmp(1, R(2))];
            // A reader of the older flags between the two.
            let read = [o.add(0, 0, R(1)), o.set(4, Condition::Ult), o.test(0)];
            // Another producer between the two.
            let write = [o.add(0, 0, R(1)), with_flags(o.add(4, 4, R(1))), o.test(0)];
            // The register changed after the operation.
            let changed = [o.add(0, 0, R(1)), o.mov(0, R(2)), o.test(0)];
            for start in [read, write, changed] {
                let kinds: Vec<OpKind> = start.into_iter().chain(end.clone()).collect();
                let result = run_and_compare(guest, &kinds, &["redundant-compares"]);
                assert_eq!(compares(&result), 2, "{guest:?}\n{result:#?}");
            }
        }
    }
}

#[test]
fn a_truth_value_is_not_compared_with_zero() {
    let guest = Guest::RiscV;
    let passes = ["forwarded-conditions", "dead-code", "forwarded-conditions"];
    for width in WORD_WIDTHS {
        let o = Ops { guest, width };
        for condition in CONDITIONS {
            for (test, expected) in [
                (Condition::Ne, condition),
                (Condition::Eq, condition.invert()),
            ] {
                let kinds = [
                    o.cmp(1, R(2)),
                    o.set(0, condition),
                    o.cmp(0, I(0)),
                    o.set(0, test),
                ];
                let result = run_and_compare(guest, &kinds, &passes);
                assert_ops(&result, &[o.cmp(1, R(2)), o.set(0, expected)]);

                // The truth value stays when it has another reader.
                let kinds = [
                    o.cmp(1, I(7)),
                    o.set(0, condition),
                    o.cmp(0, I(0)),
                    o.set(3, test),
                ];
                let result = run_and_compare(guest, &kinds, &passes);
                assert_ops(
                    &result,
                    &[
                        o.cmp(1, I(7)),
                        o.set(0, condition),
                        o.cmp(1, I(7)),
                        o.set(3, expected),
                    ],
                );
            }
            let kinds = [o.cmp(1, R(2)), o.set(0, condition), o.xor(0, 0, I(1))];
            let result = run_and_compare(guest, &kinds, &passes);
            assert_ops(&result, &[o.cmp(1, R(2)), o.set(0, condition.invert())]);
        }
    }
}

#[test]
fn a_difference_is_not_compared_with_zero() {
    let guest = Guest::RiscV;
    let passes = ["forwarded-conditions", "dead-code"];
    for width in WORD_WIDTHS {
        let o = Ops { guest, width };
        for condition in [Condition::Eq, Condition::Ne] {
            let set = o.set(0, condition);
            for (difference, comparison) in [
                (o.sub(0, 1, R(2)), o.cmp(1, R(2))),
                (o.xor(0, 1, R(2)), o.cmp(1, R(2))),
                (o.xor(0, 1, I(0x55)), o.cmp(1, I(0x55))),
                (o.add(0, 1, I(-5)), o.cmp(1, I(5))),
                (o.add(0, 1, I(9)), o.cmp(1, I(-9))),
            ] {
                let kinds = [difference, o.cmp(0, I(0)), set.clone()];
                let result = run_and_compare(guest, &kinds, &passes);
                assert_ops(&result, &[comparison, set.clone()]);
            }
        }
        // Order depends on the overflow of the difference.
        for condition in [Condition::Slt, Condition::Uge, Condition::Negative] {
            let kinds = [o.sub(0, 1, R(2)), o.cmp(0, I(0)), o.set(0, condition)];
            assert_ops(&run_and_compare(guest, &kinds, &passes), &kinds);
        }
    }
}

#[test]
fn conditions_stay_when_their_operands_changed() {
    let guest = Guest::RiscV;
    let passes = ["forwarded-conditions"];
    for width in WORD_WIDTHS {
        let o = Ops { guest, width };
        let sequences: [Vec<OpKind>; 4] = [
            // The truth value overwrites an operand.
            vec![
                o.cmp(1, R(2)),
                o.set(1, Condition::Slt),
                o.cmp(1, I(0)),
                o.set(3, Condition::Ne),
            ],
            vec![
                o.cmp(1, R(2)),
                o.set(0, Condition::Slt),
                o.add(2, 2, I(1)),
                o.cmp(0, I(0)),
                o.set(3, Condition::Ne),
            ],
            vec![o.sub(1, 1, R(2)), o.cmp(1, I(0)), o.set(3, Condition::Eq)],
            // Another operation reads the truth value before its negation.
            vec![
                o.cmp(1, R(2)),
                o.set(0, Condition::Slt),
                o.mov(3, R(0)),
                o.xor(0, 0, I(1)),
            ],
        ];
        for kinds in sequences {
            assert_ops(&run_and_compare(guest, &kinds, &passes), &kinds);
        }
    }
}
