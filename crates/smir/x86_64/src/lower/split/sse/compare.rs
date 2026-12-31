//! Comparisons of numbers with the 32 predicates of AVX.

use super::super::emit::{Operand, Split, VPANDN, VPOR, Vex, compare_equal, vex};
use super::ZERO;

/// Predicates of SSE. The second and third one raise the invalid exception for
/// quiet NaNs, and so do their complements.
const EQUAL: u8 = 0;
const LESS: u8 = 1;
const LESS_OR_EQUAL: u8 = 2;
const UNORDERED: u8 = 3;
const NOT_EQUAL: u8 = 4;
const NOT_LESS: u8 = 5;
const NOT_LESS_OR_EQUAL: u8 = 6;
const ORDERED: u8 = 7;

/// Value for an element with a NaN.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Unordered {
    /// The one of the predicate.
    Same,
    Set,
    Clear,
}

/// A predicate of AVX in terms of those of SSE.
struct Predicate {
    /// `None` for a constant, which `unordered` names.
    relation: Option<u8>,
    /// Whether the second operand is the left one of the relation.
    is_swapped: bool,
    unordered: Unordered,
    /// Whether a quiet NaN raises the invalid exception.
    is_signaling: bool,
}

/// The predicate `number`, which SSE does not have.
///
/// See the Intel SDM, Vol. 2A, "CMPPD", table 3-1.
fn predicate(number: u8) -> Predicate {
    use Unordered::{Clear, Same, Set};
    let new = |relation, is_swapped, unordered| Predicate {
        relation: Some(relation),
        is_swapped,
        unordered,
        // The predicates from 16 have the other behavior of those below.
        is_signaling: matches!(number, 0x09 | 0x0A | 0x0D | 0x0E | 0x10 | 0x13 | 0x14)
            || matches!(number, 0x17 | 0x18 | 0x1B | 0x1C | 0x1F),
    };
    let constant = |unordered| Predicate {
        relation: None,
        ..new(EQUAL, false, unordered)
    };
    match number {
        // EQ_UQ, EQ_US.
        0x08 | 0x18 => new(EQUAL, false, Set),
        // NGE, NGT: the complements of the swapped LE and LT.
        0x09 | 0x19 => new(NOT_LESS_OR_EQUAL, true, Set),
        0x0A | 0x1A => new(NOT_LESS, true, Set),
        // FALSE, TRUE.
        0x0B | 0x1B => constant(Clear),
        0x0F | 0x1F => constant(Set),
        // NEQ_OQ, NEQ_OS.
        0x0C | 0x1C => new(NOT_EQUAL, false, Clear),
        // GE, GT.
        0x0D | 0x1D => new(LESS_OR_EQUAL, true, Clear),
        0x0E | 0x1E => new(LESS, true, Clear),
        // EQ_OS, LT_OQ, LE_OQ.
        0x10 => new(EQUAL, false, Same),
        0x11 => new(LESS, false, Clear),
        0x12 => new(LESS_OR_EQUAL, false, Clear),
        // UNORD_S, NEQ_US, ORD_S.
        0x13 => new(UNORDERED, false, Same),
        0x14 => new(NOT_EQUAL, false, Same),
        0x17 => new(ORDERED, false, Same),
        // NLT_UQ, NLE_UQ.
        0x15 => new(NOT_LESS, false, Set),
        0x16 => new(NOT_LESS_OR_EQUAL, false, Set),
        _ => new(number & 7, false, Same),
    }
}

impl Split<'_> {
    /// `VCMPPS`, `VCMPPD`, `VCMPSS`, `VCMPSD`.
    pub(super) fn compare_numbers(
        &mut self,
        insn: Vex,
        long: bool,
        target: u8,
        sources: [Operand; 2],
        number: u8,
    ) {
        let is_scalar = insn.pp >= 2;
        let number = number & 0x1F;
        self.write_halves(long, target, |split, upper| {
            let halves = sources.map(|source| split.part(source, upper));
            if number < 8 {
                let place = (target, upper);
                return split.binary_part(insn, place, halves, !is_scalar, Some(number));
            }
            let value = split.compare_by(insn, halves, predicate(number));
            if !is_scalar {
                return value;
            }
            // MOVSS or MOVSD: the first source gives the other elements.
            let result = split.spare(4);
            split.get(result, halves[0]);
            split.sse_registers(vex(1, insn.pp, 0x10), result, value);
            result
        });
    }

    /// Host register with the lanes of a comparison that SSE does not have.
    fn compare_by(&mut self, insn: Vex, halves: [Operand; 2], predicate: Predicate) -> u8 {
        let [mut left, mut right] = [self.spare(0), self.spare(1)];
        for (register, half) in [left, right].into_iter().zip(halves) {
            self.get(register, half);
        }
        if predicate.is_swapped {
            std::mem::swap(&mut left, &mut right);
        }
        let compare = |split: &mut Self, first, second, relation| {
            split.sse_op(insn, first, Operand::Register(second), Some(relation));
        };
        let [unordered, result] = [self.spare(2), self.spare(3)];
        self.get(unordered, Operand::Register(left));
        compare(self, unordered, right, UNORDERED);

        // LT and its relatives signal by themselves.
        let signals = |relation| {
            matches!(
                relation,
                LESS | LESS_OR_EQUAL | NOT_LESS | NOT_LESS_OR_EQUAL
            )
        };
        let is_quiet = !predicate.is_signaling && predicate.relation.is_some_and(signals);
        if is_quiet {
            // Zeros replace the operands of the elements with a NaN.
            self.get(result, Operand::Register(unordered));
            self.sse_registers(VPANDN, result, left);
            self.get(left, Operand::Register(unordered));
            self.sse_registers(VPANDN, left, right);
            (left, right) = (result, left);
        }
        match predicate.relation {
            Some(relation) => {
                self.get(result, Operand::Register(left));
                compare(self, result, right, relation);
            }
            None if predicate.unordered == Unordered::Set => {
                self.sse_registers(compare_equal(4), result, result);
            }
            None => self.get(result, ZERO),
        }
        if predicate.is_signaling && !predicate.relation.is_some_and(signals) {
            compare(self, left, right, LESS);
        }
        match predicate.unordered {
            Unordered::Same => result,
            Unordered::Set => {
                self.sse_registers(VPOR, result, unordered);
                result
            }
            Unordered::Clear => {
                self.sse_registers(VPANDN, unordered, result);
                unordered
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Relation of `left` to `right`, or `None` with a NaN.
    fn holds(predicate: &Predicate, order: Option<std::cmp::Ordering>) -> bool {
        use std::cmp::Ordering::{Equal, Less};
        let order = match predicate.is_swapped {
            true => order.map(std::cmp::Ordering::reverse),
            false => order,
        };
        let value = match predicate.relation {
            None => predicate.unordered == Unordered::Set,
            Some(EQUAL) => order == Some(Equal),
            Some(LESS) => order == Some(Less),
            Some(LESS_OR_EQUAL) => matches!(order, Some(Less | Equal)),
            Some(UNORDERED) => order.is_none(),
            Some(NOT_EQUAL) => order != Some(Equal),
            Some(NOT_LESS) => order != Some(Less),
            Some(NOT_LESS_OR_EQUAL) => !matches!(order, Some(Less | Equal)),
            Some(_) => order.is_some(),
        };
        match (order, predicate.unordered) {
            (None, Unordered::Set) => true,
            (None, Unordered::Clear) => false,
            _ => value,
        }
    }

    /// The names of the predicates in the Intel SDM, Vol. 2A, table 3-1.
    #[test]
    fn predicates_have_the_relations_of_their_names() {
        use std::cmp::Ordering::{Equal, Greater, Less};
        // Results for greater, less, equal and unordered, and whether a quiet NaN
        // signals.
        let table = [
            (0x08, [false, false, true, true], false),
            (0x09, [false, true, false, true], true),
            (0x0A, [false, true, true, true], true),
            (0x0B, [false; 4], false),
            (0x0C, [true, true, false, false], false),
            (0x0D, [true, false, true, false], true),
            (0x0E, [true, false, false, false], true),
            (0x0F, [true; 4], false),
            (0x10, [false, false, true, false], true),
            (0x11, [false, true, false, false], false),
            (0x12, [false, true, true, false], false),
            (0x13, [false, false, false, true], true),
            (0x14, [true, true, false, true], true),
            (0x15, [true, false, true, true], false),
            (0x16, [true, false, false, true], false),
            (0x17, [true, true, true, false], true),
            (0x18, [false, false, true, true], true),
            (0x19, [false, true, false, true], false),
            (0x1A, [false, true, true, true], false),
            (0x1B, [false; 4], true),
            (0x1C, [true, true, false, false], true),
            (0x1D, [true, false, true, false], false),
            (0x1E, [true, false, false, false], false),
            (0x1F, [true; 4], true),
        ];
        assert_eq!(table.len(), 24);
        for (number, results, signals) in table {
            let predicate = predicate(number);
            let orders = [Some(Greater), Some(Less), Some(Equal), None];
            assert_eq!(
                orders.map(|order| holds(&predicate, order)),
                results,
                "{number:#04x}"
            );
            assert_eq!(predicate.is_signaling, signals, "{number:#04x}");
        }
    }
}
