//! Comparisons of numbers with the predicates of AVX.
//!
//! The predicates from 16 have the relation of those below. A quiet NaN raises the
//! invalid exception for one of the two. See the Intel SDM, Vol. 2A, "CMPPD", table 3-1.

use super::sequence::Sequence;
use super::steps::*;

/// Predicates of SSE. The complement of each has bit 2 set.
const EQUAL: u8 = 0;
const LESS: u8 = 1;
const LESS_OR_EQUAL: u8 = 2;
const UNORDERED: u8 = 3;
const COMPLEMENT: u8 = 4;

/// A predicate in terms of those of SSE.
struct Predicate {
    relation: u8,
    /// Whether the second operand is the left one of the relation.
    is_swapped: bool,
    /// The value for a NaN, or `None` for the one of the relation.
    unordered: Option<bool>,
    /// Whether a quiet NaN raises the invalid exception.
    is_signaling: bool,
}

fn predicate(number: u8) -> Predicate {
    let kind = number & 15;
    let (relation, is_swapped, unordered) = match kind {
        // LT, LE, NLT, NLE. The steps for the quiet ones compare zeros in place of NaNs.
        0x1 | 0x2 => (kind, false, Some(false)),
        0x5 | 0x6 => (kind, false, Some(true)),
        // EQ_U, NGE, NGT. The last two are the complements of the swapped LE and LT.
        0x8 => (EQUAL, false, Some(true)),
        0x9 => (LESS_OR_EQUAL | COMPLEMENT, true, Some(true)),
        0xA => (LESS | COMPLEMENT, true, Some(true)),
        // FALSE, which no number is, and TRUE.
        0xB => (UNORDERED, false, Some(false)),
        0xF => (UNORDERED | COMPLEMENT, false, Some(true)),
        // NEQ_O, GE, GT.
        0xC => (EQUAL | COMPLEMENT, false, Some(false)),
        0xD => (LESS_OR_EQUAL, true, Some(false)),
        0xE => (LESS, true, Some(false)),
        _ => (kind, false, None),
    };
    // Below 16, the four orders signal and their relatives do not.
    let is_order = matches!(kind & 7, 1 | 2 | 5 | 6);
    Predicate {
        relation,
        is_swapped,
        unordered,
        is_signaling: is_order == (number & 16 == 0),
    }
}

/// `VCMPPS`, `VCMPPD`, `VCMPSS`, `VCMPSD`.
pub(super) fn compare(code: &mut Sequence, insn: Insn, operands: [Value; 2], immediate: u8) -> u8 {
    let number = immediate & 0x1F;
    if number < 8 {
        let [result, ..] = code.spares();
        code.get(result, operands[0]);
        code.step(insn, result, operands[1], Some(number));
        return result;
    }
    let result = compare_by(code, insn, operands, predicate(number));
    if insn.prefix < 2 {
        return result;
    }
    // MOVSS or MOVSD: the first source gives the other elements.
    let [merged, ..] = code.spares();
    code.get(merged, operands[0]);
    code.registers(steps_move(insn.prefix), merged, result);
    merged
}

/// `MOVSS` or `MOVSD`.
fn steps_move(prefix: u8) -> Insn {
    insn(1, prefix, 0x10)
}

/// The elements of a comparison that SSE does not have, in a register other than the
/// first of the spares.
fn compare_by(code: &mut Sequence, insn: Insn, operands: [Value; 2], predicate: Predicate) -> u8 {
    let [a, b, unordered, result, _] = code.spares();
    code.get(a, operands[0]);
    code.get(b, operands[1]);
    let (mut left, mut right) = if predicate.is_swapped { (b, a) } else { (a, b) };
    code.get(unordered, Value::Register(left));
    code.step(insn, unordered, Value::Register(right), Some(UNORDERED));

    // LT, LE and their complements signal by themselves.
    let relation = predicate.relation;
    let is_order = matches!(relation & 3, LESS | LESS_OR_EQUAL);
    if is_order && !predicate.is_signaling {
        // Zeros replace the operands of the elements with a NaN.
        code.get(result, Value::Register(unordered));
        code.registers(PANDN, result, left);
        code.get(left, Value::Register(unordered));
        code.registers(PANDN, left, right);
        (left, right) = (result, left);
    }
    code.get(result, Value::Register(left));
    code.step(insn, result, Value::Register(right), Some(relation));
    if !is_order && predicate.is_signaling {
        code.step(insn, left, Value::Register(right), Some(LESS));
    }
    match predicate.unordered {
        None => result,
        Some(true) => {
            code.registers(POR, result, unordered);
            result
        }
        Some(false) => {
            code.registers(PANDN, unordered, result);
            unordered
        }
    }
}
