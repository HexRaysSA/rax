//! Rules for sums and logical operations.

use super::Guest::{Arm, Ebpf, RiscV};
use super::{ALL_WIDTHS, Case, I, R, WORD_WIDTHS, check};

/// Sequences that every guest with three-address operations rewrites at every
/// width.
pub(super) const EVERY_WIDTH: &[Case] = &[
    ("constant", |o| vec![o.mov(3, I(0x55)), o.add(4, 3, I(2))]),
    ("constant", |o| vec![o.and(3, 0, I(0)), o.or(4, 3, I(4))]),
    ("identity", |o| vec![o.add(3, 0, I(0))]),
    ("identity", |o| vec![o.sub(3, 0, I(0))]),
    ("identity", |o| vec![o.or(3, 0, I(0))]),
    ("identity", |o| vec![o.xor(3, 0, I(0))]),
    ("redundant-mask", |o| vec![o.and(3, 0, I(-1))]),
    ("redundant-mask", |o| {
        vec![o.and(3, 0, I(0x3f)), o.and(4, 3, I(0x7f))]
    }),
    ("constant", |o| vec![o.or(3, 0, I(-1))]),
    ("constant", |o| vec![o.and(3, 0, I(0))]),
    ("same-operands", |o| vec![o.and(3, 0, R(0))]),
    ("same-operands", |o| vec![o.or(3, 0, R(0))]),
    ("same-operands", |o| vec![o.xor(3, 0, R(0))]),
    ("same-operands", |o| vec![o.sub(3, 0, R(0))]),
    ("same-operands", |o| vec![o.and_not(3, 0, R(0))]),
    ("zero-minus", |o| vec![o.mov(3, I(0)), o.sub(4, 3, R(0))]),
    ("ones-minus", |o| vec![o.mov(3, I(-1)), o.sub(4, 3, R(0))]),
    ("ones-and-not", |o| {
        vec![o.mov(3, I(-1)), o.and_not(4, 3, R(0))]
    }),
    ("constant", |o| vec![o.mov(3, I(0)), o.and_not(4, 3, R(0))]),
    ("add-chain", |o| {
        vec![o.add(3, 0, I(100)), o.add(4, 3, I(23))]
    }),
    ("add-chain", |o| vec![o.add(3, 0, I(5)), o.sub(4, 3, I(9))]),
    ("add-chain", |o| vec![o.sub(3, 0, I(5)), o.add(4, 3, I(5))]),
    ("add-chain", |o| {
        vec![o.sub(3, 0, I(0x7f)), o.sub(4, 3, I(0x7f))]
    }),
    ("add-of-sub", |o| vec![o.sub(3, 0, R(1)), o.add(4, 3, R(1))]),
    ("add-of-sub", |o| vec![o.sub(3, 0, R(1)), o.add(4, 1, R(3))]),
    ("add-of-neg", |o| vec![o.neg(3, 0), o.add(4, 3, R(1))]),
    ("add-of-neg", |o| vec![o.neg(3, 0), o.add(4, 1, R(3))]),
    ("sub-of-add", |o| vec![o.add(3, 0, R(1)), o.sub(4, 3, R(1))]),
    ("sub-of-add", |o| vec![o.add(3, 0, R(1)), o.sub(4, 3, R(0))]),
    ("sub-of-sub", |o| vec![o.sub(3, 0, R(1)), o.sub(4, 0, R(3))]),
    ("sub-of-sum", |o| vec![o.add(3, 0, R(1)), o.sub(4, 0, R(3))]),
    ("sub-of-neg", |o| vec![o.neg(3, 0), o.sub(4, 1, R(3))]),
    ("double-neg", |o| vec![o.neg(3, 0), o.neg(4, 3)]),
    ("double-not", |o| vec![o.not(3, 0), o.not(4, 3)]),
    ("double-not", |o| vec![o.not(3, 0), o.xor(4, 3, I(-1))]),
    ("neg-of-not", |o| vec![o.not(3, 0), o.neg(4, 3)]),
    ("not-of-neg", |o| vec![o.neg(3, 0), o.not(4, 3)]),
    ("not-plus-one", |o| vec![o.not(3, 0), o.add(4, 3, I(1))]),
    ("neg-minus-one", |o| vec![o.neg(3, 0), o.sub(4, 3, I(1))]),
    ("not-of-decrement", |o| vec![o.sub(3, 0, I(1)), o.not(4, 3)]),
    ("neg-of-sub", |o| vec![o.sub(3, 0, R(1)), o.neg(4, 3)]),
    ("neg-of-sign", |o| {
        vec![o.shr(3, 0, I(o.bits() - 1)), o.neg(4, 3)]
    }),
    ("neg-of-sign", |o| {
        vec![o.sar(3, 0, I(o.bits() - 1)), o.neg(4, 3)]
    }),
    ("and-of-not", |o| vec![o.not(3, 0), o.and(4, 1, R(3))]),
    ("and-of-not", |o| vec![o.not(3, 0), o.and(4, 3, R(1))]),
    ("and-not-of-not", |o| {
        vec![o.not(3, 0), o.and_not(4, 1, R(3))]
    }),
    ("complement", |o| vec![o.not(3, 0), o.and(4, 0, R(3))]),
    ("complement", |o| vec![o.not(3, 0), o.or(4, 3, R(0))]),
    ("complement", |o| vec![o.not(3, 0), o.xor(4, 3, R(0))]),
    ("xor-twice", |o| vec![o.xor(3, 0, R(1)), o.xor(4, 3, R(1))]),
    ("xor-twice", |o| vec![o.xor(3, 0, R(1)), o.xor(4, 0, R(3))]),
    ("absorption", |o| vec![o.or(3, 0, R(1)), o.and(4, 3, R(1))]),
    ("absorption", |o| vec![o.and(3, 0, R(1)), o.or(4, 0, R(3))]),
    ("absorption", |o| vec![o.and(3, 0, R(1)), o.and(4, 3, R(0))]),
    ("absorption", |o| vec![o.or(3, 0, R(1)), o.or(4, 3, R(0))]),
    ("de-morgan", |o| {
        vec![o.not(3, 0), o.not(4, 1), o.or(5, 3, R(4)), o.not(6, 5)]
    }),
    ("de-morgan", |o| {
        vec![o.not(3, 0), o.not(4, 1), o.and(5, 3, R(4)), o.not(6, 5)]
    }),
    ("de-morgan", |o| {
        vec![o.not(3, 0), o.and_not(5, 3, R(1)), o.not(6, 5)]
    }),
    ("complementary-masks", |o| {
        vec![o.and(3, 0, R(1)), o.and_not(4, 0, R(1)), o.or(5, 3, R(4))]
    }),
    ("complementary-masks", |o| {
        vec![o.and(3, 0, R(1)), o.and_not(4, 0, R(1)), o.add(5, 4, R(3))]
    }),
    ("complementary-masks", |o| {
        vec![
            o.and(3, 0, I(0x3c)),
            o.and(4, 0, I(!0x3c)),
            o.xor(5, 3, R(4)),
        ]
    }),
];

/// Sequences whose result has an immediate operand. Only 32- and 64-bit
/// operations have bitmask immediates.
pub(super) const WORDS: &[Case] = &[
    ("and-chain", |o| {
        vec![o.and(3, 0, I(0xff0)), o.and(4, 3, I(0x3f0))]
    }),
    ("and-chain", |o| {
        vec![o.or(3, 0, I(0xff00)), o.and(4, 3, I(0xff))]
    }),
    ("and-chain", |o| {
        vec![o.xor(3, 0, I(0xff00)), o.and(4, 3, I(0x3c))]
    }),
    ("or-chain", |o| {
        vec![o.or(3, 0, I(0xf0)), o.or(4, 3, I(0xf00))]
    }),
    ("xor-chain", |o| {
        vec![o.xor(3, 0, I(0xff)), o.xor(4, 3, I(0xf0))]
    }),
    ("not-of-xor", |o| vec![o.xor(3, 0, I(0xff)), o.not(4, 3)]),
    ("immediate-operand", |o| {
        vec![o.mov(3, I(0x40)), o.add(4, 0, R(3))]
    }),
    ("immediate-operand", |o| {
        vec![o.mov(3, I(0x40)), o.sub(4, 0, R(3))]
    }),
    ("immediate-operand", |o| {
        vec![o.mov(3, I(0xff00)), o.and(4, 3, R(0))]
    }),
    ("immediate-operand", |o| {
        vec![o.mov(3, I(0xff00)), o.and_not(4, 0, R(3))]
    }),
    ("immediate-operand", |o| {
        vec![o.mov(3, I(4)), o.shl(4, 0, R(3))]
    }),
];

#[test]
fn identities_hold_at_every_width() {
    check(EVERY_WIDTH, &[Arm, RiscV, Ebpf], &ALL_WIDTHS);
}

#[test]
fn immediate_chains_hold_at_word_widths() {
    check(WORDS, &[Arm, RiscV, Ebpf], &WORD_WIDTHS);
}
