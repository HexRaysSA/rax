//! Rotates, byte swaps, products, quotients and selections.

use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{Condition, OpWidth, SrcOperand};

use super::Guest::{Arm, Ebpf, RiscV};
use super::{Case, Guest, I, Ops, R, WORD_WIDTHS, check, simplify_and_compare};

pub(super) const ROTATES: &[Case] = &[
    ("rotate", |o| {
        vec![
            o.shl(3, 0, I(7)),
            o.shr(4, 0, I(o.bits() - 7)),
            o.or(5, 3, R(4)),
        ]
    }),
    ("rotate", |o| {
        vec![
            o.shl(3, 0, I(13)),
            o.shr(4, 0, I(o.bits() - 13)),
            o.xor(5, 4, R(3)),
        ]
    }),
    ("rotate", |o| {
        vec![
            o.shr(3, 0, I(1)),
            o.shl(4, 0, I(o.bits() - 1)),
            o.add(5, 4, R(3)),
        ]
    }),
];

/// Rotates by a register count, with the masks that keep a count below the
/// width.
pub(super) const VARIABLE_ROTATES: &[Case] = &[
    ("variable-rotate", |o| {
        let mask = o.bits() - 1;
        let count = o.at(OpWidth::W64);
        vec![
            count.and(3, 1, I(mask)),
            o.shl(4, 0, R(3)),
            count.neg(5, 1),
            count.and(5, 5, I(mask)),
            o.shr(6, 0, R(5)),
            o.or(7, 4, R(6)),
        ]
    }),
    ("variable-rotate", |o| {
        let mask = o.bits() - 1;
        let count = o.at(OpWidth::W64);
        vec![
            count.and(3, 1, I(mask)),
            o.shr(4, 0, R(3)),
            count.neg(5, 1),
            count.and(5, 5, I(mask)),
            o.shl(6, 0, R(5)),
            o.or(7, 4, R(6)),
        ]
    }),
];

/// A 32-bit swap from shifts and masks.
pub(super) fn swap32(o: Ops) -> Vec<OpKind> {
    let o = o.at(OpWidth::W32);
    vec![
        o.shl(3, 0, I(24)),
        o.shl(4, 0, I(8)),
        o.and(4, 4, I(0x00ff_0000)),
        o.or(3, 3, R(4)),
        o.shr(4, 0, I(8)),
        o.and(4, 4, I(0xff00)),
        o.or(3, 3, R(4)),
        o.shr(4, 0, I(24)),
        o.or(3, 3, R(4)),
    ]
}

/// A 64-bit swap that exchanges neighbouring fields of growing size.
pub(super) fn swap64_with_masks(o: Ops) -> Vec<OpKind> {
    let o = o.at(OpWidth::W64);
    let mut kinds = vec![o.mov(3, R(0))];
    for (count, mask) in [
        (8, 0x00ff_00ff_00ff_00ffu64),
        (16, 0x0000_ffff_0000_ffff),
        (32, 0x0000_0000_ffff_ffff),
    ] {
        kinds.extend([
            o.and(4, 3, I(mask as i64)),
            o.shl(4, 4, I(count)),
            o.shr(5, 3, I(count)),
            o.and(5, 5, I(mask as i64)),
            o.or(3, 4, R(5)),
        ]);
    }
    kinds
}

#[test]
fn shift_pairs_become_rotates() {
    check(ROTATES, &[Arm, RiscV, Ebpf], &WORD_WIDTHS);
    check(VARIABLE_ROTATES, &[Arm, RiscV, Ebpf], &WORD_WIDTHS);
}

#[test]
fn byte_wise_swaps_become_one_operation() {
    for guest in [Arm, RiscV, Ebpf] {
        for build in [swap32, swap64_with_masks] {
            let kinds = build(Ops {
                guest,
                width: OpWidth::W64,
            });
            let (result, rules) = simplify_and_compare(guest, &kinds);
            assert!(rules.contains(&"byte-swap"), "{guest:?} {rules:?}");
            assert!(
                matches!(result.last(), Some(OpKind::Bswap { .. })),
                "{guest:?} {result:#?}"
            );
        }
    }
}

/// A 32-bit swap of register 1 followed by another one, which restores its
/// value.
pub(super) fn swap_twice(o: Ops) -> Vec<OpKind> {
    let mut kinds = vec![o.at(OpWidth::W32).bswap(0, 1)];
    kinds.extend(swap32(o));
    kinds
}

#[test]
fn a_swap_of_a_swap_is_a_copy() {
    for guest in [Arm, RiscV, Ebpf] {
        let kinds = swap_twice(Ops {
            guest,
            width: OpWidth::W32,
        });
        let (result, rules) = simplify_and_compare(guest, &kinds);
        assert!(rules.contains(&"reassembled-bytes"), "{guest:?} {rules:?}");
        let source = guest.register(1);
        assert!(
            result.last().unwrap().source_vregs().contains(&source),
            "{guest:?} {result:#?}"
        );
    }
}

#[test]
fn an_incomplete_swap_stays() {
    for guest in [Arm, RiscV, Ebpf] {
        for missing in 0..8 {
            let mut kinds = swap32(Ops {
                guest,
                width: OpWidth::W32,
            });
            kinds.remove(missing);
            let (_, rules) = simplify_and_compare(guest, &kinds);
            assert!(!rules.contains(&"byte-swap"), "{guest:?} without {missing}");
        }
    }
}

pub(super) fn multiply(o: Ops, dst: u8, src: u8, factor: u8, signed: bool) -> OpKind {
    let (dst_lo, src1, src2) = (o.r(dst), o.r(src), SrcOperand::Reg(o.r(factor)));
    let (dst_hi, width, flags) = (None, o.width, FlagUpdate::None);
    if signed {
        OpKind::MulS {
            dst_lo,
            dst_hi,
            src1,
            src2,
            width,
            flags,
        }
    } else {
        OpKind::MulU {
            dst_lo,
            dst_hi,
            src1,
            src2,
            width,
            flags,
        }
    }
}

/// Constants around each form that a product or quotient can take.
fn factors() -> impl Iterator<Item = i64> {
    [0, 1, -1, 3, 5, 6, 7, 9, 12, 33, 255, 257, i64::MIN]
        .into_iter()
        .chain((1..63).map(|bit| 1i64 << bit))
        .chain((1..63).map(|bit| -(1i64 << bit)))
}

#[test]
fn products_with_constants_match_interpretation() {
    let mut simplified = 0usize;
    for guest in Guest::ALL {
        for width in WORD_WIDTHS {
            let o = Ops { guest, width };
            for value in factors() {
                for signed in [false, true] {
                    let kinds = [o.mov(3, I(value)), multiply(o, 4, 0, 3, signed)];
                    let (_, rules) = simplify_and_compare(guest, &kinds);
                    simplified += usize::from(!rules.is_empty());
                }
                for subtract in [false, true] {
                    let (dst, acc, src1, src2) = (o.r(4), o.r(1), o.r(0), o.r(3));
                    let kind = if subtract {
                        OpKind::MulSub {
                            dst,
                            acc,
                            src1,
                            src2,
                            width,
                        }
                    } else {
                        OpKind::MulAdd {
                            dst,
                            acc,
                            src1,
                            src2,
                            width,
                        }
                    };
                    simplify_and_compare(guest, &[o.mov(3, I(value)), kind]);
                }
            }
        }
    }
    assert!(simplified > 1000, "{simplified}");
}

fn divide(o: Ops, quot: u8, rem: Option<u8>, src: u8, divisor: u8, signed: bool) -> OpKind {
    let (quot, rem) = (o.r(quot), rem.map(|rem| o.r(rem)));
    let (src1, src2) = (o.r(src), SrcOperand::Reg(o.r(divisor)));
    let (width, flags) = (o.width, FlagUpdate::None);
    if signed {
        OpKind::DivS {
            quot,
            rem,
            src1,
            src2,
            width,
            flags,
        }
    } else {
        OpKind::DivU {
            quot,
            rem,
            src1,
            src2,
            width,
            flags,
        }
    }
}

#[test]
fn quotients_by_constants_match_interpretation() {
    let mut simplified = [0usize; 2];
    for guest in [Arm, RiscV] {
        for width in WORD_WIDTHS {
            let o = Ops { guest, width };
            for value in factors().filter(|value| *value as u64 & width.mask() != 0) {
                for signed in [false, true] {
                    // Distinct registers, an overwritten dividend, and both
                    // results at once.
                    for (quot, rem) in [(4, None), (0, None), (4, Some(5)), (4, Some(0))] {
                        let kinds = [o.mov(3, I(value)), divide(o, quot, rem, 0, 3, signed)];
                        let (_, rules) = simplify_and_compare(guest, &kinds);
                        simplified[usize::from(signed)] +=
                            usize::from(rules.contains(&"divide-constant"));
                    }
                }
            }
        }
    }
    assert!(
        simplified.iter().all(|count| *count > 200),
        "{simplified:?}"
    );
}

pub(super) const SELECTIONS: &[Case] = &[
    ("known-condition", |o| {
        vec![o.mov(3, I(1)), o.select(4, 3, 0, 1)]
    }),
    ("known-condition", |o| {
        vec![o.or(3, 2, I(0x10)), o.select(4, 3, 0, 1)]
    }),
    ("known-condition", |o| {
        vec![o.mov(3, I(0)), o.select(4, 3, 0, 1)]
    }),
    ("equal-arms", |o| vec![o.select(4, 2, 0, 0)]),
    ("constant", |o| {
        vec![o.mov(3, I(9)), o.mov(5, I(9)), o.select(4, 2, 3, 5)]
    }),
    ("boolean-select", |o| {
        vec![
            o.and(3, 2, I(1)),
            o.mov(5, I(1)),
            o.mov(6, I(0)),
            o.select(4, 3, 5, 6),
        ]
    }),
    ("boolean-select", |o| {
        vec![
            o.and(3, 2, I(1)),
            o.mov(5, I(1)),
            o.mov(6, I(0)),
            o.select(4, 3, 6, 5),
        ]
    }),
    ("select-condition", |o| {
        let wide = o.at(OpWidth::W64);
        vec![
            wide.and(3, 2, I(1)),
            wide.xor(5, 3, I(1)),
            o.select(4, 5, 0, 1),
        ]
    }),
    ("unconditional-move", |o| {
        vec![OpKind::CMove {
            dst: o.r(3),
            src: o.r(0),
            cond: Condition::Always,
            width: o.width,
        }]
    }),
    ("double-reversal", |o| vec![o.bswap(3, 0), o.bswap(4, 3)]),
    ("double-reversal", |o| vec![o.rbit(3, 0), o.rbit(4, 3)]),
    ("trailing-zeros", |o| vec![o.rbit(3, 0), o.clz(4, 3)]),
];

#[test]
fn selections_and_reversals_match_interpretation() {
    check(SELECTIONS, &[Arm, RiscV, Ebpf], &WORD_WIDTHS);
}
