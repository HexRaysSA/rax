//! Rules for shifts, extensions and masks.

use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{OpWidth, VReg};

use super::Guest::{Arm, Ebpf, RiscV};
use super::{ALL_WIDTHS, Case, Guest, I, Ops, R, WORD_WIDTHS, check, simplify_and_compare};

pub(super) const EVERY_WIDTH: &[Case] = &[
    ("identity", |o| vec![o.shl(3, 0, I(0))]),
    ("identity", |o| vec![o.shr(3, 0, I(0x40))]),
    ("identity", |o| vec![o.rol(3, 0, I(0))]),
    ("shift-chain", |o| {
        vec![o.shl(3, 0, I(3)), o.shl(4, 3, I(2))]
    }),
    ("constant", |o| {
        vec![o.shl(3, 0, I(5)), o.shl(4, 3, I(o.bits() - 5))]
    }),
    ("rotate-chain", |o| {
        vec![o.rol(3, 0, I(3)), o.ror(4, 3, I(5))]
    }),
    ("rotate-chain", |o| {
        vec![o.ror(3, 0, I(3)), o.ror(4, 3, I(5))]
    }),
    ("rotate-chain", |o| {
        vec![o.ror(3, 0, I(3)), o.rol(4, 3, I(3))]
    }),
];

pub(super) const WORDS: &[Case] = &[
    ("field-of-field", |o| {
        vec![o.shr(3, 0, I(3)), o.shr(4, 3, I(9))]
    }),
    ("field-of-field", |o| {
        vec![o.sar(3, 0, I(3)), o.sar(4, 3, I(9))]
    }),
    ("field-of-field", |o| {
        vec![o.sar(3, 0, I(20)), o.sar(4, 3, I(30))]
    }),
    ("field-of-field", |o| {
        vec![o.shr(3, 0, I(3)), o.sar(4, 3, I(9))]
    }),
    ("field-of-field", |o| {
        vec![o.sar(3, 0, I(7)), o.shr(4, 3, I(o.bits() - 1))]
    }),
    ("clear-low-bits", |o| {
        vec![o.shr(3, 0, I(4)), o.shl(4, 3, I(4))]
    }),
    ("clear-low-bits", |o| {
        vec![o.sar(3, 0, I(12)), o.shl(4, 3, I(12))]
    }),
    // Zero- and sign-extension written as a pair of shifts.
    ("shift-pair", |o| {
        vec![o.shl(3, 0, I(o.bits() - 8)), o.shr(4, 3, I(o.bits() - 8))]
    }),
    ("shift-pair", |o| {
        vec![o.shl(3, 0, I(o.bits() - 8)), o.sar(4, 3, I(o.bits() - 8))]
    }),
    ("shift-pair", |o| {
        vec![o.shl(3, 0, I(o.bits() - 16)), o.sar(4, 3, I(o.bits() - 16))]
    }),
    ("shift-pair", |o| {
        vec![o.shl(3, 0, I(11)), o.shr(4, 3, I(11))]
    }),
    ("redundant-extension", |o| {
        vec![
            o.zero_extend(3, 0, OpWidth::W8),
            o.zero_extend(4, 3, OpWidth::W16),
        ]
    }),
    // At 32 bits, the upper half of the first result is zero, not a copy of the
    // sign.
    ("field-of-field", |o| {
        let o = o.at(OpWidth::W32);
        vec![
            o.sign_extend(3, 0, OpWidth::W8),
            o.sign_extend(4, 3, OpWidth::W16),
        ]
    }),
    ("redundant-extension", |o| {
        let o = o.at(OpWidth::W64);
        vec![
            o.sign_extend(3, 0, OpWidth::W8),
            o.sign_extend(4, 3, OpWidth::W16),
        ]
    }),
    ("redundant-extension", |o| {
        vec![
            o.zero_extend(3, 0, OpWidth::W8),
            o.sign_extend(4, 3, OpWidth::W16),
        ]
    }),
    ("redundant-extension", |o| {
        vec![o.and(3, 0, I(0x7f)), o.sign_extend(4, 3, OpWidth::W8)]
    }),
    ("field-of-field", |o| {
        vec![
            o.sign_extend(3, 0, OpWidth::W16),
            o.zero_extend(4, 3, OpWidth::W8),
        ]
    }),
    ("field-of-field", |o| {
        vec![
            o.zero_extend(3, 0, OpWidth::W16),
            o.sign_extend(4, 3, OpWidth::W8),
        ]
    }),
    ("field-of-field", |o| {
        vec![o.sign_extend(3, 0, OpWidth::W16), o.and(4, 3, I(0xff))]
    }),
    ("narrow-operand", |o| {
        vec![o.zero_extend(3, 0, OpWidth::W16), o.and(4, 3, I(0xf0))]
    }),
    ("constant", |o| {
        vec![o.zero_extend(3, 0, OpWidth::W8), o.shr(4, 3, I(9))]
    }),
];

/// Bit fields away from bit zero, for which only Arm has an operation.
pub(super) const ARM_FIELDS: &[Case] = &[
    ("field-of-field", |o| {
        vec![o.shr(3, 0, I(5)), o.and(4, 3, I(0x3f))]
    }),
    ("field-of-field", |o| {
        vec![o.sar(3, 0, I(5)), o.and(4, 3, I(0xff))]
    }),
    ("field-of-field", |o| {
        vec![o.shr(3, 0, I(7)), o.sign_extend(4, 3, OpWidth::W16)]
    }),
    ("shift-pair", |o| vec![o.shl(3, 0, I(4)), o.shr(4, 3, I(9))]),
    ("shift-pair", |o| vec![o.shl(3, 0, I(4)), o.sar(4, 3, I(9))]),
    ("insert-field", |o| {
        vec![
            o.and(3, 0, I(!0xff0)),
            o.and(4, 1, I(0xff)),
            o.shl(5, 4, I(4)),
            o.or(6, 3, R(5)),
        ]
    }),
    ("insert-field", |o| {
        vec![
            o.and(3, 0, I(!0xff)),
            o.and(4, 1, I(0xff)),
            o.add(6, 4, R(3)),
        ]
    }),
];

fn bitfield(o: Ops, dst: u8, src: u8, lsb: u8, width_bits: u8, sign_extend: bool) -> OpKind {
    OpKind::Bfx {
        dst: o.r(dst),
        src: o.r(src),
        lsb,
        width_bits,
        sign_extend,
        op_width: o.width,
    }
}

pub(super) const ARM_BITFIELDS: &[Case] = &[
    ("field-to-shift", |o| {
        vec![bitfield(o, 3, 0, 5, o.bits() as u8 - 5, false)]
    }),
    ("field-to-shift", |o| {
        vec![bitfield(o, 3, 0, 5, o.bits() as u8 - 5, true)]
    }),
    ("field-of-field", |o| {
        vec![
            bitfield(o, 3, 0, 4, 20, true),
            bitfield(o, 4, 3, 3, 10, false),
        ]
    }),
    ("field-of-field", |o| {
        vec![
            bitfield(o, 3, 0, 4, 10, false),
            bitfield(o, 4, 3, 3, 12, true),
        ]
    }),
    ("field-of-field", |o| {
        vec![
            bitfield(o, 3, 0, 4, 10, true),
            bitfield(o, 4, 3, 15, 8, true),
        ]
    }),
    ("field-of-field", |o| {
        vec![
            bitfield(o, 3, 0, 4, 10, true),
            bitfield(o, 4, 3, 8, 12, true),
        ]
    }),
];

#[test]
fn shift_identities_hold_at_every_width() {
    check(EVERY_WIDTH, &[Arm, RiscV, Ebpf], &ALL_WIDTHS);
}

#[test]
fn extensions_and_masks_compose() {
    check(WORDS, &[Arm, RiscV, Ebpf], &WORD_WIDTHS);
}

#[test]
fn arm_bit_fields_compose() {
    check(ARM_FIELDS, &[Arm], &WORD_WIDTHS);
    check(ARM_BITFIELDS, &[Arm], &WORD_WIDTHS);
}

/// Every pair of a shift and a following shift or extension, for every count.
#[test]
fn shift_pairs_match_interpretation_for_every_count() {
    let mut rewritten = 0usize;
    for guest in [Guest::Arm, Guest::RiscV] {
        for (first_width, second_width) in [
            (OpWidth::W32, OpWidth::W32),
            (OpWidth::W64, OpWidth::W64),
            (OpWidth::W64, OpWidth::W32),
            (OpWidth::W32, OpWidth::W64),
        ] {
            let first = Ops {
                guest,
                width: first_width,
            };
            let second = first.at(second_width);
            for left in (0..first.bits()).step_by(3) {
                for right in (0..second.bits()).step_by(3) {
                    for kinds in [
                        [first.shl(3, 0, I(left)), second.shr(4, 3, I(right))],
                        [first.shl(3, 0, I(left)), second.sar(4, 3, I(right))],
                        [first.shr(3, 0, I(left)), second.shl(4, 3, I(right))],
                        [first.shr(3, 0, I(left)), second.sar(4, 3, I(right))],
                        [first.sar(3, 0, I(left)), second.shr(4, 3, I(right))],
                        [first.sar(3, 0, I(left)), second.sar(4, 3, I(right))],
                    ] {
                        let (_, rules) = simplify_and_compare(guest, &kinds);
                        rewritten += usize::from(!rules.is_empty());
                    }
                }
            }
        }
    }
    assert!(rewritten > 5000, "{rewritten}");
}

#[test]
fn word_operations_read_the_source_of_an_extension() {
    let cases: &[Case] = &[
        ("narrow-operand", |o| {
            vec![
                o.at(OpWidth::W64).sign_extend(3, 0, OpWidth::W32),
                o.add(4, 3, R(1)),
            ]
        }),
        ("narrow-operand", |o| {
            vec![o.mov(3, R(0)), o.and(4, 3, R(1))]
        }),
        ("narrow-operand", |o| {
            vec![
                o.at(OpWidth::W64).and(3, 0, I(0xffff_ffff)),
                o.sub(4, 1, R(3)),
            ]
        }),
    ];
    check(cases, &[Arm, RiscV, Ebpf], &[OpWidth::W32]);
}

/// `kind` with its result in a virtual register, and that register.
fn into_temporary(mut kind: OpKind) -> (OpKind, VReg) {
    let temporary = VReg::virt(100);
    let (OpKind::Add { dst, .. }
    | OpKind::Sub { dst, .. }
    | OpKind::Xor { dst, .. }
    | OpKind::Neg { dst, .. }
    | OpKind::Shl { dst, .. }) = &mut kind
    else {
        unreachable!("no case for {kind:?}");
    };
    *dst = temporary;
    (kind, temporary)
}

/// A 32-bit operation and its sign extension are one 64-bit operation while the
/// operands are too small for an overflow.
#[test]
fn a_sign_extended_word_operation_becomes_a_wide_one() {
    type Operation = fn(Ops) -> OpKind;
    // Each operation with the largest operand size that rules out an overflow.
    let operations: &[(Operation, u32)] = &[
        (|o| o.add(5, 3, R(4)), 30),
        (|o| o.sub(5, 3, R(4)), 30),
        (|o| o.add(5, 3, I(-48)), 30),
        (|o| o.sub(5, 3, I(0xffff_ffff)), 30),
        (|o| o.neg(5, 3), 30),
        (|o| o.shl(5, 3, I(3)), 28),
        (|o| o.xor(5, 3, R(4)), 31),
    ];
    // Arm operations on temporaries have rules of their own.
    for guest in [RiscV, Ebpf] {
        let word = Ops {
            guest,
            width: OpWidth::W32,
        };
        let wide = word.at(OpWidth::W64);
        for (operation, limit) in operations {
            for bits in 24..=33 {
                let mask = (1 << bits) - 1;
                let (narrow, src) = into_temporary(operation(word));
                let kinds = [
                    wide.and(3, 0, I(mask)),
                    wide.and(4, 1, I(mask)),
                    narrow,
                    OpKind::SignExtend {
                        dst: wide.r(6),
                        src,
                        from_width: OpWidth::W32,
                        to_width: OpWidth::W64,
                    },
                ];
                let (ops, rules) = simplify_and_compare(guest, &kinds);
                let is_widened = rules.contains(&"widened-operation");
                assert_eq!(is_widened, bits <= *limit, "{bits} bits: {ops:?}");
            }
        }
    }
}

/// The extension reads the result when an operand has changed since, or when
/// the result is an architectural register that has to be computed anyway.
#[test]
fn an_extension_of_a_small_result_may_become_a_copy() {
    let word = Ops {
        guest: RiscV,
        width: OpWidth::W32,
    };
    let wide = word.at(OpWidth::W64);
    for changed in [3, 4] {
        let kinds = [
            wide.and(3, 0, I(0xff)),
            word.add(5, 3, I(1)),
            wide.mov(changed, R(1)),
            wide.sign_extend(6, 5, OpWidth::W32),
        ];
        let (_, rules) = simplify_and_compare(RiscV, &kinds);
        assert_eq!(rules, ["redundant-extension"]);
    }
    let (narrow, src) = into_temporary(word.sub(5, 3, I(1)));
    let kinds = [
        wide.and(3, 0, I(0xff)),
        narrow,
        wide.mov(3, R(1)),
        OpKind::SignExtend {
            dst: wide.r(6),
            src,
            from_width: OpWidth::W32,
            to_width: OpWidth::W64,
        },
    ];
    let (_, rules) = simplify_and_compare(RiscV, &kinds);
    assert!(rules.is_empty(), "{rules:?}");
}
