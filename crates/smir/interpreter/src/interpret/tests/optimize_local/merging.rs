//! Two-address sequences: an operation that overwrites its own source merges
//! into the next one, unless something else observes the value between them.

use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{Address, MemWidth, OpWidth};
use rax_smir::optimize::simplify_scalars_with;

use super::{Guest, I, Ops, R, WORD_WIDTHS, function, simplify_and_compare};

fn merges(guest: Guest, kinds: &[OpKind], remaining: usize) {
    let (result, rules) = simplify_and_compare(guest, kinds);
    assert!(
        rules.contains(&"merge-definition"),
        "{guest:?} {rules:?}\n{kinds:#?}"
    );
    assert_eq!(result.len(), remaining, "{guest:?}\n{result:#?}");
}

#[test]
fn in_place_chains_merge_into_one_operation() {
    for guest in Guest::ALL {
        for width in WORD_WIDTHS {
            let o = Ops { guest, width };
            merges(guest, &[o.add(0, 0, I(5)), o.add(0, 0, I(7))], 1);
            merges(guest, &[o.shl(0, 0, I(3)), o.shl(0, 0, I(4))], 1);
            // A 32-bit pair still clears the upper half of the register.
            let copies = usize::from(width == OpWidth::W32);
            merges(guest, &[o.not(0, 0), o.not(0, 0)], copies);
            merges(
                guest,
                &[o.xor(0, 0, R(1)), o.add(2, 2, I(1)), o.xor(0, 0, R(1))],
                1 + copies,
            );
        }
        // The sign extension of a word.
        let o = Ops {
            guest,
            width: OpWidth::W64,
        };
        merges(guest, &[o.shl(0, 0, I(32)), o.sar(0, 0, I(32))], 1);
        merges(guest, &[o.shl(0, 0, I(32)), o.shr(0, 0, I(32))], 1);
    }
}

#[test]
fn a_chain_of_three_merges() {
    for guest in [Guest::Arm, Guest::RiscV, Guest::Ebpf] {
        let o = Ops {
            guest,
            width: OpWidth::W64,
        };
        merges(
            guest,
            &[o.shl(0, 0, I(48)), o.sar(0, 0, I(48)), o.and(0, 0, I(0xff))],
            1,
        );
    }
}

#[test]
fn an_observed_value_stays() {
    for guest in Guest::ALL {
        let o = Ops {
            guest,
            width: OpWidth::W64,
        };
        let sequences: [Vec<OpKind>; 3] = [
            // Another operation reads the intermediate value.
            vec![o.add(0, 0, I(5)), o.mov(3, R(0)), o.add(0, 0, I(7))],
            // The later operation keeps the intermediate value.
            vec![o.add(0, 0, I(5)), o.shl(3, 0, I(2))],
            // The other operand changed between the two.
            vec![o.xor(0, 0, R(1)), o.add(1, 1, I(1)), o.xor(0, 0, R(1))],
        ];
        for kinds in sequences {
            let (result, rules) = simplify_and_compare(guest, &kinds);
            assert!(
                !rules.contains(&"merge-definition"),
                "{guest:?} {rules:?}\n{result:#?}"
            );
        }
    }
}

/// A fault of the store has to show the register before the second addition.
#[test]
fn a_precise_memory_exit_keeps_the_intermediate_value() {
    for guest in Guest::ALL {
        for precise in [false, true] {
            let o = Ops {
                guest,
                width: OpWidth::W64,
            };
            let mut function = function(&[
                o.add(0, 0, I(5)),
                OpKind::Store {
                    src: o.r(1),
                    addr: Address::Direct(o.r(2)),
                    width: MemWidth::B8,
                },
                o.add(0, 0, I(7)),
            ]);
            function.attrs.precise_memory_exits = precise;
            let mut merged = false;
            simplify_scalars_with(&mut function, &mut |rule| {
                merged |= rule == "merge-definition";
            });
            assert_eq!(merged, !precise, "{guest:?}");
        }
    }
}
