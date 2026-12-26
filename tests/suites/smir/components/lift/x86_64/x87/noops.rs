//! Strict-lifting coverage for obsolete x87 no-operation encodings.

use super::*;

#[test]
fn obsolete_x87_control_encodings_lift_as_exact_no_operations() {
    for (bytes, name) in [
        (&[0xDB, 0xE0][..], "FENI8087_NOP"),
        (&[0xDB, 0xE1][..], "FDISI8087_NOP"),
        (&[0xDB, 0xE4][..], "FSETPM287_NOP"),
    ] {
        let result = lift_single(bytes).unwrap_or_else(|error| {
            panic!("{name} must lift without an interpreter frontier: {error}")
        });
        assert_eq!(result.bytes_consumed, 2, "{name}");
        assert!(result.ops.is_empty(), "{name}");
        assert!(matches!(result.control_flow, ControlFlow::Fallthrough));
        assert!(result.branch_targets.is_empty(), "{name}");
    }
}

#[test]
fn instructions_without_effect_lift_to_their_checks_on_request() {
    let no_operation = |waits| X86X87ControlKind::NoOperation { waits };
    let forms = [
        (&[0x9B][..], X86X87ControlKind::Wait),
        (&[0xD9, 0xD0], no_operation(true)),
        (&[0xDB, 0xE0], no_operation(false)),
        (&[0xDB, 0xE1], no_operation(false)),
        (&[0xDB, 0xE4], no_operation(false)),
    ];
    for (instruction, expected) in forms {
        for (prefix, requires_apx) in [(&[][..], false), (&[0x66], false), (&[0xD5, 0x00], true)] {
            let bytes = [prefix, instruction].concat();
            for checks in [false, true] {
                let mut lifter = X86_64Lifter::strict();
                lifter.set_x87_availability_checks(checks);
                let mut context = LiftContext::new(SourceArch::X86_64);
                let result = lifter
                    .lift_insn(0x1000, &bytes, &mut context)
                    .unwrap_or_else(|error| panic!("{bytes:02x?}: {error}"));
                assert_eq!(result.bytes_consumed, bytes.len(), "{bytes:02x?}");
                assert!(
                    matches!(result.control_flow, ControlFlow::Fallthrough),
                    "{bytes:02x?}"
                );

                let mut wanted = Vec::new();
                if requires_apx {
                    wanted.push(OpKind::X86RequireApx);
                }
                if checks {
                    wanted.push(OpKind::X86X87Control {
                        kind: expected,
                        addr: None,
                    });
                }
                let kinds: Vec<_> = result.ops.iter().map(|op| &op.kind).collect();
                assert_eq!(
                    format!("{kinds:?}"),
                    format!("{wanted:?}"),
                    "{bytes:02x?} checks {checks}"
                );
            }
        }
    }
}

#[test]
fn obsolete_x87_no_operations_do_not_hide_invalid_neighbors() {
    for bytes in [
        &[0xF0, 0xDB, 0xE0][..],
        &[0xF0, 0xDB, 0xE1][..],
        &[0xF0, 0xDB, 0xE4][..],
    ] {
        let result =
            lift_single(bytes).expect("LOCK-prefixed x87 no-operation must strictly lift to #UD");
        assert_invalid_opcode_trap(&result, bytes.len());
    }

    let reserved =
        lift_single(&[0xDB, 0xE5]).expect("reserved neighbor DB E5 must strictly lift to #UD");
    assert_invalid_opcode_trap(&reserved, 2);
}

#[test]
fn obsolete_x87_no_operations_do_not_split_a_strict_lifted_block() {
    let ops = lift_one(&[
        0xDB, 0xE0, // FENI8087_NOP
        0xDB, 0xE1, // FDISI8087_NOP
        0xDB, 0xE4, // FSETPM287_NOP
        0x90, // NOP
    ])
    .expect("obsolete x87 no-operations must not force interpreter fallback");
    assert!(ops.is_empty());
}
