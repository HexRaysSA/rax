//! Recognition and lifting of complete, full-width scalar packets on V68.
use rax::smir::HexagonLifter;

#[test]
fn audit_final_scalar_gap_rescan() {
    let unlifted = HexagonLifter::audit_unlifted_scalar();
    assert_eq!(
        unlifted,
        [
            ("J2_callrh", "J2_callrh requires V73".to_owned()),
            ("J2_jumprh", "J2_jumprh requires V73".to_owned()),
        ]
    );
    eprintln!(
        "[audit] All V68 normal scalar forms lifted with required producers. V73-only encodings {unlifted:?}"
    );
}
