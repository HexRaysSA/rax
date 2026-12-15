//! Exact reasons for rejection of isolated full-width scalar words on V68.

use rax::smir::HexagonLifter;

#[test]
fn audit_final_scalar_gap_rescan() {
    let unlifted = HexagonLifter::audit_unlifted_scalar();
    let mut need_producer = 0;
    let mut unavailable = Vec::new();
    for (name, reason) in unlifted {
        match (name, reason.as_str()) {
            ("J2_jumprh", "J2_jumprh requires V73") | ("J2_callrh", "J2_callrh requires V73") => {
                unavailable.push(name);
            }
            (_, "store_new_unresolved" | "pred_store_new_unresolved")
                if name.starts_with('S') && name.contains("new") =>
            {
                need_producer += 1
            }
            (_, "compound_cmpjump_nv_unresolved")
                if name.starts_with("J4_") && name.contains("jumpnv") =>
            {
                need_producer += 1
            }
            _ => panic!("unhandled scalar opcode {name}: {reason}"),
        }
    }
    assert_eq!(unavailable, ["J2_callrh", "J2_jumprh"]);
    assert_eq!(need_producer, 122);
    eprintln!("[audit] V73-only opcodes {unavailable:?}, missing .new producers {need_producer}");
}
