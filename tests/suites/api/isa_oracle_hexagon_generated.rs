//! LLVM 22 V69 examples for the generic opcode handlers. Flow must be
//! available to decode-only callers even when the lift is disabled.
use super::*;
use rax::config::{Endianness, HexagonIsa};

fn analyze(words: &[u32], isa: HexagonIsa, mut check: impl FnMut(&serde_json::Value)) {
    for hexagon_endian in [Endianness::Little, Endianness::Big] {
        let bytes: Vec<_> = words
            .iter()
            .flat_map(|w| match hexagon_endian {
                Endianness::Little => w.to_le_bytes(),
                Endianness::Big => w.to_be_bytes(),
            })
            .collect();
        for include_smir in [false, true] {
            let opts = OracleOptions {
                pc: 0xffff_fffc,
                hexagon_isa: isa,
                hexagon_endian,
                include_smir,
                ..Default::default()
            };
            let result = decode_to_json(&bytes, &opts).unwrap();
            assert_eq!(result["smir"]["available"], include_smir);
            check(&result);
        }
    }
}

#[test]
fn scalar_predicate_floating_and_hvx_encodings_supply_names_and_sequential_pc() {
    for (word, name) in [
        (0x8c83_c084, "A2_abs"),
        (0x6b00_c000, "C2_and"),
        (0xeb01_c200, "F2_sfadd"),
        (0x1fa2_c1c0, "V6_vaddb"),
        (0x1d01_c200, "V6_vasrvwuhsat"),
    ] {
        analyze(&[word], HexagonIsa::V69, |value| {
            let op = &value["decoded_ops"][0];
            assert_eq!(op["opcode"], name);
            assert_eq!(op["op"], name);
            assert_eq!(op["control_flow"]["kind"], "fallthrough");
            assert_eq!(op["control_flow"]["next_pc"], "0x0");
            assert_eq!(value["control_flow"]["kind"], "fallthrough");
            assert_eq!(value["packet_flags"]["warnings"], serde_json::json!([]));
            if value["smir"]["available"] == true {
                assert_eq!(value["smir"]["control_flow"]["kind"], "fallthrough");
                assert_eq!(value["smir"]["bytes_consumed"], 4);
            }
        });
    }
}

#[test]
fn generated_operations_do_not_add_spurious_packet_edges() {
    for (word, kind) in [
        (0xd5c2_c402, "fallthrough"),
        (0x5800_c008, "branch"),
        (0x5c00_d008, "cond_branch"),
    ] {
        analyze(&[0x8c83_4084, word], HexagonIsa::V69, |v| {
            assert_eq!(v["packet_flags"]["warnings"], serde_json::json!([]));
            assert_eq!(v["decoded_ops"][0]["control_flow"]["next_pc"], "0x4");
            assert_eq!(v["control_flow"]["kind"], kind);
            if kind != "fallthrough" {
                assert_eq!(v["control_flow"]["target"], "0xc");
            }
        });
    }
}

#[test]
fn unavailable_or_reserved_words_never_inherit_an_opcode_or_sequential_flow() {
    for (word, isa) in [
        (0x1d01_c200, HexagonIsa::V68), // V69 shift
        (0xeb01_c200, HexagonIsa::V4),  // V5 floating add
        (0x6800_c01f, HexagonIsa::V69), // reserved control pair
        (0x52df_c000, HexagonIsa::V69), // V73 jump
        (0xffff_ffff, HexagonIsa::V69), // unallocated
    ] {
        analyze(&[word], isa, |v| {
            let op = &v["decoded_ops"][0];
            assert!(op["opcode"].is_null(), "{word:#010x} {op}");
            assert!(op["op"].as_str().unwrap().starts_with("Unknown("));
            assert_eq!(op["control_flow"]["kind"], "unknown");
            assert_eq!(v["control_flow"]["kind"], "unknown");
            assert!(v["smir"].get("ops").is_none());
        });
    }
}
