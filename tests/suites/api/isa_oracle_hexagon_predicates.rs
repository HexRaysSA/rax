use super::*;
use rax::config::Endianness;

#[test]
fn predicate_dependencies_report_the_reason_without_partial_ir() {
    for endian in [Endianness::Little, Endianness::Big] {
        for (words, warning, diagnostic) in [
            (
                &[0xfb05_e30a][..],
                "unresolved_new_predicate",
                "missing Hexagon .new predicate",
            ),
            (
                &[0x3a44_3a55],
                "unresolved_new_predicate",
                "missing Hexagon .new predicate",
            ),
            (
                &[0xfb05_630a, 0xd202_e760],
                "late_new_predicate",
                "ineligible Hexagon .new",
            ),
            (
                &[0xd202_6760, 0xfb05_e30a],
                "late_new_predicate",
                "ineligible Hexagon .new",
            ),
            (
                &[0x6324_4004, 0xfb05_e30a],
                "packed_new_predicate",
                "packed predicate",
            ),
            (
                &[0x8545_4000, 0xf201_c700],
                "conflicting_predicate_writes",
                "conflicting Hexagon predicate",
            ),
            (
                &[0xf201_8203, 0xf243_c403],
                "endloop_p3_auto_and",
                "auto-AND on P3",
            ),
        ] {
            let value = packet_endian(words, endian);
            assert_eq!(
                value["packet_flags"]["warnings"][0], warning,
                "{words:08x?} {value}"
            );
            assert_rejected(&value, diagnostic);
        }
        let incomplete = packet_endian(&[0xfb05_630a], endian);
        assert_eq!(incomplete["packet_flags"]["complete"], false);
        assert!(
            !incomplete["packet_flags"]["warnings"]
                .to_string()
                .contains("unresolved_new_predicate")
        );
        let valid = packet_endian(&[0xfb05_630a, 0xf201_c200], endian);
        assert_eq!(valid["packet_flags"]["warnings"], serde_json::json!([]));
        assert_eq!(valid["smir"]["bytes_consumed"], 8);
    }
}
