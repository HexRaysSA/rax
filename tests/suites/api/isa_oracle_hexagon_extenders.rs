use super::*;
use rax::config::Endianness;

#[test]
fn invalid_prefixes_reject_the_packet_without_partial_ir() {
    for endian in [Endianness::Little, Endianness::Big] {
        for (words, warning) in [
            (&[0x0000_c000][..], "terminal_constant_extender"),
            (&[0x0000_4001, 0x7f00_c000], "unexpected_constant_extender"),
            (
                &[0x0000_4001, 0x0000_4002, 0x7800_c024],
                "unexpected_constant_extender",
            ),
            (&[0x9f01_e782], "missing_constant_extender"),
        ] {
            let value = packet_endian(words, endian);
            assert_eq!(
                value["packet_flags"]["warnings"][0], warning,
                "{words:08x?}"
            );
            assert_rejected(&value, "extender");
        }
    }
}

#[test]
fn only_the_operand_that_consumes_the_prefix_reports_extension() {
    for endian in [Endianness::Little, Endianness::Big] {
        let value = packet_endian(&[0x0dea_76fb, 0x7c97_e1a0], endian);
        assert_eq!(value["smir"]["bytes_consumed"], 8);
        assert_eq!(value["decoded_ops"][0]["used_ext"], false);
        assert_eq!(value["decoded_ops"][1]["opcode"], "A4_combineii");
        assert_eq!(value["decoded_ops"][1]["used_ext"], true);
        for (prefix, canonical, overlapping) in [
            // Linked Linux v6.12 parse_early_param retains high base bits.
            (0x0c00_4083, 0x3c5d_c0ac, 0x3c5d_e0ec),
            (0x0123_5158, 0x2001_2812, 0x2401_2812),
        ] {
            let clean = packet_endian(&[prefix, canonical], endian);
            let linked = packet_endian(&[prefix, overlapping], endian);
            assert_eq!(clean["packet_flags"]["warnings"], serde_json::json!([]));
            assert_eq!(
                linked["packet_flags"]["warnings"],
                serde_json::json!(["overlapping_constant_extender_bits"])
            );
            assert_eq!(linked["smir"]["bytes_consumed"], 8);
            assert_eq!(linked["smir"]["ops"], clean["smir"]["ops"]);
            assert_eq!(linked["decoded_ops"][1]["used_ext"], true);
            if canonical == 0x2001_2812 {
                assert_eq!(linked["decoded_ops"][1]["duplex_slot"], 1);
                assert_eq!(linked["decoded_ops"][2]["used_ext"], false);
            }
        }
    }
}
