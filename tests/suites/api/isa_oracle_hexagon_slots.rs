use super::*;
use rax::config::{Endianness, HexagonIsa::*};

#[test]
fn slot_failures_preserve_decode_but_publish_no_partial_ir() {
    for endian in [Endianness::Little, Endianness::Big] {
        for words in [
            &[0x6a08_4004, 0x6a03_c006][..],
            &[0x7f00_4000, 0x7f00_4000, 0x8c02_c446],
            &[0x9181_4004, 0xf303_c702],
            &[0x9181_4004, 0x2845_2856],
            &[0x9f40_2034],
        ] {
            let value = packet_endian(words, endian);
            assert_rejected(&value, "slot assignment");
            assert_eq!(
                value["packet_flags"]["warnings"][0], "invalid_hexagon_slot_assignment",
                "{words:08x?}"
            );
        }
        let legal = packet_endian(&[0x6a0e_4004, 0x6b02_c100], endian);
        assert_eq!(legal["smir"]["bytes_consumed"], 8);
    }
}

#[test]
fn slot_availability_changes_with_revision_for_direct_jumps() {
    let bytes = [0x8c09_4348u32, 0x8c07_4144, 0x5800_c008]
        .map(u32::to_le_bytes)
        .concat();
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        let value = decode_to_json(
            &bytes,
            &OracleOptions {
                isa: OracleIsa::Hexagon,
                pc: 0x1000,
                hexagon_isa: isa,
                ..Default::default()
            },
        )
        .unwrap();
        if matches!(isa, V4 | V5 | V55 | V60) {
            assert_rejected(&value, "slot assignment");
        } else {
            assert_eq!(value["smir"]["bytes_consumed"], 12, "{isa:?} {value}");
        }
    }
}
