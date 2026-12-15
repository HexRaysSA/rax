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

#[test]
fn hvx_conflicts_are_distinct_from_core_slot_failures() {
    for endian in [Endianness::Little, Endianness::Big] {
        for (words, warning, diagnostic) in [
            (
                &[0x1963_4120, 0x1965_c928][..],
                "invalid_hvx_resources",
                "HVX execution resources",
            ),
            (
                &[0x1f81_4000, 0x1f83_c200],
                "duplicate_hvx_predicate_write",
                "duplicate HVX vector predicate",
            ),
            (
                &[0x1c01_6084, 0x2801_c045],
                "invalid_hvx_temporary_accumulator",
                "HVX temporary",
            ),
            (
                &[0x2801_4000, 0x2801_c001],
                "invalid_hvx_memory_pair",
                "HVX memory slot pairing",
            ),
            (
                &[0x9181_4007, 0x2801_c0e0],
                "invalid_hvx_memory_pair",
                "HVX memory slot pairing",
            ),
            (
                &[0x9202_4021, 0xf304_c506],
                "invalid_hvx_extract_packet",
                "vextract",
            ),
            (
                &[0x1e03_61e0, 0x2f04_4001, 0x2826_c024],
                "invalid_hvx_indexed_packet",
                "scatter/gather",
            ),
        ] {
            let value = packet_endian(words, endian);
            assert_eq!(
                value["packet_flags"]["warnings"][0], warning,
                "{words:08x?}"
            );
            assert_rejected(&value, diagnostic);
        }
        let legal = packet_endian(
            &[0x1fa2_41c0, 0x1faa_49c8, 0x1967_5130, 0x198b_d918],
            endian,
        );
        assert_eq!(legal["smir"]["bytes_consumed"], 16);
    }
}

#[test]
fn v69_narrowing_restrictions_reach_static_analysis_in_both_word_orders() {
    for endian in [Endianness::Little, Endianness::Big] {
        for words in [[0x1d03_4062u32, 0x1c49_c807], [0x1e00_48e7, 0x1d03_c002]] {
            let code: Vec<_> = words
                .into_iter()
                .flat_map(|w| match endian {
                    Endianness::Little => w.to_le_bytes(),
                    Endianness::Big => w.to_be_bytes(),
                })
                .collect();
            let value = decode_to_json(
                &code,
                &OracleOptions {
                    isa: OracleIsa::Hexagon,
                    pc: 0x1000,
                    hexagon_isa: V69,
                    hexagon_endian: endian,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(
                value["packet_flags"]["warnings"][0],
                "invalid_hvx_resources"
            );
            assert_rejected(&value, "HVX execution resources");
        }
    }
}

#[test]
fn vector_conflicts_have_separate_entry_predicate_guards() {
    for endian in [Endianness::Little, Endianness::Big] {
        let value = packet_endian(&[0x1a00_411f, 0x1a20_c21f], endian);
        let guards: Vec<_> = value["smir"]["ops"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|op| op["opcode"] == "hexagon_check_vector_writes")
            .collect();
        assert_eq!(guards.len(), 2, "{value}");
        for guard in &guards {
            assert_eq!(guard["kind"]["mask"], 1u32 << 31);
            assert_eq!(guard["kind"]["cond"]["kind"], "arch");
            assert_eq!(guard["side_effects"], true);
        }
        assert_ne!(guards[0]["kind"]["sense"], guards[1]["kind"]["sense"]);
    }
}

#[test]
fn predicated_load_exposes_both_write_claims_before_memory() {
    use rax::oracle::{OracleSeed, decode_to_json_with_seed};
    let word = 0x9b84_e424u32; // if (P2) R4=memw(R4++#4)
    let value = packet(&[word]);
    let ops = value["smir"]["ops"].as_array().unwrap();
    let guards: Vec<_> = ops
        .iter()
        .filter(|op| op["opcode"] == "hexagon_check_gpr_writes")
        .collect();
    assert_eq!(guards.len(), 2);
    for guard in guards {
        assert_eq!(guard["kind"]["mask"], 16);
        assert_eq!(guard["kind"]["sense"], true);
        assert_eq!(guard["kind"]["cond"]["kind"], "arch");
    }
    let opts = OracleOptions {
        isa: OracleIsa::Hexagon,
        pc: 0x1000,
        ..Default::default()
    };
    for p2 in [0xfe, 0xff] {
        let seed = OracleSeed {
            regs: vec![("r4".into(), 0x2001), ("p2".into(), p2)],
            ..Default::default()
        };
        let result = decode_to_json_with_seed(&word.to_le_bytes(), &opts, Some(&seed)).unwrap();
        assert_eq!(
            result["side_effects"]["exit"] == "Exit(Interrupt { vector: 29 })",
            p2 & 1 != 0
        );
        assert_eq!(result["side_effects"]["final_regs"]["r4"], "0x2001");
    }
}

#[test]
fn release_stores_preserve_order_and_width_in_static_analysis() {
    for (word, width) in [
        (0xa0a4_c008, "B4"),
        (0xa0a4_c028, "B4"),
        (0xa0e4_c008, "B8"),
        (0xa0e4_c028, "B8"),
    ] {
        let value = packet(&[word]);
        let ops = value["smir"]["ops"].as_array().unwrap();
        let effects: Vec<_> = ops
            .iter()
            .filter(|op| op["opcode"] == "atomic_store")
            .collect();
        assert_eq!(effects.len(), 1, "{word:08x} {ops:?}");
        assert_eq!(effects[0]["kind"]["order"], "Release");
        assert_eq!(effects[0]["kind"]["width"], width);
        assert_eq!(effects[0]["side_effects"], true);
        assert!(!ops.iter().any(|op| op["opcode"] == "store_exclusive"));
    }
}

#[test]
fn unpack_load_reports_one_raw_byte_sequence_in_static_analysis() {
    for (word, width) in [
        (0x9026_c008, "B2"),
        (0x9066_c008, "B2"),
        (0x90e6_c008, "B4"),
        (0x90a6_c008, "B4"),
    ] {
        let value = packet(&[word]);
        let ops = value["smir"]["ops"].as_array().unwrap();
        let reads: Vec<_> = ops
            .iter()
            .filter(|op| op["memory"]["reads"] == true)
            .collect();
        assert_eq!(reads.len(), 1, "{word:08x} {reads:?}");
        assert_eq!(reads[0]["opcode"], "hexagon_load_bytes");
        assert_eq!(reads[0]["kind"]["width"], width);
        assert_eq!(reads[0]["memory"]["writes"], false);
        assert_eq!(reads[0]["side_effects"], true);
    }
}

#[test]
fn restricted_slot_zero_operations_exclude_a_store_even_when_predicated_off() {
    for endian in [Endianness::Little, Endianness::Big] {
        for words in [
            &[0xa181_4200, 0x3f42_c001][..],
            &[0xa181_4200, 0x9402_c000],
            &[0x4081_4200, 0x9602_d008],
            &[0x7800_4085, 0xa181_4200, 0xa1a2_d400],
            &[0xf305_4603, 0xa181_4200, 0x2004_c408],
        ] {
            let value = packet_endian(words, endian);
            assert_rejected(&value, "store in slot 1");
            assert_eq!(
                value["packet_flags"]["warnings"][0], "invalid_hexagon_slot_one_store",
                "{words:08x?}"
            );
        }
    }
}

#[test]
fn slot_one_store_requires_v65_only_with_a_following_load() {
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        let options = OracleOptions {
            isa: OracleIsa::Hexagon,
            pc: 0x1000,
            hexagon_isa: isa,
            ..Default::default()
        };
        for (first, last, ordered) in [
            (0xa181_4200u32, 0x9184_c018u32, true),
            (0x4081_4200, 0x9184_c018, true),
            (0x9184_4018, 0xa181_c200, false),
            (0xa181_4200, 0xa164_c300, false),
            (0x9184_4018, 0x9181_c019, false),
        ] {
            let bytes = [first, last].map(u32::to_le_bytes).concat();
            let value = decode_to_json(&bytes, &options).unwrap();
            if ordered && matches!(isa, V4 | V5 | V55 | V60 | V62) {
                assert_rejected(&value, "requires V65");
                assert_eq!(
                    value["packet_flags"]["warnings"][0],
                    "hexagon_store_before_load_requires_v65"
                );
            } else {
                assert_eq!(value["smir"]["bytes_consumed"], 8, "{isa:?} {value}");
            }
        }
    }
}
