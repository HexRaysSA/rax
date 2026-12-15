//! LLVM 22 V68/V69 IEEE HVX encodings. Each packed input and both halves
//! of an expanding destination must be visible to static register analysis.
use super::{OracleIsa, OracleOptions, assert_rejected, decode_to_json};
use rax::config::{Endianness, HexagonIsa};

#[test]
fn vector_conversion_metadata_identifies_the_exact_width_and_register_shape() {
    for (word, opcode, from, to, sources, destinations) in [
        (0x1fc6_e4c0u32, "V6_vcvt_b_hf", "f16", "i8", 2, 1),
        (0x1e06_e400, "V6_vcvt_h_hf", "f16", "i16", 1, 1),
        (0x1e04_e440, "V6_vcvt_hf_b", "i8", "f16", 1, 2),
        (0x1e04_e4e0, "V6_vcvt_hf_h", "i16", "f16", 1, 1),
        (0x1f66_e420, "V6_vcvt_hf_sf", "f32", "f16", 2, 1),
        (0x1e04_e420, "V6_vcvt_hf_ub", "u8", "f16", 1, 2),
        (0x1e04_e4a0, "V6_vcvt_hf_uh", "u16", "f16", 1, 1),
        (0x1e04_e480, "V6_vcvt_sf_hf", "f16", "f32", 1, 2),
        (0x1fc6_e4a0, "V6_vcvt_ub_hf", "f16", "u8", 2, 1),
        (0x1e05_e400, "V6_vcvt_uh_hf", "f16", "u16", 1, 1),
    ] {
        for endian in [Endianness::Little, Endianness::Big] {
            let decode = |isa, w: u32| {
                let bytes = match endian {
                    Endianness::Little => w.to_le_bytes(),
                    Endianness::Big => w.to_be_bytes(),
                };
                decode_to_json(
                    &bytes,
                    &OracleOptions {
                        isa: OracleIsa::Hexagon,
                        pc: 0x1000,
                        hexagon_isa: isa,
                        hexagon_endian: endian,
                        ..Default::default()
                    },
                )
                .unwrap()
            };
            assert_rejected(
                &decode(HexagonIsa::V67, word),
                &format!("{opcode} requires V68"),
            );
            for isa in [HexagonIsa::V68, HexagonIsa::V69] {
                let low = if isa == HexagonIsa::V69 { 31 } else { 30 };
                let value = decode(isa, word | low);
                assert_eq!(value["decoded_ops"][0]["opcode"], opcode);
                let ops = value["smir"]["ops"].as_array().unwrap();
                let op = ops.iter().find(|op| op["opcode"] == "hvx_convert").unwrap();
                let kind = &op["kind"];
                assert_eq!(kind["from"], from);
                assert_eq!(kind["to"], to);
                assert_eq!(kind["rounding"], "nearest_even");
                assert_eq!(kind["src"]["name"], "v4");
                assert_eq!(kind["dst"]["name"], format!("v{low}"));
                assert_eq!(op["writes"][0], kind["dst"]);
                assert_eq!(op["writes"].as_array().unwrap().len(), destinations);
                if sources == 2 {
                    assert_eq!(kind["src2"]["name"], "v6");
                } else {
                    assert!(kind["src2"].is_null());
                }
                if destinations == 2 {
                    assert_eq!(kind["dst_hi"]["name"], format!("v{}", low ^ 1));
                    assert_eq!(op["writes"][1], kind["dst_hi"]);
                } else {
                    assert!(kind["dst_hi"].is_null());
                }
                assert_eq!(op["side_effects"], false);
                assert_eq!(op["memory"]["reads"], false);
                assert_eq!(op["memory"]["writes"], false);
            }
        }
    }
}
