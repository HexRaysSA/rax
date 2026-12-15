//! LLVM 22 V68/V69 IEEE HVX encodings. Each packed input and both halves
//! of an expanding destination must be visible to static register analysis.
use super::{OracleIsa, OracleOptions, assert_rejected, decode_to_json};
use rax::config::{Endianness, HexagonIsa};

fn vector(isa: HexagonIsa, endian: Endianness, w: u32) -> serde_json::Value {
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
}

#[test]
fn vector_conversion_metadata_identifies_the_exact_width_and_register_shape() {
    for (word, opcode, from, to, sources, destinations) in [
        (0x1e04_e460u32, "V6_vconv_hf_qf16", "qf16", "f16", 1, 1),
        (0x1e04_e400, "V6_vconv_sf_qf32", "qf32", "f32", 1, 1),
        (0x1e04_e4c0, "V6_vconv_hf_qf32", "qf32", "f16", 2, 1),
        (0x1fc6_e4c0, "V6_vcvt_b_hf", "f16", "i8", 2, 1),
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
            let decode = |isa, w| vector(isa, endian, w);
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
                    assert_eq!(
                        kind["src2"]["name"],
                        if from == "qf32" { "v5" } else { "v6" }
                    );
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

#[test]
fn vector_arithmetic_metadata_includes_both_old_operands_and_paired_writes() {
    for (word, opcode, operation, from, to, acc, pair) in [
        (
            0x1fa6_e4e0,
            "V6_vadd_hf_hf",
            "add",
            "f16",
            "f16",
            false,
            false,
        ),
        (
            0x1f86_e480,
            "V6_vadd_sf_hf",
            "add",
            "f16",
            "f32",
            false,
            true,
        ),
        (
            0x1f86_e4c0,
            "V6_vadd_sf_sf",
            "add",
            "f32",
            "f32",
            false,
            false,
        ),
        (
            0x1fa6_e4c0,
            "V6_vdmpy_sf_hf",
            "dot",
            "f16",
            "f32",
            false,
            false,
        ),
        (
            0x1c46_e460,
            "V6_vdmpy_sf_hf_acc",
            "dot",
            "f16",
            "f32",
            true,
            false,
        ),
        (
            0x1f86_e460,
            "V6_vmpy_hf_hf",
            "multiply",
            "f16",
            "f16",
            false,
            false,
        ),
        (
            0x1c46_e440,
            "V6_vmpy_hf_hf_acc",
            "multiply",
            "f16",
            "f16",
            true,
            false,
        ),
        (
            0x1f86_e440,
            "V6_vmpy_sf_hf",
            "multiply",
            "f16",
            "f32",
            false,
            true,
        ),
        (
            0x1c46_e420,
            "V6_vmpy_sf_hf_acc",
            "multiply",
            "f16",
            "f32",
            true,
            true,
        ),
        (
            0x1f86_e420,
            "V6_vmpy_sf_sf",
            "multiply",
            "f32",
            "f32",
            false,
            false,
        ),
        (
            0x1f66_e400,
            "V6_vsub_hf_hf",
            "subtract",
            "f16",
            "f16",
            false,
            false,
        ),
        (
            0x1f86_e4a0,
            "V6_vsub_sf_hf",
            "subtract",
            "f16",
            "f32",
            false,
            true,
        ),
        (
            0x1f86_e4e0,
            "V6_vsub_sf_sf",
            "subtract",
            "f32",
            "f32",
            false,
            false,
        ),
    ] {
        for endian in [Endianness::Little, Endianness::Big] {
            assert_rejected(
                &vector(HexagonIsa::V67, endian, word),
                &format!("{opcode} requires V68"),
            );
            for (isa, lo) in [(HexagonIsa::V68, 30), (HexagonIsa::V69, 31)] {
                let value = vector(isa, endian, word | lo);
                assert_eq!(value["decoded_ops"][0]["opcode"], opcode);
                let ops = value["smir"]["ops"].as_array().unwrap();
                let op = ops
                    .iter()
                    .find(|op| op["opcode"] == "hvx_arithmetic")
                    .unwrap();
                let kind = &op["kind"];
                assert_eq!(kind["operation"], operation);
                assert_eq!(kind["accumulate"], acc);
                assert_eq!(kind["rounding"], "nearest_even");
                assert_eq!(kind["from"], from);
                assert_eq!(kind["to"], to);
                assert_eq!(kind["src"]["name"], "v4");
                assert_eq!(kind["src2"]["name"], "v6");
                assert_eq!(kind["dst"]["name"], format!("v{lo}"));
                assert_eq!(op["writes"][0], kind["dst"]);
                assert_eq!(
                    op["writes"].as_array().unwrap().len(),
                    1 + usize::from(pair)
                );
                if pair {
                    assert_eq!(kind["dst_hi"]["name"], format!("v{}", lo ^ 1));
                    assert_eq!(op["writes"][1], kind["dst_hi"]);
                } else {
                    assert!(kind["dst_hi"].is_null());
                }
                assert_eq!(op["memory"]["reads"], false);
                assert_eq!(op["memory"]["writes"], false);
            }
        }
    }
}

#[test]
fn qfloat_selector_and_reversed_narrowing_are_unambiguous() {
    for endian in [Endianness::Little, Endianness::Big] {
        for isa in [
            HexagonIsa::V60,
            HexagonIsa::V67,
            HexagonIsa::V68,
            HexagonIsa::V69,
        ] {
            let integer = vector(isa, endian, 0x1e00_e400);
            assert_eq!(integer["decoded_ops"][0]["opcode"], "V6_vunpackob");
        }
        // Only bit 18 distinguishes the conversion from the integer form.
        let float = vector(HexagonIsa::V68, endian, 0x1e04_e400);
        assert_eq!(float["decoded_ops"][0]["opcode"], "V6_vconv_sf_qf32");
        let value = vector(HexagonIsa::V69, endian, 0x1e04_ffde);
        let ops = value["smir"]["ops"].as_array().unwrap();
        let kind = &ops.iter().find(|op| op["opcode"] == "hvx_convert").unwrap()["kind"];
        assert_eq!(kind["src"]["name"], "v31");
        assert_eq!(kind["src2"]["name"], "v30");
        assert_eq!(kind["dst"]["name"], "v30");
    }
}

#[test]
fn qfloat_arithmetic_distinguishes_mixed_inputs_and_odd_results() {
    // LLVM 22.1.8: V4 and V6 sources, first destination field zero.
    let binary = [
        (0x1f66_e440, 0x1f66_e4a0, "qf16", "qf16", "qf16"),
        (0x1f66_e460, 0x1f66_e4c0, "f16", "f16", "qf16"),
        (0x1f66_e480, 0x1f66_e4e0, "qf16", "f16", "qf16"),
        (0x1fa6_e400, 0x1fa6_e460, "qf32", "qf32", "qf32"),
        (0x1fa6_e420, 0x1fa6_e480, "f32", "f32", "qf32"),
        (0x1fa6_e440, 0x1fa6_e4a0, "qf32", "f32", "qf32"),
    ];
    let products = [
        (0x1fe6_e460, "qf16", "qf16", "qf16"),
        (0x1fe6_e480, "f16", "f16", "qf16"),
        (0x1fe6_e4a0, "qf16", "f16", "qf16"),
        (0x1fe6_e400, "qf32", "qf32", "qf32"),
        (0x1fe6_e420, "f32", "f32", "qf32"),
        (0x1fe6_e4c0, "qf16", "qf16", "qf32"),
        (0x1fe6_e4e0, "f16", "f16", "qf32"),
        (0x1f86_e400, "qf16", "f16", "qf32"),
    ];
    let cases = binary
        .into_iter()
        .flat_map(|(add, sub, a, b, out)| [(add, "add", a, b, out), (sub, "subtract", a, b, out)])
        .chain(
            products
                .into_iter()
                .map(|(mul, a, b, out)| (mul, "multiply", a, b, out)),
        );
    for (word, op, a, b, out) in cases {
        for endian in [Endianness::Little, Endianness::Big] {
            assert_rejected(&vector(HexagonIsa::V67, endian, word), "requires V68");
            for (isa, lo) in [(HexagonIsa::V68, 30), (HexagonIsa::V69, 31)] {
                let value = vector(isa, endian, word | lo);
                let ops = value["smir"]["ops"].as_array().unwrap();
                let entry = ops
                    .iter()
                    .find(|op| op["opcode"] == "hvx_arithmetic")
                    .unwrap();
                let kind = &entry["kind"];
                assert_eq!(kind["operation"], op);
                assert_eq!(kind["from"], a);
                assert_eq!(kind["from2"], b);
                assert_eq!(kind["to"], out);
                assert_eq!(kind["rounding"], "qfloat_odd");
                assert_eq!(kind["accumulate"], false);
                assert_eq!(kind["src"]["name"], "v4");
                assert_eq!(kind["src2"]["name"], "v6");
                assert_eq!(kind["dst"]["name"], format!("v{lo}"));
                let pair = out == "qf32" && a.ends_with("16");
                assert_eq!(
                    entry["writes"].as_array().unwrap().len(),
                    1 + usize::from(pair)
                );
                if pair {
                    assert_eq!(kind["dst_hi"]["name"], format!("v{}", lo ^ 1));
                } else {
                    assert!(kind["dst_hi"].is_null());
                }
            }
        }
    }
}
