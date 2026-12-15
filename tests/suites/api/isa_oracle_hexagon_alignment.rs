//! Fault barriers expose their access intent without claiming a memory effect.
use super::*;

#[test]
fn hexagon_alignment_json_is_structured_and_precedes_the_access() {
    let mut options = OracleOptions::default();
    options.isa = OracleIsa::Hexagon;
    options.pc = 0x1000;
    for (word, access) in [(0x9181c003_u32, "read"), (0xa181c200, "write")] {
        let value = decode_to_json(&word.to_le_bytes(), &options).unwrap();
        assert_eq!(value["smir"]["available"], true);
        let operations = value["smir"]["ops"].as_array().unwrap();
        let index = operations
            .iter()
            .position(|op| op["opcode"] == "check_memory_alignment")
            .unwrap();
        let guard = &operations[index];
        assert_eq!(guard["guest_pc"], "0x1000");
        assert_eq!(guard["kind"]["access"], access);
        assert!(guard["kind"]["addr"].is_object());
        assert!(guard["kind"].get("width").is_some());
        assert!(guard["kind"]["cond"].is_null());
        assert_eq!(guard["side_effects"], true);
        assert_eq!(guard["memory"]["reads"], false);
        assert_eq!(guard["memory"]["writes"], false);
        assert!(
            operations[..index]
                .iter()
                .all(|op| op["memory"]["reads"] == false && op["memory"]["writes"] == false)
        );
        assert!(
            operations[index + 1..]
                .iter()
                .any(|op| op["memory"]["reads"] == true || op["memory"]["writes"] == true)
        );
    }
}

#[test]
fn hexagon_memop_extension_reaches_alignment_read_and_write() {
    use rax::config::Endianness;
    for endian in [Endianness::Little, Endianness::Big] {
        let options = OracleOptions {
            isa: OracleIsa::Hexagon,
            pc: 0x1000,
            hexagon_endian: endian,
            ..Default::default()
        };
        // memw(r1+##-48)+=r2. The same low six bits unextended mean +64.
        for (words, offset, extended) in [
            (&[0x0fff_7fffu32, 0x3e41_c802][..], -48, true),
            (&[0x3e41_c802], 64, false),
        ] {
            let code: Vec<_> = words
                .iter()
                .flat_map(|w| match endian {
                    Endianness::Little => w.to_le_bytes(),
                    Endianness::Big => w.to_be_bytes(),
                })
                .collect();
            let value = decode_to_json(&code, &options).unwrap();
            let consumer = &value["decoded_ops"][words.len() - 1];
            assert_eq!(consumer["opcode"], "L4_add_memopw_io");
            assert_eq!(consumer["used_ext"], extended);
            assert_eq!(value["smir"]["bytes_consumed"], code.len());
            let ops = value["smir"]["ops"].as_array().unwrap();
            let mut offsets = Vec::new();
            for op in ops {
                if op["kind"]["addr"]["kind"] == "base_offset" {
                    offsets.push(op["kind"]["addr"]["offset"].as_i64().unwrap());
                }
            }
            assert_eq!(offsets, [offset; 3], "{endian:?} {ops:?}");
            let accesses: Vec<_> = ops
                .iter()
                .filter_map(|op| {
                    let name = op["opcode"].as_str()?;
                    matches!(name, "check_memory_alignment" | "load" | "store").then_some(name)
                })
                .collect();
            assert_eq!(accesses, ["check_memory_alignment", "load", "store"]);
        }
    }
}
