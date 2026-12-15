//! Supervisor transfers retain the whole encoded S index. Register
//! availability and privilege are checked separately from decoding.
use super::{assert_rejected, packet, packet_endian};
use rax::config::Endianness;

#[test]
fn supervisor_transfers_preserve_seven_bit_indices_and_swap_operands() {
    for (word, opcode, s, gpr, read, write, pair) in [
        (0x6eff_c01f, "Y2_tfrscrr", 127, 31, true, false, false),
        (0x671f_c07f, "Y2_tfrsrcr", 127, 31, false, true, false),
        (0x6f7e_c01e, "Y4_tfrscpp", 126, 30, true, false, true),
        (0x6d1e_c07e, "Y4_tfrspcp", 126, 30, false, true, true),
        (0x6500_c000, "Y2_crswap0", 0, 0, true, true, false),
        (0x653f_c000, "Y4_crswap1", 1, 31, true, true, false),
        (0x6d9e_c000, "Y4_crswap10", 0, 30, true, true, true),
    ] {
        for endian in [Endianness::Little, Endianness::Big] {
            let value = packet_endian(&[word], endian);
            let d = &value["decoded_ops"][0];
            assert_eq!(d["opcode"], opcode);
            let fields = d["fields"].as_array().unwrap();
            let swap = read && write;
            assert_eq!(fields.len(), if swap { 1 } else { 2 });
            let r = &fields[usize::from(read && !write)];
            assert_eq!(r["width"], 5);
            assert_eq!(r["value"], gpr);
            if swap {
                assert_eq!(r["letter"], "x");
            } else {
                let field = &fields[usize::from(write)];
                assert_eq!(field["width"], 7);
                assert_eq!(field["value"], s);
            }
            let ops = value["smir"]["ops"].as_array().unwrap();
            for (name, enabled) in [
                ("hexagon_supervisor_read", read),
                ("hexagon_supervisor_write", write),
            ] {
                let found: Vec<_> = ops
                    .iter()
                    .filter(|o| o["opcode"] == name)
                    .map(|op| {
                        assert_eq!(op["side_effects"], true);
                        op["kind"]["index"].as_u64().unwrap()
                    })
                    .collect();
                let expected: Vec<_> = if enabled {
                    (s..=s + u64::from(pair)).collect()
                } else {
                    vec![]
                };
                assert_eq!(found, expected, "{opcode} {name}");
            }
        }
    }
    for (source, register) in [(0x6e92_4001, 1), (0x6500_4000, 0)] {
        let v = packet(&[source, 0xa1a3_d200]);
        assert_eq!(
            v["decoded_ops"][1]["scalar_new_source"]["register"],
            register
        );
    }
    for word in [0x6f01_c002, 0x6d04_c001, 0x6d9f_c000] {
        let value = packet(&[word]);
        assert_eq!(
            value["packet_flags"]["warnings"][0],
            "reserved_supervisor_register_encoding"
        );
        assert_rejected(&value, "odd supervisor register pair");
    }
}
