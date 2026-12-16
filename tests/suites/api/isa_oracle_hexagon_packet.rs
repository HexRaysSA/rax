use rax::oracle::{OracleIsa, OracleOptions, decode_to_json};
#[path = "isa_oracle_hexagon_extenders.rs"]
mod extenders;
#[path = "isa_oracle_hexagon_generated.rs"]
mod generated;
#[path = "isa_oracle_hexagon_predicates.rs"]
mod predicate_groups;
#[path = "isa_oracle_hexagon_slots.rs"]
mod slots;
#[path = "isa_oracle_hexagon_float.rs"]
mod vector_float;

fn packet(words: &[u32]) -> serde_json::Value {
    packet_endian(words, rax::config::Endianness::Little)
}

fn packet_endian(words: &[u32], endian: rax::config::Endianness) -> serde_json::Value {
    let code: Vec<_> = words
        .iter()
        .flat_map(|word| match endian {
            rax::config::Endianness::Little => word.to_le_bytes(),
            rax::config::Endianness::Big => word.to_be_bytes(),
        })
        .collect();
    decode_to_json(
        &code,
        &OracleOptions {
            isa: OracleIsa::Hexagon,
            pc: 0x1000,
            hexagon_endian: endian,
            ..Default::default()
        },
    )
    .unwrap()
}
#[test]
fn extended_packet_includes_its_memory_consumer() {
    let value = packet(&[0x00004000, 0x9181c203]);
    assert_eq!(value["smir"]["bytes_consumed"], 8);
    assert!(
        value["smir"]["ops"]
            .as_array()
            .unwrap()
            .iter()
            .any(|op| op["opcode"] == "load")
    );
}
#[test]
fn packet_retains_the_final_branch() {
    let value = packet(&[0x7f004000, 0x5800c004]);
    assert_eq!(value["smir"]["branch_targets"][0], "0x1008");
}
#[test]
fn later_unsupported_word_rejects_the_whole_ir_result() {
    // Reserved duplex class 0xf after an otherwise liftable word.
    let value = packet(&[0x78004024, 0xe0432012]);
    assert!(
        value["smir"]["error"]
            .as_str()
            .is_some_and(|error| error.contains("duplex"))
    );
    assert!(value["smir"].get("ops").is_none());
}
#[test]
fn operation_ids_and_packet_fault_pc_cover_all_words() {
    let value = packet(&[0x78004024, 0x00004000, 0x9181c203]);
    assert_eq!(value["smir"]["bytes_consumed"], 12);
    let operations = value["smir"]["ops"].as_array().unwrap();
    assert!(operations.len() >= 5);
    for (index, op) in operations.iter().enumerate() {
        assert_eq!(op["id"], index);
    }
    assert_eq!(
        operations
            .iter()
            .find(|op| op["opcode"] == "check_memory_alignment")
            .unwrap()["guest_pc"],
        "0x1000"
    );
}

#[test]
fn both_guest_byte_orders_publish_identical_complete_packet_ir() {
    let words = [0x78004024, 0x00004000, 0x9181c203];
    let little = packet_endian(&words, rax::config::Endianness::Little);
    let big = packet_endian(&words, rax::config::Endianness::Big);
    assert_eq!(little["smir"]["bytes_consumed"], 12);
    assert_eq!(big["smir"], little["smir"]);
}

#[test]
fn static_and_seeded_lifting_cover_the_same_packet() {
    use rax::oracle::{OracleMemorySeed, OracleSeed, decode_to_json_with_seed};
    let words = [0x78004024_u32, 0x00004000, 0x9181c203];
    let code: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let options = OracleOptions {
        isa: OracleIsa::Hexagon,
        pc: 0x1000,
        ..Default::default()
    };
    let seed = OracleSeed {
        regs: vec![("r1".into(), 0x2000), ("r3".into(), 0x55), ("r4".into(), 0)],
        memory: vec![OracleMemorySeed {
            addr: 0x2010,
            bytes: vec![0x44, 0x33, 0x22, 0x11],
        }],
        ..Default::default()
    };
    let value = decode_to_json_with_seed(&code, &options, Some(&seed)).unwrap();
    assert_eq!(value["smir"]["bytes_consumed"], 12);
    assert_eq!(value["side_effects"]["bytes_consumed"], 12);
    assert_eq!(value["side_effects"]["final_regs"]["r3"], "0x11223344");
    assert_eq!(value["side_effects"]["final_regs"]["r4"], "0x1");
    assert!(
        value["side_effects"]["changed_memory"]
            .as_array()
            .unwrap()
            .is_empty()
    );
}

fn assert_rejected(value: &serde_json::Value, message: &str) {
    assert_eq!(value["smir"]["available"], true);
    assert!(
        value["smir"]["error"]
            .as_str()
            .is_some_and(|error| error.contains(message)),
        "{}",
        value["smir"]
    );
    assert!(value["smir"].get("ops").is_none());
}

#[test]
fn incomplete_packet_has_no_partial_ir() {
    let value = packet(&[0x7f004000]);
    assert_eq!(value["packet_flags"]["complete"], false);
    assert_rejected(&value, "incomplete");
}

#[test]
fn loop_end_packet_reports_an_indirect_backedge_and_known_fallthrough() {
    let value = packet(&[0x7f008000, 0x7f00c000]);
    assert_eq!(value["packet_flags"]["loop0_end"], true);
    assert_eq!(value["smir"]["bytes_consumed"], 8);
    assert_eq!(value["smir"]["branch_targets"][0], "0x1008");
    let duplex = packet(&[0x7f008000, 0x31113122]);
    assert_eq!(duplex["control_flow"]["kind"], "cond_indirect_branch");
    assert_eq!(duplex["control_flow"]["loop_ends"][0]["target"], "sa0");
    assert_eq!(duplex["control_flow"]["fallthrough"], "0x1008");
    let both = packet(&[0x7f008000, 0x7f008000, 0x31113122]);
    assert_eq!(both["control_flow"]["loop_ends"][1]["count"], "lc1");
    assert_eq!(both["control_flow"]["fallthrough"], "0x100c");
    assert_eq!(duplex["packet_flags"]["loop0_end"], true);
    assert_eq!(duplex["smir"]["bytes_consumed"], 8);
    assert_eq!(duplex["smir"]["branch_targets"][0], "0x1008");
}

#[test]
fn packet_longer_than_the_architectural_four_word_limit_has_no_ir() {
    let value = packet(&[0x7f004000, 0x7f004000, 0x7f004000, 0x7f004000, 0x7f00c000]);
    assert_rejected(&value, "longer than four words");
}

#[test]
fn bytes_after_the_first_packet_are_not_added_to_its_ir() {
    let value = packet(&[0x7800c024, 0x9181c203]);
    assert_eq!(value["smir"]["bytes_consumed"], 4);
    let operations = value["smir"]["ops"].as_array().unwrap();
    assert!(
        operations
            .iter()
            .any(|op| op["kind"]["dst"]["name"] == "r4")
    );
    assert!(operations.iter().all(|op| op["opcode"] != "load"));
}

#[test]
fn hintjr_has_no_indirect_edge_and_keeps_its_slot_constraints() {
    use rax::config::Endianness;
    for endian in [Endianness::Little, Endianness::Big] {
        let value = packet_endian(&[0x52a5_c000], endian);
        assert_eq!(value["decoded_ops"][0]["opcode"], "J4_hintjumpr");
        assert_eq!(value["control_flow"]["kind"], "fallthrough");
        assert_eq!(value["smir"]["bytes_consumed"], 4);
        assert_eq!(value["smir"]["branch_targets"], serde_json::json!([]));
        let with_jump = packet_endian(&[0x52a5_4000, 0x5800_c008], endian);
        assert_eq!(with_jump["control_flow"]["target"], "0x1010");
        assert_eq!(with_jump["smir"]["bytes_consumed"], 8);
        for words in [
            &[0x52a5_4000, 0x52a3_c000][..],          // two slot-2 hints
            &[0x52a5_4000, 0x5283_c000],              // slot-2 jumpr
            &[0x52a5_4000, 0x5a00_c008],              // no remaining call slot
            &[0x52a5_8000, 0x7800_c021],              // hardware loop end
            &[0x7800_4021, 0x7800_4042, 0x52a5_c000], // too late for slot 2
            &[0x52a5_4000, 0x5c00_4008, 0x5800_c008], // three flow words
        ] {
            assert_rejected(
                &packet_endian(words, endian),
                "multiple Hexagon packet control-flow",
            );
        }
    }
}

#[test]
fn an_early_branch_keeps_the_later_packet_data_operation() {
    let value = packet(&[0x58004004, 0x7800c024]);
    assert_eq!(value["smir"]["bytes_consumed"], 8);
    assert_eq!(value["smir"]["branch_targets"][0], "0x1008");
    assert!(
        value["smir"]["ops"]
            .as_array()
            .unwrap()
            .iter()
            .any(|op| op["kind"]["dst"]["name"] == "r4")
    );
}

#[test]
fn multiple_control_transfers_have_no_partial_ir() {
    let value = packet(&[0x58004004, 0x5800c004]);
    assert_rejected(&value, "multiple Hexagon packet control-flow");
}

#[test]
fn a_call_before_packet_end_links_to_the_complete_packet_end() {
    // Fixed LLVM 23 V68: { call #8; r4=#1 }.
    let value = packet(&[0x5a004004, 0x7800c024]);
    assert_eq!(value["smir"]["bytes_consumed"], 8);
    assert_eq!(value["smir"]["branch_targets"][0], "0x1008");
    assert!(
        value["smir"]["ops"]
            .as_array()
            .unwrap()
            .iter()
            .any(|op| op["kind"]["dst"]["name"] == "r31")
    );
}

#[test]
fn public_packet_ir_exposes_ordered_commit_boundaries() {
    let value = packet(&[0x78004038, 0xa181c200]);
    let operations = value["smir"]["ops"].as_array().unwrap();
    assert_eq!(
        operations.first().unwrap()["opcode"],
        "hexagon_packet_begin"
    );
    assert_eq!(
        operations.last().unwrap()["opcode"],
        "hexagon_packet_commit"
    );
    assert_eq!(operations.first().unwrap()["memory"]["writes"], false);
    assert_eq!(operations.last().unwrap()["memory"]["writes"], true);
}

#[test]
fn scalar_control_transfers_expose_register_effects_instead_of_system_stubs() {
    let value = packet(&[0x6220c00b]);
    let operations = value["smir"]["ops"].as_array().unwrap();
    assert!(
        operations
            .iter()
            .any(|op| op["opcode"] == "mov" && op["kind"]["dst"]["name"] == "gp")
    );
    assert!(
        !operations
            .iter()
            .any(|op| op["opcode"] == "write_sysreg" || op["opcode"] == "read_sysreg")
    );
    let value = packet(&[0x6220400b, 0x4980c001]);
    assert!(
        value["smir"]["ops"]
            .as_array()
            .unwrap()
            .iter()
            .any(|op| op["opcode"] == "lea" && op["kind"]["addr"]["base"]["name"] == "gp")
    );
}

#[test]
fn seeded_control_transfer_packet_reads_old_gp_and_reports_committed_gp() {
    use rax::oracle::{OracleMemorySeed, OracleSeed, decode_to_json_with_seed};
    let words = [0x6220400b_u32, 0x4980c001];
    let code: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let value = decode_to_json_with_seed(
        &code,
        &OracleOptions {
            isa: OracleIsa::Hexagon,
            pc: 0x1000,
            ..Default::default()
        },
        Some(&OracleSeed {
            regs: vec![
                ("r0".into(), 0x3000),
                ("r1".into(), 0),
                ("gp".into(), 0x2000),
            ],
            memory: vec![OracleMemorySeed {
                addr: 0x2000,
                bytes: vec![0xa5; 4],
            }],
            memory_size: Some(0x4000),
        }),
    )
    .unwrap();
    assert_eq!(
        value["side_effects"]["changed_regs"]["r1"]["after"],
        "0xa5a5a5a5"
    );
    assert_eq!(
        value["side_effects"]["changed_regs"]["gp"]["after"],
        "0x3000"
    );
}

#[test]
fn unallocated_control_registers_and_reserved_bits_have_no_partial_ir() {
    for index in 20..=29 {
        for (word, direction) in [
            (0x6a00_c001 | (index << 16), "read"),
            (0x6220_c000 | index, "write"),
        ] {
            let value = packet(&[0x7800_4024, word]);
            assert_rejected(
                &value,
                &format!("reserved control-register {direction} C{index}"),
            );
            assert_eq!(
                value["packet_flags"]["warnings"][0],
                "reserved_control_register"
            );
        }
    }
    for word in [0x6a00_c020, 0x6220_e000, 0x681f_c006, 0x6320_c01f] {
        let value = packet(&[word]);
        assert_rejected(
            &value,
            "reserved control-transfer bits or odd register pair",
        );
        assert_eq!(
            value["packet_flags"]["warnings"][0],
            "reserved_control_register_encoding"
        );
    }
}

#[test]
fn scalar_c5_transfers_expose_the_opaque_control_word() {
    for (word, reg) in [(0x6a05_c006, "r6"), (0x6226_c005, "c5")] {
        let value = packet(&[word]);
        let ops = value["smir"]["ops"].as_array().unwrap();
        assert!(
            ops.iter()
                .any(|op| op["opcode"] == "mov" && op["kind"]["dst"]["name"] == reg),
            "{ops:?}"
        );
    }
}

#[test]
fn packed_predicate_transfer_does_not_admit_a_new_consumer_or_partial_ir() {
    assert_rejected(
        &packet(&[0x62204004, 0x4382c001]),
        "packed predicate control write is not a .new producer",
    );
}

#[test]
fn scalar_new_sources_identify_the_data_result_in_packet_order() {
    for endian in [
        rax::config::Endianness::Little,
        rax::config::Endianness::Big,
    ] {
        for (words, field) in [
            (&[0x9b81_4024, 0xa1a2_d200][..], 2),
            (&[0xb002_4024, 0x7505_4000, 0x2404_c10a][..], 4),
            (&[0xb002_4024, 0x0000_4000, 0xa1a1_d208][..], 2),
        ] {
            let decoded = packet_endian(words, endian);
            let source = &decoded["decoded_ops"][words.len() - 1]["scalar_new_source"];
            assert_eq!(source["register"], 4, "{decoded}");
            assert_eq!(source["field"], field);
            assert!(decoded["smir"]["error"].is_null(), "{decoded}");
        }
    }
}

#[test]
fn reserved_or_missing_scalar_new_source_rejects_the_whole_lift() {
    for field in [0, 1, 3, 4, 5, 6, 7] {
        let decoded = packet(&[0x9b81_4024, 0xa1a2_d000 | (field << 8)]);
        assert!(decoded["decoded_ops"][1]["scalar_new_source"]["register"].is_null());
        assert_eq!(
            decoded["packet_flags"]["warnings"][0],
            "unresolved_scalar_new_value"
        );
        assert!(decoded["smir"]["error"].is_string(), "{decoded}");
        assert!(decoded["smir"].get("ops").is_none());
    }
}

#[test]
fn dual_jump_uses_one_packet_base_and_exposes_three_ordered_outcomes() {
    for endian in [
        rax::config::Endianness::Little,
        rax::config::Endianness::Big,
    ] {
        let value = packet_endian(
            &[0x5c00_4008, 0x5c00_410c, 0x7800_c044, 0x7f00_c000],
            endian,
        );
        assert_eq!(value["control_flow"]["selection"], "first_taken");
        let effects = &value["control_flow"]["effects"];
        assert_eq!(effects[0]["target"], "0x1010");
        assert_eq!(effects[1]["target"], "0x1018");
        assert_eq!(effects[0]["fallthrough"], "0x100c");
        assert_eq!(effects[1]["fallthrough"], "0x100c");
        assert_eq!(
            value["smir"]["branch_targets"],
            serde_json::json!(["0x1010", "0x1018", "0x100c"])
        );
        assert_eq!(value["smir"]["bytes_consumed"], 12);
        let invalid = packet_endian(&[0x5800_4008, 0x5800_c00c], endian);
        assert_eq!(
            invalid["packet_flags"]["warnings"][0],
            "illegal_packet_control_flow"
        );
        assert!(invalid["control_flow"].get("selection").is_none());
    }
}

#[test]
fn packet_wraps_destinations_and_call_continuations_to_32_bits() {
    let bytes = [0x5c00_4008u32, 0x5a00_c00c].map(u32::to_le_bytes).concat();
    let options = OracleOptions {
        isa: OracleIsa::Hexagon,
        pc: 0xffff_fff8,
        ..Default::default()
    };
    let value = decode_to_json(&bytes, &options).unwrap();
    assert_eq!(value["control_flow"]["effects"][0]["target"], "0x8");
    assert_eq!(value["control_flow"]["effects"][1]["target"], "0x10");
    assert_eq!(value["control_flow"]["effects"][1]["fallthrough"], "0x0");
    assert_eq!(
        value["smir"]["branch_targets"],
        serde_json::json!(["0x8", "0x10"])
    );
}

#[test]
fn scalar_fp_publishes_status_effects_and_uses_seeded_rounding() {
    use rax::oracle::{OracleSeed, decode_to_json_with_seed};
    let options = OracleOptions {
        isa: OracleIsa::Hexagon,
        pc: 0x1000,
        ..Default::default()
    };
    let seed = OracleSeed {
        regs: vec![
            ("r0".into(), 0),
            ("r1".into(), 0x3f80_0000),
            ("r2".into(), 0x3380_0000),
            ("usr".into(), 0x00c0_0001),
        ],
        ..Default::default()
    };
    // R0=sfadd(R1,R2) returns 1 + 2^-23 when rounding up at the tie.
    let value =
        decode_to_json_with_seed(&0xeb01_c200u32.to_le_bytes(), &options, Some(&seed)).unwrap();
    let fp = value["smir"]["ops"]
        .as_array()
        .unwrap()
        .iter()
        .find(|op| op["opcode"] == "hexfp")
        .unwrap();
    assert_eq!(fp["side_effects"], true);
    assert!(
        fp["writes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|reg| reg["arch"] == "hexagon" && reg["name"] == "usr")
    );
    let regs = &value["side_effects"]["final_regs"];
    assert_eq!(regs["r0"], "0x3f800001");
    assert_eq!(regs["usr"], "0xc00021");

    let mut enabled = seed;
    enabled.regs.iter_mut().find(|r| r.0 == "usr").unwrap().1 |= 1 << 29;
    let trap =
        decode_to_json_with_seed(&0xeb01_c200u32.to_le_bytes(), &options, Some(&enabled)).unwrap();
    assert_eq!(
        trap["side_effects"]["exit"],
        "Exit(Interrupt { vector: 191 })"
    );
    assert_eq!(trap["side_effects"]["final_regs"]["r0"], "0x3f800001");
    assert_eq!(trap["side_effects"]["final_regs"]["usr"], "0x20c00021");

    // Library forms discard new flags and ignore FPRND. An existing
    // enabled sticky flag still makes this packet trap after retirement.
    let lib = packet(&[0xef02_c3c1]);
    let fp = lib["smir"]["ops"]
        .as_array()
        .unwrap()
        .iter()
        .find(|op| op["opcode"] == "hexfp3")
        .unwrap();
    assert_eq!(fp["side_effects"], true);
    assert!(
        !fp["writes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|reg| reg["name"] == "usr")
    );
}

#[test]
fn conditional_write_conflicts_are_visible_to_static_and_seeded_queries() {
    use rax::oracle::{OracleSeed, decode_to_json_with_seed};
    // V68 §6.1.5: if (P2) R3=#4; if (P3) R3=#7.
    let words = [0x7e40_4083_u32, 0x7e60_c0e3];
    let code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let options = OracleOptions {
        isa: OracleIsa::Hexagon,
        pc: 0x1000,
        ..Default::default()
    };
    let static_value = packet(&words);
    let mut guards = 0;
    for op in static_value["smir"]["ops"].as_array().unwrap() {
        if op["opcode"] == "hexagon_check_gpr_writes" {
            guards += 1;
            assert_eq!(op["kind"]["mask"], 8);
            assert_eq!(op["kind"]["cond"]["kind"], "arch");
            assert_eq!(op["kind"]["sense"], true);
            assert_eq!(op["side_effects"], true);
        }
    }
    assert_eq!(guards, 2);
    for (p2, p3, output, trap) in [
        (0, 0, "0x63", false),
        (1, 0, "0x4", false),
        (0, 1, "0x7", false),
        (1, 1, "0x63", true),
    ] {
        let seed = OracleSeed {
            regs: vec![("p2".into(), p2), ("p3".into(), p3), ("r3".into(), 99)],
            ..Default::default()
        };
        let value = decode_to_json_with_seed(&code, &options, Some(&seed)).unwrap();
        assert_eq!(value["side_effects"]["final_regs"]["r3"], output);
        assert_eq!(
            value["side_effects"]["exit"] == "Exit(Interrupt { vector: 29 })",
            trap
        );
    }
}

#[test]
fn locked_access_owns_slot_zero_and_excludes_other_memory_and_fp() {
    // V68 §§3.3.4, 3.4 and Table 10-6. The ALU plus LL/SC forms
    // are emitted in this order by LLVM even with reversed input.
    for locked in [0x9201_c004, 0x9201_d004, 0xa0a1_c200, 0xa0e1_c200] {
        for words in [
            &[0xf307_4806, locked][..],
            &[0xd30a_4ce8, locked],              // XTYPE add in slot 3 or 2
            &[0x0002_4d15, 0xb007_44e7, locked], // extended ALU
            &[0xf307_4806, 0xf30b_4c0a, 0xf30f_500e, locked],
        ] {
            let valid = packet(words);
            assert_eq!(valid["smir"]["bytes_consumed"], words.len() * 4);
        }
        // An XTYPE in third position would have to issue in slot 1.
        assert_rejected(
            &packet(&[0xf307_4806, 0xf30b_4c0a, 0xd30a_4ce8, locked]),
            "slot assignment",
        );
        for words in [
            [locked & !0x8000, 0xf307_c806],
            [0x0002_4d15, locked],
            [0x9181_4006, locked],
            [0xeb01_4206, locked],
            [0x9201_4006, locked],
        ] {
            let value = packet(&words);
            assert_rejected(&value, "locked packet grouping");
            assert_eq!(
                value["packet_flags"]["warnings"][0],
                "illegal_locked_packet"
            );
        }
    }
}

#[test]
fn reversed_hvx_pair_decode_and_lift_agree_on_revision() {
    use rax::config::HexagonIsa;
    // v6:7.b = vadd(v2:3.b, v4:5.b), V69 HVX §2.1.1.
    let decode = |hexagon_isa| {
        decode_to_json(
            &0x1c65_c387u32.to_le_bytes(),
            &OracleOptions {
                isa: OracleIsa::Hexagon,
                hexagon_isa,
                pc: 0x1000,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let older = decode(HexagonIsa::V68);
    assert_eq!(
        older["packet_flags"]["warnings"][0],
        "unsupported_hvx_pair_order"
    );
    assert!(older["decoded_ops"][0]["opcode"].is_null());
    assert_rejected(&older, "invalid HVX pair order");
    let v69 = decode(HexagonIsa::V69);
    assert_eq!(v69["decoded_ops"][0]["opcode"], "V6_vaddb_dv");
    assert_eq!(v69["packet_flags"]["warnings"], serde_json::json!([]));
    assert_eq!(v69["smir"]["bytes_consumed"], 4);
    assert!(
        v69["smir"]["ops"]
            .as_array()
            .is_some_and(|ops| !ops.is_empty())
    );
}

#[test]
fn scalar_profile_rejection_omits_packet_ir_and_preserves_input_word() {
    use rax::config::{Endianness, HexagonIsa::*};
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
                    hexagon_isa: isa,
                    hexagon_endian: endian,
                    pc: 0x1000,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        for (old, word, reason) in [
            (V4, 0xeb01_c200, "F2_sfadd requires V5"),
            (V5, 0xeaa2_c420, "A5_ACS requires V55"),
            (V65, 0xe802_c460, "F2_dfadd requires V66"),
            (V66, 0xe8a2_c460, "F2_dfmpyll requires V67"),
            (V67, 0x9201_c800, "L2_loadw_aq requires V68"),
            (V69, 0x52df_c000, "J2_jumprh requires V73"),
            (V69, 0x50df_c000, "J2_callrh requires V73"),
        ] {
            let result = decode(old, word);
            assert!(result["decoded_ops"][0]["opcode"].is_null());
            assert_eq!(
                result["packet_flags"]["warnings"][0],
                "unsupported_hexagon_revision"
            );
            assert_rejected(&result, reason);
        }

        // Linux 6.12 memcpy_likely_aligned.S. On V5x the bit in
        // position 12 has no meaning in the old-predicate encoding.
        let old = decode(V55, 0x537f_d200);
        let plain = decode(V55, 0x537f_c200);
        assert_eq!(old["decoded_ops"][0]["word"], "0x537fd200");
        assert_eq!(old["decoded_ops"][0]["opcode"], "J2_jumprf");
        assert_eq!(old["control_flow"], plain["control_flow"]);
        assert_eq!(old["smir"], plain["smir"]);
        let newer = decode(V60, 0x537f_d200);
        assert_eq!(newer["decoded_ops"][0]["opcode"], "J2_jumprfpt");
        assert_eq!(newer["control_flow"], plain["control_flow"]);
    }
}

#[test]
fn unavailable_vector_word_rejects_the_entire_packet_in_both_byte_orders() {
    use rax::config::{Endianness, HexagonIsa};
    // { v0.uh = vmpy(v1.uh,v2.uh):>>16; memw(r1)=r2 }
    for endian in [Endianness::Little, Endianness::Big] {
        let bytes: Vec<_> = [0x1fc2_61e0u32, 0xa181_c200]
            .into_iter()
            .flat_map(|w| match endian {
                Endianness::Little => w.to_le_bytes(),
                Endianness::Big => w.to_be_bytes(),
            })
            .collect();
        let decode = |hexagon_isa| {
            decode_to_json(
                &bytes,
                &OracleOptions {
                    isa: OracleIsa::Hexagon,
                    hexagon_isa,
                    hexagon_endian: endian,
                    pc: 0x1000,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let old = decode(HexagonIsa::V68);
        assert!(old["decoded_ops"][0]["opcode"].is_null());
        assert_eq!(
            old["packet_flags"]["warnings"][0],
            "unsupported_hexagon_revision"
        );
        assert_rejected(&old, "V6_vmpyuhvs requires V69");
        let supported = decode(HexagonIsa::V69);
        assert_eq!(supported["decoded_ops"][0]["opcode"], "V6_vmpyuhvs");
        assert_eq!(supported["smir"]["bytes_consumed"], 8);
        assert_eq!(supported["packet_flags"]["warnings"], serde_json::json!([]));
    }
}

#[test]
fn temporary_assignments_report_the_packet_resource_and_no_standalone_write() {
    let v69 = |words: &[u32]| {
        let bytes = words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>();
        decode_to_json(
            &bytes,
            &OracleOptions {
                isa: OracleIsa::Hexagon,
                hexagon_isa: rax::config::HexagonIsa::V69,
                pc: 0x1000,
                ..Default::default()
            },
        )
        .unwrap()
    };
    for (word, opcode) in [
        (0x1e01_c5c1, "V6_vassign_tmp"),
        (0x1ea4_c5e0, "V6_vcombine_tmp"),
    ] {
        let result = v69(&[word]);
        assert_eq!(result["decoded_ops"][0]["opcode"], opcode);
        assert!(
            result["decoded_ops"][0]["op"]
                .as_str()
                .unwrap()
                .starts_with("VTemp")
        );
        assert_eq!(result["packet_flags"]["warnings"], serde_json::json!([]));
        assert_eq!(result["smir"]["bytes_consumed"], 4);
        // Only a begin and a commit remain if there are no consumers.
        assert_eq!(result["smir"]["ops"].as_array().unwrap().len(), 2);
    }
    let conflict = v69(&[0x1ea4_45e0, 0x1e01_c7c3]);
    assert_eq!(
        conflict["packet_flags"]["warnings"][0],
        "multiple_hvx_temporaries"
    );
    assert_rejected(&conflict, "multiple HVX temporary destinations");
}

#[test]
fn vector_new_reports_the_selected_producer_and_complete_memory_effects() {
    for (field, reg) in [(2, 3), (4, 2)] {
        let value = packet(&[0x1c41_4002, 0x1c25_44e3, 0x2824_c020 | field]);
        assert_eq!(
            value["decoded_ops"][2]["vector_new_source"],
            serde_json::json!({"field":field,"register":reg,"gather":false})
        );
        let ops = value["smir"]["ops"].as_array().unwrap();
        let store = ops.iter().find(|op| op["opcode"] == "hvx_store").unwrap();
        assert_eq!(store["kind"]["width_bytes"], 128);
        assert_eq!(store["kind"]["aligned"], true);
        assert!(store["kind"]["pred"].is_null());
        assert!(store["kind"]["mask"].is_null());
        assert_eq!(
            store["memory"],
            serde_json::json!({"reads":false,"writes":true})
        );
        assert_eq!(store["side_effects"], true);
    }
    for (word, opcode, load) in [
        (0x2981_c180, "hvx_load", true),
        (0x2981_c102, "hvx_store", false),
    ] {
        let value = packet(&[word]);
        let ops = value["smir"]["ops"].as_array().unwrap();
        let access = ops.iter().find(|op| op["opcode"] == opcode).unwrap();
        assert_eq!(access["kind"]["width_bytes"], 128);
        assert_eq!(
            access["kind"][if load { "pred" } else { "mask" }]["sense"],
            true
        );
        assert_eq!(access["memory"]["reads"], load);
        assert_eq!(access["memory"]["writes"], !load);
        assert_eq!(access["side_effects"], true);
    }
}

#[test]
fn invalid_os_or_missing_vector_producer_has_no_partial_ir() {
    const ADD: u32 = 0x1c41_4002;
    for words in [
        &[0x2824_c022u32][..],
        &[ADD, 0x2824_c020],
        &[ADD, 0x2824_c023],
        &[ADD, 0x2824_c024],
        &[0x7800_4038, 0x2824_c022],
        &[0x2804_4040, 0x2824_c022],
        // A canceled source must never reach an enabled .new store.
        &[0x2885_4040, 0x2824_c022], // P0 load, unconditional store
        &[0x2885_4080, 0x28a4_c06a], // P0.cur, !P0 store
        &[0x1a00_4100, 0x28a4_c842], // P0 move, P1 store
        &[0x1a63_4200, 0x28a4_c06a], // P0 combine, !P0 store
        &[ADD, 0x2824_4022, 0x7800_c038],
    ] {
        let value = packet(words);
        assert_eq!(
            value["packet_flags"]["warnings"][0], "unresolved_vector_new_value",
            "{words:x?}"
        );
        assert_rejected(&value, "invalid HVX new-value store source or slot");
    }
}

#[test]
fn indexed_vector_access_exposes_offset_shape_memory_effects_and_gather_dataflow() {
    for (word, opcode, reads, writes) in [
        (0x2f24_c042, "hvx_scatter", false, true),
        (0x2f24_c0c2, "hvx_scatter_add", true, true),
        (0x2f04_4600, "hvx_gather", true, false),
    ] {
        let words = if writes {
            vec![word]
        } else {
            vec![word, 0x2826_c022]
        };
        let v = packet(&words);
        let ops = v["smir"]["ops"].as_array().unwrap();
        let op = ops.iter().find(|op| op["opcode"] == opcode).unwrap();
        assert_eq!(op["kind"]["element_bytes"], 2);
        assert_eq!(op["kind"]["offset_bytes"], 4);
        assert_eq!(op["kind"]["offsets"].as_array().unwrap().len(), 2);
        assert_eq!(op["memory"]["reads"], reads);
        assert_eq!(op["memory"]["writes"], writes);
        assert_eq!(op["side_effects"], true);
        if !writes {
            let store = ops.iter().find(|op| op["opcode"] == "hvx_store").unwrap();
            assert_eq!(v["decoded_ops"][1]["vector_new_source"]["gather"], true);
            assert_eq!(store["kind"]["src"], op["kind"]["dst"]);
            assert_eq!(store["kind"]["mask"]["reg"], op["kind"]["valid"]);
            assert_eq!(store["kind"]["mask"]["sense"], true);
            assert!(!op["kind"]["mask"].is_null());
        }
    }
    let unpaired = packet(&[0x2f04_c001]);
    assert!(
        unpaired["smir"]["ops"]
            .as_array()
            .unwrap()
            .iter()
            .all(|op| op["memory"]["reads"] == false)
    );
}

#[test]
fn indexed_group_conflict_rejects_the_whole_packet() {
    for words in [
        &[0x2f04_4001u32, 0x2f24_c102][..],       // gather + scatter
        &[0x2f24_4182, 0x7800_c038],              // scatter not in slot zero
        &[0x2f04_4001, 0x2826_c002],              // ordinary store with gather
        &[0x9105_4000, 0x2f04_4001, 0x2826_c022], // extra memory slot
    ] {
        let value = packet(words);
        assert_eq!(
            value["packet_flags"]["warnings"][0], "invalid_hvx_indexed_packet",
            "{words:x?}"
        );
        assert_rejected(&value, "invalid HVX scatter/gather packet");
    }
}

#[test]
fn trap1_reports_service_register_and_solo_packet_constraints() {
    // LLVM 22 J2_trap1: implicit R0 on earlier machines, explicit Rx on V65+.
    for (word, reg, service) in [(0x5480_c10c, 0, 11), (0x549f_df1c, 31, 255)] {
        let little = packet(&[word]);
        let big = packet_endian(&[word], rax::config::Endianness::Big);
        for value in [little, big] {
            assert_eq!(value["decoded_ops"][0]["opcode"], "J2_trap1");
            assert_eq!(value["decoded_ops"][0]["fields"][0]["value"], reg);
            assert_eq!(value["decoded_ops"][0]["fields"][1]["value"], service);
            assert_eq!(value["control_flow"]["trap"], "trap1");
            assert_eq!(value["control_flow"]["register"], reg);
            assert_eq!(value["control_flow"]["immediate"], service);
            assert_eq!(value["smir"]["bytes_consumed"], 4, "{value}");
        }
    }
    for word in [0x5480_c10c, 0x5400_c000] {
        for words in [
            [0x7800_46e8, word],
            [word & !0x8000, 0x7800_c6e8],
            [0x0000_4000, word],
        ] {
            let value = packet(&words);
            assert_eq!(
                value["packet_flags"]["warnings"][0], "illegal_system_trap_packet",
                "{words:x?}"
            );
            assert_rejected(&value, "system trap must be the only packet word");
        }
    }
}

#[test]
fn trap0_preserves_the_split_cause_and_rejects_reserved_fields() {
    // LLVM 22 TableGen J2_trap0. All bits other than Ii and parse are fixed.
    for cause in 0..=255u32 {
        let word = 0x5400_c000 | ((cause & 0xf8) << 5) | ((cause & 7) << 2);
        let value = packet(&[word]);
        assert_eq!(value["control_flow"]["trap"], "trap0", "{word:08x}");
        assert_eq!(value["control_flow"]["immediate"], cause, "{word:08x}");
        assert_eq!(value["decoded_ops"][0]["fields"][0]["value"], cause);
        assert_eq!(value["smir"]["bytes_consumed"], 4);
    }
    for bit in [0, 1, 5, 6, 7, 13, 16, 17, 18, 19, 20, 21] {
        let value = packet(&[0x5400_d414 | (1 << bit)]);
        assert_eq!(
            value["packet_flags"]["warnings"][0], "reserved_trap_encoding",
            "bit {bit}"
        );
        assert_ne!(value["control_flow"]["trap"], "trap0");
    }
}

#[test]
fn compound_jump_fields_retain_bits_and_control_flow_names_the_real_gprs() {
    // PRM V68 Table 10-3. Raw field 0xd selects R21 here, while a
    // five-bit operand 0xd in a new-value jump still means R13.
    let compare = packet(&[0x1440_cd06]);
    assert_eq!(compare["control_flow"]["src1"], 0);
    assert_eq!(compare["control_flow"]["src2"], 21);
    let raw = compare["decoded_ops"][0]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["letter"] == "t")
        .unwrap();
    assert_eq!(raw["width"], 4);
    assert_eq!(raw["value"], 13);
    let nv = packet(&[0xb004_4025, 0x2002_ed06]);
    assert_eq!(nv["control_flow"]["new_value"], true);
    assert_eq!(nv["control_flow"]["src2"], 13);
    let transfer = packet(&[0x1708_cf04]); // r23=r16; jump .+8
    assert_eq!(transfer["control_flow"]["writes"], "r23 = Reg(16)");
    let immediate = packet(&[0x1608_ff04]); // r16=#63; jump .+8
    assert_eq!(immediate["control_flow"]["writes"], "r16 = Imm(63)");
}

#[test]
fn store_immediate_reports_extension_on_the_value_and_keeps_the_byte_offset() {
    // Linux v6.12 parse_early_param passes the callback as a stack argument.
    let words = [0x0c00_4083, 0x3c5d_e0ec];
    for endian in [
        rax::config::Endianness::Little,
        rax::config::Endianness::Big,
    ] {
        let value = packet_endian(&words, endian);
        let store = &value["decoded_ops"][1];
        assert_eq!(store["opcode"], "S4_storeiri_io");
        assert_eq!(store["used_ext"], true);
        let op = store["op"].as_str().unwrap();
        assert!(op.contains(&format!("value: {}", 0xc000_20ec_u32)), "{op}");
        assert!(op.contains("base: 29, offset: 4"), "{op}");
        assert_eq!(value["smir"]["bytes_consumed"], 8);
    }
}

#[test]
fn predicated_offsets_keep_the_extender_on_the_corresponding_memory_access() {
    for endian in [
        rax::config::Endianness::Little,
        rax::config::Endianness::Big,
    ] {
        let value = packet_endian(
            &[0x0fff_7fff, 0x458d_5e8f, 0x0fff_7fff, 0x458d_df1c],
            endian,
        );
        for (index, offset) in [(1, -12), (3, -8)] {
            let load = &value["decoded_ops"][index];
            assert_eq!(load["used_ext"], true);
            let op = load["op"].as_str().unwrap();
            assert!(op.contains(&format!("base: 13, offset: {offset} ")), "{op}");
        }
        assert_eq!(value["smir"]["bytes_consumed"], 16);
        let value = packet_endian(&[0xb005_4025, 0x0fff_7fff, 0x44a1_f2a0], endian);
        let store = &value["decoded_ops"][2];
        assert_eq!(store["used_ext"], true);
        let op = store["op"].as_str().unwrap();
        assert!(op.contains("base: 1, offset: -12 "), "{op}");
        assert_eq!(value["smir"]["bytes_consumed"], 12);
    }
}

#[test]
fn packet_with_a_predicate_data_read_and_new_store_lifts_in_full() {
    // Linux v6.12 calculate_node_totalpages. The mux sees old P0. The
    // store sees R2.new even though the same packet clears P0.
    let words = [0x6b60_4000, 0x7800_4032, 0x7396_4002, 0xa1a1_d200];
    for endian in [
        rax::config::Endianness::Little,
        rax::config::Endianness::Big,
    ] {
        let value = packet_endian(&words, endian);
        assert_eq!(value["smir"]["bytes_consumed"], 16);
        assert_eq!(value["decoded_ops"][2]["opcode"], "C2_muxri");
        assert_eq!(value["decoded_ops"][3]["opcode"], "S2_storerinew_io");
    }
}

#[test]
fn duplex_compare_supplies_the_guard_and_conditional_return_in_one_packet() {
    for endian in [
        rax::config::Endianness::Little,
        rax::config::Endianness::Big,
    ] {
        let value = packet_endian(&[0xfb20_6600, 0x5950_3fc6], endian);
        assert_eq!(value["smir"]["bytes_consumed"], 8);
        let flow = &value["control_flow"];
        assert_eq!(flow["kind"], "cond_indirect_branch");
        assert_eq!(flow["predicate"], 0);
        assert_eq!(flow["pred_new"], true);
        assert_eq!(flow["reg"], "r31");
        assert_eq!(flow["fallthrough"], "0x1008");
    }
    assert_rejected(&packet(&[0x4382_4001, 0x6220_c004]), "slot assignment");
}

#[path = "isa_oracle_hexagon_supervisor.rs"]
mod supervisor_registers;

#[test]
fn guest_registers_preserve_operand_bits_and_slot_limits() {
    for (word, opcode, operation, indices) in [
        (0x6822_c01e, "G4_tfrgcpp", "hexagon_guest_read", &[2, 3][..]),
        (0x6a21_c01f, "G4_tfrgcrr", "hexagon_guest_read", &[1]),
        (0x631e_c000, "G4_tfrgpcp", "hexagon_guest_write", &[0, 1]),
        (0x621f_c003, "G4_tfrgrcr", "hexagon_guest_write", &[3]),
    ] {
        for endian in [
            rax::config::Endianness::Little,
            rax::config::Endianness::Big,
        ] {
            let value = packet_endian(&[word], endian);
            let decoded = &value["decoded_ops"][0];
            assert_eq!(decoded["opcode"], opcode);
            assert_eq!(decoded["fields"][0]["value"], (word >> 16) & 31);
            assert_eq!(decoded["fields"][1]["value"], word & 31);
            assert_eq!(value["control_flow"]["kind"], "fallthrough");
            let ops = value["smir"]["ops"].as_array().unwrap();
            let found = ops
                .iter()
                .filter(|op| op["opcode"] == operation)
                .map(|op| {
                    assert_eq!(op["side_effects"], true);
                    op["kind"]["index"].as_u64().unwrap()
                })
                .collect::<Vec<_>>();
            assert_eq!(found, indices);
        }
    }
    let store = packet(&[0x6a23_4005, 0xa1a4_d200]);
    assert_eq!(store["decoded_ops"][1]["scalar_new_source"]["register"], 5);
    for words in [
        [0x6a20_4000, 0x6a21_c001],
        [0x6201_4001, 0x6822_c002],
        [0x7f00_4000, 0x6822_c000],
        [0x0000_4000, 0x6a20_c000],
        [0x6a20_4000, 0x6220_c004],
    ] {
        let value = packet(&words);
        assert_eq!(
            value["packet_flags"]["warnings"][0], "invalid_guest_register_packet",
            "{words:x?}"
        );
        assert_rejected(&value, "exclusive use of slot 3");
    }
    for word in [0x6821_c002, 0x6300_c003, 0x6202_c023, 0x6a20_e003] {
        let value = packet(&[word]);
        assert_eq!(
            value["packet_flags"]["warnings"][0],
            "reserved_guest_register_encoding"
        );
        assert_rejected(&value, "reserved G4 fields or odd register pair");
    }
}

#[test]
fn control_pairs_seed_and_publish_pointer_frame_and_count_registers() {
    use rax::oracle::{OracleSeed, decode_to_json_with_seed};
    for (word, regs, expected) in [
        (
            0x680e_c008u32,
            [
                ("r8", 0),
                ("r9", 0),
                ("upcyclelo", 0xffff_ffff),
                ("c15", 0xae12),
            ],
            [("r8", "0xffffffff"), ("r9", "0xae12")],
        ),
        (
            0x681e_c008u32,
            [
                ("r8", 0),
                ("r9", 0),
                ("c30", 0xbeda),
                ("utimerhi", 0x8000_0000),
            ],
            [("r8", "0xbeda"), ("r9", "0x80000000")],
        ),
        (
            0x6812_c008u32,
            [
                ("r8", 0),
                ("r9", 0),
                ("c18", 0xffff_ffff),
                ("c19", 0x7654_3210),
            ],
            [("r8", "0xffffffff"), ("r9", "0x76543210")],
        ),
        (
            0x6322_c012,
            [
                ("r2", 0x1234),
                ("r3", 0x7654_3210),
                ("pktcountlo", 0),
                ("pktcounthi", 0),
            ],
            [("pktcountlo", "0x1234"), ("pktcounthi", "0x76543210")],
        ),
        (
            0x6322_c010u32,
            [
                ("r2", 0x201b),
                ("r3", 0xfedc_ba98),
                ("framelimit", 0),
                ("framekey", 0),
            ],
            [("framelimit", "0x201b"), ("framekey", "0xfedcba98")],
        ),
        (
            0x6810_c008,
            [("r8", 0), ("r9", 0), ("c16", 0x201b), ("c17", 0xfedc_ba98)],
            [("r8", "0x201b"), ("r9", "0xfedcba98")],
        ),
        (
            0x6320_c00a,
            [
                ("r0", 0x1234_567f),
                ("r1", 0xffff_ffff),
                ("ugp", 0),
                ("gp", 0),
            ],
            [("ugp", "0x1234567f"), ("gp", "0xffffffc0")],
        ),
        (
            0x680a_c01e,
            [
                ("r30", 0),
                ("r31", 0),
                ("c10", 0xba98_765f),
                ("c11", 0x2040),
            ],
            [("r30", "0xba98765f"), ("r31", "0x2040")],
        ),
        (
            0x6804_c006,
            [("r6", 0), ("r7", 0), ("p3", 0x81), ("c5", 0x89ab_cdef)],
            [("r6", "0x81000000"), ("r7", "0x89abcdef")],
        ),
    ] {
        let v = decode_to_json_with_seed(
            &word.to_le_bytes(),
            &OracleOptions {
                isa: OracleIsa::Hexagon,
                pc: 0x1000,
                ..Default::default()
            },
            Some(&OracleSeed {
                regs: regs.map(|(k, n)| (k.to_owned(), n)).into(),
                ..Default::default()
            }),
        )
        .unwrap();
        for (reg, value) in expected {
            assert_eq!(
                v["side_effects"]["changed_regs"][reg]["after"], value,
                "{v}"
            );
        }
    }
    assert_rejected(
        &packet(&[0x6320_4004, 0x4382_c001]),
        "packed predicate control write is not a .new producer",
    );
}

#[test]
fn invalid_system_groups_never_publish_partial_packet_ir() {
    use rax::config::Endianness;
    for endian in [Endianness::Little, Endianness::Big] {
        for (words, warning, reason) in [
            (
                [0xa181_4200, 0x57c0_c002],
                "illegal_solo_packet",
                "must execute alone",
            ),
            (
                [0xf305_4406, 0xa800_c000],
                "illegal_solo_packet",
                "must execute alone",
            ),
            (
                [0xeb02_4306, 0xa601_c200],
                "illegal_prefetch_packet",
                "L2 prefetch",
            ),
            (
                [0x9181_4006, 0xa0c1_c000],
                "illegal_cache_packet",
                "data cache",
            ),
            (
                [0x9201_4800, 0xf305_c406],
                "illegal_acquire_packet",
                "load-acquire",
            ),
            (
                [0x6224_4008, 0xeb02_c306],
                "illegal_usr_fp_packet",
                "USR write",
            ),
            (
                [0xeb02_4306, 0x6324_c008],
                "illegal_usr_fp_packet",
                "USR write",
            ),
        ] {
            let value = packet_endian(&words, endian);
            assert_rejected(&value, reason);
            assert_eq!(
                value["packet_flags"]["warnings"][0], warning,
                "{words:08x?}"
            );
        }
        // sfmake constructs bits and does not issue on the FP unit.
        for words in [[0xd600_4006, 0xa601_c200], [0x6224_4008, 0xd600_c006]] {
            let value = packet_endian(&words, endian);
            assert_eq!(value["smir"]["bytes_consumed"], 8, "{words:08x?}");
        }
    }
}

#[test]
fn isync_publishes_a_single_instruction_fence_at_the_packet_boundary() {
    for endian in [
        rax::config::Endianness::Little,
        rax::config::Endianness::Big,
    ] {
        let value = packet_endian(&[0x57c0_c002], endian);
        let ops = value["smir"]["ops"].as_array().unwrap();
        let fences: Vec<_> = ops.iter().filter(|op| op["opcode"] == "fence").collect();
        assert_eq!(fences.len(), 1, "{ops:?}");
        assert_eq!(fences[0]["kind"]["kind"], "ISync", "{ops:?}");
        assert_eq!(fences[0]["side_effects"], true);
        assert_eq!(ops.first().unwrap()["opcode"], "hexagon_packet_begin");
        assert_eq!(ops.last().unwrap()["opcode"], "hexagon_packet_commit");
    }
}

#[test]
fn brkpt_is_a_conditional_debug_effect_with_fallthrough() {
    for word in [0x6c20_c000, 0x6c3f_ff1f] {
        let value = packet(&[word]);
        assert_eq!(value["decoded_ops"][0]["opcode"], "Y2_break");
        assert_eq!(value["control_flow"]["kind"], "fallthrough");
        assert_eq!(value["decoded_ops"][0]["control_flow"]["next_pc"], "0x1004");
        let operations = value["smir"]["ops"].as_array().unwrap();
        assert_eq!(operations.len(), 3);
        assert_eq!(operations[1]["opcode"], "hexagon_break");
        assert_eq!(operations[1]["side_effects"], true);
        assert_eq!(operations[1]["writes"], serde_json::json!([]));
    }
    for packet_words in [[0x6c20_4000, 0xb000_c020], [0x9181_4006, 0x6c20_c000]] {
        assert_rejected(&packet(&packet_words), "must execute alone");
    }
}

#[test]
fn trace_reports_the_register_sources_and_rejects_reserved_combinations() {
    for endian in [
        rax::config::Endianness::Little,
        rax::config::Endianness::Big,
    ] {
        for (word, opcode, sources) in [
            (0x6242_c000, "Y4_trace", vec!["r2"]),
            (0x6242_c020, "Y6_diag", vec!["r2"]),
            (0x6242_c440, "Y6_diag0", vec!["r2", "r3", "r4", "r5"]),
            (0x6242_c460, "Y6_diag1", vec!["r2", "r3", "r4", "r5"]),
        ] {
            let value = packet_endian(&[word], endian);
            assert_eq!(value["decoded_ops"][0]["opcode"], opcode);
            assert_eq!(value["control_flow"]["kind"], "fallthrough");
            let ops = value["smir"]["ops"].as_array().unwrap();
            assert_eq!(ops.len(), 3);
            let op = &ops[1];
            assert_eq!(op["opcode"], "hexagon_trace");
            assert_eq!(op["kind"]["instruction"], opcode);
            assert_eq!(op["kind"]["sources"], serde_json::json!(sources));
            assert_eq!(op["writes"], serde_json::json!([]));
            assert_eq!(op["side_effects"], true);
        }
        for word in [0x6243_c440, 0x6242_c540, 0x6242_c080] {
            let value = packet_endian(&[word], endian);
            assert_rejected(&value, "reserved trace");
            assert_eq!(
                value["packet_flags"]["warnings"][0],
                "reserved_trace_encoding"
            );
        }
        for words in [
            [0x6242_4000, 0x9181_c006],
            [0x9181_4006, 0x6242_c020],
            [0x6242_4020, 0x6242_c440],
        ] {
            let value = packet_endian(&words, endian);
            assert_rejected(&value, "trace packet grouping");
            assert_eq!(value["packet_flags"]["warnings"][0], "illegal_trace_packet");
        }
    }
}

#[test]
fn frame_guard_is_observable_and_profile_and_pair_errors_reject_the_whole_packet() {
    let value = packet(&[0xa09d_c002]);
    let ops = value["smir"]["ops"].as_array().unwrap();
    let store = ops.iter().position(|op| op["opcode"] == "store").unwrap();
    let check = ops
        .iter()
        .position(|op| op["opcode"] == "hexagon_check_frame")
        .unwrap();
    assert!(check > store);
    assert_eq!(ops[check]["side_effects"], true);
    assert_eq!(ops[check]["writes"], serde_json::json!([]));
    let value = decode_to_json(
        &0x6810_c008u32.to_le_bytes(),
        &OracleOptions {
            isa: OracleIsa::Hexagon,
            pc: 0x1000,
            hexagon_isa: rax::config::HexagonIsa::V60,
            ..Default::default()
        },
    )
    .unwrap();
    assert_rejected(&value, "FRAMELIMIT and FRAMEKEY");
    assert_eq!(
        value["packet_flags"]["warnings"][0],
        "unsupported_hexagon_revision"
    );
    for word in [0x901e_c01f, 0x9601_c003, 0x9601_d009, 0x9601_d809] {
        let v = packet(&[0xb006_4026, word]);
        assert_rejected(&v, "odd Hexagon frame destination pair");
        assert_eq!(v["packet_flags"]["warnings"][0], "reserved_frame_pair");
    }
}

#[test]
fn packet_count_halves_are_observable_and_bad_transfers_have_no_partial_ir() {
    let v = packet(&[0x6322_c012]);
    let commit = v["smir"]["ops"].as_array().unwrap().last().unwrap();
    assert_eq!(commit["writes"][0]["name"], "pktcountlo");
    assert_eq!(commit["writes"][1]["name"], "pktcounthi");
    let writes: Vec<_> = v["smir"]["ops"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|op| op["opcode"] == "hexagon_write_packet_count")
        .collect();
    assert_eq!(writes.len(), 2);
    for (i, w) in writes.into_iter().enumerate() {
        assert_eq!(w["side_effects"], true);
        assert_eq!(w["kind"]["high"], i == 1, "{w}");
    }
    for words in [
        [0x6223_4012, 0x6224_c013],
        [0x6223_4012, 0x6a12_c007],
        [0x7f00_4000, 0x6812_c008],
    ] {
        let v = packet(&words);
        assert_rejected(&v, "PKTCOUNT transfer");
        assert_eq!(
            v["packet_flags"]["warnings"][0],
            "illegal_packet_counter_group"
        );
    }
    let v = decode_to_json(
        &0x6812_c008u32.to_le_bytes(),
        &OracleOptions {
            isa: OracleIsa::Hexagon,
            pc: 0x1000,
            hexagon_isa: rax::config::HexagonIsa::V60,
            ..Default::default()
        },
    )
    .unwrap();
    assert_rejected(&v, "PKTCOUNT requires V62");
    assert_eq!(
        v["packet_flags"]["warnings"][0],
        "unsupported_hexagon_revision"
    );
}

#[test]
fn clock_profiles_report_only_implemented_counters_and_reject_unavailable_transfers() {
    use rax::config::HexagonIsa::*;
    let analyze = |isa, word: u32| {
        decode_to_json(
            &word.to_le_bytes(),
            &OracleOptions {
                isa: OracleIsa::Hexagon,
                pc: 0x1000,
                hexagon_isa: isa,
                ..Default::default()
            },
        )
        .unwrap()
    };
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        let v = analyze(isa, 0x7f00_c000);
        let commit = v["smir"]["ops"].as_array().unwrap().last().unwrap();
        let names = commit["writes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["name"].as_str().unwrap())
            .collect::<Vec<_>>();
        let has_cycle = !matches!(isa, V4 | V5);
        let has_timer = !matches!(isa, V4 | V5 | V55 | V60);
        for name in ["upcyclelo", "upcyclehi"] {
            assert_eq!(names.contains(&name), has_cycle);
        }
        for name in ["utimerlo", "utimerhi"] {
            assert_eq!(names.contains(&name), has_timer);
        }
        for (word, valid, err) in [
            (0x680e_c008, has_cycle, "UPCYCLE requires V55"),
            (0x681e_c00a, has_timer, "UTIMER requires V62"),
        ] {
            let v = analyze(isa, word);
            if valid {
                assert_eq!(v["smir"]["bytes_consumed"], 4);
            } else {
                assert_rejected(&v, err);
                assert_eq!(
                    v["packet_flags"]["warnings"][0],
                    "unsupported_hexagon_revision"
                );
            }
        }
    }
    for last in [0x681e_c00a, 0x680e_c008, 0x6223_c00f, 0x6322_c01e] {
        let v = packet(&[0x7f00_4000, last]);
        assert_rejected(&v, "requires Hexagon slot 3");
        assert_eq!(
            v["packet_flags"]["warnings"][0],
            "illegal_packet_counter_group"
        );
    }
}

#[test]
fn whole_usr_write_and_field_writer_have_a_specific_packet_warning() {
    for transfer in [0x6224_c008, 0x6324_c008] {
        for writer in [0xf643_c702, 0x6900_c003, 0x69a0_c003] {
            for [first, last] in [[writer, transfer], [transfer, writer]] {
                let value = packet(&[first & !0x8000, last]);
                assert_rejected(&value, "USR field writer");
                assert_eq!(
                    value["packet_flags"]["warnings"][0],
                    "illegal_usr_field_packet"
                );
            }
        }
    }
}
