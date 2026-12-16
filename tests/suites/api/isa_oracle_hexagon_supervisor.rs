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

#[test]
fn monitor_cache_and_physical_access_report_exact_operands_and_effects() {
    for (word, tag, access) in [
        (0xa21f_ffff, "Y2_dckill", false),
        (0x56df_d7ff, "Y2_ickill", false),
        (0xa83f_e3ff, "Y2_l2kill", false),
        (0x921f_fe9d, "L4_loadw_phys", true),
    ] {
        for endian in [Endianness::Little, Endianness::Big] {
            let value = packet_endian(&[word], endian);
            let d = &value["decoded_ops"][0];
            assert_eq!(d["opcode"], tag, "{word:08x}");
            let fields = d["fields"].as_array().unwrap();
            assert_eq!(fields.len(), if access { 3 } else { 0 });
            if access {
                for (field, (letter, n)) in fields.iter().zip([("s", 31), ("t", 30), ("d", 29)]) {
                    assert_eq!(field["letter"], letter);
                    assert_eq!(field["value"], n);
                }
            }
            let ops = value["smir"]["ops"].as_array().unwrap();
            let name = if access {
                "hexagon_physical_load"
            } else {
                "hexagon_invalidate"
            };
            let op = ops.iter().find(|op| op["opcode"] == name).unwrap();
            assert_eq!(op["memory"]["reads"], access);
            assert_eq!(op["memory"]["writes"], false);
            assert_eq!(op["side_effects"], true);
            assert_eq!(op["writes"].as_array().unwrap().len(), usize::from(access));
        }
        let value = packet(&[0x7f00_4000, word]);
        assert_rejected(&value, "must execute alone");
    }
}

#[test]
fn tlb_commands_validate_pairs_and_report_all_gpr_dependencies() {
    for (word, tag, fields, writers) in [
        (0x6c1e_dfff, "Y2_tlbw", 2, 0),
        (0x6c5f_fffe, "Y2_tlbr", 2, 2),
        (0x6c9f_ffff, "Y2_tlbp", 2, 1),
        (0x6cbf_ffff, "Y5_tlbasidi", 1, 0),
        (0x6cde_dfff, "Y5_ctlbw", 3, 1),
        (0x6cfe_ffff, "Y5_tlboc", 2, 1),
        (0x6c3f_ff3f, "Y2_tlblock", 0, 0),
        (0x6c3f_ff5f, "Y2_tlbunlock", 0, 0),
        (0x6c3f_ff7f, "Y2_k0lock", 0, 0),
        (0x6c3f_ff9f, "Y2_k0unlock", 0, 0),
    ] {
        for endian in [Endianness::Little, Endianness::Big] {
            let value = packet_endian(&[word], endian);
            let d = &value["decoded_ops"][0];
            assert_eq!(d["opcode"], tag, "{word:08x}");
            assert_eq!(d["fields"].as_array().unwrap().len(), fields);
            let op = value["smir"]["ops"]
                .as_array()
                .unwrap()
                .iter()
                .find(|op| op["opcode"] == "hexagon_tlb")
                .unwrap();
            assert_eq!(op["kind"]["command"], tag);
            assert_eq!(op["writes"].as_array().unwrap().len(), writers);
            assert_eq!(op["side_effects"], true);
            assert_eq!(op["memory"]["reads"], false);
            assert_eq!(op["memory"]["writes"], false);
        }
        let value = packet(&[word & !(1 << 15), 0x7f00_c000]);
        assert_rejected(&value, "must execute alone");
    }
    for word in [0x6c01_c200, 0x6c40_c01f, 0x6cc1_c602, 0x6cff_c000] {
        assert_rejected(&packet(&[word]), "odd supervisor register pair");
    }
}

#[test]
fn interrupt_sources_effects_and_legal_companions_are_explicit() {
    for (word, opcode, index, dst, predicate, write) in [
        (0x641f_c000, "Y2_swi", 101, None, None, true),
        (0x641f_c020, "Y2_cswi", 101, None, None, true),
        (0x641f_c060, "Y2_ciad", 102, None, None, true),
        (0x649f_c060, "Y4_siad", 102, None, None, true),
        (0x641f_c040, "Y2_iassignw", 10, None, None, true),
        (0x667f_c01d, "Y2_iassignr", 10, Some(29), None, false),
        (0x661f_c01d, "Y2_getimask", 10, Some(29), None, false),
        (0x649f_c300, "Y2_setimask", 10, None, Some(3), true),
    ] {
        for endian in [Endianness::Little, Endianness::Big] {
            let v = packet_endian(&[word], endian);
            let d = &v["decoded_ops"][0];
            assert_eq!(d["opcode"], opcode);
            let fields = d["fields"].as_array().unwrap();
            assert_eq!(fields[0]["value"], 31);
            assert_eq!(
                fields.len(),
                1 + usize::from(dst.is_some() || predicate.is_some())
            );
            if let Some(value) = dst.or(predicate) {
                assert_eq!(fields[1]["value"], value);
                assert_eq!(fields[1]["width"], if dst.is_some() { 5 } else { 2 });
            }
            let ops = v["smir"]["ops"].as_array().unwrap();
            let accesses: Vec<_> = ops
                .iter()
                .filter(|o| {
                    matches!(
                        o["opcode"].as_str(),
                        Some(
                            "hexagon_supervisor_read"
                                | "hexagon_supervisor_write"
                                | "hexagon_interrupt_write"
                        )
                    )
                })
                .collect();
            let lanes = if index == 10 { 6 } else { 1 };
            assert_eq!(accesses.len(), lanes * (1 + usize::from(write)), "{opcode}");
            for (i, access) in accesses.into_iter().enumerate() {
                if index == 10 {
                    assert_eq!(access["kind"]["thread"], i / (1 + usize::from(write)));
                } else {
                    assert!(access["kind"].get("thread").is_none());
                }
                assert_eq!(access["kind"]["index"], index);
                assert_eq!(access["side_effects"], true);
            }
        }
        let v = packet(&[word & !0x8000, 0x9181_c006]);
        assert!(
            v["packet_flags"]["warnings"]
                .as_array()
                .unwrap()
                .iter()
                .any(|w| w == "illegal_interrupt_packet_group"),
            "{opcode}"
        );
    }
}

#[test]
fn rte_uses_elr_and_occupies_the_exclusive_control_slot() {
    for endian in [Endianness::Little, Endianness::Big] {
        let v = packet_endian(&[0x6e86_4007, 0x57e0_c000], endian);
        let d = &v["decoded_ops"][1];
        assert_eq!(d["opcode"], "J2_rte");
        assert_eq!(d["control_flow"]["kind"], "return");
        assert_eq!(d["control_flow"]["reg"], "elr");
        let ops = v["smir"]["ops"].as_array().unwrap();
        assert_eq!(
            ops.iter()
                .filter(|op| op["opcode"] == "hexagon_rte" && op["kind"]["index"] == 3)
                .count(),
            1,
            "{ops:?}"
        );
    }
    assert_rejected(&packet(&[0x57e0_4000, 0x57e0_c000]), "control-flow");
    assert_rejected(&packet(&[0x57e0_4000, 0x5800_c000]), "control-flow");
}

#[test]
fn icinva_uses_a_gpr_and_has_no_data_access_or_result() {
    for word in [0x56c0_c000, 0x56df_c7ff] {
        for endian in [Endianness::Little, Endianness::Big] {
            let value = packet_endian(&[word], endian);
            let decoded = &value["decoded_ops"][0];
            assert_eq!(decoded["opcode"], "Y2_icinva");
            assert_eq!(decoded["fields"][0]["value"], (word >> 16) & 31);
            let op = value["smir"]["ops"]
                .as_array()
                .unwrap()
                .iter()
                .find(|op| op["opcode"] == "hexagon_icinva")
                .unwrap();
            assert_eq!(op["kind"]["set_mask"], 0xfe0);
            assert_eq!(op["kind"]["miss_cause"], 0x62);
            assert_eq!(
                op["kind"]["base"]["name"],
                format!("r{}", (word >> 16) & 31)
            );
            assert_eq!(op["writes"].as_array().unwrap().len(), 0);
            assert_eq!(op["memory"]["reads"], false);
            assert_eq!(op["memory"]["writes"], false);
            assert_eq!(op["side_effects"], true);
        }
        assert_rejected(&packet(&[0x7f00_4000, word]), "must execute alone");
    }
}

#[test]
fn instruction_array_fields_preserve_ignored_bits_and_do_not_access_ram() {
    for (word, tag, output, input) in [
        (0x55ff_fffe, "Y2_ictagr", true, false),
        (0x55bf_fffe, "Y2_icdatar", true, false),
        (0x55df_deff, "Y2_ictagw", false, true),
        (0x55df_feff, "Y2_icdataw", false, true),
        (0x56df_cfff, "Y2_icinvidx", false, false),
    ] {
        for endian in [Endianness::Little, Endianness::Big] {
            let value = packet_endian(&[word], endian);
            let d = &value["decoded_ops"][0];
            assert_eq!(d["opcode"], tag, "{word:08x}");
            let fields = d["fields"].as_array().unwrap();
            assert_eq!(fields.len(), 1 + usize::from(output || input));
            assert_eq!(fields[0]["value"], 31);
            if input || output {
                assert_eq!(fields[1]["value"], 30);
                assert_eq!(fields[1]["letter"], if output { "d" } else { "t" });
            }
            let op = value["smir"]["ops"]
                .as_array()
                .unwrap()
                .iter()
                .find(|o| o["opcode"] == "hexagon_icache_index")
                .unwrap();
            assert_eq!(op["kind"]["command"], tag);
            assert_eq!(op["kind"]["index"]["name"], "r31");
            assert_eq!(op["writes"].as_array().unwrap().len(), usize::from(output));
            assert_eq!(op["kind"]["value"].is_object(), input);
            assert_eq!(op["kind"]["dst"].is_object(), output);
            assert_eq!(op["memory"]["reads"], false);
            assert_eq!(op["memory"]["writes"], false);
            assert_eq!(op["side_effects"], true);
        }
        assert_rejected(
            &packet(&[word & !0x8000, 0x7f00_c000]),
            "must execute alone",
        );
    }
}

#[test]
fn setprio_names_the_predicate_and_changes_only_the_thread_id_register() {
    for endian in [Endianness::Little, Endianness::Big] {
        for pt in 0..4 {
            let value = packet_endian(&[0x649f_fc3f | pt << 8], endian);
            let d = &value["decoded_ops"][0];
            assert_eq!(d["opcode"], "Y2_setprio");
            assert_eq!(d["fields"][0]["value"], 31);
            assert_eq!(d["fields"][1]["value"], pt);
            assert_eq!(d["fields"][1]["bits"], serde_json::json!([9, 8]));
            let ops = value["smir"]["ops"].as_array().unwrap();
            for name in ["hexagon_supervisor_read", "hexagon_supervisor_write"] {
                let mut selected = ops.iter().filter(|o| o["opcode"] == name);
                for id in 0..6 {
                    let access = &selected.next().unwrap()["kind"];
                    assert_eq!(access["index"], 2);
                    assert_eq!(access["thread"], id);
                }
                assert!(selected.next().is_none());
            }
        }
    }
}

#[test]
fn thread_system_operations_keep_encoded_rs_separate_from_live_sources() {
    for (word, command, masked) in [
        (0x647f_c000, "Y2_stop", false),
        (0x647f_c020, "Y2_start", true),
        (0x647f_c040, "Y4_nmi", true),
        (0x645f_c000, "Y2_wait", false),
        (0x645f_c020, "Y2_resume", true),
    ] {
        for endian in [Endianness::Little, Endianness::Big] {
            let value = packet_endian(&[word | 0x3f1f], endian);
            let d = &value["decoded_ops"][0];
            assert_eq!(d["opcode"], command);
            assert_eq!(d["fields"][0]["value"], 31);
            let op = value["smir"]["ops"]
                .as_array()
                .unwrap()
                .iter()
                .find(|o| o["opcode"] == "hexagon_thread")
                .unwrap();
            assert_eq!(op["kind"]["command"], command);
            assert_eq!(!op["kind"]["thread_mask"].is_null(), masked);
            assert_eq!(op["side_effects"], true);
        }
    }
}

#[test]
fn data_and_unified_tag_ports_report_operands_and_issue_groups() {
    for (word, opcode, read, write) in [
        (0xa41f_c400, "Y2_dctagw", false, true),
        (0xa43f_c004, "Y2_dctagr", true, false),
        (0xa23f_c000, "Y2_dccleanidx", false, false),
        (0xa25f_c000, "Y2_dcinvidx", false, false),
        (0xa27f_c000, "Y2_dccleaninvidx", false, false),
        (0xa45f_c400, "Y4_l2tagw", false, true),
        (0xa47f_c004, "Y4_l2tagr", true, false),
        (0xa63f_c000, "Y5_l2cleanidx", false, false),
        (0xa65f_c000, "Y5_l2invidx", false, false),
        (0xa87f_c000, "Y2_l2cleaninvidx", false, false),
    ] {
        for endian in [Endianness::Little, Endianness::Big] {
            let value = packet_endian(&[word], endian);
            let d = &value["decoded_ops"][0];
            assert_eq!(d["opcode"], opcode);
            let fields = d["fields"].as_array().unwrap();
            assert_eq!(fields.len(), 1 + usize::from(read || write));
            assert_eq!(fields[0]["value"], 31);
            if read || write {
                assert_eq!(fields[1]["value"], 4);
            }
            let op = value["smir"]["ops"]
                .as_array()
                .unwrap()
                .iter()
                .find(|op| op["opcode"] == "hexagon_cache_tag")
                .unwrap();
            assert_eq!(op["kind"]["command"], opcode);
            assert_eq!(op["side_effects"], true);
            assert_eq!(op["writes"].as_array().unwrap().len(), usize::from(read));
            assert_eq!(!op["kind"]["value"].is_null(), write);
            assert_eq!(op["memory"]["reads"], false);
            assert_eq!(op["memory"]["writes"], false);
        }
        let alu = packet(&[0x7800_4024, word]);
        if write {
            assert_rejected(&alu, "must execute alone");
        } else {
            assert_eq!(alu["decoded_ops"][1]["opcode"], opcode);
        }
        assert_rejected(
            &packet(&[0x9181_4001, word]),
            if write {
                "must execute alone"
            } else {
                "data cache packet grouping"
            },
        );
    }
}

#[test]
fn global_l2_reports_both_physical_page_inputs_and_rejects_odd_pairs() {
    for (word, opcode, ranged) in [
        (0xa83f_ebff, "Y5_l2gunlock", false),
        (0xa83f_f3ff, "Y5_l2gclean", false),
        (0xa83f_fbff, "Y5_l2gcleaninv", false),
        (0xa6bf_feff, "Y6_l2gcleanpa", true),
        (0xa6df_feff, "Y6_l2gcleaninvpa", true),
    ] {
        for endian in [Endianness::Little, Endianness::Big] {
            let value = packet_endian(&[word], endian);
            let d = &value["decoded_ops"][0];
            assert_eq!(d["opcode"], opcode);
            let fields = d["fields"].as_array().unwrap();
            assert_eq!(fields.len(), usize::from(ranged));
            if ranged {
                assert_eq!(fields[0]["value"], 30);
            }
            let op = value["smir"]["ops"]
                .as_array()
                .unwrap()
                .iter()
                .find(|o| o["opcode"] == "hexagon_l2_global")
                .unwrap();
            assert_eq!(op["kind"]["command"], opcode);
            assert_eq!(op["side_effects"], true);
            assert_eq!(op["writes"].as_array().unwrap().len(), 0);
            if ranged {
                assert_eq!(op["kind"]["page_mask"]["name"], "r30");
                assert_eq!(op["kind"]["page_match"]["name"], "r31");
            }
            assert_eq!(!op["kind"]["page_mask"].is_null(), ranged);
            assert_eq!(!op["kind"]["page_match"].is_null(), ranged);
            assert_eq!(op["memory"]["reads"], false);
            assert_eq!(op["memory"]["writes"], false);
        }
        if ranged {
            assert_rejected(&packet(&[word | 0x100]), "odd supervisor register pair");
        }
        assert_rejected(&packet(&[0x7800_4021, word]), "must execute alone");
    }
}

#[test]
fn l2_address_names_the_late_predicate_and_rejects_illegal_dependencies() {
    for p in 0..4 {
        for endian in [Endianness::Little, Endianness::Big] {
            for (word, lock) in [(0xa0ff_fffc | p, true), (0xa67f_fffc | p, false)] {
                let value = packet_endian(&[word], endian);
                let d = &value["decoded_ops"][0];
                assert_eq!(
                    d["opcode"],
                    if lock { "Y5_l2locka" } else { "Y5_l2unlocka" }
                );
                assert_eq!(d["fields"][0]["value"], 31);
                assert_eq!(d["fields"].as_array().unwrap().len(), 1 + usize::from(lock));
                if lock {
                    assert_eq!(d["fields"][1]["value"], p);
                }
                let op = value["smir"]["ops"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|o| o["opcode"] == "hexagon_l2_address")
                    .unwrap();
                assert_eq!(op["kind"]["base"]["name"], "r31");
                assert_eq!(op["kind"]["late_predicate"], lock);
                assert_eq!(op["side_effects"], true);
                assert_eq!(op["writes"].as_array().unwrap().len(), usize::from(lock));
                if lock {
                    assert_eq!(op["writes"][0]["name"], format!("p{p}"));
                    assert_eq!(op["kind"]["predicate"], op["writes"][0]);
                }
            }
        }
    }
    let lock = 0xa0e8_e001;
    assert_rejected(&packet(&[0x7e20_6029, lock]), "ineligible Hexagon .new");
    assert_rejected(
        &packet(&[0xf207_4801, lock]),
        "conflicting Hexagon predicate",
    );
    assert_rejected(&packet(&[0xeb01_4203, lock]), "data cache packet grouping");
    assert_eq!(
        packet(&[0xf207_4802, lock])["decoded_ops"][1]["opcode"],
        "Y5_l2locka"
    );
}

#[test]
fn dma_configuration_has_exact_operands_and_sync_side_effects() {
    for (word, opcode, s, t, d) in [
        (0xa81f_ffa4, "Y6_dmcfgrd", true, false, true),
        (0xa81f_e4df, "Y6_dmcfgwr", true, true, false),
        (0xa81f_fee4, "Y6_dmsyncht", false, false, true),
        (0xa81f_ffe4, "Y6_dmtlbsynch", false, false, true),
    ] {
        for endian in [Endianness::Little, Endianness::Big] {
            let value = packet_endian(&[word], endian);
            let decoded = &value["decoded_ops"][0];
            assert_eq!(decoded["opcode"], opcode, "{word:x}");
            let fields = decoded["fields"].as_array().unwrap();
            assert_eq!(fields.len(), if s { 2 } else { 1 });
            if s {
                assert_eq!(fields[0]["value"], 31);
            }
            assert_eq!(fields.last().unwrap()["value"], 4);
            let op = value["smir"]["ops"]
                .as_array()
                .unwrap()
                .iter()
                .find(|o| o["opcode"] == "hexagon_dma")
                .unwrap();
            let kind = &op["kind"];
            assert_eq!(kind["command"], opcode);
            assert_eq!(kind["synchronizes"], !s);
            assert_eq!(op["side_effects"], true);
            assert_eq!(op["writes"].as_array().unwrap().len(), usize::from(d));
            assert_eq!(!kind["first"].is_null(), s);
            assert_eq!(!kind["second"].is_null(), t);
            assert_eq!(!kind["dst"].is_null(), d);
        }
        assert_rejected(&packet(&[0x7800_4021, word]), "must execute alone");
    }
}

#[test]
fn dma_user_opcodes_report_operand_shapes_and_memory_effects() {
    for (word, opcode, s, t, d) in [
        (0xa61f_ff3f, "Y6_dmstart", true, false, false),
        (0xa61f_e45f, "Y6_dmlink", true, true, false),
        (0xa61f_ff9f, "Y6_dmresume", true, false, false),
        (0xa81f_ff24, "Y6_dmwait", false, false, true),
        (0xa81f_ff44, "Y6_dmpoll", false, false, true),
        (0xa81f_ff64, "Y6_dmpause", false, false, true),
    ] {
        for endian in [Endianness::Little, Endianness::Big] {
            let value = packet_endian(&[word], endian);
            let decoded = &value["decoded_ops"][0];
            assert_eq!(decoded["opcode"], opcode, "{word:x}");
            let fields = decoded["fields"].as_array().unwrap();
            assert_eq!(fields.len(), 1 + usize::from(t));
            assert_eq!(fields[0]["value"], if s { 31 } else { 4 });
            if t {
                assert_eq!(fields[1]["value"], 4);
            }
            let op = value["smir"]["ops"]
                .as_array()
                .unwrap()
                .iter()
                .find(|o| o["opcode"] == "hexagon_dma")
                .unwrap();
            let kind = &op["kind"];
            assert_eq!(kind["command"], opcode);
            assert_eq!(kind["synchronizes"], opcode == "Y6_dmwait");
            assert_eq!(kind["monitor_only"], false);
            assert_eq!(op["side_effects"], true);
            assert_eq!(op["memory"]["reads"], true);
            assert_eq!(op["memory"]["writes"], true);
            assert_eq!(!kind["first"].is_null(), s);
            assert_eq!(!kind["second"].is_null(), t);
            assert_eq!(!kind["dst"].is_null(), d);
        }
        assert_rejected(&packet(&[0x7800_4021, word]), "must execute alone");
    }
}
