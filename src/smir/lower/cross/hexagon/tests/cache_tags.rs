use super::*;
use crate::isa::hexagon::decode::{
    SystemOperation, TagAction::*, TagArray::*, TagCommand, TagOperation,
};

#[test]
fn indexed_data_and_l2_ports_reject_malformed_or_unproven_peers() {
    for array in [Data, L2] {
        for action in [Read, Write, Clean, Invalidate, CleanInvalidate] {
            for index in [r(31), r(32), VReg::imm(0)] {
                for dst in [None, Some(r(5)), Some(r(32))] {
                    for value in [None, Some(r(7)), Some(arch(HexagonReg::P(0)))] {
                        let op = K::HexagonSystem(SystemOperation::CacheTag(TagOperation {
                            command: TagCommand { array, action },
                            index,
                            value,
                            dst,
                        }));
                        let ok = index == r(31)
                            && dst == (action == Read).then_some(r(5))
                            && value == (action == Write).then_some(r(7));
                        let ops = packet([op.clone()]);
                        assert!(!op.is_jit_safe());
                        assert!(!ops[1].is_jit_safe());
                        assert!(op.has_side_effects());
                        assert_eq!(
                            lower_both(&ops, Profile::CycleAndTimer).is_some(),
                            ok,
                            "{op:?}"
                        );
                        assert!(lower_both(&packet([add(), op]), Profile::CycleAndTimer).is_none());
                    }
                }
            }
        }
    }
}

#[test]
fn cache_group_admission_checks_the_encoded_packet_and_exact_operands() {
    let op = K::HexagonSystem(SystemOperation::CacheTag(TagOperation {
        command: TagCommand {
            array: Data,
            action: Read,
        },
        index: r(4),
        value: None,
        dst: Some(r(2)),
    }));
    for (first, last, tail, ok) in [
        (0x7800_4024, 0xa424_c002, 0, true),
        (0x7800_4024, 0xa424_c003, 0, false), // Different result
        (0x7800_4024, 0xa425_c002, 0, false), // Different selector
        (0x7800_4024, 0xa464_c002, 0, false), // Other cache
        (0x7800_4024, 0xa424_c002, 1, false),
        (0x7800_c024, 0xa424_c002, 0, false), // Two packets
        (0x9181_4001, 0xa424_c002, 0, false), // Memory peer
        (0x6e80_4001, 0xa424_c002, 0, false), // S transfer peer
    ] {
        let mut ops = packet([
            K::Mov {
                dst: r(4),
                src: SrcOperand::Imm(1),
                width: W32,
            },
            op.clone(),
        ]);
        ops[2].guest_pc = 0x1004;
        ops[3].guest_pc = 0x1004;
        ops[3].kind = K::HexagonEncodedCommit {
            isa: HexagonIsa::V68,
            words: [first, last, tail, 0],
        };
        assert_eq!(
            lower_both(&ops, Profile::CycleAndTimer).is_some(),
            ok,
            "{first:x} {last:x}"
        );
        ops[1].kind = K::HexagonBreak;
        assert!(lower_both(&ops, Profile::CycleAndTimer).is_none());
    }
}

#[test]
fn global_l2_ranges_require_an_encoded_pair_and_solo_packet() {
    use crate::isa::hexagon::decode::L2GlobalCommand as Command;
    for command in [Command::Unlock, Command::Clean, Command::CleanInvalidate] {
        for (pages, ok) in [
            (None, true),
            (Some([r(30), r(31)]), command != Command::Unlock),
            (Some([r(1), r(2)]), false),
            (Some([r(0), r(3)]), false),
            (Some([r(32), r(33)]), false),
            (Some([VReg::imm(0), r(1)]), false),
            (Some([r(30), arch(HexagonReg::P(0))]), false),
        ] {
            let op = K::HexagonSystem(SystemOperation::L2Global { command, pages });
            let ops = packet([op.clone()]);
            assert!(!op.is_jit_safe());
            assert!(!ops[1].is_jit_safe());
            assert!(op.has_side_effects());
            assert_eq!(
                lower_both(&ops, Profile::CycleAndTimer).is_some(),
                ok,
                "{op:?}"
            );
            assert!(lower_both(&packet([add(), op]), Profile::CycleAndTimer).is_none());
        }
    }
}

#[test]
fn l2_address_requires_a_gpr_and_optional_late_predicate() {
    for base in [r(31), r(32), VReg::imm(0), arch(HexagonReg::P(0))] {
        for predicate in [
            None,
            Some(arch(HexagonReg::P(3))),
            Some(arch(HexagonReg::P(4))),
            Some(r(0)),
            Some(VReg::imm(0)),
        ] {
            let op = K::HexagonSystem(SystemOperation::L2Address { base, predicate });
            let ok =
                base == r(31) && (predicate.is_none() || predicate == Some(arch(HexagonReg::P(3))));
            assert!(!op.is_jit_safe());
            assert!(op.has_side_effects());
            assert_eq!(
                lower_both(&packet([op.clone()]), Profile::CycleAndTimer).is_some(),
                ok,
                "{op:?}"
            );
            assert!(lower_both(&packet([add(), op]), Profile::CycleAndTimer).is_none());
        }
    }
}

#[test]
fn dma_configuration_boundaries_fail_closed_on_invalid_shapes() {
    use crate::isa::hexagon::decode::{DmaCommand::*, DmaOperation};
    for (command, expected) in [
        (ReadConfig, (Some(r(5)), None, Some(r(7)))),
        (WriteConfig, (Some(r(5)), Some(r(6)), None)),
        (Sync, (None, None, Some(r(7)))),
        (TlbSync, (None, None, Some(r(7)))),
    ] {
        for first in [None, Some(r(5)), Some(r(32))] {
            for second in [None, Some(r(6)), Some(VReg::imm(0))] {
                for dst in [None, Some(r(7)), Some(arch(HexagonReg::P(0)))] {
                    let op = K::HexagonSystem(SystemOperation::Dma(DmaOperation {
                        command,
                        first,
                        second,
                        dst,
                    }));
                    assert!(!op.is_jit_safe());
                    assert!(op.has_side_effects());
                    assert_eq!(
                        lower_both(&packet([op.clone()]), Profile::CycleAndTimer).is_some(),
                        (first, second, dst) == expected,
                        "{op:?}"
                    );
                    assert!(lower_both(&packet([add(), op]), Profile::CycleAndTimer).is_none());
                }
            }
        }
    }
}

#[test]
fn memory_copy_requires_two_gprs_one_modifier_and_an_exclusive_packet() {
    let m0 = arch(HexagonReg::M(0));
    let m1 = arch(HexagonReg::M(1));
    for destination in [r(31), r(32), VReg::imm(0)] {
        for source in [r(0), r(31), r(32), VReg::imm(31)] {
            for modifier in [m0, m1, arch(HexagonReg::M(2)), r(0), VReg::imm(1)] {
                let op = K::HexagonSystem(SystemOperation::MemoryCopy {
                    destination,
                    source,
                    modifier,
                });
                let ok = destination == r(31)
                    && [r(0), r(31)].contains(&source)
                    && [m0, m1].contains(&modifier);
                assert!(op.has_side_effects() && op.reads_memory() && op.writes_memory());
                assert!(!op.is_jit_safe());
                assert_eq!(
                    lower_both(&packet([op.clone()]), Profile::CycleAndTimer).is_some(),
                    ok,
                    "{op:?}"
                );
                for peers in [[add(), op.clone()], [op, add()]] {
                    assert!(lower_both(&packet(peers), Profile::CycleAndTimer).is_none());
                }
            }
        }
    }
}
