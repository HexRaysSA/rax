//! Lifted shapes of FMOV, FCSEL and LDR (literal), and the encodings that must
//! end a native region.

use super::*;
use crate::lift::SmirLifter;

const PC: u64 = 0x1_0004;

fn try_lift(word: u32) -> Result<LiftResult, LiftError> {
    let mut context = LiftContext::new(SourceArch::Aarch64);
    Aarch64Lifter::new().lift_insn(PC, &word.to_le_bytes(), &mut context)
}

fn lift(word: u32) -> Vec<OpKind> {
    let lifted = try_lift(word).unwrap_or_else(|error| panic!("{word:#010x}: {error}"));
    assert!(!lifted.control_flow.ends_block(), "{word:#010x}");
    assert!(
        lifted.ops.iter().all(|op| op.guest_pc == PC),
        "{word:#010x}"
    );
    lifted.ops.into_iter().map(|op| op.kind).collect()
}

fn x(index: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::X(index)))
}

fn v(index: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::V(index)))
}

fn is_vector(register: &VReg) -> bool {
    matches!(register, VReg::Arch(ArchReg::Arm(ArmReg::V(_))))
}

#[test]
fn moves_to_a_general_register_extract_one_zero_extended_lane() {
    for (word, lane, elem) in [
        (0x1e26_0062, 0, VecElementType::I32), // fmov w2, s3
        (0x9e66_0062, 0, VecElementType::I64), // fmov x2, d3
        (0x9eae_0062, 1, VecElementType::I64), // fmov x2, v3.d[1]
        (0x1ee6_0062, 0, VecElementType::I16), // fmov w2, h3
        (0x9ee6_0062, 0, VecElementType::I16), // fmov x2, h3
    ] {
        let expected = OpKind::VExtractLane {
            dst: x(2),
            vec: v(3),
            lane,
            elem,
            sign: SignExtend::Zero,
        };
        assert_eq!(format!("{:?}", lift(word)), format!("{:?}", [expected]));
        // Rd = 31 discards the result.
        let ops = lift(word | 31);
        assert!(
            matches!(
                ops.as_slice(),
                [OpKind::VExtractLane {
                    dst: VReg::Virtual(_),
                    ..
                }]
            ),
            "{word:#010x}: {ops:?}"
        );
    }
}

#[test]
fn moves_from_a_general_register_clear_or_keep_the_upper_half() {
    for (word, elem) in [
        (0x1e27_0062, VecElementType::I32), // fmov s2, w3
        (0x9e67_0062, VecElementType::I64), // fmov d2, x3
        (0x1ee7_0062, VecElementType::I16), // fmov h2, w3
        (0x9ee7_0062, VecElementType::I16), // fmov h2, x3
    ] {
        for (word, scalar) in [(word, x(3)), (word | (31 << 5), VReg::Imm(0))] {
            let expected = OpKind::VBroadcast {
                dst: v(2),
                scalar,
                elem,
                lanes: 1,
            };
            assert_eq!(format!("{:?}", lift(word)), format!("{:?}", [expected]));
        }
    }
    // fmov v2.d[1], x3 and fmov v2.d[1], xzr
    for (word, scalar) in [(0x9eaf_0062, x(3)), (0x9eaf_03e2, VReg::Imm(0))] {
        let expected = OpKind::VInsertLane {
            dst: v(2),
            vec: v(2),
            scalar,
            lane: 1,
            elem: VecElementType::I64,
        };
        assert_eq!(format!("{:?}", lift(word)), format!("{:?}", [expected]));
    }
}

#[test]
fn register_moves_and_selects_write_the_destination_last() {
    for (ptype, elem) in [
        (0b00, VecElementType::I32),
        (0b01, VecElementType::I64),
        (0b11, VecElementType::I16),
    ] {
        // fmov 1, 1 and fcsel 1, 1, 2 under NE, AL and NV
        for (word, reads, selects) in [
            (0x1e20_4021, 1, false),
            (0x1e22_1c21, 2, true),
            (0x1e22_ec21, 1, false),
            (0x1e22_fc21, 1, false),
        ] {
            let word = word | (ptype << 22);
            let ops = lift(word);
            let (last, sources) = ops.split_last().unwrap();
            assert!(
                matches!(
                    last,
                    OpKind::VBroadcast { dst, scalar: VReg::Virtual(_), elem: written, lanes: 1 }
                        if *dst == v(1) && *written == elem
                ),
                "{word:#010x}: {last:?}"
            );
            let extracts = sources
                .iter()
                .filter(|op| matches!(op, OpKind::VExtractLane { elem: read, .. } if *read == elem))
                .count();
            assert_eq!(extracts, reads, "{word:#010x}: {ops:?}");
            let conditional = sources
                .iter()
                .any(|op| matches!(op, OpKind::CMove { cond, .. } if *cond != Condition::Always));
            assert_eq!(conditional, selects, "{word:#010x}: {ops:?}");
            assert_eq!(sources.len(), reads + usize::from(selects), "{ops:?}");
            // Integer operations must not name a vector register.
            for op in sources {
                assert!(!op.dests().iter().any(is_vector), "{word:#010x}: {op:?}");
                if matches!(op, OpKind::CMove { .. }) {
                    let mut registers = op.source_vregs().into_iter();
                    assert!(!registers.any(|register| is_vector(&register)), "{op:?}");
                }
            }
        }
    }
}

#[test]
fn literal_loads_name_the_address_of_the_instruction() {
    let address = |offset| Address::PcRel {
        offset,
        disp_size: DispSize::Auto,
        base: Some(PC),
    };
    for (word, offset, width) in [
        (0x5c00_0041, 8, VecWidth::V64),   // ldr d1, pc+8
        (0x9cff_ffe1, -4, VecWidth::V128), // ldr q1, pc-4
    ] {
        let expected = OpKind::VLoad {
            dst: v(1),
            addr: address(offset),
            width,
        };
        assert_eq!(format!("{:?}", lift(word)), format!("{:?}", [expected]));
    }
    for (word, offset, width, sign) in [
        (0x1800_0041, 8, MemWidth::B4, SignExtend::Zero), // ldr w1, pc+8
        (0x58ff_ffe1, -4, MemWidth::B8, SignExtend::Zero), // ldr x1, pc-4
        (0x9800_0041, 8, MemWidth::B4, SignExtend::Sign), // ldrsw x1, pc+8
    ] {
        let expected = OpKind::Load {
            dst: x(1),
            addr: address(offset),
            width,
            sign,
        };
        assert_eq!(format!("{:?}", lift(word)), format!("{:?}", [expected]));
    }
}

#[test]
fn encodings_without_a_lifted_form_end_the_region() {
    // ldr s1, pc+8
    assert!(matches!(
        try_lift(0x1c00_0041),
        Err(LiftError::Unsupported { addr: PC, .. })
    ));
    for word in [
        0xdc00_0041, // Literal load with opc = 11 and V = 1, unallocated.
        0x9e26_0062, // FMOV Xd, Sn does not exist.
        0x1e66_0062, // FMOV Wd, Dn does not exist.
        0x1eae_0062, // FMOV Wd, Vn.D[1] does not exist.
        0x1e7e_0062, // FJCVTZS W2, D3
        0x3e26_0062, // Bit 29 is clear in every FMOV and FCSEL.
        0xbe66_0062,
        0xbeae_0062,
        0x3e60_4020,
        0x3e62_1c21,
        0x1e6e_1002, // fmov d2, #1.0
    ] {
        let lifted = try_lift(word).unwrap();
        assert!(lifted.ops.is_empty(), "{word:#010x}: {:?}", lifted.ops);
        assert!(
            matches!(
                lifted.control_flow,
                ControlFlow::Trap {
                    kind: TrapKind::Undefined
                }
            ),
            "{word:#010x}: {:?}",
            lifted.control_flow
        );
    }
}
