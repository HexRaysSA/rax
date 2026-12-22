//! FMOV between general-purpose and FP registers, LDR (literal), and the
//! unallocated half of the scalar FP space.
//!
//! Expected forms follow `aarch64_float_convert_int`,
//! `aarch64_memory_literal_general` and `aarch64_memory_literal_simdfp` in
//! `docs/architecture/arm/asl/arm_instrs.asl`.

use super::*;

/// The operand list of one FMOV form, with register numbers left open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Move {
    ToGeneral { is_64bit: bool, element: FpRegSize },
    FromGeneral { is_64bit: bool, element: FpRegSize },
    UpperToGeneral,
    UpperFromGeneral,
}

/// Encodings from `llvm-mc -triple=aarch64 -mattr=+fullfp16` with both
/// register fields cleared.
const FORMS: &[(u32, Move)] = &[
    // fmov w0, s0
    (
        0x1e26_0000,
        Move::ToGeneral {
            is_64bit: false,
            element: FpRegSize::S,
        },
    ),
    // fmov s0, w0
    (
        0x1e27_0000,
        Move::FromGeneral {
            is_64bit: false,
            element: FpRegSize::S,
        },
    ),
    // fmov x0, d0
    (
        0x9e66_0000,
        Move::ToGeneral {
            is_64bit: true,
            element: FpRegSize::D,
        },
    ),
    // fmov d0, x0
    (
        0x9e67_0000,
        Move::FromGeneral {
            is_64bit: true,
            element: FpRegSize::D,
        },
    ),
    // fmov x0, v0.d[1]
    (0x9eae_0000, Move::UpperToGeneral),
    // fmov v0.d[1], x0
    (0x9eaf_0000, Move::UpperFromGeneral),
    // fmov w0, h0
    (
        0x1ee6_0000,
        Move::ToGeneral {
            is_64bit: false,
            element: FpRegSize::H,
        },
    ),
    // fmov h0, w0
    (
        0x1ee7_0000,
        Move::FromGeneral {
            is_64bit: false,
            element: FpRegSize::H,
        },
    ),
    // fmov x0, h0
    (
        0x9ee6_0000,
        Move::ToGeneral {
            is_64bit: true,
            element: FpRegSize::H,
        },
    ),
    // fmov h0, x0
    (
        0x9ee7_0000,
        Move::FromGeneral {
            is_64bit: true,
            element: FpRegSize::H,
        },
    ),
];

/// The FMOV rows of the pseudocode's decode for an FP16 implementation.
/// `None` is a conversion or an undefined combination.
fn specified_move(sf: u32, type1: u32, rmode: u32, opcode: u32) -> Option<Move> {
    let is_64bit = sf == 1;
    let from_general = opcode & 1 == 1;
    match (opcode >> 1, rmode) {
        (0b11, 0b00) => {
            let element = match type1 {
                0b00 if !is_64bit => FpRegSize::S,
                0b01 if is_64bit => FpRegSize::D,
                0b11 => FpRegSize::H,
                _ => return None,
            };
            Some(if from_general {
                Move::FromGeneral { is_64bit, element }
            } else {
                Move::ToGeneral { is_64bit, element }
            })
        }
        (0b11, 0b01) if type1 == 0b10 && is_64bit => Some(if from_general {
            Move::UpperFromGeneral
        } else {
            Move::UpperToGeneral
        }),
        _ => None,
    }
}

fn operands(form: Move, rd: u8, rn: u8) -> Vec<Operand> {
    let general = |num, is_64bit| {
        Operand::Reg(Register {
            num,
            is_64bit,
            is_sp: false,
            kind: RegisterKind::Gpr,
        })
    };
    let fp_reg = |num, size| Operand::FpReg(FpRegister { num, size });
    let upper_half = Operand::Imm(Immediate { value: 1, shift: 0 });
    match form {
        Move::ToGeneral { is_64bit, element } => {
            vec![general(rd, is_64bit), fp_reg(rn, element)]
        }
        Move::FromGeneral { is_64bit, element } => {
            vec![fp_reg(rd, element), general(rn, is_64bit)]
        }
        Move::UpperToGeneral => {
            vec![general(rd, true), fp_reg(rn, FpRegSize::D), upper_half]
        }
        Move::UpperFromGeneral => {
            vec![fp_reg(rd, FpRegSize::Q), general(rn, true), upper_half]
        }
    }
}

#[test]
fn every_general_register_form_decodes_with_the_zero_register() {
    for &(base, form) in FORMS {
        for rd in 0..32 {
            for rn in 0..32 {
                let word = base | (rn << 5) | rd;
                let insn = Aarch64Decoder::decode(word).unwrap();
                assert_eq!(insn.mnemonic, Mnemonic::FMOV, "{word:#010x}");
                let expected = operands(form, rd as u8, rn as u8);
                assert_eq!(insn.operands, expected, "{word:#010x}");
            }
        }
    }
}

#[test]
fn the_conversion_class_moves_only_where_the_specification_does() {
    let mut moves = 0;
    for sf in 0..2 {
        for type1 in 0..4 {
            for rmode in 0..4 {
                for opcode in 0..8 {
                    let word = (sf << 31)
                        | 0x1e20_0000
                        | (type1 << 22)
                        | (rmode << 19)
                        | (opcode << 16)
                        | (3 << 5)
                        | 4;
                    let insn = Aarch64Decoder::decode(word).unwrap();
                    let expected = specified_move(sf, type1, rmode, opcode);
                    assert_eq!(
                        insn.mnemonic == Mnemonic::FMOV,
                        expected.is_some(),
                        "{word:#010x}: {:?}",
                        insn.mnemonic
                    );
                    if let Some(form) = expected {
                        assert_eq!(insn.operands, operands(form, 4, 3), "{word:#010x}");
                        assert!(FORMS.contains(&(word & 0xffff_fc00, form)), "{word:#010x}");
                        moves += 1;
                    }
                }
            }
        }
    }
    assert_eq!(moves, FORMS.len());
}

#[test]
fn neighbouring_encodings_do_not_decode_as_a_move() {
    for word in [
        0x9e26_0000, // FMOV Xd, Sn does not exist.
        0x9e27_0000,
        0x1e66_0000, // FMOV Wd, Dn does not exist.
        0x1e67_0000,
        0x1eae_0000, // The upper half needs a 64-bit register.
        0x1eaf_0000,
        0x9ea6_0000, // The upper half needs rmode 01.
        0x9ea7_0000,
        0x9e6e_0000, // rmode 01 needs the 128-bit type.
        0x9eee_0000,
        0x1e7e_0000, // FJCVTZS W0, D0
        0x9e7e_0000,
    ] {
        let insn = Aarch64Decoder::decode(word).unwrap();
        assert_ne!(insn.mnemonic, Mnemonic::FMOV, "{word:#010x}");
        assert!(insn.operands.is_empty(), "{word:#010x}: {insn:?}");
    }
    // Changing any one bit outside the register fields gives another listed
    // form or leaves the class.
    for &(base, _) in FORMS {
        for bit in 10..32 {
            let word = base ^ (1 << bit);
            let listed = FORMS.iter().any(|&(other, _)| other == word);
            let insn = Aarch64Decoder::decode(word).unwrap();
            assert_eq!(
                insn.mnemonic == Mnemonic::FMOV,
                listed,
                "{base:#010x} with bit {bit} changed: {:?}",
                insn.mnemonic
            );
        }
    }
}

#[test]
fn scalar_fp_encodings_with_bit_29_set_are_undefined() {
    // One word of every scalar FP class, from `llvm-mc -triple=aarch64`. No A64
    // opcode in `arm_instrs.asl` starts with 0b0011_1110 or 0b0011_1111.
    for word in [
        0x1e20_4020, // fmov s0, s1
        0x1e20_c020, // fabs s0, s1
        0x1e22_c020, // fcvt d0, s1
        0x1e24_4020, // frintn s0, s1
        0x1e22_0820, // fmul s0, s1, s2
        0x1e22_1c20, // fcsel s0, s1, s2, ne
        0x1e22_2020, // fcmp s1, s2
        0x1e22_1420, // fccmp s1, s2, #0, ne
        0x1e2e_1000, // fmov s0, #1.0
        0x1e02_fc20, // scvtf s0, w1, #1
        0x1e22_0020, // scvtf s0, w1
        0x1e27_0020, // fmov s0, w1
        0x1f02_0c20, // fmadd s0, s1, s2, s3
        0x1f22_8c20, // fnmsub s0, s1, s2, s3
    ] {
        let allocated = Aarch64Decoder::decode(word).unwrap();
        assert_ne!(allocated.mnemonic, Mnemonic::UNDEFINED, "{word:#010x}");
        for type1 in 0..4 {
            let word = word | (type1 << 22) | (1 << 29);
            let insn = Aarch64Decoder::decode(word).unwrap();
            assert_eq!(insn.mnemonic, Mnemonic::UNDEFINED, "{word:#010x}");
            assert!(insn.operands.is_empty(), "{word:#010x}: {insn:?}");
        }
    }
}

#[test]
fn a_literal_load_names_an_fp_register_when_v_is_set() {
    for rt in [0, 1, 30, 31] {
        for (imm19, offset) in [
            (0, 0),
            (1, 4),
            (2, 8),
            (0x3_ffff, 0xf_fffc),
            (0x4_0000, -0x10_0000),
            (0x7_ffff, -4),
        ] {
            for (opc, size) in [(0, FpRegSize::S), (1, FpRegSize::D), (2, FpRegSize::Q)] {
                let word = (opc << 30) | 0x1c00_0000 | (imm19 << 5) | rt;
                let insn = Aarch64Decoder::decode(word).unwrap();
                assert_eq!(insn.mnemonic, Mnemonic::LDR, "{word:#010x}");
                let destination = Operand::FpReg(FpRegister {
                    num: rt as u8,
                    size,
                });
                let expected = [destination, Operand::Label(offset)];
                assert_eq!(insn.operands, expected, "{word:#010x}");
            }
            for (opc, mnemonic, is_64bit) in [
                (0, Mnemonic::LDR, false),
                (1, Mnemonic::LDR, true),
                (2, Mnemonic::LDRSW, true),
            ] {
                let word = (opc << 30) | 0x1800_0000 | (imm19 << 5) | rt;
                let insn = Aarch64Decoder::decode(word).unwrap();
                assert_eq!(insn.mnemonic, mnemonic, "{word:#010x}");
                let destination = Operand::Reg(Register::with_zr(rt as u8, is_64bit));
                let expected = [destination, Operand::Label(offset)];
                assert_eq!(insn.operands, expected, "{word:#010x}");
            }
            let prefetch = Aarch64Decoder::decode(0xd800_0000 | (imm19 << 5) | rt).unwrap();
            assert_eq!(prefetch.mnemonic, Mnemonic::PRFM);

            let word = 0xdc00_0000 | (imm19 << 5) | rt;
            let unallocated = Aarch64Decoder::decode(word).unwrap();
            assert_eq!(unallocated.mnemonic, Mnemonic::UNDEFINED, "{word:#010x}");
            assert!(unallocated.operands.is_empty(), "{word:#010x}");
        }
    }
}
