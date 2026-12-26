//! Operands that the register fields of VEX and EVEX prefixes select.
//!
//! Intel SDM Vol. 2, Table 2-41: a `vvvv` field without an operand has to hold
//! 1111b in every mode. In 64-bit mode, EVEX.R and EVEX.R' have to be 1 when
//! ModRM.reg selects an opmask register, and EVEX.R' selects a register above
//! R15 when ModRM.reg selects a general register, which requires APX (Intel APX
//! specification 355828-007, Table 3.3).
//!
//! `map` is the number of the opcode map and `pp` the mandatory prefix: 0 for
//! none, 1 for 66, 2 for F3 and 3 for F2.

const P66: u8 = 1;
const F3: u8 = 2;
const F2: u8 = 3;

/// Whether the instruction exists in a packed form without 66 or with 66 and
/// in a scalar form with F3 or F2. Only the scalar form merges with `vvvv`.
const fn is_packed(pp: u8) -> bool {
    pp < F3
}

const fn has_memory_operand(modrm: u8) -> bool {
    modrm >> 6 != 3
}

/// Whether no operand of a VEX instruction comes from `vvvv`. False for opcodes
/// that the table does not know.
pub const fn vex_vvvv_is_unused(map: u8, pp: u8, opcode: u8, modrm: u8) -> bool {
    match map {
        1 => match opcode {
            // VMOVSS and VMOVSD between registers merge with vvvv.
            0x10 | 0x11 => is_packed(pp) || has_memory_operand(modrm),
            // VMOVSLDUP, VMOVDDUP and VMOVSHDUP; the others are VMOVLPS/PD,
            // VMOVHPS/PD, VMOVHLPS and VMOVLHPS.
            0x12 | 0x16 => !is_packed(pp),
            0x51..=0x53 | 0x5A => is_packed(pp),
            0x13
            | 0x17
            | 0x28
            | 0x29
            | 0x2B..=0x2F
            | 0x50
            | 0x5B
            | 0x6E..=0x70
            | 0x77
            | 0x7E
            | 0x7F
            | 0x90..=0x93
            | 0x98
            | 0x99
            | 0xAE
            | 0xC5
            | 0xD6
            | 0xD7
            | 0xE6
            | 0xE7
            | 0xF0
            | 0xF7 => true,
            _ => false,
        },
        2 => match opcode {
            // VCVTNEPS2BF16; the other prefixes have no VEX form.
            0x72 => pp == F3,
            // VSHA512MSG1 and VSHA512MSG2.
            0xCC | 0xCD => pp == F2,
            0x0E
            | 0x0F
            | 0x13
            | 0x17..=0x1A
            | 0x1C..=0x1E
            | 0x20..=0x25
            | 0x2A
            | 0x30..=0x35
            | 0x41
            | 0x58..=0x5A
            | 0x78
            | 0x79
            | 0xB0
            | 0xB1
            | 0xDB => true,
            _ => false,
        },
        3 => matches!(
            opcode,
            0x00 | 0x01
                | 0x04
                | 0x05
                | 0x08
                | 0x09
                | 0x14..=0x17
                | 0x19
                | 0x1D
                | 0x30..=0x33
                | 0x39
                | 0x60..=0x63
                | 0xDF
                | 0xF0
        ),
        _ => false,
    }
}

/// Whether no operand of an EVEX vector instruction comes from `vvvv`. False
/// for opcodes that the table does not know, among them the promoted scalar
/// instructions of APX.
pub const fn evex_vvvv_is_unused(map: u8, pp: u8, opcode: u8, modrm: u8) -> bool {
    match map {
        1 => match opcode {
            0x10 | 0x11 => is_packed(pp) || has_memory_operand(modrm),
            0x12 | 0x16 => !is_packed(pp),
            // The scalar forms of 7B convert from a general register.
            0x51 | 0x5A | 0x7B => is_packed(pp),
            0x13
            | 0x17
            | 0x28
            | 0x29
            | 0x2B..=0x2F
            | 0x5B
            | 0x6E..=0x70
            | 0x78..=0x7A
            | 0x7E
            | 0x7F
            | 0xC5
            | 0xD6
            | 0xE6
            | 0xE7 => true,
            _ => false,
        },
        2 => match pp {
            P66 => matches!(
                opcode,
                0x13 | 0x18..=0x25
                    | 0x2A
                    | 0x30..=0x35
                    | 0x42
                    | 0x44
                    | 0x4C
                    | 0x4E
                    | 0x54
                    | 0x55
                    | 0x58..=0x5B
                    | 0x62
                    | 0x63
                    | 0x78..=0x7C
                    | 0x88..=0x8B
                    | 0x90..=0x93
                    | 0xA0..=0xA3
                    | 0xC4
                    | 0xC6..=0xC8
                    | 0xCA
                    | 0xCC
            ),
            // Down-converting moves, conversions between vectors and opmasks,
            // VCVTNEPS2BF16 and VCVTPH2BF8.
            F3 => matches!(
                opcode,
                0x10..=0x15
                    | 0x20..=0x25
                    | 0x28..=0x2A
                    | 0x30..=0x35
                    | 0x38..=0x3A
                    | 0x72
                    | 0x74
            ),
            _ => false,
        },
        3 => matches!(
            opcode,
            0x00 | 0x01 | 0x04 | 0x05 | 0x08 | 0x09 | 0x14
                ..=0x17 | 0x19 | 0x1B | 0x1D | 0x26 | 0x39 | 0x3B | 0x56 | 0x66 | 0x67
        ),
        5 => match opcode {
            0x10 | 0x11 => has_memory_operand(modrm),
            // Conversions to 8-bit formats; the other prefixes have a bias or a
            // second source.
            0x18 | 0x1B | 0x74 => pp == F3,
            // VCVTPS2PHX, not VCVTSS2SH.
            0x1D => pp == P66,
            0x51 | 0x5A | 0x7B => is_packed(pp),
            0x1E | 0x2C..=0x2F | 0x42 | 0x5B | 0x68..=0x6E | 0x78..=0x7A | 0x7C..=0x7E => true,
            _ => false,
        },
        6 => match opcode {
            // VCVTPH2PSX, not VCVTSH2SS.
            0x13 => pp == P66,
            0x42 | 0x4C | 0x4E => true,
            _ => false,
        },
        _ => false,
    }
}

/// Whether EVEX.V' extends the vector index of the memory operand, so that it
/// has a meaning although `vvvv` has none.
pub const fn evex_has_vector_index(map: u8, opcode: u8) -> bool {
    map == 2 && matches!(opcode, 0x90..=0x93 | 0xA0..=0xA3 | 0xC6 | 0xC7)
}

/// Whether ModRM.reg of an EVEX instruction selects an opmask register.
pub const fn evex_reg_is_opmask(map: u8, pp: u8, opcode: u8) -> bool {
    match map {
        1 => matches!(opcode, 0x64..=0x66 | 0x74..=0x76 | 0xC2),
        2 => match pp {
            P66 => matches!(opcode, 0x26 | 0x27 | 0x29 | 0x37 | 0x8F),
            F3 => matches!(opcode, 0x26 | 0x27 | 0x29 | 0x39),
            F2 => opcode == 0x68,
            _ => false,
        },
        3 => matches!(opcode, 0x1E | 0x1F | 0x3E | 0x3F | 0x66 | 0x67 | 0xC2),
        _ => false,
    }
}

/// Whether APX promotes the bit manipulation instruction `opcode` of VEX to
/// EVEX. All operands are general registers.
const fn is_promoted_bmi(map: u8, pp: u8, opcode: u8) -> bool {
    match (map, opcode) {
        // ANDN, and the group of BLSR, BLSMSK and BLSI.
        (2, 0xF2 | 0xF3) => pp == 0,
        // BZHI, PEXT and PDEP.
        (2, 0xF5) => pp != P66,
        // MULX and RORX.
        (2, 0xF6) | (3, 0xF0) => pp == F2,
        // BEXTR, SHLX, SARX and SHRX.
        (2, 0xF7) => true,
        _ => false,
    }
}

/// Whether ModRM.reg of an EVEX instruction selects a general register. False
/// for the instructions of map 4.
pub const fn evex_reg_is_general(map: u8, pp: u8, opcode: u8) -> bool {
    match map {
        1 => opcode == 0xC5 || (!is_packed(pp) && matches!(opcode, 0x2C | 0x2D | 0x78 | 0x79)),
        // F3 has an opcode extension in ModRM.reg.
        2 | 3 => opcode != 0xF3 && is_promoted_bmi(map, pp, opcode),
        5 => !is_packed(pp) && matches!(opcode, 0x2C | 0x2D | 0x6C | 0x6D | 0x78 | 0x79),
        _ => false,
    }
}

/// Whether ModRM.rm of an EVEX instruction selects a general register when it
/// does not address memory. EVEX.X has no effect then. False for the
/// instructions of map 4.
pub const fn evex_rm_is_general(map: u8, pp: u8, opcode: u8) -> bool {
    if is_promoted_bmi(map, pp, opcode) {
        return true;
    }
    match (map, pp) {
        // Conversions from an integer to a scalar.
        (1, F3 | F2) | (5, F3) => matches!(opcode, 0x2A | 0x7B),
        // VMOVD, VMOVQ, VMOVW and VPINSRW.
        (1, P66) => matches!(opcode, 0x6E | 0x7E | 0xC4),
        (5, P66) => matches!(opcode, 0x6E | 0x7E),
        // VPBROADCASTB, VPBROADCASTW, VPBROADCASTD and VPBROADCASTQ.
        (2, P66) => matches!(opcode, 0x7A..=0x7C),
        // VPEXTRB, VPEXTRW, VPEXTRD, VPEXTRQ, VEXTRACTPS, VPINSRB, VPINSRD and
        // VPINSRQ.
        (3, P66) => matches!(opcode, 0x14..=0x17 | 0x20 | 0x22),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REGISTER: u8 = 0xC1;
    const MEMORY: u8 = 0x01;

    #[test]
    fn scalar_moves_use_vvvv_between_registers_only() {
        for unused in [vex_vvvv_is_unused, evex_vvvv_is_unused] {
            for opcode in [0x10, 0x11] {
                for pp in [F3, F2] {
                    assert!(unused(1, pp, opcode, MEMORY));
                    assert!(!unused(1, pp, opcode, REGISTER));
                }
                assert!(unused(1, 0, opcode, REGISTER));
            }
        }
        assert!(evex_vvvv_is_unused(5, F3, 0x10, MEMORY));
        assert!(!evex_vvvv_is_unused(5, F3, 0x10, REGISTER));
    }

    #[test]
    fn scalar_forms_merge_with_vvvv() {
        for unused in [vex_vvvv_is_unused, evex_vvvv_is_unused] {
            for opcode in [0x51, 0x5A] {
                for pp in 0..4 {
                    assert_eq!(unused(1, pp, opcode, REGISTER), pp < F3);
                }
            }
            // VCVTSI2SS, VADDPS and VUNPCKLPS.
            assert!(!unused(1, F3, 0x2A, REGISTER));
            assert!(!unused(1, 0, 0x58, REGISTER));
            assert!(!unused(1, 0, 0x14, REGISTER));
        }
    }

    #[test]
    fn shift_groups_and_insertions_use_vvvv() {
        for unused in [vex_vvvv_is_unused, evex_vvvv_is_unused] {
            for opcode in 0x71..=0x73 {
                assert!(!unused(1, P66, opcode, REGISTER));
            }
            // VINSERTF128, VEXTRACTF128, VPINSRB and VPEXTRB.
            assert!(!unused(3, P66, 0x18, REGISTER));
            assert!(unused(3, P66, 0x19, REGISTER));
            assert!(!unused(3, P66, 0x20, REGISTER));
            assert!(unused(3, P66, 0x14, REGISTER));
        }
    }

    #[test]
    fn a_gather_has_its_mask_in_vvvv_only_with_vex() {
        for opcode in 0x90..=0x93 {
            assert!(!vex_vvvv_is_unused(2, P66, opcode, 0x04));
            assert!(evex_vvvv_is_unused(2, P66, opcode, 0x04));
            assert!(evex_has_vector_index(2, opcode));
        }
        assert!(!evex_has_vector_index(2, 0x89));
    }

    #[test]
    fn the_reg_field_has_one_register_class() {
        for map in [1, 2, 3, 5, 6] {
            for pp in 0..4 {
                for opcode in 0..=255 {
                    assert!(
                        !(evex_reg_is_opmask(map, pp, opcode)
                            && evex_reg_is_general(map, pp, opcode))
                    );
                }
            }
        }
        // VPCMPEQD, VPTESTMD, VPTESTNMD, VPMOVD2M and VFPCLASSPS.
        assert!(evex_reg_is_opmask(1, P66, 0x76));
        assert!(evex_reg_is_opmask(2, P66, 0x27));
        assert!(evex_reg_is_opmask(2, F3, 0x27));
        assert!(evex_reg_is_opmask(2, F3, 0x39));
        assert!(evex_reg_is_opmask(3, P66, 0x66));
        // VPMOVM2D has the opmask in ModRM.rm.
        assert!(!evex_reg_is_opmask(2, F3, 0x38));
        // VCVTSD2SI and VCVTTPS2UDQ.
        assert!(evex_reg_is_general(1, F2, 0x2D));
        assert!(!evex_reg_is_general(1, 0, 0x78));
    }

    #[test]
    fn promoted_bit_manipulation_has_general_registers() {
        // ANDN, BZHI, MULX, SHLX and RORX.
        for (map, pp, opcode) in [
            (2, 0, 0xF2),
            (2, 0, 0xF5),
            (2, F2, 0xF6),
            (2, P66, 0xF7),
            (3, F2, 0xF0),
        ] {
            assert!(evex_reg_is_general(map, pp, opcode));
            assert!(evex_rm_is_general(map, pp, opcode));
        }
        // BLSR has its opcode extension in ModRM.reg.
        assert!(!evex_reg_is_general(2, 0, 0xF3));
        assert!(evex_rm_is_general(2, 0, 0xF3));
        assert!(!evex_rm_is_general(2, P66, 0xF5));
    }

    #[test]
    fn vmovq_between_vectors_has_no_general_register() {
        assert!(evex_rm_is_general(1, P66, 0x7E));
        assert!(!evex_rm_is_general(1, F3, 0x7E));
        // VCVTUSI2SS and VCVTPS2QQ.
        assert!(evex_rm_is_general(1, F3, 0x7B));
        assert!(!evex_rm_is_general(1, P66, 0x7B));
        // VINSERTPS inserts from a vector register.
        assert!(!evex_rm_is_general(3, P66, 0x21));
    }
}
