//! Shared Intel APX architectural encoding rules.

/// Return the number of opcode-stream bytes that establish a REX2 reservation.
///
/// `map1` is the decoded REX2.M0 bit, `opcode` is the effective opcode in that
/// map, and `following` is the byte immediately after it when available. Most
/// reservations are known from the opcode alone. The XSAVE*/XRSTOR* exceptions
/// additionally require a memory-form ModR/M group selector.
#[inline]
pub fn rex2_reserved_opcode_len(map1: bool, opcode: u8, following: Option<u8>) -> Option<usize> {
    let reserved_opcode = if map1 {
        matches!(opcode & 0xF0, 0x30 | 0x80)
    } else {
        matches!(opcode & 0xF0, 0x40 | 0x70 | 0xE0)
            || opcode & 0xF0 == 0xA0 && opcode != 0xA1
            || matches!(
                opcode,
                0x0F | 0x26 | 0x2E | 0x36 | 0x3E | 0x62 | 0x64
                    ..=0x67 | 0xC4 | 0xC5 | 0xD5 | 0xF0 | 0xF2 | 0xF3
            )
    };
    if reserved_opcode {
        return Some(1);
    }

    if map1 && matches!(opcode, 0xAE | 0xC7) {
        let modrm = following?;
        let memory = modrm >> 6 != 3;
        let group = (modrm >> 3) & 7;
        let xsave_family = memory
            && match opcode {
                0xAE => matches!(group, 4 | 5 | 6),
                0xC7 => matches!(group, 3 | 4 | 5),
                _ => false,
            };
        if xsave_family {
            return Some(2);
        }
    }

    None
}

/// Fields of ModR/M that address a vector register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VectorFields {
    pub reg: bool,
    /// The field `rm` of a form without a memory operand.
    pub rm: bool,
}

/// The fields of ModR/M that address an MMX or XMM register in the instruction
/// `opcode` of legacy map 1. `repeat` is its prefix F2 or F3.
///
/// REX2.R4 and REX2.B4 are ignored for such a field (Intel APX specification,
/// section 3.1.2.1). The field `reg` of a shift by an immediate selects the
/// instruction, so REX2 does not extend it either.
#[inline]
pub const fn rex2_vector_fields(opcode: u8, repeat: Option<u8>) -> VectorFields {
    let (reg, rm) = match opcode {
        // Conversions from and to a general register.
        0x2A if repeat.is_some() => (true, false),
        0x2C | 0x2D if repeat.is_some() => (false, true),
        // MOVMSKPS, PEXTRW and PMOVMSKB.
        0x50 | 0xC5 | 0xD7 => (false, true),
        // MOVD, MOVQ and PINSRW. The prefix F3 selects a MOVQ of XMM registers.
        0x6E | 0xC4 => (true, false),
        0x7E if !matches!(repeat, Some(0xF3)) => (true, false),
        // MOVNTI at C3 has no vector register.
        0x10..=0x17
        | 0x28..=0x2F
        | 0x51..=0x76
        | 0x78..=0x79
        | 0x7C..=0x7F
        | 0xC2
        | 0xC6
        | 0xD0..=0xFE => (true, true),
        _ => (false, false),
    };
    VectorFields { reg, rm }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_fields_leave_general_registers_out() {
        let fields = |opcode, repeat| {
            let VectorFields { reg, rm } = rex2_vector_fields(opcode, repeat);
            (reg, rm)
        };
        for (opcode, repeat, expected) in [
            // MOVUPS, ADDSD, PADDB and PSRLW with an immediate.
            (0x10, None, (true, true)),
            (0x58, Some(0xF2), (true, true)),
            (0xFC, None, (true, true)),
            (0x71, None, (true, true)),
            // CVTPI2PS and CVTSI2SS, CVTPS2PI and CVTSD2SI.
            (0x2A, None, (true, true)),
            (0x2A, Some(0xF3), (true, false)),
            (0x2D, None, (true, true)),
            (0x2D, Some(0xF2), (false, true)),
            // MOVMSKPS, MOVD, MOVQ, PINSRW, PEXTRW and PMOVMSKB.
            (0x50, None, (false, true)),
            (0x6E, None, (true, false)),
            (0x7E, None, (true, false)),
            (0x7E, Some(0xF3), (true, true)),
            (0xC4, None, (true, false)),
            (0xC5, None, (false, true)),
            (0xD7, None, (false, true)),
            // PREFETCH, MOV from CR0, CMOVO, EMMS, IMUL, MOVNTI and UD0.
            (0x18, None, (false, false)),
            (0x20, None, (false, false)),
            (0x40, None, (false, false)),
            (0x77, None, (false, false)),
            (0xAF, None, (false, false)),
            (0xC3, None, (false, false)),
            (0xFF, None, (false, false)),
        ] {
            assert_eq!(fields(opcode, repeat), expected, "{opcode:#04x} {repeat:?}");
        }
    }

    #[test]
    fn rex2_opcode_reservations_cover_exact_map_rows_and_prefix_bytes() {
        for opcode in 0_u8..=u8::MAX {
            let map0_row = matches!(opcode & 0xF0, 0x40 | 0x70 | 0xE0)
                || opcode & 0xF0 == 0xA0 && opcode != 0xA1;
            let prefix_byte = matches!(
                opcode,
                0x0F | 0x26 | 0x2E | 0x36 | 0x3E | 0x62 | 0x64
                    ..=0x67 | 0xC4 | 0xC5 | 0xD5 | 0xF0 | 0xF2 | 0xF3
            );
            assert_eq!(
                rex2_reserved_opcode_len(false, opcode, Some(0xC0)),
                (map0_row || prefix_byte).then_some(1),
                "map 0 opcode {opcode:#04x}"
            );

            let map1_row = matches!(opcode & 0xF0, 0x30 | 0x80);
            assert_eq!(
                rex2_reserved_opcode_len(true, opcode, Some(0xC0)),
                map1_row.then_some(1),
                "map 1 opcode {opcode:#04x}"
            );
        }
    }

    #[test]
    fn rex2_xsave_reservations_require_exact_memory_groups() {
        for opcode in [0xAE, 0xC7] {
            for mod_bits in 0_u8..=3 {
                for group in 0_u8..=7 {
                    let modrm = mod_bits << 6 | group << 3;
                    let expected = mod_bits != 3
                        && match opcode {
                            0xAE => matches!(group, 4 | 5 | 6),
                            0xC7 => matches!(group, 3 | 4 | 5),
                            _ => unreachable!(),
                        };
                    assert_eq!(
                        rex2_reserved_opcode_len(true, opcode, Some(modrm)),
                        expected.then_some(2),
                        "opcode={opcode:#04x}, ModR/M={modrm:#04x}"
                    );
                }
            }
            assert_eq!(rex2_reserved_opcode_len(true, opcode, None), None);
        }
    }
}
