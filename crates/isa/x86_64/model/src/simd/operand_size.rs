//! Size of the general register operands of VEX and EVEX instructions.

/// Whether the W bit of a VEX or EVEX instruction selects between a 32-bit and
/// a 64-bit general register, or the memory operand in its place.
///
/// `map` is the number of the opcode map and `pp` the mandatory prefix: 0 for
/// none, 1 for 66, 2 for F3 and 3 for F2. Outside 64-bit mode these
/// instructions ignore the bit and have 32-bit operands (Intel SDM Vol. 2,
/// footnotes of the opcode tables of `VCVTSI2SD`, `VMOVD`, `VPEXTRD`,
/// `VPINSRD`, `VCVTSD2USI`, `VCVTUSI2SD` and `VPBROADCASTD`, and their
/// relatives). VPINSRB, VPINSRW, VPEXTRB, VPEXTRW, VEXTRACTPS and VMOVW ignore
/// it in every mode.
pub fn w_sizes_general_operand(map: u8, pp: u8, opcode: u8) -> bool {
    match (map, pp) {
        // Conversions between an integer and a scalar of single, double or
        // FP16 precision.
        (1, 2 | 3) | (5, 2) => matches!(opcode, 0x2A | 0x2C | 0x2D | 0x78 | 0x79 | 0x7B),
        // VMOVD, VMOVQ, VPINSRW and VPEXTRW.
        (1, 1) => matches!(opcode, 0x6E | 0x7E | 0xC4 | 0xC5),
        // VPBROADCASTD and VPBROADCASTQ from a general register.
        (2, 1) => opcode == 0x7C,
        // VPEXTRB, VPEXTRW, VPEXTRD, VPEXTRQ, VEXTRACTPS, VPINSRB, VPINSRD and
        // VPINSRQ, and the length registers of VPCMPESTRM and VPCMPESTRI.
        (3, 1) => matches!(opcode, 0x14..=0x17 | 0x20 | 0x22 | 0x60 | 0x61),
        // VMOVW.
        (5, 1) => matches!(opcode, 0x6E | 0x7E),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::w_sizes_general_operand;

    #[test]
    fn vector_and_opmask_operands_keep_their_element_size() {
        for (map, pp, opcode) in [
            // VMOVQ xmm, xmm/m64 in both directions.
            (1, 2, 0x7E),
            (1, 1, 0xD6),
            // VCVTTPD2UDQ, VCVTTPD2UQQ, VPSHUFD, KMOVQ.
            (1, 0, 0x78),
            (1, 1, 0x78),
            (1, 1, 0x70),
            (1, 3, 0x92),
            // VPBROADCASTD from a vector, VPERMQ, VFMADD132PD.
            (2, 1, 0x58),
            (3, 1, 0x00),
            (2, 1, 0x98),
            // VPCMPISTRI has no length operands.
            (3, 1, 0x63),
        ] {
            assert!(!w_sizes_general_operand(map, pp, opcode), "{opcode:#x}");
        }
        for (map, pp, opcode) in [
            (1, 1, 0x6E),
            (1, 1, 0x7E),
            (1, 2, 0x2A),
            (1, 3, 0x2D),
            (1, 3, 0x7B),
            (2, 1, 0x7C),
            (3, 1, 0x16),
            (3, 1, 0x22),
            (3, 1, 0x61),
            (5, 2, 0x79),
        ] {
            assert!(w_sizes_general_operand(map, pp, opcode), "{opcode:#x}");
        }
    }
}
