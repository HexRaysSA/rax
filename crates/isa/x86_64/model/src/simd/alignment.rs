//! Alignment of the memory operands of SSE instructions.
//!
//! An instruction with a legacy encoding raises #GP(0) if its 128-bit memory
//! operand is not aligned to 16 bytes (Intel SDM Vol. 2A, 2.4, exception types
//! 1, 2 and 4). The VEX and EVEX encodings only check the operands of the aligned
//! moves.

/// Classes of mandatory prefixes, one bit each.
const NONE: u8 = 1;
const P66: u8 = 2;
const PF3: u8 = 4;
const PF2: u8 = 8;

/// Prefix classes with an aligned operand for every opcode of 0F, 0F38 and 0F3A.
static ALIGNED: [[u8; 256]; 3] = [table(1), table(2), table(3)];

const fn table(map: u8) -> [u8; 256] {
    let mut classes = [0; 256];
    let mut opcode = 0;
    while opcode < classes.len() {
        classes[opcode] = aligned_prefixes(map, opcode as u8);
        opcode += 1;
    }
    classes
}

const fn aligned_prefixes(map: u8, opcode: u8) -> u8 {
    match (map, opcode) {
        // MOVSLDUP and MOVSHDUP.
        (1, 0x12 | 0x16) => PF3,
        // UNPCKLPS, UNPCKHPS, MOVAPS, MOVNTPS, SQRTPS, the logical operations,
        // ADDPS, MULPS, SUBPS to MAXPS, CMPPS, SHUFPS and their 66 forms.
        (1, 0x14 | 0x15 | 0x28 | 0x29 | 0x2B | 0x51 | 0x54..=0x59 | 0x5C..=0x5F) => NONE | P66,
        (1, 0xC2 | 0xC6) => NONE | P66,
        // RSQRTPS and RCPPS.
        (1, 0x52 | 0x53) => NONE,
        // CVTPD2PS.
        (1, 0x5A) => P66,
        // CVTDQ2PS, CVTPS2DQ and CVTTPS2DQ.
        (1, 0x5B) => NONE | P66 | PF3,
        // The integer instructions, which use MMX registers without a prefix.
        (1, 0x60..=0x6D | 0x6F | 0x74..=0x76 | 0x7F) => P66,
        (1, 0xD1..=0xD5 | 0xD8..=0xE5 | 0xE7..=0xEF | 0xF1..=0xF6 | 0xF8..=0xFE) => P66,
        // PSHUFD, PSHUFHW and PSHUFLW.
        (1, 0x70) => P66 | PF3 | PF2,
        // HADDPD, HSUBPD, ADDSUBPD, CVTTPD2DQ and their F2 forms.
        (1, 0x7C | 0x7D | 0xD0 | 0xE6) => P66 | PF2,
        // SSSE3, SSE4.1, SSE4.2, GF2P8MULB and AES without the instructions that
        // load less than 16 bytes.
        (2, 0x00..=0x0B | 0x10 | 0x14 | 0x15 | 0x17 | 0x1C..=0x1E | 0x28..=0x2B) => P66,
        (2, 0x37..=0x41 | 0xCF | 0xDB..=0xDF) => P66,
        // SHA.
        (2, 0xC8..=0xCD) | (3, 0xCC) => NONE,
        // ROUNDPS, ROUNDPD, the blends, PALIGNR, DPPS, DPPD, MPSADBW, PCLMULQDQ,
        // GF2P8AFFINEQB, GF2P8AFFINEINVQB and AESKEYGENASSIST.
        (3, 0x08 | 0x09 | 0x0C..=0x0F | 0x40..=0x42 | 0x44 | 0xCE | 0xCF | 0xDF) => P66,
        _ => 0,
    }
}

/// Whether the memory operand of an instruction without a VEX or EVEX prefix has
/// to be aligned to 16 bytes. `map` is 1 for the opcodes behind 0F, 2 for 0F38
/// and 3 for 0F3A. `repeat` is the last F2 or F3 prefix.
#[inline]
pub fn needs_aligned_operand(map: u8, opcode: u8, operand_size: bool, repeat: Option<u8>) -> bool {
    let class = match repeat {
        Some(0xF3) => PF3,
        Some(_) => PF2,
        None if operand_size => P66,
        None => NONE,
    };
    let Some(classes) = ALIGNED.get(usize::from(map).wrapping_sub(1)) else {
        return false;
    };
    classes[usize::from(opcode)] & class != 0
}
