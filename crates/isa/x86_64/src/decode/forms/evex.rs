//! Forms of the EVEX vector maps 1, 2, 3, 5 and 6.
//!
//! The table holds the encoding fields that the opcode tables of the Intel SDM
//! Vol. 2 and of the AVX10.2 specification (361050) give for each instruction.
//! A combination that they do not list raises #UD (SDM Vol. 2, 2.7.11).

use rax_model_x86_64::simd::register_fields::{
    evex_has_vector_index, evex_reg_is_general, evex_reg_is_opmask, evex_vvvv_is_unused,
};

use crate::decode::InsnContext;

/// Vector lengths, EVEX.L'L.
const X: u8 = 1 << 0;
const Y: u8 = 1 << 1;
const Z: u8 = 1 << 2;
/// EVEX.L'L is ignored.
const LIG: u8 = 1 << 3;
/// EVEX.b broadcasts the memory operand.
const B: u8 = 1 << 4;
/// EVEX.b with a register operand selects static rounding or SAE.
const E: u8 = 1 << 5;
/// The instruction takes an opmask.
const K: u8 = 1 << 6;
/// The instruction takes zeroing-masking.
const ZM: u8 = 1 << 7;

const XYZ: u8 = X | Y | Z;
const YZ: u8 = Y | Z;
/// EVEX.L'L of a scalar comparison. It does not change the instruction, but
/// without SAE the value 11b is reserved (SDM Vol. 2, Table 2-38).
const COMPARE: u8 = XYZ;
const KZ: u8 = K | ZM;
const BKZ: u8 = B | KZ;
const BEKZ: u8 = E | BKZ;
const EKZ: u8 = E | KZ;

const NP: u8 = 0;
const OPSIZE: u8 = 1;
const F3: u8 = 2;
const F2: u8 = 3;

/// EVEX.W values, one bit each.
const W0: u8 = 1;
const W1: u8 = 2;
const WX: u8 = W0 | W1;

/// Opcodes of one map with the same mandatory prefix, W values and attributes.
struct Row(u8, u8, u8, u8, &'static [u8]);

#[rustfmt::skip]
static ROWS: &[Row] = &[
    Row(1, NP, W0, X, &[0x12, 0x13, 0x16, 0x17]),
    Row(1, NP, W0, XYZ, &[0x2B]),
    Row(1, NP, W0, XYZ | B | E | K, &[0xC2]),
    Row(1, NP, W0, XYZ | BEKZ, &[0x51, 0x58, 0x59, 0x5A, 0x5C, 0x5D, 0x5E, 0x5F]),
    Row(1, NP, W0, XYZ | BKZ, &[0x14, 0x15, 0x54, 0x55, 0x56, 0x57, 0xC6]),
    Row(1, NP, W0, XYZ | KZ, &[0x10, 0x11, 0x28, 0x29]),
    Row(1, NP, W0, COMPARE | E, &[0x2E, 0x2F]),
    Row(1, NP, WX, XYZ | BEKZ, &[0x5B, 0x78, 0x79]),
    Row(1, OPSIZE, W0, XYZ, &[0xE7]),
    Row(1, OPSIZE, W0, XYZ | BEKZ, &[0x5B]),
    Row(1, OPSIZE, W0, XYZ | B | K, &[0x66, 0x76]),
    Row(1, OPSIZE, W0, XYZ | BKZ, &[0x62, 0x6A, 0x6B, 0x70, 0xFA, 0xFE]),
    Row(1, OPSIZE, W0, XYZ | KZ, &[0xD2, 0xF2]),
    Row(1, OPSIZE, WX, X, &[0x6E, 0x7E, 0xC4, 0xC5, 0xD6]),
    Row(1, OPSIZE, WX, XYZ, &[0xF6]),
    Row(1, OPSIZE, WX, XYZ | BEKZ, &[0x78, 0x79, 0x7A, 0x7B]),
    Row(1, OPSIZE, WX, XYZ | BKZ, &[0xDB, 0xDF, 0xEB, 0xEF]),
    Row(1, OPSIZE, WX, XYZ | K, &[0x64, 0x65, 0x74, 0x75]),
    Row(1, OPSIZE, WX, XYZ | KZ, &[
        0x60, 0x61, 0x63, 0x67, 0x68, 0x69, 0x6F, 0x7F, 0xD1, 0xD5, 0xD8, 0xD9, 0xDA, 0xDC, 0xDD,
        0xDE, 0xE0, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE8, 0xE9, 0xEA, 0xEC, 0xED, 0xEE, 0xF1, 0xF5,
        0xF8, 0xF9, 0xFC, 0xFD,
    ]),
    Row(1, OPSIZE, W1, X, &[0x12, 0x13, 0x16, 0x17]),
    Row(1, OPSIZE, W1, XYZ, &[0x2B]),
    Row(1, OPSIZE, W1, XYZ | B | E | K, &[0xC2]),
    Row(1, OPSIZE, W1, XYZ | BEKZ, &[0x51, 0x58, 0x59, 0x5A, 0x5C, 0x5D, 0x5E, 0x5F, 0xE6]),
    Row(1, OPSIZE, W1, XYZ | BKZ, &[
        0x14, 0x15, 0x54, 0x55, 0x56, 0x57, 0x6C, 0x6D, 0xC6, 0xD4, 0xF4, 0xFB,
    ]),
    Row(1, OPSIZE, W1, XYZ | KZ, &[0x10, 0x11, 0x28, 0x29, 0xD3, 0xF3]),
    Row(1, OPSIZE, W1, COMPARE | E, &[0x2E, 0x2F]),
    Row(1, F3, W0, XYZ | BEKZ, &[0x5B]),
    Row(1, F3, W0, XYZ | KZ, &[0x12, 0x16]),
    Row(1, F3, W0, COMPARE | E | K, &[0xC2]),
    Row(1, F3, W0, LIG | EKZ, &[0x51, 0x58, 0x59, 0x5A, 0x5C, 0x5D, 0x5E, 0x5F]),
    Row(1, F3, W0, LIG | KZ, &[0x10, 0x11]),
    Row(1, F3, WX, X, &[0x7E]),
    // The rounding field of VCVTDQ2PD and VCVTUDQ2PD is ignored.
    Row(1, F3, WX, XYZ | BEKZ, &[0x7A, 0xE6]),
    Row(1, F3, WX, XYZ | KZ, &[0x6F, 0x70, 0x7F]),
    Row(1, F3, WX, LIG | E, &[0x2A, 0x2C, 0x2D, 0x78, 0x79, 0x7B]),
    Row(1, F3, W1, COMPARE | E, &[0x2E, 0x2F]),
    Row(1, F2, W0, COMPARE | E, &[0x2E, 0x2F]),
    Row(1, F2, WX, XYZ | BEKZ, &[0x7A]),
    Row(1, F2, WX, XYZ | KZ, &[0x6F, 0x70, 0x7F]),
    // The rounding field of VCVTSI2SD and VCVTUSI2SD with W0 is ignored.
    Row(1, F2, WX, LIG | E, &[0x2A, 0x2C, 0x2D, 0x78, 0x79, 0x7B]),
    Row(1, F2, W1, XYZ | BEKZ, &[0xE6]),
    Row(1, F2, W1, XYZ | KZ, &[0x12]),
    Row(1, F2, W1, COMPARE | E | K, &[0xC2]),
    Row(1, F2, W1, LIG | EKZ, &[0x51, 0x58, 0x59, 0x5A, 0x5C, 0x5D, 0x5E, 0x5F]),
    Row(1, F2, W1, LIG | KZ, &[0x10, 0x11]),
    Row(2, NP, W0, XYZ | BKZ, &[0x50, 0x51, 0x52, 0x74, 0xD2, 0xD3]),
    Row(2, OPSIZE, W0, XYZ, &[0x2A]),
    Row(2, OPSIZE, W0, XYZ | BEKZ, &[0x67]),
    Row(2, OPSIZE, W0, XYZ | BKZ, &[
        0x0C, 0x1E, 0x2B, 0x50, 0x51, 0x52, 0x53, 0xD2, 0xD3,
    ]),
    Row(2, OPSIZE, W0, XYZ | EKZ, &[0x13]),
    Row(2, OPSIZE, W0, XYZ | K, &[0x8F]),
    Row(2, OPSIZE, W0, XYZ | KZ, &[0x18, 0x25, 0x35, 0x58, 0x78, 0x79, 0x7A, 0x7B, 0xCF]),
    Row(2, OPSIZE, WX, XYZ, &[0xDC, 0xDD, 0xDE, 0xDF]),
    Row(2, OPSIZE, WX, XYZ | BEKZ, &[
        0x2C, 0x42, 0x96, 0x97, 0x98, 0x9A, 0x9C, 0x9E, 0xA6, 0xA7, 0xA8, 0xAA, 0xAC, 0xAE, 0xB6,
        0xB7, 0xB8, 0xBA, 0xBC, 0xBE,
    ]),
    Row(2, OPSIZE, WX, XYZ | B | K, &[0x27]),
    Row(2, OPSIZE, WX, XYZ | BKZ, &[
        0x14, 0x15, 0x39, 0x3B, 0x3D, 0x3F, 0x40, 0x44, 0x45, 0x46, 0x47, 0x4C, 0x4E, 0x55, 0x64,
        0x65, 0x71, 0x73, 0x76, 0x77, 0x7E, 0x7F, 0xC4,
    ]),
    Row(2, OPSIZE, WX, XYZ | K, &[0x26, 0x90, 0x91, 0x92, 0x93, 0xA0, 0xA1, 0xA2, 0xA3]),
    Row(2, OPSIZE, WX, XYZ | KZ, &[
        0x00, 0x04, 0x0B, 0x1C, 0x1D, 0x20, 0x21, 0x22, 0x23, 0x24, 0x30, 0x31, 0x32, 0x33, 0x34,
        0x38, 0x3A, 0x3C, 0x3E, 0x54, 0x59, 0x62, 0x63, 0x66, 0x75, 0x7C, 0x7D, 0x88, 0x89, 0x8A,
        0x8B, 0x8D,
    ]),
    Row(2, OPSIZE, WX, YZ | BKZ, &[0x16, 0x36]),
    Row(2, OPSIZE, WX, YZ | KZ, &[0x19, 0x1A, 0x5A]),
    Row(2, OPSIZE, WX, Z | BEKZ, &[0xC8, 0xCA, 0xCC]),
    Row(2, OPSIZE, WX, Z | KZ, &[0x1B, 0x5B]),
    Row(2, OPSIZE, WX, Z | K, &[0xC6, 0xC7]),
    Row(2, OPSIZE, WX, LIG | EKZ, &[
        0x2D, 0x43, 0x99, 0x9B, 0x9D, 0x9F, 0xA9, 0xAB, 0xAD, 0xAF, 0xB9, 0xBB, 0xBD, 0xBF, 0xCB,
        0xCD,
    ]),
    Row(2, OPSIZE, WX, LIG | KZ, &[0x4D, 0x4F]),
    Row(2, OPSIZE, W1, XYZ | B | K, &[0x29, 0x37]),
    Row(2, OPSIZE, W1, XYZ | BKZ, &[0x0D, 0x1F, 0x28, 0x83, 0xB4, 0xB5]),
    Row(2, OPSIZE, W1, XYZ | KZ, &[0x10, 0x11, 0x12, 0x70, 0x72]),
    Row(2, F3, W0, XYZ, &[0x3A]),
    Row(2, F3, W0, XYZ | BKZ, &[0x50, 0x51, 0x52, 0x72, 0x74, 0xD2, 0xD3]),
    Row(2, F3, W0, XYZ | KZ, &[
        0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x30, 0x31, 0x32,
        0x33, 0x34, 0x35,
    ]),
    Row(2, F3, WX, XYZ, &[0x28, 0x29, 0x38, 0x39]),
    Row(2, F3, WX, XYZ | B | K, &[0x27]),
    Row(2, F3, WX, XYZ | K, &[0x26]),
    Row(2, F3, W1, XYZ, &[0x2A]),
    Row(2, F2, W0, XYZ | BKZ, &[0x50, 0x51, 0x72, 0x74]),
    Row(2, F2, W0, Z | KZ, &[0x52, 0x53, 0x9A, 0xAA]),
    Row(2, F2, W0, LIG | KZ, &[0x9B, 0xAB]),
    Row(3, NP, W0, XYZ | B | E | K, &[0xC2]),
    Row(3, NP, W0, XYZ | BEKZ, &[0x08, 0x26, 0x52, 0x56]),
    Row(3, NP, W0, XYZ | B | K, &[0x66]),
    Row(3, NP, W0, LIG | EKZ, &[0x0A, 0x27, 0x53, 0x57]),
    Row(3, NP, W0, LIG | K, &[0x67]),
    Row(3, OPSIZE, W0, X, &[0x21]),
    Row(3, OPSIZE, W0, XYZ | BEKZ, &[0x08]),
    Row(3, OPSIZE, W0, XYZ | BKZ, &[0x04]),
    Row(3, OPSIZE, W0, XYZ | EKZ, &[0x1D]),
    Row(3, OPSIZE, W0, XYZ | KZ, &[0x42]),
    Row(3, OPSIZE, W0, LIG | EKZ, &[0x0A]),
    Row(3, OPSIZE, WX, X, &[0x14, 0x15, 0x16, 0x17, 0x20, 0x22]),
    Row(3, OPSIZE, WX, XYZ, &[0x44]),
    Row(3, OPSIZE, WX, XYZ | BEKZ, &[0x26, 0x50, 0x52, 0x54, 0x56]),
    Row(3, OPSIZE, WX, XYZ | B | K, &[0x1E, 0x1F, 0x66]),
    Row(3, OPSIZE, WX, XYZ | BKZ, &[0x03, 0x25, 0x71, 0x73]),
    Row(3, OPSIZE, WX, XYZ | K, &[0x3E, 0x3F]),
    Row(3, OPSIZE, WX, XYZ | KZ, &[0x0F]),
    Row(3, OPSIZE, WX, YZ | BKZ, &[0x23, 0x43]),
    Row(3, OPSIZE, WX, YZ | KZ, &[0x18, 0x19, 0x38, 0x39]),
    Row(3, OPSIZE, WX, Z | KZ, &[0x1A, 0x1B, 0x3A, 0x3B]),
    Row(3, OPSIZE, WX, LIG | EKZ, &[0x27, 0x51, 0x53, 0x55, 0x57]),
    Row(3, OPSIZE, WX, LIG | K, &[0x67]),
    Row(3, OPSIZE, W1, XYZ | BEKZ, &[0x09]),
    Row(3, OPSIZE, W1, XYZ | BKZ, &[0x05, 0xCE, 0xCF]),
    Row(3, OPSIZE, W1, XYZ | KZ, &[0x70, 0x72]),
    Row(3, OPSIZE, W1, YZ | BKZ, &[0x00, 0x01]),
    Row(3, OPSIZE, W1, LIG | EKZ, &[0x0B]),
    Row(3, F3, W0, XYZ | KZ, &[0x42]),
    Row(3, F3, W0, COMPARE | E | K, &[0xC2]),
    Row(3, F2, W0, XYZ | B | K, &[0x66, 0xC2]),
    Row(3, F2, W0, XYZ | BKZ, &[0x08, 0x26, 0x52, 0x56]),
    Row(5, NP, W0, XYZ | BEKZ, &[
        0x51, 0x58, 0x59, 0x5A, 0x5C, 0x5D, 0x5E, 0x5F, 0x68, 0x69, 0x6A, 0x6B, 0x78, 0x79, 0x7C,
        0x7D,
    ]),
    Row(5, NP, W0, XYZ | BKZ, &[0x18, 0x1B, 0x74]),
    Row(5, NP, W0, COMPARE | E, &[0x2E, 0x2F]),
    Row(5, NP, W0, LIG | EKZ, &[0x1D]),
    Row(5, NP, WX, XYZ | BEKZ, &[0x5B, 0x6C, 0x6D]),
    Row(5, OPSIZE, W0, XYZ | BEKZ, &[
        0x1D, 0x5B, 0x68, 0x69, 0x6A, 0x6B, 0x78, 0x79, 0x7A, 0x7B, 0x7C, 0x7D,
    ]),
    Row(5, OPSIZE, W0, XYZ | BKZ, &[0x42, 0x51, 0x58, 0x59, 0x5C, 0x5D, 0x5E, 0x5F]),
    Row(5, OPSIZE, W0, COMPARE, &[0x2F]),
    Row(5, OPSIZE, WX, X, &[0x6E, 0x7E]),
    Row(5, OPSIZE, WX, XYZ | BEKZ, &[0x6C, 0x6D]),
    Row(5, OPSIZE, W1, XYZ | BEKZ, &[0x5A]),
    Row(5, F3, W0, X, &[0x6E, 0x7E]),
    Row(5, F3, W0, XYZ | BEKZ, &[0x5B, 0x7D]),
    Row(5, F3, W0, XYZ | BKZ, &[0x18, 0x1B, 0x74]),
    Row(5, F3, W0, LIG | EKZ, &[0x51, 0x58, 0x59, 0x5A, 0x5C, 0x5D, 0x5E, 0x5F]),
    Row(5, F3, W0, LIG | KZ, &[0x10, 0x11]),
    Row(5, F3, WX, LIG | E, &[0x2A, 0x2C, 0x2D, 0x6C, 0x6D, 0x78, 0x79, 0x7B]),
    Row(5, F2, W0, XYZ | BEKZ, &[0x7D]),
    Row(5, F2, W0, XYZ | BKZ, &[0x18, 0x1B, 0x68, 0x69, 0x6A, 0x6B, 0x74]),
    Row(5, F2, W0, XYZ | KZ, &[0x1E]),
    Row(5, F2, W0, COMPARE | E, &[0x2E, 0x2F]),
    Row(5, F2, WX, XYZ | BEKZ, &[0x7A]),
    Row(5, F2, WX, LIG | E, &[0x6C, 0x6D]),
    Row(5, F2, W1, LIG | EKZ, &[0x5A]),
    Row(6, NP, W0, XYZ | BKZ, &[
        0x2C, 0x4C, 0x4E, 0x98, 0x9A, 0x9C, 0x9E, 0xA8, 0xAA, 0xAC, 0xAE, 0xB8, 0xBA, 0xBC, 0xBE,
    ]),
    Row(6, NP, W0, LIG | EKZ, &[0x13]),
    Row(6, OPSIZE, W0, XYZ | BEKZ, &[
        0x13, 0x2C, 0x42, 0x96, 0x97, 0x98, 0x9A, 0x9C, 0x9E, 0xA6, 0xA7, 0xA8, 0xAA, 0xAC, 0xAE,
        0xB6, 0xB7, 0xB8, 0xBA, 0xBC, 0xBE,
    ]),
    Row(6, OPSIZE, W0, XYZ | BKZ, &[0x4C, 0x4E]),
    Row(6, OPSIZE, W0, LIG | EKZ, &[
        0x2D, 0x43, 0x99, 0x9B, 0x9D, 0x9F, 0xA9, 0xAB, 0xAD, 0xAF, 0xB9, 0xBB, 0xBD, 0xBF,
    ]),
    Row(6, OPSIZE, W0, LIG | KZ, &[0x4D, 0x4F]),
    Row(6, F3, W0, XYZ | BEKZ, &[0x56, 0xD6]),
    Row(6, F3, W0, LIG | EKZ, &[0x57, 0xD7]),
    Row(6, F2, W0, XYZ | BEKZ, &[0x56, 0xD6]),
    Row(6, F2, W0, LIG | EKZ, &[0x57, 0xD7]),
];

/// Attributes per map, opcode, mandatory prefix and W. Zero: not defined.
static FORMS: [[[u8; 8]; 256]; 7] = build_forms();

const fn build_forms() -> [[[u8; 8]; 256]; 7] {
    let mut forms = [[[0; 8]; 256]; 7];
    let mut row = 0;
    while row < ROWS.len() {
        let Row(map, pp, w, attributes, opcodes) = &ROWS[row];
        let mut index = 0;
        while index < opcodes.len() {
            let mut value = 0;
            while value < 2 {
                if *w & (1 << value) != 0 {
                    forms[*map as usize][opcodes[index] as usize][*pp as usize * 2 + value] =
                        *attributes;
                }
                value += 1;
            }
            index += 1;
        }
        row += 1;
    }
    forms
}

/// Fields of an EVEX vector instruction in their encoded form.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EvexForm {
    pub map: u8,
    pub pp: u8,
    pub w: bool,
    /// EVEX.L'L.
    pub length: u8,
    /// EVEX.b.
    pub broadcast: bool,
    /// EVEX.aaa.
    pub mask: u8,
    /// EVEX.z.
    pub zeroing: bool,
    /// Register that EVEX.V' and EVEX.vvvv select.
    pub vvvv: u8,
    /// Extension of ModRM.reg by EVEX.R' and EVEX.R: 0, 8, 16 or 24.
    pub reg_high: u8,
    /// Whether the CPU has the general registers R16 to R31.
    pub apx: bool,
    pub opcode: u8,
    pub modrm: u8,
}

impl EvexForm {
    /// Fields of the instruction whose opcode has just been consumed. A ModR/M
    /// byte that cannot be fetched counts as a register form; its handler
    /// reports the fetch fault.
    pub(crate) fn decode(ctx: &InsnContext, map: u8, opcode: u8, apx: bool) -> Option<Self> {
        let prefix = ctx.evex.as_ref()?;
        Some(Self {
            map,
            pp: prefix.pp,
            w: prefix.w,
            length: prefix.ll,
            broadcast: prefix.broadcast,
            mask: prefix.aaa,
            zeroing: prefix.z,
            vvvv: ctx.evex_vvvv(),
            reg_high: ctx.evex_dest_reg(),
            apx,
            opcode,
            modrm: ctx.peek_u8().unwrap_or(0xC0),
        })
    }

    /// Whether a register field selects no operand or a register that does not
    /// exist (SDM Vol. 2, Table 2-41).
    fn has_reserved_register_field(&self) -> bool {
        let Self {
            map, pp, opcode, ..
        } = *self;
        let vvvv = if evex_has_vector_index(map, opcode) {
            self.vvvv & 0xF
        } else {
            self.vvvv
        };
        (vvvv != 0 && evex_vvvv_is_unused(map, pp, opcode, self.modrm))
            || (self.reg_high != 0 && evex_reg_is_opmask(map, pp, opcode))
            || (self.reg_high >= 16 && !self.apx && evex_reg_is_general(map, pp, opcode))
    }

    /// Attributes of the shift groups 12 to 14, which depend on ModRM.reg.
    fn shift_group(&self) -> u8 {
        if self.pp != OPSIZE {
            return 0;
        }
        match (self.opcode, (self.modrm >> 3) & 7, self.w) {
            // VPSRLW, VPSRAW, VPSLLW
            (0x71, 2 | 4 | 6, _) => XYZ | KZ,
            // VPROR and VPROL, VPSRAD and VPSRAQ
            (0x72, 0 | 1 | 4, _) => XYZ | BKZ,
            // VPSRLD, VPSLLD
            (0x72, 2 | 6, false) => XYZ | BKZ,
            // VPSRLQ, VPSLLQ
            (0x73, 2 | 6, true) => XYZ | BKZ,
            // VPSRLDQ, VPSLLDQ
            (0x73, 3 | 7, _) => XYZ,
            _ => 0,
        }
    }

    /// Whether the encoding fields form a combination that raises #UD. Opcodes
    /// that the table does not list are left to their handlers.
    pub(crate) fn is_reserved(&self) -> bool {
        let Some(forms) = FORMS.get(usize::from(self.map)) else {
            return false;
        };
        let forms = &forms[usize::from(self.opcode)];
        let attributes = if self.map == 1 && matches!(self.opcode, 0x71..=0x73) {
            self.shift_group()
        } else if *forms == [0; 8] {
            return false;
        } else {
            forms[usize::from(self.pp) * 2 + usize::from(self.w)]
        };
        let has = |flag: u8| attributes & flag != 0;
        let memory = self.modrm >> 6 != 3;
        // With static rounding or SAE, L'L does not hold the vector length.
        let length_is_rounding = self.broadcast && !memory;
        let length_is_valid =
            length_is_rounding || has(LIG) || (self.length < 3 && has(1 << self.length));
        attributes == 0
            || !length_is_valid
            || (self.broadcast && !has(if memory { B } else { E }))
            || (self.mask != 0 && !has(K))
            || (self.zeroing && (!has(ZM) || self.mask == 0 || self.has_memory_destination()))
            || self.has_reserved_register_field()
    }

    /// Whether EVEX.L'L selects a rounding mode or is ignored, so that packed
    /// arithmetic operates on 512 bits. Comparisons and conversions decode this
    /// in their handlers.
    pub(crate) fn has_implied_512_bit_length(&self) -> bool {
        let packed_arithmetic = match self.map {
            1 | 5 => self.pp < F3 && matches!(self.opcode, 0x51 | 0x58 | 0x59 | 0x5C..=0x5F),
            // VEXP2, VRCP28 and VRSQRT28 have no shorter packed forms.
            2 if matches!(self.opcode, 0xC8 | 0xCA | 0xCC) => true,
            2 | 6 => {
                matches!(self.opcode, 0x2C | 0x42 | 0x96..=0xBF)
                    && FORMS[usize::from(self.map)][usize::from(self.opcode)]
                        [usize::from(self.pp) * 2 + usize::from(self.w)]
                        & XYZ
                        == XYZ
            }
            3 => matches!(self.opcode, 0x08 | 0x09 | 0x26 | 0x50 | 0x52 | 0x54 | 0x56),
            _ => false,
        };
        packed_arithmetic && self.broadcast && self.modrm >> 6 == 3
    }

    /// Whether ModRM.rm is the destination and addresses memory.
    pub(crate) fn has_memory_destination(&self) -> bool {
        self.modrm >> 6 != 3
            && match self.map {
                1 => matches!(self.opcode, 0x11 | 0x29 | 0x7F),
                // Down-converting moves and compressing stores.
                2 => match self.opcode {
                    0x10..=0x15 | 0x20..=0x25 | 0x30..=0x35 => self.pp == F3,
                    0x63 | 0x8A | 0x8B => true,
                    _ => false,
                },
                3 => matches!(self.opcode, 0x19 | 0x1B | 0x1D | 0x39 | 0x3B),
                5 => self.opcode == 0x11,
                _ => false,
            }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// VADDPS xmm, xmm, xmm.
    const ADDPS: EvexForm = EvexForm {
        map: 1,
        pp: NP,
        w: false,
        length: 0,
        broadcast: false,
        mask: 0,
        zeroing: false,
        vvvv: 0,
        reg_high: 0,
        apx: false,
        opcode: 0x58,
        modrm: 0xC0,
    };

    #[test]
    fn packed_arithmetic_checks_every_field() {
        assert!(!ADDPS.is_reserved());
        for length in 0..4 {
            assert_eq!(EvexForm { length, ..ADDPS }.is_reserved(), length == 3);
            let rounding = EvexForm {
                length,
                broadcast: true,
                ..ADDPS
            };
            assert!(!rounding.is_reserved());
            let memory = EvexForm {
                modrm: 0x03,
                ..rounding
            };
            assert_eq!(memory.is_reserved(), length == 3);
        }
        assert!(EvexForm { w: true, ..ADDPS }.is_reserved());
        let zeroing = EvexForm {
            zeroing: true,
            ..ADDPS
        };
        assert!(zeroing.is_reserved());
        assert!(!EvexForm { mask: 1, ..zeroing }.is_reserved());
    }

    #[test]
    fn scalar_comparisons_reserve_a_length_that_other_scalars_ignore() {
        let scalar = |opcode, length, broadcast| EvexForm {
            pp: F3,
            opcode,
            length,
            broadcast,
            ..ADDPS
        };
        for length in 0..4 {
            // VCMPSS and VADDSS.
            assert_eq!(scalar(0xC2, length, false).is_reserved(), length == 3);
            assert!(!scalar(0xC2, length, true).is_reserved());
            assert!(!scalar(0x58, length, false).is_reserved());
            // VUCOMISS xmm, m32.
            let memory = |broadcast| EvexForm {
                pp: NP,
                modrm: 0x03,
                ..scalar(0x2E, length, broadcast)
            };
            assert_eq!(memory(false).is_reserved(), length == 3);
            assert!(memory(true).is_reserved());
        }
    }

    #[test]
    fn static_rounding_implies_512_bits_for_packed_arithmetic_only() {
        let rounding = EvexForm {
            length: 1,
            broadcast: true,
            ..ADDPS
        };
        assert!(rounding.has_implied_512_bit_length());
        assert!(!EvexForm { pp: F3, ..rounding }.has_implied_512_bit_length());
        assert!(
            !EvexForm {
                modrm: 0x03,
                ..rounding
            }
            .has_implied_512_bit_length()
        );
        assert!(!ADDPS.has_implied_512_bit_length());
        let fma = |opcode| EvexForm {
            map: 2,
            pp: OPSIZE,
            opcode,
            ..rounding
        };
        assert!(fma(0x98).has_implied_512_bit_length());
        assert!(!fma(0x99).has_implied_512_bit_length());
        // VRCP28PS and VRCP28SS.
        assert!(fma(0xCA).has_implied_512_bit_length());
        assert!(!fma(0xCB).has_implied_512_bit_length());
    }

    #[test]
    fn memory_destinations_do_not_accept_zeroing() {
        let store = EvexForm {
            opcode: 0x11,
            modrm: 0x03,
            mask: 1,
            ..ADDPS
        };
        assert!(!store.is_reserved());
        assert!(
            EvexForm {
                zeroing: true,
                ..store
            }
            .is_reserved()
        );
        let register = EvexForm {
            modrm: 0xC3,
            zeroing: true,
            ..store
        };
        assert!(!register.is_reserved());
    }

    #[test]
    fn shift_groups_depend_on_their_extension() {
        let group = |opcode, digit: u8, w| EvexForm {
            pp: OPSIZE,
            opcode,
            w,
            modrm: 0xC0 | (digit << 3),
            ..ADDPS
        };
        assert!(!group(0x72, 2, false).is_reserved());
        assert!(group(0x72, 2, true).is_reserved());
        assert!(!group(0x72, 4, true).is_reserved());
        assert!(!group(0x73, 3, false).is_reserved());
        assert!(group(0x73, 2, false).is_reserved());
        assert!(group(0x71, 0, false).is_reserved());
    }

    #[test]
    fn register_fields_without_an_operand_are_reserved() {
        let vvvv = |vvvv| EvexForm { vvvv, ..ADDPS };
        assert!(!vvvv(31).is_reserved());
        let sqrt = |vvvv| EvexForm {
            opcode: 0x51,
            vvvv,
            ..ADDPS
        };
        assert!(!sqrt(0).is_reserved());
        for register in [1, 8, 16] {
            assert!(sqrt(register).is_reserved());
        }

        // VPGATHERDD extends its index with EVEX.V'.
        let gather = |vvvv| EvexForm {
            map: 2,
            pp: OPSIZE,
            opcode: 0x90,
            modrm: 0x04,
            mask: 1,
            vvvv,
            ..ADDPS
        };
        assert!(!gather(16).is_reserved());
        assert!(gather(17).is_reserved());
    }

    #[test]
    fn opmask_and_general_registers_limit_the_reg_field() {
        // VPTESTMD k, xmm, xmm.
        let test = |reg_high| EvexForm {
            map: 2,
            pp: OPSIZE,
            opcode: 0x27,
            reg_high,
            ..ADDPS
        };
        assert!(!test(0).is_reserved());
        assert!(test(8).is_reserved());
        assert!(test(16).is_reserved());
        // VCVTSS2SI r32, xmm.
        let convert = |reg_high, apx| EvexForm {
            pp: F3,
            opcode: 0x2D,
            reg_high,
            apx,
            ..ADDPS
        };
        assert!(!convert(8, false).is_reserved());
        assert!(convert(16, false).is_reserved());
        assert!(!convert(24, true).is_reserved());
    }

    #[test]
    fn unlisted_opcodes_are_left_to_their_handlers() {
        // VP2INTERSECTD has its own checks.
        let intersect = EvexForm {
            map: 2,
            pp: F2,
            opcode: 0x68,
            length: 3,
            ..ADDPS
        };
        assert!(!intersect.is_reserved());
        assert!(!EvexForm { map: 4, ..ADDPS }.is_reserved());
    }
}
