//! Advanced SIMD instruction words for x86 vector lowering.
//!
//! The constants are complete words with every register field zero and, unless a
//! comment says otherwise, `Q = 1` and `size = 00`. The emitters add the size and
//! the registers. All of them leave NZCV alone.

use super::super::Aarch64Lowerer;

// Three registers of the same shape, `size` in bits 23:22.
pub(super) const ADD: u32 = 0x4e20_8400;
pub(super) const SUB: u32 = 0x6e20_8400;
pub(super) const MUL: u32 = 0x4e20_9c00;
pub(super) const MLA: u32 = 0x4e20_9400;
pub(super) const MLS: u32 = 0x6e20_9400;
pub(super) const CMGT: u32 = 0x4e20_3400;
pub(super) const CMGE: u32 = 0x4e20_3c00;
pub(super) const CMHI: u32 = 0x6e20_3400;
pub(super) const CMHS: u32 = 0x6e20_3c00;
pub(super) const CMEQ: u32 = 0x6e20_8c00;
pub(super) const CMTST: u32 = 0x4e20_8c00;
pub(super) const SMAX: u32 = 0x4e20_6400;
pub(super) const SMIN: u32 = 0x4e20_6c00;
pub(super) const UMAX: u32 = 0x6e20_6400;
pub(super) const UMIN: u32 = 0x6e20_6c00;
pub(super) const UABD: u32 = 0x6e20_7400;
pub(super) const UHADD: u32 = 0x6e20_0400;
pub(super) const URHADD: u32 = 0x6e20_1400;
pub(super) const SRHADD: u32 = 0x4e20_1400;
pub(super) const UQADD: u32 = 0x6e20_0c00;
pub(super) const SQADD: u32 = 0x4e20_0c00;
pub(super) const UQSUB: u32 = 0x6e20_2c00;
pub(super) const SQSUB: u32 = 0x4e20_2c00;
pub(super) const SSHL: u32 = 0x4e20_4400;
pub(super) const USHL: u32 = 0x6e20_4400;
pub(super) const ADDP: u32 = 0x4e20_bc00;
pub(super) const ZIP1: u32 = 0x4e00_3800;
pub(super) const ZIP2: u32 = 0x4e00_7800;
pub(super) const UZP1: u32 = 0x4e00_1800;
pub(super) const UZP2: u32 = 0x4e00_5800;
pub(super) const TRN1: u32 = 0x4e00_2800;
pub(super) const TRN2: u32 = 0x4e00_6800;

// Three registers, source lanes twice (long) or once (wide) as narrow as the
// result. `Q` selects the upper half of the narrow sources; it is 0 here.
pub(super) const SMLAL: u32 = 0x0e20_8000;
pub(super) const SMULL: u32 = 0x0e20_c000;
pub(super) const UMULL: u32 = 0x2e20_c000;
pub(super) const PMULL: u32 = 0x0e20_e000;
pub(super) const UABDL: u32 = 0x2e20_7000;
/// The `Q` bit, which selects the upper half in long and narrow instructions.
pub(super) const UPPER: u32 = 1 << 30;

// Bitwise, no size field.
pub(super) const AND: u32 = 0x4e20_1c00;
pub(super) const BIC: u32 = 0x4e60_1c00;
pub(super) const ORR: u32 = 0x4ea0_1c00;
pub(super) const ORN: u32 = 0x4ee0_1c00;
pub(super) const EOR: u32 = 0x6e20_1c00;
pub(super) const BSL: u32 = 0x6e60_1c00;
pub(super) const BIT: u32 = 0x6ea0_1c00;
pub(super) const BIF: u32 = 0x6ee0_1c00;

// Floating point, bit 22 set for double precision.
pub(super) const FADD: u32 = 0x4e20_d400;
pub(super) const FSUB: u32 = 0x4ea0_d400;
pub(super) const FMUL: u32 = 0x6e20_dc00;
pub(super) const FDIV: u32 = 0x6e20_fc00;
pub(super) const FMAX: u32 = 0x4e20_f400;
pub(super) const FMIN: u32 = 0x4ea0_f400;
pub(super) const FMLA: u32 = 0x4e20_cc00;
pub(super) const FMLS: u32 = 0x4ea0_cc00;
pub(super) const FCMEQ: u32 = 0x4e20_e400;
pub(super) const FCMGE: u32 = 0x6e20_e400;
pub(super) const FCMGT: u32 = 0x6ea0_e400;
pub(super) const FADDP: u32 = 0x6e20_d400;

// Two registers, `size` in bits 23:22.
pub(super) const REV64: u32 = 0x4e20_0800;
pub(super) const REV32: u32 = 0x6e20_0800;
pub(super) const CLZ: u32 = 0x6e20_4800;
pub(super) const CNT: u32 = 0x4e20_5800;
pub(super) const NOT: u32 = 0x6e20_5800;
pub(super) const CMEQ_ZERO: u32 = 0x4e20_9800;
pub(super) const CMLT_ZERO: u32 = 0x4e20_a800;
pub(super) const ABS: u32 = 0x4e20_b800;
pub(super) const NEG: u32 = 0x6e20_b800;
pub(super) const SADDLP: u32 = 0x4e20_2800;
pub(super) const UADDLP: u32 = 0x6e20_2800;
/// Narrowing, `Q = 0`.
pub(super) const XTN: u32 = 0x0e21_2800;
pub(super) const SQXTN: u32 = 0x0e21_4800;
pub(super) const SQXTUN: u32 = 0x2e21_2800;
pub(super) const UQXTN: u32 = 0x2e21_4800;

// Floating point with two registers, bit 22 set for double precision.
pub(super) const FRINTN: u32 = 0x4e21_8800;
pub(super) const FRINTM: u32 = 0x4e21_9800;
pub(super) const FRINTP: u32 = 0x4ea1_8800;
pub(super) const FRINTZ: u32 = 0x4ea1_9800;
pub(super) const FRINTX: u32 = 0x6e21_9800;
pub(super) const FRINTI: u32 = 0x6ea1_9800;
pub(super) const FRINT32X: u32 = 0x6e21_e800;
pub(super) const FRINT32Z: u32 = 0x4e21_e800;
pub(super) const FRINT64X: u32 = 0x6e21_f800;
pub(super) const FRINT64Z: u32 = 0x4e21_f800;
pub(super) const FCVTNS: u32 = 0x4e21_a800;
pub(super) const FCVTZS: u32 = 0x4ea1_b800;
pub(super) const FCVTZU: u32 = 0x6ea1_b800;
pub(super) const SCVTF: u32 = 0x4e21_d800;
pub(super) const UCVTF: u32 = 0x6e21_d800;
pub(super) const FSQRT: u32 = 0x6ea1_f800;
pub(super) const FNEG: u32 = 0x6ea0_f800;
/// `FCVTL Vd.2D, Vn.2S` and `FCVTN Vd.2S, Vn.2D`, `Q = 0`.
pub(super) const FCVTL: u32 = 0x0e61_7800;
pub(super) const FCVTN: u32 = 0x0e61_6800;
/// `FCVTL Vd.4S, Vn.4H` and `FCVTN Vd.4H, Vn.4S`, `Q = 0`.
pub(super) const FCVTL_HALF: u32 = 0x0e21_7800;
pub(super) const FCVTN_HALF: u32 = 0x0e21_6800;

// Shifts by an immediate, `immh:immb` in bits 22:16 is zero here.
pub(super) const SSHR: u32 = 0x4f00_0400;
pub(super) const USHR: u32 = 0x6f00_0400;
pub(super) const SHL: u32 = 0x4f00_5400;
pub(super) const SLI: u32 = 0x6f00_5400;
pub(super) const SRI: u32 = 0x6f00_4400;
/// Long and narrow shifts, `Q = 0`.
pub(super) const SSHLL: u32 = 0x0f00_a400;
pub(super) const USHLL: u32 = 0x2f00_a400;
pub(super) const SHRN: u32 = 0x0f00_8400;
pub(super) const RSHRN: u32 = 0x0f00_8c00;

/// Table lookup with one register. Bits 14:13 are the number of further ones.
pub(super) const TBL1: u32 = 0x4e00_0000;

// Across lanes, `size` in bits 23:22.
pub(super) const ADDV: u32 = 0x4e31_b800;
pub(super) const UMINV: u32 = 0x6e31_a800;
pub(super) const UMAXV: u32 = 0x6e30_a800;

// Cryptography.
pub(super) const AESE: u32 = 0x4e28_4800;
pub(super) const AESD: u32 = 0x4e28_5800;
pub(super) const AESMC: u32 = 0x4e28_6800;
pub(super) const AESIMC: u32 = 0x4e28_7800;
pub(super) const SHA1C: u32 = 0x5e00_0000;
pub(super) const SHA1P: u32 = 0x5e00_1000;
pub(super) const SHA1M: u32 = 0x5e00_2000;
pub(super) const SHA1H: u32 = 0x5e28_0800;
pub(super) const SHA256H: u32 = 0x5e00_4000;
pub(super) const SHA256H2: u32 = 0x5e00_5000;
pub(super) const SHA256SU0: u32 = 0x5e28_2800;

// Dot products and matrix multiply, `size = 10`.
pub(super) const SDOT: u32 = 0x4e80_9400;
pub(super) const UDOT: u32 = 0x6e80_9400;
pub(super) const USDOT: u32 = 0x4e80_9c00;

/// `MOVI Vd.2D, #0`.
const MOVI_ZERO: u32 = 0x6f00_e400;

/// The size field for lanes of `bytes` bytes.
pub(super) const fn lane_size(bytes: u32) -> u32 {
    bytes.trailing_zeros()
}

/// The form of a floating-point instruction for lanes of `lane` bytes. `word`
/// is the form for four single-precision lanes.
pub(super) const fn vector_fp(word: u32, lane: u32) -> u32 {
    let has_three_operands = word & (1 << 10) != 0;
    match lane {
        2 if has_three_operands => (word & !(1 << 21) & !(0b11 << 14)) | (1 << 22),
        2 => word | (0b1011 << 19),
        4 => word,
        _ => word | (1 << 22),
    }
}

/// The scalar form of a floating-point instruction. It clears the rest of its
/// destination, or keeps it while FPCR.NEP is set. `word` is the form for four
/// single-precision lanes.
pub(super) const fn scalar_fp(word: u32, lane: u32) -> u32 {
    let base = match word {
        FADD => 0x1e20_2800,
        FSUB => 0x1e20_3800,
        FMUL => 0x1e20_0800,
        FDIV => 0x1e20_1800,
        FMAX => 0x1e20_4800,
        FMIN => 0x1e20_5800,
        FSQRT => 0x1e21_c000,
        FNEG => 0x1e21_4000,
        FRINTN => 0x1e24_4000,
        FRINTP => 0x1e24_c000,
        FRINTM => 0x1e25_4000,
        FRINTZ => 0x1e25_c000,
        FRINTX => 0x1e27_4000,
        FRINTI => 0x1e27_c000,
        FRINT32Z => 0x1e28_4000,
        FRINT32X => 0x1e28_c000,
        FRINT64Z => 0x1e29_4000,
        FRINT64X => 0x1e29_c000,
        // The other instructions have a scalar form with the same fields.
        _ => return vector_fp(word, lane) | (1 << 28),
    };
    base | fp_type(lane)
}

/// Whether a floating-point instruction belongs to FEAT_FP16. The conversions
/// between half precision and other formats do not.
pub(super) const fn needs_fp16(word: u32) -> bool {
    // The vector forms and the scalar forms in the vector encoding space.
    let is_vector = word & 0x9f60_c400 == 0x0e40_0400 || word & 0x9f7e_0c00 == 0x0e78_0800;
    let is_scalar_vector = word & 0xdf60_c400 == 0x5e40_0400 || word & 0xdf7e_0c00 == 0x5e78_0800;
    let is_half = word & 0x7ec0_0000 == 0x1ec0_0000;
    let is_precision_conversion = word & 0xff3e_7c00 == 0x1e22_4000;
    is_vector || is_scalar_vector || is_half && !is_precision_conversion
}

/// The `ftype` field of scalar floating-point instructions.
pub(super) const fn fp_type(lane: u32) -> u32 {
    match lane {
        2 => 0b11 << 22,
        4 => 0,
        _ => 0b01 << 22,
    }
}

impl Aarch64Lowerer {
    /// Three-register instruction without a size field.
    pub(super) fn v3(&mut self, base: u32, d: u8, n: u8, m: u8) {
        self.emit(base | (u32::from(m) << 16) | (u32::from(n) << 5) | u32::from(d));
    }

    pub(super) fn v_mov(&mut self, d: u8, n: u8) {
        if d != n {
            self.v3(ORR, d, n, n);
        }
    }

    /// Fill `d` with a constant if one instruction can create it.
    pub(super) fn v_immediate(&mut self, d: u8, bytes: [u8; 16]) -> bool {
        let (low, high) = bytes.split_at(8);
        let pattern = low
            .iter()
            .rev()
            .fold(0, |value, byte| (value << 8) | u64::from(*byte));
        if low != high {
            return false;
        }
        let word = modified_immediate(pattern);
        if let Some(word) = word {
            self.emit(word | u32::from(d));
        }
        word.is_some()
    }

    /// Load or store the low `bytes` bytes of `t` at `[xn, #offset]`.
    pub(super) fn v_ldst(&mut self, t: u8, n: u8, offset: u32, bytes: u32, load: bool) {
        debug_assert!(offset % bytes == 0 && offset / bytes < 4096);
        let (size, opc) = match bytes {
            1 => (0, u32::from(load)),
            2 => (1, u32::from(load)),
            4 => (2, u32::from(load)),
            8 => (3, u32::from(load)),
            _ => (0, 2 | u32::from(load)),
        };
        self.emit(
            (size << 30)
                | 0x3d00_0000
                | (opc << 22)
                | ((offset / bytes) << 10)
                | (u32::from(n) << 5)
                | u32::from(t),
        );
    }

    /// Load or store two 128-bit registers at `[xn, #offset]`.
    pub(super) fn v_ldst_pair(&mut self, t: u8, t2: u8, n: u8, offset: i32, load: bool) {
        debug_assert!(offset % 16 == 0 && (-1024..1024).contains(&offset));
        let base = if load { 0xad40_0000 } else { 0xad00_0000 };
        let imm = ((offset / 16) as u32 & 0x7f) << 15;
        self.emit(base | imm | (u32::from(t2) << 10) | (u32::from(n) << 5) | u32::from(t));
    }

    /// Load or store two 64-bit general-purpose registers at `[xn, #offset]`.
    pub(super) fn x_ldst_pair(&mut self, t: u8, t2: u8, n: u8, offset: i32, load: bool) {
        debug_assert!(offset % 8 == 0 && (-512..512).contains(&offset));
        let base = if load { 0xa940_0000 } else { 0xa900_0000 };
        let imm = ((offset / 8) as u32 & 0x7f) << 15;
        self.emit(base | imm | (u32::from(t2) << 10) | (u32::from(n) << 5) | u32::from(t));
    }
}

/// `MOVI`/`MVNI` word for a repeated 64-bit pattern, if there is one.
fn modified_immediate(pattern: u64) -> Option<u32> {
    let imm8 = |value: u32| ((value >> 5) << 16) | ((value & 0x1f) << 5);
    if pattern == 0 {
        return Some(MOVI_ZERO);
    }
    let bytes = pattern.to_le_bytes();
    if bytes.iter().all(|byte| *byte == bytes[0]) {
        return Some(0x4f00_e400 | imm8(u32::from(bytes[0])));
    }
    if bytes.iter().all(|byte| matches!(byte, 0 | 0xff)) {
        let mask = bytes.iter().enumerate().fold(0, |mask, (index, byte)| {
            mask | (u32::from(byte & 1) << index)
        });
        return Some(0x6f00_e400 | imm8(mask));
    }
    let word = pattern as u32;
    if word != (pattern >> 32) as u32 {
        return None;
    }
    let half = word & 0xffff;
    if half == word >> 16 {
        for (shift, cmode) in [(0, 0x8), (8, 0xa)] {
            if half & !(0xff << shift) == 0 {
                return Some(0x4f00_0400 | (cmode << 12) | imm8(half >> shift));
            }
            if !half & 0xffff & !(0xff << shift) == 0 {
                return Some(0x6f00_0400 | (cmode << 12) | imm8((!half & 0xffff) >> shift));
            }
        }
    }
    for shift in [0, 8, 16, 24] {
        if word & !(0xff << shift) == 0 {
            return Some(0x4f00_0400 | ((shift / 4) << 12) | imm8(word >> shift));
        }
        if !word & !(0xff << shift) == 0 {
            return Some(0x6f00_0400 | ((shift / 4) << 12) | imm8(!word >> shift));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::SmirLowerer;

    fn words(emit: impl FnOnce(&mut Aarch64Lowerer)) -> Vec<u32> {
        let mut lowerer = Aarch64Lowerer::new();
        emit(&mut lowerer);
        let code = lowerer.finalize().unwrap();
        code.chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect()
    }

    /// Expected words come from `llvm-mc -triple=aarch64 -mattr=+all`.
    #[test]
    fn emitted_words_match_llvm_mc() {
        let words = words(|l| {
            l.v3(CMEQ, 1, 2, 3);
            l.v3(vector_fp(FADD, 8), 0, 0, 0);
            l.v_mov(0, 1);
            l.v_mov(1, 1);
            l.v_ldst(0, 0, 16, 16, true);
            l.v_ldst(0, 0, 4, 4, true);
            l.v_ldst(0, 0, 0, 1, false);
            l.v_ldst_pair(0, 0, 0, 32, false);
            l.x_ldst_pair(0, 1, 2, 16, true);
        });
        let expected = [
            0x6e23_8c41,
            0x4e60_d400,
            0x4ea1_1c20,
            0x3dc0_0400,
            0xbd40_0400,
            0x3d00_0000,
            0xad01_0000,
            0xa941_0440,
        ];
        assert_eq!(words, expected);
    }

    /// The words come from `llvm-mc -triple=aarch64 -mattr=+fullfp16`.
    #[test]
    fn half_precision_arithmetic_needs_fp16() {
        for word in [
            vector_fp(FADD, 2),
            vector_fp(FMLA, 2),
            vector_fp(FCMGT, 2),
            vector_fp(FNEG, 2),
            vector_fp(FRINTX, 2),
            vector_fp(FCVTZS, 2),
            vector_fp(SCVTF, 2) & !UPPER,
            scalar_fp(FADD, 2),
            scalar_fp(FSQRT, 2),
            scalar_fp(FCMEQ, 2),
            0x1ee6_0820, // fmul h0, h1, h6
            0x1fc2_0c20, // fmadd h0, h1, h2, h3
            0x9ee3_0020, // ucvtf h0, x1
            0x9ef8_0020, // fcvtzs x0, h1
            0x1ee2_2020, // fcmp h1, h2
        ] {
            assert!(needs_fp16(word), "{word:#010x}");
        }
        for word in [
            vector_fp(FADD, 4),
            vector_fp(FMLA, 8),
            vector_fp(FCMGT, 8),
            vector_fp(FNEG, 8),
            vector_fp(FCVTZS, 8),
            scalar_fp(FADD, 4),
            scalar_fp(FCMEQ, 8),
            FCVTL_HALF,
            FCVTN_HALF | UPPER,
            0x1ee2_4020, // fcvt s0, h1
            0x1ee2_c020, // fcvt d0, h1
            0x1e23_c020, // fcvt h0, s1
            0x1e63_c020, // fcvt h0, d1
            0x4e62_8420, // add v0.8h, v1.8h, v2.8h
            0x4e02_0420, // dup v0.8h, v1.h[0]
        ] {
            assert!(!needs_fp16(word), "{word:#010x}");
        }
    }

    #[test]
    fn constants_use_the_shortest_form() {
        for (pattern, word) in [
            (0, 0x6f00_e400),
            (u64::MAX, 0x4f07_e7e0),
            (0x0000_00ff_0000_00ff, 0x4f07_07e0),
            (0xff00_0000_ff00_0000, 0x4f07_67e0),
            (0x00ff_00ff_00ff_00ff, 0x6f02_e6a0),
            (0xffff_ff00_ffff_ff00, 0x6f07_07e0),
            (0xff00_ff00_ff00_ff00, 0x6f05_e540),
        ] {
            // Byte masks and shifted immediates can encode the same pattern.
            let actual = modified_immediate(pattern).unwrap();
            if word != actual {
                assert_eq!(expand(actual), pattern, "{pattern:#x}");
            }
            assert_eq!(expand(word), pattern, "{pattern:#x}");
        }
        for pattern in [
            0x8000_0000_8000_0000,
            0x0001_0001_0001_0001,
            0x7fff_7fff_7fff_7fff,
        ] {
            assert_eq!(expand(modified_immediate(pattern).unwrap()), pattern);
        }
        assert_eq!(modified_immediate(0x8000_0000_0000_0000), None);
        assert_eq!(modified_immediate(0x7fff_ffff_7fff_ffff), Some(0x6f04_6400));
    }

    /// `AdvSIMDExpandImm` for the forms that [`modified_immediate`] produces.
    fn expand(word: u32) -> u64 {
        let imm8 = (((word >> 16) & 7) << 5) | ((word >> 5) & 0x1f);
        let (op, cmode) = ((word >> 29) & 1, (word >> 12) & 0xf);
        let repeat32 = |value: u32| (u64::from(value) << 32) | u64::from(value);
        let value = match cmode {
            0x0 | 0x2 | 0x4 | 0x6 => repeat32(imm8 << (cmode * 4)),
            0x8 | 0xa => {
                let half = imm8 << ((cmode - 8) * 4);
                repeat32(half | (half << 16))
            }
            0xe if op == 0 => return u64::from(imm8) * 0x0101_0101_0101_0101,
            0xe => {
                return (0..8)
                    .filter(|bit| imm8 & (1 << bit) != 0)
                    .fold(0, |value, bit| value | (0xff << (bit * 8)));
            }
            _ => panic!("cmode {cmode:#x}"),
        };
        if op == 1 { !value } else { value }
    }
}
