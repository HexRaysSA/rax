//! SVE instructions that have simpler equivalents while the vector length is 128
//! bits.
//!
//! An instruction without a governing predicate then has the effect of an
//! Advanced SIMD instruction with the same registers, and an element count is a
//! constant. Arm DDI 0602 lists the encodings of both.

use super::*;
use crate::aarch64::execute::math::sve_pattern_count;
use crate::aarch64::execute::sve::admission::{Access, selected};
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{ArmHostAccess, OpKind};
use rax_smir::ir::types::{Address, ArchReg, ArmReg, DispSize, OpWidth, SrcOperand, VReg};

const VECTOR_BYTES: i64 = 16;

/// What native code does for an SVE instruction.
#[derive(Clone, Debug)]
pub(super) enum Equivalent {
    /// This Advanced SIMD instruction.
    Vector(u32),
    /// This operation on general-purpose registers or memory.
    Operation(OpKind),
}

/// The equivalent of `word`, or `None` if there is none, `word` is not an SVE
/// instruction, or a CPU with `features` does not execute it.
pub(super) fn equivalent(word: u32, features: ArmFeatures) -> Option<Equivalent> {
    if word >> 25 & 15 != 0b0010 {
        return None;
    }
    match selected(word, features)?.access {
        Access::Sve if features.contains(ArmFeatures::SVE) => {}
        // ADDSVL, ADDSPL and RDSVL. Streaming vectors have the same length.
        Access::Sme if features.contains(ArmFeatures::SME) => {
            let count = element_count(word & !(1 << 11), VECTOR_BYTES);
            return count.map(Equivalent::Operation);
        }
        _ => return None,
    }
    vector_arithmetic(word)
        .or_else(|| vector_permutation(word))
        .or_else(|| vector_immediate(word))
        .or_else(|| element_product(word))
        .map(Equivalent::Vector)
        .or_else(|| {
            element_count(word, VECTOR_BYTES)
                .or_else(|| register_transfer(word))
                .map(Equivalent::Operation)
        })
}

/// `opcode` with `Rd`, `Rn` and `Rm`.
fn vector(opcode: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    opcode | (rm & 31) << 16 | (rn & 31) << 5 | rd & 31
}

/// Element-wise instructions with vector or shift operands.
fn vector_arithmetic(word: u32) -> Option<u32> {
    let size = word >> 22 & 3;
    let (rd, rn, rm) = (word & 31, word >> 5 & 31, word >> 16 & 31);
    // One opcode for all element sizes in bits [23:22].
    let sized = |opcode: u32| Some(vector(opcode | size << 22, rd, rn, rm));
    let without_doublewords = |opcode| if size == 3 { None } else { sized(opcode) };
    // Floating point: opcodes for halfwords and for words, and bit 22 for
    // doublewords. Size 0 is BF16.
    let floating = |half: u32, single: u32, rm: u32| match size {
        0 => None,
        1 => Some(vector(half, rd, rn, rm)),
        _ => Some(vector(single | (size & 1) << 22, rd, rn, rm)),
    };
    match word & 0xff3f_fc00 {
        0x650e_3000 => return floating(0x4ef9_d800, 0x4ea1_d800, 0), // FRECPE
        0x650f_3000 => return floating(0x6ef9_d800, 0x6ea1_d800, 0), // FRSQRTE
        _ => {}
    }
    // Bits [23:22] and [20:16] have the element size and the amount, both in
    // the encoding of Advanced SIMD.
    let shift = |opcode: u32| Some(opcode | (size << 5 | rm) << 16 | rn << 5 | rd);
    match word & 0xff20_fc00 {
        0x0420_0000 => return sized(0x4e20_8400), // ADD
        0x0420_0400 => return sized(0x6e20_8400), // SUB
        0x0420_6000 => return without_doublewords(0x4e20_9c00), // MUL
        0x4500_f800 => return without_doublewords(0x4e20_7c00), // SABA
        0x4500_fc00 => return without_doublewords(0x6e20_7c00), // UABA
        0x6500_0000 => return floating(0x4e40_1400, 0x4e20_d400, rm), // FADD
        0x6500_0400 => return floating(0x4ec0_1400, 0x4ea0_d400, rm), // FSUB
        0x6500_0800 => return floating(0x6e40_1c00, 0x6e20_dc00, rm), // FMUL
        0x6500_1800 => return floating(0x4e40_3c00, 0x4e20_fc00, rm), // FRECPS
        0x6500_1c00 => return floating(0x4ec0_3c00, 0x4ea0_fc00, rm), // FRSQRTS
        0x0420_9000 => return shift(0x4f00_0400), // ASR
        0x0420_9400 => return shift(0x6f00_0400), // LSR
        0x0420_9c00 => return shift(0x4f00_5400), // LSL
        0x4500_e000 => return shift(0x4f00_1400), // SSRA
        0x4500_e400 => return shift(0x6f00_1400), // USRA
        0x4500_e800 => return shift(0x4f00_3400), // SRSRA
        0x4500_ec00 => return shift(0x6f00_3400), // URSRA
        0x4500_f000 => return shift(0x6f00_4400), // SRI
        0x4500_f400 => return shift(0x6f00_5400), // SLI
        _ => {}
    }
    let opcode = match word & 0xffe0_fc00 {
        0x0420_3000 => 0x4e20_1c00, // AND
        0x0460_3000 => 0x4ea0_1c00, // ORR
        0x04a0_3000 => 0x6e20_1c00, // EOR
        0x04e0_3000 => 0x4e60_1c00, // BIC
        0x0420_6400 => 0x6e20_9c00, // PMUL
        0x4480_0000 => 0x4e80_9400, // SDOT
        0x4480_0400 => 0x6e80_9400, // UDOT
        0x4480_7800 => 0x4e80_9c00, // USDOT
        0x4500_9800 => 0x4e80_a400, // SMMLA
        0x4580_9800 => 0x4e80_ac00, // USMMLA
        0x45c0_9800 => 0x6e80_a400, // UMMLA
        0x4520_f000 => 0xce60_c800, // SM4EKEY
        0x4520_f400 => 0xce60_8c00, // RAX1
        // The operands of these are Zdn, Zm in Rm and Zk in Rn. BIF keeps the
        // bits of Vd where Vm is 1 and takes the others from Vn.
        0x0420_3c00 => return Some(vector(0x6ee0_1c00, rd, rm, rn)), // BSL
        0x0420_3800 => return Some(vector(0xce00_0000, rd, rd, rm) | rn << 10), // EOR3
        0x0460_3800 => return Some(vector(0xce20_0000, rd, rd, rm) | rn << 10), // BCAX
        _ => {
            let opcode = match word & 0xffff_fc00 {
                0x4522_e000 => 0x4e28_4800,                                 // AESE
                0x4522_e400 => 0x4e28_5800,                                 // AESD
                0x4523_e000 => 0xcec0_8400,                                 // SM4E
                0x4520_e000 => return Some(vector(0x4e28_6800, rd, rd, 0)), // AESMC
                0x4520_e400 => return Some(vector(0x4e28_7800, rd, rd, 0)), // AESIMC
                _ => return None,
            };
            return Some(vector(opcode, rd, rn, 0));
        }
    };
    Some(vector(opcode, rd, rn, rm))
}

/// Instructions that move whole elements.
fn vector_permutation(word: u32) -> Option<u32> {
    /// `ORR` (vector), which moves a register if its sources are equal.
    const ORR: u32 = 0x4ea0_1c00;
    /// `MOVI` with an immediate of zero.
    const ZERO: u32 = 0x6f00_e400;
    let size = word >> 22 & 3;
    let (rd, rn, rm) = (word & 31, word >> 5 & 31, word >> 16 & 31);
    let interleaved = match word & 0xff20_fc00 {
        0x0520_6000 => 0x4e00_3800, // ZIP1
        0x0520_6400 => 0x4e00_7800, // ZIP2
        0x0520_6800 => 0x4e00_1800, // UZP1
        0x0520_6c00 => 0x4e00_5800, // UZP2
        0x0520_7000 => 0x4e00_2800, // TRN1
        0x0520_7400 => 0x4e00_6800, // TRN2
        // DUP (indexed). The size bits extend the index beyond the register.
        0x0520_2000 if size != 0 => return Some(ZERO | rd),
        0x0520_2000 if rm == 16 => return Some(vector(ORR, rd, rn, rn)),
        0x0520_2000 => return Some(vector(0x4e00_0400, rd, rn, rm)),
        _ => 0,
    };
    if interleaved != 0 {
        return Some(vector(interleaved | size << 22, rd, rn, rm));
    }
    // EXT takes 16 bytes from an offset into two registers. Larger offsets than
    // the length of the first one count as 0.
    let offset = (rm << 3 | word >> 10 & 7) & if rm >= 2 { 0 } else { 15 };
    match word & 0xffe0_e000 {
        0x0520_0000 => return Some(vector(0x6e00_0000, rd, rd, rn) | offset << 11),
        0x0560_0000 => return Some(vector(0x6e00_0000, rd, rn, rn + 1) | offset << 11),
        _ => {}
    }
    match word & 0xffff_fc00 {
        0x0420_bc00 => return Some(vector(ORR, rd, rn, rn)), // MOVPRFX
        // REV of doublewords is EXT with half of the register.
        0x05f8_3800 => return Some(vector(0x6e00_4000, rd, rn, rn)),
        _ => {}
    }
    // DUP of a general-purpose register. Register 31 is SP here only.
    if word & 0xff3f_fc00 == 0x0520_3800 {
        return (rn != 31).then(|| vector(0x4e00_0c00, rd, rn, 1 << size));
    }
    // TBL with one table register, of bytes.
    (word & 0xffe0_fc00 == 0x0520_3000).then(|| vector(0x4e00_0000, rd, rn, rm))
}

/// `DUP` and `FDUP` with an immediate.
fn vector_immediate(word: u32) -> Option<u32> {
    let size = word >> 22 & 3;
    let value = word >> 5 & 0xff;
    let with = |opcode: u32, value: u32| {
        Some(opcode | (value >> 5 & 7) << 16 | (value & 31) << 5 | word & 31)
    };
    if word & 0xff3f_e000 == 0x2539_c000 {
        // FMOV (vector, immediate).
        return match size {
            0 => None,
            1 => with(0x4f00_fc00, value),
            2 => with(0x4f00_f400, value),
            _ => with(0x6f00_f400, value),
        };
    }
    if word & 0xff3f_c000 != 0x2538_c000 {
        return None;
    }
    // The immediate is signed. MVNI sets the bits above a negative one.
    let shifted = word >> 13 & 1 != 0;
    let negative = value & 0x80 != 0;
    match (size, shifted, negative) {
        (0, false, _) => with(0x4f00_e400, value),
        (1, true, _) => with(0x4f00_a400, value),
        (1, false, false) => with(0x4f00_8400, value),
        (1, false, true) => with(0x6f00_8400, !value),
        (2, false, false) => with(0x4f00_0400, value),
        (2, false, true) => with(0x6f00_0400, !value),
        (2, true, false) => with(0x4f00_2400, value),
        (2, true, true) => with(0x6f00_c400, !value),
        // MOVI of doublewords has one bit for every byte.
        (3, _, _) if value == 0 => with(0x6f00_e400, 0),
        (3, false, _) if value == 0xff => with(0x6f00_e400, 0xff),
        (3, true, _) if value == 0xff => with(0x6f00_e400, 0xfe),
        _ => None,
    }
}

/// Products with one element of a vector.
fn element_product(word: u32) -> Option<u32> {
    let (rd, rn) = (word & 31, word >> 5 & 31);
    // The index has up to three bits: H, L and M.
    let with = |opcode: u32, index: u32, rm: u32| {
        let [high, low, middle] = [index >> 2, index >> 1, index].map(|bit| bit & 1);
        Some(vector(opcode, rd, rn, rm) | high << 11 | low << 21 | middle << 20)
    };
    let word_index = (word >> 19 & 3) << 1;
    let (index, rm, size) = match word & 0xffe0_0000 {
        0x6420_0000 => (word >> 19 & 3, word >> 16 & 7, 0),
        0x6460_0000 => (4 | word >> 19 & 3, word >> 16 & 7, 0),
        0x64a0_0000 => (word_index, word >> 16 & 7, 2 << 22),
        0x64e0_0000 => ((word >> 20 & 1) << 2, word >> 16 & 15, 3 << 22),
        0x44a0_0000 => {
            let opcode = match word & 0xfc00 {
                0x0000 => 0x4f80_e000, // SDOT
                0x0400 => 0x6f80_e000, // UDOT
                0x1800 => 0x4f80_f000, // USDOT
                0x1c00 => 0x4f00_f000, // SUDOT
                _ => return None,
            };
            return with(opcode, word_index, word >> 16 & 7);
        }
        _ => return None,
    };
    let opcode = match word & 0xfc00 {
        0x0000 => 0x4f00_1000, // FMLA
        0x0400 => 0x4f00_5000, // FMLS
        0x2000 => 0x4f00_9000, // FMUL
        _ => return None,
    };
    with(opcode | size, index, rm)
}

fn general(number: u32) -> VReg {
    match number {
        31 => VReg::Imm(0),
        number => VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8))),
    }
}

fn general_or_sp(number: u32) -> VReg {
    match number {
        31 => VReg::Arch(ArchReg::Arm(ArmReg::Sp)),
        number => general(number),
    }
}

/// Multiples of the vector length `vector_bytes` and element counts in
/// general-purpose registers.
pub(super) fn element_count(word: u32, vector_bytes: i64) -> Option<OpKind> {
    // A result in XZR has no effect.
    let constant = |dst: u32, value: i64| match dst {
        31 => OpKind::Nop,
        _ => OpKind::Mov {
            dst: general(dst),
            src: SrcOperand::Imm(value),
            width: OpWidth::W64,
        },
    };
    let sum = |dst: VReg, src1: VReg, value: i64| OpKind::Add {
        dst,
        src1,
        src2: SrcOperand::Imm(value),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    };
    let (rd, base) = (word & 31, word >> 16 & 31);
    let lengths = i64::from((word << 21) as i32 >> 26);
    if word & 0xffff_f800 == 0x04bf_5000 {
        // RDVL.
        return Some(constant(rd, lengths * vector_bytes));
    }
    let unit = match word & 0xffe0_f800 {
        0x0420_5000 => vector_bytes,     // ADDVL
        0x0460_5000 => vector_bytes / 8, // ADDPL
        _ => 0,
    };
    if unit != 0 {
        // The region checks SP before the next access if this can misalign it.
        let (dst, src) = (general_or_sp(rd), general_or_sp(base));
        return Some(sum(dst, src, lengths * unit));
    }

    let elements = vector_bytes as usize >> (word >> 22 & 3);
    let multiplier = i64::from(word >> 16 & 15) + 1;
    let count = sve_pattern_count(word >> 5 & 31, elements) as i64 * multiplier;
    match word & 0xff30_fc00 {
        0x0430_e000 | 0x0430_e400 if rd == 31 => Some(OpKind::Nop),
        0x0420_e000 => Some(constant(rd, count)), // CNTB to CNTD
        0x0430_e000 => Some(sum(general(rd), general(rd), count)), // INCB to INCD
        0x0430_e400 => Some(sum(general(rd), general(rd), -count)), // DECB to DECD
        _ => None,
    }
}

/// `LDR` and `STR` of a vector register. They have the byte order of the
/// Advanced SIMD instructions for quadwords if data is little-endian. In all
/// other cases, native code lets the interpreter execute the access.
fn register_transfer(word: u32) -> Option<OpKind> {
    let host = match word & 0xffc0_e000 {
        0x8580_4000 => 0x3dc0_0000,
        0xe580_4000 => 0x3d80_0000,
        _ => return None,
    };
    let base = word >> 5 & 31;
    let lengths = i64::from(((word >> 16 & 0x3f) << 3 | word >> 10 & 7) as i32) << 55 >> 55;
    Some(OpKind::ArmHostAccess(ArmHostAccess {
        host: host | word & 31,
        address: Address::BaseOffset {
            base: general_or_sp(base),
            offset: lengths * VECTOR_BYTES,
            disp_size: DispSize::Auto,
        },
        writeback: None,
        unprivileged: false,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn features() -> ArmFeatures {
        ArmFeatures::armv9_2_base() | ArmFeatures::SVE2_AES | ArmFeatures::SVE2_SHA3
    }

    /// Compares the text because operations have no equality.
    fn assert_equivalent(word: u32, features: ArmFeatures, expected: Option<Equivalent>) {
        let actual = format!("{:x?}", equivalent(word, features));
        assert_eq!(actual, format!("{expected:x?}"), "{word:#010x}");
    }

    #[test]
    fn unpredicated_instructions_have_advanced_simd_forms() {
        // (SVE word, Advanced SIMD word)
        for (word, expected) in [
            // add z1.s, z2.s, z3.s; add v1.4s, v2.4s, v3.4s
            (0x04a3_0041, 0x4ea3_8441),
            // fmul z0.d, z1.d, z2.d; fmul v0.2d, v1.2d, v2.2d
            (0x65c2_0820, 0x6e62_dc20),
            // lsr z4.h, z5.h, #3; ushr v4.8h, v5.8h, #3
            (0x043d_94a4, 0x6f1d_04a4),
            // lsl z4.d, z5.d, #63; shl v4.2d, v5.2d, #63
            (0x04ff_9ca4, 0x4f7f_54a4),
            // movprfx z7, z8; mov v7.16b, v8.16b
            (0x0420_bd07, 0x4ea8_1d07),
            // mov z3.s, w4; dup v3.4s, w4
            (0x05a0_3883, 0x4e04_0c83),
            // mov z3.s, z4.s[2]; dup v3.4s, v4.s[2]
            (0x0534_2083, 0x4e14_0483),
            // mov z3.s, z4.s[4]; movi v3.2d, #0
            (0x0564_2083, 0x6f00_e403),
            // ext z1.b, z1.b, z2.b, #5; ext v1.16b, v1.16b, v2.16b, #5
            (0x0520_1441, 0x6e02_2821),
            // ext z1.b, z1.b, z2.b, #16; ext v1.16b, v1.16b, v2.16b, #0
            (0x0522_0041, 0x6e02_0021),
            // mov z6.s, #-2; mvni v6.4s, #1
            (0x25b8_dfc6, 0x6f00_0426),
            // mov z6.d, #-256; movi v6.2d, #0xffffffffffffff00
            (0x25f8_ffe6, 0x6f07_e7c6),
            // fmov z6.d, #1.0; fmov v6.2d, #1.0
            (0x25f9_ce06, 0x6f03_f606),
            // frecpe z4.h, z5.h; frecpe v4.8h, v5.8h
            (0x654e_30a4, 0x4ef9_d8a4),
            // frsqrte z4.d, z5.d; frsqrte v4.2d, v5.2d
            (0x65cf_30a4, 0x6ee1_d8a4),
            // fmla z1.s, z2.s, z3.s[3]; fmla v1.4s, v2.4s, v3.s[3]
            (0x64bb_0041, 0x4fa3_1841),
            // fmul z1.h, z2.h, z3.h[5]; fmul v1.8h, v2.8h, v3.h[5]
            (0x646b_2041, 0x4f13_9841),
            // bsl z1.d, z1.d, z2.d, z3.d; bif v1.16b, v2.16b, v3.16b
            (0x0422_3c61, 0x6ee3_1c41),
        ] {
            assert_equivalent(word, features(), Some(Equivalent::Vector(expected)));
        }
    }

    #[test]
    fn element_counts_are_constants() {
        let x = |number| VReg::Arch(ArchReg::Arm(ArmReg::X(number)));
        let sp = VReg::Arch(ArchReg::Arm(ArmReg::Sp));
        let constant = |dst, value| OpKind::Mov {
            dst,
            src: SrcOperand::Imm(value),
            width: OpWidth::W64,
        };
        let sum = |dst, src1, value| OpKind::Add {
            dst,
            src1,
            src2: SrcOperand::Imm(value),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        };
        for (word, expected) in [
            (0x04bf_5023, constant(x(3), 16)),   // rdvl x3, #1
            (0x04bf_57e3, constant(x(3), -16)),  // rdvl x3, #-1
            (0x04a0_e3e3, constant(x(3), 4)),    // cntw x3
            (0x04e1_e3e3, constant(x(3), 4)),    // cntd x3, all, mul #2
            (0x04b0_e3e3, sum(x(3), x(3), 4)),   // incw x3
            (0x0430_e7e3, sum(x(3), x(3), -16)), // decb x3
            (0x043f_57df, sum(sp, sp, -32)),     // addvl sp, sp, #-2
            (0x0463_5025, sum(x(5), x(3), 2)),   // addpl x5, x3, #1
            (0x047f_503f, sum(sp, sp, 2)),       // addpl sp, sp, #1
            (0x0423_503f, sum(sp, x(3), 16)),    // addvl sp, x3, #1
            (0x04bf_5823, constant(x(3), 16)),   // rdsvl x3, #1
            (0x043f_5fdf, sum(sp, sp, -32)),     // addsvl sp, sp, #-2
            (0x0463_5825, sum(x(5), x(3), 2)),   // addspl x5, x3, #1
            (0x04a0_e3ff, OpKind::Nop),          // cntw xzr
            (0x04b0_e3ff, OpKind::Nop),          // incw xzr
        ] {
            assert_equivalent(word, features(), Some(Equivalent::Operation(expected)));
        }
    }

    #[test]
    fn register_transfers_have_a_scaled_offset() {
        for (word, host, offset) in [
            // ldr z1, [x2, #-3, mul vl]; ldr q1, [x2, #-48]
            (0x85bf_5441, 0x3dc0_0001, -48),
            // str z1, [x2, #5, mul vl]; str q1, [x2, #80]
            (0xe580_5441, 0x3d80_0001, 80),
        ] {
            let access = ArmHostAccess {
                host,
                address: Address::BaseOffset {
                    base: VReg::Arch(ArchReg::Arm(ArmReg::X(2))),
                    offset,
                    disp_size: DispSize::Auto,
                },
                writeback: None,
                unprivileged: false,
            };
            let expected = Equivalent::Operation(OpKind::ArmHostAccess(access));
            assert_equivalent(word, features(), Some(expected));
        }
    }

    #[test]
    fn instructions_without_an_equivalent_or_a_feature_have_none() {
        for word in [
            0x0480_0041, // add z1.s, p0/m, z1.s, z2.s
            0x04e3_6041, // mul z1.d, z2.d, z3.d
            0x25f8_c021, // mov z1.d, #1
            0x05a0_3be1, // mov z1.s, wsp
            0x4ea3_8441, // add v1.4s, v2.4s, v3.4s
        ] {
            assert_equivalent(word, features(), None);
        }
        // mul z1.s, z2.s, z3.s is an instruction of SVE2 and SME.
        let word = 0x04a3_6041;
        assert!(equivalent(word, features()).is_some());
        let without = features() - ArmFeatures::SVE2 - ArmFeatures::SME;
        assert_equivalent(word, without, None);
        assert_equivalent(0x04a3_0041, ArmFeatures::empty(), None);
    }
}
