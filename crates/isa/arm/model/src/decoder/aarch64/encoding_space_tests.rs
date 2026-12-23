//! Words that share most of their fixed bits with a modeled instruction but are
//! unallocated or belong to another one.
//!
//! The instruction named for each word is the output of
//! `llvm-mc -disassemble -triple=aarch64 -mattr=+all`. "Unallocated" means that
//! LLVM rejects the word or warns that it is undefined, and that
//! `docs/architecture/arm/asl/arm_instrs.asl` has no `__opcode` for it, or has
//! one that excludes the word: its decode says `UNDEFINED`, or a register field
//! must be 31.

use super::*;

fn decode(word: u32) -> DecodedInsn {
    Aarch64Decoder::decode(word).unwrap_or_else(|error| panic!("{word:#010x}: {error:?}"))
}

/// The CPU executes these from the raw word, so any other mnemonic would make
/// the lifter translate the wrong instruction.
fn assert_not_modeled(words: &[u32]) {
    for &word in words {
        let mnemonic = decode(word).mnemonic;
        assert!(
            matches!(mnemonic, Mnemonic::UNKNOWN | Mnemonic::UNDEFINED),
            "{word:#010x} decodes as {mnemonic:?}"
        );
    }
}

fn assert_mnemonics(words: &[(u32, Mnemonic)]) {
    for &(word, expected) in words {
        assert_eq!(decode(word).mnemonic, expected, "{word:#010x}");
    }
}

#[test]
fn branch_and_system_classes_check_their_fixed_bits() {
    assert_not_modeled(&[
        0x5600_0001, // unallocated, B.NE with bit 25 set
        0x7600_0000, // unallocated
        0xd580_3020, // unallocated, bit 23 set in the system class
        0xd520_401f, // unallocated, CFINV with bit 21 set
        0xd523_101f, // unallocated, WFET with bit 21 set
        0xd523_201f, // unallocated, NOP with bit 21 set
        0xd523_3bbf, // unallocated, DMB with bit 21 set
        0xd523_3fff, // unallocated, SB with bit 21 set
        0xd503_3fff, // unallocated, SB with CRm = 15
    ]);
    assert_mnemonics(&[
        (0x5400_0001, Mnemonic::BCC),   // b.ne #0
        (0x3600_0000, Mnemonic::TBZ),   // tbz w0, #0, #0
        (0xb400_0000, Mnemonic::CBZ),   // cbz x0, #0
        (0xd503_201f, Mnemonic::NOP),   // nop
        (0xd500_401f, Mnemonic::CFINV), // cfinv
        (0xd503_3bbf, Mnemonic::DMB),   // dmb ish
        (0xd503_30ff, Mnemonic::SB),    // sb
        (0xd53b_e040, Mnemonic::MRS),   // mrs x0, CNTVCT_EL0
    ]);
}

#[test]
fn extract_checks_bit_21() {
    assert_not_modeled(&[
        0x93e0_8420, // unallocated, EXTR with bit 21 set
        0x13a0_0420, // unallocated, EXTR with bit 21 set
    ]);
    assert_mnemonics(&[
        (0x93c0_8420, Mnemonic::EXTR), // extr x0, x1, x0, #33
        (0x1380_0420, Mnemonic::EXTR), // extr w0, w1, w0, #1
    ]);
}

#[test]
fn register_classes_check_their_fixed_bits() {
    assert_not_modeled(&[
        0xba01_0400, // rmif x0, #2, #0
        0x3a00_080d, // setf8 w0
        0x3a00_480d, // setf16 w0
        0xfa61_0020, // unallocated, CCMP with bit 21 set
        0x9aa2_0020, // unallocated, CSEL with bit 21 set
    ]);
    assert_mnemonics(&[
        (0x9a02_0020, Mnemonic::ADC),  // adc x0, x1, x2
        (0xfa41_0020, Mnemonic::CCMP), // ccmp x1, x1, #0, eq
        (0x9a82_0020, Mnemonic::CSEL), // csel x0, x1, x2, eq
    ]);
}

#[test]
fn literal_and_ordered_loads_leave_the_rest_of_their_space() {
    assert_not_modeled(&[
        0x1901_0440, // cpyfp [x0]!, [x1]!, x2!
        0x1d01_0440, // cpyp [x0]!, [x1]!, x2!
        0x19c2_0420, // setp [x0]!, x1!, x2
        0x1920_0420, // ldtadd w0, w0, [x1]
        0x5d00_7881, // stlur h1, [x4, #7]
        0x9900_0420, // unallocated, STLUR with bit 10 set
    ]);
    assert_mnemonics(&[
        (0x9900_0020, Mnemonic::STLUR), // stlur w0, [x1]
        (0x1800_0020, Mnemonic::LDR),   // ldr w0, #4
        (0x5c00_0020, Mnemonic::LDR),   // ldr d0, #4
    ]);
}

#[test]
fn compare_and_swap_requires_rt2_31() {
    assert_not_modeled(&[
        0x08a2_0441, // unallocated, CASB with Rt2 = 1
        0x0820_0482, // unallocated, CASP or a byte STXP with Rt2 = 1
        0x4820_0482, // unallocated, CASP or a halfword STXP with Rt2 = 1
    ]);
    assert_mnemonics(&[
        (0x08a2_7c41, Mnemonic::CAS),  // casb w2, w1, [x2]
        (0x0820_7c82, Mnemonic::CASP), // casp w0, w1, w2, w3, [x4]
        (0x8820_0482, Mnemonic::STXP), // stxp w0, w2, w1, [x4]
    ]);
}

#[test]
fn register_offsets_need_both_selecting_fields() {
    assert_not_modeled(&[
        0x3c42_0820, // unallocated, a vector LDTR
        0x3c62_0c20, // unallocated, a vector LDRAA with writeback
        0xfc4a_ba7f, // unallocated, a vector LDTR
        0xb862_0420, // unallocated, a word LDRAA
        0xb862_d6b5, // unallocated, a word LDRAA
    ]);
    assert_mnemonics(&[
        (0x3c42_0020, Mnemonic::LDR), // ldur b0, [x1, #32]
        (0x3c42_0420, Mnemonic::LDR), // ldr b0, [x1], #32
        (0x3c42_0c20, Mnemonic::LDR), // ldr b0, [x1, #32]!
        (0x3c62_4820, Mnemonic::LDR), // ldr b0, [x1, w2, uxtw]
    ]);
}

#[test]
fn vector_classes_check_bit_31_and_their_low_fixed_bits() {
    assert_not_modeled(&[
        0xce1c_1073, // eor3 v19.16b, v3.16b, v28.16b, v4.16b
        0xce20_1b04, // bcax v4.16b, v24.16b, v0.16b, v6.16b
        0xce98_1bf5, // xar v21.2d, v31.2d, v24.2d, #6
        0xce77_c52e, // sm3partw2 v14.4s, v9.4s, v23.4s
        0xce20_d420, // unallocated, FADD with bit 31 set
        0x4e02_8020, // unallocated, TBL with bit 15 set
        0x6e02_1820, // ext v0.16b, v1.16b, v2.16b, #3
        0x6e1f_1a67, // ext v7.16b, v19.16b, v31.16b, #3
    ]);
    assert_mnemonics(&[
        (0x4e20_d420, Mnemonic::FADD), // fadd v0.4s, v1.4s, v0.4s
        (0x4e02_0020, Mnemonic::TBL),  // tbl v0.16b, { v1.16b }, v2.16b
        (0x4e02_1820, Mnemonic::UZP1), // uzp1 v0.16b, v1.16b, v2.16b
        (0x4e02_2820, Mnemonic::TRN1), // trn1 v0.16b, v1.16b, v2.16b
    ]);
}

#[test]
fn scalar_pairwise_takes_the_operation_from_bit_23_and_the_size_from_u() {
    for (word, mnemonic, size) in [
        (0x5e30_c820, Mnemonic::FMAXNM, FpRegSize::H), // fmaxnmp h0, v1.2h
        (0x5eb0_c820, Mnemonic::FMINNM, FpRegSize::H), // fminnmp h0, v1.2h
        (0x7e30_c820, Mnemonic::FMAXNM, FpRegSize::S), // fmaxnmp s0, v1.2s
        (0x7e70_c820, Mnemonic::FMAXNM, FpRegSize::D), // fmaxnmp d0, v1.2d
        (0x7eb0_c820, Mnemonic::FMINNM, FpRegSize::S), // fminnmp s0, v1.2s
        (0x7ef0_c820, Mnemonic::FMINNM, FpRegSize::D), // fminnmp d0, v1.2d
        (0x5e30_d820, Mnemonic::FADD, FpRegSize::H),   // faddp h0, v1.2h
        (0x7e30_d820, Mnemonic::FADD, FpRegSize::S),   // faddp s0, v1.2s
        (0x7e30_f820, Mnemonic::FMAX, FpRegSize::S),   // fmaxp s0, v1.2s
        (0x7e70_f820, Mnemonic::FMAX, FpRegSize::D),   // fmaxp d0, v1.2d
        (0x7eb0_f820, Mnemonic::FMIN, FpRegSize::S),   // fminp s0, v1.2s
    ] {
        let instruction = decode(word);
        assert_eq!(instruction.mnemonic, mnemonic, "{word:#010x}");
        let register = |num| Operand::FpReg(FpRegister { num, size });
        assert_eq!(
            instruction.operands.as_slice(),
            [register(0), register(1)],
            "{word:#010x}"
        );
    }
    assert_not_modeled(&[
        0x5e70_c820, // unallocated, FMAXNMP with sz = 1 and U = 0
        0x5ef0_c820, // unallocated, FMINNMP with sz = 1 and U = 0
        0x7eb0_d820, // unallocated, FADDP with bit 23 set
    ]);
}
