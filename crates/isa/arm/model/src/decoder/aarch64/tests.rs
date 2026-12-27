use super::*;

// Helper to decode little-endian bytes
fn decode_bytes(bytes: &[u8; 4]) -> Result<DecodedInsn, DecodeError> {
    let raw = u32::from_le_bytes(*bytes);
    Aarch64Decoder::decode(raw)
}

fn logical_imm_raw(sf: u32, opc: u32, n: u32, immr: u32, imms: u32, rn: u32, rd: u32) -> u32 {
    (sf << 31)
        | (opc << 29)
        | (0b100100 << 23)
        | (n << 22)
        | (immr << 16)
        | (imms << 10)
        | (rn << 5)
        | rd
}

fn ordered_ldst_raw(size: u32, load: bool, rs: u32, rt2: u32) -> u32 {
    let l = if load { 1 } else { 0 };

    (size << 30)
        | (0b001000 << 24)
        | (1 << 23)
        | (l << 22)
        | (rs << 16)
        | (1 << 15)
        | (rt2 << 10)
        | (1 << 5)
        | 3
}

#[test]
fn test_nop() {
    // NOP: d503201f
    let insn = decode_bytes(&[0x1f, 0x20, 0x03, 0xd5]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::NOP);
    assert_eq!(insn.size, 4);
}

#[test]
fn test_ret() {
    // RET: d65f03c0
    let insn = decode_bytes(&[0xc0, 0x03, 0x5f, 0xd6]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::RET);
}

#[test]
fn test_mov_imm() {
    // MOV X0, #1 -> MOVZ X0, #1: d2800020
    let insn = decode_bytes(&[0x20, 0x00, 0x80, 0xd2]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::MOVZ);
    assert_eq!(insn.operands.len(), 2);
}

#[test]
fn test_add_imm() {
    // ADD X0, X1, #0x10: 91004020
    let insn = decode_bytes(&[0x20, 0x40, 0x00, 0x91]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::ADD);
    assert_eq!(insn.operands.len(), 3);
}

#[test]
fn test_add_imm_zero_sp_aliases_to_mov() {
    for (bytes, dst, src) in [
        ([0xe0, 0x03, 0x00, 0x91], Register::x(0), Register::sp(true)),
        ([0x1f, 0x00, 0x00, 0x91], Register::sp(true), Register::x(0)),
        (
            [0xff, 0x03, 0x00, 0x91],
            Register::sp(true),
            Register::sp(true),
        ),
        (
            [0xe0, 0x03, 0x00, 0x11],
            Register::w(0),
            Register::sp(false),
        ),
        (
            [0x1f, 0x00, 0x00, 0x11],
            Register::sp(false),
            Register::w(0),
        ),
    ] {
        let insn = decode_bytes(&bytes).unwrap();
        assert_eq!(insn.mnemonic, Mnemonic::MOV);
        assert_eq!(insn.operands.len(), 2);
        assert!(matches!(insn.operands.get(0), Some(Operand::Reg(reg)) if *reg == dst));
        assert!(matches!(insn.operands.get(1), Some(Operand::Reg(reg)) if *reg == src));
    }

    let add = decode_bytes(&[0x20, 0x00, 0x00, 0x91]).unwrap();
    assert_eq!(add.mnemonic, Mnemonic::ADD);
    assert_eq!(add.operands.len(), 3);
}

#[test]
fn test_logical_imm_64bit_rotation_decode() {
    // AND X0, X1, #0x8000_0000_0000_0000. This uses N=1, so the
    // bitmask element size is 64 bits and the rotate path must not build
    // a 1<<64 mask.
    let insn = Aarch64Decoder::decode(logical_imm_raw(1, 0b00, 1, 1, 0, 1, 0)).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::AND);
    assert_eq!(
        insn.operands[2],
        Operand::Imm(Immediate::new(0x8000_0000_0000_0000u64 as i64))
    );

    // Rotate the single-bit mask the other way across the 64-bit boundary.
    let insn = Aarch64Decoder::decode(logical_imm_raw(1, 0b00, 1, 63, 0, 1, 0)).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::AND);
    assert_eq!(insn.operands[2], Operand::Imm(Immediate::new(2)));
}

#[test]
fn test_logical_imm_mov_alias_respects_move_wide_preference() {
    for bytes in [
        [0xe0, 0x03, 0x40, 0xb2], // ORR X0, XZR, #1; MOVZ is preferred.
        [0xe0, 0x3f, 0x40, 0xb2], // ORR X0, XZR, #0xffff.
        [0xff, 0x3f, 0x40, 0xb2], // ORR SP, XZR, #0xffff.
        [0xe0, 0x3f, 0x00, 0x32], // ORR W0, WZR, #0xffff.
        [0xff, 0x3f, 0x00, 0x32], // ORR WSP, WZR, #0xffff.
    ] {
        let insn = decode_bytes(&bytes).unwrap();
        assert_eq!(insn.mnemonic, Mnemonic::ORR);
        assert_eq!(insn.operands.len(), 3);
    }

    for (bytes, dst) in [
        ([0xe0, 0x9f, 0x00, 0xb2], Register::x(0)),
        ([0xff, 0x9f, 0x00, 0xb2], Register::sp(true)),
        ([0xe0, 0x9f, 0x00, 0x32], Register::w(0)),
        ([0xff, 0x9f, 0x00, 0x32], Register::sp(false)),
    ] {
        let insn = decode_bytes(&bytes).unwrap();
        assert_eq!(insn.mnemonic, Mnemonic::MOV);
        assert_eq!(insn.operands.len(), 2);
        assert!(matches!(insn.operands.get(0), Some(Operand::Reg(reg)) if *reg == dst));
    }
}

#[test]
fn test_logical_imm_reserved_all_ones_mask_is_undefined() {
    // N=1, imms=0x3f is the reserved all-ones logical-immediate encoding.
    // The decoder used to compute 1u64 << 64 here.
    let insn = Aarch64Decoder::decode(logical_imm_raw(1, 0b00, 1, 0, 0x3f, 1, 0)).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::UNDEFINED);

    let insn = Aarch64Decoder::decode(logical_imm_raw(1, 0b00, 1, 7, 0x3f, 1, 0)).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::UNDEFINED);
}

#[test]
fn test_simd_two_reg_misc_distinct_mnemonics() {
    // Integer unary, vector FP, and narrowing forms retain their distinct
    // mnemonics. Each instruction uses V0 as destination and V1 as source.
    let cases: &[(u32, Mnemonic)] = &[
        (0x4E20_0820, Mnemonic::REV64),  // rev64 v0.16b, v1.16b
        (0x4E20_1820, Mnemonic::REV16),  // rev16 v0.16b, v1.16b
        (0x6E20_0820, Mnemonic::REV32),  // rev32 v0.16b, v1.16b
        (0x4EA0_4820, Mnemonic::CLS),    // cls   v0.4s,  v1.4s
        (0x6EA0_4820, Mnemonic::CLZ),    // clz   v0.4s,  v1.4s
        (0x6E20_5820, Mnemonic::VMVN),   // not   v0.16b, v1.16b
        (0x6E60_5820, Mnemonic::RBIT),   // rbit  v0.16b, v1.16b
        (0x6EA0_B820, Mnemonic::VNEG),   // neg   v0.4s,  v1.4s
        (0x4EA0_B820, Mnemonic::VABS),   // abs   v0.4s,  v1.4s
        (0x4EA0_F820, Mnemonic::FABS),   // fabs  v0.4s,  v1.4s
        (0x6EA0_F820, Mnemonic::FNEG),   // fneg  v0.4s,  v1.4s
        (0x6EA1_F820, Mnemonic::FSQRT),  // fsqrt v0.4s,  v1.4s
        (0x4E20_5820, Mnemonic::CNT),    // cnt   v0.16b, v1.16b
        (0x4EA1_4820, Mnemonic::VQMOVN), // sqxtn2 v0.4s, v1.2d
    ];
    for &(raw, expected) in cases {
        let insn = Aarch64Decoder::decode(raw).unwrap();
        assert_eq!(insn.mnemonic, expected, "raw={raw:#010x}");
    }
}

#[test]
fn issue_48_decodes_scalar_fp_subclasses_by_subfields() {
    let frintn = decode_bytes(&[0x20, 0x40, 0x24, 0x1e]).unwrap();
    assert_eq!(frintn.mnemonic, Mnemonic::FRINTN);
    assert_eq!(frintn.operands.len(), 2);
    assert!(matches!(
        frintn.operands.first(),
        Some(Operand::FpReg(FpRegister {
            num: 0,
            size: FpRegSize::S
        }))
    ));
    assert!(matches!(
        frintn.operands.get(1),
        Some(Operand::FpReg(FpRegister {
            num: 1,
            size: FpRegSize::S
        }))
    ));

    let fcmp = decode_bytes(&[0x20, 0x20, 0x22, 0x1e]).unwrap();
    assert_eq!(fcmp.mnemonic, Mnemonic::FCMP);
    assert_eq!(fcmp.operands.len(), 2);
    assert!(matches!(
        fcmp.operands.first(),
        Some(Operand::FpReg(FpRegister {
            num: 1,
            size: FpRegSize::S
        }))
    ));
    assert!(matches!(
        fcmp.operands.get(1),
        Some(Operand::FpReg(FpRegister {
            num: 2,
            size: FpRegSize::S
        }))
    ));

    let fcmp_zero = decode_bytes(&[0x28, 0x20, 0x20, 0x1e]).unwrap();
    assert_eq!(fcmp_zero.mnemonic, Mnemonic::FCMP);
    assert_eq!(fcmp_zero.operands.len(), 1);
    assert!(matches!(
        fcmp_zero.operands.first(),
        Some(Operand::FpReg(FpRegister {
            num: 1,
            size: FpRegSize::S
        }))
    ));

    let fcsel = decode_bytes(&[0x20, 0x1c, 0x22, 0x1e]).unwrap();
    assert_eq!(fcsel.mnemonic, Mnemonic::FCSEL);
    assert_eq!(fcsel.operands.len(), 4);
    assert!(matches!(
        fcsel.operands.get(3),
        Some(Operand::Cond(Condition::NE))
    ));

    let fmov_imm = decode_bytes(&[0x00, 0x10, 0x2e, 0x1e]).unwrap();
    assert_eq!(fmov_imm.mnemonic, Mnemonic::UNKNOWN);

    let fccmp = decode_bytes(&[0x27, 0x14, 0x22, 0x1e]).unwrap();
    assert_eq!(fccmp.mnemonic, Mnemonic::UNKNOWN);
}

#[test]
fn issue_48_rejects_reserved_scalar_fp_ptype() {
    let reserved_ptype = 0b10 << 22;

    let fadd_reserved = 0x1e22_2820 | reserved_ptype;
    let insn = Aarch64Decoder::decode(fadd_reserved).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::UNDEFINED);

    let fneg_reserved = 0x1e21_4020 | reserved_ptype;
    let insn = Aarch64Decoder::decode(fneg_reserved).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::UNDEFINED);

    let fcsel_reserved = 0x1e22_1c20 | reserved_ptype;
    let insn = Aarch64Decoder::decode(fcsel_reserved).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::UNDEFINED);

    let fmadd_reserved = 0x1f02_0c20 | reserved_ptype;
    let insn = Aarch64Decoder::decode(fmadd_reserved).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::UNDEFINED);
}

#[test]
fn test_atomic_swp_decode() {
    // SWP X2, X0, [X1].
    let insn = Aarch64Decoder::decode(
        (0b11 << 30) | (0b111 << 27) | (1 << 21) | (2 << 16) | (1 << 15) | (1 << 5),
    )
    .unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::SWP);
    assert_eq!(insn.operands.len(), 3);

    // SWPAL W2, W0, [X1].
    let insn = Aarch64Decoder::decode(
        (0b111 << 27) | (1 << 23) | (1 << 22) | (1 << 21) | (2 << 16) | (1 << 15) | (1 << 5),
    )
    .unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::SWPAL);
    assert_eq!(insn.operands.len(), 3);
}

#[test]
fn test_atomic_ldapr_decode() {
    fn ldapr(size: u32) -> u32 {
        (size << 30)
            | (0b111 << 27)
            | (1 << 23)
            | (1 << 21)
            | (31 << 16)
            | (1 << 15)
            | (0b100 << 12)
            | (1 << 5)
    }

    let cases = [
        (0b00, Mnemonic::LDAPRB, false),
        (0b01, Mnemonic::LDAPRH, false),
        (0b10, Mnemonic::LDAPR, false),
        (0b11, Mnemonic::LDAPR, true),
    ];
    for (size, mnemonic, is_64bit) in cases {
        let insn = Aarch64Decoder::decode(ldapr(size)).unwrap();
        assert_eq!(insn.mnemonic, mnemonic);
        assert_eq!(insn.operands.len(), 2);
        assert!(
            matches!(insn.operands.get(0), Some(Operand::Reg(reg)) if reg.num == 0 && reg.is_64bit == is_64bit)
        );
        assert!(matches!(
            insn.operands.get(1),
            Some(Operand::Mem(mem)) if mem.base.num == 1 && !mem.base.is_sp
        ));
    }
}

#[test]
fn test_atomic_cas_decode() {
    // CAS X2, X0, [X1].
    let insn = Aarch64Decoder::decode(
        (0b11 << 30)
            | (0b001000 << 24)
            | (1 << 23)
            | (1 << 21)
            | (2 << 16)
            | (0b11111 << 10)
            | (1 << 5),
    )
    .unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::CAS);
    assert_eq!(insn.operands.len(), 3);

    // CASAL W2, W0, [X1].
    let insn = Aarch64Decoder::decode(
        (0b001000 << 24)
            | (1 << 23)
            | (1 << 22)
            | (1 << 21)
            | (2 << 16)
            | (1 << 15)
            | (0b11111 << 10)
            | (1 << 5),
    )
    .unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::CASAL);
    assert_eq!(insn.operands.len(), 3);
}

#[test]
fn test_atomic_casp_decode() {
    fn casp(sz: u32, l: u32, o0: u32) -> u32 {
        (sz << 30)
            | (0b001000 << 24)
            | (l << 22)
            | (1 << 21)
            | (2 << 16)
            | (o0 << 15)
            | (0b11111 << 10)
            | (1 << 5)
            | 4
    }

    let cases = [
        (0, 0, Mnemonic::CASP),
        (1, 0, Mnemonic::CASPA),
        (0, 1, Mnemonic::CASPL),
        (1, 1, Mnemonic::CASPAL),
    ];
    for sz in 0..2 {
        for (l, o0, mnemonic) in cases {
            let insn = Aarch64Decoder::decode(casp(sz, l, o0)).unwrap();
            assert_eq!(insn.mnemonic, mnemonic);
            assert_eq!(insn.operands.len(), 5);
            let is_64bit = sz == 1;
            assert!(
                matches!(insn.operands.get(0), Some(Operand::Reg(reg)) if reg.num == 2 && reg.is_64bit == is_64bit)
            );
            assert!(
                matches!(insn.operands.get(1), Some(Operand::Reg(reg)) if reg.num == 3 && reg.is_64bit == is_64bit)
            );
            assert!(
                matches!(insn.operands.get(2), Some(Operand::Reg(reg)) if reg.num == 4 && reg.is_64bit == is_64bit)
            );
            assert!(
                matches!(insn.operands.get(3), Some(Operand::Reg(reg)) if reg.num == 5 && reg.is_64bit == is_64bit)
            );
            assert!(matches!(
                insn.operands.get(4),
                Some(Operand::Mem(mem)) if mem.base.num == 1 && !mem.base.is_sp
            ));
        }
    }
}

#[test]
fn test_store_exclusive_release_decode_operands() {
    // LDAXR X0, [X1].
    let insn = Aarch64Decoder::decode(
        (0b11 << 30)
            | (0b001000 << 24)
            | (1 << 22)
            | (0b11111 << 16)
            | (1 << 15)
            | (0b11111 << 10)
            | (1 << 5),
    )
    .unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::LDAXR);
    assert_eq!(insn.operands.len(), 2);

    // STLXR W2, X3, [X1].
    let insn = Aarch64Decoder::decode(
        (0b11 << 30) | (0b001000 << 24) | (2 << 16) | (1 << 15) | (0b11111 << 10) | (1 << 5) | 3,
    )
    .unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::STLXR);
    assert_eq!(insn.operands.len(), 3);

    // STLR X3, [X1] has no status operand.
    let insn = Aarch64Decoder::decode(
        (0b11 << 30)
            | (0b001000 << 24)
            | (1 << 23)
            | (0b11111 << 16)
            | (1 << 15)
            | (0b11111 << 10)
            | (1 << 5)
            | 3,
    )
    .unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::STLR);
    assert_eq!(insn.operands.len(), 2);
}

#[test]
fn test_ordered_ldst_decode_rejects_widened_bucket() {
    let valid_stlrb = ordered_ldst_raw(0b00, false, 31, 31);

    let simd_structure = valid_stlrb | (1 << 26);
    let insn = Aarch64Decoder::decode(simd_structure).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::VSTR);

    let bit24_set = valid_stlrb | (1 << 24);
    let insn = Aarch64Decoder::decode(bit24_set).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::UNKNOWN);
}

#[test]
fn test_ordered_ldst_decode_ignores_rs_and_rt2_fields() {
    let valid_ldar = Aarch64Decoder::decode(ordered_ldst_raw(0b11, true, 31, 31)).unwrap();
    assert_eq!(valid_ldar.mnemonic, Mnemonic::LDAR);

    let valid_stlr = Aarch64Decoder::decode(ordered_ldst_raw(0b11, false, 31, 31)).unwrap();
    assert_eq!(valid_stlr.mnemonic, Mnemonic::STLR);

    for (raw, mnemonic) in [
        (ordered_ldst_raw(0b00, true, 0, 31), Mnemonic::LDARB),
        (ordered_ldst_raw(0b01, true, 31, 0), Mnemonic::LDARH),
        (ordered_ldst_raw(0b11, true, 0, 0), Mnemonic::LDAR),
        (ordered_ldst_raw(0b00, false, 0, 31), Mnemonic::STLRB),
        (ordered_ldst_raw(0b01, false, 31, 0), Mnemonic::STLRH),
        (ordered_ldst_raw(0b11, false, 0, 0), Mnemonic::STLR),
    ] {
        let insn = Aarch64Decoder::decode(raw).unwrap();
        assert_eq!(insn.mnemonic, mnemonic);
        assert_eq!(insn.operands.len(), 2);
    }
}

#[test]
fn test_loregion_ordered_ldst_decode() {
    fn loregion_raw(size: u32, load: bool, rs: u32, rt2: u32) -> u32 {
        let l = if load { 1 } else { 0 };
        (size << 30)
            | (0b001000 << 24)
            | (1 << 23)
            | (l << 22)
            | (rs << 16)
            | (rt2 << 10)
            | (1 << 5)
            | 3
    }

    let cases = [
        (0b00, true, Mnemonic::LDLARB, false),
        (0b01, true, Mnemonic::LDLARH, false),
        (0b10, true, Mnemonic::LDLAR, false),
        (0b11, true, Mnemonic::LDLAR, true),
        (0b00, false, Mnemonic::STLLRB, false),
        (0b01, false, Mnemonic::STLLRH, false),
        (0b10, false, Mnemonic::STLLR, false),
        (0b11, false, Mnemonic::STLLR, true),
    ];

    for (size, load, mnemonic, is_64bit) in cases {
        let insn = Aarch64Decoder::decode(loregion_raw(size, load, 31, 31)).unwrap();
        assert_eq!(insn.mnemonic, mnemonic);
        assert_eq!(insn.operands.len(), 2);
        assert!(
            matches!(insn.operands.get(0), Some(Operand::Reg(reg)) if reg.num == 3 && reg.is_64bit == is_64bit)
        );
        assert!(matches!(
            insn.operands.get(1),
            Some(Operand::Mem(mem)) if mem.base.num == 1 && !mem.base.is_sp
        ));
    }

    for (raw, mnemonic) in [
        (loregion_raw(0b00, true, 0, 31), Mnemonic::LDLARB),
        (loregion_raw(0b01, true, 31, 0), Mnemonic::LDLARH),
        (loregion_raw(0b11, true, 0, 0), Mnemonic::LDLAR),
        (loregion_raw(0b00, false, 0, 31), Mnemonic::STLLRB),
        (loregion_raw(0b01, false, 31, 0), Mnemonic::STLLRH),
        (loregion_raw(0b11, false, 0, 0), Mnemonic::STLLR),
    ] {
        let insn = Aarch64Decoder::decode(raw).unwrap();
        assert_eq!(insn.mnemonic, mnemonic);
        assert_eq!(insn.operands.len(), 2);
    }
}

#[test]
fn test_clrex_decode() {
    // CLREX: d5033f5f.
    let insn = decode_bytes(&[0x5f, 0x3f, 0x03, 0xd5]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::CLREX);
    assert_eq!(insn.operands.len(), 1);
}

#[test]
fn test_sb_decode() {
    // SB: d50330ff.
    let insn = decode_bytes(&[0xff, 0x30, 0x03, 0xd5]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::SB);
    assert_eq!(insn.mnemonic.as_str(), "sb");
    assert_eq!(insn.operands.len(), 1);
}

#[test]
fn test_sub_imm() {
    // SUB X0, X1, #0x10: d1004020
    let insn = decode_bytes(&[0x20, 0x40, 0x00, 0xd1]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::SUB);
}

#[test]
fn test_add_sub_imm_tags() {
    fn addsub_tags_raw(sf: u32, op: u32, s: u32, o2: u32) -> u32 {
        (sf << 31) | (op << 30) | (s << 29) | (0b100011 << 23) | (o2 << 22) | 0x0001_0020
    }

    // ADDG X0, X1, #0x10, #0: 91810020
    let insn = decode_bytes(&[0x20, 0x00, 0x81, 0x91]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::ADDG);
    assert_eq!(insn.operands.len(), 4);
    if let Some(Operand::Imm(offset)) = insn.operands.get(2) {
        assert_eq!(offset.effective_value(), 0x10);
    } else {
        panic!("Expected ADDG offset immediate");
    }

    // SUBG X0, X1, #0x10, #0: d1810020
    let insn = decode_bytes(&[0x20, 0x00, 0x81, 0xd1]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::SUBG);

    for raw in [
        addsub_tags_raw(0, 0, 0, 0),
        addsub_tags_raw(1, 0, 1, 0),
        addsub_tags_raw(1, 0, 0, 1),
        addsub_tags_raw(0, 1, 0, 0),
        addsub_tags_raw(1, 1, 1, 0),
        addsub_tags_raw(1, 1, 0, 1),
        // Bits [15:14] should be zero.
        addsub_tags_raw(1, 0, 0, 0) | 1 << 14,
        addsub_tags_raw(1, 0, 0, 0) | 2 << 14,
        addsub_tags_raw(1, 1, 0, 0) | 3 << 14,
    ] {
        let insn = Aarch64Decoder::decode(raw).unwrap();
        assert_eq!(insn.mnemonic, Mnemonic::UNDEFINED, "raw={raw:#010x}");
    }
}

#[test]
fn test_mte_dp2_register_31_decode() {
    fn mte_dp2(s: u32, opcode: u32, rn: u32, rm: u32, rd: u32) -> u32 {
        (1 << 31)
            | ((s & 1) << 29)
            | (0b0011010110 << 21)
            | ((rm & 0x1f) << 16)
            | ((opcode & 0x3f) << 10)
            | ((rn & 0x1f) << 5)
            | (rd & 0x1f)
    }

    let subp = Aarch64Decoder::decode(mte_dp2(0, 0b000000, 31, 31, 0)).unwrap();
    assert_eq!(subp.mnemonic, Mnemonic::SUBP);
    assert!(!subp.sets_flags);
    assert!(matches!(subp.operands.get(0), Some(Operand::Reg(reg)) if reg.num == 0 && !reg.is_sp));
    assert!(matches!(subp.operands.get(1), Some(Operand::Reg(reg)) if reg.num == 31 && reg.is_sp));
    assert!(matches!(subp.operands.get(2), Some(Operand::Reg(reg)) if reg.num == 31 && reg.is_sp));

    let subps = Aarch64Decoder::decode(mte_dp2(1, 0b000000, 1, 31, 0)).unwrap();
    assert_eq!(subps.mnemonic, Mnemonic::SUBPS);
    assert!(subps.sets_flags);
    assert!(matches!(subps.operands.get(1), Some(Operand::Reg(reg)) if reg.num == 1 && !reg.is_sp));
    assert!(matches!(subps.operands.get(2), Some(Operand::Reg(reg)) if reg.num == 31 && reg.is_sp));

    let invalid_s_bit = Aarch64Decoder::decode(mte_dp2(1, 0b001000, 1, 2, 0)).unwrap();
    assert_eq!(invalid_s_bit.mnemonic, Mnemonic::UNDEFINED);

    let irg = Aarch64Decoder::decode(mte_dp2(0, 0b000100, 31, 2, 31)).unwrap();
    assert_eq!(irg.mnemonic, Mnemonic::IRG);
    assert!(matches!(irg.operands.get(0), Some(Operand::Reg(reg)) if reg.num == 31 && reg.is_sp));
    assert!(matches!(irg.operands.get(1), Some(Operand::Reg(reg)) if reg.num == 31 && reg.is_sp));
    assert!(matches!(irg.operands.get(2), Some(Operand::Reg(reg)) if reg.num == 2 && !reg.is_sp));

    let gmi = Aarch64Decoder::decode(mte_dp2(0, 0b000101, 31, 31, 0)).unwrap();
    assert_eq!(gmi.mnemonic, Mnemonic::GMI);
    assert!(matches!(gmi.operands.get(0), Some(Operand::Reg(reg)) if reg.num == 0 && !reg.is_sp));
    assert!(matches!(gmi.operands.get(1), Some(Operand::Reg(reg)) if reg.num == 31 && reg.is_sp));
    assert!(matches!(gmi.operands.get(2), Some(Operand::Reg(reg)) if reg.num == 31 && !reg.is_sp));
}

#[test]
fn test_mte_tag_memory_decode() {
    fn tag_mem(opc: u32, imm9: i32, op2: u32, rn: u32, rt: u32) -> u32 {
        (0xD9 << 24)
            | ((opc & 0x3) << 22)
            | (1 << 21)
            | (((imm9 as u32) & 0x1ff) << 12)
            | ((op2 & 0x3) << 10)
            | ((rn & 0x1f) << 5)
            | (rt & 0x1f)
    }

    let ldg = Aarch64Decoder::decode(tag_mem(0b01, -1, 0b00, 31, 31)).unwrap();
    assert_eq!(ldg.mnemonic, Mnemonic::LDG);
    assert!(matches!(ldg.operands.get(0), Some(Operand::Reg(reg)) if reg.num == 31 && !reg.is_sp));
    assert!(matches!(
        ldg.operands.get(1),
        Some(Operand::Mem(mem))
            if mem.base.num == 31
                && mem.base.is_sp
                && mem.mode == AddressingMode::Offset
                && mem.offset == MemOffset::Imm(-16)
    ));

    let cases = [
        (0b00, 0b01, Mnemonic::STG, AddressingMode::PostIndex),
        (0b01, 0b10, Mnemonic::STZG, AddressingMode::Offset),
        (0b10, 0b11, Mnemonic::ST2G, AddressingMode::PreIndex),
        (0b11, 0b10, Mnemonic::STZ2G, AddressingMode::Offset),
    ];
    for (opc, op2, mnemonic, mode) in cases {
        let insn = Aarch64Decoder::decode(tag_mem(opc, -1, op2, 31, 31)).unwrap();
        assert_eq!(insn.mnemonic, mnemonic);
        assert!(
            matches!(insn.operands.get(0), Some(Operand::Reg(reg)) if reg.num == 31 && !reg.is_sp)
        );
        assert!(matches!(
            insn.operands.get(1),
            Some(Operand::Mem(mem))
                if mem.base.num == 31
                    && mem.base.is_sp
                    && mem.mode == mode
                    && mem.offset == MemOffset::Imm(-16)
        ));
    }

    let unnamed_bulk = Aarch64Decoder::decode(tag_mem(0b00, -1, 0b00, 1, 0)).unwrap();
    assert_eq!(unnamed_bulk.mnemonic, Mnemonic::UNKNOWN);
}

#[test]
fn test_pacga_register_31_decode() {
    fn pacga(rn: u32, rm: u32, rd: u32) -> u32 {
        (1 << 31)
            | (0b0011010110 << 21)
            | ((rm & 0x1f) << 16)
            | (0b001100 << 10)
            | ((rn & 0x1f) << 5)
            | (rd & 0x1f)
    }

    let dst_src_xzr = Aarch64Decoder::decode(pacga(31, 2, 31)).unwrap();
    assert_eq!(dst_src_xzr.mnemonic, Mnemonic::PACGA);
    assert!(
        matches!(dst_src_xzr.operands.get(0), Some(Operand::Reg(reg)) if reg.num == 31 && !reg.is_sp)
    );
    assert!(
        matches!(dst_src_xzr.operands.get(1), Some(Operand::Reg(reg)) if reg.num == 31 && !reg.is_sp)
    );
    assert!(
        matches!(dst_src_xzr.operands.get(2), Some(Operand::Reg(reg)) if reg.num == 2 && !reg.is_sp)
    );

    let sp_modifier = Aarch64Decoder::decode(pacga(1, 31, 0)).unwrap();
    assert_eq!(sp_modifier.mnemonic, Mnemonic::PACGA);
    assert!(
        matches!(sp_modifier.operands.get(0), Some(Operand::Reg(reg)) if reg.num == 0 && !reg.is_sp)
    );
    assert!(
        matches!(sp_modifier.operands.get(1), Some(Operand::Reg(reg)) if reg.num == 1 && !reg.is_sp)
    );
    assert!(
        matches!(sp_modifier.operands.get(2), Some(Operand::Reg(reg)) if reg.num == 31 && reg.is_sp)
    );
}

#[test]
fn test_pauth_dp1_decode() {
    fn pauth_dp1(opcode: u32, rn: u32, rd: u32) -> u32 {
        (1 << 31)
            | (0b1011010110 << 21)
            | (0b00001 << 16)
            | ((opcode & 0x3f) << 10)
            | ((rn & 0x1f) << 5)
            | (rd & 0x1f)
    }

    let modifier_forms = [
        (0b000000, Mnemonic::PACIA),
        (0b000001, Mnemonic::PACIB),
        (0b000010, Mnemonic::PACDA),
        (0b000011, Mnemonic::PACDB),
        (0b000100, Mnemonic::AUTIA),
        (0b000101, Mnemonic::AUTIB),
        (0b000110, Mnemonic::AUTDA),
        (0b000111, Mnemonic::AUTDB),
    ];
    for (opcode, mnemonic) in modifier_forms {
        let insn = Aarch64Decoder::decode(pauth_dp1(opcode, 31, 0)).unwrap();
        assert_eq!(insn.mnemonic, mnemonic);
        assert_eq!(insn.operands.len(), 2);
        assert!(
            matches!(insn.operands.get(0), Some(Operand::Reg(reg)) if reg.num == 0 && !reg.is_sp)
        );
        assert!(
            matches!(insn.operands.get(1), Some(Operand::Reg(reg)) if reg.num == 31 && reg.is_sp)
        );
    }

    let zero_modifier_forms = [
        (0b001000, Mnemonic::PACIZA),
        (0b001001, Mnemonic::PACIZB),
        (0b001010, Mnemonic::PACDZA),
        (0b001011, Mnemonic::PACDZB),
        (0b001100, Mnemonic::AUTIZA),
        (0b001101, Mnemonic::AUTIZB),
        (0b001110, Mnemonic::AUTDZA),
        (0b001111, Mnemonic::AUTDZB),
        (0b010000, Mnemonic::XPACI),
        (0b010001, Mnemonic::XPACD),
    ];
    for (opcode, mnemonic) in zero_modifier_forms {
        let insn = Aarch64Decoder::decode(pauth_dp1(opcode, 31, 31)).unwrap();
        assert_eq!(insn.mnemonic, mnemonic);
        assert_eq!(insn.operands.len(), 1);
        assert!(
            matches!(insn.operands.get(0), Some(Operand::Reg(reg)) if reg.num == 31 && !reg.is_sp)
        );

        let invalid_rn = Aarch64Decoder::decode(pauth_dp1(opcode, 1, 0)).unwrap();
        assert_eq!(invalid_rn.mnemonic, Mnemonic::UNDEFINED);
    }
}

#[test]
fn test_cmp_imm() {
    // CMP X0, #0 -> SUBS XZR, X0, #0: f100001f
    let insn = decode_bytes(&[0x1f, 0x00, 0x00, 0xf1]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::CMP);
    assert!(insn.sets_flags);
}

#[test]
fn test_bitfield_extend_aliases_use_two_register_operands() {
    for (bytes, mnemonic, dst, src) in [
        (
            [0x20, 0x1c, 0x40, 0x93],
            Mnemonic::SXTB,
            Register::x(0),
            Register::w(1),
        ),
        (
            [0x20, 0x3c, 0x40, 0x93],
            Mnemonic::SXTH,
            Register::x(0),
            Register::w(1),
        ),
        (
            [0x20, 0x1c, 0x00, 0x13],
            Mnemonic::SXTB,
            Register::w(0),
            Register::w(1),
        ),
        (
            [0x20, 0x3c, 0x00, 0x13],
            Mnemonic::SXTH,
            Register::w(0),
            Register::w(1),
        ),
        (
            [0x20, 0x7c, 0x40, 0x93],
            Mnemonic::SXTW,
            Register::x(0),
            Register::w(1),
        ),
        (
            [0x20, 0x1c, 0x00, 0x53],
            Mnemonic::UXTB,
            Register::w(0),
            Register::w(1),
        ),
        (
            [0x20, 0x3c, 0x00, 0x53],
            Mnemonic::UXTH,
            Register::w(0),
            Register::w(1),
        ),
    ] {
        let insn = decode_bytes(&bytes).unwrap();
        assert_eq!(insn.mnemonic, mnemonic);
        assert_eq!(insn.operands.len(), 2);
        assert!(matches!(insn.operands.get(0), Some(Operand::Reg(reg)) if *reg == dst));
        assert!(matches!(insn.operands.get(1), Some(Operand::Reg(reg)) if *reg == src));
    }
}

#[test]
fn test_b() {
    // B #0x100: 14000040
    let insn = decode_bytes(&[0x40, 0x00, 0x00, 0x14]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::B);
    if let Some(Operand::Label(offset)) = insn.operands.first() {
        assert_eq!(*offset, 0x100);
    } else {
        panic!("Expected label operand");
    }
}

#[test]
fn test_bl() {
    // BL #0x100: 94000040
    let insn = decode_bytes(&[0x40, 0x00, 0x00, 0x94]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::BL);
}

#[test]
fn test_cbz() {
    // CBZ X0, #0x10: b4000080
    let insn = decode_bytes(&[0x80, 0x00, 0x00, 0xb4]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::CBZ);
}

#[test]
fn test_cbnz() {
    // CBNZ W0, #0x10: 35000080
    let insn = decode_bytes(&[0x80, 0x00, 0x00, 0x35]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::CBNZ);
}

#[test]
fn test_ldr_imm() {
    // LDR X0, [X1]: f9400020
    let insn = decode_bytes(&[0x20, 0x00, 0x40, 0xf9]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::LDR);
    assert_eq!(insn.operands.len(), 2);
}

#[test]
fn test_str_imm() {
    // STR X0, [X1]: f9000020
    let insn = decode_bytes(&[0x20, 0x00, 0x00, 0xf9]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::STR);
}

#[test]
fn test_ldp() {
    // LDP X0, X1, [SP]: a9400be0
    let insn = decode_bytes(&[0xe0, 0x07, 0x40, 0xa9]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::LDP);
    assert_eq!(insn.operands.len(), 3);
}

#[test]
fn test_stp() {
    // STP X29, X30, [SP, #-16]!: a9bf7bfd
    let insn = decode_bytes(&[0xfd, 0x7b, 0xbf, 0xa9]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::STP);
}

#[test]
fn test_stgp_decode() {
    fn pair(opc: u32, mode: u32, l: u32, imm7: i32, rt2: u32, rn: u32, rt: u32) -> u32 {
        (opc << 30)
            | (0b101 << 27)
            | (mode << 23)
            | (l << 22)
            | (((imm7 as u32) & 0x7f) << 15)
            | ((rt2 & 0x1f) << 10)
            | ((rn & 0x1f) << 5)
            | (rt & 0x1f)
    }

    let cases = [
        (0b01, AddressingMode::PostIndex),
        (0b10, AddressingMode::Offset),
        (0b11, AddressingMode::PreIndex),
    ];
    for (mode_bits, mode) in cases {
        let insn = Aarch64Decoder::decode(pair(0b01, mode_bits, 0, -1, 30, 31, 31)).unwrap();
        assert_eq!(insn.mnemonic, Mnemonic::STGP);
        assert!(
            matches!(insn.operands.get(0), Some(Operand::Reg(reg)) if reg.num == 31 && !reg.is_sp)
        );
        assert!(
            matches!(insn.operands.get(1), Some(Operand::Reg(reg)) if reg.num == 30 && !reg.is_sp)
        );
        assert!(matches!(
            insn.operands.get(2),
            Some(Operand::Mem(mem))
                if mem.base.num == 31
                    && mem.base.is_sp
                    && mem.mode == mode
                    && mem.offset == MemOffset::Imm(-16)
        ));
    }

    let no_allocate = Aarch64Decoder::decode(pair(0b01, 0b00, 0, 0, 1, 2, 0)).unwrap();
    assert_eq!(no_allocate.mnemonic, Mnemonic::UNDEFINED);
}

#[test]
fn test_lrcpc3_pair_decode() {
    fn pair(mode: u32, l: u32, imm7: i32, rt2: u32, rn: u32, rt: u32) -> u32 {
        (0b11 << 30)
            | (0b101 << 27)
            | (mode << 23)
            | (l << 22)
            | (((imm7 as u32) & 0x7f) << 15)
            | ((rt2 & 0x1f) << 10)
            | ((rn & 0x1f) << 5)
            | (rt & 0x1f)
    }

    let cases = [
        (0b00, 1, Mnemonic::LDTNP, AddressingMode::Offset),
        (0b00, 0, Mnemonic::STTNP, AddressingMode::Offset),
        (0b10, 1, Mnemonic::LDTP, AddressingMode::Offset),
        (0b01, 0, Mnemonic::STTP, AddressingMode::PostIndex),
        (0b11, 1, Mnemonic::LDTP, AddressingMode::PreIndex),
    ];

    for (mode_bits, l, mnemonic, mode) in cases {
        let insn = Aarch64Decoder::decode(pair(mode_bits, l, -1, 30, 31, 29)).unwrap();
        assert_eq!(insn.mnemonic, mnemonic);
        assert!(
            matches!(insn.operands.get(0), Some(Operand::Reg(reg)) if reg.num == 29 && reg.is_64bit && !reg.is_sp)
        );
        assert!(
            matches!(insn.operands.get(1), Some(Operand::Reg(reg)) if reg.num == 30 && reg.is_64bit && !reg.is_sp)
        );
        assert!(matches!(
            insn.operands.get(2),
            Some(Operand::Mem(mem))
                if mem.base.num == 31
                    && mem.base.is_sp
                    && mem.mode == mode
                    && mem.offset == MemOffset::Imm(-8)
        ));
    }
}

#[test]
fn test_ordered_unscaled_decode() {
    fn ordered(size: u32, opc: u32, imm9: i32, rn: u32, rt: u32) -> u32 {
        (size << 30)
            | (0b011001 << 24)
            | (opc << 22)
            | (((imm9 as u32) & 0x1ff) << 12)
            | ((rn & 0x1f) << 5)
            | (rt & 0x1f)
    }

    let cases = [
        (0b00, 0b00, Mnemonic::STLURB, false),
        (0b01, 0b00, Mnemonic::STLURH, false),
        (0b10, 0b00, Mnemonic::STLUR, false),
        (0b11, 0b00, Mnemonic::STLUR, true),
        (0b00, 0b01, Mnemonic::LDAPURB, false),
        (0b01, 0b01, Mnemonic::LDAPURH, false),
        (0b10, 0b01, Mnemonic::LDAPUR, false),
        (0b11, 0b01, Mnemonic::LDAPUR, true),
        (0b00, 0b10, Mnemonic::LDAPURSB, true),
        (0b01, 0b10, Mnemonic::LDAPURSH, true),
        (0b10, 0b10, Mnemonic::LDAPURSW, true),
        (0b00, 0b11, Mnemonic::LDAPURSB, false),
        (0b01, 0b11, Mnemonic::LDAPURSH, false),
    ];

    for (size, opc, mnemonic, is_64bit) in cases {
        let insn = Aarch64Decoder::decode(ordered(size, opc, -16, 31, 29)).unwrap();
        assert_eq!(insn.mnemonic, mnemonic);
        assert!(
            matches!(insn.operands.get(0), Some(Operand::Reg(reg)) if reg.num == 29 && reg.is_64bit == is_64bit && !reg.is_sp)
        );
        assert!(matches!(
            insn.operands.get(1),
            Some(Operand::Mem(mem))
                if mem.base.num == 31
                    && mem.base.is_sp
                    && mem.mode == AddressingMode::Offset
                    && mem.offset == MemOffset::Imm(-16)
        ));
    }

    let invalid_signed_x = Aarch64Decoder::decode(ordered(0b11, 0b10, 0, 1, 0)).unwrap();
    assert_eq!(invalid_signed_x.mnemonic, Mnemonic::UNDEFINED);
    let invalid_signed_w = Aarch64Decoder::decode(ordered(0b10, 0b11, 0, 1, 0)).unwrap();
    assert_eq!(invalid_signed_w.mnemonic, Mnemonic::UNDEFINED);
}

#[test]
fn test_unprivileged_load_store_decode() {
    fn unprivileged(size: u32, opc: u32, imm9: i32, rn: u32, rt: u32) -> u32 {
        (size << 30)
            | (0b111 << 27)
            | (opc << 22)
            | (((imm9 as u32) & 0x1ff) << 12)
            | (0b10 << 10)
            | ((rn & 0x1f) << 5)
            | (rt & 0x1f)
    }

    let cases = [
        (0b00, 0b00, Mnemonic::STTRB, false),
        (0b01, 0b00, Mnemonic::STTRH, false),
        (0b10, 0b00, Mnemonic::STTR, false),
        (0b11, 0b00, Mnemonic::STTR, true),
        (0b00, 0b01, Mnemonic::LDTRB, false),
        (0b01, 0b01, Mnemonic::LDTRH, false),
        (0b10, 0b01, Mnemonic::LDTR, false),
        (0b11, 0b01, Mnemonic::LDTR, true),
        (0b00, 0b10, Mnemonic::LDTRSB, true),
        (0b01, 0b10, Mnemonic::LDTRSH, true),
        (0b10, 0b10, Mnemonic::LDTRSW, true),
        (0b00, 0b11, Mnemonic::LDTRSB, false),
        (0b01, 0b11, Mnemonic::LDTRSH, false),
    ];

    for (size, opc, mnemonic, is_64bit) in cases {
        let insn = Aarch64Decoder::decode(unprivileged(size, opc, -16, 31, 29)).unwrap();
        assert_eq!(insn.mnemonic, mnemonic);
        assert!(
            matches!(insn.operands.get(0), Some(Operand::Reg(reg)) if reg.num == 29 && reg.is_64bit == is_64bit && !reg.is_sp)
        );
        assert!(matches!(
            insn.operands.get(1),
            Some(Operand::Mem(mem))
                if mem.base.num == 31
                    && mem.base.is_sp
                    && mem.mode == AddressingMode::Offset
                    && mem.offset == MemOffset::Imm(-16)
        ));
    }

    let invalid_signed_x = Aarch64Decoder::decode(unprivileged(0b11, 0b10, 0, 1, 0)).unwrap();
    assert_eq!(invalid_signed_x.mnemonic, Mnemonic::UNDEFINED);
    let invalid_signed_w = Aarch64Decoder::decode(unprivileged(0b10, 0b11, 0, 1, 0)).unwrap();
    assert_eq!(invalid_signed_w.mnemonic, Mnemonic::UNDEFINED);
}

#[test]
fn test_svc() {
    // SVC #0: d4000001
    let insn = decode_bytes(&[0x01, 0x00, 0x00, 0xd4]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::SVC);
}

#[test]
fn test_brk() {
    // BRK #0: d4200000
    let insn = decode_bytes(&[0x00, 0x00, 0x20, 0xd4]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::BRK);
}

#[test]
fn test_and_shifted_reg() {
    // AND X0, X1, X2: 8a020020
    let insn = decode_bytes(&[0x20, 0x00, 0x02, 0x8a]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::AND);
}

#[test]
fn test_orr_shifted_reg() {
    // ORR X0, X1, X2: aa020020
    let insn = decode_bytes(&[0x20, 0x00, 0x02, 0xaa]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::ORR);
}

#[test]
fn test_mov_reg() {
    // MOV X0, X1 -> ORR X0, XZR, X1: aa0103e0
    let insn = decode_bytes(&[0xe0, 0x03, 0x01, 0xaa]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::MOV);
}

#[test]
fn test_logical_shifted_mov_alias_requires_lsl_zero() {
    let mov = decode_bytes(&[0xe0, 0x03, 0x01, 0xaa]).unwrap();
    assert_eq!(mov.mnemonic, Mnemonic::MOV);
    assert_eq!(mov.operands.len(), 2);

    for bytes in [
        [0xe0, 0x03, 0x41, 0xaa], // ORR X0, XZR, X1, LSR #0
        [0xe0, 0x03, 0x81, 0xaa], // ORR X0, XZR, X1, ASR #0
    ] {
        let insn = decode_bytes(&bytes).unwrap();
        assert_eq!(insn.mnemonic, Mnemonic::ORR);
        assert_eq!(insn.operands.len(), 3);
        assert!(
            matches!(insn.operands.get(1), Some(Operand::Reg(reg)) if *reg == Register::zr(true))
        );
        assert!(
            matches!(insn.operands.get(2), Some(Operand::ShiftedReg(shifted)) if shifted.immediate_amount() == Some(0))
        );
    }
}

#[test]
fn test_bfm_xzr_extract_low_keeps_bfxil_alias() {
    let insn = decode_bytes(&[0xe0, 0x07, 0x41, 0xb3]).unwrap();

    assert_eq!(insn.mnemonic, Mnemonic::BFXIL);
    assert!(matches!(insn.operands.get(0), Some(Operand::Reg(reg)) if *reg == Register::x(0)));
    assert!(matches!(insn.operands.get(1), Some(Operand::Reg(reg)) if *reg == Register::zr(true)));
    assert!(matches!(insn.operands.get(2), Some(Operand::Imm(imm)) if imm.value == 1));
    assert!(matches!(insn.operands.get(3), Some(Operand::Imm(imm)) if imm.value == 1));
}

#[test]
fn test_madd() {
    // MADD X0, X1, X2, X3: 9b020c20
    let insn = decode_bytes(&[0x20, 0x0c, 0x02, 0x9b]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::MADD);
}

#[test]
fn test_mul() {
    // MUL X0, X1, X2 -> MADD X0, X1, X2, XZR: 9b027c20
    let insn = decode_bytes(&[0x20, 0x7c, 0x02, 0x9b]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::MUL);
}

#[test]
fn test_long_multiply_negative_aliases() {
    for (bytes, mnemonic) in [
        ([0x20, 0xfc, 0x22, 0x9b], Mnemonic::SMNEGL),
        ([0x20, 0xfc, 0xa2, 0x9b], Mnemonic::UMNEGL),
    ] {
        let insn = decode_bytes(&bytes).unwrap();
        assert_eq!(insn.mnemonic, mnemonic);
        assert_eq!(insn.operands.len(), 3);
        assert!(matches!(insn.operands.get(0), Some(Operand::Reg(reg)) if *reg == Register::x(0)));
        assert!(matches!(insn.operands.get(1), Some(Operand::Reg(reg)) if *reg == Register::w(1)));
        assert!(matches!(insn.operands.get(2), Some(Operand::Reg(reg)) if *reg == Register::w(2)));
    }
}

#[test]
fn test_high_multiply_omits_ra_operand() {
    fn dp3(sf: u32, op31: u32, o0: u32, ra: u32) -> u32 {
        (sf << 31)
            | (0b11011 << 24)
            | (op31 << 21)
            | (2 << 16)
            | (o0 << 15)
            | ((ra & 0x1f) << 10)
            | (1 << 5)
    }

    for (mnemonic, op31, o0) in [(Mnemonic::SMULH, 0b010, 0), (Mnemonic::UMULH, 0b110, 0)] {
        for ra in [3, 31] {
            let insn = Aarch64Decoder::decode(dp3(1, op31, o0, ra)).unwrap();
            assert_eq!(insn.mnemonic, mnemonic);
            assert_eq!(insn.operands.len(), 3, "ra={ra}");
        }
    }
}

#[test]
fn test_udiv() {
    // UDIV X0, X1, X2: 9ac20820
    let insn = decode_bytes(&[0x20, 0x08, 0xc2, 0x9a]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::UDIV);
}

#[test]
fn test_sdiv() {
    // SDIV X0, X1, X2: 9ac20c20
    let insn = decode_bytes(&[0x20, 0x0c, 0xc2, 0x9a]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::SDIV);
}

#[test]
fn test_csel() {
    // CSEL X0, X1, X2, EQ: 9a820020
    let insn = decode_bytes(&[0x20, 0x00, 0x82, 0x9a]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::CSEL);
}

#[test]
fn test_csinv_keeps_source_operands() {
    // CSINV X0, X1, X2, NE: da821020
    let insn = decode_bytes(&[0x20, 0x10, 0x82, 0xda]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::CSINV);
    assert_eq!(insn.operands.len(), 4);
    assert!(matches!(insn.operands.get(1), Some(Operand::Reg(reg)) if reg.num == 1));
    assert!(matches!(insn.operands.get(2), Some(Operand::Reg(reg)) if reg.num == 2));
    assert!(matches!(
        insn.operands.get(3),
        Some(Operand::Cond(Condition::NE))
    ));
}

#[test]
fn test_csetm_omits_source_operands() {
    // CSETM X0, EQ (CSINV X0, XZR, XZR, NE): da9f13e0
    let insn = decode_bytes(&[0xe0, 0x13, 0x9f, 0xda]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::CSETM);
    assert_eq!(insn.operands.len(), 2);
    assert!(matches!(
        insn.operands.get(1),
        Some(Operand::Cond(Condition::EQ))
    ));
}

#[test]
fn test_cond_select_aliases_invert_condition_operand() {
    fn csel(sf: u32, op: u32, op2: u32, rn: u32, rm: u32, cond: u32) -> u32 {
        (sf << 31)
            | (op << 30)
            | (0b11010100 << 21)
            | ((rm & 0x1f) << 16)
            | ((cond & 0xf) << 12)
            | ((op2 & 0x3) << 10)
            | ((rn & 0x1f) << 5)
    }

    for (mnemonic, raw, cond_idx) in [
        (Mnemonic::CSET, csel(1, 0, 0b01, 31, 31, 1), 1),
        (Mnemonic::CSETM, csel(1, 1, 0b00, 31, 31, 1), 1),
        (Mnemonic::CINC, csel(1, 0, 0b01, 1, 1, 1), 2),
        (Mnemonic::CINV, csel(1, 1, 0b00, 1, 1, 1), 2),
        (Mnemonic::CNEG, csel(1, 1, 0b01, 1, 1, 1), 2),
    ] {
        let insn = Aarch64Decoder::decode(raw).unwrap();
        assert_eq!(insn.mnemonic, mnemonic);
        assert!(matches!(
            insn.operands.get(cond_idx),
            Some(Operand::Cond(Condition::EQ))
        ));
    }

    let insn = Aarch64Decoder::decode(csel(1, 0, 0b00, 1, 2, 1)).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::CSEL);
    assert!(matches!(
        insn.operands.get(3),
        Some(Operand::Cond(Condition::NE))
    ));
}

#[test]
fn test_wfxt_decode() {
    let wfet = decode_bytes(&[0x00, 0x10, 0x03, 0xd5]).unwrap();
    assert_eq!(wfet.mnemonic, Mnemonic::WFET);
    assert!(matches!(
        wfet.operands.first(),
        Some(Operand::Reg(reg)) if reg.num == 0 && reg.is_64bit
    ));

    let wfit = decode_bytes(&[0x21, 0x10, 0x03, 0xd5]).unwrap();
    assert_eq!(wfit.mnemonic, Mnemonic::WFIT);
    assert!(matches!(
        wfit.operands.first(),
        Some(Operand::Reg(reg)) if reg.num == 1 && reg.is_64bit
    ));

    let wfet_xzr = decode_bytes(&[0x1f, 0x10, 0x03, 0xd5]).unwrap();
    assert_eq!(wfet_xzr.mnemonic, Mnemonic::WFET);
    assert!(matches!(
        wfet_xzr.operands.first(),
        Some(Operand::Reg(reg)) if reg.num == 31 && !reg.is_sp
    ));
}

#[test]
fn test_dgh_hint_decode() {
    let insn = decode_bytes(&[0xdf, 0x20, 0x03, 0xd5]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::DGH);
    assert!(insn.operands.is_empty());
}

#[test]
fn test_adc() {
    // ADC X0, X1, X2: 9a020020
    let insn = decode_bytes(&[0x20, 0x00, 0x02, 0x9a]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::ADC);
}

#[test]
fn test_sbc_xzr_source_decodes_ngc_aliases() {
    fn addsub_carry(sf: u32, op: u32, s: u32, rn: u32) -> u32 {
        (sf << 31) | (op << 30) | (s << 29) | (0b11010000 << 21) | (2 << 16) | ((rn & 0x1f) << 5)
    }

    let sbc = Aarch64Decoder::decode(addsub_carry(1, 1, 0, 31)).unwrap();
    assert_eq!(sbc.mnemonic, Mnemonic::NGC);
    assert_eq!(sbc.operands.len(), 2);
    assert!(matches!(sbc.operands.get(0), Some(Operand::Reg(reg)) if *reg == Register::x(0)));
    assert!(matches!(sbc.operands.get(1), Some(Operand::Reg(reg)) if *reg == Register::x(2)));

    let sbcs = Aarch64Decoder::decode(addsub_carry(0, 1, 1, 31)).unwrap();
    assert_eq!(sbcs.mnemonic, Mnemonic::NGCS);
    assert!(sbcs.sets_flags);
    assert_eq!(sbcs.operands.len(), 2);
    assert!(matches!(sbcs.operands.get(0), Some(Operand::Reg(reg)) if *reg == Register::w(0)));
    assert!(matches!(sbcs.operands.get(1), Some(Operand::Reg(reg)) if *reg == Register::w(2)));
}

#[test]
fn test_rbit() {
    // RBIT X0, X1: dac00020
    let insn = decode_bytes(&[0x20, 0x00, 0xc0, 0xda]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::RBIT);
}

#[test]
fn test_rev() {
    // REV X0, X1: dac00c20
    let insn = decode_bytes(&[0x20, 0x0c, 0xc0, 0xda]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::REV);

    // REV W0, W1: 5ac00820
    let insn = decode_bytes(&[0x20, 0x08, 0xc0, 0x5a]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::REV);
}

#[test]
fn test_clz() {
    // CLZ X0, X1: dac01020
    let insn = decode_bytes(&[0x20, 0x10, 0xc0, 0xda]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::CLZ);
}

#[test]
fn test_dp_1_source_rejects_reserved_opcode2_values() {
    for raw in [
        0xdac0_0020, // RBIT X0, X1
        0xdac0_0420, // REV16 X0, X1
        0xdac0_0820, // REV32 X0, X1
        0xdac0_0c20, // REV X0, X1
        0xdac0_1020, // CLZ X0, X1
        0xdac0_1420, // CLS X0, X1
    ] {
        for opcode2 in 2..=0x1F {
            let insn = Aarch64Decoder::decode(raw | (opcode2 << 16)).unwrap();
            assert_eq!(insn.mnemonic, Mnemonic::UNKNOWN);
        }
    }
}

#[test]
fn test_scalar_fp_decoder_classifies_by_subfields() {
    // #48: the scalar FP routing sent every [28:24]=11110, [21]=1 encoding
    // to the 2-source decoder, but floating-point compare / conditional
    // compare / conditional select / immediate forms all share bit 21 and
    // are distinguished by finer subfields ([11:10], [14:10], [13:10]).
    // The old fallthrough table actively mis-decoded several of them, and
    // reserved type 0b10 aliased to single precision in both the 2- and
    // 3-source helpers.
    let fp_size = |insn: &DecodedInsn, idx: usize| match insn.operands[idx] {
        Operand::FpReg(r) => r.size,
        ref other => panic!("operand {idx} not an FP reg: {other:?}"),
    };

    // --- 2-source still decodes correctly (must not regress) ---
    // FADD S0,S1,S2 / FADD D0,D1,D2 / FDIV S0,S1,S2
    assert_eq!(
        Aarch64Decoder::decode(0x1E22_2820).unwrap().mnemonic,
        Mnemonic::FADD
    );
    assert_eq!(
        Aarch64Decoder::decode(0x1E62_2820).unwrap().mnemonic,
        Mnemonic::FADD
    );
    assert_eq!(
        Aarch64Decoder::decode(0x1E22_1820).unwrap().mnemonic,
        Mnemonic::FDIV
    );
    assert_eq!(
        fp_size(&Aarch64Decoder::decode(0x1E22_2820).unwrap(), 0),
        FpRegSize::S
    );
    assert_eq!(
        fp_size(&Aarch64Decoder::decode(0x1E62_2820).unwrap(), 0),
        FpRegSize::D
    );

    // --- 1-source still decodes correctly ---
    // FABS S0,S1 / FNEG S0,S1
    assert_eq!(
        Aarch64Decoder::decode(0x1E20_C020).unwrap().mnemonic,
        Mnemonic::FABS
    );
    assert_eq!(
        Aarch64Decoder::decode(0x1E21_4020).unwrap().mnemonic,
        Mnemonic::FNEG
    );

    // --- the fix: classes that merely share bit 21 must not mis-decode ---
    // FCSEL S0,S1,S2,NE ([11:10]=11): old table read [15:10]=0x07 as FCMP.
    let fcsel = Aarch64Decoder::decode(0x1E22_1C20).unwrap();
    assert_eq!(fcsel.mnemonic, Mnemonic::FCSEL);
    assert_eq!(fp_size(&fcsel, 0), FpRegSize::S);
    assert!(matches!(
        fcsel.operands.get(3),
        Some(Operand::Cond(Condition::NE))
    ));
    // FCCMP S1,S2,#0,EQ ([11:10]=01): old table read [15:10]=0x01 as FCMP.
    assert_eq!(
        Aarch64Decoder::decode(0x1E22_0420).unwrap().mnemonic,
        Mnemonic::UNKNOWN
    );
    // FCMP S1,S2 ([13:10]=1000): compare class, not 2-source arithmetic.
    let fcmp = Aarch64Decoder::decode(0x1E22_2020).unwrap();
    assert_eq!(fcmp.mnemonic, Mnemonic::FCMP);
    assert_eq!(fcmp.operands.len(), 2);
    assert_eq!(fp_size(&fcmp, 0), FpRegSize::S);

    // --- reserved type 0b10 must be undefined, not aliased to single ---
    // 2-source FADD-shaped word with ptype=0b10.
    assert_eq!(
        Aarch64Decoder::decode(0x1EA2_2820).unwrap().mnemonic,
        Mnemonic::UNDEFINED
    );

    // --- 3-source: half precision keeps H, reserved 0b10 is undefined ---
    // FMADD H0,H1,H2,H3 (type=0b11): old `size & 1` mislabeled the size as D.
    let fmadd_h = Aarch64Decoder::decode(0x1FC2_0C20).unwrap();
    assert_eq!(fmadd_h.mnemonic, Mnemonic::FMADD);
    assert_eq!(fp_size(&fmadd_h, 0), FpRegSize::H);
    // type=0b10 reserved → undefined (old `size & 1` aliased it to single).
    assert_eq!(
        Aarch64Decoder::decode(0x1F82_0C20).unwrap().mnemonic,
        Mnemonic::UNDEFINED
    );
}

#[test]
fn test_lsl_reg() {
    // LSL X0, X1, X2: 9ac22020
    let insn = decode_bytes(&[0x20, 0x20, 0xc2, 0x9a]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::LSL);
}

#[test]
fn test_lsr_reg() {
    // LSR X0, X1, X2: 9ac22420
    let insn = decode_bytes(&[0x20, 0x24, 0xc2, 0x9a]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::LSR);
}

#[test]
fn test_asr_reg() {
    // ASR X0, X1, X2: 9ac22820
    let insn = decode_bytes(&[0x20, 0x28, 0xc2, 0x9a]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::ASR);
}

#[test]
fn test_tbz() {
    // TBZ X0, #0, #0x10: 36000080
    let insn = decode_bytes(&[0x80, 0x00, 0x00, 0x36]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::TBZ);
}

#[test]
fn test_tbnz() {
    // TBNZ X0, #0, #0x10: 37000080
    let insn = decode_bytes(&[0x80, 0x00, 0x00, 0x37]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::TBNZ);
}

#[test]
fn test_br() {
    // BR X0: d61f0000
    let insn = decode_bytes(&[0x00, 0x00, 0x1f, 0xd6]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::BR);
}

#[test]
fn test_blr() {
    // BLR X0: d63f0000
    let insn = decode_bytes(&[0x00, 0x00, 0x3f, 0xd6]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::BLR);
}

#[test]
fn test_neg() {
    // NEG X0, X1 -> SUB X0, XZR, X1: cb0103e0
    let insn = decode_bytes(&[0xe0, 0x03, 0x01, 0xcb]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::NEG);
}

#[test]
fn test_shifted_subs_prefers_cmp_over_negs_when_rd_is_zr() {
    // CMP XZR, X1 -> SUBS XZR, XZR, X1: eb0103ff. This encoding also
    // has Rn == XZR, but CMP is the preferred alias because Rd == XZR.
    let insn = decode_bytes(&[0xff, 0x03, 0x01, 0xeb]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::CMP);
    assert!(insn.sets_flags);
    assert_eq!(insn.operands.len(), 2);
    assert!(matches!(insn.operands.get(0), Some(Operand::Reg(reg)) if *reg == Register::zr(true)));
    assert!(matches!(insn.operands.get(1), Some(Operand::Reg(reg)) if *reg == Register::x(1)));
}

#[test]
fn test_add_sub_extended_reserved_fixed_bits_decode_unknown() {
    fn addsub_extended(bits23_22: u32) -> u32 {
        (1 << 31)
            | (0b01011 << 24)
            | ((bits23_22 & 0x3) << 22)
            | (1 << 21)
            | (2 << 16)
            | (3 << 13)
            | (1 << 5)
    }

    for bits23_22 in 1..=3 {
        let insn = Aarch64Decoder::decode(addsub_extended(bits23_22)).unwrap();
        assert_eq!(insn.mnemonic, Mnemonic::UNKNOWN);
    }
}

#[test]
fn test_extract_reserved_opc_decode_undefined() {
    fn extract_reserved(opc: u32) -> u32 {
        (opc << 29) | (0b100111 << 23) | (2 << 16) | (7 << 10) | (1 << 5)
    }

    for opc in 1..=3 {
        let insn = Aarch64Decoder::decode(extract_reserved(opc)).unwrap();
        assert_eq!(insn.mnemonic, Mnemonic::UNDEFINED);
    }
}

#[test]
fn test_cond_compare_reserved_s_bit_decode_undefined() {
    fn cond_compare_s_clear(op: u32, imm: bool) -> u32 {
        (op << 30) | (0b11010010 << 21) | (2 << 16) | ((imm as u32) << 11) | (1 << 5)
    }

    for op in 0..=1 {
        for imm in [false, true] {
            let insn = Aarch64Decoder::decode(cond_compare_s_clear(op, imm)).unwrap();
            assert_eq!(insn.mnemonic, Mnemonic::UNDEFINED);
        }
    }
}

#[test]
fn test_sve_pred_true_false_fixed_fields_decode_unknown() {
    fn ptrue(sz: u32, pat: u32, s: u32) -> u32 {
        (0x25 << 24) | (sz << 22) | ((0b011000 | s) << 16) | (0b111000 << 10) | ((pat & 0x1F) << 5)
    }

    for raw in [ptrue(0, 0, 0), ptrue(3, 31, 1)] {
        let insn = Aarch64Decoder::decode(raw).unwrap();
        assert_eq!(insn.mnemonic, Mnemonic::SVE_PTRUE);
    }

    let insn = Aarch64Decoder::decode(0x2518_E400).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::SVE_PFALSE);

    for raw in [
        0x25ee_e1fb,
        ptrue(0, 0, 0) | (1 << 4),
        (0x25 << 24) | (3 << 22) | (0b10111 << 17) | (0b111000 << 10),
        0x2518_E400 | (1 << 16),
        0x2518_E400 | (1 << 5),
        0x2518_E400 | (1 << 4),
    ] {
        let insn = Aarch64Decoder::decode(raw).unwrap();
        assert_eq!(insn.mnemonic, Mnemonic::UNKNOWN);
    }
}

#[test]
fn sve_unpredicated_add_sub_decode_vector_sources() {
    for (word, mnemonic) in [
        (0x0422_0020, Mnemonic::SVE_ADD),
        (0x0422_0420, Mnemonic::SVE_SUB),
    ] {
        for size in 0..4 {
            let instruction = Aarch64Decoder::decode(word | (size << 22)).unwrap();

            assert_eq!(instruction.mnemonic, mnemonic);
            for index in 0..3 {
                let operand = instruction.operands.get(index).unwrap();
                assert!(
                    matches!(operand, Operand::Reg(reg) if *reg == Register::sve_z(index as u8))
                );
            }
        }
    }
}

#[test]
fn test_sve_int_mla_mls_decode() {
    fn enc(size: u32, sub: bool, zm: u32, pg: u32, zn: u32, zda: u32) -> u32 {
        (0x04 << 24)
            | (size << 22)
            | ((zm & 0x1F) << 16)
            | ((0b010 | (sub as u32)) << 13)
            | ((pg & 0x7) << 10)
            | ((zn & 0x1F) << 5)
            | (zda & 0x1F)
    }

    let mla = Aarch64Decoder::decode(0x041c_50a5).unwrap();
    assert_eq!(mla.mnemonic, Mnemonic::SVE_MLA);

    let mls = Aarch64Decoder::decode(enc(3, true, 31, 7, 30, 29)).unwrap();
    assert_eq!(mls.mnemonic, Mnemonic::SVE_MLS);
}

#[test]
fn test_mvn() {
    // MVN X0, X1 -> ORN X0, XZR, X1: aa2103e0
    let insn = decode_bytes(&[0xe0, 0x03, 0x21, 0xaa]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::MVN);
}

#[test]
fn test_tst_shifted_reg() {
    // TST X0, X1 -> ANDS XZR, X0, X1: ea01001f
    let insn = decode_bytes(&[0x1f, 0x00, 0x01, 0xea]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::TST);
}

#[test]
fn test_32bit_operations() {
    // ADD W0, W1, W2: 0b020020
    let insn = decode_bytes(&[0x20, 0x00, 0x02, 0x0b]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::ADD);

    if let Some(Operand::Reg(reg)) = insn.operands.first() {
        assert!(!reg.is_64bit);
    }
}

#[test]
fn test_conditional_branch() {
    // B.EQ #0x10: 54000080
    let insn = decode_bytes(&[0x80, 0x00, 0x00, 0x54]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::BCC);
    assert_eq!(insn.cond, Some(Condition::EQ));
}

// =========================================================================
// ADR/ADRP - PC-relative addressing (ASL compliance tests)
// ASL Reference: arch_decode.asl PC-rel addressing
// Encoding: op (bit 31), immlo (bits 30:29), 10000 (bits 28:24),
//           immhi (bits 23:5), Rd (bits 4:0)
// =========================================================================

#[test]
fn test_adr_basic() {
    // ADR X0, #0x40 (bit 31 = 0 means ADR)
    // Encoding: 0 00 10000 0000000000000100 00000 = 0x10000800
    let insn = decode_bytes(&[0x00, 0x08, 0x00, 0x10]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::ADR);
    assert_eq!(insn.state, ExecutionState::Aarch64);
}

#[test]
fn test_adr_different_register() {
    // ADR X15, #0x40
    let insn = decode_bytes(&[0x0f, 0x08, 0x00, 0x10]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::ADR);
    // Check destination register is X15
    if let Some(Operand::Reg(reg)) = insn.operands.first() {
        assert_eq!(reg.num, 15);
        assert!(reg.is_64bit);
    } else {
        panic!("Expected register operand");
    }
}

#[test]
fn test_adr_negative_offset() {
    // ADR X0, #-4 (negative offset uses sign-extended immediate)
    // Encoding: op=0, immlo=11, 10000, immhi=1111111111111111111, rd=00000
    // op(31)=0, immlo(30:29)=11, 10000(28:24), immhi(23:5)=all 1s, rd(4:0)=0
    // = 0 11 10000 1111111111111111111 00000
    // = 0111_0000_1111_1111_1111_1111_1110_0000
    // = 0x70FFFFE0
    let insn = decode_bytes(&[0xe0, 0xff, 0xff, 0x70]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::ADR);
    // Check the label is negative
    if let Some(Operand::Label(offset)) = insn.operands.get(1) {
        assert!(*offset < 0, "Expected negative offset, got {}", offset);
    } else {
        panic!("Expected label operand");
    }
}

#[test]
fn test_adrp_basic() {
    // ADRP X0, #0x1000 (bit 31 = 1 means ADRP)
    // Encoding: 1 00 10000 0000000000000001 00000 = 0x90000020
    let insn = decode_bytes(&[0x20, 0x00, 0x00, 0x90]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::ADRP);
    assert_eq!(insn.state, ExecutionState::Aarch64);
}

#[test]
fn test_adrp_different_register() {
    // ADRP X30, #0x1000
    let insn = decode_bytes(&[0x3e, 0x00, 0x00, 0x90]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::ADRP);
    // Check destination register is X30
    if let Some(Operand::Reg(reg)) = insn.operands.first() {
        assert_eq!(reg.num, 30);
        assert!(reg.is_64bit);
    } else {
        panic!("Expected register operand");
    }
}

#[test]
fn test_adrp_page_aligned() {
    // ADRP produces 4KB page-aligned addresses (imm << 12)
    // ADRP X0, #0x2000 -> label should be 0x2000 (page 2)
    let insn = decode_bytes(&[0x40, 0x00, 0x00, 0x90]).unwrap();
    assert_eq!(insn.mnemonic, Mnemonic::ADRP);
    if let Some(Operand::Label(offset)) = insn.operands.get(1) {
        // The offset should be a multiple of 4096 (page size)
        assert_eq!(*offset % 4096, 0);
    }
}

#[test]
fn test_adr_vs_adrp_bit31_difference() {
    // Same encoding except bit 31 - should produce different mnemonics
    // Base encoding with immlo=0, immhi=1, rd=0

    // ADR: bit 31 = 0 -> 0x10000020
    let adr_insn = decode_bytes(&[0x20, 0x00, 0x00, 0x10]).unwrap();
    assert_eq!(adr_insn.mnemonic, Mnemonic::ADR);

    // ADRP: bit 31 = 1 -> 0x90000020
    let adrp_insn = decode_bytes(&[0x20, 0x00, 0x00, 0x90]).unwrap();
    assert_eq!(adrp_insn.mnemonic, Mnemonic::ADRP);
}
