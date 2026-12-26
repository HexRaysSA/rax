use super::*;

fn dec(w: u32) -> Insn {
    decode(w, Xlen::Rv64, &Isa::rv64gc())
}

#[test]
fn second_instruction_parcel_wraps_at_xlen() {
    for xlen in [Xlen::Rv32, Xlen::Rv64] {
        let pc = xlen.mask() - 1;
        let mut parcels = [(pc, 0x0093), (0, 0x0010)].into_iter();
        let insn = decode_with_parcel_fetch(pc, xlen, &Isa::rv64gc(), |addr| {
            let (expected_addr, parcel) = parcels.next().unwrap();
            assert_eq!(addr, expected_addr);
            Ok::<_, ()>(parcel)
        })
        .unwrap();
        assert_eq!(insn.raw, 0x0010_0093);
        assert_eq!(insn.op, Op::Addi);
        assert_eq!(parcels.next(), None);
    }
}

#[test]
fn decode_addi() {
    // addi a0, a1, 5  => imm=5, rs1=11, rd=10, funct3=0, opcode=0x13
    let w = (5u32 << 20) | (11 << 15) | (0 << 12) | (10 << 7) | 0x13;
    let i = dec(w);
    assert_eq!(i.op, Op::Addi);
    assert_eq!(i.rd, 10);
    assert_eq!(i.rs1, 11);
    assert_eq!(i.imm, 5);
}

#[test]
fn decode_add_sub() {
    let add = (1u32 << 20) | (2 << 15) | (0 << 12) | (3 << 7) | 0x33;
    assert_eq!(dec(add).op, Op::Add);
    let sub = (0b0100000u32 << 25) | (1 << 20) | (2 << 15) | (0 << 12) | (3 << 7) | 0x33;
    assert_eq!(dec(sub).op, Op::Sub);
}

#[test]
fn decode_branch_imm() {
    // beq x1, x2, +8 : imm=8
    // imm[12|10:5]=funct7, imm[4:1|11]=rd-ish. Build via fields.
    // For +8: bit3 set. b4_1 = 0b0100 (=4 -> *2=8). b11=0,b12=0,b10_5=0.
    let b4_1 = 0b0100u32; // bits [4:1] => value 8
    let w = (b4_1 << 8) | (2 << 20) | (1 << 15) | (0 << 12) | 0x63;
    let i = dec(w);
    assert_eq!(i.op, Op::Beq);
    assert_eq!(i.imm, 8);
}

#[test]
fn decode_m_mul() {
    let w = (0b0000001u32 << 25) | (2 << 20) | (1 << 15) | (0 << 12) | (3 << 7) | 0x33;
    assert_eq!(dec(w).op, Op::Mul);
}

#[test]
fn decode_slli_rv64() {
    // slli a0, a1, 40 (6-bit shamt)
    let w = (40u32 << 20) | (11 << 15) | (1 << 12) | (10 << 7) | 0x13;
    let i = dec(w);
    assert_eq!(i.op, Op::Slli);
    assert_eq!(i.imm, 40);
}

#[test]
fn decode_cbo_zero_requires_zicboz_and_full_funct12() {
    let cbo_zero = (0x004u32 << 20) | (10 << 15) | (2 << 12) | 0x0f;
    assert_eq!(dec(cbo_zero).op, Op::CboZero);

    let mut no_zicboz = Isa::rv64gc();
    no_zicboz.zicboz = false;
    assert!(decode(cbo_zero, Xlen::Rv64, &no_zicboz).is_illegal());

    let reserved_high_funct12 = cbo_zero | (1 << 31);
    assert_eq!((reserved_high_funct12 >> 20) & 0x1f, 4);
    assert!(decode(reserved_high_funct12, Xlen::Rv64, &Isa::rv64gc()).is_illegal());
    for reserved_funct7_bit in [1 << 25, 1 << 26] {
        assert!(decode(cbo_zero | reserved_funct7_bit, Xlen::Rv64, &Isa::rv64gc()).is_illegal());
    }
}

#[test]
fn decode_cbo_management_and_prefetch_hints() {
    let cbo = |rs2: u32| (rs2 << 20) | (10 << 15) | (2 << 12) | 0x0f;
    assert_eq!(dec(cbo(0)).op, Op::CboInval);
    assert_eq!(dec(cbo(1)).op, Op::CboClean);
    assert_eq!(dec(cbo(2)).op, Op::CboFlush);
    assert_eq!(dec(cbo(4)).op, Op::CboZero);
    for operation in [0, 1, 2, 4] {
        for reserved_funct7_bit in [1 << 25, 1 << 26] {
            assert!(dec(cbo(operation) | reserved_funct7_bit).is_illegal());
        }
    }

    let prefetch = |kind: u32, off: u32| (off << 25) | (kind << 20) | (10 << 15) | (6 << 12) | 0x13;
    let i = dec(prefetch(0, 0x7f));
    assert_eq!(i.op, Op::PrefetchI);
    assert_eq!(i.imm, -32);
    assert_eq!(dec(prefetch(1, 0)).op, Op::PrefetchR);
    assert_eq!(dec(prefetch(3, 0)).op, Op::PrefetchW);
}

#[test]
fn vector_memory_decode_is_independent_of_f_and_accepts_segment_fof() {
    let mut vector_only = Isa::rv_i();
    vector_only.v = true;

    let vle8 = (1 << 25) | (10 << 15) | (1 << 7) | 0x07;
    let vse8 = (1 << 25) | (10 << 15) | (1 << 7) | 0x27;
    let vlseg2e8ff = 0x2305_0007;
    assert_eq!(decode(vle8, Xlen::Rv64, &vector_only).op, Op::Vle);
    assert_eq!(decode(vse8, Xlen::Rv64, &vector_only).op, Op::Vse);
    assert_eq!(decode(vlseg2e8ff, Xlen::Rv64, &vector_only).op, Op::Vlseg);

    let flw = (10 << 15) | (2 << 12) | (1 << 7) | 0x07;
    assert!(decode(flw, Xlen::Rv64, &vector_only).is_illegal());
}

#[test]
fn vector_memory_encodings_with_mew_or_another_width_are_reserved() {
    const MEW: u32 = 1 << 28;
    // Unit-stride, strided, indexed and segment forms with base x10.
    for fields in [0u32, 2 << 29] {
        for mode in 0..4u32 {
            for width in [0u32, 5, 6, 7] {
                for major in [0x07u32, 0x27] {
                    let word = fields | mode << 26 | 1 << 25 | 10 << 15 | width << 12 | major;
                    assert!(!dec(word).is_illegal(), "{word:#010x}");
                    assert!(dec(word | MEW).is_illegal(), "{word:#010x}");
                }
            }
        }
    }
    // Mask transfers have the width field of EEW 8.
    let mask =
        |width: u32, major: u32| dec(1 << 25 | 0b01011 << 20 | 10 << 15 | width << 12 | major).op;
    assert_eq!(mask(0, 0x07), Op::Vlm);
    assert_eq!(mask(0, 0x27), Op::Vsm);
    for width in [5, 6, 7] {
        assert_eq!(mask(width, 0x07), Op::Illegal);
        assert_eq!(mask(width, 0x27), Op::Illegal);
    }
}

#[test]
fn decode_zawrs_zihintpause_zihintntl_and_zacas() {
    assert_eq!(dec(0x0100_000f).op, Op::Pause);
    assert_eq!(dec(0x00d0_0073).op, Op::WrsNto);
    assert_eq!(dec(0x01d0_0073).op, Op::WrsSto);
    assert_eq!(dec((2 << 20) | 0x33).op, Op::NtlP1);
    assert_eq!(dec((5 << 20) | 0x33).op, Op::NtlAll);

    let amocas = |funct3: u32, rd: u32, rs2: u32| {
        (0b00101 << 27) | (rs2 << 20) | (10 << 15) | (funct3 << 12) | (rd << 7) | 0x2f
    };
    assert_eq!(dec(amocas(0b010, 5, 6)).op, Op::AmocasW);
    assert_eq!(dec(amocas(0b011, 6, 8)).op, Op::AmocasD);
    assert_eq!(dec(amocas(0b100, 6, 8)).op, Op::AmocasQ);
    assert!(decode(amocas(0b100, 5, 8), Xlen::Rv64, &Isa::rv64gc()).is_illegal());
    assert!(decode(amocas(0b100, 6, 9), Xlen::Rv64, &Isa::rv64gc()).is_illegal());
}

#[test]
fn decode_rv32_zilsd_load_store_pairs() {
    let mut isa = Isa::rv64gc();
    isa.zilsd = true;

    let load_pair = (8u32 << 20) | (10 << 15) | (3 << 12) | (6 << 7) | 0x03;
    let i = decode(load_pair, Xlen::Rv32, &isa);
    assert_eq!(i.op, Op::LdPair);
    assert_eq!(i.rd, 6);
    assert_eq!(i.rs1, 10);
    assert_eq!(i.imm, 8);

    let odd_load_pair = load_pair | (1 << 7);
    assert!(decode(odd_load_pair, Xlen::Rv32, &isa).is_illegal());

    let store_pair = (6 << 20) | (10 << 15) | (3 << 12) | (8 << 7) | 0x23;
    let i = decode(store_pair, Xlen::Rv32, &isa);
    assert_eq!(i.op, Op::SdPair);
    assert_eq!(i.rs1, 10);
    assert_eq!(i.rs2, 6);
    assert_eq!(i.imm, 8);

    let mut disabled = isa;
    disabled.zilsd = false;
    assert!(decode(load_pair, Xlen::Rv32, &disabled).is_illegal());
    assert!(decode(store_pair, Xlen::Rv32, &disabled).is_illegal());
}

// ---- Xsoteria decode edge cases ----

fn enc(funct7: u32, f5: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    (funct7 << 25) | (f5 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

#[test]
fn decode_xida_sltw_is_opt_in_rv64_only() {
    let sltw = enc(0, 6, 5, 0b010, 7, 0x3b);
    assert!(decode(sltw, Xlen::Rv64, &Isa::rv64gc()).is_illegal());

    let mut isa = Isa::rv64gc();
    isa.xida_sltw = true;
    let i = decode(sltw, Xlen::Rv64, &isa);
    assert_eq!(i.op, Op::Sltw);
    assert_eq!(i.rd, 7);
    assert_eq!(i.rs1, 5);
    assert_eq!(i.rs2, 6);
    assert!(decode(sltw, Xlen::Rv32, &isa).is_illegal());
}

#[test]
fn decode_rv32_aes32_scalar_crypto_is_gated() {
    let aes32esi = enc(0x11, 7, 6, 0, 5, 0x33);
    let aes32esmi = enc(0x33, 7, 6, 0, 5, 0x33);
    let aes32dsi = enc(0x55, 7, 6, 0, 5, 0x33);
    let aes32dsmi = enc(0x77, 7, 6, 0, 5, 0x33);

    let mut isa = Isa::rv_i();
    isa.zkne = true;
    isa.zknd = true;

    let i = decode(aes32esi, Xlen::Rv32, &isa);
    assert_eq!(i.op, Op::Aes32esi);
    assert_eq!(i.imm, 0);
    assert_eq!(decode(aes32esmi, Xlen::Rv32, &isa).op, Op::Aes32esmi);
    assert_eq!(decode(aes32esmi, Xlen::Rv32, &isa).imm, 1);
    assert_eq!(decode(aes32dsi, Xlen::Rv32, &isa).op, Op::Aes32dsi);
    assert_eq!(decode(aes32dsi, Xlen::Rv32, &isa).imm, 2);
    assert_eq!(decode(aes32dsmi, Xlen::Rv32, &isa).op, Op::Aes32dsmi);
    assert_eq!(decode(aes32dsmi, Xlen::Rv32, &isa).imm, 3);

    assert!(decode(aes32esi, Xlen::Rv64, &isa).is_illegal());
    assert!(decode(aes32dsmi, Xlen::Rv64, &isa).is_illegal());

    let mut no_zkne = isa;
    no_zkne.zkne = false;
    assert!(decode(aes32esi, Xlen::Rv32, &no_zkne).is_illegal());
    assert!(decode(aes32esmi, Xlen::Rv32, &no_zkne).is_illegal());

    let mut no_zknd = isa;
    no_zknd.zknd = false;
    assert!(decode(aes32dsi, Xlen::Rv32, &no_zknd).is_illegal());
    assert!(decode(aes32dsmi, Xlen::Rv32, &no_zknd).is_illegal());

    assert!(decode(enc(0x19, 7, 6, 0, 5, 0x33), Xlen::Rv32, &isa).is_illegal());
    assert!(decode(enc(0x18, 0, 6, 1, 5, 0x13), Xlen::Rv32, &isa).is_illegal());
}

#[test]
fn decode_rv32_sha512_pair_crypto_is_gated() {
    let mut isa = Isa::rv_i();
    isa.zknh = true;

    for (f7, op) in [
        (0x28, Op::Sha512Sum0r),
        (0x29, Op::Sha512Sum1r),
        (0x2a, Op::Sha512Sig0l),
        (0x2b, Op::Sha512Sig1l),
        (0x2e, Op::Sha512Sig0h),
        (0x2f, Op::Sha512Sig1h),
    ] {
        let w = enc(f7, 7, 6, 0, 5, 0x33);
        assert_eq!(decode(w, Xlen::Rv32, &isa).op, op);
        assert!(decode(w, Xlen::Rv64, &isa).is_illegal());
    }

    let mut disabled = isa;
    disabled.zknh = false;
    assert!(decode(enc(0x28, 7, 6, 0, 5, 0x33), Xlen::Rv32, &disabled).is_illegal());

    let sha512sum0 = enc(0x08, 4, 6, 1, 5, 0x13);
    assert!(decode(sha512sum0, Xlen::Rv32, &isa).is_illegal());
    assert_eq!(decode(sha512sum0, Xlen::Rv64, &isa).op, Op::Sha512Sum0);
}

#[test]
fn decode_q_extension_is_opt_in_and_excludes_q_moves() {
    let flq = (16u32 << 20) | (10 << 15) | (4 << 12) | (10 << 7) | 0x07;
    let fsq = (10u32 << 20) | (10 << 15) | (4 << 12) | (16 << 7) | 0x27;
    let fadd_q = enc(0b0000011, 11, 10, 0, 12, 0x53);
    let fsqrt_q = enc(0b0101111, 0, 10, 0, 12, 0x53);
    let fcvt_q_d = enc(0b0100011, 1, 11, 0, 10, 0x53);
    let fcvt_w_q = enc(0b1100011, 0, 11, 0, 10, 0x53);
    let fclass_q = enc(0b1110011, 0, 11, 1, 10, 0x53);
    let fmadd_q = (13u32 << 27) | (0b11 << 25) | (12 << 20) | (11 << 15) | (10 << 7) | 0x43;

    assert!(decode(fadd_q, Xlen::Rv64, &Isa::rv64gc()).is_illegal());

    let mut isa = Isa::rv64gc();
    isa.q = true;
    assert_eq!(decode(flq, Xlen::Rv64, &isa).op, Op::Flq);
    assert_eq!(decode(fsq, Xlen::Rv64, &isa).op, Op::Fsq);
    assert_eq!(decode(fadd_q, Xlen::Rv64, &isa).op, Op::FaddQ);
    assert_eq!(decode(fsqrt_q, Xlen::Rv64, &isa).op, Op::FsqrtQ);
    assert_eq!(decode(fcvt_q_d, Xlen::Rv64, &isa).op, Op::FcvtQD);
    assert_eq!(decode(fcvt_w_q, Xlen::Rv64, &isa).op, Op::FcvtWQ);
    assert_eq!(decode(fclass_q, Xlen::Rv64, &isa).op, Op::FclassQ);
    assert_eq!(decode(fmadd_q, Xlen::Rv64, &isa).op, Op::FmaddQ);

    assert!(decode(enc(0b1110011, 0, 11, 0, 10, 0x53), Xlen::Rv64, &isa).is_illegal());
    assert!(decode(enc(0b1111011, 0, 11, 0, 10, 0x53), Xlen::Rv64, &isa).is_illegal());
}

#[test]
fn decode_zbkb_zip_unzip_rv32_only() {
    let zip = enc(0x04, 15, 10, 0b001, 5, 0x13);
    let unzip = enc(0x04, 15, 10, 0b101, 5, 0x13);
    assert_eq!(decode(zip, Xlen::Rv32, &Isa::rv64gc()).op, Op::Zip);
    assert_eq!(decode(unzip, Xlen::Rv32, &Isa::rv64gc()).op, Op::Unzip);
    assert!(decode(zip, Xlen::Rv64, &Isa::rv64gc()).is_illegal());

    let mut no_zbkb = Isa::rv64gc();
    no_zbkb.zbkb = false;
    assert!(decode(zip, Xlen::Rv32, &no_zbkb).is_illegal());
    assert!(decode(unzip, Xlen::Rv32, &no_zbkb).is_illegal());
}

#[test]
fn decode_privileged_fence_and_hypervisor_tables() {
    let sys = |funct7: u32, rs2: u32, rs1: u32| enc(funct7, rs2, rs1, 0, 0, 0x73);
    assert!(decode(sys(0x00, 0x02, 0), Xlen::Rv64, &Isa::rv64gc()).is_illegal());
    assert_eq!(
        decode(sys(0x08, 0x02, 0), Xlen::Rv64, &Isa::rv64gc()).op,
        Op::Sret
    );
    assert!(decode(0x1040_0073, Xlen::Rv64, &Isa::rv64gc()).is_illegal());
    assert!(decode(sys(0x08, 0x04, 10), Xlen::Rv64, &Isa::rv64gc()).is_illegal());
    assert_eq!(
        decode(sys(0x09, 11, 10), Xlen::Rv64, &Isa::rv64gc()).op,
        Op::SfenceVma
    );
    assert_eq!(
        decode(sys(0x0b, 11, 10), Xlen::Rv64, &Isa::rv64gc()).op,
        Op::SinvalVma
    );
    assert_eq!(
        decode(sys(0x0c, 0, 0), Xlen::Rv64, &Isa::rv64gc()).op,
        Op::SfenceWInval
    );
    assert_eq!(
        decode(sys(0x0c, 1, 0), Xlen::Rv64, &Isa::rv64gc()).op,
        Op::SfenceInvalIr
    );
    assert_eq!(
        decode(sys(0x11, 11, 10), Xlen::Rv64, &Isa::rv64gc()).op,
        Op::HfenceVvma
    );
    assert_eq!(
        decode(sys(0x31, 11, 10), Xlen::Rv64, &Isa::rv64gc()).op,
        Op::HfenceGvma
    );
    assert_eq!(
        decode(sys(0x13, 11, 10), Xlen::Rv64, &Isa::rv64gc()).op,
        Op::HinvalVvma
    );
    assert_eq!(
        decode(sys(0x33, 11, 10), Xlen::Rv64, &Isa::rv64gc()).op,
        Op::HinvalGvma
    );

    assert_eq!(
        decode(enc(0x30, 0, 10, 0b100, 5, 0x73), Xlen::Rv64, &Isa::rv64gc()).op,
        Op::HlvB
    );
    assert_eq!(
        decode(enc(0x32, 3, 10, 0b100, 5, 0x73), Xlen::Rv64, &Isa::rv64gc()).op,
        Op::HlvxHu
    );
    assert_eq!(
        decode(enc(0x34, 1, 10, 0b100, 5, 0x73), Xlen::Rv64, &Isa::rv64gc()).op,
        Op::HlvWu
    );
    assert_eq!(
        decode(enc(0x35, 7, 10, 0b100, 0, 0x73), Xlen::Rv64, &Isa::rv64gc()).op,
        Op::HsvW
    );
    assert!(decode(enc(0x35, 7, 10, 0b100, 1, 0x73), Xlen::Rv64, &Isa::rv64gc()).is_illegal());

    let mut no_svinval = Isa::rv64gc();
    no_svinval.svinval = false;
    assert!(decode(sys(0x0b, 11, 10), Xlen::Rv64, &no_svinval).is_illegal());
    assert!(decode(sys(0x0c, 0, 0), Xlen::Rv64, &no_svinval).is_illegal());

    let mut no_h = Isa::rv64gc();
    no_h.h = false;
    assert!(decode(sys(0x11, 11, 10), Xlen::Rv64, &no_h).is_illegal());
    assert!(decode(enc(0x30, 0, 10, 0b100, 5, 0x73), Xlen::Rv64, &no_h).is_illegal());
    assert!(decode(enc(0x34, 1, 10, 0b100, 5, 0x73), Xlen::Rv32, &Isa::rv64gc()).is_illegal());
}

#[test]
fn xsoteria_rejects_bad_funct() {
    let isa = Isa::ti50();
    // CUSTOM-0 funct3=0 requires funct7==0; funct7=0x20 is illegal.
    assert!(decode(enc(0x20, 0, 1, 0b000, 2, 0x0b), Xlen::Rv32, &isa).is_illegal());
    // CUSTOM-0 funct3=0b111 is undefined.
    assert!(decode(enc(0x00, 0, 1, 0b111, 2, 0x0b), Xlen::Rv32, &isa).is_illegal());
    // CUSTOM-1 funct3=0b010 is undefined (no register grev variant there).
    assert!(decode(enc(0x00, 3, 1, 0b010, 2, 0x2b), Xlen::Rv32, &isa).is_illegal());
}

#[test]
fn xsoteria_unary_requires_zero_rs2_field() {
    let isa = Isa::ti50();
    // pcnt/clz/fls are unary: a non-zero rs2 field [24:20] must be rejected.
    assert!(decode(enc(0x00, 0, 1, 0b011, 2, 0x0b), Xlen::Rv32, &isa).op == Op::Pcnt);
    assert!(decode(enc(0x00, 5, 1, 0b011, 2, 0x0b), Xlen::Rv32, &isa).is_illegal());
    assert!(decode(enc(0x00, 0, 1, 0b010, 2, 0x0b), Xlen::Rv32, &isa).op == Op::Fls);
    assert!(decode(enc(0x20, 7, 1, 0b010, 2, 0x0b), Xlen::Rv32, &isa).is_illegal());
}

#[test]
fn xsoteria_immediate_field_decodes_to_imm() {
    // grevi rd=x3, rs1=x1, imm5=24 -> rev8 control.
    let insn = decode(enc(0x00, 24, 1, 0b000, 3, 0x0b), Xlen::Rv32, &Isa::ti50());
    assert_eq!(insn.op, Op::Grevi);
    assert_eq!(insn.rd, 3);
    assert_eq!(insn.rs1, 1);
    assert_eq!(insn.imm, 24);
}

#[test]
fn xthead_decode_scalar_and_memory_tables() {
    let isa = Isa {
        xthead: true,
        ..Isa::rv64gc()
    };

    assert_eq!(
        decode(enc(0, 0b11000, 0, 0b000, 0, 0x0b), Xlen::Rv64, &isa).op,
        Op::ThSync
    );
    let dcache_cpa = decode(enc(1, 0b01001, 10, 0b000, 0, 0x0b), Xlen::Rv64, &isa);
    assert_eq!(dcache_cpa.op, Op::ThDcacheCpa);
    assert_eq!(dcache_cpa.rs1, 10);

    let addsl = decode(enc(2, 6, 5, 0b001, 7, 0x0b), Xlen::Rv64, &isa);
    assert_eq!(addsl.op, Op::ThAddsl);
    assert_eq!(addsl.imm, 2);

    let srri = decode(enc(0x09, 3, 10, 0b001, 5, 0x0b), Xlen::Rv64, &isa);
    assert_eq!(srri.op, Op::ThSrri);
    assert_eq!(srri.imm, 35);

    let ext = decode(enc(12 << 1, 4, 10, 0b010, 5, 0x0b), Xlen::Rv64, &isa);
    assert_eq!(ext.op, Op::ThExt);
    assert_eq!(ext.rs2, 12);
    assert_eq!(ext.imm, 4);
    assert!(decode(enc(4 << 1, 12, 10, 0b010, 5, 0x0b), Xlen::Rv64, &isa).is_illegal());

    let lbia = decode(enc(0x0d, 0b11110, 11, 0b100, 10, 0x0b), Xlen::Rv64, &isa);
    assert_eq!(lbia.op, Op::ThLbia);
    assert_eq!(lbia.rs2, 0b11110);
    assert_eq!(lbia.imm, 1);
    assert!(decode(enc(0x0c, 1, 10, 0b100, 10, 0x0b), Xlen::Rv64, &isa).is_illegal());

    let lrw = decode(enc(0x22, 12, 11, 0b100, 10, 0x0b), Xlen::Rv64, &isa);
    assert_eq!(lrw.op, Op::ThLrw);
    assert_eq!(lrw.imm, 2);

    let lwd = decode(enc(0x72, 12, 11, 0b100, 10, 0x0b), Xlen::Rv64, &isa);
    assert_eq!(lwd.op, Op::ThLwd);
    assert_eq!(lwd.imm, 16);

    let flrw = decode(enc(0x22, 12, 11, 0b110, 10, 0x0b), Xlen::Rv64, &isa);
    assert_eq!(flrw.op, Op::ThFlrw);
    assert_eq!(flrw.imm, 2);

    assert!(
        decode(
            enc(0, 0b11000, 0, 0b000, 0, 0x0b),
            Xlen::Rv64,
            &Isa::rv64gc()
        )
        .is_illegal()
    );
}

#[test]
fn xthead_decode_vdot_tables_after_fmem() {
    let isa = Isa {
        xthead: true,
        ..Isa::rv64gc()
    };

    let vmaqa_vv = decode(enc((0x20 << 1) | 1, 3, 2, 0b110, 1, 0x0b), Xlen::Rv64, &isa);
    assert_eq!(vmaqa_vv.op, Op::ThVmaqa);
    assert_eq!(vmaqa_vv.rd, 1);
    assert_eq!(vmaqa_vv.rs1, 2);
    assert_eq!(vmaqa_vv.rs2, 3);

    let vmaqau_vx = decode(enc((0x23 << 1) | 1, 4, 5, 0b110, 6, 0x0b), Xlen::Rv64, &isa);
    assert_eq!(vmaqau_vx.op, Op::ThVmaqau);
    assert_eq!(vmaqau_vx.rs1, 5);
    assert_eq!(vmaqau_vx.rs2, 4);

    let vmaqaus_vx = decode(enc((0x27 << 1) | 1, 4, 5, 0b110, 6, 0x0b), Xlen::Rv64, &isa);
    assert_eq!(vmaqaus_vx.op, Op::ThVmaqaus);

    // IDA has no vector-vector encoding for th.vmaqaus.
    assert!(decode(enc((0x26 << 1) | 1, 4, 5, 0b110, 6, 0x0b), Xlen::Rv64, &isa).is_illegal());

    assert_eq!(
        decode(enc((0x20 << 1) | 1, 3, 2, 0b111, 1, 0x0b), Xlen::Rv64, &isa).op,
        Op::ThVpmaqa
    );
    assert_eq!(
        decode(enc((0x28 << 1) | 1, 3, 2, 0b111, 1, 0x0b), Xlen::Rv64, &isa).op,
        Op::ThVpnclip
    );
    assert_eq!(
        decode(enc((0x2d << 1) | 1, 3, 2, 0b111, 1, 0x0b), Xlen::Rv64, &isa).op,
        Op::ThVpwadd
    );

    assert!(
        decode(
            enc((0x20 << 1) | 1, 3, 2, 0b110, 1, 0x0b),
            Xlen::Rv64,
            &Isa::rv64gc()
        )
        .is_illegal()
    );
}

#[test]
fn xthead_custom0_priority_matches_ida() {
    let both = Isa {
        xthead: true,
        xhazard3: true,
        ..Isa::rv_i()
    };
    assert_eq!(
        decode(enc(0, 0b11000, 0, 0b000, 0, 0x0b), Xlen::Rv32, &both).op,
        Op::ThSync
    );
    assert_eq!(
        decode(enc(0b0000110, 2, 1, 0b000, 3, 0x0b), Xlen::Rv32, &both).op,
        Op::H3Bextm
    );
}

#[test]
fn hazard3_decode_power_hints_and_custom0() {
    let isa = Isa {
        xhazard3: true,
        ..Isa::rv_i()
    };

    assert_eq!(
        decode(enc(0, 0, 0, 0b010, 0, 0x33), Xlen::Rv32, &isa).op,
        Op::H3Block
    );
    assert_eq!(
        decode(enc(0, 1, 0, 0b010, 0, 0x33), Xlen::Rv32, &isa).op,
        Op::H3Unblock
    );
    assert_eq!(
        decode(enc(0, 0, 0, 0b010, 0, 0x33), Xlen::Rv32, &Isa::rv_i()).op,
        Op::Slt
    );

    let bextm = enc(0b0000110, 5, 1, 0b000, 3, 0x0b);
    let insn = decode(bextm, Xlen::Rv32, &isa);
    assert_eq!(insn.op, Op::H3Bextm);
    assert_eq!(insn.rd, 3);
    assert_eq!(insn.rs1, 1);
    assert_eq!(insn.rs2, 5);
    assert_eq!(insn.imm, 4);

    let bextmi = enc(0, (0b101 << 6) | 17, 1, 0b100, 3, 0x0b);
    let insn = decode(bextmi, Xlen::Rv32, &isa);
    assert_eq!(insn.op, Op::H3Bextmi);
    assert_eq!(insn.rs2, 17);
    assert_eq!(insn.imm, 6);

    assert!(decode(bextm, Xlen::Rv32, &Isa::rv_i()).is_illegal());
}

#[test]
fn hazard3_rejects_reserved_custom0_fields() {
    let isa = Isa {
        xhazard3: true,
        ..Isa::rv_i()
    };
    // h3.bextm requires funct7[6:4] == 0 and funct7[0] == 0.
    assert!(decode(enc(0b0010000, 5, 1, 0b000, 3, 0x0b), Xlen::Rv32, &isa).is_illegal());
    assert!(decode(enc(0b0000001, 5, 1, 0b000, 3, 0x0b), Xlen::Rv32, &isa).is_illegal());

    // h3.bextmi requires imm[11:9] == 0 and imm[5] == 0.
    assert!(decode(enc(0, 1 << 9, 1, 0b100, 3, 0x0b), Xlen::Rv32, &isa).is_illegal());
    assert!(decode(enc(0, 1 << 5, 1, 0b100, 3, 0x0b), Xlen::Rv32, &isa).is_illegal());
}

#[test]
fn andes_decode_gp_relative_and_custom2() {
    let isa = Isa {
        xandes: true,
        ..Isa::rv64gc()
    };

    let lbgp = (3 << 21) | (1 << 14) | (5 << 7) | 0x0b;
    let insn = decode(lbgp, Xlen::Rv64, &isa);
    assert_eq!(insn.op, Op::NdsLbgp);
    assert_eq!(insn.rd, 5);
    assert_eq!(insn.rs1, 3);
    assert_eq!(insn.imm, 7);

    let sbgp = (6 << 20) | (0b11 << 12) | 0x0b;
    let insn = decode(sbgp, Xlen::Rv64, &isa);
    assert_eq!(insn.op, Op::NdsSbgp);
    assert_eq!(insn.rs1, 3);
    assert_eq!(insn.rs2, 6);

    assert_eq!(
        decode((0b011 << 12) | (5 << 7) | 0x2b, Xlen::Rv64, &isa).op,
        Op::NdsLdgp
    );
    assert_eq!(
        decode((0b110 << 12) | (5 << 7) | 0x2b, Xlen::Rv64, &isa).op,
        Op::NdsLwugp
    );
    assert!(decode((0b110 << 12) | (5 << 7) | 0x2b, Xlen::Rv32, &isa).is_illegal());

    let bfoz = (12 << 26) | (4 << 20) | (10 << 15) | (0b010 << 12) | (5 << 7) | 0x5b;
    let insn = decode(bfoz, Xlen::Rv64, &isa);
    assert_eq!(insn.op, Op::NdsBfoz);
    assert_eq!(insn.rs1, 10);
    assert_eq!(insn.rs2, 12);
    assert_eq!(insn.imm, 4);

    let lea_w = (0x06 << 25) | (5 << 20) | (4 << 15) | (3 << 7) | 0x5b;
    assert_eq!(decode(lea_w, Xlen::Rv64, &isa).op, Op::NdsLeaW);

    let beqc = (1 << 30) | (5 << 20) | (10 << 15) | (0b101 << 12) | (1 << 7) | 0x5b;
    let insn = decode(beqc, Xlen::Rv64, &isa);
    assert_eq!(insn.op, Op::NdsBeqc);
    assert_eq!(insn.rs2, 0b1100101);
}

#[test]
fn andes_takes_custom0_priority_over_hazard3_like_ida() {
    let isa = Isa {
        xandes: true,
        xhazard3: true,
        ..Isa::rv_i()
    };
    assert_eq!(
        decode(enc(0, 0, 0, 0b000, 2, 0x0b), Xlen::Rv32, &isa).op,
        Op::NdsLbgp
    );
}
