//! Advanced SIMD, floating-point and SVE vector instructions.

use super::*;

fn create_fp16_cpu_with_insn(insn: u32) -> AArch64Cpu {
    let mut cpu = AArch64Cpu::new(
        AArch64Config::v8_2(),
        Box::new(FlatMemory::new(0, 0x1000_0000)),
    );
    cpu.write_memory(0, &insn.to_le_bytes()).unwrap();
    cpu
}

#[test]
fn sve_ld1rq_effective_address_wraps_no_panic() {
    // LD1RQ Z0.B, P0/Z, [X5, #0]. With the base register at u64::MAX, the
    // per-lane effective address addr0 + e overflows u64. Effective-address
    // arithmetic must wrap (and fault through translation), not panic in
    // checked builds. Lane 0 is inactive so a later lane drives the wrap.
    let mut cpu = create_cpu_with_insn(0xA400_20A0);
    cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
    cpu.set_x(5, u64::MAX); // base = u64::MAX
    cpu.set_sve_pred(0, 0b10); // lane 0 inactive, lane 1 active
    // Must not panic; the wrapped lane addresses resolve normally here.
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
}
#[test]
fn sve_ld1r_address_addition_wraps_no_panic() {
    // #18: LD1R computes `base + imm6*mbytes` BEFORE the predicate-active
    // check; with base near u64::MAX this overflowed and panicked in
    // checked builds. The add must wrap. imm6=1 forces the overflow even
    // with no active lanes (so no memory is touched).
    let mut cpu = create_test_cpu();
    cpu.set_x(5, u64::MAX); // Rn = X5 = base
    cpu.set_sve_pred(0, 0); // no active lanes
    // LD1RB {Z0.B}, P0/Z, [X5, #1]: 1000010 00 1 imm6=1 1 00 Pg=0 Rn=5 Zt=0.
    let insn = (0b1000010u32 << 25) | (1 << 22) | (1 << 16) | (1 << 15) | (5 << 5);
    assert_eq!(cpu.exec_sve_ldst(insn).unwrap(), CpuExit::Continue);
}
#[test]
fn sve_ld1_st1_immediate_offset_scales_by_memory_footprint() {
    // Contiguous SVE scalar+immediate LD1/ST1 scale the immediate by the
    // memory footprint of the vector access. For LD1B/ST1B Zt.H at VL=128
    // that is 8 bytes, not the full 16-byte Z register width.
    let mut cpu = create_test_cpu();
    let base = 0x200u64;
    cpu.set_x(3, base); // Rn = X3
    cpu.write_memory(base + 8, &[0xAA]).unwrap();
    cpu.write_memory(base + 16, &[0xBB]).unwrap();
    cpu.set_sve_pred(0, 0xFFFF); // all lanes active
    // LD1B Zt.H: 1010010 dtype=0001 0 imm4=1 101 Pg=0 Rn=3 Zt=0.
    let ld1b_h = (0b1010010u32 << 25) | (0b0001 << 21) | (1 << 16) | (0b101 << 13) | (3 << 5);
    assert_eq!(cpu.exec_sve_ldst(ld1b_h).unwrap(), CpuExit::Continue);
    // Lane 0 (halfword) = zero-extended byte at base+8 = 0xAA.
    let (lo, _hi) = cpu.get_simd_reg(0).unwrap();
    assert_eq!(
        lo & 0xFFFF,
        0x00AA,
        "LD1 imm offset must scale by memory footprint (got {lo:#x})"
    );

    cpu.write_memory(base + 8, &[0x11]).unwrap();
    cpu.write_memory(base + 16, &[0x22]).unwrap();
    cpu.set_simd_reg(0, 0x00dd_00cc_00bb_00aa, 0x0044_0033_0022_0011)
        .unwrap();
    cpu.set_sve_pred(0, 1); // only lane 0 active
    // ST1B Zt.H: 1110010 msz=00 size=01 imm4=1 111 Pg=0 Rn=3 Zt=0.
    let st1b_h = (0b1110010u32 << 25) | (0b01 << 21) | (1 << 16) | (0b111 << 13) | (3 << 5);
    assert_eq!(cpu.exec_sve_ldst(st1b_h).unwrap(), CpuExit::Continue);
    assert_eq!(cpu.mem_read_u8(base + 8).unwrap(), 0xAA);
    assert_eq!(
        cpu.mem_read_u8(base + 16).unwrap(),
        0x22,
        "ST1 imm offset must not use the full Z-register byte width"
    );
}
#[test]
fn sve_zip_uzp_trn_rejects_reserved_opc() {
    // #167: the SVE unpredicated permute (00000101 size 1 Zm 011 opc Zn Zd)
    // defines only opc 000..101 — ZIP1/ZIP2 (000/001), UZP1/UZP2 (010/011),
    // TRN1/TRN2 (100/101). opc 0b110/0b111 are reserved and must trap
    // UNDEFINED, not silently zero-write Zd and report success.
    let setup = |insn: u32| {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
        cpu
    };
    // Reserved opc 0b110 (0x05227820) and 0b111 (0x05227C20) (size=00, Zm=2,
    // Zn=1, Zd=0) must be UNDEFINED.
    for insn in [0x0522_7820u32, 0x0522_7C20u32] {
        assert_eq!(
            setup(insn).step().unwrap(),
            CpuExit::Undefined(insn),
            "reserved SVE permute opc must be UNDEFINED: {insn:#010x}",
        );
    }
    // Sanity: a valid opc (ZIP1, opc 000) still executes.
    assert_eq!(setup(0x0522_6020).step().unwrap(), CpuExit::Continue);
}
#[test]
fn sve_integer_immediate_arithmetic_updates_destructive_vector() {
    let initial = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100u128;
    let cases = [
        // ADD Z0.B, Z0.B, #1
        (0x2520_c020, 0x100f_0e0d_0c0b_0a09_0807_0605_0403_0201u128),
        // SUB Z0.B, Z0.B, #1
        (0x2521_c020, 0x0e0d_0c0b_0a09_0807_0605_0403_0201_00ffu128),
        // SUBR Z0.B, Z0.B, #1
        (0x2523_c020, 0xf2f3_f4f5_f6f7_f8f9_fafb_fcfd_feff_0001u128),
        // ADD Z0.H, Z0.H, #1, LSL #8
        (0x2560_e020, 0x100e_0e0c_0c0a_0a08_0806_0604_0402_0200u128),
    ];

    for (insn, expected) in cases {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 16; // ZEN
        cpu.set_simd(0, initial);

        assert_eq!(cpu.step().unwrap(), CpuExit::Continue, "{insn:#010x}");
        assert_eq!(cpu.get_simd(0), expected, "{insn:#010x}");
    }
}
#[test]
fn sve_logical_immediate_updates_destructive_vector() {
    let initial = 0xffff_ffff_ffff_ffff_0000_0000_0000_0000u128;
    let cases = [
        // ORR Z0.S, Z0.S, #0x1
        (0x0500_0000, 0xffff_ffff_ffff_ffff_0000_0001_0000_0001u128),
        // EOR Z0.S, Z0.S, #0x1
        (0x0540_0000, 0xffff_fffe_ffff_fffe_0000_0001_0000_0001u128),
        // AND Z0.S, Z0.S, #0x1
        (0x0580_0000, 0x0000_0001_0000_0001_0000_0000_0000_0000u128),
    ];

    for (insn, expected) in cases {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 16; // ZEN
        cpu.set_simd(0, initial);

        assert_eq!(cpu.step().unwrap(), CpuExit::Continue, "{insn:#010x}");
        assert_eq!(cpu.get_simd(0), expected, "{insn:#010x}");
    }
}
#[test]
fn sve_fp_compare_zero_ordered_qnan_sets_ioc() {
    // FCMGT P0.H, P0/Z, Z0.H, #0.0
    let mut cpu = create_cpu_with_insn(0x6550_2010);
    cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
    cpu.set_simd(0, 0x7e00); // fp16 qNaN in lane 0
    cpu.set_sve_pred(0, 0xffff);

    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.sve_pred(0), 0);
    assert_eq!(cpu.fpsr & FPSR_IOC, FPSR_IOC);
}
#[test]
fn sve_fp_abs_compare_ordered_qnan_sets_ioc() {
    // FACGE P0.S, P0/Z, Z0.S, Z0.S
    let mut cpu = create_cpu_with_insn(0x6580_c010);
    cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
    cpu.set_simd(0, 0x7fc0_0000); // fp32 qNaN in lane 0
    cpu.set_sve_pred(0, 0xffff);

    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.sve_pred(0), 0x1110);
    assert_eq!(cpu.fpsr & FPSR_IOC, FPSR_IOC);
}
#[test]
fn sve_int_to_fp16_overflow_sets_ofc_ixc() {
    // UCVTF Z0.H, P0/M, Z0.S
    let mut cpu = create_cpu_with_insn(0x6555_a000);
    cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
    cpu.set_simd(0, u128::from(u32::MAX));
    cpu.set_sve_pred(0, 0xffff);

    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.get_simd(0) & 0xffff, 0x7c00);
    assert_eq!(cpu.fpsr & (FPSR_OFC | FPSR_IXC), FPSR_OFC | FPSR_IXC);
}
#[test]
fn sve_fp_unpredicated_vector_add_executes() {
    // FADD Z0.S, Z0.S, Z0.S
    let mut cpu = create_cpu_with_insn(0x6580_0000);
    cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
    let one = 1.0f32.to_bits() as u128;
    cpu.set_simd(0, one | (one << 32) | (one << 64) | (one << 96));

    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    let two = 2.0f32.to_bits() as u128;
    assert_eq!(
        cpu.get_simd(0),
        two | (two << 32) | (two << 64) | (two << 96)
    );
    assert_eq!(cpu.fpsr, 0);
}
#[test]
fn sve_fp_estimate_updates_status() {
    // FRECPE Z0.S, Z0.S: reciprocal estimate of zero raises DZC.
    let mut cpu = create_cpu_with_insn(0x658e_3000);
    cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
    cpu.set_simd(0, 0);

    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & FPSR_DZC, FPSR_DZC);

    // FRSQRTE Z0.S, Z0.S: reciprocal-square-root estimate of -1 raises IOC.
    let mut cpu = create_cpu_with_insn(0x658f_3000);
    cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
    cpu.set_simd(0, (-1.0f32).to_bits() as u128);

    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & FPSR_IOC, FPSR_IOC);
}
#[test]
fn sve_fcvt_d2h_preserves_nan_payload() {
    // FCVT Z0.H, P0/M, Z0.D
    let mut cpu = create_cpu_with_insn(0x65c8_a000);
    cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
    cpu.set_simd(0, 0xffff_ffff_ffff_ffff);
    cpu.set_sve_pred(0, 0xffff);

    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.get_simd(0) & 0xffff, 0xffff);
    assert_eq!(cpu.fpsr, 0);
}
#[test]
fn simd_copy_ins_rejects_q0() {
    // INS (element/general) is 128-bit-only (Q=1). The Q=0 encodings are
    // unallocated and must trap; the valid Q=1 forms still execute.
    let setup = |insn: u32| {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
        cpu
    };
    // INS element Q=0 (0x2e0c0420) and INS general Q=0 (0x0e0c1c40) -> trap.
    assert!(matches!(
        setup(0x2e0c_0420).step(),
        Err(ArmError::UndefinedInstruction(0x2e0c_0420))
    ));
    assert!(matches!(
        setup(0x0e0c_1c40).step(),
        Err(ArmError::UndefinedInstruction(0x0e0c_1c40))
    ));
    // Valid Q=1 forms still execute.
    assert_eq!(setup(0x6e0c_0420).step().unwrap(), CpuExit::Continue);
    assert_eq!(setup(0x4e0c_1c40).step().unwrap(), CpuExit::Continue);
}
#[test]
fn simd_indexed_sdot_rejects_scalar_form() {
    // SDOT/UDOT by element are vector-only. The scalar indexed-element form
    // (bits[28:24]==11111, e.g. 0x5f82e020) is unallocated;
    // the vector form (0x4f82e020) still executes.
    let mut bad = create_cpu_with_insn(0x5f82_e020);
    bad.config.features.insert(ArmFeatures::DOTPROD);
    bad.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    assert_eq!(bad.step(), Err(ArmError::UndefinedInstruction(0x5f82_e020)));

    let mut good = create_cpu_with_insn(0x4f82_e020);
    good.config.features.insert(ArmFeatures::DOTPROD);
    good.sysregs.el1.cpacr |= 0b11 << 20;
    assert_eq!(good.step().unwrap(), CpuExit::Continue);
}
#[test]
fn simd_scalar_cmp_zero_rejects_non_doubleword_size() {
    // Scalar integer compare-with-zero has only the D-sized form. The
    // generated boundary corpus includes B/H/S encodings, which hardware
    // reports as unallocated.
    for insn in [
        0x5e20_8800, // CMGT size=0
        0x5e60_8800, // CMGT size=1
        0x5ea0_8800, // CMGT size=2
        0x7e20_8800, // CMGE size=0
        0x5e20_9800, // CMEQ size=0
        0x5e20_a800, // CMLT size=0
    ] {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
        let exit = cpu.step();
        assert!(
            matches!(exit, Ok(CpuExit::Undefined(got)) if got == insn)
                || matches!(exit, Err(ArmError::UndefinedInstruction(got)) if got == insn),
            "expected {insn:#010x} to be undefined, got {exit:?}"
        );
    }

    for insn in [
        0x5ee0_8800, // CMGT D0, D0, #0
        0x7ee0_8800, // CMGE D0, D0, #0
        0x5ee0_9800, // CMEQ D0, D0, #0
        0x5ee0_a800, // CMLT D0, D0, #0
    ] {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    }
}
#[test]
fn simd_scalar_shift_imm_rejects_non_doubleword_size() {
    // Scalar same-size shift-immediate encodings are D-sized only. Vector
    // B/H/S forms exist, but the scalar B/H/S encodings are unallocated.
    for insn in [
        0x5f08_0400, // SSHR size=B
        0x5f18_0400, // SSHR size=H
        0x5f20_0400, // SSHR size=S
        0x7f08_4400, // SRI size=B
        0x7f08_5400, // SLI size=B
    ] {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
        let exit = cpu.step();
        assert!(
            matches!(exit, Ok(CpuExit::Undefined(got)) if got == insn)
                || matches!(exit, Err(ArmError::UndefinedInstruction(got)) if got == insn),
            "expected {insn:#010x} to be undefined, got {exit:?}"
        );
    }

    for insn in [
        0x5f7f_0400, // SSHR D0, D0, #1
        0x7f7f_0400, // USHR D0, D0, #1
        0x7f7f_4400, // SRI D0, D0, #1
        0x7f41_5400, // SLI D0, D0, #1
        0x5f08_7420, // SQSHL B0, B1, #0
        0x7f08_6420, // SQSHLU B0, B1, #0
        0x7f08_7420, // UQSHL B0, B1, #0
    ] {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    }
}
#[test]
fn simd_scalar_abs_neg_rejects_non_doubleword_size() {
    for insn in [
        0x5e20_b800, // ABS size=B
        0x5e60_b800, // ABS size=H
        0x5ea0_b800, // ABS size=S
        0x7e20_b800, // NEG size=B
    ] {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
        let exit = cpu.step();
        assert!(
            matches!(exit, Ok(CpuExit::Undefined(got)) if got == insn)
                || matches!(exit, Err(ArmError::UndefinedInstruction(got)) if got == insn),
            "expected {insn:#010x} to be undefined, got {exit:?}"
        );
    }

    for insn in [
        0x5ee0_b800, // ABS D0, D0
        0x7ee0_b800, // NEG D0, D0
    ] {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    }
}
#[test]
fn simd_scalar_fp16_pairwise_maxmin_rejects_reserved_size_bit() {
    // FP16 scalar pairwise max/min use size bit[1] for min/max selection.
    // The low size bit is reserved for max/min, though FADDP accepts it.
    for insn in [
        0x5e70_c800, // FMAXNMP with reserved low size bit
        0x5e70_f800, // FMAXP with reserved low size bit
        0x5ef0_c800, // FMINNMP with reserved low size bit
        0x5ef0_f800, // FMINP with reserved low size bit
    ] {
        let mut cpu = create_fp16_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
        let exit = cpu.step();
        assert!(
            matches!(exit, Ok(CpuExit::Undefined(got)) if got == insn)
                || matches!(exit, Err(ArmError::UndefinedInstruction(got)) if got == insn),
            "expected {insn:#010x} to be undefined, got {exit:?}"
        );
    }

    for insn in [
        0x5e30_c800, // FMAXNMP H0, V0.2H
        0x5eb0_c800, // FMINNMP H0, V0.2H
        0x5e30_f800, // FMAXP H0, V0.2H
        0x5eb0_f800, // FMINP H0, V0.2H
    ] {
        let mut cpu = create_fp16_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    }

    let mut cpu = create_fp16_cpu_with_insn(0x5e30_f821); // FMAXP H1, V1.2H
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    cpu.v[1] = 0x3c00_7d01; // +1.0 and an FP16 signaling NaN
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & FPSR_IOC, FPSR_IOC);
}
#[test]
fn simd_scalar_fp16_pairwise_add_rejects_reserved_size_bit() {
    for insn in [
        0x5e70_d800, // FADDP with reserved low size bit
        0x5e70_d81f,
        0x5e70_dbe0,
    ] {
        let mut cpu = create_fp16_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
        let exit = cpu.step();
        assert!(
            matches!(exit, Ok(CpuExit::Undefined(got)) if got == insn)
                || matches!(exit, Err(ArmError::UndefinedInstruction(got)) if got == insn),
            "expected {insn:#010x} to be undefined, got {exit:?}"
        );
    }

    let mut cpu = create_fp16_cpu_with_insn(0x5e30_d800); // FADDP H0, V0.2H
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    cpu.v[0] = 0x3c00_7d01; // +1.0 and an FP16 signaling NaN
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & FPSR_IOC, FPSR_IOC);
}
#[test]
fn simd_float_narrow_sets_fpsr_status() {
    for insn in [
        0x2e21_6800, // FCVTXN with reserved f32->f16 size
        0x6e21_6800, // FCVTXN2 with reserved f32->f16 size
    ] {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
        let exit = cpu.step();
        assert!(
            matches!(exit, Ok(CpuExit::Undefined(got)) if got == insn)
                || matches!(exit, Err(ArmError::UndefinedInstruction(got)) if got == insn),
            "expected {insn:#010x} to be undefined, got {exit:?}"
        );
    }

    let mut cpu = create_cpu_with_insn(0x0e21_6820); // FCVTN V0.4H, V1.4S
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    cpu.v[1] = 0x3f80_0000_0080_0000; // +1.0 and tiny f32 -> f16 zero
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & (FPSR_UFC | FPSR_IXC), FPSR_UFC | FPSR_IXC);

    let mut cpu = create_cpu_with_insn(0x0e21_6820); // FCVTN V0.4H, V1.4S
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    cpu.v[1] = 0x7f80_0001; // f32 signaling NaN
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & FPSR_IOC, FPSR_IOC);

    let mut cpu = create_cpu_with_insn(0x2e61_6820); // FCVTXN V0.2S, V1.2D
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    cpu.v[1] = (f64::MAX.to_bits() as u128) | ((1.0f64.to_bits() as u128) << 64);
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & (FPSR_OFC | FPSR_IXC), FPSR_OFC | FPSR_IXC);
}
#[test]
fn double_division_reports_only_inexact_subnormal_quotients_as_underflow() {
    // FPRound raises Underflow for a subnormal result only if it is inexact.
    const ONE: u64 = 0x3ff0_0000_0000_0000;
    const TWO: u64 = 0x4000_0000_0000_0000;
    const THREE: u64 = 0x4008_0000_0000_0000;
    const SIX: u64 = 0x4018_0000_0000_0000;
    const LARGEST_SUBNORMAL: u64 = 0x000f_ffff_ffff_ffff;
    const SMALLEST_NORMAL: u64 = 0x0010_0000_0000_0000;
    for (dividend, divisor, quotient, status) in [
        (LARGEST_SUBNORMAL, ONE, LARGEST_SUBNORMAL, 0),
        (SMALLEST_NORMAL, TWO, 0x0008_0000_0000_0000, 0),
        (3, TWO, 2, FPSR_UFC | FPSR_IXC),
        (1, TWO, 0, FPSR_UFC | FPSR_IXC),
        (SIX, THREE, TWO, 0),
        (ONE, THREE, 0x3fd5_5555_5555_5555, FPSR_IXC),
    ] {
        for insn in [
            0x1e62_1820, // FDIV D0, D1, D2
            0x6e62_fc20, // FDIV V0.2D, V1.2D, V2.2D
        ] {
            let mut cpu = create_cpu_with_insn(insn);
            cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
            cpu.v[1] = u128::from(dividend);
            cpu.v[2] = u128::from(divisor) | u128::from(TWO) << 64;
            assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
            assert_eq!(cpu.v[0], u128::from(quotient), "{insn:#010x} {dividend:#x}");
            assert_eq!(cpu.fpsr, status, "{insn:#010x} {dividend:#x} status");
        }
    }
}
/// Execute `insn` with the given V1 to V3 and return V0 and the FPSR.
fn run_fp_insn(insn: u32, sources: [u64; 3]) -> (u128, u32) {
    let mut cpu = create_cpu_with_insn(insn);
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    for (register, source) in cpu.v[1..].iter_mut().zip(sources) {
        *register = source.into();
    }
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    (cpu.v[0], cpu.fpsr)
}
#[test]
fn fused_multiply_add_handles_nan_and_infinity_as_fpmuladd() {
    let fmadd_s = 0x1f02_0c20; // fmadd s0, s1, s2, s3
    let fmadd_d = 0x1f42_0c20; // fmadd d0, d1, d2, d3
    const S_INF: u64 = 0x7f80_0000;
    const D_INF: u64 = 0x7ff0 << 48;
    const S_DEFAULT: u64 = 0x7fc0_0000;
    const D_DEFAULT: u64 = 0x7ff8 << 48;
    const D_NAN: u64 = 0xfff8 << 48 | 0x34;
    // Both factors and the addend, then the result and the FPSR.
    for (insn, sources, result, status) in [
        // Infinity times zero gives the default NaN, whatever quiet NaN is added.
        (fmadd_s, [S_INF, 0, 0xffff_ffff], S_DEFAULT, FPSR_IOC),
        (fmadd_s, [0, S_INF, 0x7fc0_0001], S_DEFAULT, FPSR_IOC),
        (fmadd_d, [0, D_INF, D_NAN], D_DEFAULT, FPSR_IOC),
        // A signaling NaN comes first.
        (fmadd_s, [S_INF, 0, 0xff80_0001], 0xffc0_0001, FPSR_IOC),
        (fmadd_d, [D_INF, 0, D_INF | 1], D_DEFAULT | 1, FPSR_IOC),
        // A quiet NaN factor hides the infinities.
        (fmadd_s, [S_INF, 0xffff_ffff, S_INF], 0xffff_ffff, 0),
        (fmadd_d, [D_INF, D_NAN, D_INF], D_NAN, 0),
        // Infinities of opposite sign.
        (fmadd_s, [S_INF, 1, 0xff80_0000], S_DEFAULT, FPSR_IOC),
    ] {
        let expected = (u128::from(result), status);
        assert_eq!(run_fp_insn(insn, sources), expected, "{sources:#x?}");
    }
}
#[test]
fn a_tiny_result_that_rounds_to_the_smallest_normal_number_underflows() {
    const S_MIN: u64 = 0x0080_0000;
    const D_MIN: u64 = 0x0010 << 48;
    // The number before twice the smallest normal one. Half of it lies just
    // below the result, and FPRound looks at the value before rounding.
    const S_ODD: u64 = 0x00ff_ffff;
    const D_ODD: u64 = 0x001f_ffff_ffff_ffff;
    const S_HALF: u64 = 0x3f00_0000;
    const D_HALF: u64 = 0x3fe0 << 48;
    const S_TWO: u64 = 0x4000_0000;
    const D_TWO: u64 = 0x4000 << 48;
    const UNRELATED: u64 = 0xdead_beef << 32;
    for (insn, sources, result) in [
        (0x1e62_0820, [D_ODD, D_HALF, 0], D_MIN), // fmul d0, d1, d2
        (0x1e22_0820, [S_ODD, S_HALF, 0], S_MIN), // fmul s0, s1, s2
        (0x1e62_1820, [D_ODD, D_TWO, 0], D_MIN),  // fdiv d0, d1, d2
        (0x1e22_1820, [S_ODD, S_TWO, 0], S_MIN),  // fdiv s0, s1, s2
        (0x1f42_0c20, [D_ODD, D_HALF, 0], D_MIN), // fmadd d0, d1, d2, d3
        (0x1f02_0c20, [S_ODD, S_HALF, 0], S_MIN), // fmadd s0, s1, s2, s3
        (0x1e62_4020, [0x380f_ffff_ffff_ffff, 0, 0], S_MIN), // fcvt s0, d1
        (0x1e63_c020, [0x3f0f_ffff_ffff_ffff, 0, 0], 0x0400), // fcvt h0, d1
        // fcvt h0, s1 ignores the bits above its source.
        (0x1e23_c020, [UNRELATED | 0x387f_ffff, 0, 0], 0x0400),
    ] {
        let expected = (u128::from(result), FPSR_UFC | FPSR_IXC);
        assert_eq!(run_fp_insn(insn, sources), expected, "{insn:#010x}");
    }
    // An exact result does not underflow.
    let exact = run_fp_insn(0x1e62_0820, [D_MIN << 1, D_HALF, 0]);
    assert_eq!(exact, (u128::from(D_MIN), 0));
}
#[test]
fn a_result_that_rounds_to_the_largest_number_does_not_overflow() {
    const MAX: u64 = 0x7f7f_ffff;
    const INFINITY: u64 = 0x7f80_0000;
    const ONE: u64 = 0x3f80_0000;
    let fmadd = 0x1f02_0c20; // fmadd s0, s1, s2, s3
    let fcvt = 0x1e62_4020; // fcvt s0, d1
    let overflow = FPSR_OFC | FPSR_IXC;
    for (insn, sources, result, status) in [
        (fmadd, [ONE, ONE, MAX], MAX, FPSR_IXC),
        (fmadd, [MAX, ONE, MAX], INFINITY, overflow),
        // The largest number plus just under and exactly half a unit in its
        // last place.
        (fcvt, [0x47ef_ffff_efff_ffff, 0, 0], MAX, FPSR_IXC),
        (fcvt, [0x47ef_ffff_f000_0000, 0, 0], INFINITY, overflow),
    ] {
        let expected = (u128::from(result), status);
        assert_eq!(run_fp_insn(insn, sources), expected, "{sources:#x?}");
    }
}
#[test]
fn integral_results_estimates_and_overflows_follow_the_rounding_mode() {
    let overflow = FPSR_OFC | FPSR_IXC;
    let [frint_1, frint_2] = [0x3f80_0000, 0x4000_0000].map(|bits| (bits, FPSR_IXC));
    // 2^31 - 1, and the result for an integer that does not fit.
    let frint_max = (0x41df_ffff_ffc0_0000, FPSR_IXC);
    let frint_invalid = (0xc1e0_0000_0000_0000, FPSR_IOC);
    // The results to nearest, towards plus and minus infinity and towards zero.
    for (insn, name, source, results) in [
        // 1.5, then 2^31 - 0.5.
        (
            0x1e28_c020,
            "frint32x s0, s1",
            0x3fc0_0000,
            [frint_2, frint_2, frint_1, frint_1],
        ),
        (
            0x2e21_f820,
            "frint64x v0.2s, v1.2s",
            0x3fc0_0000,
            [frint_2, frint_2, frint_1, frint_1],
        ),
        (
            0x1e68_c020,
            "frint32x d0, d1",
            0x41df_ffff_ffe0_0000,
            [frint_invalid, frint_invalid, frint_max, frint_max],
        ),
        // Subnormal numbers whose reciprocals are too large.
        (
            0x5ea1_d820,
            "frecpe s0, s1",
            1,
            [0x7f80_0000, 0x7f80_0000, 0x7f7f_ffff, 0x7f7f_ffff].map(|bits| (bits, overflow)),
        ),
        (
            0x5ee1_d820,
            "frecpe d0, d1",
            1 << 63 | 1,
            [0xfff0 << 48, !(1 << 52), 0xfff0 << 48, !(1 << 52)].map(|bits| (bits, overflow)),
        ),
        (
            0x5ef9_d820,
            "frecpe h0, h1",
            1,
            [0x7c00, 0x7c00, 0x7bff, 0x7bff].map(|bits| (bits, overflow)),
        ),
        // 65535 is less than the largest finite number plus one unit in its last
        // place, and 65536 is not.
        (
            0x7e79_d820,
            "ucvtf h0, h1",
            0xffff,
            [
                (0x7c00, overflow),
                (0x7c00, overflow),
                (0x7bff, FPSR_IXC),
                (0x7bff, FPSR_IXC),
            ],
        ),
        (
            0x1ee3_0020,
            "ucvtf h0, w1",
            0x1_0000,
            [0x7c00, 0x7c00, 0x7bff, 0x7bff].map(|bits| (bits, overflow)),
        ),
    ] {
        for (mode, expected) in results.into_iter().enumerate() {
            let mut cpu = create_cpu_with_insn(insn);
            cpu.config.features |= ArmFeatures::FRINTTS | ArmFeatures::FP16;
            cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
            cpu.fpcr = (mode as u32) << 22;
            cpu.v[1] = source.into();
            cpu.set_x(1, source);
            assert_eq!(cpu.step().unwrap(), CpuExit::Continue, "{name}");
            let result = (cpu.v[0] as u64, cpu.fpsr);
            assert_eq!(result, expected, "{name}, rounding mode {mode}");
        }
    }
}
#[test]
fn simd_frintts_sets_fpsr_status() {
    let mut cpu = create_cpu_with_insn(0x0e21_e820); // FRINT32Z V0.2S, V1.2S
    cpu.config.features.insert(ArmFeatures::FRINTTS);
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    cpu.v[1] = 0x3fc0_0000_3fc0_0000; // 1.5 in both f32 lanes
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & FPSR_IXC, FPSR_IXC);

    let mut cpu = create_cpu_with_insn(0x0e21_e820); // FRINT32Z V0.2S, V1.2S
    cpu.config.features.insert(ArmFeatures::FRINTTS);
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    cpu.v[1] = 0x7fc0_0001_5280_0000; // quiet NaN and finite out-of-range
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & FPSR_IOC, FPSR_IOC);

    let mut cpu = create_cpu_with_insn(0x1e28_4020); // FRINT32Z S0, S1
    cpu.config.features.insert(ArmFeatures::FRINTTS);
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    cpu.v[1] = 0x7fc0_0001; // quiet NaN
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & FPSR_IOC, FPSR_IOC);
}
#[test]
fn simd_fp8fma_by_element_requires_v9_4_profile() {
    for insn in [
        0x0fc0_0000, // FMLALB by element, FP8 source
        0x0fc0_001f, // FP8 source, Rd=31
        0x0fc0_03e0, // FP8 source, Rn=31
        0x4fc0_0000, // FMLALT by element, FP8 source
    ] {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
        let exit = cpu.step();
        assert!(
            matches!(exit, Ok(CpuExit::Undefined(got)) if got == insn)
                || matches!(exit, Err(ArmError::UndefinedInstruction(got)) if got == insn),
            "expected {insn:#010x} to be undefined, got {exit:?}"
        );
    }

    let mut invalid = create_cpu_with_insn(0x8fc0_0000); // bit31 set
    invalid.config.version = ArmVersion::V9_4A;
    invalid.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    assert!(matches!(
        invalid.step(),
        Err(ArmError::UndefinedInstruction(0x8fc0_0000))
    ));

    let mut valid = create_cpu_with_insn(0x0fc0_0000);
    valid.config.version = ArmVersion::V9_4A;
    valid.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    assert_eq!(valid.step().unwrap(), CpuExit::Continue);
}
#[test]
fn simd_scalar_sqdmlal_sets_qc_on_saturation() {
    let mut cpu = create_cpu_with_insn(0x5ea0_d000); // SQDMULL D0, S0, S0
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    cpu.v[0] = 0x8000_0000; // i32::MIN
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & FPSR_QC, FPSR_QC);

    let mut cpu = create_cpu_with_insn(0x5ea2_9020); // SQDMLAL D0, S1, S2
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    cpu.v[0] = i64::MAX as u64 as u128;
    cpu.v[1] = 0x7fff_ffff;
    cpu.v[2] = 0x7fff_ffff;
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & FPSR_QC, FPSR_QC);

    let mut cpu = create_cpu_with_insn(0x5ea2_b020); // SQDMLSL D0, S1, S2
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    cpu.v[0] = i64::MIN as u64 as u128;
    cpu.v[1] = 0x7fff_ffff;
    cpu.v[2] = 0x7fff_ffff;
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & FPSR_QC, FPSR_QC);
}
#[test]
fn simd_fp16_fma_lost_product_sets_inexact() {
    let acc = 0x5f11_5f11_5f11_5f11u128;
    let tiny = 0x0001_0001_0001_0001u128;

    let mut cpu = create_fp16_cpu_with_insn(0x0e41_0c20); // FMLA V0.4H, V1.4H, V1.4H
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    cpu.v[0] = acc;
    cpu.v[1] = tiny;
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & FPSR_IXC, FPSR_IXC);

    let mut cpu = create_fp16_cpu_with_insn(0x0f01_1020); // FMLA V0.4H, V1.4H, V1.H[0]
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    cpu.v[0] = acc;
    cpu.v[1] = tiny;
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & FPSR_IXC, FPSR_IXC);

    let mut cpu = create_fp16_cpu_with_insn(0x5f01_1020); // FMLA H0, H1, V1.H[0]
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    cpu.v[0] = acc;
    cpu.v[1] = tiny;
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & FPSR_IXC, FPSR_IXC);
}
#[test]
fn simd_fmulx_sets_underflow_for_tiny_f64_result() {
    let tiny = 0x0000_0000_0000_0001u128;

    let mut cpu = create_cpu_with_insn(0x4e60_dc00); // FMULX V0.2D, V0.2D, V0.2D
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    cpu.v[0] = tiny | (tiny << 64);
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & (FPSR_UFC | FPSR_IXC), FPSR_UFC | FPSR_IXC);

    let mut cpu = create_cpu_with_insn(0x5e60_dc00); // FMULX D0, D0, D0
    cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
    cpu.v[0] = tiny;
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.fpsr & (FPSR_UFC | FPSR_IXC), FPSR_UFC | FPSR_IXC);
}
/// FPMulX of the Arm ASL: a flushed result only sets UFC, and a flushed operand
/// is a zero, whose product with an infinity is 2.0. An Apple M4 does the same.
#[test]
fn simd_fmulx_flushes_before_and_after_the_multiplication() {
    const FZ: u32 = 1 << 24;
    const FZ16: u32 = 1 << 19;
    for (insn, fpcr, operand, product, status) in [
        (0x5e20_dc00, FZ, 0x0d80_0000_u128, 0, FPSR_UFC), // fmulx s0, s0, s0
        (0x5e60_dc00, FZ, 0x19b0_0000_0000_0000, 0, FPSR_UFC), // fmulx d0, d0, d0
        (0x0e20_dc00, FZ, 0x0d80_0000, 0, FPSR_UFC),      // fmulx v0.2s, v0.2s, v0.2s
        (0x5e41_1c00, FZ16, 0x0001, 0x4000, 0),           // fmulx h0, h0, h1
        (0x5e41_1c00, FZ16, 0x8001, 0xc000, 0),
        (0x7f00_9000, FZ16, 0x1c01, 0, FPSR_UFC), // fmulx h0, h0, v0.h[0]
        (0x2f00_9000, FZ16, 0x1c01, 0, FPSR_UFC), // fmulx v0.4h, v0.4h, v0.h[0]
    ] {
        let mut cpu = create_fp16_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
        cpu.fpcr = fpcr;
        cpu.v[0] = operand;
        cpu.v[1] = 0x7c00;
        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
        let context = format!("{insn:#x} of {operand:#x}");
        assert_eq!(cpu.v[0], product, "{context}");
        assert_eq!(
            cpu.fpsr & (FPSR_IOC | FPSR_UFC | FPSR_IXC),
            status,
            "{context}"
        );
    }
}
/// FPRound of the Arm ASL flushes a denormal result with FZ16, also an exact one.
#[test]
fn simd_steps_of_halves_flush_denormal_results() {
    const FZ16: u32 = 1 << 19;
    const FRECPS: u32 = 0x5e41_3c00; // frecps h0, h0, h1
    const FRSQRTS: u32 = 0x5ec1_3c00; // frsqrts h0, h0, h1
    for (insn, first, second, unflushed) in [
        (FRECPS, 0x3401, 0x47fe, 0x20),
        (FRSQRTS, 0x3e03, 0x3ffc, 0x60),
    ] {
        for (fpcr, expected, status) in [(0, unflushed, 0), (FZ16, 0, FPSR_UFC)] {
            let mut cpu = create_fp16_cpu_with_insn(insn);
            cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
            cpu.fpcr = fpcr;
            cpu.v[0] = first;
            cpu.v[1] = second;
            assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
            let state = (cpu.v[0], cpu.fpsr);
            assert_eq!(state, (expected, status), "{insn:#x}, FPCR {fpcr:#x}");
        }
    }
}
#[test]
fn simd_two_reg_scalar_narrowing_writes_low_lane() {
    let cases = [
        (
            "sqxtun",
            encode_simd_two_reg_misc(true, 0, 1, 0, 0b10010, 1, 0),
            0xff80u64,
            0x00u64,
        ),
        (
            "sqxtn",
            encode_simd_two_reg_misc(true, 0, 0, 0, 0b10100, 1, 0),
            0xff80u64,
            0x80u64,
        ),
        (
            "uqxtn",
            encode_simd_two_reg_misc(true, 0, 1, 0, 0b10100, 1, 0),
            0x0123u64,
            0xffu64,
        ),
    ];

    for (name, insn, src, expected) in cases {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
        cpu.set_simd_reg(0, 0xaaaa_aaaa_aaaa_aaaa, 0xbbbb_bbbb_bbbb_bbbb)
            .unwrap();
        cpu.set_simd_reg(1, src, 0).unwrap();

        assert_eq!(cpu.step().unwrap(), CpuExit::Continue, "{name}");
        assert_eq!(cpu.get_simd_reg(0), Some((expected, 0)), "{name}");
    }
}
#[test]
fn simd_two_reg_scalar_rejects_vector_only_narrow_widen_slots() {
    let bad = [
        encode_simd_two_reg_misc(true, 0, 0, 0, 0b00010, 1, 0), // SADDLP
        encode_simd_two_reg_misc(true, 0, 1, 0, 0b00110, 1, 0), // UADALP
        encode_simd_two_reg_misc(true, 0, 1, 0, 0b10011, 1, 0), // SHLL
        encode_simd_two_reg_misc(true, 0, 0, 0, 0b10010, 1, 0), // XTN
    ];

    for insn in bad {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 20; // FPEN
        assert!(
            matches!(cpu.step(), Err(ArmError::UndefinedInstruction(got)) if got == insn),
            "{insn:#010x} must trap"
        );
    }

    let mut valid_vector_xtn =
        create_cpu_with_insn(encode_simd_two_reg_misc(false, 0, 0, 0, 0b10010, 1, 0));
    valid_vector_xtn.sysregs.el1.cpacr |= 0b11 << 20;
    assert_eq!(valid_vector_xtn.step().unwrap(), CpuExit::Continue);
}
#[test]
fn sve_fp_pairwise_rejects_reserved_encodings() {
    // FP pairwise (FADDP/.../FMINP) is defined only for H/S/D elements and
    // opc in {000,100,101,110,111}. Reserved size==00 and reserved opc
    // values (001/010/011) must trap as UNDEFINED, not execute as FMINP.
    let setup = |insn: u32| {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.config.features |= ArmFeatures::SVE2;
        cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
        cpu.set_sve_pred(0, 0xffff);
        cpu
    };

    // Reserved size==00 (byte elements): 0x64108040.
    assert_eq!(
        setup(0x6410_8040).step().unwrap(),
        CpuExit::Undefined(0x6410_8040)
    );
    // Reserved opc==001 (S elements): 0x64918040.
    assert_eq!(
        setup(0x6491_8040).step().unwrap(),
        CpuExit::Undefined(0x6491_8040)
    );

    // Valid FADDP z0.s, p0/m, z0.s, z2.s (opc 000, S) still executes.
    assert_eq!(setup(0x6490_8040).step().unwrap(), CpuExit::Continue);
}
#[test]
fn sve_dup_scalar_register_broadcasts_xn_or_sp() {
    let x1 = 0x1122_3344_5566_7788u64;
    for (insn, expected) in [
        (0x0520_3820, 0x8888_8888_8888_8888_8888_8888_8888_8888), // DUP B
        (0x0560_3820, 0x7788_7788_7788_7788_7788_7788_7788_7788), // DUP H
        (0x05a0_3820, 0x5566_7788_5566_7788_5566_7788_5566_7788), // DUP S
        (0x05e0_3820, 0x1122_3344_5566_7788_1122_3344_5566_7788), // DUP D
    ] {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 16; // ZEN
        cpu.set_x(1, x1);

        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
        assert_eq!(cpu.get_simd(0), expected);
    }

    let mut cpu = create_cpu_with_insn(0x05e0_3be0); // DUP Z0.D, SP
    cpu.sysregs.el1.cpacr |= 0b11 << 16; // ZEN
    cpu.set_current_sp(0xfeed_face_cafe_beefu64);

    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.get_simd(0), 0xfeed_face_cafe_beef_feed_face_cafe_beef);
}
#[test]
fn sve_last_scalar_selects_active_or_wrapped_element() {
    let bytes = u128::from_le_bytes([
        0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e,
        0x1f,
    ]);
    for (insn, pred, expected) in [
        (0x0522_8020, (1 << 1) | (1 << 4), 0x15), // LASTA B: after lane 4
        (0x0523_8020, (1 << 1) | (1 << 4), 0x14), // LASTB B: lane 4
        (0x0522_8020, 0, 0x10),                   // LASTA B: no active -> lane 0
        (0x0523_8020, 0, 0x1f),                   // LASTB B: no active -> final lane
    ] {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 16; // ZEN
        cpu.set_sve_pred(0, pred);
        cpu.set_simd(1, bytes);

        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
        assert_eq!(cpu.get_simd(0), expected);
    }

    let mut cpu = create_cpu_with_insn(0x05e3_8020); // LASTB D0, P0, Z1.D
    cpu.sysregs.el1.cpacr |= 0b11 << 16; // ZEN
    cpu.set_sve_pred(0, 1 << 8);
    cpu.set_simd(1, 0x2222_2222_2222_2222_1111_1111_1111_1111);

    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.get_simd(0), 0x2222_2222_2222_2222);
}
#[test]
fn bf16_conversion_detects_tininess_before_rounding() {
    // BFCVTN of an Apple M4 sets UFC and IXC for this value.
    let round_up_to_normal = 0x007f_ffff;
    let result = f32_to_bf16_with_fpcr(round_up_to_normal, 0);
    assert_eq!(result, 0x0080);
    let status = fp_status_bfcvt_with_fpcr(round_up_to_normal, result, 0);
    assert_eq!(status, FPSR_UFC | FPSR_IXC);

    let exact = 0x007f_0000;
    let result = f32_to_bf16_with_fpcr(exact, 0);
    assert_eq!(fp_status_bfcvt_with_fpcr(exact, result, 0), 0);
}
#[test]
fn test_f32_to_bf16_with_fpcr_rounding_modes() {
    let positive_low_even_tie = 0x3f80_8000u32;
    let positive_low_odd_tie = 0x3f81_8000u32;
    let negative_low_even_tie = 0xbf80_8000u32;
    let negative_low_odd_tie = 0xbf81_8000u32;

    assert_eq!(
        f32_to_bf16_with_fpcr(positive_low_even_tie, 0 << 22),
        0x3f80
    );
    assert_eq!(f32_to_bf16_with_fpcr(positive_low_odd_tie, 0 << 22), 0x3f82);
    assert_eq!(
        f32_to_bf16_with_fpcr(positive_low_even_tie, 1 << 22),
        0x3f81
    );
    assert_eq!(f32_to_bf16_with_fpcr(positive_low_odd_tie, 2 << 22), 0x3f81);
    assert_eq!(f32_to_bf16_with_fpcr(positive_low_odd_tie, 3 << 22), 0x3f81);

    assert_eq!(
        f32_to_bf16_with_fpcr(negative_low_even_tie, 0 << 22),
        0xbf80
    );
    assert_eq!(f32_to_bf16_with_fpcr(negative_low_odd_tie, 0 << 22), 0xbf82);
    assert_eq!(f32_to_bf16_with_fpcr(negative_low_odd_tie, 1 << 22), 0xbf81);
    assert_eq!(
        f32_to_bf16_with_fpcr(negative_low_even_tie, 2 << 22),
        0xbf81
    );
    assert_eq!(f32_to_bf16_with_fpcr(negative_low_odd_tie, 3 << 22), 0xbf81);
}
