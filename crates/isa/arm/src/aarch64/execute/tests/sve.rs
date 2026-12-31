//! SVE and SVE2 instructions.

use super::*;

#[test]
fn test_sve2_dupq_rejects_unallocated_quadword_without_panicking() {
    let mut cpu = create_cpu_with_insn(0x0530_2420); // Unallocated .Q form; Arm XML 2025-12.
    cpu.config.features |= ArmFeatures::SVE2 | ArmFeatures::SVE2P1;
    let src_lo = 0x0123_4567_89ab_cdef;
    let src_hi = 0xfedc_ba98_7654_3210;

    cpu.set_simd_reg(1, src_lo, src_hi).unwrap();

    let before = (cpu.pc, cpu.v, cpu.insn_count);
    assert_eq!(cpu.step().unwrap(), CpuExit::Undefined(0x0530_2420));
    assert_eq!((cpu.pc, cpu.v, cpu.insn_count), before);
}

#[test]
fn test_sve2_dupq_doubleword_remains_allocated() {
    // LLVM 23: DUPQ Z0.D, Z1.D[0], the largest allocated element width.
    let mut cpu = create_cpu_with_insn(0x0528_2420);
    cpu.config.features |= ArmFeatures::SVE2 | ArmFeatures::SVE2P1;
    let value = 0x0123_4567_89ab_cdef;
    cpu.set_simd_reg(1, value, !value).unwrap();
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.get_simd_reg(0), Some((value, value)));
}

/// A CPU with SVE2 that has `insn` at its PC and may execute it.
fn create_sve2_cpu(insn: u32) -> AArch64Cpu {
    let mut cpu = create_cpu_with_insn(insn);
    cpu.config.features |= ArmFeatures::SVE2;
    cpu.sysregs.el1.cpacr |= 0b11 << 16; // ZEN
    cpu
}

#[test]
fn rdffrs_tests_the_predicate_that_it_overwrites() {
    let mut cpu = create_sve2_cpu(0x2558_f021); // rdffrs p1.b, p1/z
    cpu.set_sve_pred(1, 0xffff);
    cpu.sve_ffr = 0x00f0;
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.sve_pred(1), 0x00f0);
    // Neither the first nor the last element of the old P1 is set in FFR.
    let flags = [cpu.get_n(), cpu.get_z(), cpu.get_c(), cpu.get_v()];
    assert_eq!(flags, [false, false, true, false]);
}

#[test]
fn sve_cpy_of_an_immediate_is_no_reversal() {
    // mov z0.d, p8/z, #-11264. REV has the same bits, except for bit 21.
    let mut cpu = create_sve2_cpu(0x05d8_3a80);
    cpu.set_sve_pred(8, 0x0100); // The upper doubleword.
    cpu.v[0] = u128::MAX;
    cpu.v[20] = u128::MAX;
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.v[0], u128::from(-11264_i64 as u64) << 64);
}

#[test]
fn sve_fmul_by_an_immediate_halves_or_doubles() {
    // (word for 0.5, element size, 3.0, 1.5, 6.0)
    for (insn, bits, value, half, double) in [
        (0x655a_8000, 16, 0x4200, 0x3e00, 0x4600), // fmul z0.h, p0/m, z0.h, #0.5
        (0x659a_8000, 32, 0x4040_0000, 0x3fc0_0000, 0x40c0_0000),
        (
            0x65da_8000,
            64,
            0x4008_0000_0000_0000,
            0x3ff8_0000_0000_0000,
            0x4018_0000_0000_0000,
        ),
    ] {
        // Bit 5 selects 2.0.
        for (insn, expected) in [(insn, half), (insn | 1 << 5, double)] {
            let mut cpu = create_sve2_cpu(insn);
            cpu.config.features |= ArmFeatures::FP16;
            cpu.set_sve_pred(0, 1); // The lowest element.
            cpu.v[0] = value << bits | value;
            assert_eq!(cpu.step().unwrap(), CpuExit::Continue, "{insn:#010x}");
            assert_eq!(cpu.v[0], value << bits | expected, "{insn:#010x}");
        }
    }
}

#[test]
fn sve_fmmla_follows_fpcr_and_sets_fpsr() {
    const ONE: u32 = 0x3f80_0000;
    const SMALL: u32 = 0x3080_0000; // 2^-30
    const SIGNALING_NAN: u32 = 0xffa0_0000;
    const DEFAULT_NAN: u32 = 0x7fc0_0000;
    const ROUND_UP: u32 = 0b01 << 22;
    let splat = |value: u32| u128::from(value) * 0x0000_0001_0000_0001_0000_0001_0000_0001;
    for (fpcr, first, result, status) in [
        (0, SMALL, ONE, FPSR_IXC),
        (ROUND_UP, SMALL, ONE + 1, FPSR_IXC),
        (0, SIGNALING_NAN, SIGNALING_NAN | 1 << 22, FPSR_IOC),
        (FPCR_DN, SIGNALING_NAN, DEFAULT_NAN, FPSR_IOC),
    ] {
        let mut cpu = create_sve2_cpu(0x64a2_e420); // fmmla z0.s, z1.s, z2.s
        cpu.config.features |= ArmFeatures::SVE_F32MM;
        cpu.fpcr = fpcr;
        cpu.v[..3].copy_from_slice(&[ONE, first, ONE].map(splat));
        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
        assert_eq!((cpu.v[0], cpu.fpsr), (splat(result), status), "{fpcr:#x}");
    }
}

#[test]
fn sve_reciprocal_estimates_flush_denormal_results() {
    // The smallest powers of two whose reciprocal estimates are denormal
    // (FPRecipEstimate), negative in the upper half of the register.
    for (insn, size, magnitude, flush) in [
        (0x654e_3020, 16, 0x7800, FPCR_FZ16),    // FRECPE Z0.H, Z1.H
        (0x658e_3020, 32, 0x7e80_0000, FPCR_FZ), // FRECPE Z0.S, Z1.S
        (0x65ce_3020, 64, 0x7fd0_0000_0000_0000, FPCR_FZ), // FRECPE Z0.D, Z1.D
    ] {
        let lanes = (0..128 / size).fold(0u128, |lanes, lane| lanes | magnitude << (lane * size));
        let signs = (0..64 / size).fold(0u128, |signs, lane| signs | 1 << (127 - lane * size));
        for flushes in [false, true] {
            let mut cpu = create_cpu_with_insn(insn);
            cpu.config.features |= ArmFeatures::FP16;
            cpu.sysregs.el1.cpacr |= 0b11 << 16; // ZEN
            cpu.fpcr = if flushes { flush } else { 0 };
            cpu.v[1] = lanes | signs;
            assert_eq!(cpu.step().unwrap(), CpuExit::Continue, "{size} bits");
            if flushes {
                assert_eq!((cpu.v[0], cpu.fpsr), (signs, FPSR_UFC), "{size} bits");
            } else {
                assert_ne!(cpu.v[0], signs, "{size} bits");
                assert_eq!(cpu.fpsr, 0, "{size} bits");
            }
        }
        // AH flushes as FZ does and raises no exception.
        let advanced_simd = 0x4ea1_d820 | (size as u32 >> 6) << 22; // FRECPE V0, V1
        for insn in [insn, advanced_simd] {
            let mut cpu = create_cpu_with_insn(insn);
            cpu.sysregs.el1.cpacr |= 0b11 << 16; // ZEN
            cpu.fpcr = FPCR_AH;
            cpu.v[1] = lanes | signs;
            assert_eq!(cpu.step().unwrap(), CpuExit::Continue, "{insn:#010x}");
            assert_eq!(cpu.v[0] == signs, size != 16, "{insn:#010x}");
            assert_eq!(cpu.fpsr, 0, "{insn:#010x}");
        }
    }
}

#[test]
fn sve2_nontemporal_gathers_add_an_offset_to_each_base() {
    let bases = 0x0000_0008_0000_0004_0000_0001_0000_0000u128; // Z1.S
    for (insn, expected) in [
        // LDNT1B, LDNT1SB, LDNT1H and LDNT1W {Z0.S}, P0/Z, [Z1.S, X2]
        (0x8402_a020, 0x0000_0088_0000_0000_0000_0081_0000_0080u128),
        (0x8402_8020, 0xffff_ff88_0000_0000_ffff_ff81_ffff_ff80),
        (0x8482_a020, 0x0000_8988_0000_0000_0000_8281_0000_8180),
        (0x8502_a020, 0x8b8a_8988_0000_0000_8483_8281_8382_8180),
    ] {
        let mut cpu = create_sve2_cpu(insn);
        let bytes: [u8; 16] = std::array::from_fn(|index| 0x80 + index as u8);
        cpu.write_memory(0x200, &bytes).unwrap();
        cpu.set_x(2, 0x200);
        cpu.set_simd(1, bases);
        cpu.set_sve_pred(0, 0xf0ff); // Not the element at base 4.

        assert_eq!(cpu.step().unwrap(), CpuExit::Continue, "{insn:#010x}");
        assert_eq!(cpu.get_simd(0), expected, "{insn:#010x}");
    }
    // There is no signed load of words into words.
    let mut cpu = create_sve2_cpu(0x8502_8020);
    assert_eq!(cpu.step().unwrap(), CpuExit::Undefined(0x8502_8020));
}

#[test]
fn sve2_nontemporal_scatters_add_an_offset_to_each_base() {
    let words = 0x0000_000c_0000_0008_0000_0004_0000_0000u128; // Z1.S
    let doublewords = 8u128 << 64; // Z1.D
    let value = 0x1f1e_1d1c_1b1a_1918_1716_1514_1312_1110u128;
    for (insn, bases, predicate, expected) in [
        // STNT1B, STNT1H and STNT1W {Z0.S}, P0, [Z1.S, X2]
        (
            0xe442_2020,
            words,
            0xf0ff,
            0x1c_0000_0000_0000_0014_0000_0010,
        ),
        (
            0xe4c2_2020,
            words,
            0xf0ff,
            0x1d1c_0000_0000_0000_1514_0000_1110,
        ),
        (0xe542_2020, words, 0xffff, value),
        // STNT1B and STNT1D {Z0.D}, P0, [Z1.D, X2]
        (0xe402_2020, doublewords, 0xffff, 0x18_0000_0000_0000_0010),
        (
            0xe582_2020,
            doublewords,
            0x00ff,
            value & u128::from(u64::MAX),
        ),
    ] {
        let mut cpu = create_sve2_cpu(insn);
        cpu.set_x(2, 0x200);
        cpu.set_simd(0, value);
        cpu.set_simd(1, bases);
        cpu.set_sve_pred(0, predicate);

        assert_eq!(cpu.step().unwrap(), CpuExit::Continue, "{insn:#010x}");
        let stored = [0x200, 0x208].map(|address| cpu.mem_read_u64(address).unwrap());
        let stored = u128::from(stored[1]) << 64 | u128::from(stored[0]);
        assert_eq!(stored, expected, "{insn:#010x}");
    }
}

#[test]
fn sve_vector_bases_do_not_depend_on_the_stack_pointer() {
    for insn in [
        0x8420_c3e0, // LD1B {Z0.S}, P0/Z, [Z31.S]
        0xc402_c3e0, // LDNT1B {Z0.D}, P0/Z, [Z31.D, X2]
        0xe460_a3e0, // ST1B {Z0.S}, P0, [Z31.S]
        0xe442_23e0, // STNT1B {Z0.S}, P0, [Z31.S, X2]
    ] {
        let mut cpu = create_sve2_cpu(insn);
        cpu.sysregs.el1.sctlr |= 1 << 3 | 1 << 4; // SA and SA0
        cpu.set_current_sp(0x1008);
        cpu.set_sve_pred(0, 0xffff);
        assert_eq!(cpu.step().unwrap(), CpuExit::Continue, "{insn:#010x}");
    }
}

#[test]
fn sve_ext_takes_bytes_from_two_registers() {
    let first = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100u128;
    let second = 0x1f1e_1d1c_1b1a_1918_1716_1514_1312_1110u128;
    let from_five = 0x1413_1211_100f_0e0d_0c0b_0a09_0807_0605u128;
    for (insn, sources, destination, expected) in [
        (0x0520_1441, [1, 2], 1, from_five),  // EXT Z1.B, Z1.B, Z2.B, #5
        (0x0520_1481, [1, 4], 1, from_five),  // EXT Z1.B, Z1.B, Z4.B, #5
        (0x0560_1481, [4, 5], 1, from_five),  // EXT Z1.B, {Z4.B, Z5.B}, #5
        (0x0560_17e1, [31, 0], 1, from_five), // EXT Z1.B, {Z31.B, Z0.B}, #5
        (0x057f_146f, [3, 4], 15, first),     // EXT Z15.B, {Z3.B, Z4.B}, #253
    ] {
        let mut cpu = create_sve2_cpu(insn);
        cpu.set_simd(sources[0], first);
        cpu.set_simd(sources[1], second);

        assert_eq!(cpu.step().unwrap(), CpuExit::Continue, "{insn:#010x}");
        assert_eq!(cpu.get_simd(destination), expected, "{insn:#010x}");
    }
}
#[test]
fn sve_pred_whole_register_ldst_address_wraps_no_panic() {
    // #17: SVE LDR/STR of a predicate register accesses addr and addr+1.
    // With base=u64::MAX the second-byte address (addr+1) overflowed and
    // panicked; it must wrap. WrappingMemory makes the byte reads/writes
    // succeed so the addr+1 path is actually exercised (not short-circuited
    // by a first-byte fault).
    let mut cpu = create_wrapping_memory_cpu();
    cpu.set_x(5, u64::MAX); // base
    // LDR Pt, [X5]: 1000010110 imm9=0 000 Rn=5 Pt=0.
    let ldr = (0b1000010110u32 << 22) | (5 << 5);
    assert_eq!(cpu.exec_sve_ldst(ldr).unwrap(), CpuExit::Continue);
    // STR Pt, [X5]: 1110010110 ...
    let str_ = (0b1110010110u32 << 22) | (5 << 5);
    assert_eq!(cpu.exec_sve_ldst(str_).unwrap(), CpuExit::Continue);
}
#[test]
fn sve_integer_compare_zw_updates_predicate_and_flags() {
    // CMPEQ P1.B, P0/Z, Z0.B, Z1.D
    let mut cpu = create_cpu_with_insn(0x2401_2001);
    cpu.sysregs.el1.cpacr |= 0b11 << 16; // ZEN
    cpu.set_simd(
        0,
        u128::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0]),
    );
    cpu.set_simd(
        1,
        u128::from_le_bytes([3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    );
    cpu.set_sve_pred(0, 0xffff);

    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.sve_pred(1), 0xff08);
    assert!(!cpu.get_n());
    assert!(!cpu.get_z());
    assert!(!cpu.get_c());
    assert!(!cpu.get_v());
}
#[test]
fn sve_fp_predicated_immediate_add_executes() {
    // FADD Z0.S, P0/M, Z0.S, #0.5
    let mut cpu = create_cpu_with_insn(0x6598_8000);
    cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
    let one = 1.0f32.to_bits() as u128;
    cpu.set_simd(0, one | (one << 32) | (one << 64) | (one << 96));
    cpu.set_sve_pred(0, 0xffff);

    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    let one_and_half = 1.5f32.to_bits() as u128;
    assert_eq!(
        cpu.get_simd(0),
        one_and_half | (one_and_half << 32) | (one_and_half << 64) | (one_and_half << 96)
    );
    assert_eq!(cpu.fpsr, 0);
}
#[test]
fn sve_fp_predicated_immediate_maxnm_uses_zero() {
    // FMAXNM Z0.S, P0/M, Z0.S, #0.0
    let mut cpu = create_cpu_with_insn(0x659c_8000);
    cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
    let lanes = [-2.0f32, -0.25, 0.75, 2.0];
    let mut value = 0u128;
    for (i, lane) in lanes.into_iter().enumerate() {
        value |= (lane.to_bits() as u128) << (32 * i);
    }
    cpu.set_simd(0, value);
    cpu.set_sve_pred(0, 0xffff);

    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    let expected = [0.0f32, 0.0, 0.75, 2.0]
        .into_iter()
        .enumerate()
        .fold(0u128, |acc, (i, lane)| {
            acc | ((lane.to_bits() as u128) << (32 * i))
        });
    assert_eq!(cpu.get_simd(0), expected);
    assert_eq!(cpu.fpsr, 0);
}
#[test]
fn test_sve2_sqshl_s_positive_saturation_no_panic() {
    // SQSHL Z0.S, P0/M, Z0.S, Z1.S. A positive 32-bit source shifted far
    // enough to saturate took the `(1i32<<31)-1` path, which overflows i32
    // and panics in checked builds. It must instead saturate to i32::MAX.
    let mut cpu = create_cpu_with_insn(0x4488_8020);
    cpu.config.features |= ArmFeatures::SVE2;
    cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
    cpu.set_sve_pred(0, 0xffff); // all lanes active
    // Four 32-bit lanes of 0x4000_0000 (positive), each shifted left by 4.
    cpu.set_simd_reg(0, 0x4000_0000_4000_0000, 0x4000_0000_4000_0000)
        .unwrap();
    cpu.set_simd_reg(1, 0x0000_0004_0000_0004, 0x0000_0004_0000_0004)
        .unwrap();

    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(
        cpu.get_simd_reg(0),
        Some((0x7fff_ffff_7fff_ffff, 0x7fff_ffff_7fff_ffff))
    );
}
#[test]
fn test_sve2_flogb_double_no_panic() {
    // FLOGB Z0.D, P0/M, Z1.D. For 64-bit elements the saturation bounds were
    // computed as `-(1<<63)` / `(1<<63)-1`, which overflow i64 and panic in
    // checked builds for *any* active lane. A NaN input drives the
    // most-negative result path, so the lane must come out as i64::MIN.
    let mut cpu = create_cpu_with_insn(0x651e_a020);
    cpu.config.features |= ArmFeatures::SVE2;
    cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
    cpu.set_sve_pred(0, 0xffff); // all lanes active
    let nan = 0x7ff8_0000_0000_0000u64; // quiet NaN (double)
    cpu.set_simd_reg(1, nan, nan).unwrap();

    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(
        cpu.get_simd_reg(0),
        Some((i64::MIN as u64, i64::MIN as u64))
    );
}
#[test]
fn test_sve2_bgrp_all_ones_mask_no_panic() {
    // BGRP Z0.D, Z1.D, Z2.D. With a 64-bit mask element of all ones every
    // bit of Zn is "selected", so the per-element selected-bit counter `lk`
    // reaches 64. Shifting a u64 by 64 panics under overflow checks, so a
    // guest could crash a checked build; the handler must guard the shift.
    // With every mask bit set the grouped result is just Zn unchanged.
    let mut cpu = create_cpu_with_insn(0x45c2_b820);
    cpu.config.features |= ArmFeatures::SVE2 | ArmFeatures::SVE2_BITPERM;
    let src_lo = 0x0123_4567_89ab_cdef;
    let src_hi = 0xfedc_ba98_7654_3210;
    cpu.set_simd_reg(1, src_lo, src_hi).unwrap();
    cpu.set_simd_reg(2, u64::MAX, u64::MAX).unwrap();

    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
    assert_eq!(cpu.get_simd_reg(0), Some((src_lo, src_hi)));
}
#[test]
fn sve_predicated_wide_shift_uses_covered_dword_amounts() {
    let value = 0x0404_0404_0404_0404_0404_0404_0404_0404u128;
    let amounts = (2u128 << 64) | 1u128;
    for (insn, expected) in [
        (0x0418_8020, 0x0101_0101_0101_0101_0202_0202_0202_0202), // ASR
        (0x0419_8020, 0x0101_0101_0101_0101_0202_0202_0202_0202), // LSR
        (0x041b_8020, 0x1010_1010_1010_1010_0808_0808_0808_0808), // LSL
    ] {
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
        cpu.set_sve_pred(0, 0xffff);
        cpu.set_simd(0, value);
        cpu.set_simd(1, amounts);

        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
        assert_eq!(cpu.get_simd(0), expected);
    }

    let invalid_d_size = 0x04d8_8020; // ASR Z0.D, P0/M, Z0.D, Z1.D
    let mut cpu = create_cpu_with_insn(invalid_d_size);
    cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
    cpu.set_sve_pred(0, 0xffff);
    assert_eq!(cpu.step().unwrap(), CpuExit::Undefined(invalid_d_size));
}
#[test]
fn sve_fp16_predicated_fmulx_uses_mulx_semantics() {
    let mut cpu = create_cpu_with_insn(0x654a_8020); // FMULX Z0.H, P0/M, Z0.H, Z1.H
    cpu.sysregs.el1.cpacr |= (0b11 << 20) | (0b11 << 16); // FPEN + ZEN
    cpu.set_sve_pred(0, (1 << 0) | (1 << 2)); // lanes H[0] and H[1]
    cpu.set_simd(
        0,
        pack_h_lanes([
            0x4000, // 2.0
            0x0000, // +0.0; FMULX(+0, +inf) => +2.0
            0x3555, // inactive lane must be preserved
            0x3c00, 0, 0, 0, 0,
        ]),
    );
    cpu.set_simd(
        1,
        pack_h_lanes([
            0x4200, // 3.0
            0x7c00, // +inf
            0x7bff, 0, 0, 0, 0, 0,
        ]),
    );

    assert_eq!(cpu.step().unwrap(), CpuExit::Continue);

    let z0 = cpu.get_simd(0);
    assert_eq!(h_lane(z0, 0), 0x4600); // 2.0 * 3.0 = 6.0
    assert_eq!(h_lane(z0, 1), 0x4000); // FMULX special case
    assert_eq!(h_lane(z0, 2), 0x3555); // inactive merge
}
#[test]
fn sve_predicate_sel_s_form_is_undefined() {
    let mut cpu = create_cpu_with_insn(0x2543_4650); // invalid SELS P0, P1, P2, P3
    cpu.sysregs.el1.cpacr |= 0b11 << 16; // ZEN
    cpu.set_sve_pred(0, 0xaaaa);
    cpu.set_sve_pred(1, 0xf0f0);
    cpu.set_sve_pred(2, 0xcccc);
    cpu.set_sve_pred(3, 0x3333);

    assert_eq!(cpu.step().unwrap(), CpuExit::Undefined(0x2543_4650));
    assert_eq!(cpu.sve_pred(0), 0xaaaa);
}
#[test]
fn sve_predicate_permute_rejects_reserved_predicate_bits() {
    let canonical = (0x05 << 24) | (0b10 << 20) | (2 << 16) | (0b010 << 13) | (1 << 5);

    for bit in [9, 4] {
        let insn = canonical | (1 << bit);
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 16; // ZEN
        cpu.set_sve_pred(0, 0xaaaa);
        cpu.set_sve_pred(1, 0xf0f0);
        cpu.set_sve_pred(2, 0xcccc);

        assert_eq!(cpu.step().unwrap(), CpuExit::Undefined(insn), "bit {bit}");
        assert_eq!(cpu.sve_pred(0), 0xaaaa, "bit {bit}: p0 unchanged");
    }
}
#[test]
fn sve_predicate_rev_rejects_reserved_predicate_bits() {
    let canonical = (0x05 << 24) | (0b110100 << 16) | (0b010000 << 10) | (1 << 5);

    for bit in [9, 4] {
        let insn = canonical | (1 << bit);
        let mut cpu = create_cpu_with_insn(insn);
        cpu.sysregs.el1.cpacr |= 0b11 << 16; // ZEN
        cpu.set_sve_pred(0, 0xaaaa);
        cpu.set_sve_pred(1, 0xf0f0);

        assert_eq!(cpu.step().unwrap(), CpuExit::Undefined(insn), "bit {bit}");
        assert_eq!(cpu.sve_pred(0), 0xaaaa, "bit {bit}: p0 unchanged");
    }
}
