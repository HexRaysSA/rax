use super::*;

#[test]
fn test_bidir_shift_bit_exact() {
    // Exercise every count in [-64, 63] for several source patterns and
    // all four kinds, vs the verbatim sem reference. The interp masks the
    // 32-bit result; ref_bidir32 returns u32 so compare the low 32 bits.
    let srcs32: [u32; 6] = [
        0x0000_0001,
        0x8000_0000,
        0x4000_0000,
        0xffff_ffff,
        0x1234_5678,
        0xdead_beef,
    ];
    for &src in &srcs32 {
        for shamt in -64i32..=63 {
            // Encode shamt into the low 7 bits of Rt; the upper bits of Rt
            // must be ignored (sxtn7 only looks at bits 6:0).
            let rt = ((shamt as u32) & 0x7f) | 0x5a5a_5a00;
            for kind in 0u8..=3 {
                let got = run_bidir(src as u64, rt, kind, OpWidth::W32) as u32;
                let want = ref_bidir32(src, shamt, kind);
                assert_eq!(
                    got, want,
                    "W32 src={src:#x} shamt={shamt} kind={kind}: got {got:#x} want {want:#x}"
                );
            }
        }
    }

    let srcs64: [u64; 5] = [
        0x0000_0000_0000_0001,
        0x8000_0000_0000_0000,
        0xffff_ffff_ffff_ffff,
        0x0123_4567_89ab_cdef,
        0xdead_beef_cafe_babe,
    ];
    for &src in &srcs64 {
        for shamt in -64i32..=63 {
            let rt = (shamt as u32) & 0x7f;
            for kind in 0u8..=3 {
                let got = run_bidir(src, rt, kind, OpWidth::W64);
                let want = ref_bidir64(src, shamt, kind);
                assert_eq!(
                    got, want,
                    "W64 src={src:#x} shamt={shamt} kind={kind}: got {got:#x} want {want:#x}"
                );
            }
        }
    }

    // Immediate-source form (S4_lsli pattern): logical-left bidir of a const.
    assert_eq!(run_bidir(1, 4, 2, OpWidth::W32), 16);
    assert_eq!(run_bidir(1, (-1i32 as u32) & 0x7f, 2, OpWidth::W32), 0);
}
#[test]
fn test_sat_n_clamp_and_ovf() {
    // ---- signed 32-bit (A2_sat/addsat/...): clamp to [i32::MIN, i32::MAX] ----
    // in range -> no clamp, no OVF.
    assert_eq!(run_sat_n(0x1234, 32, true, true), (0x1234, false));
    assert_eq!(run_sat_n(-5, 32, true, true), (0xFFFF_FFFB, false));
    // clamp high -> i32::MAX, OVF set.
    assert_eq!(run_sat_n(0x8000_0000, 32, true, true), (0x7FFF_FFFF, true));
    // clamp low -> i32::MIN, OVF set.
    assert_eq!(
        run_sat_n(-(1i64 << 31) - 1, 32, true, true),
        (0x8000_0000, true)
    );
    // boundary values exactly representable -> no clamp.
    assert_eq!(
        run_sat_n(i32::MAX as i64, 32, true, true),
        (0x7FFF_FFFF, false)
    );
    assert_eq!(
        run_sat_n(i32::MIN as i64, 32, true, true),
        (0x8000_0000, false)
    );

    // ---- signed 8-bit (A2_satb): clamp to [-128, 127] ----
    assert_eq!(run_sat_n(100, 8, true, true), (100, false));
    assert_eq!(run_sat_n(200, 8, true, true), (127, true)); // clamp high
    assert_eq!(run_sat_n(-200, 8, true, true), (0xFFFF_FF80, true)); // clamp low -> -128 low bits
    assert_eq!(run_sat_n(-1, 8, true, true), (0xFFFF_FFFF, false)); // -1 fits, sign-extended

    // ---- signed 16-bit (A2_sath) ----
    assert_eq!(run_sat_n(0x4000, 16, true, true), (0x4000, false));
    assert_eq!(run_sat_n(0x8000, 16, true, true), (0x7FFF, true)); // clamp high
    assert_eq!(run_sat_n(-0x8001, 16, true, true), (0xFFFF_8000, true)); // clamp low

    // ---- unsigned 8-bit (A2_satub): clamp to [0, 255] ----
    assert_eq!(run_sat_n(200, 8, false, true), (200, false));
    assert_eq!(run_sat_n(300, 8, false, true), (255, true)); // clamp high
    assert_eq!(run_sat_n(-1, 8, false, true), (0, true)); // negative clamps to 0, OVF

    // ---- unsigned 16-bit (A2_satuh) ----
    assert_eq!(run_sat_n(0x1234, 16, false, true), (0x1234, false));
    assert_eq!(run_sat_n(0x1_0000, 16, false, true), (0xFFFF, true)); // clamp high
    assert_eq!(run_sat_n(-5, 16, false, true), (0, true)); // negative -> 0, OVF

    // ---- set_ovf = false: value still clamps, but USR:OVF is NOT set ----
    assert_eq!(
        run_sat_n(0x8000_0000, 32, true, false),
        (0x7FFF_FFFF, false)
    );
    assert_eq!(run_sat_n(-1, 8, false, false), (0, false));
}
// Regression for issue #108: SatN's USR:OVF sticky update is a side effect that
// dests() does not report, so DCE used to drop a saturating op whose data
// result was dead — silently losing the OVF flag. Here the clamp of 0x8000 to
// signed 16 bits overflows and must OR USR:OVF, but its result is written to a
// virtual temp that is never read. After running the FULL optimizer the op (and
// its OVF side effect) must survive end-to-end through the interpreter.
#[test]
fn issue_108_optimized_satn_keeps_usr_ovf_when_result_dead() {
    use rax_smir::optimize::{OptLevel, optimize_function};

    let mut ctx = SmirContext::new_hexagon();
    let mut memory = FlatMemory::new(0x1000);
    ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::Usr), 0);

    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    let tmp = builder.alloc_vreg();
    let dead = builder.alloc_vreg();
    builder.push_op(
        0x1000,
        OpKind::Mov {
            dst: tmp,
            src: SrcOperand::Imm(0x8000),
            width: OpWidth::W64,
        },
    );
    builder.push_op(
        0x1004,
        OpKind::SatN {
            dst: dead,
            src: SrcOperand::Reg(tmp),
            sat_bits: 16,
            signed: true,
            set_ovf: true,
            width: OpWidth::W64,
        },
    );
    builder.set_terminator(Terminator::Trap {
        kind: TrapKind::Halt,
    });
    let mut func = builder.finish();
    optimize_function(&mut func, OptLevel::O2);

    let interp = SmirInterpreter::new();
    interp.execute_block(&mut ctx, &mut memory, &func.blocks[0]);

    assert_eq!(
        ctx.read_arch_reg(ArchReg::Hexagon(HexagonReg::Usr)) & 1,
        1,
        "optimized SatN must still set USR:OVF even though its data result is dead",
    );
}
#[test]
fn clmul_64x64_produces_exact_128_bit_polynomial_product() {
    assert_eq!(run_clmul64(1, u64::MAX, false, (0, 0)), (u64::MAX, 0));
    assert_eq!(
        run_clmul64(0xFEDC_BA98_7654_3210, 0x0123_4567_89AB_CDEF, false, (0, 0),),
        (0x40A0_7898_28C8_10F0, 0x00E0_38D8_6888_50B0)
    );
    assert_eq!(
        run_clmul64(u64::MAX, u64::MAX, false, (0, 0)),
        (0x5555_5555_5555_5555, 0x5555_5555_5555_5555)
    );
    assert_eq!(
        run_clmul64(
            0xFEDC_BA98_7654_3210,
            0x0123_4567_89AB_CDEF,
            true,
            (u64::MAX, 0xA5A5_A5A5_A5A5_A5A5),
        ),
        (0xBF5F_8767_D737_EF0F, 0xA545_9D7D_CD2D_F515)
    );
}
#[test]
fn crc32c_primitive_matches_castagnoli_known_answers_and_widths() {
    assert_eq!(run_crc32c(0, 0, OpWidth::W8), 0);
    assert_eq!(run_crc32c(u64::MAX, 0x31, OpWidth::W8), 0x6F0A_661C);
    assert_eq!(
        run_crc32c(u64::MAX, 0x3837_3635_3433_3231, OpWidth::W64),
        0x9F78_7F65
    );
    assert_eq!(run_crc32c(0x9F78_7F65, 0x39, OpWidth::W8), 0x1CF9_6D7C);
    // Complementing the raw state yields the standard CRC-32C check value
    // E3069283 for ASCII "123456789".
    assert_eq!(
        !run_crc32c(0x9F78_7F65, 0x39, OpWidth::W8) as u32,
        0xE306_9283
    );
    assert_eq!(run_crc32c(0x1234_5678, 0xABCD, OpWidth::W16), 0xAAE3_2043);
    assert_eq!(
        run_crc32c(0x89AB_CDEF, 0x0123_4567, OpWidth::W32),
        0x796A_B9A9
    );
    assert_eq!(
        run_crc32c(0xFFFF_FFFF_DEAD_BEEF, 0x0123_4567_89AB_CDEF, OpWidth::W64),
        0x3AB0_1437
    );
}
#[test]
fn test_clmul_pmpyw_and_vpmpyh() {
    // pmpyw: carry-less 32x32 -> 64; 1 * x = x (identity), no high bits.
    assert_eq!(
        run_clmul(1, 0x1234_5678, 32, 1, false, (0, 0)),
        (0x1234_5678, 0)
    );
    // x<<1 via b=2: shift, still carry-less.
    assert_eq!(
        run_clmul(0x1234_5678, 2, 32, 1, false, (0, 0)),
        (0x2468_ACF0, 0)
    );
    // High word appears when products exceed 32 bits.
    // 0x80000000 * 0x80000000 carry-less = bit62 set -> hi = 0x40000000.
    assert_eq!(
        run_clmul(0x8000_0000, 0x8000_0000, 32, 1, false, (0, 0)),
        (0, 0x4000_0000)
    );
    // _acc XORs into the existing pair.
    let base = run_clmul(0x1234_5678, 2, 32, 1, false, (0, 0));
    assert_eq!(
        run_clmul(0x1234_5678, 2, 32, 1, true, (0xAAAA_AAAA, 0x5555_5555)),
        (base.0 ^ 0xAAAA_AAAA, base.1 ^ 0x5555_5555)
    );

    // vpmpyh: two independent 16x16 carry-less products, interleaved.
    // lane0: 0xffff * 0x0002 ; lane1: 0x0001 * 0x0003.
    // Build inputs: a.h0=0xffff,a.h1=0x0001 ; b.h0=0x0002,b.h1=0x0003.
    let a = 0x0001_ffffu32;
    let b = 0x0003_0002u32;
    // lane0 = clmul(0xffff,2,16) = 0x1_fffe (carry-less: x<<1).
    // lane1 = clmul(1,3,16) = 0x0003.
    // dst.h0 = lane0.lo = 0xfffe, dst.h1 = lane1.lo = 0x0003.
    // hi.h0  = lane0.hi = 0x0001, hi.h1  = lane1.hi = 0x0000.
    assert_eq!(
        run_clmul(a, b, 16, 2, false, (0, 0)),
        (0x0003_fffe, 0x0000_0001)
    );
}
#[test]
fn test_cmpy_w128_sat_worst_case() {
    // Worst case: all words = 0x80000000 (= i32::MIN). cmpyrw is SUB (add=false,
    // w=0,0,1,1): term0 = w0*w1, term1 = w2*w3, acc = term0 - term1 = 0.
    // For the saturation extreme use the ADD form (cmpyrwc, add=true):
    //   acc = (MIN*MIN) + (MIN*MIN) = 2 * 2^62 = 2^63; >>31 = 2^32 = 0x1_0000_0000
    //   -> sat to i32::MAX with OVF.
    let min = 0x8000_0000u32 as i32; // -2^31
    assert_eq!(min as i64 * min as i64, 1i64 << 62);
    let rss = 0x8000_0000_8000_0000u64; // both words = i32::MIN
    let rtt = 0x8000_0000_8000_0000u64;
    assert_eq!(
        run_wcmpy(rss, rtt, (0, 0, 1, 1), true, false),
        (0x7FFF_FFFF, true)
    );

    // Real part (cmpyrw): SUB of identical terms -> 0, no saturation.
    assert_eq!(run_wcmpy(rss, rtt, (0, 0, 1, 1), false, false), (0, false));

    // Small in-range value: Rss.w = (3, 0), Rtt.w = (5, 0); cmpyiw = ADD,
    // w=0,1,1,0: term0 = w0*w1 = 3*0 = 0; term1 = w2*w3 = 0*5 = 0 -> 0.
    let rss2 = 0x0000_0000_0000_0003u64; // w0=3, w1(=w of rss[1])=0
    let rtt2 = 0x0000_0000_0000_0005u64;
    assert_eq!(run_wcmpy(rss2, rtt2, (0, 1, 1, 0), true, false), (0, false));

    // :rnd adds 0x40000000 before the >>31. Pick acc=0 so result = 0x40000000>>31 = 0.
    assert_eq!(run_wcmpy(0, 0, (0, 0, 1, 1), true, true), (0, false));
}
#[test]
fn test_sat_orig_shl_sweep_and_special() {
    let srcs: [u32; 7] = [
        0x0000_0001,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        0x4000_0000,
        0x0000_0000,
        0x1234_5678,
    ];
    for &src in &srcs {
        for sh in -40i32..=40 {
            for &right in &[false, true] {
                let got = run_sat_orig_shl(src, sh, right);
                // sh in [-40,40] round-trips through sxtn7 unchanged.
                let want = ref_sat_orig_shl(src, sh, right);
                assert_eq!(
                    got, want,
                    "src={src:#x} sh={sh} right={right}: got {got:?} want {want:?}"
                );
            }
        }
    }
    // Special case: orig>0 && shifted==0 -> INT_MAX + OVF.
    // asl with a positive small value shifted left by 32 (sh masked to 0..63):
    // sh=32 -> orig<<32 truncated... but a is i64 so orig<<32 != 0; instead use
    // the documented case: positive orig, shift result 0 only via amount that
    // produces a==0 — i.e. a left shift of a positive value can't be 0 unless
    // orig is 0. The INT_MAX-from-0 path triggers for asr with negative count
    // where (orig << k) overflows i64 to exactly 0 is impossible; the realistic
    // trigger is the sign-flip path, swept above. Confirm a sign-flip directly:
    // 0x4000_0000 (positive) << 1 = 0x8000_0000 -> sign flips negative -> sat to
    // INT_MAX + OVF.
    assert_eq!(run_sat_orig_shl(0x4000_0000, 1, false), (0x7FFF_FFFF, true));
    // Negative value left-shifted past sign: 0x8000_0000 (INT_MIN) << 1 overflows
    // to 0 in 32 bits but i64 keeps -2^32 (negative) -> stays negative, sat to
    // INT_MIN + OVF.
    assert_eq!(run_sat_orig_shl(0x8000_0000, 1, false), (0x8000_0000, true));
}
