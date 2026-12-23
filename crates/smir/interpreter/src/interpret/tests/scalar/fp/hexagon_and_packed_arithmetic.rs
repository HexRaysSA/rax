use super::*;

#[test]
fn smir_x86_scalar_shifts_apply_the_operand_count_mask() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let initial_flags = 0x2 | 0x8D5;

    for (op, initial) in [
        (
            OpKind::Shl {
                dst: rax,
                src: rax,
                amount: SrcOperand::Imm(32),
                width: OpWidth::W8,
                flags: FlagUpdate::All,
            },
            0xA5A5_A5A5_A5A5_A581,
        ),
        (
            OpKind::Shr {
                dst: rax,
                src: rax,
                amount: SrcOperand::Reg(VReg::Arch(ArchReg::X86(X86Reg::Rcx))),
                width: OpWidth::W16,
                flags: FlagUpdate::All,
            },
            0xA5A5_A5A5_A5A5_8001,
        ),
        (
            OpKind::Sar {
                dst: rax,
                src: rax,
                amount: SrcOperand::Imm(32),
                width: OpWidth::W32,
                flags: FlagUpdate::All,
            },
            0x8000_0000,
        ),
    ] {
        let (value, flags) = exec_x86_rax_op(op, initial, 32, initial_flags);
        assert_eq!(
            value, initial,
            "masked count zero must preserve the operand"
        );
        assert_eq!(
            flags & 0x8D5,
            initial_flags & 0x8D5,
            "masked count zero must preserve every status flag"
        );
    }
}
/// Pins a few known (input -> Rd, Pe) pairs for the reciprocal / inverse-sqrt
/// seed + fixup family. The expected values were derived directly from the
/// reference sem (`crates/isa/hexagon/model/src/fp/reciprocal.rs`:
/// `sf_recipa`/`sf_invsqrta`/`sf_recip_common`/`sf_invsqrt_common`), which is
/// what the full diff harness (`tests/suites/smir/lift/hexagon.rs`) compares against.
#[test]
fn smir_hex_fp_recip_eval_matches_sem() {
    use HexFpRecipKind::*;

    // ---- sfrecipa normal seed path (no scalbn adjust, Pe = 0) ----
    // recipa(_, 2.0): idx=0, mant=(0xfe<<15)|1, exp=125 -> 0x3eff0001.
    assert_eq!(
        hex_fp_recip_eval(SfRecipa, 0x3f80_0000, 0x4000_0000),
        (0x3eff_0001, 0x00)
    );
    // recipa(_, 4.0): idx=0, exp=124 -> 0x3e7f0001.
    assert_eq!(
        hex_fp_recip_eval(SfRecipa, 0x3f80_0000, 0x4080_0000),
        (0x3e7f_0001, 0x00)
    );
    // ---- sfrecipa special cases (Pe = 0) ----
    // Rt == 0 (divide-by-zero) -> the common sets RdV = float32_one (the seed
    // result for the special cases; the actual inf/zero lands in RsV/RtV for
    // the fixup ops). So sfrecipa's Rd = 1.0, Pe = 0.
    assert_eq!(
        hex_fp_recip_eval(SfRecipa, 0x4040_0000 /*3.0*/, 0x0000_0000),
        (0x3f80_0000, 0x00)
    );
    // Either NaN -> default all-ones NaN.
    assert_eq!(
        hex_fp_recip_eval(SfRecipa, 0x7fc0_0000, 0x3f80_0000),
        (0xffff_ffff, 0x00)
    );

    // ---- sfinvsqrta normal seed path (Rt ignored, Pe = 0) ----
    // invsqrta(4.0): idx=64, mant=0xfe<<15, exp=125 -> 0x3eff0000.
    assert_eq!(
        hex_fp_recip_eval(SfInvSqrtA, 0x4080_0000, 0),
        (0x3eff_0000, 0x00)
    );
    // invsqrta(1.0): idx=64, exp=126 -> 0x3f7f0000.
    assert_eq!(
        hex_fp_recip_eval(SfInvSqrtA, 0x3f80_0000, 0),
        (0x3f7f_0000, 0x00)
    );
    // ---- sfinvsqrta extreme-exponent path: Rs=2^-110 (raw exp 17 <= 24) ----
    // scalbn(+64) -> 0x28800000; idx=64, exp=149 -> 0x4aff0000, Pe = 0xe0.
    assert_eq!(
        hex_fp_recip_eval(SfInvSqrtA, 0x0880_0000, 0),
        (0x4aff_0000, 0xe0)
    );
    // invsqrta(-1.0): negative non-zero -> default NaN, Pe = 0.
    assert_eq!(
        hex_fp_recip_eval(SfInvSqrtA, 0xbf80_0000, 0),
        (0xffff_ffff, 0x00)
    );

    // ---- fixup ops return the (possibly adjusted) operand, no Pe ----
    // sffixupn/d on a no-adjust normal pair returns the operands unchanged.
    assert_eq!(
        hex_fp_recip_eval(SfFixupN, 0x3f80_0000, 0x4000_0000),
        (0x3f80_0000, 0x00)
    );
    assert_eq!(
        hex_fp_recip_eval(SfFixupD, 0x3f80_0000, 0x4000_0000),
        (0x4000_0000, 0x00)
    );
    // sffixupr on Rs=2^-110 returns the scalbn(+64)-adjusted radicand.
    assert_eq!(
        hex_fp_recip_eval(SfFixupR, 0x0880_0000, 0),
        (0x2880_0000, 0x00)
    );
}
#[test]
fn smir_hex_fp_eval_matches_sem() {
    use HexFpOp::*;
    let f32b = |x: f32| x.to_bits() as u64;
    let f64b = |x: f64| x.to_bits();

    // ---- compares -> predicate byte ----
    assert_eq!(hex_fp_eval(SfCmpEq, f32b(1.0), f32b(1.0)), 0xff);
    assert_eq!(hex_fp_eval(SfCmpEq, f32b(1.0), f32b(2.0)), 0x00);
    assert_eq!(hex_fp_eval(SfCmpGt, f32b(2.0), f32b(1.0)), 0xff);
    assert_eq!(hex_fp_eval(SfCmpGe, f32b(1.0), f32b(1.0)), 0xff);
    // NaN -> unordered: eq/gt/ge false, uo true.
    let snan32 = 0x7f80_0001u64; // signaling NaN
    assert_eq!(hex_fp_eval(SfCmpEq, snan32, f32b(1.0)), 0x00);
    assert_eq!(hex_fp_eval(SfCmpUo, snan32, f32b(1.0)), 0xff);
    assert_eq!(hex_fp_eval(DfCmpGt, f64b(3.0), f64b(2.0)), 0xff);
    assert_eq!(hex_fp_eval(DfCmpUo, f64::NAN.to_bits(), f64b(0.0)), 0xff);

    // ---- classify: mask bit by category (0=zero,1=normal,2=sub,3=inf,4=nan) ----
    assert_eq!(hex_fp_eval(SfClass, f32b(0.0), 1 << 0), 0xff); // zero
    assert_eq!(hex_fp_eval(SfClass, f32b(1.5), 1 << 1), 0xff); // normal
    assert_eq!(
        hex_fp_eval(SfClass, f32::INFINITY.to_bits() as u64, 1 << 3),
        0xff
    );
    assert_eq!(hex_fp_eval(SfClass, snan32, 1 << 4), 0xff); // nan
    assert_eq!(hex_fp_eval(SfClass, f32b(1.5), 1 << 0), 0x00); // normal !zero
    assert_eq!(hex_fp_eval(DfClass, f64b(0.0), 1 << 0), 0xff);

    // ---- min / max with signed-zero tie + NaN ----
    assert_eq!(hex_fp_eval(SfMax, f32b(1.0), f32b(2.0)), f32b(2.0));
    assert_eq!(hex_fp_eval(SfMin, f32b(1.0), f32b(2.0)), f32b(1.0));
    // max(+0,-0) = +0 ; min(+0,-0) = -0
    assert_eq!(hex_fp_eval(SfMax, f32b(0.0), f32b(-0.0)), f32b(0.0));
    assert_eq!(hex_fp_eval(SfMin, f32b(0.0), f32b(-0.0)), f32b(-0.0));
    // one quiet NaN -> the number (no canonicalisation).
    let qnan32 = 0x7fc0_0000u64;
    assert_eq!(hex_fp_eval(SfMax, qnan32, f32b(3.0)), f32b(3.0));
    // both NaN -> default all-ones.
    assert_eq!(hex_fp_eval(SfMax, qnan32, qnan32), 0xFFFF_FFFF);
    assert_eq!(hex_fp_eval(DfMax, f64b(1.0), f64b(2.0)), f64b(2.0));

    // ---- arithmetic, native round + default-NaN ----
    assert_eq!(hex_fp_eval(SfAdd, f32b(1.0), f32b(2.0)), f32b(3.0));
    assert_eq!(hex_fp_eval(SfSub, f32b(5.0), f32b(2.0)), f32b(3.0));
    assert_eq!(hex_fp_eval(SfMpy, f32b(3.0), f32b(4.0)), f32b(12.0));
    assert_eq!(hex_fp_eval(DfAdd, f64b(1.0), f64b(2.0)), f64b(3.0));
    assert_eq!(hex_fp_eval(DfSub, f64b(5.0), f64b(2.0)), f64b(3.0));
    // inf - inf -> default NaN
    assert_eq!(
        hex_fp_eval(
            SfSub,
            f32::INFINITY.to_bits() as u64,
            f32::INFINITY.to_bits() as u64
        ),
        0xFFFF_FFFF
    );

    // ---- conversions ----
    assert_eq!(hex_fp_eval(ConvSf2Df, f32b(2.5), 0), f64b(2.5));
    assert_eq!(hex_fp_eval(ConvDf2Sf, f64b(2.5), 0), f32b(2.5));
    assert_eq!(hex_fp_eval(ConvW2Sf, (-3i32) as u32 as u64, 0), f32b(-3.0));
    assert_eq!(hex_fp_eval(ConvUw2Sf, 3u64, 0), f32b(3.0));
    assert_eq!(hex_fp_eval(ConvW2Df, (-3i32) as u32 as u64, 0), f64b(-3.0));
    // sf -> signed int (round-to-nearest-even): 2.5 -> 2 ; 3.5 -> 4
    assert_eq!(hex_fp_eval(ConvSf2W, f32b(2.5), 0), 2);
    assert_eq!(hex_fp_eval(ConvSf2W, f32b(3.5), 0), 4);
    assert_eq!(hex_fp_eval(ConvSf2WChop, f32b(2.9), 0), 2);
    // NaN -> -1 (signed) ; saturate max (unsigned)
    assert_eq!(hex_fp_eval(ConvSf2W, snan32, 0), 0xFFFF_FFFF);
    assert_eq!(hex_fp_eval(ConvSf2Uw, snan32, 0), 0xFFFF_FFFF);
    // negative -> unsigned saturates to 0
    assert_eq!(hex_fp_eval(ConvSf2Uw, f32b(-1.0), 0), 0);
    // out-of-range signed saturates to i32::MAX
    assert_eq!(hex_fp_eval(ConvSf2W, f32b(1e30), 0), i32::MAX as u32 as u64);
    assert_eq!(hex_fp_eval(ConvDf2D, f64b(123.0), 0), 123);

    // ---- fused multiply-add (single rounding) ----
    // 2*3 + 4 = 10 ; 4 - 2*3 = -2
    assert_eq!(
        hex_sf_fma(f32b(2.0) as u32, f32b(3.0) as u32, f32b(4.0) as u32, false),
        f32b(10.0) as u32
    );
    assert_eq!(
        hex_sf_fma(f32b(2.0) as u32, f32b(3.0) as u32, f32b(4.0) as u32, true),
        f32b(-2.0) as u32
    );
    // NaN accumulator -> canonical all-ones.
    assert_eq!(
        hex_sf_fma(f32b(2.0) as u32, f32b(3.0) as u32, snan32 as u32, false),
        0xFFFF_FFFF
    );
    // 0 * inf -> NaN -> canonical.
    assert_eq!(
        hex_sf_fma(
            f32b(0.0) as u32,
            f32::INFINITY.to_bits(),
            f32b(1.0) as u32,
            false
        ),
        0xFFFF_FFFF
    );
}
#[test]
fn lifted_scalar_vector_movq_executes_aliasing_upper_state_memory_and_faults_exactly() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let flags_before = 0xCD7;
    let mut memory = FlatMemory::new(0x400);
    let mut ctx = SmirContext::new_x86_64();
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Legacy load clears bits 127:64 and preserves backing state above bit
    // 127. A same-register source must be captured before that clear.
    let legacy_dst = [0xAAAA_AAAA_AAAA_AAAAu64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = legacy_dst;
        x86.xmm[1][0] = 0x0123_4567_89AB_CDEF;
    }
    execute_lifted_x86(&[0xF3, 0x0F, 0x7E, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0][0], 0x0123_4567_89AB_CDEF);
        assert_eq!(x86.xmm[0][1], 0);
        assert_eq!(&x86.xmm[0][2..], &legacy_dst[2..]);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = legacy_dst;
        x86.xmm[0][0] = 0x8877_6655_4433_2211;
    }
    execute_lifted_x86(&[0xF3, 0x0F, 0x7E, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0][0], 0x8877_6655_4433_2211);
        assert_eq!(x86.xmm[0][1], 0);
        assert_eq!(&x86.xmm[0][2..], &legacy_dst[2..]);
    }

    // Legacy store-to-register has the same destination upper-state rule.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0][0] = 0xDEAD_BEEF_CAFE_BABE;
        x86.xmm[1] = legacy_dst;
    }
    execute_lifted_x86(&[0x66, 0x0F, 0xD6, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(x86.xmm[1][1], 0);
        assert_eq!(&x86.xmm[1][2..], &legacy_dst[2..]);
    }

    // VEX load and store-to-register clear all state above the low qword.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [u64::MAX; 16];
        x86.xmm[1][0] = 0x1111_2222_3333_4444;
    }
    execute_lifted_x86(&[0xC5, 0xFA, 0x7E, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0][0], 0x1111_2222_3333_4444);
        assert!(x86.xmm[0][1..].iter().all(|word| *word == 0));
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0][0] = 0x5555_6666_7777_8888;
        x86.xmm[1] = [u64::MAX; 16];
    }
    execute_lifted_x86(&[0xC5, 0xF9, 0xD6, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x5555_6666_7777_8888);
        assert!(x86.xmm[1][1..].iter().all(|word| *word == 0));
    }

    // EVEX high-register load and compressed disp8*N store use N=8 bytes.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = [u64::MAX; 16];
        x86.xmm[18][0] = 0x9999_AAAA_BBBB_CCCC;
    }
    execute_lifted_x86(&[0x62, 0xA1, 0xFE, 0x08, 0x7E, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[17][0], 0x9999_AAAA_BBBB_CCCC);
        assert!(x86.xmm[17][1..].iter().all(|word| *word == 0));
    }
    memory.write(0x180, &[0xA5; 16]).unwrap();
    ctx.write_vreg(rax, 0x100);
    execute_lifted_x86(
        &[0x62, 0xF1, 0xFD, 0x08, 0xD6, 0x40, 0x10],
        &mut ctx,
        &mut memory,
    );
    let mut stored = [0u8; 16];
    memory.read(0x180, &mut stored).unwrap();
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&stored[..8], &x86.xmm[0][0].to_le_bytes());
    }
    assert_eq!(&stored[8..], &[0xA5; 8]);

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);

    // A faulting load must not perform any part of its destination write.
    let fault_sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = fault_sentinel;
    }
    ctx.write_vreg(rax, 0x1000);
    let exit = execute_lifted_x86(&[0xC5, 0xFA, 0x7E, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], fault_sentinel);
    }
}
#[test]
fn lifted_horizontal_integer_family_executes_ordering_wrapping_saturation_and_faults() {
    fn seeded(bytes: &[u8], fill: u64) -> VecValue {
        let mut value = [fill; 16];
        for (index, chunk) in bytes.chunks_exact(8).enumerate() {
            value[index] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        value
    }

    fn bytes(value: &VecValue, len: usize) -> Vec<u8> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(len)
            .collect()
    }

    fn reference(
        first: &[u8],
        second: &[u8],
        elem_bytes: usize,
        subtract: bool,
        saturating: bool,
    ) -> Vec<u8> {
        let bits = elem_bytes * 8;
        let mask = (1u64 << bits) - 1;
        let block_lanes = usize::min(16, first.len()) / elem_bytes;
        let lanes = first.len() / elem_bytes;
        let read = |source: &[u8], lane: usize| -> u64 {
            let at = lane * elem_bytes;
            match elem_bytes {
                2 => u64::from(u16::from_le_bytes(source[at..at + 2].try_into().unwrap())),
                4 => u64::from(u32::from_le_bytes(source[at..at + 4].try_into().unwrap())),
                _ => unreachable!(),
            }
        };
        let calculate = |a: u64, b: u64| -> u64 {
            if saturating {
                let shift = 64 - bits;
                let lhs = ((a << shift) as i64) >> shift;
                let rhs = ((b << shift) as i64) >> shift;
                let value = if subtract { lhs - rhs } else { lhs + rhs };
                value.clamp(-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1) as u64 & mask
            } else if subtract {
                a.wrapping_sub(b) & mask
            } else {
                a.wrapping_add(b) & mask
            }
        };
        let mut result = vec![0; first.len()];
        let mut write = |lane: usize, value: u64| {
            let at = lane * elem_bytes;
            result[at..at + elem_bytes].copy_from_slice(&value.to_le_bytes()[..elem_bytes]);
        };
        for block_base in (0..lanes).step_by(block_lanes) {
            let half = block_lanes / 2;
            for pair in 0..half {
                let lhs = block_base + pair * 2;
                write(
                    block_base + pair,
                    calculate(read(first, lhs), read(first, lhs + 1)),
                );
                write(
                    block_base + half + pair,
                    calculate(read(second, lhs), read(second, lhs + 1)),
                );
            }
        }
        result
    }

    let words1 = [
        30_000i16,
        10_000,
        i16::MAX,
        1,
        i16::MIN,
        -1,
        200,
        -300,
        12_000,
        -15_000,
        20_000,
        20_000,
        -20_000,
        -20_000,
        1234,
        4321,
    ];
    let words2 = [
        -30_000i16,
        -10_000,
        i16::MIN,
        1,
        i16::MAX,
        -1,
        -200,
        300,
        -12_000,
        15_000,
        25_000,
        25_000,
        -25_000,
        -25_000,
        -1234,
        -4321,
    ];
    let dwords1 = [
        2_000_000_000i32,
        1_000_000_000,
        i32::MAX,
        1,
        i32::MIN,
        -1,
        123_456,
        -654_321,
    ];
    let dwords2 = [
        -2_000_000_000i32,
        -1_000_000_000,
        i32::MIN,
        1,
        i32::MAX,
        -1,
        -123_456,
        654_321,
    ];
    let words1_bytes = words1
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let words2_bytes = words2
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let dwords1_bytes = dwords1
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let dwords2_bytes = dwords2
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    for (opcode, first, second, elem_bytes, subtract, saturating) in [
        (
            0x01,
            words1_bytes.as_slice(),
            words2_bytes.as_slice(),
            2,
            false,
            false,
        ),
        (
            0x02,
            dwords1_bytes.as_slice(),
            dwords2_bytes.as_slice(),
            4,
            false,
            false,
        ),
        (
            0x03,
            words1_bytes.as_slice(),
            words2_bytes.as_slice(),
            2,
            false,
            true,
        ),
        (
            0x05,
            words1_bytes.as_slice(),
            words2_bytes.as_slice(),
            2,
            true,
            false,
        ),
        (
            0x06,
            dwords1_bytes.as_slice(),
            dwords2_bytes.as_slice(),
            4,
            true,
            false,
        ),
        (
            0x07,
            words1_bytes.as_slice(),
            words2_bytes.as_slice(),
            2,
            true,
            true,
        ),
    ] {
        let mmx_first = u64::from_le_bytes(first[..8].try_into().unwrap());
        let mmx_second = u64::from_le_bytes(second[..8].try_into().unwrap());
        let mmx_expected = u64::from_le_bytes(
            reference(&first[..8], &second[..8], elem_bytes, subtract, saturating)
                .try_into()
                .unwrap(),
        );
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.mm[0] = mmx_first;
            x86.mm[1] = mmx_second;
            x86.x87.tag_word = 0xFFFF;
            x86.x87.status_word = 3 << 11;
        }
        execute_lifted_x86(&[0x0F, 0x38, opcode, 0xC1], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                x86.mm[0], mmx_expected,
                "MMX horizontal opcode {opcode:02X}"
            );
            assert_eq!(x86.x87.tag_word, 0);
            assert_eq!(x86.x87.status_word & 0x3800, 3 << 11);
        }

        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = seeded(&first[..16], upper);
            x86.xmm[1] = seeded(&second[..16], 0);
        }
        execute_lifted_x86(&[0x66, 0x0F, 0x38, opcode, 0xC1], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                bytes(&x86.xmm[0], 16),
                reference(
                    &first[..16],
                    &second[..16],
                    elem_bytes,
                    subtract,
                    saturating,
                ),
                "legacy horizontal opcode {opcode:02X}",
            );
            assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
        }

        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = [u64::MAX; 16];
            x86.xmm[1] = seeded(first, 0);
            x86.xmm[2] = seeded(second, 0);
        }
        execute_lifted_x86(&[0xC4, 0xE2, 0x75, opcode, 0xC2], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                bytes(&x86.xmm[0], 32),
                reference(first, second, elem_bytes, subtract, saturating),
                "VEX horizontal opcode {opcode:02X}",
            );
            assert!(x86.xmm[0][4..].iter().all(|word| *word == 0));
        }
    }

    // Destructive same-register legacy operands are read before any result
    // lane is merged back into the destination.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = seeded(&words1_bytes[..16], upper);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x01, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 16),
            reference(&words1_bytes[..16], &words1_bytes[..16], 2, false, false,)
        );
    }

    // The destructive MMX alias reads both source operands before the
    // packed result replaces MM0.
    let mmx_alias = u64::from_le_bytes(words1_bytes[..8].try_into().unwrap());
    let mmx_alias_expected = u64::from_le_bytes(
        reference(&words1_bytes[..8], &words1_bytes[..8], 2, false, false)
            .try_into()
            .unwrap(),
    );
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = mmx_alias;
    }
    execute_lifted_x86(&[0x0F, 0x38, 0x01, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], mmx_alias_expected);
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    memory.write(0x101, &words2_bytes).unwrap();
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let misaligned = execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x03, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    // The MMX source is an unaligned m64. Its complete load precedes the
    // destructive destination write and the x87-to-MMX state transition.
    memory.write(0x181, &words2_bytes[..8]).unwrap();
    ctx.write_vreg(rax, 0x180);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = u64::from_le_bytes(words1_bytes[..8].try_into().unwrap());
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0x38, 0x07, 0x40, 0x01], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.mm[0],
            u64::from_le_bytes(
                reference(&words1_bytes[..8], &words2_bytes[..8], 2, true, true)
                    .try_into()
                    .unwrap()
            )
        );
        assert_eq!(x86.x87.tag_word, 0);
    }

    ctx.write_vreg(rax, 0x3FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0xDEAD_BEEF_CAFE_BABE;
        x86.x87.tag_word = 0xFFFF;
    }
    let mmx_fault = execute_lifted_x86(&[0x0F, 0x38, 0x01, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        mmx_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
    }

    // Type-4 alignment applies only to legacy SSE; VEX.256 accepts the
    // same unaligned address and consumes the complete 32-byte operand.
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = seeded(&words1_bytes, 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x01, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 32),
            reference(&words1_bytes, &words2_bytes, 2, false, false)
        );
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    ctx.write_vreg(rax, 0x3F0);
    let fault = execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x06, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }
}
#[test]
fn lifted_psign_family_executes_wrapping_control_aliases_and_faults() {
    fn seeded(bytes: &[u8], fill: u64) -> VecValue {
        let mut value = [fill; 16];
        for (index, chunk) in bytes.chunks_exact(8).enumerate() {
            value[index] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        value
    }

    fn bytes(value: &VecValue, len: usize) -> Vec<u8> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(len)
            .collect()
    }

    fn reference(value: &[u8], control: &[u8], elem_bytes: usize) -> Vec<u8> {
        let bits = elem_bytes * 8;
        let mask = (1u64 << bits) - 1;
        value
            .chunks_exact(elem_bytes)
            .zip(control.chunks_exact(elem_bytes))
            .flat_map(|(value, control)| {
                let read = |bytes: &[u8]| -> u64 {
                    match elem_bytes {
                        1 => u64::from(bytes[0]),
                        2 => u64::from(u16::from_le_bytes(bytes.try_into().unwrap())),
                        4 => u64::from(u32::from_le_bytes(bytes.try_into().unwrap())),
                        _ => unreachable!(),
                    }
                };
                let value = read(value);
                let control = read(control);
                let result = if control == 0 {
                    0
                } else if control & (1u64 << (bits - 1)) != 0 {
                    0u64.wrapping_sub(value) & mask
                } else {
                    value
                };
                result.to_le_bytes()[..elem_bytes].to_vec()
            })
            .collect()
    }

    let byte_values = [
        0x80u8, 0x7F, 0x01, 0xFF, 0x55, 0xAA, 0x00, 0x40, 0x81, 0x11, 0x22, 0x33, 0x44, 0x66, 0x77,
        0x88, 0x80, 0x7F, 0x01, 0xFF, 0x55, 0xAA, 0x00, 0x40, 0x81, 0x11, 0x22, 0x33, 0x44, 0x66,
        0x77, 0x88,
    ];
    let byte_controls = [
        0xFFu8, 0x80, 0x00, 0x01, 0x7F, 0xFE, 0x00, 0x02, 0x81, 0x00, 0x01, 0xFF, 0x7F, 0x80, 0x00,
        0x01, 0xFF, 0x80, 0x00, 0x01, 0x7F, 0xFE, 0x00, 0x02, 0x81, 0x00, 0x01, 0xFF, 0x7F, 0x80,
        0x00, 0x01,
    ];
    let word_values = [
        i16::MIN,
        i16::MAX,
        1,
        -1,
        0x1234,
        -0x2345,
        0,
        17,
        i16::MIN,
        i16::MAX,
        1,
        -1,
        0x3456,
        -0x4567,
        0,
        29,
    ];
    let word_controls = [
        -1i16,
        i16::MIN,
        0,
        1,
        i16::MAX,
        -2,
        0,
        2,
        -1,
        i16::MIN,
        0,
        1,
        i16::MAX,
        -2,
        0,
        2,
    ];
    let dword_values = [i32::MIN, i32::MAX, 1, -1, 0x1234_5678, -0x2345_678, 0, 37];
    let dword_controls = [-1i32, i32::MIN, 0, 1, i32::MAX, -2, 0, 2];
    let word_value_bytes = word_values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let word_control_bytes = word_controls
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let dword_value_bytes = dword_values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let dword_control_bytes = dword_controls
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let cases = [
        (
            0x08,
            1usize,
            byte_values.as_slice(),
            byte_controls.as_slice(),
        ),
        (
            0x09,
            2,
            word_value_bytes.as_slice(),
            word_control_bytes.as_slice(),
        ),
        (
            0x0A,
            4,
            dword_value_bytes.as_slice(),
            dword_control_bytes.as_slice(),
        ),
    ];

    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    for &(opcode, elem_bytes, value, control) in &cases {
        let value = &value[..8];
        let control = &control[..8];
        let expected =
            u64::from_le_bytes(reference(value, control, elem_bytes).try_into().unwrap());
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.mm[0] = u64::from_le_bytes(value.try_into().unwrap());
            x86.mm[1] = u64::from_le_bytes(control.try_into().unwrap());
            x86.x87.tag_word = 0xFFFF;
            x86.x87.status_word = 3 << 11;
        }
        execute_lifted_x86(&[0x0F, 0x38, opcode, 0xC1], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.mm[0], expected, "MMX opcode={opcode:02X}");
            assert_eq!(x86.x87.tag_word, 0);
            assert_eq!(x86.x87.status_word & 0x3800, 3 << 11);
        }
    }

    // The m64 control operand is unaligned and must be read completely
    // before either the destructive destination or x87/MMX state changes.
    let mmx_value = &byte_values[..8];
    let mmx_control = &byte_controls[..8];
    let mmx_expected = u64::from_le_bytes(reference(mmx_value, mmx_control, 1).try_into().unwrap());
    memory.write(0x81, mmx_control).unwrap();
    ctx.write_vreg(rax, 0x80);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = u64::from_le_bytes(mmx_value.try_into().unwrap());
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0x38, 0x08, 0x40, 0x01], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], mmx_expected);
        assert_eq!(x86.x87.tag_word, 0);
    }

    ctx.write_vreg(rax, 0x3FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0xDEAD_BEEF_CAFE_BABE;
        x86.x87.tag_word = 0xFFFF;
    }
    let mmx_fault = execute_lifted_x86(&[0x0F, 0x38, 0x08, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        mmx_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
    }

    for (opcode, elem_bytes, value, control) in cases {
        let expected = reference(value, control, elem_bytes);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = seeded(&value[..16], upper);
            x86.xmm[1] = seeded(&control[..16], 0);
        }
        execute_lifted_x86(&[0x66, 0x0F, 0x38, opcode, 0xC1], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(bytes(&x86.xmm[0], 16), expected[..16]);
            assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
        }

        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = sentinel;
            x86.xmm[1] = seeded(value, 0);
            x86.xmm[2] = seeded(control, 0);
        }
        execute_lifted_x86(&[0xC4, 0xE2, 0x75, opcode, 0xC2], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(bytes(&x86.xmm[0], 32), expected);
            assert!(x86.xmm[0][4..].iter().all(|word| *word == 0));
        }
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = seeded(&byte_values[..16], 0);
        x86.xmm[2] = seeded(&byte_controls[..16], 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x71, 0x08, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 16),
            reference(&byte_values[..16], &byte_controls[..16], 1)
        );
        assert!(x86.xmm[0][2..].iter().all(|word| *word == 0));
    }

    // Wrapping negation leaves each signed minimum unchanged.
    assert_eq!(
        reference(&dword_value_bytes, &dword_control_bytes, 4)[..4],
        i32::MIN.to_le_bytes()
    );

    // Legacy value/control alias: both roles must be captured before the
    // first result lane is merged into the architectural destination.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = seeded(&byte_values[..16], upper);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x08, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 16),
            reference(&byte_values[..16], &byte_values[..16], 1)
        );
    }

    // VEX destination aliases src1, then src2. Both inputs are reduced to
    // temporaries before the final architectural VAndNot write.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = seeded(&byte_values, 0);
        x86.xmm[2] = seeded(&byte_controls, 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x7D, 0x08, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 32),
            reference(&byte_values, &byte_controls, 1)
        );
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = seeded(&byte_controls, 0);
        x86.xmm[1] = seeded(&byte_values, 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x08, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 32),
            reference(&byte_values, &byte_controls, 1)
        );
    }

    memory.write(0x101, &byte_controls).unwrap();
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let misaligned = execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x08, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = seeded(&byte_values, 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x08, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 32),
            reference(&byte_values, &byte_controls, 1)
        );
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    ctx.write_vreg(rax, 0x3F0);
    let fault = execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x08, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }
}
#[test]
fn lifted_pavgb_pavgw_execute_rounded_unsigned_masks_alignment_and_faults() {
    fn packed_bytes(values: &[u8], fill: u64) -> VecValue {
        let mut out = [fill; 16];
        for (index, byte) in values.iter().copied().enumerate() {
            let shift = (index % 8) * 8;
            out[index / 8] = (out[index / 8] & !(0xFFu64 << shift)) | (u64::from(byte) << shift);
        }
        out
    }

    fn bytes(value: &VecValue, count: usize) -> Vec<u8> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count)
            .collect()
    }

    fn packed_words(values: &[u16], fill: u64) -> VecValue {
        let raw = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        packed_bytes(&raw, fill)
    }

    fn words(value: &VecValue, count: usize) -> Vec<u16> {
        bytes(value, count * 2)
            .chunks_exact(2)
            .map(|chunk| u16::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }

    let a8 = (0..64)
        .map(|lane| (lane * 37 + 0x7F) as u8)
        .collect::<Vec<_>>();
    let b8 = (0..64)
        .map(|lane| 0xFFu8.wrapping_sub((lane * 29) as u8))
        .collect::<Vec<_>>();
    let a16 = (0..32)
        .map(|lane| 0x8001u16.wrapping_add((lane as u16).wrapping_mul(0x1111)))
        .collect::<Vec<_>>();
    let b16 = (0..32)
        .map(|lane| 0xFFF1u16.wrapping_sub((lane as u16).wrapping_mul(0x0101)))
        .collect::<Vec<_>>();
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = packed_bytes(&a8[..16], upper);
        x86.xmm[1] = packed_bytes(&b8[..16], 0);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0xE0, 0xD1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[2], 16),
            a8[..16]
                .iter()
                .zip(&b8[..16])
                .map(|(a, b)| ((u16::from(*a) + u16::from(*b) + 1) >> 1) as u8)
                .collect::<Vec<_>>(),
        );
        assert!(x86.xmm[2][2..].iter().all(|word| *word == upper));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[4] = packed_words(&a16[..8], upper);
        x86.xmm[3] = packed_words(&b16[..8], 0);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0xE3, 0xE3], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            words(&x86.xmm[4], 8),
            a16[..8]
                .iter()
                .zip(&b16[..8])
                .map(|(a, b)| ((u32::from(*a) + u32::from(*b) + 1) >> 1) as u16)
                .collect::<Vec<_>>(),
        );
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[8] = [upper; 16];
        x86.xmm[9] = packed_bytes(&a8[..32], 0);
        x86.xmm[10] = packed_bytes(&b8[..32], 0);
    }
    execute_lifted_x86(&[0xC4, 0x41, 0x35, 0xE0, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[8], 32),
            a8[..32]
                .iter()
                .zip(&b8[..32])
                .map(|(a, b)| ((u16::from(*a) + u16::from(*b) + 1) >> 1) as u8)
                .collect::<Vec<_>>(),
        );
        assert!(x86.xmm[8][4..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[16] = [upper; 16];
        x86.xmm[17] = packed_words(&a16, 0);
        x86.xmm[18] = packed_words(&b16, 0);
        x86.k[1] = 0xA5A5_5A5A;
    }
    execute_lifted_x86(&[0x62, 0xA1, 0x75, 0x41, 0xE3, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let actual = words(&x86.xmm[16], 32);
        for lane in 0..32 {
            assert_eq!(
                actual[lane],
                if (0xA5A5_5A5Au64 >> lane) & 1 != 0 {
                    ((u32::from(a16[lane]) + u32::from(b16[lane]) + 1) >> 1) as u16
                } else {
                    0xA5A5
                },
            );
        }
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    memory.write(0xF0, &b8[..16]).unwrap();
    ctx.write_vreg(rax, 0xF0);
    ctx.write_vreg(k1, 0xFFFF);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [0; 16];
        x86.xmm[1] = packed_bytes(&a8, 0);
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF1, 0x75, 0x49, 0xE0, 0x00], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    ctx.write_vreg(k1, 1 << 16);
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF1, 0x75, 0x49, 0xE0, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }
    ctx.write_vreg(rax, 0xF1);
    let misaligned = execute_lifted_x86(&[0x66, 0x0F, 0xE3, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_dot_products_execute_masks_rounding_mxcsr_atomicity_and_faults() {
    fn vector_f32(values: &[u32], fill: u64) -> VecValue {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend(value.to_le_bytes());
        }
        let mut out = [fill; 16];
        for (word, chunk) in bytes.chunks_exact(8).enumerate() {
            out[word] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        out
    }
    fn vector_f64(values: &[u64], fill: u64) -> VecValue {
        let mut out = [fill; 16];
        for (lane, value) in values.iter().copied().enumerate() {
            out[lane] = value;
        }
        out
    }
    fn f32_lanes(value: &VecValue, count: usize) -> Vec<u32> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count * 4)
            .collect::<Vec<_>>()
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // DPPS performs the documented pairwise tree and broadcasts only to
    // low-mask-selected lanes. Legacy state above bit 127 is preserved.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vector_f32(
            &[
                1.0f32.to_bits(),
                2.0f32.to_bits(),
                3.0f32.to_bits(),
                4.0f32.to_bits(),
            ],
            upper,
        );
        x86.xmm[10] = vector_f32(
            &[
                10.0f32.to_bits(),
                20.0f32.to_bits(),
                30.0f32.to_bits(),
                40.0f32.to_bits(),
            ],
            0,
        );
    }
    execute_lifted_x86(
        &[0x66, 0x45, 0x0F, 0x3A, 0x40, 0xCA, 0xF1],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(f32_lanes(&x86.xmm[9], 4), vec![300.0f32.to_bits(), 0, 0, 0]);
        assert!(x86.xmm[9][2..].iter().all(|word| *word == upper));
    }

    // DPPD uses imm[5:4] for input selection and imm[1:0] for output.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vector_f64(&[1.5f64.to_bits(), 2.0f64.to_bits()], upper);
        x86.xmm[10] = vector_f64(&[2.0f64.to_bits(), 3.0f64.to_bits()], 0);
    }
    execute_lifted_x86(
        &[0x66, 0x45, 0x0F, 0x3A, 0x41, 0xCA, 0x33],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[9][..2], &[9.0f64.to_bits(), 9.0f64.to_bits()]);
        assert!(x86.xmm[9][2..].iter().all(|word| *word == upper));
    }

    // VDPPS.256 repeats the same primitive independently in each 128-bit
    // half and clears all state above bit 255.
    let first = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0].map(f32::to_bits);
    let second = [2.0f32, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0].map(f32::to_bits);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[10] = vector_f32(&second, 0);
        x86.xmm[11] = vector_f32(&first, 0);
    }
    execute_lifted_x86(&[0xC4, 0x43, 0x25, 0x40, 0xCA, 0xFF], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            f32_lanes(&x86.xmm[9], 8),
            [40.0f32; 4]
                .into_iter()
                .chain([200.0f32; 4])
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        );
        assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
    }

    // Each multiply is rounded before horizontal addition. This product is
    // just above an exact representable value: RN selects +2 ULP, RU +3 ULP.
    for (rc, expected) in [(0u32, 0x3F80_0002u32), (2, 0x3F80_0003)] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.mxcsr = (0x1F80 & !(3 << 13)) | (rc << 13);
            x86.xmm[9] = sentinel;
            x86.xmm[10] = vector_f32(&[0x3F80_0001, 0, 0, 0], 0);
            x86.xmm[11] = vector_f32(&[0x3F80_0001, 0, 0, 0], 0);
        }
        execute_lifted_x86(&[0xC4, 0x43, 0x21, 0x40, 0xCA, 0x11], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(f32_lanes(&x86.xmm[9], 1), vec![expected]);
            assert_ne!(x86.mxcsr & (1 << 5), 0, "inexact multiplication");
            assert!(x86.xmm[9][2..].iter().all(|word| *word == 0));
        }
    }

    // Input selection occurs before arithmetic and suppresses SNaN and
    // denormal-input exceptions for deselected lanes.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mxcsr = 0x1F80;
        x86.xmm[9] = vector_f32(&[0x7F80_0001, 1, 0, 0], upper);
        x86.xmm[10] = vector_f32(&[1.0f32.to_bits(), 1.0f32.to_bits(), 0, 0], 0);
    }
    execute_lifted_x86(
        &[0x66, 0x45, 0x0F, 0x3A, 0x40, 0xCA, 0x0F],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(f32_lanes(&x86.xmm[9], 4), vec![0; 4]);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }

    // With invalid masked, a selected SNaN is quieted with its payload and
    // sign preserved. A zero output mask does not suppress computation.
    for (imm, expected) in [(0x11u8, 0x7FC0_0123u32), (0x10, 0)] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.mxcsr = 0x1F80;
            x86.xmm[9] = sentinel;
            x86.xmm[10] = vector_f32(&[1.0f32.to_bits(), 0, 0, 0], 0);
            x86.xmm[11] = vector_f32(&[0x7F80_0123, 0, 0, 0], 0);
        }
        execute_lifted_x86(&[0xC4, 0x43, 0x21, 0x40, 0xCA, imm], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(f32_lanes(&x86.xmm[9], 1), vec![expected]);
            assert_ne!(x86.mxcsr & 1, 0);
        }
    }

    // DAZ converts selected denormals to signed zero without DE. Without
    // DAZ, exact denormal operands/results survive and DE becomes sticky.
    for (daz, expected, expect_de) in [(false, 1u32, true), (true, 0x0000_0000u32, false)] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.mxcsr = 0x1F80 | if daz { 1 << 6 } else { 0 };
            x86.xmm[9] = sentinel;
            x86.xmm[10] = vector_f32(&[1.0f32.to_bits(), 0, 0, 0], 0);
            x86.xmm[11] = vector_f32(&[1, 0, 0, 0], 0);
        }
        execute_lifted_x86(&[0xC4, 0x43, 0x21, 0x40, 0xCA, 0x11], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(f32_lanes(&x86.xmm[9], 1), vec![expected]);
            assert_eq!(x86.mxcsr & (1 << 1) != 0, expect_de);
        }
    }

    // An exact tiny product is retained with masked underflow and FTZ=0;
    // FTZ flushes it and sets UE+PE even though the pre-flush result is exact.
    for (ftz, expected, expected_status) in [
        (false, 0x0040_0000u32, 0u32),
        (true, 0u32, (1 << 4) | (1 << 5)),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.mxcsr = 0x1F80 | if ftz { 1 << 15 } else { 0 };
            x86.xmm[9] = sentinel;
            x86.xmm[10] = vector_f32(&[0.5f32.to_bits(), 0, 0, 0], 0);
            x86.xmm[11] = vector_f32(&[0x0080_0000, 0, 0, 0], 0);
        }
        execute_lifted_x86(&[0xC4, 0x43, 0x21, 0x40, 0xCA, 0x11], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(f32_lanes(&x86.xmm[9], 1), vec![expected]);
            assert_eq!(x86.mxcsr & ((1 << 4) | (1 << 5)), expected_status);
        }
    }

    // Selected SNaN, overflow, and exact tiny results all trap before any
    // architectural write when their corresponding exception is unmasked.
    for (mxcsr, first_lane, second_lane, expected_status) in [
        (0x1F80 & !(1 << 7), 0x7F80_0001, 1.0f32.to_bits(), 1),
        (0x1F80 & !(1 << 10), 0x7F7F_FFFF, 2.0f32.to_bits(), 1 << 3),
        (0x1F80 & !(1 << 11), 0x0080_0000, 0.5f32.to_bits(), 1 << 4),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.mxcsr = mxcsr;
            x86.xmm[9] = sentinel;
            x86.xmm[10] = vector_f32(&[second_lane, 0, 0, 0], 0);
            x86.xmm[11] = vector_f32(&[first_lane, 0, 0, 0], 0);
        }
        let exit = execute_lifted_x86(&[0xC4, 0x43, 0x21, 0x40, 0xCA, 0x11], &mut ctx, &mut memory);
        assert!(matches!(
            exit,
            BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
        ));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[9], sentinel);
            assert_ne!(x86.mxcsr & expected_status, 0);
        }
    }

    // VEX memory is unaligned-capable. Legacy alignment and VEX load faults
    // occur before dot-product status or destination writes.
    let memory_operand = [2.0f32, 3.0, 4.0, 5.0]
        .into_iter()
        .flat_map(|value| value.to_bits().to_le_bytes())
        .collect::<Vec<_>>();
    memory.write(0x101, &memory_operand).unwrap();
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mxcsr = 0x1F80;
        x86.xmm[9] = sentinel;
        x86.xmm[11] = vector_f32(&first[..4], 0);
    }
    execute_lifted_x86(
        &[0xC4, 0x63, 0x21, 0x40, 0x48, 0x01, 0xF1],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(f32_lanes(&x86.xmm[9], 1), vec![40.0f32.to_bits()]);
    }

    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
    }
    let misaligned = execute_lifted_x86(
        &[0x66, 0x44, 0x0F, 0x3A, 0x40, 0x08, 0xF1],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[9], sentinel);
    }

    ctx.write_vreg(rax, 0x3F8);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.mxcsr = 0x1F80;
    }
    let fault = execute_lifted_x86(&[0xC4, 0x63, 0x21, 0x40, 0x08, 0xF1], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[9], sentinel);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
