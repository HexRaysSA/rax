use super::*;

#[test]
fn x87_u128_integer_sqrt_satisfies_floor_invariant() {
    for value in 0u128..10_000 {
        let root = SmirInterpreter::x86_x87_integer_sqrt(value);
        assert!(root * root <= value, "{value}: lower bound");
        assert!((root + 1) * (root + 1) > value, "{value}: upper bound");
    }
    for value in [
        1u128 << 126,
        (1u128 << 127) - 1,
        1u128 << 127,
        u128::MAX - (1u128 << 64),
        u128::MAX,
    ] {
        let root = SmirInterpreter::x86_x87_integer_sqrt(value);
        assert!(root * root <= value, "{value}: lower bound");
        if root < u64::MAX as u128 {
            assert!((root + 1) * (root + 1) > value, "{value}: upper bound");
        } else {
            assert_eq!(root, u64::MAX as u128);
        }
    }
}
#[test]
fn x87_narrow_ieee_conversion_covers_rounding_boundaries_and_special_values() {
    fn raw(significand: u64, exponent_sign: u16) -> [u8; 10] {
        let mut value = [0u8; 10];
        value[..8].copy_from_slice(&significand.to_le_bytes());
        value[8..].copy_from_slice(&exponent_sign.to_le_bytes());
        value
    }
    let convert32 = |value: [u8; 10], rc| SmirInterpreter::x86_x87_to_ieee(&value, 8, 23, rc);

    for (name, value, expected_bits, invalid) in [
        (
            "exact normal",
            raw(0xC000_0000_0000_0000, 0x3FFF),
            0x3FC0_0000u64,
            false,
        ),
        ("negative zero", raw(0, 0x8000), 0x8000_0000, false),
        (
            "negative infinity",
            raw(0x8000_0000_0000_0000, 0xFFFF),
            0xFF80_0000,
            false,
        ),
        (
            "quiet NaN payload",
            raw(0xC123_4567_89AB_CDEF, 0x7FFF),
            0x7FC1_2345,
            false,
        ),
        (
            "signaling NaN payload",
            raw(0x8123_4567_89AB_CDEF, 0x7FFF),
            0x7FC1_2345,
            true,
        ),
        (
            "unsupported encoding",
            raw(0x4123_4567_89AB_CDEF, 0x4000),
            0xFFC0_0000,
            true,
        ),
    ] {
        let conversion = convert32(value, 0);
        assert_eq!(conversion.bits, expected_bits, "{name}");
        assert_eq!(conversion.invalid, invalid, "{name}: IE");
        assert!(!conversion.overflow, "{name}: OE");
        assert!(!conversion.underflow, "{name}: UE");
        assert!(!conversion.inexact, "{name}: PE");
        assert!(!conversion.rounded_up, "{name}: C1");
    }

    let half_ulp_above_one = raw(0x8000_0080_0000_0000, 0x3FFF);
    for (rc, bits, rounded_up) in [
        (0u16, 0x3F80_0000u64, false),
        (1, 0x3F80_0000, false),
        (2, 0x3F80_0001, true),
        (3, 0x3F80_0000, false),
    ] {
        let conversion = convert32(half_ulp_above_one, rc);
        assert_eq!(conversion.bits, bits, "RC={rc}");
        assert!(conversion.inexact, "RC={rc}: PE");
        assert_eq!(conversion.rounded_up, rounded_up, "RC={rc}: C1");
        assert!(!conversion.invalid, "RC={rc}: IE");
        assert!(!conversion.overflow, "RC={rc}: OE");
        assert!(!conversion.underflow, "RC={rc}: UE");
    }

    for (name, value, rc, bits, underflow, rounded_up) in [
        (
            "minimum subnormal exact",
            raw(0x8000_0000_0000_0000, 0x3F6A),
            0u16,
            0x0000_0001u64,
            false,
            false,
        ),
        (
            "half minimum subnormal nearest",
            raw(0x8000_0000_0000_0000, 0x3F69),
            0,
            0,
            true,
            false,
        ),
        (
            "half minimum subnormal upward",
            raw(0x8000_0000_0000_0000, 0x3F69),
            2,
            1,
            true,
            true,
        ),
        (
            "below minimum normal rounds normal",
            raw(0xFFFF_FF00_0000_0000, 0x3F80),
            0,
            0x0080_0000,
            true,
            true,
        ),
    ] {
        let conversion = convert32(value, rc);
        assert_eq!(conversion.bits, bits, "{name}");
        assert_eq!(conversion.underflow, underflow, "{name}: UE");
        assert_eq!(conversion.inexact, underflow, "{name}: PE");
        assert_eq!(conversion.rounded_up, rounded_up, "{name}: C1");
    }

    let overflow_threshold = raw(0xFFFF_FF80_0000_0000, 0x407E);
    let nearest = convert32(overflow_threshold, 0);
    assert_eq!(nearest.bits, 0x7F80_0000);
    assert!(nearest.overflow && nearest.inexact && nearest.rounded_up);
    let downward = convert32(overflow_threshold, 1);
    assert_eq!(downward.bits, 0x7F7F_FFFF);
    assert!(!downward.overflow && downward.inexact && !downward.rounded_up);

    let two_pow_128 = convert32(raw(0x8000_0000_0000_0000, 0x407F), 1);
    assert_eq!(two_pow_128.bits, 0x7F7F_FFFF);
    assert!(two_pow_128.overflow && two_pow_128.inexact && !two_pow_128.rounded_up);

    for (rc, bits, rounded_up) in [
        (0u16, 0xFF80_0000u64, true),
        (1, 0xFF80_0000, true),
        (2, 0xFF7F_FFFF, false),
        (3, 0xFF7F_FFFF, false),
    ] {
        let conversion = convert32(raw(0x8000_0000_0000_0000, 0xC07F), rc);
        assert_eq!(conversion.bits, bits, "negative overflow RC={rc}");
        assert!(conversion.overflow && conversion.inexact, "RC={rc}");
        assert_eq!(conversion.rounded_up, rounded_up, "RC={rc}: C1");
    }

    for (rc, bits, rounded_up) in [
        (0u16, 0x8000_0000u64, false),
        (1, 0x8000_0001, true),
        (2, 0x8000_0000, false),
        (3, 0x8000_0000, false),
    ] {
        let conversion = convert32(raw(0x8000_0000_0000_0000, 0xBF69), rc);
        assert_eq!(conversion.bits, bits, "negative underflow RC={rc}");
        assert!(conversion.underflow && conversion.inexact, "RC={rc}");
        assert_eq!(conversion.rounded_up, rounded_up, "RC={rc}: C1");
    }

    // Exercise the generic binary64 path at precision and range edges.
    let f64_half_ulp =
        SmirInterpreter::x86_x87_to_ieee(&raw(0x8000_0000_0000_0400, 0x3FFF), 11, 52, 2);
    assert_eq!(f64_half_ulp.bits, 0x3FF0_0000_0000_0001);
    assert!(f64_half_ulp.inexact && f64_half_ulp.rounded_up);
    let f64_min_sub =
        SmirInterpreter::x86_x87_to_ieee(&raw(0x8000_0000_0000_0000, 0x3BCD), 11, 52, 0);
    assert_eq!(f64_min_sub.bits, 1);
    assert!(!f64_min_sub.underflow && !f64_min_sub.inexact);
    let f64_max = SmirInterpreter::x86_x87_to_ieee(&raw(0xFFFF_FFFF_FFFF_F800, 0x43FE), 11, 52, 0);
    assert_eq!(f64_max.bits, 0x7FEF_FFFF_FFFF_FFFF);
    assert!(!f64_max.overflow && !f64_max.inexact);
}
#[test]
fn lifted_xgetbv_xsetbv_roundtrip_dependencies_and_faults() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    let rdx = VReg::Arch(ArchReg::X86(X86Reg::Rdx));

    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(1);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xcr0 = 0x0008_02E7;
        x86.xgetbv1 = 0x0000_0025;
    }
    ctx.write_vreg(rcx, 0);
    ctx.write_vreg(rax, u64::MAX);
    ctx.write_vreg(rdx, u64::MAX);
    execute_lifted_x86(&[0x0F, 0x01, 0xD0], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0x0008_02E7);
    assert_eq!(ctx.read_vreg(rdx), 0);
    ctx.write_vreg(rcx, 1);
    execute_lifted_x86(&[0x0F, 0x01, 0xD0], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0x25);
    assert_eq!(ctx.read_vreg(rdx), 0);
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);

    // Intel SDM Vol. 1, 13.6: the initial state of each component.
    type Change = fn(&mut crate::context::X86RegState);
    let changes: [(&str, u64, Change); 19] = [
        ("initial state", 0, |_| {}),
        ("FCW", 1 << 0, |x86| x86.x87.control_word = 0x027F),
        ("FSW", 1 << 0, |x86| x86.x87.status_word = 1),
        ("an empty x87 register", 1 << 0, |x86| {
            x86.x87.regs[5][9] = 1
        }),
        ("XMM0", 1 << 1, |x86| x86.xmm[0][1] = 1),
        ("XMM15", 1 << 1, |x86| x86.xmm[15][0] = 1),
        ("XMM15 of 32-bit code", 0, |x86| {
            (x86.cs_l, x86.xmm[15][0]) = (false, 1)
        }),
        ("MXCSR", 1 << 1, |x86| x86.mxcsr = 0x1F81),
        ("YMM15", 1 << 2, |x86| x86.xmm[15][3] = 1),
        ("YMM8 of 32-bit code", 0, |x86| {
            (x86.cs_l, x86.xmm[8][2]) = (false, 1)
        }),
        ("K7", 1 << 5, |x86| x86.k[7] = 1),
        ("ZMM15", 1 << 6, |x86| x86.xmm[15][7] = 1),
        ("ZMM16", 1 << 7, |x86| x86.xmm[16][0] = 1),
        ("ZMM31 of 32-bit code", 0, |x86| {
            (x86.cs_l, x86.xmm[31][7]) = (false, 1)
        }),
        ("PKRU", 1 << 9, |x86| x86.pkru = 1),
        ("R31", 1 << 19, |x86| x86.gpr[31] = 1),
        ("a disabled component", 0, |x86| {
            (x86.xcr0, x86.k[0]) = (7, 1)
        }),
        ("a selected component", 1 << 2, |x86| x86.xgetbv1 = 1 << 2),
        ("a selected and disabled component", 0, |x86| {
            (x86.xcr0, x86.xgetbv1) = (3, 1 << 2)
        }),
    ];
    for (name, in_use, change) in changes {
        let mut ctx = SmirContext::new_x86_64();
        ctx.write_vreg(rcx, 1);
        ctx.write_vreg(rax, u64::MAX);
        ctx.write_vreg(rdx, u64::MAX);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.cs_l = true;
            x86.xcr0 = 0x0008_02E7;
            change(x86);
        }
        execute_lifted_x86(&[0x0F, 0x01, 0xD0], &mut ctx, &mut memory);
        assert_eq!(ctx.read_vreg(rax), in_use, "{name}");
        assert_eq!(ctx.read_vreg(rdx), 0, "{name}");
    }

    for value in [1u64, 3, 7, 0xE7, 0x2E7, 0x0008_0001, 0x0008_02E7] {
        let mut ctx = SmirContext::new_x86_64();
        ctx.write_vreg(rcx, 0);
        ctx.write_vreg(rax, value | 0xFFFF_FFFF_0000_0000);
        ctx.write_vreg(rdx, value >> 32);
        execute_lifted_x86(&[0x0F, 0x01, 0xD1], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xcr0, value, "valid XCR0={value:#x}");
        }
    }

    for (name, selector, value) in [
        ("x87 disabled", 0u64, 0u64),
        ("AVX without SSE", 0, 5),
        ("partial AVX-512", 0, 0x27),
        ("unknown component", 0, 0x101),
        ("nonzero selector", 1, 1),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        ctx.write_vreg(rcx, selector);
        ctx.write_vreg(rax, value as u32 as u64);
        ctx.write_vreg(rdx, value >> 32);
        let exit = execute_lifted_x86(&[0x0F, 0x01, 0xD1], &mut ctx, &mut memory);
        assert!(
            matches!(
                exit,
                BlockResult::Exit(ExitReason::GeneralProtection {
                    addr: 0x1000,
                    error_code: 0
                })
            ),
            "{name}: {exit:?}"
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xcr0, 1, "{name}: XCR0 unchanged");
        }
    }

    let mut ctx = SmirContext::new_x86_64();
    ctx.write_vreg(rcx, 2);
    ctx.write_vreg(rax, 0xAAAA_AAAA);
    ctx.write_vreg(rdx, 0xBBBB_BBBB);
    let exit = execute_lifted_x86(&[0x0F, 0x01, 0xD0], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::GeneralProtection {
            addr: 0x1000,
            error_code: 0
        })
    ));
    assert_eq!(ctx.read_vreg(rax), 0xAAAA_AAAA);
    assert_eq!(ctx.read_vreg(rdx), 0xBBBB_BBBB);
}
#[test]
fn lifted_xsave_xsaveopt_xrstor_roundtrip_masks_initialization_and_faults() {
    fn read_u64(memory: &mut FlatMemory, addr: u64) -> u64 {
        let mut bytes = [0u8; 8];
        memory.read(addr, &mut bytes).unwrap();
        u64::from_le_bytes(bytes)
    }

    const ALL: u64 = 0x0008_02E7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rdx = VReg::Arch(ArchReg::X86(X86Reg::Rdx));
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x2000);
    ctx.write_vreg(rbx, 0x100);
    ctx.write_vreg(rax, ALL);
    ctx.write_vreg(rdx, 0);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;
    memory.write(0x100, &[0u8; 2696]).unwrap();
    memory
        .write(0x100 + 520, &0x0123_4567_89AB_CDEFu64.to_le_bytes())
        .unwrap();

    let x87_raw = [1, 2, 3, 4, 5, 6, 7, 0x80, 0xFF, 0x3F];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.cs_l = true;
        x86.xcr0 = ALL;
        x86.x87.control_word = 0x027F;
        x86.x87.status_word = 3 << 11;
        x86.x87.instr_ptr = 0x1122_3344_5566_7788;
        x86.x87.data_ptr = 0x8877_6655_4433_2211;
        x86.x87.last_opcode = 0x345;
        x86.x87.set_logical_raw(0, x87_raw);
        x86.mxcsr = 0x1FC0;
        x86.xmm[0][0..8].copy_from_slice(&[0x10, 0x11, 0x20, 0x21, 0x30, 0x31, 0x32, 0x33]);
        x86.xmm[16][0..8].copy_from_slice(&[0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47]);
        x86.k[3] = 0x5152_5354_5556_5758;
        x86.pkru = 0xA1B2_C3D4;
        x86.gpr[16] = 0x6162_6364_6566_6768;
    }

    execute_lifted_x86(&[0x48, 0x0F, 0xAE, 0x23], &mut ctx, &mut memory);
    assert_eq!(read_u64(&mut memory, 0x100 + 512), ALL);
    assert_eq!(
        read_u64(&mut memory, 0x100 + 520),
        0x0123_4567_89AB_CDEF,
        "standard XSAVE must preserve XCOMP_BV"
    );
    assert_eq!(read_u64(&mut memory, 0x100 + 576), 0x20);
    assert_eq!(read_u64(&mut memory, 0x100 + 960), 0x6162_6364_6566_6768);
    assert_eq!(
        read_u64(&mut memory, 0x100 + 1088 + 3 * 8),
        0x5152_5354_5556_5758
    );
    assert_eq!(read_u64(&mut memory, 0x100 + 1152), 0x30);
    assert_eq!(read_u64(&mut memory, 0x100 + 1664), 0x40);
    assert_eq!(read_u64(&mut memory, 0x100 + 2688), 0xA1B2_C3D4);
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);

    // A standard-format image requires XCOMP_BV and the remaining header
    // bytes to be zero before XRSTOR.
    memory.write(0x100 + 520, &[0u8; 56]).unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.mxcsr = 0x1F80;
        x86.xmm = [[0; 16]; 32];
        x86.k = [0; 8];
        x86.pkru = 0;
        x86.gpr[16..32].fill(0);
    }
    execute_lifted_x86(&[0x48, 0x0F, 0xAE, 0x2B], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.control_word, 0x027F);
        assert_eq!(x86.x87.instr_ptr, 0x1122_3344_5566_7788);
        assert_eq!(x86.x87.data_ptr, 0x8877_6655_4433_2211);
        assert_eq!(x86.x87.regs[x86.x87.physical_index(0)], x87_raw);
        assert_eq!(x86.mxcsr, 0x1FC0);
        assert_eq!(
            &x86.xmm[0][0..8],
            &[0x10, 0x11, 0x20, 0x21, 0x30, 0x31, 0x32, 0x33]
        );
        assert_eq!(
            &x86.xmm[16][0..8],
            &[0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47]
        );
        assert_eq!(x86.k[3], 0x5152_5354_5556_5758);
        assert_eq!(x86.pkru, 0xA1B2_C3D4);
        assert_eq!(x86.gpr[16], 0x6162_6364_6566_6768);
    }

    // Clearing XSTATE_BV requests architectural initial state for every
    // component, while MXCSR is still loaded when SSE or AVX is requested.
    memory.write(0x100 + 512, &[0u8; 64]).unwrap();
    memory
        .write(0x100 + 24, &0x0000_1F80u32.to_le_bytes())
        .unwrap();
    execute_lifted_x86(&[0x0F, 0xAE, 0x2B], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.control_word, 0x037F);
        assert_eq!(x86.x87.status_word, 0);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
        assert_eq!(x86.mxcsr, 0x1F80);
        assert!(
            x86.xmm
                .iter()
                .all(|register| register[..8].iter().all(|lane| *lane == 0))
        );
        assert_eq!(x86.k, [0; 8]);
        assert_eq!(x86.pkru, 0);
        assert!(x86.gpr[16..32].iter().all(|register| *register == 0));
    }

    // A partial AVX-only XSAVEOPT transfers MXCSR and YMM_Hi128, preserves
    // unrelated legacy bytes, and preserves unrequested XSTATE_BV bits.
    memory.write(0x500, &[0xA5; 2696]).unwrap();
    memory
        .write(0x500 + 512, &(1u64 | (1 << 5)).to_le_bytes())
        .unwrap();
    memory
        .write(0x500 + 520, &0xCAFE_BABE_DEAD_BEEFu64.to_le_bytes())
        .unwrap();
    ctx.write_vreg(rbx, 0x500);
    ctx.write_vreg(rax, 1 << 2);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0][2] = 0xDEAD_BEEF;
        x86.mxcsr = 0x1FA0;
    }
    execute_lifted_x86(&[0x0F, 0xAE, 0x33], &mut ctx, &mut memory);
    let mut byte = [0u8; 1];
    memory.read(0x500, &mut byte).unwrap();
    assert_eq!(byte[0], 0xA5);
    assert_eq!(read_u64(&mut memory, 0x500 + 160), 0xA5A5_A5A5_A5A5_A5A5);
    assert_eq!(read_u64(&mut memory, 0x500 + 576), 0xDEAD_BEEF);
    assert_eq!(read_u64(&mut memory, 0x500 + 512), 1 | (1 << 2) | (1 << 5));
    assert_eq!(read_u64(&mut memory, 0x500 + 520), 0xCAFE_BABE_DEAD_BEEF);

    // Malformed headers, invalid MXCSR, and misalignment produce #GP(0)
    // and do not commit restored component state.
    ctx.write_vreg(rax, 1 << 1);
    memory
        .write(0x500 + 512, &(1u64 << 1).to_le_bytes())
        .unwrap();
    memory.write(0x500 + 520, &[0u8; 56]).unwrap();
    memory
        .write(0x500 + 24, &0x0001_0000u32.to_le_bytes())
        .unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mxcsr = 0x1F80;
        x86.xmm[0][0] = 0x7777;
    }
    let exit = execute_lifted_x86(&[0x0F, 0xAE, 0x2B], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::GeneralProtection {
            addr: 0x1000,
            error_code: 0
        })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mxcsr, 0x1F80);
        assert_eq!(x86.xmm[0][0], 0x7777);
    }

    memory.write(0x500 + 24, &0x1F80u32.to_le_bytes()).unwrap();
    memory.write(0x500 + 528, &[1]).unwrap();
    let exit = execute_lifted_x86(&[0x0F, 0xAE, 0x2B], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::GeneralProtection { .. })
    ));
    memory.write(0x500 + 528, &[0]).unwrap();
    memory.write(0x500 + 536, &[1]).unwrap();
    let exit = execute_lifted_x86(&[0x0F, 0xAE, 0x2B], &mut ctx, &mut memory);
    assert!(
        !matches!(
            exit,
            BlockResult::Exit(ExitReason::GeneralProtection { .. })
        ),
        "standard XRSTOR ignores XSAVE-header bytes 63:24"
    );
    ctx.write_vreg(rbx, 0x508);
    let exit = execute_lifted_x86(&[0x0F, 0xAE, 0x23], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::GeneralProtection { .. })
    ));

    // An x87-only request accesses no extended-state tail.
    let mut narrow = FlatMemory::new(576);
    let mut narrow_ctx = SmirContext::new_x86_64();
    narrow_ctx.write_vreg(rbx, 0);
    narrow_ctx.write_vreg(rax, 1);
    execute_lifted_x86(&[0x0F, 0xAE, 0x23], &mut narrow_ctx, &mut narrow);
    narrow.write(520, &[0u8; 56]).unwrap();
    let exit = execute_lifted_x86(&[0x0F, 0xAE, 0x2B], &mut narrow_ctx, &mut narrow);
    assert!(!matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));

    // XSAVEOPT applies the init optimization to component payloads while
    // always transferring MXCSR/MXCSR_MASK for an SSE-or-AVX request.
    let mut opt_ctx = SmirContext::new_x86_64();
    let mut opt_memory = FlatMemory::new(0x400);
    opt_ctx.write_vreg(rbx, 0);
    opt_ctx.write_vreg(rax, 0x6);
    if let ArchRegState::X86_64(x86) = &mut opt_ctx.arch_regs {
        x86.xcr0 = 0x7;
    }
    opt_memory.write(0, &[0xA5; 0x400]).unwrap();
    opt_memory.write(512, &[0u8; 64]).unwrap();
    execute_lifted_x86(&[0x0F, 0xAE, 0x33], &mut opt_ctx, &mut opt_memory);
    assert_eq!(read_u64(&mut opt_memory, 160), 0xA5A5_A5A5_A5A5_A5A5);
    assert_eq!(read_u64(&mut opt_memory, 576), 0xA5A5_A5A5_A5A5_A5A5);
    assert_eq!(read_u64(&mut opt_memory, 512), 0);
    let mut mxcsr = [0u8; 4];
    opt_memory.read(24, &mut mxcsr).unwrap();
    assert_eq!(u32::from_le_bytes(mxcsr), 0x1F80);
}
/// Intel SDM Vol. 1, 10.5.1.2 and 13.13: outside 64-bit mode the instructions
/// neither transfer XMM8 to XMM15, their upper parts and ZMM16 to ZMM31, nor
/// write the locations of these registers.
#[test]
fn lifted_state_transfers_outside_64_bit_mode_use_eight_vector_registers() {
    // All components except the opmask registers.
    const COMPONENTS: u64 = 0xC7;
    const AREA: u64 = 0x100;
    let standard = [(160, 0..2), (576, 2..4), (1152, 4..8)];
    let compacted = [(160, 0..2), (576, 2..4), (832, 4..8)];
    let context = |seed: u64| {
        let mut ctx = SmirContext::new_x86_64();
        ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rbx)), AREA);
        ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), COMPONENTS);
        let ArchRegState::X86_64(x86) = &mut ctx.arch_regs else {
            unreachable!()
        };
        x86.cs_l = false;
        x86.xcr0 = 0xE7;
        for (index, register) in x86.xmm.iter_mut().enumerate() {
            for (lane, value) in register[..8].iter_mut().enumerate() {
                *value = seed | (index * 8 + lane) as u64;
            }
        }
        ctx
    };
    let registers = |ctx: &SmirContext| match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.xmm,
        _ => unreachable!(),
    };

    const FXRSTOR: [u8; 3] = [0x0F, 0xAE, 0x0B];
    const XRSTOR: [u8; 3] = [0x0F, 0xAE, 0x2B];
    const XRSTORS: [u8; 3] = [0x0F, 0xC7, 0x1B];
    for (name, save, restore, components) in [
        ("FXSAVE", [0x0F, 0xAE, 0x03], FXRSTOR, &standard[..1]),
        ("XSAVE", [0x0F, 0xAE, 0x23], XRSTOR, &standard[..]),
        ("XSAVEOPT", [0x0F, 0xAE, 0x33], XRSTOR, &standard[..]),
        ("XSAVEC", [0x0F, 0xC7, 0x23], XRSTOR, &compacted[..]),
        ("XSAVES", [0x0F, 0xC7, 0x2B], XRSTORS, &compacted[..]),
    ] {
        let mut memory = FlatMemory::new(0x1000);
        memory.write(AREA, &[0xA5; 0xB00]).unwrap();
        memory.write(AREA + 512, &[0; 64]).unwrap();
        let mut source = context(0x1100_0000);
        execute_lifted_x86(&save, &mut source, &mut memory);

        let mut expected = vec![0xA5; 0xB00];
        for (offset, lanes) in components {
            let bytes: Vec<u8> = registers(&source)[..8]
                .iter()
                .flat_map(|register| &register[lanes.clone()])
                .flat_map(|lane| lane.to_le_bytes())
                .collect();
            expected[*offset..][..bytes.len()].copy_from_slice(&bytes);
        }
        let mut image = vec![0; 0xB00];
        memory.read(AREA, &mut image).unwrap();
        assert_eq!(image[160..512], expected[160..512], "{name}");
        assert_eq!(image[576..], expected[576..], "{name}");

        let mut target = context(0x2200_0000);
        let mut expected = registers(&target);
        for (_, lanes) in components {
            for (register, source) in expected[..8].iter_mut().zip(registers(&source)) {
                register[lanes.clone()].copy_from_slice(&source[lanes.clone()]);
            }
        }
        execute_lifted_x86(&restore, &mut target, &mut memory);
        assert_eq!(registers(&target), expected, "{name}");
    }
}
#[test]
fn lifted_compacted_xsave_family_layout_restore_and_validation() {
    fn read_u64(memory: &mut FlatMemory, addr: u64) -> u64 {
        let mut bytes = [0u8; 8];
        memory.read(addr, &mut bytes).unwrap();
        u64::from_le_bytes(bytes)
    }

    const ALL: u64 = 0x0008_02E7;
    const COMPACTED: u64 = 1 << 63;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rdx = VReg::Arch(ArchReg::X86(X86Reg::Rdx));
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x2000);
    ctx.write_vreg(rbx, 0x100);
    ctx.write_vreg(rax, ALL);
    ctx.write_vreg(rdx, 0);
    memory.write(0x100, &[0xA5; 2696]).unwrap();
    memory.write(0x100 + 512, &[0u8; 64]).unwrap();

    let x87_raw = [9, 8, 7, 6, 5, 4, 3, 0x80, 0xFF, 0x3F];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.cs_l = true;
        x86.xcr0 = ALL;
        x86.x87.set_logical_raw(0, x87_raw);
        // XINUSE[1] excludes MXCSR, but compacted saves have a specified
        // non-default-MXCSR exception that sets XSTATE_BV[1].
        x86.mxcsr = 0x1FC0;
        x86.k[0] = 0x1111_2222_3333_4444;
        x86.xmm[0][4] = 0x5555_6666_7777_8888;
        x86.xmm[16][0] = 0x9999_AAAA_BBBB_CCCC;
        x86.pkru = 0xA1B2_C3D4;
        x86.gpr[16] = 0xDDDD_EEEE_FFFF_0001;
        // AVX component 2 remains in its initial configuration.
        x86.xmm[0][2] = 0;
        x86.xmm[0][3] = 0;
    }

    execute_lifted_x86(&[0x48, 0x0F, 0xC7, 0x23], &mut ctx, &mut memory);
    let expected_state = ALL & !(1 << 2);
    assert_eq!(read_u64(&mut memory, 0x100 + 512), expected_state);
    assert_eq!(read_u64(&mut memory, 0x100 + 520), COMPACTED | ALL);
    assert_eq!(
        read_u64(&mut memory, 0x100 + 576),
        0xA5A5_A5A5_A5A5_A5A5,
        "init AVX payload must not be written"
    );
    assert_eq!(
        read_u64(&mut memory, 0x100 + 832),
        0x1111_2222_3333_4444,
        "opmask follows the reserved AVX compacted slot"
    );
    assert_eq!(read_u64(&mut memory, 0x100 + 896), 0x5555_6666_7777_8888);
    assert_eq!(read_u64(&mut memory, 0x100 + 1408), 0x9999_AAAA_BBBB_CCCC);
    assert_eq!(read_u64(&mut memory, 0x100 + 2432), 0xA1B2_C3D4);
    assert_eq!(read_u64(&mut memory, 0x100 + 2440), 0xDDDD_EEEE_FFFF_0001);

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.mxcsr = 0x1F80;
        x86.xmm = [[0xDEAD; 16]; 32];
        x86.k = [0; 8];
        x86.pkru = 0;
        x86.gpr[16..32].fill(0);
    }
    execute_lifted_x86(&[0x48, 0x0F, 0xAE, 0x2B], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.regs[x86.x87.physical_index(0)], x87_raw);
        assert_eq!(x86.mxcsr, 0x1FC0);
        assert!(
            x86.xmm[..16]
                .iter()
                .all(|register| register[0..4].iter().all(|lane| *lane == 0))
        );
        assert_eq!(x86.k[0], 0x1111_2222_3333_4444);
        assert_eq!(x86.xmm[0][4], 0x5555_6666_7777_8888);
        assert_eq!(x86.xmm[16][0], 0x9999_AAAA_BBBB_CCCC);
        assert_eq!(x86.pkru, 0xA1B2_C3D4);
        assert_eq!(x86.gpr[16], 0xDDDD_EEEE_FFFF_0001);
    }

    // XSAVES is distinct in SMIR but has the same represented RFBM while
    // this CPUID profile advertises no IA32_XSS-managed components.
    ctx.write_vreg(rbx, 0xB00);
    ctx.write_vreg(rax, 1 << 5);
    memory.write(0xB00, &[0xA5; 640]).unwrap();
    memory.write(0xB00 + 512, &[0u8; 64]).unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[0] = 0xABCD_EF01_2345_6789;
    }
    execute_lifted_x86(&[0x0F, 0xC7, 0x2B], &mut ctx, &mut memory);
    assert_eq!(read_u64(&mut memory, 0xB00 + 512), 1 << 5);
    assert_eq!(read_u64(&mut memory, 0xB00 + 520), COMPACTED | (1 << 5));
    assert_eq!(read_u64(&mut memory, 0xB00 + 576), 0xABCD_EF01_2345_6789);

    // A requested component absent from FORMAT is initialized. Compact
    // AVX-only restoration does not apply the standard-form MXCSR exception.
    ctx.write_vreg(rax, 1 << 2);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mxcsr = 0x1FA0;
        for register in &mut x86.xmm[..16] {
            register[2..4].fill(0xCAFE);
        }
    }
    execute_lifted_x86(&[0x0F, 0xAE, 0x2B], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mxcsr, 0x1FA0);
        assert!(
            x86.xmm[..16]
                .iter()
                .all(|register| register[2..4].iter().all(|lane| *lane == 0))
        );
    }

    // XRSTORS accepts compacted format and rejects standard format.
    ctx.write_vreg(rax, 1 << 5);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[0] = 0;
    }
    execute_lifted_x86(&[0x0F, 0xC7, 0x1B], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[0], 0xABCD_EF01_2345_6789);
    }
    memory.write(0xB00 + 520, &[0u8; 8]).unwrap();
    let exit = execute_lifted_x86(&[0x0F, 0xC7, 0x1B], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));

    // Compact-format header invariants fault before committing state.
    memory
        .write(0xB00 + 520, &(COMPACTED | (1 << 5)).to_le_bytes())
        .unwrap();
    memory
        .write(0xB00 + 512, &(1u64 << 2).to_le_bytes())
        .unwrap();
    let exit = execute_lifted_x86(&[0x0F, 0xAE, 0x2B], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::GeneralProtection { .. })
    ));
    memory.write(0xB00 + 512, &[0u8; 8]).unwrap();
    memory
        .write(0xB00 + 520, &(COMPACTED | (1 << 8)).to_le_bytes())
        .unwrap();
    let exit = execute_lifted_x86(&[0x0F, 0xAE, 0x2B], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::GeneralProtection { .. })
    ));
    memory
        .write(0xB00 + 520, &(COMPACTED | (1 << 5)).to_le_bytes())
        .unwrap();
    memory.write(0xB00 + 528, &[1]).unwrap();
    let exit = execute_lifted_x86(&[0x0F, 0xAE, 0x2B], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::GeneralProtection { .. })
    ));

    // A k-only compacted image ends at byte 640 and performs no access to
    // the standard-format k offset (1088).
    let mut narrow_ctx = SmirContext::new_x86_64();
    let mut narrow = FlatMemory::new(640);
    narrow_ctx.write_vreg(rbx, 0);
    narrow_ctx.write_vreg(rax, 1 << 5);
    if let ArchRegState::X86_64(x86) = &mut narrow_ctx.arch_regs {
        x86.xcr0 = 1 | (1 << 5);
        x86.k[0] = 0x1234;
    }
    let exit = execute_lifted_x86(&[0x0F, 0xC7, 0x23], &mut narrow_ctx, &mut narrow);
    assert!(!matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    assert_eq!(read_u64(&mut narrow, 576), 0x1234);
}
