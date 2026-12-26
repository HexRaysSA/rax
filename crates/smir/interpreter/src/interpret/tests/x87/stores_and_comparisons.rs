use super::*;

#[test]
fn lifted_x87_fst_fstp_narrow_flags_masks_pop_environment_and_faults() {
    fn raw(significand: u64, exponent_sign: u16) -> [u8; 10] {
        let mut value = [0u8; 10];
        value[..8].copy_from_slice(&significand.to_le_bytes());
        value[8..].copy_from_slice(&exponent_sign.to_le_bytes());
        value
    }
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let half_ulp_above_one = raw(0x8000_0080_0000_0000, 0x3FFF);

    for (rc, expected, expected_c1) in [
        (0u16, 0x3F80_0000u32, false),
        (1, 0x3F80_0000, false),
        (2, 0x3F80_0001, true),
        (3, 0x3F80_0000, false),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(0x200);
        ctx.write_vreg(rax, 0x100);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word = (x86.x87.control_word & !0x0C00) | (rc << 10);
            x86.x87.set_logical_raw(0, half_ulp_above_one);
        }
        execute_lifted_x86(&[0xD9, 0x18], &mut ctx, &mut memory); // FSTP m32fp
        let mut stored = [0u8; 4];
        memory.read(0x100, &mut stored).unwrap();
        assert_eq!(u32::from_le_bytes(stored), expected, "RC={rc}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), 1, "RC={rc}: pop");
            assert_eq!(x86.x87.status_word & 0x0030, 0x0020, "RC={rc}");
            assert_eq!(x86.x87.status_word & 0x0200 != 0, expected_c1, "RC={rc}");
            assert_eq!(x86.x87.data_ptr, 0x100, "RC={rc}: FDP");
            assert_eq!(x86.x87.instr_ptr, 0x1000, "RC={rc}: FIP");
            assert_eq!(x86.x87.last_opcode, 0x0118, "RC={rc}: FOP");
        }
    }

    // FST m64fp preserves TOP and stores the exact binary64 payload.
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x300);
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87
            .set_logical_raw(0, raw(0xC000_0000_0000_0000, 0x3FFF));
    }
    execute_lifted_x86(&[0xDD, 0x10], &mut ctx, &mut memory);
    let mut qword = [0u8; 8];
    memory.read(0x100, &mut qword).unwrap();
    assert_eq!(u64::from_le_bytes(qword), 1.5f64.to_bits());
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 0);
        assert_eq!(x86.x87.last_opcode, 0x0510);
    }

    // Masked SNaN preserves and quiets its payload; unsupported encodings
    // use the canonical negative indefinite response.
    for (name, source, expected) in [
        ("SNaN", raw(0x8123_4567_89AB_CDEF, 0x7FFF), 0x7FC1_2345u32),
        (
            "unsupported",
            raw(0x4123_4567_89AB_CDEF, 0x4000),
            0xFFC0_0000,
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
            x86.x87.set_logical_raw_tagged(0, source, 2);
        }
        execute_lifted_x86(&[0xD9, 0x18], &mut ctx, &mut memory);
        let mut stored = [0u8; 4];
        memory.read(0x100, &mut stored).unwrap();
        assert_eq!(u32::from_le_bytes(stored), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 1, 1, "{name}: IE");
            assert_eq!(x86.x87.top(), 1, "{name}: pop");
        }
    }

    // Inexact tiny conversion reports both UE and PE even when it becomes the
    // minimum normal payload. The value has 24 significant bits, so that
    // rounding with an unbounded exponent leaves it below that payload.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87
            .set_logical_raw(0, raw(0xFFFF_FF00_0000_0000, 0x3F80));
    }
    execute_lifted_x86(&[0xD9, 0x10], &mut ctx, &mut memory);
    let mut dword = [0u8; 4];
    memory.read(0x100, &mut dword).unwrap();
    assert_eq!(u32::from_le_bytes(dword), 0x0080_0000);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.status_word & 0x0230, 0x0230);
    }

    // At the upper rounding boundary, round-down reaches max-finite with
    // PE only; an exactly out-of-range exponent raises OE as well.
    for (source, expected_status) in [
        (raw(0xFFFF_FF80_0000_0000, 0x407E), 0x0020u16),
        (raw(0x8000_0000_0000_0000, 0x407F), 0x0028),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
            x86.x87.control_word = (x86.x87.control_word & !0x0C00) | 0x0400;
            x86.x87.set_logical_raw(0, source);
        }
        execute_lifted_x86(&[0xD9, 0x10], &mut ctx, &mut memory);
        memory.read(0x100, &mut dword).unwrap();
        assert_eq!(u32::from_le_bytes(dword), 0x7F7F_FFFF);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x0228, expected_status);
        }
    }

    // Masked stack underflow stores indefinite and executes FSTP's pop.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
    }
    execute_lifted_x86(&[0xD9, 0x18], &mut ctx, &mut memory);
    memory.read(0x100, &mut dword).unwrap();
    assert_eq!(u32::from_le_bytes(dword), 0xFFC0_0000);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x0241, 0x0041);
    }

    // Unmasked invalid, overflow, and underflow suppress both store and
    // pop; unmasked precision records ES/B but completes the operation.
    for (name, source, clear_mask, expected_exception) in [
        (
            "invalid",
            raw(0x8123_4567_89AB_CDEF, 0x7FFF),
            0x0001u16,
            0x0001u16,
        ),
        (
            "overflow",
            raw(0x8000_0000_0000_0000, 0x407F),
            0x0008,
            0x0008,
        ),
        (
            "underflow",
            raw(0x8000_0000_0000_0000, 0x3F69),
            0x0010,
            0x0010,
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
            x86.x87.control_word &= !clear_mask;
            x86.x87
                .set_logical_raw_tagged(0, source, if name == "invalid" { 2 } else { 0 });
        }
        memory.write(0x100, &[0xA5; 4]).unwrap();
        execute_lifted_x86(&[0xD9, 0x18], &mut ctx, &mut memory);
        memory.read(0x100, &mut dword).unwrap();
        assert_eq!(dword, [0xA5; 4], "{name}: store suppression");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), 0, "{name}: pop suppression");
            assert_eq!(
                x86.x87.status_word & (0x8080 | expected_exception),
                0x8080 | expected_exception,
                "{name}"
            );
            assert_eq!(x86.x87.status_word & 0x0020, 0, "{name}: no PE");
        }
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0020;
        x86.x87.set_logical_raw(0, half_ulp_above_one);
    }
    execute_lifted_x86(&[0xD9, 0x18], &mut ctx, &mut memory);
    memory.read(0x100, &mut dword).unwrap();
    assert_eq!(u32::from_le_bytes(dword), 0x3F80_0000);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x80A0, 0x80A0);
    }

    // A partial m64 write fault commits no status, environment, or pop.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87
            .set_logical_raw(0, raw(0xC000_0000_0000_0000, 0x3FFF));
        x86.x87.data_ptr = 0xCAFE;
    }
    let before = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.x87.clone(),
        _ => unreachable!(),
    };
    let mut short_memory = FlatMemory::new(0x104);
    let exit = execute_lifted_x86(&[0xDD, 0x18], &mut ctx, &mut short_memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: true, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87, before);
    }
}
#[test]
fn lifted_x87_fbld_fbstp_exact_bcd_rounding_exceptions_and_faults() {
    fn raw(significand: u64, exponent_sign: u16) -> [u8; 10] {
        let mut value = [0u8; 10];
        value[..8].copy_from_slice(&significand.to_le_bytes());
        value[8..].copy_from_slice(&exponent_sign.to_le_bytes());
        value
    }
    fn bcd(mut magnitude: u64, negative: bool) -> [u8; 10] {
        let mut result = [0u8; 10];
        for byte in &mut result[..9] {
            let low = (magnitude % 10) as u8;
            magnitude /= 10;
            let high = (magnitude % 10) as u8;
            magnitude /= 10;
            *byte = (high << 4) | low;
        }
        result[9] = u8::from(negative) << 7;
        result
    }

    const BCD_INDEFINITE: [u8; 10] = [0, 0, 0, 0, 0, 0, 0, 0xC0, 0xFF, 0xFF];
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));

    for (name, source, expected, expected_tag) in [
        ("positive zero", bcd(0, false), raw(0, 0), 1u16),
        ("negative zero", bcd(0, true), raw(0, 0x8000), 1),
        (
            "positive 123",
            bcd(123, false),
            raw(0xF600_0000_0000_0000, 0x4005),
            0,
        ),
        (
            "negative 123 with ignored sign bits",
            {
                let mut value = bcd(123, true);
                value[9] = 0xFF;
                value
            },
            raw(0xF600_0000_0000_0000, 0xC005),
            0,
        ),
        (
            "maximum 18 digits",
            bcd(999_999_999_999_999_999, false),
            raw(0xDE0B_6B3A_763F_FFF0, 0x403A),
            0,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(0x200);
        ctx.write_vreg(rax, 0x100);
        memory.write(0x100, &source).unwrap();
        execute_lifted_x86(&[0xDF, 0x20], &mut ctx, &mut memory); // FBLD [RAX]
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), 7, "{name}");
            assert_eq!(x86.x87.regs[7], expected, "{name}");
            assert_eq!(x86.x87.physical_tag(7), expected_tag, "{name}");
            assert_eq!(x86.x87.status_word & 0x0241, 0, "{name}");
            assert_eq!(x86.x87.data_ptr, 0x100, "{name}: FDP");
            assert_eq!(x86.x87.instr_ptr, 0x1000, "{name}: FIP");
            assert_eq!(x86.x87.last_opcode, 0x0720, "{name}: FOP");
        }
    }

    let p15 = raw(0xC000_0000_0000_0000, 0x3FFF);
    let n15 = raw(0xC000_0000_0000_0000, 0xBFFF);
    for (name, rc, source, expected_magnitude, negative, expected_c1) in [
        ("nearest +1.5", 0u16, p15, 2u64, false, true),
        ("nearest -1.5", 0, n15, 2, true, true),
        ("down +1.5", 1, p15, 1, false, false),
        ("down -1.5", 1, n15, 2, true, true),
        ("up +1.5", 2, p15, 2, false, true),
        ("up -1.5", 2, n15, 1, true, false),
        ("truncate +1.5", 3, p15, 1, false, false),
        ("truncate -1.5", 3, n15, 1, true, false),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(0x200);
        ctx.write_vreg(rax, 0x100);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word = (x86.x87.control_word & !0x0C00) | (rc << 10);
            x86.x87.set_logical_raw(0, source);
        }
        execute_lifted_x86(&[0xDF, 0x30], &mut ctx, &mut memory); // FBSTP [RAX]
        let mut stored = [0u8; 10];
        memory.read(0x100, &mut stored).unwrap();
        assert_eq!(stored, bcd(expected_magnitude, negative), "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), 1, "{name}: pop");
            assert_eq!(x86.x87.status_word & 0x0020, 0x0020, "{name}: PE");
            assert_eq!(x86.x87.status_word & 0x0200 != 0, expected_c1, "{name}: C1");
            assert_eq!(x86.x87.data_ptr, 0x100, "{name}: FDP");
            assert_eq!(x86.x87.last_opcode, 0x0730, "{name}: FOP");
        }
    }

    // Exact maximum magnitude round-trips without precision loss.
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x300);
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87
            .set_logical_raw(0, raw(0xDE0B_6B3A_763F_FFF0, 0x403A));
    }
    execute_lifted_x86(&[0xDF, 0x30], &mut ctx, &mut memory);
    let mut stored = [0u8; 10];
    memory.read(0x100, &mut stored).unwrap();
    assert_eq!(stored, bcd(999_999_999_999_999_999, false));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.status_word & 0x0021, 0);
    }

    // Every invalid source class and an exactly representable 10^18 use
    // the canonical masked packed-BCD indefinite response.
    for (name, source, tag) in [
        ("qnan", raw(0xC000_0000_0000_1234, 0x7FFF), 2u16),
        ("infinity", raw(0x8000_0000_0000_0000, 0x7FFF), 2),
        ("unsupported", raw(0x4000_0000_0000_0000, 0x4000), 2),
        (
            "magnitude 10^18",
            SmirInterpreter::x86_x87_from_signed_magnitude(1_000_000_000_000_000_000, false),
            0,
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
            x86.x87.set_logical_raw_tagged(0, source, tag);
        }
        memory.write(0x100, &[0xA5; 10]).unwrap();
        execute_lifted_x86(&[0xDF, 0x30], &mut ctx, &mut memory);
        memory.read(0x100, &mut stored).unwrap();
        assert_eq!(stored, BCD_INDEFINITE, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 1, 1, "{name}: IE");
            assert_eq!(x86.x87.status_word & 0x0020, 0, "{name}: no PE");
            assert_eq!(x86.x87.top(), 1, "{name}: pop");
        }
    }

    // Masked stack underflow stores indefinite and pops. Unmasked #IS and
    // #IA suppress both the store and pop.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
    }
    execute_lifted_x86(&[0xDF, 0x30], &mut ctx, &mut memory);
    memory.read(0x100, &mut stored).unwrap();
    assert_eq!(stored, BCD_INDEFINITE);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x0241, 0x0041);
    }

    for (name, source, tag) in [
        ("stack underflow", raw(0, 0), 3u16),
        ("invalid", raw(0xC000_0000_0000_1234, 0x7FFF), 2),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
            x86.x87.control_word &= !1;
            x86.x87.set_logical_raw_tagged(0, source, tag);
        }
        memory.write(0x100, &[0xA5; 10]).unwrap();
        execute_lifted_x86(&[0xDF, 0x30], &mut ctx, &mut memory);
        memory.read(0x100, &mut stored).unwrap();
        assert_eq!(stored, [0xA5; 10], "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), 0, "{name}: pop suppression");
            assert_eq!(x86.x87.status_word & 0x8081, 0x8081, "{name}");
        }
    }

    // Unmasked precision completes the store/pop while setting ES/B.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0020;
        x86.x87.set_logical_raw(0, p15);
    }
    execute_lifted_x86(&[0xDF, 0x30], &mut ctx, &mut memory);
    memory.read(0x100, &mut stored).unwrap();
    assert_eq!(stored, bcd(2, false));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x82A0, 0x82A0);
    }

    // Complete memory accesses precede architectural state changes.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.set_logical_raw(0, p15);
        x86.x87.data_ptr = 0xCAFE;
    }
    let before = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.x87.clone(),
        _ => unreachable!(),
    };
    let mut short_memory = FlatMemory::new(0x105);
    let exit = execute_lifted_x86(&[0xDF, 0x30], &mut ctx, &mut short_memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: true, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87, before);
    }

    let mut short_memory = FlatMemory::new(0x105);
    let exit = execute_lifted_x86(&[0xDF, 0x20], &mut ctx, &mut short_memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87, before);
    }
}
#[test]
fn lifted_x87_compare_nan_denormal_stack_and_eflags_exception_policies() {
    fn raw(significand: u64, exponent_sign: u16) -> [u8; 10] {
        let mut value = [0u8; 10];
        value[..8].copy_from_slice(&significand.to_le_bytes());
        value[8..].copy_from_slice(&exponent_sign.to_le_bytes());
        value
    }
    let p1 = raw(0x8000_0000_0000_0000, 0x3FFF);
    let qnan = raw(0xC000_0000_0000_1234, 0x7FFF);
    let snan = raw(0x8000_0000_0000_1234, 0x7FFF);
    let unsupported = raw(0x4000_0000_0000_0000, 0x4000);
    let denormal = raw(1, 0);
    let mut memory = FlatMemory::new(0x10);

    for (name, bytes, rhs, rhs_tag, expect_ie, expect_de, expect_pop, codes) in [
        (
            "FCOM qnan",
            &[0xD8, 0xD1][..],
            qnan,
            2u16,
            true,
            false,
            0u8,
            0x4500u16,
        ),
        (
            "FUCOM qnan",
            &[0xDD, 0xE1][..],
            qnan,
            2,
            false,
            false,
            0,
            0x4500,
        ),
        (
            "FUCOMP snan",
            &[0xDD, 0xE9][..],
            snan,
            2,
            true,
            false,
            1,
            0x4500,
        ),
        (
            "FUCOM unsupported",
            &[0xDD, 0xE1][..],
            unsupported,
            2,
            true,
            false,
            0,
            0x4500,
        ),
        (
            "FCOM denormal",
            &[0xD8, 0xD1][..],
            denormal,
            2,
            false,
            true,
            0,
            0x0000,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.set_logical_raw(0, p1);
            x86.x87.set_logical_raw_tagged(1, rhs, rhs_tag);
        }
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x4500, codes, "{name}");
            assert_eq!(x86.x87.status_word & 1 != 0, expect_ie, "{name}");
            assert_eq!(x86.x87.status_word & 2 != 0, expect_de, "{name}");
            assert_eq!(x86.x87.top(), expect_pop, "{name}");
        }
    }

    // Unmasked invalid and denormal exceptions preserve result codes and
    // suppress the architectural pop.
    for (name, rhs, rhs_tag, clear_mask, expected_exception) in [
        ("invalid", qnan, 2u16, 0x0001u16, 0x8081u16),
        ("denormal", denormal, 2, 0x0002, 0x8082),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word &= !clear_mask;
            x86.x87.set_logical_raw(0, p1);
            x86.x87.set_logical_raw_tagged(1, rhs, rhs_tag);
            x86.x87.status_word |= 0x0500;
        }
        execute_lifted_x86(&[0xD8, 0xD9], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), 0, "{name}");
            assert_eq!(x86.x87.status_word & 0x4500, 0x0500, "{name}");
            assert_eq!(
                x86.x87.status_word & expected_exception,
                expected_exception,
                "{name}"
            );
        }
    }

    // Masked stack underflow reports unordered and performs FCOMP's pop;
    // unmasked #IS preserves TOP and prior condition codes.
    let mut ctx = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87.set_logical_raw(0, p1);
    }
    execute_lifted_x86(&[0xD8, 0xD9], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x4541, 0x4541);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !1;
        x86.x87.set_logical_raw(0, p1);
        x86.x87.status_word |= 0x0500;
    }
    execute_lifted_x86(&[0xD8, 0xD9], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 0);
        assert_eq!(x86.x87.status_word & 0x4500, 0x0500);
        assert_eq!(x86.x87.status_word & 0x80C1, 0x80C1);
    }

    // FCOMI/FUCOMI result truth table, flag clearing, NaN policy, and
    // denormal non-exception behavior.
    for (name, bytes, lhs, rhs, initial_flags, expected_zpc, expect_ie, pop) in [
        (
            "greater",
            &[0xDB, 0xF1][..],
            raw(0x8000_0000_0000_0000, 0x4000),
            p1,
            0x8D5u64,
            0x000u64,
            false,
            0u8,
        ),
        (
            "less",
            &[0xDB, 0xF1][..],
            p1,
            raw(0x8000_0000_0000_0000, 0x4000),
            0x8D5,
            0x001,
            false,
            0,
        ),
        (
            "equal-pop",
            &[0xDF, 0xF1][..],
            p1,
            p1,
            0x8D5,
            0x040,
            false,
            1,
        ),
        (
            "fcomi-qnan",
            &[0xDB, 0xF1][..],
            p1,
            qnan,
            0x8D5,
            0x045,
            true,
            0,
        ),
        (
            "fucomi-qnan",
            &[0xDB, 0xE9][..],
            p1,
            qnan,
            0x8D5,
            0x045,
            false,
            0,
        ),
        (
            "fucomip-snan",
            &[0xDF, 0xE9][..],
            p1,
            snan,
            0x8D5,
            0x045,
            true,
            1,
        ),
        (
            "denormal",
            &[0xDB, 0xF1][..],
            p1,
            denormal,
            0x8D5,
            0x000,
            false,
            0,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        ctx.flags.materialized = MaterializedFlags::from_rflags(initial_flags);
        ctx.flags.lazy = None;
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.set_logical_raw(0, lhs);
            x86.x87.set_logical_raw_tagged(1, rhs, 2);
        }
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        ctx.flags.materialize_all();
        let actual = ctx.flags.materialized.to_rflags();
        assert_eq!(actual & 0x8D5, expected_zpc, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 1 != 0, expect_ie, "{name}");
            let expect_de = name == "denormal"; // SDM Vol. 1, Table C-2
            assert_eq!(x86.x87.status_word & 2 != 0, expect_de, "{name}: DE");
            assert_eq!(x86.x87.top(), pop, "{name}");
        }
    }

    // Unmasked FCOMIP invalid preserves ZF/PF/CF, clears OF/SF/AF, and
    // suppresses the pop.
    ctx.flags.materialized = MaterializedFlags::from_rflags(0x8D5);
    ctx.flags.lazy = None;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !1;
        x86.x87.set_logical_raw(0, p1);
        x86.x87.set_logical_raw_tagged(1, qnan, 2);
    }
    execute_lifted_x86(&[0xDF, 0xF1], &mut ctx, &mut memory);
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags() & 0x8D5, 0x045);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 0);
        assert_eq!(x86.x87.status_word & 0x8081, 0x8081);
    }
}
#[test]
fn lifted_x87_exact_transfers_handle_masked_unmasked_stack_faults_and_memory_faults() {
    fn raw(significand: u64, exponent_sign: u16) -> [u8; 10] {
        let mut value = [0u8; 10];
        value[..8].copy_from_slice(&significand.to_le_bytes());
        value[8..].copy_from_slice(&exponent_sign.to_le_bytes());
        value
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let normal = raw(0x8000_0000_0000_0000, 0x4000);
    let sentinel = raw(0xDEAD_BEEF_CAFE_BABE, 0x1234);
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x300);
    ctx.write_vreg(rax, 0x100);
    memory.write(0x100, &normal).unwrap();

    // Masked stack overflow decrements TOP and writes floating-point
    // indefinite over the occupied destination.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87.set_physical_tag(7, 0);
        x86.x87.regs[7] = sentinel;
    }
    execute_lifted_x86(&[0xDB, 0x28], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 7);
        assert_eq!(x86.x87.regs[7], crate::context::X86X87State::INDEFINITE);
        assert_eq!(x86.x87.physical_tag(7), 2);
        assert_eq!(x86.x87.status_word & 0x0241, 0x0241); // C1|SF|IE
        assert_eq!(x86.x87.status_word & 0x8080, 0);
    }

    // An empty FLD-register source has higher priority than a simultaneous
    // overflow and therefore reports underflow (C1=0).
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.set_physical_tag(7, 0); // push destination occupied
    }
    execute_lifted_x86(&[0xD9, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 7);
        assert_eq!(x86.x87.status_word & 0x0241, 0x0041);
        assert_eq!(x86.x87.regs[7], crate::context::X86X87State::INDEFINITE);
    }

    // With IM clear, a stack overflow records a pending unmasked exception
    // but leaves TOP and all operand payloads/tags unchanged.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !1;
        x86.x87.set_physical_tag(7, 0);
        x86.x87.regs[7] = sentinel;
    }
    execute_lifted_x86(&[0xDB, 0x28], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 0);
        assert_eq!(x86.x87.regs[7], sentinel);
        assert_eq!(x86.x87.physical_tag(7), 0);
        assert_eq!(x86.x87.status_word & 0x82C1, 0x82C1); // B|C1|ES|SF|IE
    }

    // Masked FXCH underflow loads each empty input with indefinite before
    // exchanging; the nonempty operand remains exact.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.regs[0] = normal;
        x86.x87.set_physical_tag(0, 0);
    }
    execute_lifted_x86(&[0xD9, 0xC9], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.regs[0], crate::context::X86X87State::INDEFINITE);
        assert_eq!(x86.x87.physical_tag(0), 2);
        assert_eq!(x86.x87.regs[1], normal);
        assert_eq!(x86.x87.physical_tag(1), 0);
        assert_eq!(x86.x87.status_word & 0x0241, 0x0041);
    }

    // Masked empty-store writes indefinite and pops; unmasked empty-store
    // changes neither memory nor TOP.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
    }
    memory.write(0x120, &[0xA5; 10]).unwrap();
    ctx.write_vreg(rax, 0x120);
    execute_lifted_x86(&[0xDB, 0x38], &mut ctx, &mut memory);
    let mut stored = [0u8; 10];
    memory.read(0x120, &mut stored).unwrap();
    assert_eq!(stored, crate::context::X86X87State::INDEFINITE);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x0241, 0x0041);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !1;
    }
    memory.write(0x120, &[0x5A; 10]).unwrap();
    execute_lifted_x86(&[0xDB, 0x38], &mut ctx, &mut memory);
    memory.read(0x120, &mut stored).unwrap();
    assert_eq!(stored, [0x5A; 10]);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 0);
        assert_eq!(x86.x87.status_word & 0x80C1, 0x80C1); // B|ES|SF|IE
    }

    // A partial ten-byte store fault is reported as a write and commits no
    // pop, pointer, status, tag, or payload state.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.set_logical_raw(0, normal);
        x86.x87.data_ptr = 0xCAFE;
        x86.x87.instr_ptr = 0xBEEF;
        x86.x87.last_opcode = 0x123;
    }
    let before = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.x87.clone(),
        _ => unreachable!(),
    };
    ctx.write_vreg(rax, 0x100);
    let mut short_memory = FlatMemory::new(0x105);
    let exit = execute_lifted_x86(&[0xDB, 0x38], &mut ctx, &mut short_memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: true, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87, before);
    }

    // A partial load fault likewise preserves the complete x87 state.
    let exit = execute_lifted_x86(&[0xDB, 0x28], &mut ctx, &mut short_memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87, before);
    }
}
