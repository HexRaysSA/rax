use super::*;

#[test]
fn lifted_x87_fist_fistp_fisttp_round_range_fault_and_pop_semantics() {
    fn raw(significand: u64, exponent_sign: u16) -> [u8; 10] {
        let mut value = [0u8; 10];
        value[..8].copy_from_slice(&significand.to_le_bytes());
        value[8..].copy_from_slice(&exponent_sign.to_le_bytes());
        value
    }
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let p15 = raw(0xC000_0000_0000_0000, 0x3FFF);
    let n15 = raw(0xC000_0000_0000_0000, 0xBFFF);

    for (name, rc, source, expected, expected_c1) in [
        ("nearest +1.5", 0u16, p15, 2i16, true),
        ("nearest -1.5", 0, n15, -2, true),
        ("down +1.5", 1, p15, 1, false),
        ("down -1.5", 1, n15, -2, true),
        ("up +1.5", 2, p15, 2, true),
        ("up -1.5", 2, n15, -1, false),
        ("truncate +1.5", 3, p15, 1, false),
        ("truncate -1.5", 3, n15, -1, false),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(0x200);
        ctx.write_vreg(rax, 0x100);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word = (x86.x87.control_word & !0x0C00) | (rc << 10);
            x86.x87.set_logical_raw(0, source);
        }
        execute_lifted_x86(&[0xDF, 0x10], &mut ctx, &mut memory); // FIST m16int
        let mut stored = [0u8; 2];
        memory.read(0x100, &mut stored).unwrap();
        assert_eq!(i16::from_le_bytes(stored), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), 0, "{name}");
            assert_ne!(x86.x87.status_word & 0x0020, 0, "{name}: PE");
            assert_eq!(x86.x87.status_word & 0x0200 != 0, expected_c1, "{name}");
        }
    }

    // FISTTP ignores FCW.RC, truncates, clears C1, and pops.
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x300);
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87.control_word = (x86.x87.control_word & !0x0C00) | 0x0800; // round up
        x86.x87.set_logical_raw(0, n15);
        x86.x87.status_word |= 0x0200;
    }
    execute_lifted_x86(&[0xDF, 0x08], &mut ctx, &mut memory);
    let mut word = [0u8; 2];
    memory.read(0x100, &mut word).unwrap();
    assert_eq!(i16::from_le_bytes(word), -1);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x0220, 0x0020);
    }

    // Exact signed minima are valid at every destination width.
    for (bytes, source, expected, len) in [
        (
            &[0xDF, 0x18][..],
            raw(0x8000_0000_0000_0000, 0xC00E),
            (i16::MIN as u16 as u64).to_le_bytes(),
            2usize,
        ),
        (
            &[0xDB, 0x18][..],
            raw(0x8000_0000_0000_0000, 0xC01E),
            (i32::MIN as u32 as u64).to_le_bytes(),
            4,
        ),
        (
            &[0xDF, 0x38][..],
            raw(0x8000_0000_0000_0000, 0xC03E),
            (i64::MIN as u64).to_le_bytes(),
            8,
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
            x86.x87.set_logical_raw(0, source);
        }
        memory.write(0x100, &[0; 8]).unwrap();
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        let mut actual = [0u8; 8];
        memory.read(0x100, &mut actual[..len]).unwrap();
        assert_eq!(&actual[..len], &expected[..len], "{bytes:02X?}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), 1, "{bytes:02X?}");
            assert_eq!(x86.x87.status_word & 0x0021, 0, "{bytes:02X?}");
        }
    }

    // Masked invalid conversion stores integer indefinite; pop behavior
    // follows the selected opcode.
    let qnan = raw(0xC000_0000_0000_1234, 0x7FFF);
    for (bytes, len, pops) in [
        (&[0xDF, 0x10][..], 2usize, false),
        (&[0xDB, 0x18][..], 4, true),
        (&[0xDF, 0x38][..], 8, true),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
            x86.x87.set_logical_raw_tagged(0, qnan, 2);
        }
        memory.write(0x100, &[0; 8]).unwrap();
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        let mut actual = [0u8; 8];
        memory.read(0x100, &mut actual[..len]).unwrap();
        let indefinite = (1u64 << (len * 8 - 1)).to_le_bytes();
        assert_eq!(&actual[..len], &indefinite[..len], "{bytes:02X?}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_ne!(x86.x87.status_word & 1, 0);
            assert_eq!(x86.x87.top(), u8::from(pops));
        }
    }

    // Positive 32768 is out of range for m16int and uses the same masked
    // invalid response.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87
            .set_logical_raw(0, raw(0x8000_0000_0000_0000, 0x400E));
    }
    execute_lifted_x86(&[0xDF, 0x10], &mut ctx, &mut memory);
    memory.read(0x100, &mut word).unwrap();
    assert_eq!(u16::from_le_bytes(word), 0x8000);

    // Unmasked invalid suppresses both store and pop.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !1;
        x86.x87.set_logical_raw_tagged(0, qnan, 2);
    }
    memory.write(0x100, &[0xA5; 8]).unwrap();
    execute_lifted_x86(&[0xDF, 0x38], &mut ctx, &mut memory);
    let mut qword = [0u8; 8];
    memory.read(0x100, &mut qword).unwrap();
    assert_eq!(qword, [0xA5; 8]);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 0);
        assert_eq!(x86.x87.status_word & 0x8081, 0x8081);
    }

    // Unmasked precision still stores and pops the rounded result while
    // asserting the pending summary.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0020;
        x86.x87.set_logical_raw(0, p15);
    }
    execute_lifted_x86(&[0xDB, 0x18], &mut ctx, &mut memory);
    let mut dword = [0u8; 4];
    memory.read(0x100, &mut dword).unwrap();
    assert_eq!(i32::from_le_bytes(dword), 2);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x80A0, 0x80A0);
    }

    // A partial write fault commits no status, environment, tag, or pop.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.set_logical_raw(0, p15);
        x86.x87.data_ptr = 0xCAFE;
    }
    let before = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.x87.clone(),
        _ => unreachable!(),
    };
    let mut short_memory = FlatMemory::new(0x104);
    let exit = execute_lifted_x86(&[0xDF, 0x38], &mut ctx, &mut short_memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: true, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87, before);
    }
}
#[test]
fn lifted_x87_frndint_exact_rounding_special_values_and_exception_masks() {
    fn raw(significand: u64, exponent_sign: u16) -> [u8; 10] {
        let mut value = [0u8; 10];
        value[..8].copy_from_slice(&significand.to_le_bytes());
        value[8..].copy_from_slice(&exponent_sign.to_le_bytes());
        value
    }

    let p15 = raw(0xC000_0000_0000_0000, 0x3FFF);
    let n15 = raw(0xC000_0000_0000_0000, 0xBFFF);
    let p1 = raw(0x8000_0000_0000_0000, 0x3FFF);
    let n1 = raw(0x8000_0000_0000_0000, 0xBFFF);
    let p2 = raw(0x8000_0000_0000_0000, 0x4000);
    let n2 = raw(0x8000_0000_0000_0000, 0xC000);

    for (name, rc, source, expected, expected_c1) in [
        ("nearest +1.5", 0u16, p15, p2, true),
        ("nearest -1.5", 0, n15, n2, true),
        ("down +1.5", 1, p15, p1, false),
        ("down -1.5", 1, n15, n2, true),
        ("up +1.5", 2, p15, p2, true),
        ("up -1.5", 2, n15, n1, false),
        ("truncate +1.5", 3, p15, p1, false),
        ("truncate -1.5", 3, n15, n1, false),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
        ctx.flags.lazy = None;
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word = (x86.x87.control_word & !0x0C00) | (rc << 10);
            x86.x87.data_ptr = 0xCAFE;
            x86.x87.set_logical_raw(0, source);
        }
        execute_lifted_x86(&[0xD9, 0xFC], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.regs[0], expected, "{name}");
            assert_eq!(x86.x87.top(), 0, "{name}: no pop");
            assert_eq!(x86.x87.status_word & 0x0020, 0x0020, "{name}: PE");
            assert_eq!(x86.x87.status_word & 0x0200 != 0, expected_c1, "{name}: C1");
            assert_eq!(x86.x87.instr_ptr, 0x1000, "{name}: FIP");
            assert_eq!(x86.x87.last_opcode, 0x01FC, "{name}: FOP");
            assert_eq!(x86.x87.data_ptr, 0xCAFE, "{name}: FDP unchanged");
        }
        ctx.flags.materialize_all();
        assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7, "{name}: RFLAGS");
    }

    // Ties round to even, including signed zero; already-integral values
    // beyond every host integer width remain bit-for-bit unchanged.
    for (name, source, expected) in [
        ("+0.5 tie", raw(0x8000_0000_0000_0000, 0x3FFE), raw(0, 0)),
        (
            "-0.5 tie",
            raw(0x8000_0000_0000_0000, 0xBFFE),
            raw(0, 0x8000),
        ),
        (
            "huge integral",
            raw(0x8000_0000_0001_2345, 0x404F),
            raw(0x8000_0000_0001_2345, 0x404F),
        ),
        ("negative zero", raw(0, 0x8000), raw(0, 0x8000)),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.set_logical_raw(0, source);
        }
        execute_lifted_x86(&[0xD9, 0xFC], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.regs[0], expected, "{name}");
            assert_eq!(
                x86.x87.status_word & 0x0221,
                if name.contains("tie") { 0x0020 } else { 0 },
                "{name}"
            );
        }
    }

    let qnan = raw(0xC123_4567_89AB_CDEF, 0xFFFF);
    let snan = raw(0x8123_4567_89AB_CDEF, 0x7FFF);
    let quieted_snan = raw(0xC123_4567_89AB_CDEF, 0x7FFF);
    let unsupported = raw(0x4123_4567_89AB_CDEF, 0x4000);
    let infinity = raw(0x8000_0000_0000_0000, 0xFFFF);
    for (name, source, expected, expected_ie) in [
        ("quiet NaN", qnan, qnan, false),
        ("signaling NaN", snan, quieted_snan, true),
        (
            "unsupported",
            unsupported,
            crate::context::X86X87State::INDEFINITE,
            true,
        ),
        ("infinity", infinity, infinity, false),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.set_logical_raw_tagged(0, source, 2);
        }
        execute_lifted_x86(&[0xD9, 0xFC], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.regs[0], expected, "{name}");
            assert_eq!(x86.x87.status_word & 1 != 0, expected_ie, "{name}: IE");
            assert_eq!(x86.x87.status_word & 0x0220, 0, "{name}: no PE/C1");
        }
    }

    // Masked #D permits rounding and subsequent #P accrual. Unmasked #D
    // has higher priority and suppresses the result and #P.
    let denormal = raw(1, 0);
    for source in [denormal, raw(0x8000_0000_0000_0001, 0)] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.set_logical_raw(0, source);
        }
        execute_lifted_x86(&[0xD9, 0xFC], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.regs[0], raw(0, 0));
            assert_eq!(x86.x87.status_word & 0x0022, 0x0022);
        }
    }
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87.control_word &= !0x0002;
        x86.x87.set_logical_raw(0, denormal);
    }
    execute_lifted_x86(&[0xD9, 0xFC], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.regs[0], denormal);
        assert_eq!(x86.x87.status_word & 0x80A2, 0x8082);
    }

    // Unmasked #IA suppresses quieting/replacement. Unmasked #P is a
    // post-computation exception and therefore retains the rounded result.
    for source in [snan, unsupported] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
            x86.x87.control_word &= !0x0001;
            x86.x87.set_logical_raw_tagged(0, source, 2);
        }
        execute_lifted_x86(&[0xD9, 0xFC], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.regs[0], source);
            assert_eq!(x86.x87.status_word & 0x80A1, 0x8081);
        }
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0020;
        x86.x87.set_logical_raw(0, p15);
    }
    execute_lifted_x86(&[0xD9, 0xFC], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.regs[0], p2);
        assert_eq!(x86.x87.status_word & 0x82A0, 0x82A0);
    }

    // A masked empty-stack source installs indefinite without changing
    // TOP. With IM clear, both tag and payload remain unchanged.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
    }
    execute_lifted_x86(&[0xD9, 0xFC], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 0);
        assert_eq!(x86.x87.regs[0], crate::context::X86X87State::INDEFINITE);
        assert_eq!(x86.x87.physical_tag(0), 2);
        assert_eq!(x86.x87.status_word & 0x8241, 0x0041);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0001;
        x86.x87.regs[0] = p1;
    }
    execute_lifted_x86(&[0xD9, 0xFC], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.regs[0], p1);
        assert_eq!(x86.x87.physical_tag(0), 3);
        assert_eq!(x86.x87.status_word & 0x82C1, 0x80C1);
    }
}
#[test]
fn lifted_x87_fxtract_exact_decomposition_special_values_and_stack_faults() {
    fn raw(significand: u64, exponent_sign: u16) -> [u8; 10] {
        SmirInterpreter::x86_x87_from_raw_parts(significand, exponent_sign)
    }
    fn results(ctx: &SmirContext) -> ([u8; 10], [u8; 10]) {
        match &ctx.arch_regs {
            ArchRegState::X86_64(x86) => (
                x86.x87.regs[x86.x87.physical_index(0)],
                x86.x87.regs[x86.x87.physical_index(1)],
            ),
            _ => unreachable!(),
        }
    }

    let p6 = raw(0xC000_0000_0000_0000, 0x4001);
    let n6 = raw(0xC000_0000_0000_0000, 0xC001);
    let p2 = raw(0x8000_0000_0000_0000, 0x4000);
    let p15 = raw(0xC000_0000_0000_0000, 0x3FFF);
    let n15 = raw(0xC000_0000_0000_0000, 0xBFFF);
    for (name, source, significand, exponent) in [
        ("positive six", p6, p15, p2),
        ("negative six", n6, n15, p2),
        (
            "maximum normal exponent",
            raw(0xFEDC_BA98_7654_3210, 0x7FFE),
            raw(0xFEDC_BA98_7654_3210, 0x3FFF),
            SmirInterpreter::x86_x87_from_i64(16_383),
        ),
        (
            "minimum true denormal",
            raw(1, 0),
            raw(0x8000_0000_0000_0000, 0x3FFF),
            SmirInterpreter::x86_x87_from_i64(-16_445),
        ),
        (
            "pseudo-denormal",
            raw(0x8000_0000_0000_0001, 0),
            raw(0x8000_0000_0000_0001, 0x3FFF),
            SmirInterpreter::x86_x87_from_i64(-16_382),
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
        ctx.flags.lazy = None;
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.data_ptr = 0xCAFE;
            x86.x87.set_logical_raw(0, source);
        }
        execute_lifted_x86(&[0xD9, 0xF4], &mut ctx, &mut memory);
        assert_eq!(results(&ctx), (significand, exponent), "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), 7, "{name}: push");
            assert_eq!(
                x86.x87.status_word & 0x0002,
                if source[8] == 0 && source[9] & 0x7F == 0 {
                    0x0002
                } else {
                    0
                },
                "{name}: DE"
            );
            assert_eq!(x86.x87.status_word & 0x0261, 0, "{name}: IE/PE/C1");
            assert_eq!(x86.x87.instr_ptr, 0x1000, "{name}: FIP");
            assert_eq!(x86.x87.last_opcode, 0x01F4, "{name}: FOP");
            assert_eq!(x86.x87.data_ptr, 0xCAFE, "{name}: FDP unchanged");
        }
        ctx.flags.materialize_all();
        assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7, "{name}: RFLAGS");
    }

    let pzero = raw(0, 0);
    let nzero = raw(0, 0x8000);
    let negative_infinity = raw(0x8000_0000_0000_0000, 0xFFFF);
    let positive_infinity = raw(0x8000_0000_0000_0000, 0x7FFF);
    let qnan = raw(0xC123_4567_89AB_CDEF, 0xFFFF);
    let snan = raw(0x8123_4567_89AB_CDEF, 0x7FFF);
    let quiet_snan = raw(0xC123_4567_89AB_CDEF, 0x7FFF);
    let unsupported = raw(0x4123_4567_89AB_CDEF, 0x4000);
    for (name, source, expected, exceptions) in [
        (
            "positive zero",
            pzero,
            (pzero, negative_infinity),
            0x0004u16,
        ),
        ("negative zero", nzero, (nzero, negative_infinity), 0x0004),
        (
            "negative infinity",
            negative_infinity,
            (negative_infinity, positive_infinity),
            0,
        ),
        ("quiet NaN", qnan, (qnan, qnan), 0),
        ("signaling NaN", snan, (quiet_snan, quiet_snan), 0x0001),
        (
            "unsupported",
            unsupported,
            (
                crate::context::X86X87State::INDEFINITE,
                crate::context::X86X87State::INDEFINITE,
            ),
            0x0001,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.set_logical_raw_tagged(0, source, 2);
        }
        execute_lifted_x86(&[0xD9, 0xF4], &mut ctx, &mut memory);
        assert_eq!(results(&ctx), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), 7, "{name}: push");
            assert_eq!(x86.x87.status_word & 0x0007, exceptions, "{name}");
            assert_eq!(x86.x87.status_word & 0x0260, 0, "{name}: no PE/C1");
        }
    }

    // Invalid, denormal, and zero-divide are pre-computation exceptions:
    // clearing the corresponding mask suppresses the push and both writes.
    for (name, source, mask, exception) in [
        ("SNaN", snan, 0x0001u16, 0x0001u16),
        ("denormal", raw(1, 0), 0x0002, 0x0002),
        ("zero", pzero, 0x0004, 0x0004),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word &= !mask;
            x86.x87.set_logical_raw_tagged(0, source, 2);
        }
        let before = match &ctx.arch_regs {
            ArchRegState::X86_64(x86) => x86.x87.clone(),
            _ => unreachable!(),
        };
        execute_lifted_x86(&[0xD9, 0xF4], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), before.top(), "{name}: no push");
            assert_eq!(x86.x87.regs, before.regs, "{name}: operands unchanged");
            assert_eq!(x86.x87.tag_word, before.tag_word, "{name}: tags unchanged");
            assert_eq!(
                x86.x87.status_word & (0x8080 | exception),
                0x8080 | exception
            );
            assert_eq!(x86.x87.status_word & 0x0060, 0, "{name}: no SF/PE");
        }
    }

    // Masked stack underflow/overflow push two indefinite values. The
    // unmasked forms preserve TOP, tags, and operands; C1 distinguishes
    // overflow from underflow.
    for (name, overflow, expected_c1) in [("underflow", false, false), ("overflow", true, true)] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        if overflow {
            if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                x86.x87.set_logical_raw(0, p6);
                x86.x87.set_logical_raw(7, p15);
            }
        }
        execute_lifted_x86(&[0xD9, 0xF4], &mut ctx, &mut memory);
        assert_eq!(
            results(&ctx),
            (
                crate::context::X86X87State::INDEFINITE,
                crate::context::X86X87State::INDEFINITE,
            ),
            "{name}"
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), 7, "{name}: masked push");
            assert_eq!(x86.x87.status_word & 0x0041, 0x0041, "{name}: IE/SF");
            assert_eq!(x86.x87.status_word & 0x0200 != 0, expected_c1, "{name}: C1");
        }

        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word &= !1;
            if overflow {
                x86.x87.set_logical_raw(0, p6);
                x86.x87.set_logical_raw(7, p15);
            }
        }
        let before = match &ctx.arch_regs {
            ArchRegState::X86_64(x86) => x86.x87.clone(),
            _ => unreachable!(),
        };
        execute_lifted_x86(&[0xD9, 0xF4], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), before.top(), "{name}: unmasked no push");
            assert_eq!(x86.x87.regs, before.regs, "{name}: operands unchanged");
            assert_eq!(x86.x87.tag_word, before.tag_word, "{name}: tags unchanged");
            assert_eq!(x86.x87.status_word & 0x80C1, 0x80C1, "{name}: pending #IS");
            assert_eq!(x86.x87.status_word & 0x0200 != 0, expected_c1, "{name}: C1");
        }
    }
}
#[test]
fn lifted_x87_fscale_exact_scaling_rounding_exceptions_and_reconstruction() {
    fn raw(significand: u64, exponent_sign: u16) -> [u8; 10] {
        SmirInterpreter::x86_x87_from_raw_parts(significand, exponent_sign)
    }
    fn seed(ctx: &mut SmirContext, st0: [u8; 10], st1: [u8; 10]) {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.set_logical_raw(0, st0);
            x86.x87.set_logical_raw(1, st1);
        }
    }
    fn st0(ctx: &SmirContext) -> [u8; 10] {
        match &ctx.arch_regs {
            ArchRegState::X86_64(x86) => x86.x87.regs[x86.x87.physical_index(0)],
            _ => unreachable!(),
        }
    }

    let one = SmirInterpreter::x86_x87_from_i64(1);
    let two = SmirInterpreter::x86_x87_from_i64(2);
    let minus_one = SmirInterpreter::x86_x87_from_i64(-1);
    let minus_64 = SmirInterpreter::x86_x87_from_i64(-64);
    let p15 = raw(0xC000_0000_0000_0000, 0x3FFF);
    let p6 = raw(0xC000_0000_0000_0000, 0x4001);
    let p375 = raw(0xC000_0000_0000_0000, 0x3FFD);
    let p25 = raw(0xA000_0000_0000_0000, 0x4000);
    let n25 = raw(0xA000_0000_0000_0000, 0xC000);

    for (name, value, scale, expected) in [
        ("positive integral scale", p15, two, p6),
        ("fraction truncates toward zero", p15, p25, p6),
        ("negative fraction truncates toward zero", p15, n25, p375),
        ("zero scale", p15, raw(0, 0x8000), p15),
        (
            "PC does not narrow significand",
            raw(0x8000_0000_0000_0001, 0x3FFF),
            one,
            raw(0x8000_0000_0000_0001, 0x4000),
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
        ctx.flags.lazy = None;
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word &= !0x0300; // PC=24, irrelevant to FSCALE
            x86.x87.data_ptr = 0xCAFE;
        }
        seed(&mut ctx, value, scale);
        execute_lifted_x86(&[0xD9, 0xFD], &mut ctx, &mut memory);
        assert_eq!(st0(&ctx), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), 0, "{name}: no pop");
            assert_eq!(x86.x87.status_word & 0x023F, 0, "{name}: exact");
            assert_eq!(x86.x87.instr_ptr, 0x1000, "{name}: FIP");
            assert_eq!(x86.x87.last_opcode, 0x01FD, "{name}: FOP");
            assert_eq!(x86.x87.data_ptr, 0xCAFE, "{name}: FDP unchanged");
        }
        ctx.flags.materialize_all();
        assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7, "{name}: RFLAGS");
    }

    // Masked overflow selects infinity or maximum finite according to RC;
    // C1 identifies the magnitude increment.
    let max = raw(u64::MAX, 0x7FFE);
    let nmax = raw(u64::MAX, 0xFFFE);
    let pinf = raw(0x8000_0000_0000_0000, 0x7FFF);
    let ninf = raw(0x8000_0000_0000_0000, 0xFFFF);
    for (name, rc, value, expected, expected_c1) in [
        ("nearest +overflow", 0u16, max, pinf, true),
        ("nearest -overflow", 0, nmax, ninf, true),
        ("down +overflow", 1, max, max, false),
        ("down -overflow", 1, nmax, ninf, true),
        ("up +overflow", 2, max, pinf, true),
        ("up -overflow", 2, nmax, nmax, false),
        ("zero +overflow", 3, max, max, false),
        ("zero -overflow", 3, nmax, nmax, false),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word = (x86.x87.control_word & !0x0C00) | (rc << 10);
        }
        seed(&mut ctx, value, one);
        execute_lifted_x86(&[0xD9, 0xFD], &mut ctx, &mut memory);
        assert_eq!(st0(&ctx), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x0028, 0x0028, "{name}: OE/PE");
            assert_eq!(x86.x87.status_word & 0x0200 != 0, expected_c1, "{name}: C1");
        }
    }

    // Half a minimum subnormal exercises every RC direction and signed
    // zero. An exactly representable denormal does not raise UE or PE.
    let min_normal = raw(0x8000_0000_0000_0000, 0x0001);
    let nmin_normal = raw(0x8000_0000_0000_0000, 0x8001);
    let pzero = raw(0, 0);
    let nzero = raw(0, 0x8000);
    let pmin_subnormal = raw(1, 0);
    let nmin_subnormal = raw(1, 0x8000);
    for (name, rc, value, expected, expected_c1) in [
        ("nearest +half-min", 0u16, min_normal, pzero, false),
        ("nearest -half-min", 0, nmin_normal, nzero, false),
        ("down +half-min", 1, min_normal, pzero, false),
        ("down -half-min", 1, nmin_normal, nmin_subnormal, true),
        ("up +half-min", 2, min_normal, pmin_subnormal, true),
        ("up -half-min", 2, nmin_normal, nzero, false),
        ("zero +half-min", 3, min_normal, pzero, false),
        ("zero -half-min", 3, nmin_normal, nzero, false),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word = (x86.x87.control_word & !0x0C00) | (rc << 10);
        }
        seed(&mut ctx, value, minus_64);
        execute_lifted_x86(&[0xD9, 0xFD], &mut ctx, &mut memory);
        assert_eq!(st0(&ctx), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x0030, 0x0030, "{name}: UE/PE");
            assert_eq!(x86.x87.status_word & 0x0200 != 0, expected_c1, "{name}: C1");
        }
    }
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(1);
    seed(&mut ctx, min_normal, minus_one);
    execute_lifted_x86(&[0xD9, 0xFD], &mut ctx, &mut memory);
    assert_eq!(st0(&ctx), raw(0x4000_0000_0000_0000, 0));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.status_word & 0x0030, 0, "exact tiny result");
    }

    // A denormal in either position raises DE. A masked denormal ST(0) is
    // normalized when scaling permits it; a denormal ST(1) truncates to 0.
    for (name, value, scale, expected) in [
        (
            "denormal destination",
            raw(0x4000_0000_0000_0000, 0),
            one,
            min_normal,
        ),
        ("denormal scale factor", one, raw(1, 0), one),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        seed(&mut ctx, value, scale);
        execute_lifted_x86(&[0xD9, 0xFD], &mut ctx, &mut memory);
        assert_eq!(st0(&ctx), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x0032, 0x0002, "{name}: DE only");
        }
    }

    // Unmasked register-result overflow/underflow stores Intel's exponent-
    // biased response rather than suppressing the destination write.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0008;
    }
    seed(&mut ctx, max, one);
    execute_lifted_x86(&[0xD9, 0xFD], &mut ctx, &mut memory);
    assert_eq!(st0(&ctx), raw(u64::MAX, 0x1FFF));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.status_word & 0x82A8, 0x80A8);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0010;
    }
    seed(&mut ctx, min_normal, minus_64);
    execute_lifted_x86(&[0xD9, 0xFD], &mut ctx, &mut memory);
    assert_eq!(st0(&ctx), raw(0x8000_0000_0000_0000, 0x5FC1));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.status_word & 0x82B0, 0x80B0);
    }

    // Scaling beyond the +/-24,576 unmasked-response bias saturates to
    // signed infinity/zero. PM independently requests ES/B even when the
    // corresponding range exception remains masked.
    for (name, scale, unmask, expected, expected_flags) in [
        (
            "massive unmasked overflow",
            SmirInterpreter::x86_x87_from_i64(50_000),
            0x0008u16,
            pinf,
            0x80A8u16,
        ),
        (
            "massive unmasked underflow",
            SmirInterpreter::x86_x87_from_i64(-50_000),
            0x0010,
            pzero,
            0x80B0,
        ),
        (
            "masked overflow with PM clear",
            SmirInterpreter::x86_x87_from_i64(50_000),
            0x0020,
            pinf,
            0x82A8,
        ),
        (
            "masked underflow with PM clear",
            SmirInterpreter::x86_x87_from_i64(-50_000),
            0x0020,
            pzero,
            0x80B0,
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
            x86.x87.control_word &= !unmask;
        }
        seed(&mut ctx, one, scale);
        execute_lifted_x86(&[0xD9, 0xFD], &mut ctx, &mut memory);
        assert_eq!(st0(&ctx), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x82B8, expected_flags, "{name}");
        }
    }

    // Infinity, zero, NaN, and unsupported matrices do not report range
    // exceptions; invalid combinations use canonical indefinite.
    let qnan = raw(0xC123_4567_89AB_CDEF, 0x7FFF);
    let snan = raw(0x8123_4567_89AB_CDEF, 0x7FFF);
    let quiet_snan = raw(0xC123_4567_89AB_CDEF, 0x7FFF);
    let unsupported = raw(0x4123_4567_89AB_CDEF, 0x4000);
    for (name, value, scale, expected, expected_ie) in [
        ("finite times +infinity", one, pinf, pinf, false),
        ("finite times -infinity", one, ninf, pzero, false),
        (
            "zero times +infinity",
            pzero,
            pinf,
            crate::context::X86X87State::INDEFINITE,
            true,
        ),
        (
            "infinity times -infinity",
            pinf,
            ninf,
            crate::context::X86X87State::INDEFINITE,
            true,
        ),
        ("quiet NaN scale factor", one, qnan, qnan, false),
        ("signaling NaN scale factor", one, snan, quiet_snan, true),
        (
            "unsupported scale factor",
            one,
            unsupported,
            crate::context::X86X87State::INDEFINITE,
            true,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        seed(&mut ctx, value, scale);
        execute_lifted_x86(&[0xD9, 0xFD], &mut ctx, &mut memory);
        assert_eq!(st0(&ctx), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 1 != 0, expected_ie, "{name}: IE");
            assert_eq!(x86.x87.status_word & 0x0238, 0, "{name}: no range/PE/C1");
        }
    }

    // Unmasked invalid/denormal and unmasked stack faults suppress ST(0),
    // while their masked forms replace it with indefinite as applicable.
    for (name, value, scale, mask, exception) in [
        ("invalid", one, snan, 0x0001u16, 0x0001u16),
        ("denormal", one, raw(1, 0), 0x0002, 0x0002),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word &= !mask;
        }
        seed(&mut ctx, value, scale);
        execute_lifted_x86(&[0xD9, 0xFD], &mut ctx, &mut memory);
        assert_eq!(st0(&ctx), value, "{name}: result suppressed");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                x86.x87.status_word & (0x8080 | exception),
                0x8080 | exception
            );
        }
    }
    for missing_st0 in [true, false] {
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            if missing_st0 {
                x86.x87.set_logical_raw(1, one);
            } else {
                x86.x87.set_logical_raw(0, one);
            }
        }
        execute_lifted_x86(&[0xD9, 0xFD], &mut ctx, &mut memory);
        assert_eq!(st0(&ctx), crate::context::X86X87State::INDEFINITE);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x0241, 0x0041);
        }
    }
    let mut ctx = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87.control_word &= !1;
        x86.x87.set_logical_raw(0, one);
    }
    execute_lifted_x86(&[0xD9, 0xFD], &mut ctx, &mut memory);
    assert_eq!(st0(&ctx), one);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.status_word & 0x80C1, 0x80C1);
    }

    // The documented FXTRACT/FSCALE composition reconstructs the original
    // binary80 value exactly without changing the extracted exponent.
    let mut ctx = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87
            .set_logical_raw(0, raw(0xFEDC_BA98_7654_3210, 0xC123));
    }
    execute_lifted_x86(&[0xD9, 0xF4], &mut ctx, &mut memory);
    let exponent_before = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.x87.regs[x86.x87.physical_index(1)],
        _ => unreachable!(),
    };
    execute_lifted_x86(&[0xD9, 0xFD], &mut ctx, &mut memory);
    assert_eq!(st0(&ctx), raw(0xFEDC_BA98_7654_3210, 0xC123));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.regs[x86.x87.physical_index(1)], exponent_before);
    }
}
#[test]
fn lifted_x87_fsqrt_exact_pc_rc_special_and_exception_semantics() {
    fn raw(significand: u64, exponent_sign: u16) -> [u8; 10] {
        SmirInterpreter::x86_x87_from_raw_parts(significand, exponent_sign)
    }
    fn st0(ctx: &SmirContext) -> [u8; 10] {
        match &ctx.arch_regs {
            ArchRegState::X86_64(x86) => x86.x87.regs[x86.x87.physical_index(0)],
            _ => unreachable!(),
        }
    }

    let two = raw(0x8000_0000_0000_0000, 0x4000);
    for (name, pc, rc, expected, expected_c1) in [
        (
            "PC24 nearest",
            0u16,
            0u16,
            raw(0xB504_F300_0000_0000, 0x3FFF),
            false,
        ),
        ("PC24 down", 0, 1, raw(0xB504_F300_0000_0000, 0x3FFF), false),
        ("PC24 up", 0, 2, raw(0xB504_F400_0000_0000, 0x3FFF), true),
        ("PC24 zero", 0, 3, raw(0xB504_F300_0000_0000, 0x3FFF), false),
        (
            "reserved PC nearest",
            1,
            0,
            raw(0xB504_F333_F9DE_6484, 0x3FFF),
            false,
        ),
        (
            "reserved PC up",
            1,
            2,
            raw(0xB504_F333_F9DE_6485, 0x3FFF),
            true,
        ),
        (
            "PC53 nearest",
            2,
            0,
            raw(0xB504_F333_F9DE_6800, 0x3FFF),
            true,
        ),
        ("PC53 down", 2, 1, raw(0xB504_F333_F9DE_6000, 0x3FFF), false),
        ("PC53 up", 2, 2, raw(0xB504_F333_F9DE_6800, 0x3FFF), true),
        ("PC53 zero", 2, 3, raw(0xB504_F333_F9DE_6000, 0x3FFF), false),
        (
            "PC64 nearest",
            3,
            0,
            raw(0xB504_F333_F9DE_6484, 0x3FFF),
            false,
        ),
        ("PC64 down", 3, 1, raw(0xB504_F333_F9DE_6484, 0x3FFF), false),
        ("PC64 up", 3, 2, raw(0xB504_F333_F9DE_6485, 0x3FFF), true),
        ("PC64 zero", 3, 3, raw(0xB504_F333_F9DE_6484, 0x3FFF), false),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
        ctx.flags.lazy = None;
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word = (x86.x87.control_word & !0x0F00) | (pc << 8) | (rc << 10);
            x86.x87.data_ptr = 0xCAFE;
            x86.x87.set_logical_raw(0, two);
        }
        execute_lifted_x86(&[0xD9, 0xFA], &mut ctx, &mut memory);
        assert_eq!(st0(&ctx), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x0020, 0x0020, "{name}: PE");
            assert_eq!(x86.x87.status_word & 0x0200 != 0, expected_c1, "{name}: C1");
            assert_eq!(x86.x87.top(), 0, "{name}: no pop");
            assert_eq!(x86.x87.instr_ptr, 0x1000, "{name}: FIP");
            assert_eq!(x86.x87.last_opcode, 0x01FA, "{name}: FOP");
            assert_eq!(x86.x87.data_ptr, 0xCAFE, "{name}: FDP unchanged");
        }
        ctx.flags.materialize_all();
        assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7, "{name}: RFLAGS");
    }

    // Perfect squares are exact across exponent parity and PC settings.
    for (name, source, expected) in [
        (
            "four",
            raw(0x8000_0000_0000_0000, 0x4001),
            raw(0x8000_0000_0000_0000, 0x4000),
        ),
        (
            "quarter",
            raw(0x8000_0000_0000_0000, 0x3FFD),
            raw(0x8000_0000_0000_0000, 0x3FFE),
        ),
        (
            "maximum exact power",
            raw(0x8000_0000_0000_0000, 0x7FFD),
            raw(0x8000_0000_0000_0000, 0x5FFE),
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word &= !0x0300; // PC24 must still be exact
            x86.x87.set_logical_raw(0, source);
        }
        execute_lifted_x86(&[0xD9, 0xFA], &mut ctx, &mut memory);
        assert_eq!(st0(&ctx), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x023F, 0, "{name}: exact");
        }
    }

    // Denormals normalize before the root. The minimum denormal has an odd
    // true exponent; a pseudo-denormal just above minimum normal rounds to
    // exactly 2^-8191 while retaining DE and PE.
    for (name, source, expected, expected_flags) in [
        (
            "minimum denormal",
            raw(1, 0),
            raw(0xB504_F333_F9DE_6484, 0x1FE0),
            0x0022u16,
        ),
        (
            "pseudo-denormal",
            raw(0x8000_0000_0000_0001, 0),
            raw(0x8000_0000_0000_0000, 0x2000),
            0x0022,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.set_logical_raw(0, source);
        }
        execute_lifted_x86(&[0xD9, 0xFA], &mut ctx, &mut memory);
        assert_eq!(st0(&ctx), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x023F, expected_flags, "{name}");
        }
    }

    let nzero = raw(0, 0x8000);
    let pinf = raw(0x8000_0000_0000_0000, 0x7FFF);
    let ninf = raw(0x8000_0000_0000_0000, 0xFFFF);
    let negative = raw(0x8000_0000_0000_0000, 0xBFFF);
    let qnan = raw(0xC123_4567_89AB_CDEF, 0xFFFF);
    let snan = raw(0x8123_4567_89AB_CDEF, 0x7FFF);
    let quiet_snan = raw(0xC123_4567_89AB_CDEF, 0x7FFF);
    let unsupported = raw(0x4123_4567_89AB_CDEF, 0x4000);
    for (name, source, expected, expected_ie) in [
        ("negative zero", nzero, nzero, false),
        ("positive infinity", pinf, pinf, false),
        (
            "negative infinity",
            ninf,
            crate::context::X86X87State::INDEFINITE,
            true,
        ),
        (
            "negative finite",
            negative,
            crate::context::X86X87State::INDEFINITE,
            true,
        ),
        ("quiet NaN", qnan, qnan, false),
        ("signaling NaN", snan, quiet_snan, true),
        (
            "unsupported",
            unsupported,
            crate::context::X86X87State::INDEFINITE,
            true,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.set_logical_raw_tagged(0, source, 2);
        }
        execute_lifted_x86(&[0xD9, 0xFA], &mut ctx, &mut memory);
        assert_eq!(st0(&ctx), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 1 != 0, expected_ie, "{name}: IE");
            assert_eq!(
                x86.x87.status_word & 0x023E,
                0,
                "{name}: no other exception/C1"
            );
        }
    }

    // Invalid and denormal are pre-computation exceptions and suppress the
    // destination when unmasked. Precision is post-computation and commits.
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(1);
    for (name, source, mask, exception) in [
        ("invalid", negative, 0x0001u16, 0x0001u16),
        ("denormal", raw(1, 0), 0x0002, 0x0002),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
            x86.x87.control_word &= !mask;
            x86.x87.set_logical_raw(0, source);
        }
        execute_lifted_x86(&[0xD9, 0xFA], &mut ctx, &mut memory);
        assert_eq!(st0(&ctx), source, "{name}: suppressed");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                x86.x87.status_word & (0x8080 | exception),
                0x8080 | exception
            );
            assert_eq!(x86.x87.status_word & 0x0020, 0, "{name}: no PE");
        }
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0020;
        x86.x87.set_logical_raw(0, two);
    }
    execute_lifted_x86(&[0xD9, 0xFA], &mut ctx, &mut memory);
    assert_eq!(st0(&ctx), raw(0xB504_F333_F9DE_6484, 0x3FFF));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.status_word & 0x80A0, 0x80A0);
    }

    // Empty-stack masked response installs indefinite; IM clear suppresses
    // the write while retaining the original empty tag and payload.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
    }
    execute_lifted_x86(&[0xD9, 0xFA], &mut ctx, &mut memory);
    assert_eq!(st0(&ctx), crate::context::X86X87State::INDEFINITE);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.status_word & 0x0241, 0x0041);
        assert_eq!(x86.x87.physical_tag(0), 2);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !1;
        x86.x87.regs[0] = two;
    }
    execute_lifted_x86(&[0xD9, 0xFA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.regs[0], two);
        assert_eq!(x86.x87.physical_tag(0), 3);
        assert_eq!(x86.x87.status_word & 0x80C1, 0x80C1);
    }
}
