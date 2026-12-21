use super::*;

#[test]
fn lifted_x87_fdiv_fdivr_exact_rounding_special_fault_and_pop_semantics() {
    fn raw(significand: u64, exponent_sign: u16) -> [u8; 10] {
        SmirInterpreter::x86_x87_from_raw_parts(significand, exponent_sign)
    }
    fn value(value: i64) -> [u8; 10] {
        SmirInterpreter::x86_x87_from_i64(value)
    }
    fn seed(ctx: &mut SmirContext, st0: [u8; 10], st1: [u8; 10]) {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.set_logical_raw(0, st0);
            x86.x87.set_logical_raw(1, st1);
        }
    }
    fn logical(ctx: &SmirContext, st: u8) -> [u8; 10] {
        match &ctx.arch_regs {
            ArchRegState::X86_64(x86) => x86.x87.regs[x86.x87.physical_index(st)],
            _ => unreachable!(),
        }
    }

    let one = value(1);
    let three = value(3);
    let four = value(4);
    let twelve = value(12);
    let quarter = raw(0x8000_0000_0000_0000, 0x3FFD);
    let negative_quarter = raw(0x8000_0000_0000_0000, 0xBFFD);

    // All six register direction/pop forms use the documented dividend
    // and divisor, including the no-operand pop aliases.
    for (name, bytes, st0, st1, expected_st0, expected_st1) in [
        (
            "FDIV ST0,ST1",
            &[0xD8, 0xF1][..],
            twelve,
            three,
            four,
            three,
        ),
        (
            "FDIV ST1,ST0",
            &[0xDC, 0xF9][..],
            three,
            twelve,
            three,
            four,
        ),
        (
            "FDIVR ST0,ST1",
            &[0xD8, 0xF9][..],
            three,
            twelve,
            four,
            twelve,
        ),
        (
            "FDIVR ST1,ST0",
            &[0xDC, 0xF1][..],
            three,
            twelve,
            three,
            quarter,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        seed(&mut ctx, st0, st1);
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected_st0, "{name}: ST0");
        assert_eq!(logical(&ctx, 1), expected_st1, "{name}: ST1");
    }
    for (name, bytes, expected) in [
        ("FDIVP", &[0xDE, 0xF9][..], four),
        ("FDIVRP", &[0xDE, 0xF1][..], quarter),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        seed(&mut ctx, three, twelve);
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), 1, "{name}: pop");
        }
    }

    // All eight memory forms retain floating class metadata and exact
    // signed-integer conversion before ordinary or reverse division.
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    for (name, bytes, source, expected, fop) in [
        (
            "FDIV m32",
            &[0xD8, 0x30][..],
            3.0f32.to_bits().to_le_bytes().to_vec(),
            four,
            0x0030,
        ),
        (
            "FDIVR m32",
            &[0xD8, 0x38][..],
            3.0f32.to_bits().to_le_bytes().to_vec(),
            quarter,
            0x0038,
        ),
        (
            "FDIV m64",
            &[0xDC, 0x30][..],
            3.0f64.to_bits().to_le_bytes().to_vec(),
            four,
            0x0430,
        ),
        (
            "FDIVR m64",
            &[0xDC, 0x38][..],
            3.0f64.to_bits().to_le_bytes().to_vec(),
            quarter,
            0x0438,
        ),
        (
            "FIDIV m16",
            &[0xDE, 0x30][..],
            (-3i16).to_le_bytes().to_vec(),
            value(-4),
            0x0630,
        ),
        (
            "FIDIVR m16",
            &[0xDE, 0x38][..],
            (-3i16).to_le_bytes().to_vec(),
            negative_quarter,
            0x0638,
        ),
        (
            "FIDIV m32",
            &[0xDA, 0x30][..],
            (-3i32).to_le_bytes().to_vec(),
            value(-4),
            0x0230,
        ),
        (
            "FIDIVR m32",
            &[0xDA, 0x38][..],
            (-3i32).to_le_bytes().to_vec(),
            negative_quarter,
            0x0238,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(0x200);
        ctx.write_vreg(rax, 0x100);
        memory.write(0x100, &source).unwrap();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.set_logical_raw(0, twelve);
        }
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x023F, 0, "{name}: exact");
            assert_eq!(x86.x87.data_ptr, 0x100, "{name}: FDP");
            assert_eq!(x86.x87.last_opcode, fop, "{name}: FOP");
        }
    }

    // 1/3 produces a nonzero exact remainder. Expected payloads cover all
    // PC encodings and all RC modes without a host-FP oracle.
    for (pc, nearest, down, up) in [
        (
            0u16,
            raw(0xAAAA_AB00_0000_0000, 0x3FFD),
            raw(0xAAAA_AA00_0000_0000, 0x3FFD),
            raw(0xAAAA_AB00_0000_0000, 0x3FFD),
        ),
        (
            1,
            raw(0xAAAA_AAAA_AAAA_AAAB, 0x3FFD),
            raw(0xAAAA_AAAA_AAAA_AAAA, 0x3FFD),
            raw(0xAAAA_AAAA_AAAA_AAAB, 0x3FFD),
        ),
        (
            2,
            raw(0xAAAA_AAAA_AAAA_A800, 0x3FFD),
            raw(0xAAAA_AAAA_AAAA_A800, 0x3FFD),
            raw(0xAAAA_AAAA_AAAA_B000, 0x3FFD),
        ),
        (
            3,
            raw(0xAAAA_AAAA_AAAA_AAAB, 0x3FFD),
            raw(0xAAAA_AAAA_AAAA_AAAA, 0x3FFD),
            raw(0xAAAA_AAAA_AAAA_AAAB, 0x3FFD),
        ),
    ] {
        for rc in 0u16..4 {
            let mut ctx = SmirContext::new_x86_64();
            let mut memory = FlatMemory::new(1);
            ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
            ctx.flags.lazy = None;
            if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                x86.x87.control_word = (x86.x87.control_word & !0x0F00) | (pc << 8) | (rc << 10);
            }
            seed(&mut ctx, one, three);
            execute_lifted_x86(&[0xD8, 0xF1], &mut ctx, &mut memory);
            let expected = match rc {
                0 => nearest,
                1 | 3 => down,
                2 => up,
                _ => unreachable!(),
            };
            assert_eq!(logical(&ctx, 0), expected, "PC={pc} RC={rc}");
            if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
                assert_eq!(x86.x87.status_word & 0x0020, 0x0020);
                assert_eq!(
                    x86.x87.status_word & 0x0200 != 0,
                    expected == up && up != down
                );
            }
            ctx.flags.materialize_all();
            assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);
        }
    }

    // Masked overflow and half-minimum-subnormal underflow are RC- and
    // sign-dependent. Exact minimum subnormal division raises no #U/#P.
    let maximum = raw(u64::MAX, 0x7FFE);
    let negative_maximum = raw(u64::MAX, 0xFFFE);
    let positive_infinity = raw(0x8000_0000_0000_0000, 0x7FFF);
    let negative_infinity = raw(0x8000_0000_0000_0000, 0xFFFF);
    let half = raw(0x8000_0000_0000_0000, 0x3FFE);
    for (name, rc, numerator, expected, expected_c1) in [
        ("nearest +overflow", 0u16, maximum, positive_infinity, true),
        (
            "nearest -overflow",
            0,
            negative_maximum,
            negative_infinity,
            true,
        ),
        ("down +overflow", 1, maximum, maximum, false),
        (
            "down -overflow",
            1,
            negative_maximum,
            negative_infinity,
            true,
        ),
        ("up +overflow", 2, maximum, positive_infinity, true),
        ("up -overflow", 2, negative_maximum, negative_maximum, false),
        ("zero +overflow", 3, maximum, maximum, false),
        (
            "zero -overflow",
            3,
            negative_maximum,
            negative_maximum,
            false,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word = (x86.x87.control_word & !0x0C00) | (rc << 10);
        }
        seed(&mut ctx, numerator, half);
        execute_lifted_x86(&[0xD8, 0xF1], &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x0028, 0x0028, "{name}");
            assert_eq!(x86.x87.status_word & 0x0200 != 0, expected_c1, "{name}");
        }
    }
    let minimum_normal = raw(0x8000_0000_0000_0000, 1);
    let two_pow_63 = raw(0x8000_0000_0000_0000, 0x403E);
    let two_pow_64 = raw(0x8000_0000_0000_0000, 0x403F);
    let positive_zero = raw(0, 0);
    let negative_zero = raw(0, 0x8000);
    let minimum_subnormal = raw(1, 0);
    let negative_minimum_subnormal = raw(1, 0x8000);
    for (name, rc, numerator, expected, expected_c1) in [
        (
            "nearest +half-min",
            0u16,
            minimum_normal,
            positive_zero,
            false,
        ),
        (
            "nearest -half-min",
            0,
            raw(0x8000_0000_0000_0000, 0x8001),
            negative_zero,
            false,
        ),
        ("down +half-min", 1, minimum_normal, positive_zero, false),
        (
            "down -half-min",
            1,
            raw(0x8000_0000_0000_0000, 0x8001),
            negative_minimum_subnormal,
            true,
        ),
        ("up +half-min", 2, minimum_normal, minimum_subnormal, true),
        (
            "up -half-min",
            2,
            raw(0x8000_0000_0000_0000, 0x8001),
            negative_zero,
            false,
        ),
        ("zero +half-min", 3, minimum_normal, positive_zero, false),
        (
            "zero -half-min",
            3,
            raw(0x8000_0000_0000_0000, 0x8001),
            negative_zero,
            false,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word = (x86.x87.control_word & !0x0C00) | (rc << 10);
        }
        seed(&mut ctx, numerator, two_pow_64);
        execute_lifted_x86(&[0xD8, 0xF1], &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x0030, 0x0030, "{name}");
            assert_eq!(x86.x87.status_word & 0x0200 != 0, expected_c1, "{name}");
        }
    }
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(1);
    seed(&mut ctx, minimum_normal, two_pow_63);
    execute_lifted_x86(&[0xD8, 0xF1], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), minimum_subnormal);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.status_word & 0x0030, 0);
    }

    // Invalid, zero-divide, denormal, infinity, and NaN precedence follows
    // Intel's result table. Zero-divide bypasses denormal-numerator #D.
    let qnan = raw(0xC123_4567_89AB_CDEF, 0x7FFF);
    let snan = raw(0x8123_4567_89AB_CDEF, 0x7FFF);
    let quiet_snan = raw(0xC123_4567_89AB_CDEF, 0x7FFF);
    let unsupported = raw(0x4123_4567_89AB_CDEF, 0x4000);
    for (name, lhs, rhs, expected, flags) in [
        (
            "positive zero divide",
            one,
            positive_zero,
            positive_infinity,
            0x0004u16,
        ),
        (
            "negative zero divide",
            one,
            negative_zero,
            negative_infinity,
            0x0004,
        ),
        ("zero numerator", negative_zero, one, negative_zero, 0),
        (
            "infinity over zero",
            positive_infinity,
            positive_zero,
            positive_infinity,
            0,
        ),
        (
            "zero over zero",
            positive_zero,
            positive_zero,
            crate::context::X86X87State::INDEFINITE,
            0x0001,
        ),
        (
            "infinity over infinity",
            positive_infinity,
            positive_infinity,
            crate::context::X86X87State::INDEFINITE,
            0x0001,
        ),
        ("QNaN suppresses zero divide", qnan, positive_zero, qnan, 0),
        ("SNaN", one, snan, quiet_snan, 0x0001),
        (
            "unsupported",
            one,
            unsupported,
            crate::context::X86X87State::INDEFINITE,
            0x0001,
        ),
        (
            "denormal over zero",
            minimum_subnormal,
            positive_zero,
            positive_infinity,
            0x0004,
        ),
        (
            "denormal exact",
            minimum_subnormal,
            one,
            minimum_subnormal,
            0x0002,
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
        }
        seed(&mut ctx, lhs, rhs);
        execute_lifted_x86(&[0xD8, 0xF1], &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x003F, flags, "{name}");
        }
    }

    // Memory widening preserves source-only SNaN/denormal classification,
    // and signed integer zero is converted to architectural +0.
    for (name, bytes, source, destination, expected, flags) in [
        (
            "m32 SNaN",
            &[0xD8, 0x30][..],
            0x7F80_0001u32.to_le_bytes().to_vec(),
            one,
            SmirInterpreter::x86_x87_widen_ieee(0x7FC0_0001, 8, 23).0,
            0x0001u16,
        ),
        (
            "m32 denormal divisor",
            &[0xD8, 0x30][..],
            1u32.to_le_bytes().to_vec(),
            one,
            raw(0x8000_0000_0000_0000, 0x4094),
            0x0002,
        ),
        (
            "QNaN suppresses memory DE",
            &[0xD8, 0x30][..],
            1u32.to_le_bytes().to_vec(),
            qnan,
            qnan,
            0,
        ),
        (
            "FIDIV integer +0",
            &[0xDA, 0x30][..],
            0i32.to_le_bytes().to_vec(),
            value(-1),
            negative_infinity,
            0x0004,
        ),
        (
            "FIDIVR integer +0",
            &[0xDA, 0x38][..],
            0i32.to_le_bytes().to_vec(),
            value(-1),
            negative_zero,
            0,
        ),
    ] {
        let mut source_memory = FlatMemory::new(0x200);
        source_memory.write(0x100, &source).unwrap();
        ctx.write_vreg(rax, 0x100);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
            x86.x87.set_logical_raw(0, destination);
        }
        execute_lifted_x86(bytes, &mut ctx, &mut source_memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x003F, flags, "{name}");
        }
    }

    // Unmasked #Z and #D are pre-computation exceptions; post-computation
    // #O/#U/#P commit the biased/rounded result and FDIVP pop.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0004;
    }
    seed(&mut ctx, positive_zero, one);
    execute_lifted_x86(&[0xDE, 0xF9], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 1), one);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 0);
        assert_eq!(x86.x87.status_word & 0x8084, 0x8084);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0002;
    }
    seed(&mut ctx, minimum_subnormal, one);
    execute_lifted_x86(&[0xDE, 0xF9], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 1), one);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 0);
        assert_eq!(x86.x87.status_word & 0x8086, 0x8082);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0008;
    }
    seed(&mut ctx, half, maximum);
    execute_lifted_x86(&[0xDE, 0xF9], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), raw(u64::MAX, 0x1FFF));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x80A8, 0x80A8);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0010;
    }
    seed(&mut ctx, two_pow_64, minimum_normal);
    execute_lifted_x86(&[0xDE, 0xF9], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), raw(0x8000_0000_0000_0000, 0x5FC1));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x80B0, 0x80B0);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0020;
    }
    seed(&mut ctx, three, one);
    execute_lifted_x86(&[0xDE, 0xF9], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), raw(0xAAAA_AAAA_AAAA_AAAB, 0x3FFD));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x80A0, 0x80A0);
    }

    // Masked stack underflow installs indefinite and pops; unmasked #IS
    // preserves TOP and the empty destination. Memory faults are atomic.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
    }
    execute_lifted_x86(&[0xDE, 0xF9], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), crate::context::X86X87State::INDEFINITE);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x0241, 0x0041);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0001;
    }
    execute_lifted_x86(&[0xDE, 0xF9], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 0);
        assert_eq!(x86.x87.physical_tag(1), 3);
        assert_eq!(x86.x87.status_word & 0x80C1, 0x80C1);
    }

    let mut fault_ctx = SmirContext::new_x86_64();
    fault_ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut fault_ctx.arch_regs {
        x86.x87.instr_ptr = 0xAAAA;
        x86.x87.data_ptr = 0xBBBB;
        x86.x87.last_opcode = 0xCCCC;
        x86.x87.set_logical_raw(0, twelve);
    }
    let before = match &fault_ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.x87.clone(),
        _ => unreachable!(),
    };
    let mut short_memory = FlatMemory::new(0x102);
    let exit = execute_lifted_x86(&[0xDC, 0x30], &mut fault_ctx, &mut short_memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &fault_ctx.arch_regs {
        assert_eq!(x86.x87, before);
    }
}
#[test]
fn lifted_x87_fprem_fprem1_exact_partial_flags_and_exception_semantics() {
    fn raw(significand: u64, exponent_sign: u16) -> [u8; 10] {
        SmirInterpreter::x86_x87_from_raw_parts(significand, exponent_sign)
    }
    fn value(value: i64) -> [u8; 10] {
        SmirInterpreter::x86_x87_from_i64(value)
    }
    fn seed(ctx: &mut SmirContext, st0: [u8; 10], st1: [u8; 10]) {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.set_logical_raw(0, st0);
            x86.x87.set_logical_raw(1, st1);
        }
    }
    fn logical(ctx: &SmirContext, st: u8) -> [u8; 10] {
        match &ctx.arch_regs {
            ArchRegState::X86_64(x86) => x86.x87.regs[x86.x87.physical_index(st)],
            _ => unreachable!(),
        }
    }
    fn condition_codes(ctx: &SmirContext) -> u16 {
        match &ctx.arch_regs {
            ArchRegState::X86_64(x86) => x86.x87.status_word & 0x4700,
            _ => unreachable!(),
        }
    }

    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(1);
    for (name, bytes, dividend, modulus, expected, codes) in [
        (
            "FPREM 7/3",
            &[0xD9, 0xF8][..],
            value(7),
            value(3),
            value(1),
            0x4000u16,
        ),
        (
            "FPREM -7/3",
            &[0xD9, 0xF8][..],
            value(-7),
            value(3),
            value(-1),
            0x4000,
        ),
        (
            "FPREM 7/-3",
            &[0xD9, 0xF8][..],
            value(7),
            value(-3),
            value(1),
            0x4000,
        ),
        (
            "FPREM1 7/2 tie-even",
            &[0xD9, 0xF5][..],
            value(7),
            value(2),
            value(-1),
            0x0100,
        ),
        (
            "FPREM1 5/2 tie-even",
            &[0xD9, 0xF5][..],
            value(5),
            value(2),
            value(1),
            0x4000,
        ),
        (
            "FPREM1 -7/2",
            &[0xD9, 0xF5][..],
            value(-7),
            value(2),
            value(1),
            0x0100,
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
        }
        seed(&mut ctx, dividend, modulus);
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        assert_eq!(logical(&ctx, 1), modulus, "{name}: modulus unchanged");
        assert_eq!(condition_codes(&ctx), codes, "{name}: quotient bits");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x003F, 0, "{name}: exact");
            assert_eq!(
                x86.x87.last_opcode,
                if bytes[1] == 0xF5 { 0x01F5 } else { 0x01F8 }
            );
        }
    }

    // PC and RC are both ignored; 7/2 remains the same exact IEEE
    // remainder and never raises #P under all 16 control combinations.
    for pc in 0u16..4 {
        for rc in 0u16..4 {
            if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                x86.x87 = Default::default();
                x86.x87.control_word = (x86.x87.control_word & !0x0F00) | (pc << 8) | (rc << 10);
            }
            ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
            ctx.flags.lazy = None;
            seed(&mut ctx, value(7), value(2));
            execute_lifted_x86(&[0xD9, 0xF5], &mut ctx, &mut memory);
            assert_eq!(logical(&ctx, 0), value(-1), "PC={pc} RC={rc}");
            assert_eq!(condition_codes(&ctx), 0x0100, "PC={pc} RC={rc}");
            if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
                assert_eq!(x86.x87.status_word & 0x003F, 0);
            }
            ctx.flags.materialize_all();
            assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);
        }
    }

    // N=63 is the maximum conforming partial-reduction width. Incomplete
    // reduction sets C2 while preserving undefined C0/C1/C3; re-execution
    // completes and publishes the low three quotient-magnitude bits.
    let two_pow_100 = raw(0x8000_0000_0000_0000, 0x4063);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.status_word |= 0x4300;
    }
    seed(&mut ctx, two_pow_100, value(3));
    execute_lifted_x86(&[0xD9, 0xF8], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), raw(0x8000_0000_0000_0000, 0x4023));
    assert_eq!(condition_codes(&ctx), 0x4700);
    execute_lifted_x86(&[0xD9, 0xF8], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), value(1));
    assert_eq!(condition_codes(&ctx), 0x0300); // |Q| mod 8 = 5

    // Exact cancellation into the minimum subnormal does not raise #U or
    // #P. Denormal operands raise only #D and remain exactly reducible.
    let minimum_normal = raw(0x8000_0000_0000_0000, 1);
    let minimum_normal_plus_one = raw(0x8000_0000_0000_0001, 1);
    let minimum_subnormal = raw(1, 0);
    for (name, dividend, modulus, expected, expected_codes, flags) in [
        (
            "exact minimum subnormal",
            minimum_normal_plus_one,
            minimum_normal,
            minimum_subnormal,
            0x0200u16,
            0u16,
        ),
        (
            "denormal dividend",
            minimum_subnormal,
            value(3),
            minimum_subnormal,
            0,
            0x0002,
        ),
        (
            "denormal modulus partial",
            value(3),
            minimum_subnormal,
            raw(0, 0),
            0x0400,
            0x0002,
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
        }
        seed(&mut ctx, dividend, modulus);
        execute_lifted_x86(&[0xD9, 0xF8], &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        assert_eq!(condition_codes(&ctx), expected_codes, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x003F, flags, "{name}");
        }
    }

    let positive_zero = raw(0, 0);
    let negative_zero = raw(0, 0x8000);
    let positive_infinity = raw(0x8000_0000_0000_0000, 0x7FFF);
    let qnan = raw(0xC123_4567_89AB_CDEF, 0x7FFF);
    let snan = raw(0x8123_4567_89AB_CDEF, 0x7FFF);
    let quiet_snan = raw(0xC123_4567_89AB_CDEF, 0x7FFF);
    let unsupported = raw(0x4123_4567_89AB_CDEF, 0x4000);
    for (name, dividend, modulus, expected, flags) in [
        (
            "positive zero dividend",
            positive_zero,
            value(3),
            positive_zero,
            0u16,
        ),
        (
            "negative zero dividend",
            negative_zero,
            value(3),
            negative_zero,
            0,
        ),
        ("infinite modulus", value(3), positive_infinity, value(3), 0),
        (
            "infinite dividend",
            positive_infinity,
            value(3),
            crate::context::X86X87State::INDEFINITE,
            0x0001,
        ),
        (
            "zero modulus",
            value(3),
            positive_zero,
            crate::context::X86X87State::INDEFINITE,
            0x0001,
        ),
        ("quiet NaN", qnan, positive_zero, qnan, 0),
        ("signaling NaN", snan, value(3), quiet_snan, 0x0001),
        (
            "unsupported",
            unsupported,
            value(3),
            crate::context::X86X87State::INDEFINITE,
            0x0001,
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
            x86.x87.status_word |= 0x4700;
        }
        seed(&mut ctx, dividend, modulus);
        execute_lifted_x86(&[0xD9, 0xF8], &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        assert_eq!(condition_codes(&ctx), 0, "{name}: complete Q=0");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x003F, flags, "{name}");
        }
    }

    // Unmasked pre-computation exceptions suppress the result and all
    // condition-code updates. Masked and unmasked stack underflow use the
    // standard indefinite/suppression responses.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0001;
        x86.x87.status_word |= 0x4700;
    }
    seed(&mut ctx, positive_infinity, value(3));
    execute_lifted_x86(&[0xD9, 0xF8], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), positive_infinity);
    assert_eq!(condition_codes(&ctx), 0x4700);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.status_word & 0x8081, 0x8081);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0002;
        x86.x87.status_word |= 0x4300;
    }
    seed(&mut ctx, minimum_subnormal, value(3));
    execute_lifted_x86(&[0xD9, 0xF8], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), minimum_subnormal);
    assert_eq!(condition_codes(&ctx), 0x4300);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.status_word & 0x8082, 0x8082);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
    }
    execute_lifted_x86(&[0xD9, 0xF8], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), crate::context::X86X87State::INDEFINITE);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.status_word & 0x0241, 0x0041);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0001;
    }
    execute_lifted_x86(&[0xD9, 0xF5], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.physical_tag(0), 3);
        assert_eq!(x86.x87.status_word & 0x80C1, 0x80C1);
    }
}
