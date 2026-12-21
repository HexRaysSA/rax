use super::*;

#[test]
fn lifted_x87_fmul_fmulp_fimul_exact_rounding_range_fault_and_pop_semantics() {
    fn raw(significand: u64, exponent_sign: u16) -> [u8; 10] {
        SmirInterpreter::x86_x87_from_raw_parts(significand, exponent_sign)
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

    let one = SmirInterpreter::x86_x87_from_i64(1);
    let two = SmirInterpreter::x86_x87_from_i64(2);
    let four = SmirInterpreter::x86_x87_from_i64(4);
    let six = SmirInterpreter::x86_x87_from_i64(6);
    let p15 = raw(0xC000_0000_0000_0000, 0x3FFF);
    let a = raw(0x8000_0000_0000_0001, 0x3FFF);

    // Exact-product rounding is verified at every PC and RC setting against
    // the native binary80 patterns. Reserved PC=01 follows 64-bit precision.
    for (name, pc, rc, expected, expected_c1) in [
        (
            "PC24 nearest",
            0u16,
            0u16,
            raw(0x8000_0000_0000_0000, 0x3FFF),
            false,
        ),
        ("PC24 down", 0, 1, raw(0x8000_0000_0000_0000, 0x3FFF), false),
        ("PC24 up", 0, 2, raw(0x8000_0100_0000_0000, 0x3FFF), true),
        ("PC24 zero", 0, 3, raw(0x8000_0000_0000_0000, 0x3FFF), false),
        (
            "reserved PC nearest",
            1,
            0,
            raw(0x8000_0000_0000_0002, 0x3FFF),
            false,
        ),
        (
            "reserved PC up",
            1,
            2,
            raw(0x8000_0000_0000_0003, 0x3FFF),
            true,
        ),
        (
            "PC53 nearest",
            2,
            0,
            raw(0x8000_0000_0000_0000, 0x3FFF),
            false,
        ),
        ("PC53 down", 2, 1, raw(0x8000_0000_0000_0000, 0x3FFF), false),
        ("PC53 up", 2, 2, raw(0x8000_0000_0000_0800, 0x3FFF), true),
        ("PC53 zero", 2, 3, raw(0x8000_0000_0000_0000, 0x3FFF), false),
        (
            "PC64 nearest",
            3,
            0,
            raw(0x8000_0000_0000_0002, 0x3FFF),
            false,
        ),
        ("PC64 down", 3, 1, raw(0x8000_0000_0000_0002, 0x3FFF), false),
        ("PC64 up", 3, 2, raw(0x8000_0000_0000_0003, 0x3FFF), true),
        ("PC64 zero", 3, 3, raw(0x8000_0000_0000_0002, 0x3FFF), false),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
        ctx.flags.lazy = None;
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word = (x86.x87.control_word & !0x0F00) | (pc << 8) | (rc << 10);
            x86.x87.data_ptr = 0xCAFE;
        }
        seed(&mut ctx, a, a);
        execute_lifted_x86(&[0xD8, 0xC9], &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        assert_eq!(logical(&ctx, 1), a, "{name}: source unchanged");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x0020, 0x0020, "{name}: PE");
            assert_eq!(x86.x87.status_word & 0x0200 != 0, expected_c1, "{name}: C1");
            assert_eq!(x86.x87.top(), 0, "{name}: no pop");
            assert_eq!(x86.x87.instr_ptr, 0x1000, "{name}: FIP");
            assert_eq!(x86.x87.last_opcode, 0x00C9, "{name}: FOP");
            assert_eq!(x86.x87.data_ptr, 0xCAFE, "{name}: FDP unchanged");
        }
        ctx.flags.materialize_all();
        assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7, "{name}: RFLAGS");
    }

    // Register direction and FMULP write-before-pop behavior are distinct.
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87.set_logical_raw(0, p15);
        x86.x87.set_logical_raw(3, four);
    }
    execute_lifted_x86(&[0xD8, 0xCB], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), six);
    assert_eq!(logical(&ctx, 3), four);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.set_logical_raw(0, p15);
        x86.x87.set_logical_raw(3, four);
    }
    execute_lifted_x86(&[0xDC, 0xCB], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), p15);
    assert_eq!(logical(&ctx, 3), six);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.set_logical_raw(0, two);
        x86.x87.set_logical_raw(1, two);
    }
    execute_lifted_x86(&[0xDE, 0xC9], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(logical(&ctx, 0), four);
        assert_eq!(x86.x87.last_opcode, 0x06C9);
    }

    // Every memory format is read completely before state changes. Integer
    // sources are converted exactly, including negative signed values.
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    for (name, bytes, source, expected, fop) in [
        (
            "FMUL m32fp",
            &[0xD8, 0x08][..],
            4.0f32.to_bits().to_le_bytes().to_vec(),
            six,
            0x0008u16,
        ),
        (
            "FMUL m64fp",
            &[0xDC, 0x08][..],
            4.0f64.to_bits().to_le_bytes().to_vec(),
            six,
            0x0408,
        ),
        (
            "FIMUL m16int",
            &[0xDE, 0x08][..],
            (-4i16).to_le_bytes().to_vec(),
            raw(0xC000_0000_0000_0000, 0xC001),
            0x0608,
        ),
        (
            "FIMUL m32int",
            &[0xDA, 0x08][..],
            (-4i32).to_le_bytes().to_vec(),
            raw(0xC000_0000_0000_0000, 0xC001),
            0x0208,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(0x200);
        ctx.write_vreg(rax, 0x100);
        memory.write(0x100, &source).unwrap();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.set_logical_raw(0, p15);
        }
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x023F, 0, "{name}: exact");
            assert_eq!(x86.x87.data_ptr, 0x100, "{name}: FDP");
            assert_eq!(x86.x87.last_opcode, fop, "{name}: FOP");
        }
    }

    // Overflow and half-minimum-subnormal underflow use RC-dependent
    // infinity/max-finite and signed-zero/min-subnormal responses.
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
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word = (x86.x87.control_word & !0x0C00) | (rc << 10);
        }
        seed(&mut ctx, value, two);
        execute_lifted_x86(&[0xD8, 0xC9], &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x0028, 0x0028, "{name}: OE/PE");
            assert_eq!(x86.x87.status_word & 0x0200 != 0, expected_c1, "{name}: C1");
        }
    }
    let min_normal = raw(0x8000_0000_0000_0000, 1);
    let nmin_normal = raw(0x8000_0000_0000_0000, 0x8001);
    let two_neg64 = raw(0x8000_0000_0000_0000, 0x3FBF);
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
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word = (x86.x87.control_word & !0x0C00) | (rc << 10);
        }
        seed(&mut ctx, value, two_neg64);
        execute_lifted_x86(&[0xD8, 0xC9], &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x0030, 0x0030, "{name}: UE/PE");
            assert_eq!(x86.x87.status_word & 0x0200 != 0, expected_c1, "{name}: C1");
        }
    }
    let mut ctx = SmirContext::new_x86_64();
    seed(&mut ctx, min_normal, raw(0x8000_0000_0000_0000, 0x3FFE));
    execute_lifted_x86(&[0xD8, 0xC9], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), raw(0x4000_0000_0000_0000, 0));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.status_word & 0x0030, 0, "exact denormal");
    }

    // Unmasked register range responses retain Intel's exponent bias and
    // still commit FMULP's pop; unmasked precision also commits the pop.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0008;
    }
    seed(&mut ctx, two, max);
    execute_lifted_x86(&[0xDE, 0xC9], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), raw(u64::MAX, 0x1FFF));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x82A8, 0x80A8);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0010;
    }
    seed(&mut ctx, two_neg64, min_normal);
    execute_lifted_x86(&[0xDE, 0xC9], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), raw(0x8000_0000_0000_0000, 0x5FC1));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x82B0, 0x80B0);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0020;
    }
    seed(&mut ctx, a, a);
    execute_lifted_x86(&[0xDE, 0xC9], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), raw(0x8000_0000_0000_0002, 0x3FFF));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x80A0, 0x80A0);
    }

    // Special classes, sign XOR, masked invalid, and denormal operands.
    let qnan = raw(0xC123_4567_89AB_CDEF, 0x7FFF);
    let snan = raw(0x8123_4567_89AB_CDEF, 0x7FFF);
    let quiet_snan = raw(0xC123_4567_89AB_CDEF, 0x7FFF);
    let unsupported = raw(0x4123_4567_89AB_CDEF, 0x4000);
    for (name, lhs, rhs, expected, flags) in [
        ("negative zero", nzero, two, nzero, 0u16),
        ("negative infinity", ninf, two, ninf, 0),
        (
            "zero times infinity",
            pzero,
            pinf,
            crate::context::X86X87State::INDEFINITE,
            0x0001,
        ),
        ("quiet NaN", one, qnan, qnan, 0),
        (
            "quiet NaN suppresses denormal exception",
            qnan,
            raw(1, 0),
            qnan,
            0,
        ),
        ("signaling NaN", one, snan, quiet_snan, 0x0001),
        (
            "unsupported",
            one,
            unsupported,
            crate::context::X86X87State::INDEFINITE,
            0x0001,
        ),
        (
            "denormal normalizes",
            raw(0x4000_0000_0000_0000, 0),
            two,
            min_normal,
            0x0002,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        seed(&mut ctx, lhs, rhs);
        execute_lifted_x86(&[0xD8, 0xC9], &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x003F, flags, "{name}");
        }
    }

    // Memory denormal and SNaN classification survives exact widening.
    for (name, bits, expected, flags) in [
        (
            "m32 denormal",
            1u32,
            raw(0x8000_0000_0000_0000, 0x3F6B),
            0x0002u16,
        ),
        (
            "m32 SNaN",
            0x7F80_0001,
            raw(0xC000_0100_0000_0000, 0x7FFF),
            0x0001,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(0x200);
        ctx.write_vreg(rax, 0x100);
        memory.write(0x100, &bits.to_le_bytes()).unwrap();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.set_logical_raw(0, two);
        }
        execute_lifted_x86(&[0xD8, 0x08], &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x003F, flags, "{name}");
        }
    }

    // Pre-computation exceptions suppress result/pop when unmasked. Masked
    // FMULP stack faults install indefinite in ST(1), then pop it into ST(0).
    for (name, lhs, rhs, mask, exception) in [
        ("invalid", pzero, pinf, 0x0001u16, 0x0001u16),
        (
            "denormal",
            raw(0x4000_0000_0000_0000, 0),
            two,
            0x0002,
            0x0002,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word &= !mask;
        }
        seed(&mut ctx, lhs, rhs);
        execute_lifted_x86(&[0xDE, 0xC9], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), 0, "{name}: pop suppressed");
            assert_eq!(logical(&ctx, 0), lhs, "{name}: destination unchanged");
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
                x86.x87.set_logical_raw(1, two);
            } else {
                x86.x87.set_logical_raw(0, two);
            }
        }
        execute_lifted_x86(&[0xDE, 0xC9], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), 1);
            assert_eq!(logical(&ctx, 0), crate::context::X86X87State::INDEFINITE);
            assert_eq!(x86.x87.status_word & 0x0241, 0x0041);
        }
    }
    let mut ctx = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87.control_word &= !1;
        x86.x87.set_logical_raw(0, two);
    }
    execute_lifted_x86(&[0xDE, 0xC9], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 0);
        assert_eq!(logical(&ctx, 0), two);
        assert_eq!(x86.x87.status_word & 0x80C1, 0x80C1);
    }

    // A short memory read faults before FIP/FOP/FDP, flags, operands, or
    // tags change.
    let mut ctx = SmirContext::new_x86_64();
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87.set_logical_raw(0, p15);
        x86.x87.data_ptr = 0xCAFE;
    }
    let before = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.x87.clone(),
        _ => unreachable!(),
    };
    let mut short_memory = FlatMemory::new(0x104);
    let exit = execute_lifted_x86(&[0xDC, 0x08], &mut ctx, &mut short_memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87, before);
    }
}
#[test]
fn lifted_x87_fadd_fsub_exact_rounding_special_fault_and_pop_semantics() {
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

    let ten = value(10);
    let four = value(4);
    let fourteen = value(14);
    let six = value(6);
    let negative_six = value(-6);

    // All nine register direction/pop forms write the documented
    // destination before an optional stack pop.
    for (name, bytes, expected_st0, expected_st1) in [
        ("FADD ST0,ST1", &[0xD8, 0xC1][..], fourteen, four),
        ("FADD ST1,ST0", &[0xDC, 0xC1][..], ten, fourteen),
        ("FSUB ST0,ST1", &[0xD8, 0xE1][..], six, four),
        ("FSUB ST1,ST0", &[0xDC, 0xE9][..], ten, negative_six),
        ("FSUBR ST0,ST1", &[0xD8, 0xE9][..], negative_six, four),
        ("FSUBR ST1,ST0", &[0xDC, 0xE1][..], ten, six),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        seed(&mut ctx, ten, four);
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected_st0, "{name}: ST0");
        assert_eq!(logical(&ctx, 1), expected_st1, "{name}: ST1");
    }
    for (name, bytes, expected) in [
        ("FADDP", &[0xDE, 0xC1][..], fourteen),
        ("FSUBP", &[0xDE, 0xE9][..], negative_six),
        ("FSUBRP", &[0xDE, 0xE1][..], six),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        seed(&mut ctx, ten, four);
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.top(), 1, "{name}: pop");
        }
    }

    // Every floating and integer memory form is acquired before state
    // changes and observes ordinary versus reverse subtraction direction.
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    for (name, bytes, source, expected, fop) in [
        (
            "FADD m32",
            &[0xD8, 0x00][..],
            4.0f32.to_bits().to_le_bytes().to_vec(),
            fourteen,
            0x0000,
        ),
        (
            "FSUB m32",
            &[0xD8, 0x20][..],
            4.0f32.to_bits().to_le_bytes().to_vec(),
            six,
            0x0020,
        ),
        (
            "FSUBR m32",
            &[0xD8, 0x28][..],
            4.0f32.to_bits().to_le_bytes().to_vec(),
            negative_six,
            0x0028,
        ),
        (
            "FADD m64",
            &[0xDC, 0x00][..],
            4.0f64.to_bits().to_le_bytes().to_vec(),
            fourteen,
            0x0400,
        ),
        (
            "FSUB m64",
            &[0xDC, 0x20][..],
            4.0f64.to_bits().to_le_bytes().to_vec(),
            six,
            0x0420,
        ),
        (
            "FSUBR m64",
            &[0xDC, 0x28][..],
            4.0f64.to_bits().to_le_bytes().to_vec(),
            negative_six,
            0x0428,
        ),
        (
            "FIADD m16",
            &[0xDE, 0x00][..],
            (-4i16).to_le_bytes().to_vec(),
            six,
            0x0600,
        ),
        (
            "FISUB m16",
            &[0xDE, 0x20][..],
            (-4i16).to_le_bytes().to_vec(),
            fourteen,
            0x0620,
        ),
        (
            "FISUBR m16",
            &[0xDE, 0x28][..],
            (-4i16).to_le_bytes().to_vec(),
            value(-14),
            0x0628,
        ),
        (
            "FIADD m32",
            &[0xDA, 0x00][..],
            (-4i32).to_le_bytes().to_vec(),
            six,
            0x0200,
        ),
        (
            "FISUB m32",
            &[0xDA, 0x20][..],
            (-4i32).to_le_bytes().to_vec(),
            fourteen,
            0x0220,
        ),
        (
            "FISUBR m32",
            &[0xDA, 0x28][..],
            (-4i32).to_le_bytes().to_vec(),
            value(-14),
            0x0228,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(0x200);
        ctx.write_vreg(rax, 0x100);
        memory.write(0x100, &source).unwrap();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.set_logical_raw(0, ten);
        }
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x023F, 0, "{name}: exact");
            assert_eq!(x86.x87.data_ptr, 0x100, "{name}: FDP");
            assert_eq!(x86.x87.last_opcode, fop, "{name}: FOP");
        }
    }

    // Half-ULP addition exercises all FCW.PC encodings and every RC mode.
    // Reserved PC=01 has the observed architectural 64-bit behavior.
    let one = value(1);
    for (pc, half_ulp, next) in [
        (
            0u16,
            raw(0x8000_0000_0000_0000, 0x3FE7),
            raw(0x8000_0100_0000_0000, 0x3FFF),
        ),
        (
            1,
            raw(0x8000_0000_0000_0000, 0x3FBF),
            raw(0x8000_0000_0000_0001, 0x3FFF),
        ),
        (
            2,
            raw(0x8000_0000_0000_0000, 0x3FCA),
            raw(0x8000_0000_0000_0800, 0x3FFF),
        ),
        (
            3,
            raw(0x8000_0000_0000_0000, 0x3FBF),
            raw(0x8000_0000_0000_0001, 0x3FFF),
        ),
    ] {
        for rc in 0u16..4 {
            let mut ctx = SmirContext::new_x86_64();
            let mut memory = FlatMemory::new(1);
            if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                x86.x87.control_word = (x86.x87.control_word & !0x0F00) | (pc << 8) | (rc << 10);
            }
            seed(&mut ctx, one, half_ulp);
            execute_lifted_x86(&[0xD8, 0xC1], &mut ctx, &mut memory);
            assert_eq!(
                logical(&ctx, 0),
                if rc == 2 { next } else { one },
                "PC={pc} RC={rc}"
            );
            if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
                assert_eq!(x86.x87.status_word & 0x0020, 0x0020);
                assert_eq!(x86.x87.status_word & 0x0200 != 0, rc == 2);
            }
        }
    }

    // Exact cancellation follows RC, while the two unlike-signed-zero
    // subtraction identities preserve the minuend sign for every RC.
    let negative_one = value(-1);
    let positive_zero = raw(0, 0);
    let negative_zero = raw(0, 0x8000);
    for rc in 0u16..4 {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(1);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87.control_word = (x86.x87.control_word & !0x0C00) | (rc << 10);
        }
        seed(&mut ctx, one, negative_one);
        execute_lifted_x86(&[0xD8, 0xC1], &mut ctx, &mut memory);
        assert_eq!(
            logical(&ctx, 0),
            if rc == 1 {
                negative_zero
            } else {
                positive_zero
            }
        );

        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
            x86.x87.control_word = (x86.x87.control_word & !0x0C00) | (rc << 10);
        }
        seed(&mut ctx, positive_zero, negative_zero);
        execute_lifted_x86(&[0xD8, 0xE1], &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), positive_zero);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
            x86.x87.control_word = (x86.x87.control_word & !0x0C00) | (rc << 10);
        }
        seed(&mut ctx, negative_zero, positive_zero);
        execute_lifted_x86(&[0xD8, 0xE1], &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), negative_zero);
    }

    // Full-span carry, cancellation into the subnormal range, and reduced
    // precision underflow are rounded once from the exact limb magnitude.
    let maximum = raw(u64::MAX, 0x7FFE);
    let positive_infinity = raw(0x8000_0000_0000_0000, 0x7FFF);
    let negative_infinity = raw(0x8000_0000_0000_0000, 0xFFFF);
    let minimum_normal = raw(0x8000_0000_0000_0000, 1);
    let minimum_normal_plus_one = raw(0x8000_0000_0000_0001, 1);
    let minimum_subnormal = raw(1, 0);
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(1);
    seed(&mut ctx, maximum, maximum);
    execute_lifted_x86(&[0xD8, 0xC1], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), positive_infinity);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.status_word & 0x0028, 0x0028);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0300; // PC=24
    }
    seed(&mut ctx, minimum_normal_plus_one, minimum_normal);
    execute_lifted_x86(&[0xD8, 0xE1], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), positive_zero);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.status_word & 0x0030, 0x0030);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word = (x86.x87.control_word & !0x0300) | 0x0300;
    }
    seed(&mut ctx, minimum_normal_plus_one, minimum_normal);
    execute_lifted_x86(&[0xD8, 0xE1], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), minimum_subnormal);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.status_word & 0x0030, 0);
    }

    // NaN/unsupported/infinity precedence, denormal reporting, and masked
    // versus unmasked pre-computation exceptions match the x87 pipeline.
    let qnan = raw(0xC123_4567_89AB_CDEF, 0x7FFF);
    let snan = raw(0x8123_4567_89AB_CDEF, 0x7FFF);
    let quiet_snan = raw(0xC123_4567_89AB_CDEF, 0x7FFF);
    let unsupported = raw(0x4123_4567_89AB_CDEF, 0x4000);
    for (name, lhs, rhs, bytes, expected, flags) in [
        (
            "opposite infinities",
            positive_infinity,
            negative_infinity,
            &[0xD8, 0xC1][..],
            crate::context::X86X87State::INDEFINITE,
            0x0001,
        ),
        (
            "like infinity subtract",
            positive_infinity,
            positive_infinity,
            &[0xD8, 0xE1][..],
            crate::context::X86X87State::INDEFINITE,
            0x0001,
        ),
        (
            "QNaN suppresses DE",
            qnan,
            minimum_subnormal,
            &[0xD8, 0xC1][..],
            qnan,
            0,
        ),
        ("SNaN", one, snan, &[0xD8, 0xC1][..], quiet_snan, 0x0001),
        (
            "unsupported",
            one,
            unsupported,
            &[0xD8, 0xC1][..],
            crate::context::X86X87State::INDEFINITE,
            0x0001,
        ),
        (
            "denormal",
            one,
            minimum_subnormal,
            &[0xD8, 0xC1][..],
            one,
            0x0022,
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
        }
        seed(&mut ctx, lhs, rhs);
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x003F, flags, "{name}");
        }
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0001;
    }
    seed(&mut ctx, snan, one);
    execute_lifted_x86(&[0xDE, 0xC1], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), snan);
    assert_eq!(logical(&ctx, 1), one);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 0);
        assert_eq!(x86.x87.status_word & 0x8081, 0x8081);
    }

    // Post-computation overflow, underflow, and precision exceptions still
    // commit their defined result and the pop when their masks are clear.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0008;
    }
    seed(&mut ctx, maximum, maximum);
    execute_lifted_x86(&[0xDE, 0xC1], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), raw(u64::MAX, 0x1FFF));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x80A8, 0x80A8);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0020;
    }
    seed(&mut ctx, raw(0x8000_0000_0000_0000, 0x3FBF), one);
    execute_lifted_x86(&[0xDE, 0xC1], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), one);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x80A0, 0x80A0);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !(0x0010 | 0x0300); // UM clear, PC=24
    }
    seed(&mut ctx, minimum_normal, minimum_normal_plus_one);
    execute_lifted_x86(&[0xDE, 0xE9], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), raw(0x8000_0000_0000_0000, 0x5FC2));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x80B0, 0x80B0);
    }

    // Masked stack underflow installs indefinite and completes FADDP;
    // unmasked #IS preserves both TOP and the empty destination.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
    }
    execute_lifted_x86(&[0xDE, 0xC1], &mut ctx, &mut memory);
    assert_eq!(logical(&ctx, 0), crate::context::X86X87State::INDEFINITE);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 1);
        assert_eq!(x86.x87.status_word & 0x0241, 0x0041);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = Default::default();
        x86.x87.control_word &= !0x0001;
    }
    execute_lifted_x86(&[0xDE, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.x87.top(), 0);
        assert_eq!(x86.x87.physical_tag(1), 3);
        assert_eq!(x86.x87.status_word & 0x80C1, 0x80C1);
    }

    // Widening must retain memory-only SNaN and denormal classifications.
    for (name, bits, destination, expected, flags) in [
        (
            "m32 SNaN",
            0x7F80_0001u32,
            one,
            SmirInterpreter::x86_x87_widen_ieee(0x7FC0_0001, 8, 23).0,
            0x0001u16,
        ),
        ("m32 denormal", 1, one, one, 0x0022),
        ("QNaN suppresses memory DE", 1, qnan, qnan, 0),
    ] {
        let mut memory_source = FlatMemory::new(0x200);
        memory_source.write(0x100, &bits.to_le_bytes()).unwrap();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.x87 = Default::default();
            x86.x87.set_logical_raw(0, destination);
        }
        ctx.write_vreg(rax, 0x100);
        execute_lifted_x86(&[0xD8, 0x00], &mut ctx, &mut memory_source);
        assert_eq!(logical(&ctx, 0), expected, "{name}");
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.x87.status_word & 0x003F, flags, "{name}");
        }
    }

    // A memory fault precedes FIP/FDP/FOP, result, flag, and stack updates.
    let mut fault_ctx = SmirContext::new_x86_64();
    fault_ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut fault_ctx.arch_regs {
        x86.x87.instr_ptr = 0xAAAA;
        x86.x87.data_ptr = 0xBBBB;
        x86.x87.last_opcode = 0xCCCC;
        x86.x87.set_logical_raw(0, ten);
    }
    let before = match &fault_ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.x87.clone(),
        _ => unreachable!(),
    };
    let mut short_memory = FlatMemory::new(0x102);
    let exit = execute_lifted_x86(&[0xDC, 0x00], &mut fault_ctx, &mut short_memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &fault_ctx.arch_regs {
        assert_eq!(x86.x87, before);
    }
}
