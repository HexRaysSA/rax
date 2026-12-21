use super::*;

#[test]
fn lifted_loop_family_executes_conditions_counter_width_and_preserves_flags() {
    let rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();

    ctx.write_vreg(rcx, 2);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;
    assert!(execute_lifted_x86_condition(
        &[0xE2, 0],
        &mut ctx,
        &mut memory
    ));
    assert_eq!(ctx.read_vreg(rcx), 1);
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);

    assert!(!execute_lifted_x86_condition(
        &[0xE2, 0],
        &mut ctx,
        &mut memory
    ));
    assert_eq!(ctx.read_vreg(rcx), 0);

    ctx.write_vreg(rcx, 0xFFFF_FFFF_0000_0001);
    assert!(!execute_lifted_x86_condition(
        &[0x67, 0xE2, 0],
        &mut ctx,
        &mut memory
    ));
    assert_eq!(ctx.read_vreg(rcx), 0, "67h LOOP must decrement ECX");

    ctx.write_vreg(rcx, 0);
    assert!(execute_lifted_x86_condition(
        &[0xE3, 0],
        &mut ctx,
        &mut memory
    ));
    assert_eq!(ctx.read_vreg(rcx), 0, "JRCXZ must not decrement");

    ctx.write_vreg(rcx, 2);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0x42); // ZF=1
    ctx.flags.lazy = None;
    assert!(execute_lifted_x86_condition(
        &[0xE1, 0],
        &mut ctx,
        &mut memory
    ));
    ctx.write_vreg(rcx, 2);
    assert!(!execute_lifted_x86_condition(
        &[0xE0, 0],
        &mut ctx,
        &mut memory
    ));
}
#[test]
fn lifted_sqrt_memory_faults_preserve_destinations_and_flags() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    for (name, bytes, dst) in [
        ("legacy SQRTSD", &[0xF2, 0x0F, 0x51, 0x00][..], 0usize),
        ("VEX VSQRTSS", &[0xC5, 0xF2, 0x51, 0x00][..], 0usize),
        (
            "EVEX VSQRTSS k1",
            &[0x62, 0xF1, 0x7E, 0x09, 0x51, 0x10][..],
            2usize,
        ),
    ] {
        let original = [0x0123_4567_89AB_CDEFu64; 16];
        let mut ctx = SmirContext::new_x86_64();
        ctx.write_vreg(rax, 0x200);
        ctx.write_vreg(k1, 1);
        ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
        ctx.flags.lazy = None;
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[dst] = original;
        }
        let mut short_memory = FlatMemory::new(0x202);
        let exit = execute_lifted_x86(bytes, &mut ctx, &mut short_memory);
        assert!(
            matches!(
                exit,
                BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
            ),
            "{name}: {exit:?}"
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[dst], original, "{name}: destination changed");
        }
        ctx.flags.materialize_all();
        assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7, "{name}: flags");
    }
}
#[test]
fn lifted_comi_ucomi_set_exact_x86_flags_and_preserve_registers() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();
    let original0 = [0x0123_4567_89AB_CDEFu64; 16];
    let original1 = [0xFEDC_BA98_7654_3210u64; 16];

    for (name, a, b, expected_rflags) in [
        ("greater", 2.0f32.to_bits(), 1.0f32.to_bits(), 0x402u64),
        ("less", 1.0f32.to_bits(), 2.0f32.to_bits(), 0x403u64),
        ("equal", 1.0f32.to_bits(), 1.0f32.to_bits(), 0x442u64),
        ("unordered", 0x7FC1_2345u32, 1.0f32.to_bits(), 0x447u64),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = original0;
            x86.xmm[1] = original1;
            x86.xmm[0][0] = (x86.xmm[0][0] & !0xFFFF_FFFF) | u64::from(a);
            x86.xmm[1][0] = (x86.xmm[1][0] & !0xFFFF_FFFF) | u64::from(b);
        }
        ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
        ctx.flags.lazy = None;
        execute_lifted_x86(&[0x0F, 0x2E, 0xC1], &mut ctx, &mut memory); // UCOMISS
        ctx.flags.materialize_all();
        assert_eq!(
            ctx.flags.materialized.to_rflags(),
            expected_rflags,
            "{name}"
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[0][1..], original0[1..]);
            assert_eq!(x86.xmm[1][1..], original1[1..]);
        }
    }

    // VEX COMISD has the same architectural integer-flag truth table.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0][0] = (-4.0f64).to_bits();
        x86.xmm[1][0] = 7.0f64.to_bits();
    }
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;
    execute_lifted_x86(&[0xC5, 0xF9, 0x2F, 0xC1], &mut ctx, &mut memory);
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0x403);

    // EVEX scalar disp8 is compressed by 8 bytes for a double operand.
    ctx.write_vreg(rax, 0x200);
    memory
        .write(0x240, &(-4.0f64).to_bits().to_le_bytes())
        .unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[18][0] = (-4.0f64).to_bits();
    }
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;
    execute_lifted_x86(
        &[0x62, 0xE1, 0xFD, 0x08, 0x2F, 0x50, 0x08],
        &mut ctx,
        &mut memory,
    );
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0x442);

    for (name, opcode, a, b, expected_rflags) in [
        ("FP16 greater", 0x2E, 0x4000u16, 0x3C00u16, 0x402u64),
        ("FP16 less", 0x2F, 0x3C00, 0x4000, 0x403),
        ("FP16 equal", 0x2E, 0xBC00, 0xBC00, 0x442),
        ("FP16 unordered", 0x2F, 0x7E01, 0x3C00, 0x447),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 16, u64::from(a));
            SmirInterpreter::set_lane(&mut x86.xmm[3], 0, 16, u64::from(b));
        }
        ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
        ctx.flags.lazy = None;
        execute_lifted_x86(
            &[0x62, 0xF5, 0x7C, 0x08, opcode, 0xD3],
            &mut ctx,
            &mut memory,
        );
        ctx.flags.materialize_all();
        assert_eq!(
            ctx.flags.materialized.to_rflags(),
            expected_rflags,
            "{name}"
        );
    }

    // The scalar tuple compresses disp8 by 2 bytes for an FP16 memory
    // operand, and a successful load commits the comparison flags.
    ctx.write_vreg(rax, 0x200);
    memory.write(0x2FE, &0xBC00u16.to_le_bytes()).unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 16, 0xBC00);
    }
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;
    execute_lifted_x86(
        &[0x62, 0xF5, 0x7C, 0x08, 0x2F, 0x50, 0x7F],
        &mut ctx,
        &mut memory,
    );
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0x442);
}
#[test]
fn lifted_comi_ucomi_memory_faults_preserve_all_flags() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    for (name, bytes) in [
        ("legacy UCOMISS", &[0x0F, 0x2E, 0x00][..]),
        ("VEX COMISD", &[0xC5, 0xF9, 0x2F, 0x00][..]),
        ("EVEX VCOMISD", &[0x62, 0xF1, 0xFD, 0x08, 0x2F, 0x00][..]),
        (
            "EVEX VCOMISH",
            &[0x62, 0xF5, 0x7C, 0x08, 0x2F, 0x40, 0x01][..],
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        ctx.write_vreg(rax, 0x200);
        ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
        ctx.flags.lazy = None;
        let mut short_memory = FlatMemory::new(0x202);
        let exit = execute_lifted_x86(bytes, &mut ctx, &mut short_memory);
        assert!(
            matches!(
                exit,
                BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
            ),
            "{name}: {exit:?}"
        );
        ctx.flags.materialize_all();
        assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7, "{name}");
    }
}
#[test]
fn lifted_x86_fp_to_int_honors_mxcsr_width_truncation_and_indefinite() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    let r8 = VReg::Arch(ArchReg::X86(X86Reg::R8));
    let r10 = VReg::Arch(ArchReg::X86(X86Reg::R10));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();

    for (name, rc, input, expected) in [
        ("nearest-even", 0u32, 2.5f32, 2i32),
        ("down", 1, -2.1f32, -3),
        ("up", 2, 2.1f32, 3),
        ("toward-zero", 3, -2.9f32, -2),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[1][0] = input.to_bits() as u64;
            x86.mxcsr = (0x1F80 & !(3 << 13)) | (rc << 13);
        }
        ctx.write_vreg(rax, u64::MAX);
        ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
        ctx.flags.lazy = None;
        execute_lifted_x86(&[0xF3, 0x0F, 0x2D, 0xC1], &mut ctx, &mut memory);
        assert_eq!(ctx.read_vreg(rax), expected as u32 as u64, "{name}");
        ctx.flags.materialize_all();
        assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7, "{name}: flags");
    }

    // Truncating forms ignore MXCSR.RC.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1][0] = (-2.9f32).to_bits() as u64;
        x86.mxcsr = (0x1F80 & !(3 << 13)) | (2 << 13);
    }
    execute_lifted_x86(&[0xF3, 0x0F, 0x2C, 0xC1], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), (-2i32) as u32 as u64);

    // REX.W selects a signed 64-bit result and retains nearest-even ties.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1][0] = (-2.5f64).to_bits();
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(&[0xF2, 0x48, 0x0F, 0x2D, 0xC1], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), (-2i64) as u64);

    // Masked invalid conversion produces the width-specific integer
    // indefinite value; a 32-bit destination also clears the upper half.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1][0] = 0x7FF8_1234_5678_9ABC;
    }
    ctx.write_vreg(rax, u64::MAX);
    execute_lifted_x86(&[0xF2, 0x0F, 0x2D, 0xC1], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0x8000_0000);

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1][0] = 9_223_372_036_854_775_808.0f64.to_bits();
    }
    execute_lifted_x86(&[0xF2, 0x48, 0x0F, 0x2C, 0xC1], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0x8000_0000_0000_0000);

    // EVEX high-XMM source decoding and extended GPR destination.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17][0] = 42.0f32.to_bits() as u64;
    }
    ctx.write_vreg(r10, 0);
    execute_lifted_x86(&[0x62, 0x31, 0xFE, 0x08, 0x2D, 0xD1], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(r10), 42);

    // FP16 non-truncating conversion uses MXCSR.RC when EVEX.b is clear.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[3], 0, 16, 0x4100); // +2.5
        x86.mxcsr = (0x1F80 & !(3 << 13)) | (2 << 13); // toward +infinity
    }
    ctx.write_vreg(rax, u64::MAX);
    execute_lifted_x86(&[0x62, 0xF5, 0x7E, 0x08, 0x2D, 0xC3], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 3);

    // EVEX embedded rounding overrides MXCSR for register sources.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[3], 0, 16, 0xC100); // -2.5
        x86.mxcsr = (0x1F80 & !(3 << 13)) | (2 << 13); // toward +infinity
    }
    execute_lifted_x86(
        &[0x62, 0xF5, 0x7E, 0x38, 0x2D, 0xC3], // {rd-sae}
        &mut ctx,
        &mut memory,
    );
    assert_eq!(ctx.read_vreg(rax), (-3i32) as u32 as u64);

    // Truncating conversion is round-toward-zero regardless of MXCSR.RC.
    execute_lifted_x86(
        &[0x62, 0xF5, 0x7E, 0x18, 0x2C, 0xC3], // {sae}
        &mut ctx,
        &mut memory,
    );
    assert_eq!(ctx.read_vreg(rax), (-2i32) as u32 as u64);

    // W=1 selects a 64-bit destination and EVEX.X' selects XMM19.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[19], 0, 16, 0x5140); // +42
    }
    ctx.write_vreg(r8, 0);
    execute_lifted_x86(&[0x62, 0x35, 0xFE, 0x08, 0x2D, 0xC3], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(r8), 42);

    // Masked-invalid FP16 NaN conversion returns signed integer indefinite
    // and the 32-bit destination write clears the upper GPR half.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[3], 0, 16, 0x7E01);
    }
    ctx.write_vreg(rax, u64::MAX);
    execute_lifted_x86(&[0x62, 0xF5, 0x7E, 0x08, 0x2D, 0xC3], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0x8000_0000);

    // The scalar memory tuple compresses disp8 by 2 bytes.
    ctx.write_vreg(rbx, 0x200);
    memory.write(0x2FE, &0x4300u16.to_le_bytes()).unwrap(); // +3.5
    execute_lifted_x86(
        &[0x62, 0xF5, 0x7E, 0x08, 0x2C, 0x43, 0x7F],
        &mut ctx,
        &mut memory,
    );
    assert_eq!(ctx.read_vreg(rax), 3);

    // Unsigned FP16 embedded rounding uses EVEX.RC and writes a 32-bit
    // zero-extended result.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[3], 0, 16, 0x4300); // +3.5
        x86.mxcsr = (0x1F80 & !(3 << 13)) | (1 << 13); // toward -infinity
    }
    ctx.write_vreg(rax, u64::MAX);
    execute_lifted_x86(
        &[0x62, 0xF5, 0x7E, 0x58, 0x79, 0xC3], // {ru-sae}
        &mut ctx,
        &mut memory,
    );
    assert_eq!(ctx.read_vreg(rax), 4);

    // Negative and NaN inputs return the all-ones unsigned integer
    // indefinite value for the selected destination width.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[3], 0, 16, 0xBC00); // -1
    }
    execute_lifted_x86(&[0x62, 0xF5, 0x7E, 0x08, 0x78, 0xC3], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), u32::MAX as u64);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[3], 0, 16, 0x7E01);
    }
    execute_lifted_x86(&[0x62, 0xF5, 0xFE, 0x08, 0x79, 0xC3], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), u64::MAX);

    // FP32 W=0 covers the highest representable value below 2^32; FP64
    // W=1 accepts values above i64::MAX and rejects 2^64.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3][0] = 4_294_967_040.0f32.to_bits() as u64;
    }
    execute_lifted_x86(&[0x62, 0xF1, 0x7E, 0x08, 0x78, 0xC3], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 4_294_967_040);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3][0] = 9_223_372_036_854_775_808.0f64.to_bits();
    }
    execute_lifted_x86(&[0x62, 0xF1, 0xFF, 0x08, 0x78, 0xC3], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0x8000_0000_0000_0000);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3][0] = 18_446_744_073_709_551_616.0f64.to_bits();
    }
    execute_lifted_x86(&[0x62, 0xF1, 0xFF, 0x08, 0x78, 0xC3], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), u64::MAX);

    // Successful memory conversion reads the scalar Load result from the
    // virtual scalar register file.
    ctx.write_vreg(rbx, 0x200);
    memory
        .write(0x200, &3.75f64.to_bits().to_le_bytes())
        .unwrap();
    execute_lifted_x86(&[0xF2, 0x48, 0x0F, 0x2C, 0x03], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 3);
}
#[test]
fn lifted_x86_fp_to_int_memory_fault_preserves_destination_and_flags() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    for (name, bytes) in [
        ("legacy CVTSD2SI", &[0xF2, 0x48, 0x0F, 0x2D, 0x00][..]),
        ("VEX VCVTTSS2SI", &[0xC5, 0xFA, 0x2C, 0x00][..]),
        (
            "EVEX VCVTSH2SI",
            &[0x62, 0xF5, 0x7E, 0x08, 0x2D, 0x40, 0x01][..],
        ),
        (
            "EVEX VCVTSH2USI",
            &[0x62, 0xF5, 0x7E, 0x08, 0x79, 0x40, 0x01][..],
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        ctx.write_vreg(rax, 0x200);
        ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
        ctx.flags.lazy = None;
        let mut short_memory = FlatMemory::new(0x202);
        let exit = execute_lifted_x86(bytes, &mut ctx, &mut short_memory);
        assert!(
            matches!(
                exit,
                BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
            ),
            "{name}: {exit:?}"
        );
        assert_eq!(ctx.read_vreg(rax), 0x200, "{name}: destination");
        ctx.flags.materialize_all();
        assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7, "{name}: flags");
    }
}
#[test]
fn lifted_x86_int_to_fp_honors_mxcsr_merge_zeroing_and_source_width() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let r9 = VReg::Arch(ArchReg::X86(X86Reg::R9));
    let r10 = VReg::Arch(ArchReg::X86(X86Reg::R10));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;

    let legacy = [0xABCD_EF01_2345_6789u64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = legacy;
        x86.mxcsr = 0x1F80;
    }
    ctx.write_vreg(rax, 0xFFFF_FFFE);
    execute_lifted_x86(&[0xF3, 0x0F, 0x2A, 0xC8], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let mut expected = legacy;
        expected[0] = (legacy[0] & 0xFFFF_FFFF_0000_0000) | (-2.0f32).to_bits() as u64;
        assert_eq!(
            x86.xmm[1], expected,
            "legacy merge and AVX-upper preservation"
        );
    }

    // 2^24+1 is exactly between adjacent f32 values. MXCSR.RC selects the
    // lower or upper representable result for directed modes.
    for (name, rc, input, expected) in [
        ("nearest", 0u32, 16_777_217i64, 16_777_216f32),
        ("down", 1, 16_777_217, 16_777_216f32),
        ("up", 2, 16_777_217, 16_777_218f32),
        ("zero-negative", 3, -16_777_217, -16_777_216f32),
        ("down-negative", 1, -16_777_217, -16_777_218f32),
    ] {
        let merge = [0x1111_2222_3333_4444u64; 16];
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[1] = [u64::MAX; 16];
            x86.xmm[2] = merge;
            x86.mxcsr = (0x1F80 & !(3 << 13)) | (rc << 13);
        }
        ctx.write_vreg(r9, input as u64);
        execute_lifted_x86(&[0xC4, 0xC1, 0xEA, 0x2A, 0xC9], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[1][0] as u32, expected.to_bits(), "{name}");
            assert_eq!(x86.xmm[1][0] >> 32, merge[0] >> 32, "{name}: merge");
            assert_eq!(x86.xmm[1][1], merge[1], "{name}: merge");
            assert!(
                x86.xmm[1][2..].iter().all(|word| *word == 0),
                "{name}: VEX upper"
            );
        }
    }

    // 2^53+1 similarly distinguishes directed from nearest rounding for f64.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = [0x7777_8888_9999_AAAAu64; 16];
        x86.mxcsr = (0x1F80 & !(3 << 13)) | (2 << 13); // toward +infinity
    }
    ctx.write_vreg(r10, 9_007_199_254_740_993);
    execute_lifted_x86(&[0xC4, 0xC1, 0xE3, 0x2A, 0xD2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.xmm[2][0],
            9_007_199_254_740_994.0f64.to_bits(),
            "directed i64-to-f64 rounding"
        );
        assert_eq!(x86.xmm[2][1], 0x7777_8888_9999_AAAA);
        assert!(x86.xmm[2][2..].iter().all(|word| *word == 0));
    }

    // EVEX high vector registers and 64-bit GPR source.
    let merge = [0x5555_AAAA_1234_5678u64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[16] = merge;
        x86.xmm[17] = [u64::MAX; 16];
        x86.mxcsr = 0x1F80;
    }
    ctx.write_vreg(r10, 42);
    execute_lifted_x86(&[0x62, 0xC1, 0xFE, 0x00, 0x2A, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[17][0] as u32, 42.0f32.to_bits());
        assert_eq!(x86.xmm[17][0] >> 32, merge[0] >> 32);
        assert_eq!(x86.xmm[17][1], merge[1]);
        assert!(x86.xmm[17][2..].iter().all(|word| *word == 0));
    }

    // EVEX W=1 compressed disp8 scales by the qword integer source width.
    ctx.write_vreg(rax, 0x200);
    memory.write(0x240, &(-7i64).to_le_bytes()).unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[16] = merge;
    }
    execute_lifted_x86(
        &[0x62, 0xE1, 0xFE, 0x00, 0x2A, 0x48, 0x08],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[17][0] as u32, (-7.0f32).to_bits());
    }

    // Signed FP16 embedded round-down avoids positive overflow to infinity.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = merge;
        x86.mxcsr = (0x1F80 & !(3 << 13)) | (2 << 13); // toward +infinity
    }
    ctx.write_vreg(rax, 65_520);
    execute_lifted_x86(
        &[0x62, 0xF5, 0xEE, 0x38, 0x2A, 0xC8], // {rd-sae}
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0] as u16, 0x7BFF);
        assert_eq!(x86.xmm[1][0] & !0xFFFF, merge[0] & !0xFFFF);
        assert_eq!(x86.xmm[1][1], merge[1]);
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    }

    // Unsigned W=1 conversion preserves the full u64 source domain and
    // honors embedded directed rounding for FP16/FP32/FP64 destinations.
    ctx.write_vreg(rax, u64::MAX);
    execute_lifted_x86(
        &[0x62, 0xF5, 0xEE, 0x78, 0x7B, 0xC8], // FP16 {rz-sae}
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0] as u16, 0x7BFF);
    }
    execute_lifted_x86(
        &[0x62, 0xF1, 0xEE, 0x78, 0x7B, 0xC8], // FP32 {rz-sae}
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0] as u32, 0x5F7F_FFFF);
    }
    execute_lifted_x86(
        &[0x62, 0xF1, 0xEF, 0x38, 0x7B, 0xC8], // FP64 {rd-sae}
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x43EF_FFFF_FFFF_FFFF);
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);
}
#[test]
fn lifted_x86_int_to_fp_memory_fault_preserves_destination_and_flags() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let original = [0xCAFE_BABE_DEAD_BEEFu64; 16];
    for (name, bytes, dst) in [
        (
            "legacy CVTSI2SD",
            &[0xF2, 0x48, 0x0F, 0x2A, 0x08][..],
            1usize,
        ),
        (
            "EVEX VCVTSI2SS",
            &[0x62, 0xE1, 0xFE, 0x00, 0x2A, 0x08][..],
            17usize,
        ),
        (
            "EVEX VCVTUSI2SH",
            &[0x62, 0xE5, 0xFE, 0x00, 0x7B, 0x08][..],
            17usize,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        ctx.write_vreg(rax, 0x200);
        ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
        ctx.flags.lazy = None;
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[dst] = original;
        }
        let mut short_memory = FlatMemory::new(0x202);
        let exit = execute_lifted_x86(bytes, &mut ctx, &mut short_memory);
        assert!(
            matches!(
                exit,
                BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
            ),
            "{name}: {exit:?}"
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[dst], original, "{name}: destination");
        }
        ctx.flags.materialize_all();
        assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7, "{name}: flags");
    }
}
#[test]
fn lifted_x86_scalar_fp_convert_honors_rounding_merge_and_upper_state() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;

    let legacy = [0xCAFE_BABE_DEAD_BEEFu64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = legacy;
        x86.xmm[1][0] = 1.5f32.to_bits() as u64;
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(&[0xF3, 0x0F, 0x5A, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let mut expected = legacy;
        expected[0] = 1.5f64.to_bits();
        assert_eq!(
            x86.xmm[0], expected,
            "legacy widening preserves upper state"
        );
    }

    let midpoint = 1.0f64 + 2.0f64.powi(-24);
    for (name, rc, expected) in [
        ("nearest-even", 0u32, 1.0f32.to_bits()),
        ("down", 1, 1.0f32.to_bits()),
        ("up", 2, 1.0f32.to_bits() + 1),
        ("toward-zero", 3, 1.0f32.to_bits()),
    ] {
        let merge = [0x0123_4567_89AB_CDEFu64; 16];
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = [u64::MAX; 16];
            x86.xmm[1] = merge;
            x86.xmm[2][0] = midpoint.to_bits();
            x86.mxcsr = (0x1F80 & !(3 << 13)) | (rc << 13);
        }
        execute_lifted_x86(&[0xC5, 0xF3, 0x5A, 0xC2], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[0][0] as u32, expected, "{name}");
            assert_eq!(x86.xmm[0][0] >> 32, merge[0] >> 32, "{name}: merge");
            assert_eq!(x86.xmm[0][1], merge[1], "{name}: merge");
            assert!(
                x86.xmm[0][2..].iter().all(|word| *word == 0),
                "{name}: upper"
            );
        }
    }

    // Negative directed rounding selects the more-negative neighbour.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [0; 16];
        x86.xmm[2][0] = (-midpoint).to_bits();
        x86.mxcsr = (0x1F80 & !(3 << 13)) | (1 << 13);
    }
    execute_lifted_x86(&[0xC5, 0xF3, 0x5A, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0][0] as u32, (-1.0f32).to_bits() + 1);
    }

    // EVEX high destination/merge plus compressed f64 memory source.
    let merge = [0x7777_8888_9999_AAAAu64; 16];
    ctx.write_vreg(rax, 0x200);
    memory
        .write(0x240, &2.25f64.to_bits().to_le_bytes())
        .unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[16] = merge;
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(
        &[0x62, 0xE1, 0xFF, 0x00, 0x5A, 0x50, 0x08],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[18][0] as u32, 2.25f32.to_bits());
        assert_eq!(x86.xmm[18][0] >> 32, merge[0] >> 32);
        assert_eq!(x86.xmm[18][1], merge[1]);
        assert!(x86.xmm[18][2..].iter().all(|word| *word == 0));
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);
}
#[test]
fn x86_scalar_precision_softfloat_core_is_exact_across_f16_f32_f64() {
    for raw in 0u16..=u16::MAX {
        if raw & 0x7C00 == 0x7C00 && raw & 0x03FF != 0 {
            continue;
        }
        let converted = SmirInterpreter::x86_simd_fp_convert_precision(
            u64::from(raw),
            X86_SIMD_F16,
            X86_SIMD_F32,
            FpRoundMode::RoundNearest,
            0x1F80,
            true,
        );
        assert_eq!(
            converted.bits as u32,
            SmirInterpreter::x86_fp16_to_f32(raw).to_bits(),
            "f16 0x{raw:04X}"
        );
    }

    let mut state = 0xD1B5_4A32_D192_ED03u64;
    for _ in 0..20_000 {
        state = state
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0xBF58_476D_1CE4_E5B9);
        let f32_bits = state as u32;
        if f32_bits & 0x7F80_0000 != 0x7F80_0000 {
            let widened = SmirInterpreter::x86_simd_fp_convert_precision(
                u64::from(f32_bits),
                X86_SIMD_F32,
                X86_SIMD_F64,
                FpRoundMode::RoundNearest,
                0x1F80,
                true,
            );
            assert_eq!(widened.bits, (f32::from_bits(f32_bits) as f64).to_bits());
            let narrowed = SmirInterpreter::x86_simd_fp_convert_precision(
                u64::from(f32_bits),
                X86_SIMD_F32,
                X86_SIMD_F16,
                FpRoundMode::RoundNearest,
                0x1F80,
                true,
            );
            assert_eq!(
                narrowed.bits as u16,
                SmirInterpreter::x86_f32_to_fp16(f32::from_bits(f32_bits), 0)
            );
        }

        let f64_bits = state.rotate_left(29);
        if f64_bits & 0x7FF0_0000_0000_0000 != 0x7FF0_0000_0000_0000 {
            let narrowed = SmirInterpreter::x86_simd_fp_convert_precision(
                f64_bits,
                X86_SIMD_F64,
                X86_SIMD_F32,
                FpRoundMode::RoundNearest,
                0x1F80,
                true,
            );
            assert_eq!(
                narrowed.bits as u32,
                (f64::from_bits(f64_bits) as f32).to_bits()
            );
        }
    }

    // This value is just above an FP16 midpoint but rounds to the midpoint
    // in FP32. Direct FP64->FP16 must round upward, avoiding double rounding.
    let double_rounding_probe = 1.0f64 + 2.0f64.powi(-11) + 2.0f64.powi(-30);
    let direct = SmirInterpreter::x86_simd_fp_convert_precision(
        double_rounding_probe.to_bits(),
        X86_SIMD_F64,
        X86_SIMD_F16,
        FpRoundMode::RoundNearest,
        0x1F80,
        true,
    );
    assert_eq!(direct.bits, 0x3C01);
    assert_eq!(
        SmirInterpreter::x86_f32_to_fp16(double_rounding_probe as f32, 0),
        0x3C00,
        "probe must distinguish direct conversion from an FP32 intermediate"
    );

    for (source, mode, expected) in [
        (1.0f64 + 2.0f64.powi(-11), FpRoundMode::RoundNearest, 0x3C00),
        (1.0f64 + 2.0f64.powi(-11), FpRoundMode::RoundDown, 0x3C00),
        (1.0f64 + 2.0f64.powi(-11), FpRoundMode::RoundUp, 0x3C01),
        (
            1.0f64 + 2.0f64.powi(-11),
            FpRoundMode::RoundTowardZero,
            0x3C00,
        ),
        (
            -1.0f64 - 2.0f64.powi(-11),
            FpRoundMode::RoundNearest,
            0xBC00,
        ),
        (-1.0f64 - 2.0f64.powi(-11), FpRoundMode::RoundDown, 0xBC01),
        (-1.0f64 - 2.0f64.powi(-11), FpRoundMode::RoundUp, 0xBC00),
        (
            -1.0f64 - 2.0f64.powi(-11),
            FpRoundMode::RoundTowardZero,
            0xBC00,
        ),
    ] {
        let converted = SmirInterpreter::x86_simd_fp_convert_precision(
            source.to_bits(),
            X86_SIMD_F64,
            X86_SIMD_F16,
            mode,
            0x1F80,
            true,
        );
        assert_eq!(converted.bits as u16, expected, "{source} {mode:?}");
    }

    for (bits, from, to, expected) in [
        (0x8000_0000_0000_0000, X86_SIMD_F64, X86_SIMD_F16, 0x8000),
        (0xFFF0_0000_0000_0000, X86_SIMD_F64, X86_SIMD_F16, 0xFC00),
        (0x8000, X86_SIMD_F16, X86_SIMD_F64, 0x8000_0000_0000_0000),
        (0xFC00, X86_SIMD_F16, X86_SIMD_F64, 0xFFF0_0000_0000_0000),
    ] {
        let converted = SmirInterpreter::x86_simd_fp_convert_precision(
            bits,
            from,
            to,
            FpRoundMode::RoundNearest,
            0x1F80,
            true,
        );
        assert_eq!(converted.bits, expected);
        assert_eq!(converted.status, 0);
    }

    let snan = SmirInterpreter::x86_simd_fp_convert_precision(
        0x7FF0_0123_4567_89AB,
        X86_SIMD_F64,
        X86_SIMD_F16,
        FpRoundMode::RoundNearest,
        0x1F80,
        true,
    );
    let expected_payload = ((0x0000_0123_4567_89ABu64 >> 42) as u16) & 0x03FF;
    assert_eq!(snan.bits as u16, 0x7C00 | expected_payload | 0x0200);
    assert_eq!(snan.status & 1, 1);
    let qnan = SmirInterpreter::x86_simd_fp_convert_precision(
        0xFFF8_0123_4567_89AB,
        X86_SIMD_F64,
        X86_SIMD_F32,
        FpRoundMode::RoundNearest,
        0x1F80,
        true,
    );
    assert_eq!(qnan.bits, 0xFFC0_091A);
    assert_eq!(qnan.status & 1, 0);

    let denormal = SmirInterpreter::x86_simd_fp_convert_precision(
        1,
        X86_SIMD_F16,
        X86_SIMD_F32,
        FpRoundMode::RoundNearest,
        0x1F80,
        true,
    );
    assert_eq!(denormal.bits, 0x3380_0000);
    assert_eq!(denormal.status & (1 << 1), 1 << 1);
    let daz = SmirInterpreter::x86_simd_fp_convert_precision(
        1,
        X86_SIMD_F16,
        X86_SIMD_F32,
        FpRoundMode::RoundNearest,
        0x1F80 | (1 << 6),
        true,
    );
    assert_eq!(daz.bits, 0x3380_0000);
    assert_eq!(daz.status & (1 << 1), 1 << 1);
    let fp16_no_denormal_status = SmirInterpreter::x86_simd_fp_convert_precision(
        1,
        X86_SIMD_F16,
        X86_SIMD_F32,
        FpRoundMode::RoundNearest,
        0x1F80 | (1 << 6),
        false,
    );
    assert_eq!(fp16_no_denormal_status.bits, 0x3380_0000);
    assert_eq!(fp16_no_denormal_status.status, 0);

    let overflow = SmirInterpreter::x86_simd_fp_convert_precision(
        u64::from(f32::MAX.to_bits()),
        X86_SIMD_F32,
        X86_SIMD_F16,
        FpRoundMode::RoundNearest,
        0x1F80,
        true,
    );
    assert_eq!(overflow.bits, 0x7C00);
    assert_eq!(overflow.status & ((1 << 3) | (1 << 5)), (1 << 3) | (1 << 5));
    let underflow = SmirInterpreter::x86_simd_fp_convert_precision(
        u64::from(f32::MIN_POSITIVE.to_bits()),
        X86_SIMD_F32,
        X86_SIMD_F16,
        FpRoundMode::RoundNearest,
        0x1F80,
        true,
    );
    assert_eq!(underflow.bits, 0);
    assert_eq!(
        underflow.status & ((1 << 4) | (1 << 5)),
        (1 << 4) | (1 << 5)
    );
}
#[test]
fn lifted_x86_scalar_fp_convert_memory_fault_preserves_destination_and_flags() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let original = [0xA5A5_5A5A_0123_4567u64; 16];
    for (name, bytes, dst) in [
        ("legacy CVTSS2SD", &[0xF3, 0x0F, 0x5A, 0x00][..], 0usize),
        ("VEX VCVTSD2SS", &[0xC5, 0xF3, 0x5A, 0x00][..], 0usize),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        ctx.write_vreg(rax, 0x200);
        ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
        ctx.flags.lazy = None;
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[dst] = original;
        }
        let mut short_memory = FlatMemory::new(0x202);
        let exit = execute_lifted_x86(bytes, &mut ctx, &mut short_memory);
        assert!(
            matches!(
                exit,
                BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
            ),
            "{name}: {exit:?}"
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[dst], original, "{name}: destination");
        }
        ctx.flags.materialize_all();
        assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7, "{name}: flags");
    }
}
#[test]
fn lifted_vcvtps2ph_register_memory_mask_rounding_sae_and_fault_atomicity() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let midpoint = 1.0f32 + 2.0f32.powi(-11);
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;

    // ModRM:r/m is the destination and ModRM:reg is the source. The
    // immediate overrides an oppositely directed MXCSR rounding mode.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [u64::MAX; 16];
        for lane in 0..4 {
            SmirInterpreter::set_lane(&mut x86.xmm[2], lane, 32, u64::from(midpoint.to_bits()));
        }
        x86.mxcsr = (0x1F80 & !(3 << 13)) | (1 << 13); // Round down.
    }
    let exit = execute_lifted_x86(&[0xC4, 0xE3, 0x79, 0x1D, 0xD1, 0x02], &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..4 {
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], lane, 16), 0x3C01);
        }
        assert!(x86.xmm[1][1..].iter().all(|word| *word == 0));
    }

    // A masked memory destination writes only active 2-byte lanes.
    ctx.write_vreg(rax, 0x200);
    ctx.write_vreg(k1, 0b0101);
    memory.write(0x200, &[0xA5; 8]).unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for (lane, value) in [1.0f32, 2.0, 3.0, 4.0].into_iter().enumerate() {
            SmirInterpreter::set_lane(&mut x86.xmm[2], lane as u8, 32, u64::from(value.to_bits()));
        }
        x86.mxcsr = 0x1F80;
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x09, 0x1D, 0x10, 0x00],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    let mut stored = [0u8; 8];
    memory.read(0x200, &mut stored).unwrap();
    assert_eq!(&stored[0..2], &0x3C00u16.to_le_bytes());
    assert_eq!(&stored[2..4], &[0xA5; 2]);
    assert_eq!(&stored[4..6], &0x4200u16.to_le_bytes());
    assert_eq!(&stored[6..8], &[0xA5; 2]);

    // DAZ zeroes an FP32 denormal input; FTZ never zeroes an FP16
    // denormal output.
    ctx.write_vreg(k1, 0b11);
    memory.write(0x200, &[0xA5; 8]).unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 32, 1);
        SmirInterpreter::set_lane(
            &mut x86.xmm[2],
            1,
            32,
            u64::from(2.0f32.powi(-24).to_bits()),
        );
        x86.mxcsr = 0x1F80 | (1 << 6) | (1 << 15);
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x09, 0x1D, 0x10, 0x04],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    memory.read(0x200, &mut stored).unwrap();
    assert_eq!(u16::from_le_bytes(stored[0..2].try_into().unwrap()), 0);
    assert_eq!(u16::from_le_bytes(stored[2..4].try_into().unwrap()), 1);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mxcsr & (1 << 1), 0, "DAZ must suppress DE");
    }

    // Preflight covers every active lane before the first write.
    let mut short_memory = FlatMemory::new(0x204);
    short_memory.write(0x200, &[0xA5; 4]).unwrap();
    ctx.write_vreg(rax, 0x200);
    ctx.write_vreg(k1, 0b0101);
    let exit = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x09, 0x1D, 0x10, 0x00],
        &mut ctx,
        &mut short_memory,
    );
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: true, .. })
    ));
    let mut untouched = [0u8; 4];
    short_memory.read(0x200, &mut untouched).unwrap();
    assert_eq!(untouched, [0xA5; 4]);

    // An all-zero mask suppresses every destination memory fault.
    ctx.write_vreg(rax, 0x2000);
    ctx.write_vreg(k1, 0);
    let exit = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x09, 0x1D, 0x10, 0x00],
        &mut ctx,
        &mut short_memory,
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));

    // A backend write fault after successful preflight must not commit a
    // masked precision status update.
    let mut fault_inner = FlatMemory::new(0x400);
    fault_inner.write(0x200, &[0xA5; 4]).unwrap();
    let mut write_fault_memory = StoreFaultMemory {
        inner: fault_inner,
        stores_before_fault: 0,
    };
    ctx.write_vreg(rax, 0x200);
    ctx.write_vreg(k1, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 32, u64::from(midpoint.to_bits()));
        x86.mxcsr = 0x1F80;
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x09, 0x1D, 0x10, 0x00],
        &mut ctx,
        &mut write_fault_memory,
    );
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: true, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mxcsr & (1 << 5), 0);
    }

    // An unmasked conversion exception updates sticky status but commits
    // no memory write.
    ctx.write_vreg(rax, 0x200);
    ctx.write_vreg(k1, 1);
    short_memory.write(0x200, &[0xA5; 4]).unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 32, u64::from(f32::MAX.to_bits()));
        x86.mxcsr = 0x1F80 & !(1 << 10);
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x09, 0x1D, 0x10, 0x00],
        &mut ctx,
        &mut short_memory,
    );
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    short_memory.read(0x200, &mut untouched).unwrap();
    assert_eq!(untouched, [0xA5; 4]);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mxcsr & (1 << 3), 1 << 3);
    }

    // EVEX.b supplies SAE, not rounding: imm8 still selects truncation,
    // and a signaling NaN cannot update MXCSR or trap.
    ctx.write_vreg(k1, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [u64::MAX; 16];
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 32, 0x7F80_0001);
        x86.mxcsr = 0x1F80 & !(1 << 7);
    }
    let mxcsr_before = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.mxcsr,
        _ => unreachable!(),
    };
    let exit = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x99, 0x1D, 0xD1, 0x03],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mxcsr, mxcsr_before);
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[1], 0, 16) & 0x7C00,
            0x7C00
        );
        assert_ne!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 16) & 0x0200, 0);
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);
}
