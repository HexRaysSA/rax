use super::*;

#[test]
fn lifted_fp_compare_family_executes_all_predicates_masks_mxcsr_sae_and_faults() {
    fn vector_f32(values: &[u32], fill: u64) -> VecValue {
        let mut bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let mut out = [fill; 16];
        for (word, chunk) in bytes.chunks_exact(8).enumerate() {
            out[word] = u64::from_le_bytes(chunk.try_into().unwrap());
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
    fn vector_f16(values: &[u16], fill: u64) -> VecValue {
        let mut bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let mut out = [fill; 16];
        for (word, chunk) in bytes.chunks_exact(8).enumerate() {
            out[word] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        out
    }

    const TRUTH_TABLES: [u8; 16] = [
        0b0100, 0b0010, 0b0110, 0b1000, 0b1011, 0b1101, 0b1001, 0b0111, 0b1100, 0b1010, 0b1110,
        0b0000, 0b0011, 0b0101, 0b0001, 0b1111,
    ];
    const SIGNALING: [u8; 16] = [1, 2, 5, 6, 9, 10, 13, 14, 16, 19, 20, 23, 24, 27, 28, 31];
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let qnan = 0x7FC0_1234u32;
    let snan = 0x7F80_1234u32;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Lanes encode the four mutually exclusive relations in table order:
    // greater, less, equal, unordered. Both AVX predicate halves share the
    // same truth table; they differ only in QNaN signaling policy.
    for predicate in 0u8..32 {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[1] = sentinel;
            x86.xmm[2] = vector_f32(
                &[2.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits(), qnan],
                0,
            );
            x86.xmm[3] = vector_f32(
                &[
                    1.0f32.to_bits(),
                    2.0f32.to_bits(),
                    1.0f32.to_bits(),
                    0.0f32.to_bits(),
                ],
                0,
            );
            x86.mxcsr = 0x1F80;
        }
        execute_lifted_x86(&[0xC5, 0xE8, 0xC2, 0xCB, predicate], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            let table = TRUTH_TABLES[usize::from(predicate & 15)];
            let expected = (0..4)
                .map(|relation| {
                    if table & (1 << relation) != 0 {
                        u32::MAX
                    } else {
                        0
                    }
                })
                .collect::<Vec<_>>();
            assert_eq!(f32_lanes(&x86.xmm[1], 4), expected, "predicate {predicate}");
            assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
            assert_eq!(
                x86.mxcsr & 1 != 0,
                SIGNALING.contains(&predicate),
                "predicate {predicate} QNaN invalid status"
            );
        }
    }

    // FP16 comparisons share the complete 32-predicate truth table and
    // additionally cover DAZ-independent denormal, NaN, opmask, and
    // destination-width rules. Lanes encode greater, less, equal, unordered,
    // denormal, signed-zero equality, infinity equality, and SNaN.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = vector_f16(
            &[
                0x4000, 0x3C00, 0x3C00, 0x7E00, 0x0001, 0x8000, 0x7C00, 0x7D00,
            ],
            0,
        );
        x86.xmm[0] = vector_f16(&[0x3C00, 0x4000, 0x3C00, 0, 0, 0, 0x7C00, 0], 0);
        x86.k[2] = 0xFF;
        x86.k[3] = u64::MAX;
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x6C, 0x0A, 0xC2, 0xD8, 0],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[3], 0x64);
        assert_eq!(x86.mxcsr & 3, 3);
    }

    for daz in [false, true] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[2] = vector_f16(&[1], 0);
            x86.xmm[0] = vector_f16(&[0], 0);
            x86.k[2] = 1;
            x86.k[3] = u64::MAX;
            x86.mxcsr = 0x1F80 | if daz { 1 << 6 } else { 0 };
        }
        execute_lifted_x86(
            &[0x62, 0xF3, 0x6C, 0x0A, 0xC2, 0xD8, 0],
            &mut ctx,
            &mut memory,
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.k[3], 0, "FP16 DAZ changed comparison result");
            assert_ne!(x86.mxcsr & (1 << 1), 0, "FP16 DAZ suppressed DE");
        }
    }

    // Packed FP16 broadcast compares the same m16 value against every
    // active source lane and zeros all inactive destination mask bits.
    memory.write(0x100, &0x3C00u16.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = vector_f16(
            &[
                0x3C00, 0x4000, 0x3C00, 0x4000, 0x3C00, 0x4000, 0x3C00, 0x4000,
            ],
            0,
        );
        x86.k[2] = 0x55;
        x86.k[3] = u64::MAX;
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x6C, 0x1A, 0xC2, 0x18, 0],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[3], 0x55);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }

    // Scalar FP16 SAE suppresses a signaling-predicate QNaN exception.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = vector_f16(&[0x7E00], 0);
        x86.xmm[0] = vector_f16(&[0], 0);
        x86.k[2] = 1;
        x86.k[3] = u64::MAX;
        x86.mxcsr = 0x1F80 & !(1 << 7);
    }
    let fp16_sae = execute_lifted_x86(
        &[0x62, 0xF3, 0x6E, 0x1A, 0xC2, 0xD8, 5],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(fp16_sae, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[3], 1);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }

    // An inactive scalar opmask suppresses the m16 load; an active mask
    // exposes the fault without committing the destination opmask.
    ctx.write_vreg(rax, 0x300);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[2] = 0;
        x86.k[3] = u64::MAX;
    }
    let fp16_suppressed_fault = execute_lifted_x86(
        &[0x62, 0xF3, 0x6E, 0x0A, 0xC2, 0x18, 1],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        fp16_suppressed_fault,
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[3], 0);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[2] = 1;
        x86.k[3] = 0xAA;
    }
    let fp16_fault = execute_lifted_x86(
        &[0x62, 0xF3, 0x6E, 0x0A, 0xC2, 0x18, 1],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        fp16_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[3], 0xAA);
    }

    // Legacy scalar preserves every bit above its result lane. VEX scalar
    // copies lanes 1..3 from vvvv and clears all state above bit 127.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = vector_f32(
            &[
                1.0f32.to_bits(),
                11.0f32.to_bits(),
                12.0f32.to_bits(),
                13.0f32.to_bits(),
            ],
            sentinel[0],
        );
        x86.xmm[3] = vector_f32(&[1.0f32.to_bits(); 4], 0);
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(&[0xF3, 0x0F, 0xC2, 0xCB, 0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            f32_lanes(&x86.xmm[1], 4),
            [
                u32::MAX,
                11.0f32.to_bits(),
                12.0f32.to_bits(),
                13.0f32.to_bits()
            ]
        );
        assert!(x86.xmm[1][2..].iter().all(|word| *word == sentinel[0]));
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[2] = vector_f32(
            &[
                1.0f32.to_bits(),
                21.0f32.to_bits(),
                22.0f32.to_bits(),
                23.0f32.to_bits(),
            ],
            sentinel[0],
        );
        x86.xmm[3] = vector_f32(&[2.0f32.to_bits(); 4], 0);
    }
    execute_lifted_x86(&[0xC5, 0xEA, 0xC2, 0xCB, 4], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            f32_lanes(&x86.xmm[1], 4),
            [
                u32::MAX,
                21.0f32.to_bits(),
                22.0f32.to_bits(),
                23.0f32.to_bits()
            ]
        );
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    }

    // DAZ converts a denormal operand to signed zero without DE; without
    // DAZ the denormal remains unequal to zero and records DE.
    for (daz, expected, denormal_status) in [(false, 0u32, true), (true, u32::MAX, false)] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[2] = vector_f32(&[1, 0, 0, 0], 0);
            x86.xmm[3] = vector_f32(&[0; 4], 0);
            x86.mxcsr = 0x1F80 | if daz { 1 << 6 } else { 0 };
        }
        execute_lifted_x86(&[0xC5, 0xE8, 0xC2, 0xCB, 0], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(f32_lanes(&x86.xmm[1], 1), [expected]);
            assert_eq!(x86.mxcsr & (1 << 1) != 0, denormal_status);
        }
    }

    // Every predicate invalidates SNaN. An unmasked invalid exception sets
    // MXCSR.IE but leaves the architectural destination fully unchanged.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[2] = vector_f32(&[snan, 0, 0, 0], 0);
        x86.xmm[3] = vector_f32(&[0; 4], 0);
        x86.mxcsr = 0x1F80 & !(1 << 7);
    }
    let invalid = execute_lifted_x86(&[0xC5, 0xE8, 0xC2, 0xCB, 0], &mut ctx, &mut memory);
    assert!(matches!(
        invalid,
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
        assert_ne!(x86.mxcsr & 1, 0);
    }

    // Scalar EVEX SAE suppresses MXCSR status and traps while retaining the
    // signaling predicate's unordered truth value in the destination bit.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[18] = vector_f32(&[qnan, 0, 0, 0], 0);
        x86.xmm[19] = vector_f32(&[0; 4], 0);
        x86.k[2] = 1;
        x86.k[3] = u64::MAX;
        x86.mxcsr = 0x1F80 & !(1 << 7);
    }
    let sae = execute_lifted_x86(
        &[0x62, 0xB1, 0x6E, 0x12, 0xC2, 0xDB, 0x05],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(sae, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[3], 1);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }

    // EVEX broadcast compares one memory scalar against all active lanes;
    // the write mask both zeroes inactive results and suppresses their
    // memory accesses and floating-point exceptions.
    memory.write(0x100, &qnan.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = vector_f32(&[0; 16], 0);
        x86.k[2] = 0x5555;
        x86.k[3] = u64::MAX;
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(
        &[0x62, 0xF1, 0x6C, 0x5A, 0xC2, 0x18, 0x03],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[3], 0x5555);
        assert_eq!(x86.mxcsr & 1, 0);
    }

    ctx.write_vreg(rax, 0x300);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[2] = 0;
        x86.k[3] = u64::MAX;
        x86.mxcsr = 0x1F80;
    }
    let suppressed_fault = execute_lifted_x86(
        &[0x62, 0xF1, 0x6E, 0x0A, 0xC2, 0x18, 0x01],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        suppressed_fault,
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[3], 0);
        assert_eq!(x86.mxcsr, 0x1F80);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[2] = 1;
        x86.k[3] = 0xAA;
    }
    let fault = execute_lifted_x86(
        &[0x62, 0xF1, 0x6E, 0x0A, 0xC2, 0x18, 0x01],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[3], 0xAA);
    }

    // Legacy packed operands use Type 2 alignment rules.
    ctx.write_vreg(rax, 0x101);
    let misaligned = execute_lifted_x86(&[0x0F, 0xC2, 0x08, 0], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_round_family_executes_mxcsr_daz_exceptions_merges_and_faults() {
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
    fn vector_f64(values: &[u64], fill: u64) -> VecValue {
        let mut out = [fill; 16];
        out[..values.len()].copy_from_slice(values);
        out
    }
    fn f64_lanes(value: &VecValue, count: usize) -> Vec<u64> {
        value[..count].to_vec()
    }

    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    let inputs = [2.5f32, -2.5, 2.1, -2.1].map(f32::to_bits);
    for (mode, expected) in [
        (0u8, [2.0f32, -2.0, 2.0, -2.0]),
        (1, [2.0f32, -3.0, 2.0, -3.0]),
        (2, [3.0f32, -2.0, 3.0, -2.0]),
        (3, [2.0f32, -2.0, 2.0, -2.0]),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = [upper; 16];
            x86.xmm[10] = vector_f32(&inputs, 0);
            x86.mxcsr = 0x1F80;
        }
        execute_lifted_x86(
            &[0x66, 0x45, 0x0F, 0x3A, 0x08, 0xCA, mode],
            &mut ctx,
            &mut memory,
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                f32_lanes(&x86.xmm[9], 4),
                expected.map(f32::to_bits),
                "mode {mode}"
            );
            assert!(x86.xmm[9][2..].iter().all(|word| *word == upper));
            assert_ne!(x86.mxcsr & (1 << 5), 0, "mode {mode}: precision");
        }
    }

    // VEX.256 rounds all eight lanes and clears state above bit 255.
    let packed256 = [2.9f32, -2.1, 3.0, -3.0, 4.7, -4.2, 0.5, -0.5];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[10] = vector_f32(&packed256.map(f32::to_bits), upper);
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(&[0xC4, 0x43, 0x7D, 0x08, 0xCA, 0x01], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            f32_lanes(&x86.xmm[9], 8),
            packed256.map(|value| value.floor().to_bits())
        );
        assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
    }

    // Double-precision packed and scalar forms use the same control fields.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = [upper; 16];
        x86.xmm[10] = vector_f64(&[2.1f64.to_bits(), (-2.9f64).to_bits()], 0);
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(
        &[0x66, 0x45, 0x0F, 0x3A, 0x09, 0xCA, 0x02],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            f64_lanes(&x86.xmm[9], 2),
            [3.0f64.to_bits(), (-2.0f64).to_bits()]
        );
        assert!(x86.xmm[9][2..].iter().all(|word| *word == upper));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[10] = vector_f64(&[(-2.9f64).to_bits(), 99.0f64.to_bits()], 0);
        x86.xmm[11] = vector_f64(&[88.0f64.to_bits(), 17.0f64.to_bits()], upper);
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(&[0xC4, 0x43, 0x21, 0x0B, 0xCA, 0x03], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            f64_lanes(&x86.xmm[9], 2),
            [(-2.0f64).to_bits(), 17.0f64.to_bits()]
        );
        assert!(x86.xmm[9][2..].iter().all(|word| *word == 0));
    }

    // VEX scalar form obtains untouched lanes from vvvv and clears all
    // state above bit 127; its rounding mode is selected dynamically.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[10] = vector_f32(&[2.1f32.to_bits(); 4], 0);
        x86.xmm[11] = vector_f32(
            &[
                99.0f32.to_bits(),
                11.0f32.to_bits(),
                12.0f32.to_bits(),
                13.0f32.to_bits(),
            ],
            upper,
        );
        x86.mxcsr = (0x1F80 & !(3 << 13)) | (2 << 13);
    }
    execute_lifted_x86(&[0xC4, 0x43, 0x21, 0x0A, 0xCA, 0x04], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            f32_lanes(&x86.xmm[9], 4),
            [3.0f32, 11.0, 12.0, 13.0].map(f32::to_bits)
        );
        assert!(x86.xmm[9][2..].iter().all(|word| *word == 0));
    }

    // DAZ changes a positive subnormal rounded toward +infinity from 1.0
    // to +0.0, and the DAZ conversion itself does not signal precision.
    for (daz, expected, precision) in [
        (false, 1.0f32.to_bits(), true),
        (true, 0.0f32.to_bits(), false),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = sentinel;
            x86.xmm[10] = vector_f32(&[1, 0, 0, 0], 0);
            x86.mxcsr = 0x1F80 | if daz { 1 << 6 } else { 0 };
        }
        execute_lifted_x86(
            &[0x66, 0x45, 0x0F, 0x3A, 0x0A, 0xCA, 0x02],
            &mut ctx,
            &mut memory,
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(f32_lanes(&x86.xmm[9], 1), [expected]);
            assert_eq!(x86.mxcsr & (1 << 5) != 0, precision);
        }
    }

    // Masked invalid quiets SNaN while preserving its sign/payload. Bit 3
    // suppresses precision only; invalid status is still recorded.
    let snan = 0x7F80_1234u32;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[10] = vector_f32(&[snan, 0, 0, 0], 0);
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(
        &[0x66, 0x45, 0x0F, 0x3A, 0x0A, 0xCA, 0x08],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(f32_lanes(&x86.xmm[9], 1), [snan | 0x0040_0000]);
        assert_ne!(x86.mxcsr & 1, 0);
        assert_eq!(x86.mxcsr & (1 << 5), 0);
    }

    // Unmasked precision and invalid exceptions update MXCSR status but
    // fault before any architectural vector write.
    for (input, imm, mask_bit, status_bit) in
        [(1.5f32.to_bits(), 0x00, 12u32, 5u32), (snan, 0x08, 7, 0)]
    {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = sentinel;
            x86.xmm[10] = vector_f32(&[input, 0, 0, 0], 0);
            x86.mxcsr = 0x1F80 & !(1 << mask_bit);
        }
        let exit = execute_lifted_x86(
            &[0x66, 0x45, 0x0F, 0x3A, 0x0A, 0xCA, imm],
            &mut ctx,
            &mut memory,
        );
        assert!(matches!(
            exit,
            BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
        ));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[9], sentinel);
            assert_ne!(x86.mxcsr & (1 << status_bit), 0);
        }
    }

    // Legacy packed memory requires 16-byte alignment; VEX packed memory
    // is unaligned-capable but still faults atomically on a short operand.
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.mxcsr = 0x1F80;
    }
    let misaligned = execute_lifted_x86(
        &[0x66, 0x44, 0x0F, 0x3A, 0x08, 0x08, 0x08],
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

    ctx.write_vreg(rax, 0x3F0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.mxcsr = 0x1F80;
    }
    let fault = execute_lifted_x86(&[0xC4, 0x63, 0x7D, 0x09, 0x08, 0x08], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[9], sentinel);
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
