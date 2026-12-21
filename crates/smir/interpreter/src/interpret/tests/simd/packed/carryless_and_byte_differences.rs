use super::*;

#[test]
fn lifted_pclmulqdq_executes_selectors_blocks_aliases_memory_and_faults() {
    fn clmul(a: u64, b: u64) -> (u64, u64) {
        let mut product = 0u128;
        for bit in 0..64 {
            if (b >> bit) & 1 != 0 {
                product ^= u128::from(a) << bit;
            }
        }
        (product as u64, (product >> 64) as u64)
    }
    fn selected(src1: &[u64], src2: &[u64], blocks: usize, imm: u8) -> Vec<u64> {
        let mut out = Vec::with_capacity(blocks * 2);
        for block in 0..blocks {
            let a = src1[block * 2 + usize::from(imm & 1)];
            let b = src2[block * 2 + usize::from((imm >> 4) & 1)];
            let (lo, hi) = clmul(a, b);
            out.extend([lo, hi]);
        }
        out
    }

    let src1: [u64; 8] = [
        0xFEDC_BA98_7654_3210,
        0x0123_4567_89AB_CDEF,
        u64::MAX,
        0x8000_0000_0000_0001,
        0x1111_2222_3333_4444,
        0xAAAA_5555_AAAA_5555,
        0xDEAD_BEEF_CAFE_BABE,
        0x0000_0000_0000_0001,
    ];
    let src2: [u64; 8] = [
        0x1357_9BDF_2468_ACE0,
        0x0F0E_0D0C_0B0A_0908,
        0x5555_5555_5555_5555,
        0x7FFF_FFFF_FFFF_FFFF,
        0x0101_0101_0101_0101,
        0xFFFF_0000_FFFF_0000,
        0x3141_5926_5358_9793,
        0xFFFF_FFFF_FFFF_FFFF,
    ];
    let memory_src: [u64; 8] = [
        0x2222_3333_4444_5555,
        0xABCD_EF01_2345_6789,
        0x0102_0304_0506_0708,
        0x8877_6655_4433_2211,
        0x8000_0000_0000_0000,
        3,
        0xF0F0_F0F0_0F0F_0F0F,
        0x1234_0000_5678_0000,
    ];
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    let memory_bytes = memory_src
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    memory.write(0x101, &memory_bytes).unwrap();
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Legacy form intrinsically aliases destination and source 1. Exercise
    // all selector combinations plus ignored immediate bits.
    for imm in [0x00u8, 0x01, 0x10, 0x11, 0xEF] {
        let mut first = [upper; 16];
        first[..2].copy_from_slice(&src1[..2]);
        let mut second = [0u64; 16];
        second[..2].copy_from_slice(&src2[..2]);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = first;
            x86.xmm[10] = second;
        }
        execute_lifted_x86(
            &[0x66, 0x45, 0x0F, 0x3A, 0x44, 0xCA, imm],
            &mut ctx,
            &mut memory,
        );
        let expected = selected(&src1[..2], &src2[..2], 1, imm);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(&x86.xmm[9][..2], expected.as_slice());
            assert!(x86.xmm[9][2..].iter().all(|word| *word == upper));
        }
    }

    // VEX.256 destination/source aliasing remains block-local and zeros all
    // state above the active vector length.
    let mut first = [upper; 16];
    first[..4].copy_from_slice(&src1[..4]);
    let mut second = [0u64; 16];
    second[..4].copy_from_slice(&src2[..4]);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = first;
        x86.xmm[10] = second;
    }
    execute_lifted_x86(&[0xC4, 0x43, 0x35, 0x44, 0xCA, 0x11], &mut ctx, &mut memory);
    let expected = selected(&src1[..4], &src2[..4], 2, 0x11);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[9][..4], expected.as_slice());
        assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
    }

    // EVEX.512 high registers perform four independent products.
    let mut first = [0u64; 16];
    first[..8].copy_from_slice(&src1);
    let mut second = [0u64; 16];
    second[..8].copy_from_slice(&src2);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[16] = second;
        x86.xmm[17] = sentinel;
        x86.xmm[18] = first;
    }
    execute_lifted_x86(
        &[0x62, 0xA3, 0x6D, 0x40, 0x44, 0xC8, 0x10],
        &mut ctx,
        &mut memory,
    );
    let expected = selected(&src1, &src2, 4, 0x10);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[17][..8], expected.as_slice());
        assert!(x86.xmm[17][8..].iter().all(|word| *word == 0));
    }

    // EVEX Full-Mem is unaligned-capable and uses one plain, non-fault-
    // suppressed vector load.
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
    }
    execute_lifted_x86(
        &[0x62, 0xE3, 0x6D, 0x40, 0x44, 0x08, 0x11],
        &mut ctx,
        &mut memory,
    );
    let expected = selected(&src1, &memory_src, 4, 0x11);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[17][..8], expected.as_slice());
    }

    // Legacy memory misalignment is #GP(0) before destination mutation.
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
    }
    let misaligned = execute_lifted_x86(
        &[0x66, 0x44, 0x0F, 0x3A, 0x44, 0x08, 0x11],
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

    // EVEX has no fault suppression: an unavailable byte in the full
    // memory operand faults before any destination write.
    ctx.write_vreg(rax, 0x3E1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
    }
    let fault = execute_lifted_x86(
        &[0x62, 0xE3, 0x6D, 0x40, 0x44, 0x08, 0x11],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[17], sentinel);
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_immediate_blends_execute_raw_masks_repetition_aliases_and_faults() {
    fn vector(bytes: &[u8], fill: u64) -> VecValue {
        let mut out = [fill; 16];
        for (word, chunk) in bytes.chunks_exact(8).enumerate() {
            out[word] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        out
    }
    fn bytes(value: &VecValue, len: usize) -> Vec<u8> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(len)
            .collect()
    }
    fn blend(first: &[u8], second: &[u8], elem_bytes: usize, imm: u8, repeat_128: bool) -> Vec<u8> {
        let lanes = first.len() / elem_bytes;
        let block_lanes = 16 / elem_bytes;
        let mut out = Vec::with_capacity(first.len());
        for lane in 0..lanes {
            let bit = if repeat_128 { lane % block_lanes } else { lane };
            let source = if (imm >> bit) & 1 != 0 { second } else { first };
            out.extend_from_slice(&source[lane * elem_bytes..(lane + 1) * elem_bytes]);
        }
        out
    }

    let first = (0..32).map(|i| (i * 29 + 3) as u8).collect::<Vec<_>>();
    let second = (0..32)
        .map(|i| (0xF1u16.wrapping_sub((i * 17) as u16)) as u8)
        .collect::<Vec<_>>();
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    memory.write(0x100, &second[..16]).unwrap();
    memory.write(0x181, &second).unwrap();
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    for (opcode, elem_bytes, imm, repeat) in [
        (0x0C, 4usize, 0x5A, false),
        (0x0D, 8, 0x02, false),
        (0x0E, 2, 0xA5, true),
    ] {
        let mut dst = vector(&first[..16], upper);
        dst[2..].fill(upper);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = dst;
            x86.xmm[10] = vector(&second[..16], 0);
        }
        execute_lifted_x86(
            &[0x66, 0x45, 0x0F, 0x3A, opcode, 0xCA, imm],
            &mut ctx,
            &mut memory,
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                bytes(&x86.xmm[9], 16),
                blend(&first[..16], &second[..16], elem_bytes, imm, repeat)
            );
            assert!(x86.xmm[9][2..].iter().all(|word| *word == upper));
        }
    }

    for (opcode, elem_bytes, imm, repeat) in [
        (0x0C, 4usize, 0xA5, false),
        (0x0D, 8, 0x05, false),
        (0x0E, 2, 0xA5, true),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = sentinel;
            x86.xmm[10] = vector(&second, 0);
            x86.xmm[11] = vector(&first, 0);
        }
        execute_lifted_x86(
            &[0xC4, 0x43, 0x25, opcode, 0xCA, imm],
            &mut ctx,
            &mut memory,
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                bytes(&x86.xmm[9], 32),
                blend(&first, &second, elem_bytes, imm, repeat)
            );
            assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
        }
    }

    // VEX source1/destination aliasing must read all old lanes before the
    // architectural zeroing write.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vector(&first, upper);
        x86.xmm[10] = vector(&second, 0);
    }
    execute_lifted_x86(&[0xC4, 0x43, 0x35, 0x0C, 0xCA, 0xA5], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[9], 32),
            blend(&first, &second, 4, 0xA5, false)
        );
    }

    // VEX memory is unaligned-capable.
    ctx.write_vreg(rax, 0x181);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3] = vector(&first, 0);
    }
    execute_lifted_x86(&[0xC4, 0xE3, 0x65, 0x0C, 0x08, 0xA5], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[1], 32),
            blend(&first, &second, 4, 0xA5, false)
        );
    }

    // Legacy Type-4 alignment faults before the load and destination write.
    ctx.write_vreg(rax, 0x181);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
    }
    let misaligned = execute_lifted_x86(
        &[0x66, 0x44, 0x0F, 0x3A, 0x0D, 0x08, 0x02],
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
        x86.xmm[1] = sentinel;
    }
    let fault = execute_lifted_x86(&[0xC4, 0xE3, 0x65, 0x0C, 0x08, 0xA5], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_mpsadbw_executes_block_selectors_aliases_alignment_faults_and_flags() {
    fn vector(bytes: &[u8], fill: u64) -> VecValue {
        let mut out = [fill; 16];
        for (word, chunk) in bytes.chunks_exact(8).enumerate() {
            out[word] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        out
    }
    fn words(value: &VecValue, count: usize) -> Vec<u16> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count * 2)
            .collect::<Vec<_>>()
            .chunks_exact(2)
            .map(|chunk| u16::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }
    fn reference(first: &[u8], second: &[u8], imm: u8) -> Vec<u16> {
        let blocks = first.len() / 16;
        let mut out = Vec::with_capacity(blocks * 8);
        for block in 0..blocks {
            let control = if block & 1 == 0 { imm } else { imm >> 3 };
            let first_select = ((control >> 2) & 1) * 4;
            let second_select = (control & 3) * 4;
            let base = block * 16;
            for output in 0..8usize {
                let mut sum = 0u16;
                for tap in 0..4usize {
                    let a = first[base + usize::from(first_select) + output + tap];
                    let b = second[base + usize::from(second_select) + tap];
                    sum += u16::from(a.abs_diff(b));
                }
                out.push(sum);
            }
        }
        out
    }

    let first = (0..32).map(|i| (i * 37 + 11) as u8).collect::<Vec<_>>();
    let second = (0..32)
        .map(|i| (0xF7u16.wrapping_sub((i * 19) as u16)) as u8)
        .collect::<Vec<_>>();
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    memory.write(0x101, &second).unwrap();
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Exercise every legacy selector combination. Bits 7:3 are ignored,
    // destination/source1 aliasing is intrinsic, and upper state survives.
    for selector in 0..8u8 {
        let imm = selector | 0xF8;
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = vector(&first[..16], upper);
            x86.xmm[10] = vector(&second[..16], 0);
        }
        execute_lifted_x86(
            &[0x66, 0x45, 0x0F, 0x3A, 0x42, 0xCA, imm],
            &mut ctx,
            &mut memory,
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                words(&x86.xmm[9], 8),
                reference(&first[..16], &second[..16], imm)
            );
            assert!(x86.xmm[9][2..].iter().all(|word| *word == upper));
        }
    }

    // VEX.256 uses independent selector fields for each 128-bit block.
    // Source1/destination aliasing must snapshot both blocks before writeback.
    let imm = 0x38;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vector(&first, upper);
        x86.xmm[10] = vector(&second, 0);
    }
    execute_lifted_x86(&[0xC4, 0x43, 0x35, 0x42, 0xCA, imm], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(words(&x86.xmm[9], 16), reference(&first, &second, imm));
        assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
    }

    // VEX memory is unaligned-capable and reads a complete 256-bit operand.
    ctx.write_vreg(rax, 0xF0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[11] = vector(&first, 0);
    }
    execute_lifted_x86(
        &[0xC4, 0x63, 0x25, 0x42, 0x48, 0x11, imm],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(words(&x86.xmm[9], 16), reference(&first, &second, imm));
    }

    // EVEX.128 merge masking preserves inactive low words but clears all
    // architectural destination state above the selected VL.
    let k2 = VReg::Arch(ArchReg::X86(X86Reg::K(2)));
    let xmm_mask = 0x55u64;
    ctx.write_vreg(k2, xmm_mask);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[10] = vector(&first[..16], upper);
        x86.xmm[11] = vector(&second[..16], upper);
    }
    execute_lifted_x86(
        &[0x62, 0x53, 0x2E, 0x0A, 0x42, 0xCB, 0xE7],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let mut expected = reference(&first[..16], &second[..16], 0xE7);
        for lane in 0..8 {
            if xmm_mask & (1u64 << lane) == 0 {
                expected[lane] = 0xCCCC;
            }
        }
        assert_eq!(words(&x86.xmm[9], 8), expected);
        assert!(x86.xmm[9][2..].iter().all(|word| *word == 0));
    }

    // AVX10.2 VL=512 repeats the low/high selector fields across even/odd
    // 128-bit lanes and masks all 32 destination words. This merge case
    // also aliases dst/src1, requiring both source and merge snapshots.
    let first512 = (0..64).map(|i| (i * 29 + 7) as u8).collect::<Vec<_>>();
    let second512 = (0..64)
        .map(|i| (0xFBu16.wrapping_sub((i * 23) as u16)) as u8)
        .collect::<Vec<_>>();
    let mask_bits = 0xA55A_C33Cu64;
    let k3 = VReg::Arch(ArchReg::X86(X86Reg::K(3)));
    ctx.write_vreg(k3, mask_bits);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[16] = vector(&first512, 0);
        x86.xmm[18] = vector(&second512, 0);
    }
    execute_lifted_x86(
        &[0x62, 0xA3, 0x7E, 0x43, 0x42, 0xC2, 0x3F],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let mut expected = reference(&first512, &second512, 0x3F);
        let old_words = words(&vector(&first512, 0), 32);
        for lane in 0..32 {
            if mask_bits & (1u64 << lane) == 0 {
                expected[lane] = old_words[lane];
            }
        }
        assert_eq!(words(&x86.xmm[16], 32), expected);
    }

    // Zero masking clears inactive words. The result maximum remains
    // bounded by 4 * |0 - 255| = 1020, representable in u16.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[16] = sentinel;
        x86.xmm[17] = vector(&first512, 0);
        x86.xmm[18] = vector(&second512, 0);
    }
    execute_lifted_x86(
        &[0x62, 0xA3, 0x76, 0xC3, 0x42, 0xC2, 0x3F],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let mut expected = reference(&first512, &second512, 0x3F);
        for lane in 0..32 {
            if mask_bits & (1u64 << lane) == 0 {
                expected[lane] = 0;
            }
        }
        assert_eq!(words(&x86.xmm[16], 32), expected);
        assert!(expected.iter().all(|&word| word <= 1020));
    }

    // E4NF does not provide memory fault suppression. Even an all-zero
    // write mask performs the complete 64-byte FULLMEM load before dst.
    ctx.write_vreg(k2, 0);
    ctx.write_vreg(rax, 0x3F0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3] = vector(&first512, 0);
    }
    let fault = execute_lifted_x86(
        &[0x62, 0xF3, 0x66, 0x4A, 0x42, 0x08, 0x3F],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
    }

    // The same address violates the legacy 16-byte alignment requirement
    // before either the load or destination mutation.
    ctx.write_vreg(rax, 0xF1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
    }
    let misaligned = execute_lifted_x86(
        &[0x66, 0x44, 0x0F, 0x3A, 0x42, 0x08, 0x07],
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

    // An incomplete VEX memory operand faults before upper-state clearing.
    ctx.write_vreg(rax, 0x3F0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[11] = vector(&first, 0);
    }
    let fault = execute_lifted_x86(&[0xC4, 0x63, 0x25, 0x42, 0x08, imm], &mut ctx, &mut memory);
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
#[test]
fn lifted_vdbpsadbw_executes_dword_shuffle_sad_masks_aliases_and_faults() {
    fn vector(bytes: &[u8], fill: u64) -> VecValue {
        let mut out = [fill; 16];
        for (word, chunk) in bytes.chunks_exact(8).enumerate() {
            out[word] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        out
    }
    fn words(value: &VecValue, count: usize) -> Vec<u16> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count * 2)
            .collect::<Vec<_>>()
            .chunks_exact(2)
            .map(|chunk| u16::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }
    fn reference(first: &[u8], second: &[u8], imm: u8) -> Vec<u16> {
        let mut shuffled = vec![0u8; second.len()];
        for block in (0..second.len()).step_by(16) {
            for dword in 0..4usize {
                let selector = usize::from((imm >> (2 * dword)) & 3);
                shuffled[block + dword * 4..block + dword * 4 + 4]
                    .copy_from_slice(&second[block + selector * 4..block + selector * 4 + 4]);
            }
        }

        let mut result = Vec::with_capacity(first.len() / 2);
        for block in (0..first.len()).step_by(8) {
            for (first_offset, shuffled_offset) in [(0, 0), (0, 1), (4, 2), (4, 3)] {
                let mut sum = 0u16;
                for byte in 0..4usize {
                    sum += u16::from(
                        first[block + first_offset + byte]
                            .abs_diff(shuffled[block + shuffled_offset + byte]),
                    );
                }
                result.push(sum);
            }
        }
        result
    }

    let first = (0..64)
        .map(|lane| (lane as u8).wrapping_mul(0x5D).wrapping_add(0x21))
        .collect::<Vec<_>>();
    let second = (0..64)
        .map(|lane| (lane as u8).wrapping_mul(0x97).wrapping_add(0x53))
        .collect::<Vec<_>>();
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k2 = VReg::Arch(ArchReg::X86(X86Reg::K(2)));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Exhaust all four independent two-bit dword selectors in imm8.
    for imm in 0..=u8::MAX {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[1] = sentinel;
            x86.xmm[2] = vector(&first[..16], 0);
            x86.xmm[3] = vector(&second[..16], 0);
        }
        execute_lifted_x86(
            &[0x62, 0xF3, 0x6D, 0x08, 0x42, 0xCB, imm],
            &mut ctx,
            &mut memory,
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                words(&x86.xmm[1], 8),
                reference(&first[..16], &second[..16], imm),
                "VDBPSADBW imm8={imm:#04x}",
            );
            assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
        }
    }

    // imm8=E4 selects all four source dwords and a zeroing word mask
    // applies after all 32 ZMM results are computed from high registers.
    let mask = 0xA55A_C33Cu64;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.xmm[18] = vector(&first, 0);
        x86.xmm[19] = vector(&second, 0);
        x86.k[3] = mask;
    }
    execute_lifted_x86(
        &[0x62, 0xA3, 0x6D, 0xC3, 0x42, 0xCB, 0xE4],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let actual = words(&x86.xmm[17], 32);
        let expected = reference(&first, &second, 0xE4);
        for lane in 0..32 {
            assert_eq!(
                actual[lane],
                if mask & (1u64 << lane) != 0 {
                    expected[lane]
                } else {
                    0
                },
                "VDBPSADBW lane {lane}",
            );
        }
        assert!(expected.iter().all(|word| *word <= 4 * 255));
    }

    // A YMM destination may alias the shuffled second source; all input
    // bytes are consumed before writeback and state above VL is cleared.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[8] = vector(&second[..32], 0xA5A5_A5A5_A5A5_A5A5);
        x86.xmm[9] = vector(&first[..32], 0);
    }
    execute_lifted_x86(
        &[0x62, 0x53, 0x35, 0x28, 0x42, 0xC0, 0x1B],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            words(&x86.xmm[8], 16),
            reference(&first[..32], &second[..32], 0x1B)
        );
        assert!(x86.xmm[8][4..].iter().all(|word| *word == 0));
    }

    // E4NF performs the complete FULLMEM read even when every write-mask
    // bit is clear, and the fault precedes all destination state changes.
    ctx.write_vreg(rax, 0x3F0);
    ctx.write_vreg(k2, 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[2] = vector(&first, 0);
    }
    let fault = execute_lifted_x86(
        &[0x62, 0xF3, 0x6D, 0x4A, 0x42, 0x08, 0xE4],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_psadbw_executes_all_widths_aliases_upper_state_and_faults() {
    fn vector(bytes: &[u8], fill: u64) -> VecValue {
        let mut out = [fill; 16];
        for (word, chunk) in bytes.chunks_exact(8).enumerate() {
            out[word] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        out
    }
    fn reference(first: &[u8], second: &[u8]) -> Vec<u64> {
        first
            .chunks_exact(8)
            .zip(second.chunks_exact(8))
            .map(|(a, b)| {
                a.iter()
                    .zip(b)
                    .map(|(&x, &y)| u64::from(x.abs_diff(y)))
                    .sum()
            })
            .collect()
    }

    let mut first = (0..64).map(|i| (i * 37 + 11) as u8).collect::<Vec<_>>();
    let mut second = (0..64)
        .map(|i| (0xF7u16.wrapping_sub((i * 19) as u16)) as u8)
        .collect::<Vec<_>>();
    // Include the architectural maximum 8 * |0 - 255| = 2040 in block 0.
    first[..8].fill(0);
    second[..8].fill(255);
    let expected = reference(&first, &second);
    assert_eq!(expected[0], 2040);

    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    memory.write(0x101, &second).unwrap();
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = vector(&first[..8], 0)[0];
        x86.mm[1] = vector(&second[..8], 0)[0];
        x86.x87.tag_word = 0xFFFF;
        x86.x87.status_word = 6 << 11;
    }
    execute_lifted_x86(&[0x0F, 0xF6, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], expected[0]);
        assert_eq!(x86.x87.tag_word, 0);
        assert_eq!(x86.x87.status_word & 0x3800, 6 << 11);
    }

    // The destructive same-register form snapshots both inputs before
    // writing and therefore produces an exact zero sum.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = vector(&first[..8], 0)[0];
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0xF6, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0);
        assert_eq!(x86.x87.tag_word, 0);
    }

    // The m64 source is unaligned-capable and completes before MMX state
    // entry; a crossing fault preserves both destination and x87 tags.
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = vector(&first[..8], 0)[0];
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0xF6, 0x40, 0x01], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], expected[0]);
        assert_eq!(x86.x87.tag_word, 0);
    }

    ctx.write_vreg(rax, 0x3FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0xA55A_C33C_F00F_8111;
        x86.x87.tag_word = 0xFFFF;
    }
    let mmx_fault = execute_lifted_x86(&[0x0F, 0xF6, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        mmx_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0xA55A_C33C_F00F_8111);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
    }

    // Legacy PSADBW intrinsically aliases destination/source1 and preserves
    // the architectural state above bit 127.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vector(&first[..16], upper);
        x86.xmm[10] = vector(&second[..16], 0);
    }
    execute_lifted_x86(&[0x66, 0x45, 0x0F, 0xF6, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[9][..2], &expected[..2]);
        assert!(x86.xmm[9][2..].iter().all(|word| *word == upper));
    }

    // VEX.128 destination/source1 and destination/source2 aliases both
    // require complete input snapshots; VEX clears all state above bit 127.
    for (insn, src1, src2) in [
        (
            &[0xC4, 0x41, 0x31, 0xF6, 0xCA][..],
            vector(&first[..16], upper),
            vector(&second[..16], 0),
        ),
        (
            &[0xC4, 0x41, 0x21, 0xF6, 0xC9][..],
            vector(&first[..16], 0),
            vector(&second[..16], upper),
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = if insn[4] == 0xCA { src1 } else { src2 };
            x86.xmm[10] = vector(&second[..16], 0);
            x86.xmm[11] = vector(&first[..16], 0);
        }
        execute_lifted_x86(insn, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(&x86.xmm[9][..2], &expected[..2]);
            assert!(x86.xmm[9][2..].iter().all(|word| *word == 0));
        }
    }

    // VEX.256 and EVEX.512 repeat independently for every 64-bit block and
    // clear state above their active vector length.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[10] = vector(&second[..32], 0);
        x86.xmm[11] = vector(&first[..32], 0);
    }
    execute_lifted_x86(&[0xC4, 0x41, 0x25, 0xF6, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[9][..4], &expected[..4]);
        assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.xmm[18] = vector(&second, 0);
        x86.xmm[19] = vector(&first, 0);
    }
    execute_lifted_x86(&[0x62, 0xA1, 0x65, 0x40, 0xF6, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[17][..8], &expected[..8]);
        assert!(x86.xmm[17][8..].iter().all(|word| *word == 0));
    }

    // VEX and EVEX memory operands are unaligned-capable.
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[11] = vector(&first[..16], 0);
        x86.xmm[19] = sentinel;
        x86.xmm[20] = vector(&first, 0);
    }
    execute_lifted_x86(&[0xC5, 0x21, 0xF6, 0x48, 0x01], &mut ctx, &mut memory);
    ctx.write_vreg(rax, 0x101);
    execute_lifted_x86(&[0x62, 0xE1, 0x5D, 0x40, 0xF6, 0x18], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[9][..2], &expected[..2]);
        assert_eq!(&x86.xmm[19][..8], &expected[..8]);
    }

    // Legacy alignment and vector load faults precede all destination
    // mutation, including VEX/EVEX upper-state clearing.
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
    }
    let misaligned = execute_lifted_x86(&[0x66, 0x44, 0x0F, 0xF6, 0x08], &mut ctx, &mut memory);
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
        x86.xmm[11] = vector(&first[..32], 0);
    }
    let fault = execute_lifted_x86(&[0xC4, 0x61, 0x25, 0xF6, 0x08], &mut ctx, &mut memory);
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
