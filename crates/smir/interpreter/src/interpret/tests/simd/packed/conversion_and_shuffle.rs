use super::*;

#[test]
fn lifted_avx_ne_convert_executes_exact_bits_widths_mxcsr_and_faults() {
    fn words(values: &[u16]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }
    fn f32_bits(value: &VecValue, count: usize) -> Vec<u32> {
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
    let flags_before = 0xCD7;
    let mxcsr_before = 0xBFC0;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;
    ctx.write_vreg(rax, 0x100);

    // BF16 conversion is the exact bit operation input << 16, including
    // signaling-NaN payloads; the YMM form zeroes all state above 256 bits.
    memory.write(0x101, &0x3F80u16.to_le_bytes()).unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.mxcsr = mxcsr_before;
    }
    execute_lifted_x86(&[0xC4, 0x62, 0x7E, 0xB1, 0x48, 0x01], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(f32_bits(&x86.xmm[9], 8), vec![0x3F80_0000; 8]);
        assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
        assert_eq!(x86.mxcsr, mxcsr_before);
    }

    // FP16 signaling NaNs are quieted with sign/payload preservation and
    // no SIMD exception or MXCSR status update under the instruction's SAE.
    memory.write(0x101, &0xFC01u16.to_le_bytes()).unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
    }
    execute_lifted_x86(&[0xC4, 0x62, 0x79, 0xB1, 0x48, 0x01], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(f32_bits(&x86.xmm[9], 4), vec![0xFFC0_2000; 4]);
        assert!(x86.xmm[9][2..].iter().all(|word| *word == 0));
        assert_eq!(x86.mxcsr, mxcsr_before);
    }

    let bf16 = [
        0x0000, 0x8000, 0x3F80, 0xBF80, 0x7F80, 0xFF80, 0x7F81, 0xFFFF,
    ];
    memory.write(0x101, &words(&bf16)).unwrap();
    for (insn, expected) in [
        (
            &[0xC4, 0x62, 0x7A, 0xB0, 0x48, 0x01][..],
            [0x0000_0000, 0x3F80_0000, 0x7F80_0000, 0x7F81_0000],
        ),
        (
            &[0xC4, 0x62, 0x7B, 0xB0, 0x48, 0x01][..],
            [0x8000_0000, 0xBF80_0000, 0xFF80_0000, 0xFFFF_0000],
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = sentinel;
        }
        execute_lifted_x86(insn, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(f32_bits(&x86.xmm[9], 4), expected);
            assert!(x86.xmm[9][2..].iter().all(|word| *word == 0));
        }
    }

    // Alternating words cover signed zero, minimum/maximum subnormal,
    // minimum/maximum normal, finite fractions, infinities, and both NaN
    // classes. Even and odd instructions select one word from each dword.
    let fp16 = [
        0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0x7C00, 0xFC00, 0x7C01, 0x7E55, 0xFC01,
        0xFE55, 0x3555, 0xB555, 0x7BFF, 0xFBFF,
    ];
    memory.write(0x101, &words(&fp16)).unwrap();
    for (insn, expected) in [
        (
            &[0xC4, 0x62, 0x7D, 0xB0, 0x48, 0x01][..],
            [
                0x0000_0000,
                0x3380_0000,
                0x3880_0000,
                0x7F80_0000,
                0x7FC0_2000,
                0xFFC0_2000,
                0x3EAA_A000,
                0x477F_E000,
            ],
        ),
        (
            &[0xC4, 0x62, 0x7C, 0xB0, 0x48, 0x01][..],
            [
                0x8000_0000,
                0x387F_C000,
                0x3F80_0000,
                0xFF80_0000,
                0x7FCA_A000,
                0xFFCA_A000,
                0xBEAA_A000,
                0xC77F_E000,
            ],
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = sentinel;
        }
        execute_lifted_x86(insn, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(f32_bits(&x86.xmm[9], 8), expected);
            assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
            assert_eq!(x86.mxcsr, mxcsr_before);
        }
    }

    // Both scalar and full-vector memory faults precede destination writes.
    for (address, insn) in [
        (0x1FF, &[0xC4, 0x62, 0x7A, 0xB1, 0x08][..]),
        (0x1F0, &[0xC4, 0x62, 0x7E, 0xB0, 0x08][..]),
    ] {
        ctx.write_vreg(rax, address);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = sentinel;
        }
        let result = execute_lifted_x86(insn, &mut ctx, &mut memory);
        assert!(matches!(
            result,
            BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
        ));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[9], sentinel);
            assert_eq!(x86.mxcsr, mxcsr_before);
        }
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_vex_packed_immediate_shifts_execute_overshifts_and_128_bit_lanes() {
    fn bytes(value: &VecValue, count: usize) -> Vec<u8> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count)
            .collect()
    }

    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(1);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    let word_source = (0..16)
        .flat_map(|index| if index % 2 == 0 { 0x8001u16 } else { 0x7FFF }.to_le_bytes())
        .collect::<Vec<_>>();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[10] = vec_from_bytes(&word_source);
    }
    execute_lifted_x86(&[0xC4, 0xC1, 0x35, 0x71, 0xE2, 17], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let expected = (0..16)
            .flat_map(|index| if index % 2 == 0 { u16::MAX } else { 0 }.to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(bytes(&x86.xmm[9], 32), expected);
        assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
    }

    // Logical element overshifts produce zero rather than modulo-count
    // results; this covers 16-, 32-, and 64-bit element sizes.
    for insn in [
        &[0xC4, 0xC1, 0x31, 0x71, 0xF2, 17][..],
        &[0xC4, 0xC1, 0x31, 0x72, 0xD2, 33][..],
        &[0xC4, 0xC1, 0x31, 0x73, 0xF2, 65][..],
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = sentinel;
            x86.xmm[10] = vec_from_bytes(&[0xFF; 16]);
        }
        execute_lifted_x86(insn, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert!(x86.xmm[9].iter().all(|word| *word == 0));
        }
    }

    let source = (0u8..32).collect::<Vec<_>>();
    for (insn, expected) in [
        (
            &[0xC4, 0xC1, 0x35, 0x73, 0xDA, 1][..],
            (1u8..16)
                .chain([0])
                .chain(17u8..32)
                .chain([0])
                .collect::<Vec<_>>(),
        ),
        (
            &[0xC4, 0xC1, 0x35, 0x73, 0xFA, 1][..],
            [0].into_iter()
                .chain(0u8..15)
                .chain([0])
                .chain(16u8..31)
                .collect::<Vec<_>>(),
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = sentinel;
            x86.xmm[10] = vec_from_bytes(&source);
        }
        execute_lifted_x86(insn, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(bytes(&x86.xmm[9], 32), expected);
            assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
        }
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_packed_immediate_shuffles_execute_lanes_aliases_memory_and_faults() {
    fn vector_u16(values: &[u16], fill: u64) -> VecValue {
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let mut result = [fill; 16];
        for (index, chunk) in bytes.chunks(8).enumerate() {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            result[index] = u64::from_le_bytes(word);
        }
        result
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
    fn dwords(value: &VecValue, count: usize) -> Vec<u32> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count * 4)
            .collect::<Vec<_>>()
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }
    fn mmx_words(value: u64) -> [u16; 4] {
        std::array::from_fn(|lane| ((value >> (lane * 16)) & 0xFFFF) as u16)
    }

    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Prefix-free PSHUFW uses four 16-bit lanes, snapshots an aliased
    // register source, and enters MMX state without changing TOP.
    let mmx_source = vector_u16(&[0, 1, 2, 3], 0)[0];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[1] = mmx_source;
        x86.x87.tag_word = 0xFFFF;
        x86.x87.status_word = 5 << 11;
    }
    execute_lifted_x86(&[0x0F, 0x70, 0xC9, 0x1B], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(mmx_words(x86.mm[1]), [3, 2, 1, 0]);
        assert_eq!(x86.x87.tag_word, 0);
        assert_eq!(x86.x87.status_word & 0x3800, 5 << 11);
    }

    // The m64 source may be unaligned. A fault leaves both the destination
    // and MMX/x87 state untouched because the load precedes writeback.
    let mmx_memory_source = vector_u16(&[10, 11, 12, 13], 0)[0];
    memory
        .write(0x81, &mmx_memory_source.to_le_bytes())
        .unwrap();
    ctx.write_vreg(rax, 0x80);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = u64::MAX;
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0x70, 0x40, 0x01, 0x1B], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(mmx_words(x86.mm[0]), [13, 12, 11, 10]);
        assert_eq!(x86.x87.tag_word, 0);
    }

    ctx.write_vreg(rax, 0x1FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0xDEAD_BEEF_CAFE_BABE;
        x86.x87.tag_word = 0xFFFF;
    }
    let mmx_fault = execute_lifted_x86(&[0x0F, 0x70, 0x00, 0x1B], &mut ctx, &mut memory);
    assert!(matches!(
        mmx_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
    }

    for (insn, expected) in [
        (
            &[0xF3, 0x45, 0x0F, 0x70, 0xCA, 0x1B][..],
            [0, 1, 2, 3, 7, 6, 5, 4],
        ),
        (
            &[0xF2, 0x45, 0x0F, 0x70, 0xCA, 0x1B][..],
            [3, 2, 1, 0, 4, 5, 6, 7],
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = sentinel;
            x86.xmm[10] = vector_u16(&(0..8).collect::<Vec<_>>(), 0);
        }
        execute_lifted_x86(insn, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(words(&x86.xmm[9], 8), expected);
            assert!(x86.xmm[9][2..].iter().all(|word| *word == sentinel[0]));
        }
    }

    let dword_source = (0u32..8)
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[10] = vec_from_bytes(&dword_source);
    }
    execute_lifted_x86(&[0xC4, 0x41, 0x7D, 0x70, 0xCA, 0x1B], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(dwords(&x86.xmm[9], 8), [3, 2, 1, 0, 7, 6, 5, 4]);
        assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
    }

    // Destination/source aliasing snapshots the complete source before
    // writeback, and each 128-bit lane uses the same immediate selectors.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vec_from_bytes(&dword_source);
    }
    execute_lifted_x86(&[0xC4, 0x41, 0x7D, 0x70, 0xC9, 0x1B], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(dwords(&x86.xmm[9], 8), [3, 2, 1, 0, 7, 6, 5, 4]);
    }

    memory.write(0x101, &dword_source[..16]).unwrap();
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
    }
    execute_lifted_x86(&[0xC5, 0x79, 0x70, 0x48, 0x01, 0x1B], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(dwords(&x86.xmm[9], 4), [3, 2, 1, 0]);
        assert!(x86.xmm[9][2..].iter().all(|word| *word == 0));
    }

    // EVEX masking is applied after lane-local shuffling. E4NF memory
    // semantics perform complete loads even when every mask bit is zero.
    let evex_source = (0u32..16)
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.xmm[18] = vec_from_bytes(&evex_source);
        x86.k[3] = 0x5555;
    }
    execute_lifted_x86(
        &[0x62, 0xA1, 0x7D, 0x4B, 0x70, 0xCA, 0x1B],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let actual = dwords(&x86.xmm[17], 16);
        for lane in 0..16 {
            let expected = if lane % 2 == 0 {
                (lane / 4 * 4 + (3 - lane % 4)) as u32
            } else {
                0xCCCC_CCCC
            };
            assert_eq!(actual[lane], expected, "masked dword lane {lane}");
        }
    }

    memory.write(0x104, &0x1234_5678u32.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.k[3] = u64::MAX;
    }
    execute_lifted_x86(
        &[0x62, 0xE1, 0x7D, 0x5B, 0x70, 0x48, 0x01, 0x1B],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(dwords(&x86.xmm[17], 16), vec![0x1234_5678; 16]);
    }

    ctx.write_vreg(rax, 0x1F0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.k[3] = 0;
    }
    let evex_fault = execute_lifted_x86(
        &[0x62, 0xE1, 0x7D, 0x4B, 0x70, 0x08, 0x1B],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        evex_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[17], sentinel);
    }

    ctx.write_vreg(rax, 0x1F8);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
    }
    let fault = execute_lifted_x86(&[0xC5, 0x79, 0x70, 0x08, 0x1B], &mut ctx, &mut memory);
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
fn lifted_two_source_shuffles_execute_selectors_masks_broadcast_and_faults() {
    fn vector_u32(values: &[u32], fill: u64) -> VecValue {
        let mut result = [fill; 16];
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        for (index, chunk) in bytes.chunks(8).enumerate() {
            result[index] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        result
    }
    fn dwords(value: &VecValue, count: usize) -> Vec<u32> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count * 4)
            .collect::<Vec<_>>()
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }
    fn qwords(value: &VecValue, count: usize) -> Vec<u64> {
        value[..count].to_vec()
    }

    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vector_u32(&[0, 1, 2, 3], sentinel[0]);
        x86.xmm[10] = vector_u32(&[10, 11, 12, 13], 0);
    }
    execute_lifted_x86(&[0x45, 0x0F, 0xC6, 0xCA, 0xE4], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(dwords(&x86.xmm[9], 4), [0, 1, 12, 13]);
        assert!(x86.xmm[9][2..].iter().all(|word| *word == sentinel[0]));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[10] = vector_u32(&(10..18).collect::<Vec<_>>(), 0);
        x86.xmm[11] = vector_u32(&(20..28).collect::<Vec<_>>(), 0);
    }
    execute_lifted_x86(&[0xC4, 0x41, 0x2C, 0xC6, 0xCB, 0xE4], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(dwords(&x86.xmm[9], 8), [10, 11, 22, 23, 14, 15, 26, 27]);
        assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[10][..4].copy_from_slice(&[10, 11, 12, 13]);
        x86.xmm[11][..4].copy_from_slice(&[20, 21, 22, 23]);
    }
    execute_lifted_x86(&[0xC4, 0x41, 0x2D, 0xC6, 0xCB, 0x0A], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(qwords(&x86.xmm[9], 4), [10, 21, 12, 23]);
    }

    memory.write(0x104, &0x1234_5678u32.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.xmm[18] = vector_u32(&(100..116).collect::<Vec<_>>(), 0);
        x86.k[3] = u64::MAX;
    }
    execute_lifted_x86(
        &[0x62, 0xE1, 0x6C, 0x53, 0xC6, 0x48, 0x01, 0xE4],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            dwords(&x86.xmm[17], 16),
            [
                100,
                101,
                0x1234_5678,
                0x1234_5678,
                104,
                105,
                0x1234_5678,
                0x1234_5678,
                108,
                109,
                0x1234_5678,
                0x1234_5678,
                112,
                113,
                0x1234_5678,
                0x1234_5678
            ]
        );
    }

    ctx.write_vreg(rax, 0x1F0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.k[3] = 0;
    }
    let fault = execute_lifted_x86(
        &[0x62, 0xE1, 0x6C, 0x43, 0xC6, 0x08, 0xE4],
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
fn lifted_fp_unpack_family_executes_lane_blocks_masks_broadcast_and_e4nf_faults() {
    fn vector(values: &[u32], fill: u64) -> VecValue {
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let mut out = [fill; 16];
        for (index, chunk) in bytes.chunks_exact(8).enumerate() {
            out[index] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        out
    }
    fn lanes(value: &VecValue, count: usize) -> Vec<u32> {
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
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = vector(&[0, 1, 2, 3], sentinel[0]);
        x86.xmm[2] = vector(&[10, 11, 12, 13], 0);
    }
    execute_lifted_x86(&[0x0F, 0x14, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes(&x86.xmm[1], 4), [0, 10, 1, 11]);
        assert!(x86.xmm[1][2..].iter().all(|word| *word == sentinel[0]));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[2] = vector(&(0..8).collect::<Vec<_>>(), 0);
        x86.xmm[3] = vector(&(10..18).collect::<Vec<_>>(), 0);
    }
    execute_lifted_x86(&[0xC5, 0xEC, 0x14, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes(&x86.xmm[1], 8), [0, 10, 1, 11, 4, 14, 5, 15]);
        assert!(x86.xmm[1][4..].iter().all(|word| *word == 0));
    }

    memory.write(0x100, &99u32.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.xmm[18] = vector(&(0..16).collect::<Vec<_>>(), 0);
        x86.k[3] = 0x7777;
    }
    execute_lifted_x86(
        &[0x62, 0xE1, 0x6C, 0x53, 0x14, 0x48, 0x00],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let actual = lanes(&x86.xmm[17], 16);
        for lane in 0..16 {
            assert_eq!(
                actual[lane],
                if lane % 4 == 0 {
                    (lane / 4 * 4 + lane % 4 / 2) as u32
                } else if lane % 4 == 1 {
                    99
                } else if lane % 4 == 2 {
                    (lane / 4 * 4 + lane % 4 / 2) as u32
                } else {
                    0xCCCC_CCCC
                }
            );
        }
    }

    // E4NF performs the complete memory access even with an all-zero mask.
    ctx.write_vreg(rax, 0x1F8);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[3] = 0;
        x86.xmm[17] = sentinel;
    }
    let fault = execute_lifted_x86(&[0x62, 0xE1, 0x6C, 0x43, 0x14, 0x08], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[17], sentinel);
    }

    // Integer VPUNPCK* shares E4NF/E4NF.nb: its all-zero mask likewise
    // cannot suppress the complete vector memory access.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[3] = 0;
        x86.xmm[1] = sentinel;
    }
    let integer_fault =
        execute_lifted_x86(&[0x62, 0xF1, 0x6D, 0x4B, 0x60, 0x08], &mut ctx, &mut memory);
    assert!(matches!(
        integer_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
    }

    ctx.write_vreg(rax, 0x101);
    let aligned = execute_lifted_x86(&[0x0F, 0x15, 0x08], &mut ctx, &mut memory);
    assert!(matches!(
        aligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
}
