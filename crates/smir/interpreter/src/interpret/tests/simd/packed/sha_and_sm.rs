use super::*;

#[test]
fn lifted_sha512_executes_schedule_rounds_aliases_and_preserves_flags() {
    fn vector(values: &[u64], fill: u64) -> VecValue {
        let mut result = [fill; 16];
        result[..values.len()].copy_from_slice(values);
        result
    }
    fn msg1_reference(old: [u64; 4], source0: u64) -> [u64; 4] {
        let sigma = |x: u64| x.rotate_right(1) ^ x.rotate_right(8) ^ (x >> 7);
        [
            old[0].wrapping_add(sigma(old[1])),
            old[1].wrapping_add(sigma(old[2])),
            old[2].wrapping_add(sigma(old[3])),
            old[3].wrapping_add(sigma(source0)),
        ]
    }
    fn msg2_reference(old: [u64; 4], source: [u64; 4]) -> [u64; 4] {
        let sigma = |x: u64| x.rotate_right(19) ^ x.rotate_right(61) ^ (x >> 6);
        let w16 = old[0].wrapping_add(sigma(source[2]));
        let w17 = old[1].wrapping_add(sigma(source[3]));
        let w18 = old[2].wrapping_add(sigma(w16));
        let w19 = old[3].wrapping_add(sigma(w17));
        [w16, w17, w18, w19]
    }
    fn rounds_reference(cdgh: [u64; 4], abef: [u64; 4], wk: [u64; 2]) -> [u64; 4] {
        let (mut a, mut b, mut c, mut d) = (abef[3], abef[2], cdgh[3], cdgh[2]);
        let (mut e, mut f, mut g, mut h) = (abef[1], abef[0], cdgh[1], cdgh[0]);
        for round_constant in wk {
            let choose = (e & f) ^ (g & !e);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let big1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let big0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let t1 = h
                .wrapping_add(big1)
                .wrapping_add(choose)
                .wrapping_add(round_constant);
            let next_a = t1.wrapping_add(big0).wrapping_add(majority);
            let next_e = d.wrapping_add(t1);
            (h, g, f, e, d, c, b, a) = (g, f, e, next_e, c, b, a, next_a);
        }
        [f, e, b, a]
    }

    let old = [
        0x0123_4567_89AB_CDEF,
        0xFEDC_BA98_7654_3210,
        0x0F1E_2D3C_4B5A_6978,
        0x8877_6655_4433_2211,
    ];
    let source = [
        0x1122_3344_5566_7788,
        0x99AA_BBCC_DDEE_FF00,
        0x1357_9BDF_2468_ACE0,
        0xF0E1_D2C3_B4A5_9687,
    ];
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vector(&old, 0xA5A5_A5A5_A5A5_A5A5);
        x86.xmm[10] = vector(&source, 0);
    }
    execute_lifted_x86(&[0xC4, 0x42, 0x7F, 0xCC, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            &x86.xmm[9][..4],
            &[
                0x6F90_7DEB_1D5C_B34D,
                0x7E7A_EF81_D7C5_0C17,
                0xE3C1_57BC_A930_2DE6,
                0x0919_E64D_2A7F_B36D,
            ]
        );
        assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vector(&old, u64::MAX);
        x86.xmm[10] = vector(&source, 0);
    }
    execute_lifted_x86(&[0xC4, 0x42, 0x7F, 0xCD, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            &x86.xmm[9][..4],
            &[
                0x9090_C864_365A_EF2D,
                0x34FA_A9E3_07FA_8701,
                0xEA3F_DF4E_865C_FD93,
                0x805D_E976_2B2A_D4FB,
            ]
        );
        assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
    }

    // FIPS 180-4 SHA-512 initial state and the first two W+K values for
    // the padded "abc" message. The constants below are independently
    // calculated compression-round outputs [F2,E2,B2,A2].
    let cdgh = [
        0x5BE0_CD19_137E_2179,
        0x1F83_D9AB_FB41_BD6B,
        0xA54F_F53A_5F1D_36F1,
        0x3C6E_F372_FE94_F82B,
    ];
    let abef = [
        0x9B05_688C_2B3E_6C1F,
        0x510E_527F_ADE6_82D1,
        0xBB67_AE85_84CA_A73B,
        0x6A09_E667_F3BC_C908,
    ];
    let wk = [0xA3EC_9318_D728_AE22, 0x7137_4491_23EF_65CD];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vector(&cdgh, 0xDEAD_BEEF_DEAD_BEEF);
        x86.xmm[10] = vector(&wk, 0);
        x86.xmm[11] = vector(&abef, 0);
    }
    execute_lifted_x86(&[0xC4, 0x42, 0x27, 0xCB, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            &x86.xmm[9][..4],
            &[
                0x58CB_0234_7AB5_1F91,
                0xC3D4_EBFD_4865_0FFA,
                0xF6AF_CEB8_BCFC_DDF5,
                0x1320_F8C9_FB87_2CC0,
            ]
        );
        assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
    }

    // Destructive sources and explicit sources may all alias destination.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vector(&old, u64::MAX);
    }
    execute_lifted_x86(&[0xC4, 0x42, 0x7F, 0xCC, 0xC9], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[9][..4], &msg1_reference(old, old[0]));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vector(&old, u64::MAX);
    }
    execute_lifted_x86(&[0xC4, 0x42, 0x7F, 0xCD, 0xC9], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[9][..4], &msg2_reference(old, old));
    }

    let alias_input = [sentinel[0]; 4];
    let alias_expected = rounds_reference(alias_input, alias_input, [sentinel[0]; 2]);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
    }
    execute_lifted_x86(&[0xC4, 0x42, 0x37, 0xCB, 0xC9], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[9][..4], &alias_expected);
        assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_sm3_executes_schedule_rounds_aliases_memory_and_faults() {
    fn vector(values: &[u32], fill: u64) -> VecValue {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend(value.to_le_bytes());
        }
        let mut result = [fill; 16];
        for (word, chunk) in bytes.chunks_exact(8).enumerate() {
            result[word] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        result
    }
    fn lanes(value: &VecValue) -> Vec<u32> {
        value[..2]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>()
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }
    fn msg1(old: [u32; 4], first: [u32; 4], second: [u32; 4]) -> [u32; 4] {
        let p1 = |x: u32| x ^ x.rotate_left(15) ^ x.rotate_left(23);
        std::array::from_fn(|index| {
            p1(old[index]
                ^ second[index]
                ^ if index < 3 {
                    first[index].rotate_left(15)
                } else {
                    0
                })
        })
    }
    fn msg2(old: [u32; 4], first: [u32; 4], second: [u32; 4]) -> [u32; 4] {
        let mut result =
            std::array::from_fn(|index| first[index].rotate_left(7) ^ second[index] ^ old[index]);
        result[3] ^=
            result[0].rotate_left(6) ^ result[0].rotate_left(15) ^ result[0].rotate_left(30);
        result
    }

    let old = [0x0123_4567, 0x89AB_CDEF, 0xFEDC_BA98, 0x7654_3210];
    let first = [0x0F1E_2D3C, 0x4B5A_6978, 0x8877_6655, 0x4433_2211];
    let second = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    for (insn, expected) in [
        (
            &[0xC4, 0x42, 0x20, 0xDA, 0xCA][..],
            [0x684A_3D5B, 0xC2E0_D33D, 0x0101_0123, 0x4567_45AB],
        ),
        (
            &[0xC4, 0x42, 0x21, 0xDA, 0xCA][..],
            [0x9F17_E824, 0x71F9_0642, 0x5CC5_2B90, 0xA406_7917],
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = vector(&old, u64::MAX);
            x86.xmm[10] = vector(&second, 0);
            x86.xmm[11] = vector(&first, 0);
        }
        execute_lifted_x86(insn, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(lanes(&x86.xmm[9]), expected);
            assert!(x86.xmm[9][2..].iter().all(|word| *word == 0));
        }
    }

    // SM3 initial state, W0/W1/W4/W5 for padded "abc", and independently
    // calculated state [F2,E2,B2,A2] after rounds 0 and 1.
    let cdgh = [0xB0FB_0E4E, 0xE38D_EE4D, 0xDA8A_0600, 0x1724_42D7];
    let abef = [0x1631_38AA, 0xA96F_30BC, 0x4914_B2B9, 0x7380_166F];
    let words = [0x6162_6380, 0, 0, 0];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vector(&cdgh, u64::MAX);
        x86.xmm[10] = vector(&words, 0);
        x86.xmm[11] = vector(&abef, 0);
    }
    execute_lifted_x86(&[0xC4, 0x43, 0x21, 0xDE, 0xCA, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            lanes(&x86.xmm[9]),
            [0x81F4_A5F8, 0x054E_9506, 0x37CF_E1D7, 0xE0FC_D39D]
        );
        assert!(x86.xmm[9][2..].iter().all(|word| *word == 0));
    }

    // Full aliasing snapshots all three logical inputs before writeback.
    for (insn, expected) in [
        (&[0xC4, 0x42, 0x30, 0xDA, 0xC9][..], msg1(old, old, old)),
        (&[0xC4, 0x42, 0x31, 0xDA, 0xC9][..], msg2(old, old, old)),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = vector(&old, u64::MAX);
        }
        execute_lifted_x86(insn, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(lanes(&x86.xmm[9]), expected);
        }
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vector(&old, u64::MAX);
    }
    execute_lifted_x86(&[0xC4, 0x43, 0x31, 0xDE, 0xC9, 0x3F], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            lanes(&x86.xmm[9]),
            [0xF4B4_23DA, 0xF7AE_3424, 0xAC48_C0E4, 0xF3C9_4CFA]
        );
    }

    // Unaligned memory succeeds; a short read faults before destination or
    // flags can change. imm=1 is equivalent to imm=0 after masking.
    let bytes = second
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    memory.write(0x101, &bytes).unwrap();
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vector(&cdgh, u64::MAX);
        x86.xmm[11] = vector(&abef, 0);
    }
    execute_lifted_x86(
        &[0xC4, 0x63, 0x21, 0xDE, 0x48, 0x01, 0x01],
        &mut ctx,
        &mut memory,
    );

    ctx.write_vreg(rax, 0x1F8);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
    }
    let fault = execute_lifted_x86(&[0xC4, 0x63, 0x21, 0xDE, 0x08, 0x00], &mut ctx, &mut memory);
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
fn lifted_sm4_executes_standard_vectors_widths_aliases_memory_and_faults() {
    fn vector(values: &[u32], fill: u64) -> VecValue {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend(value.to_le_bytes());
        }
        let mut result = [fill; 16];
        for (word, chunk) in bytes.chunks_exact(8).enumerate() {
            result[word] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        result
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

    let expanded_key = [0xA292_FFA1, 0xDF01_FEBF, 0x99A1_2B0F, 0xC424_10CC];
    let constants = [0x0007_0E15, 0x1C23_2A31, 0x383F_464D, 0x545B_6269];
    let round_keys = [0xF121_86F9, 0x4166_2B61, 0x5A6A_B19A, 0x7BA9_2077];
    let plaintext = [0x0123_4567, 0x89AB_CDEF, 0xFEDC_BA98, 0x7654_3210];
    let after_four = [0x27FA_D345, 0xA18B_4CB2, 0x11C1_E22A, 0xCC13_E2EE];
    let alternate = [0xDEAD_BEEF, 0x0123_9876, 0xA5A5_5A5A, 0x0F1E_2D3C];
    let alternate_keys = [0x1020_3040, 0x5060_7080, 0x90A0_B0C0, 0xD0E0_F000];
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    for (insn, first, second, expected) in [
        (
            &[0xC4, 0x42, 0x22, 0xDA, 0xCA][..],
            expanded_key,
            constants,
            round_keys,
        ),
        (
            &[0xC4, 0x42, 0x23, 0xDA, 0xCA][..],
            plaintext,
            round_keys,
            after_four,
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = sentinel;
            x86.xmm[10] = vector(&second, 0);
            x86.xmm[11] = vector(&first, 0);
        }
        execute_lifted_x86(insn, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(lanes(&x86.xmm[9], 4), expected);
            assert!(x86.xmm[9][2..].iter().all(|word| *word == 0));
        }
    }

    // Compute an alternate lane independently with VEX.128, then verify the
    // same lane is unchanged when paired with the standard vector in VEX.256.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[10] = vector(&alternate_keys, 0);
        x86.xmm[11] = vector(&alternate, 0);
    }
    execute_lifted_x86(&[0xC4, 0x42, 0x23, 0xDA, 0xCA], &mut ctx, &mut memory);
    let alternate_expected = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => lanes(&x86.xmm[9], 4),
        _ => unreachable!(),
    };
    let combined_first = plaintext.into_iter().chain(alternate).collect::<Vec<_>>();
    let combined_keys = round_keys
        .into_iter()
        .chain(alternate_keys)
        .collect::<Vec<_>>();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[10] = vector(&combined_keys, 0);
        x86.xmm[11] = vector(&combined_first, 0);
    }
    execute_lifted_x86(&[0xC4, 0x42, 0x27, 0xDA, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&lanes(&x86.xmm[9], 8)[..4], &after_four);
        assert_eq!(&lanes(&x86.xmm[9], 8)[4..], alternate_expected);
        assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
    }

    // Every logical input may alias the destination.
    for insn in [
        &[0xC4, 0x42, 0x32, 0xDA, 0xC9][..],
        &[0xC4, 0x42, 0x37, 0xDA, 0xC9][..],
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = vector(&combined_first, u64::MAX);
        }
        execute_lifted_x86(insn, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_ne!(x86.xmm[9], vector(&combined_first, u64::MAX));
            assert!(x86.xmm[9][4..].iter().all(|word| *word == 0));
        }
    }

    // VEX.256 memory is unaligned-capable; a short read is atomic.
    let source_bytes = combined_keys
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    memory.write(0x101, &source_bytes).unwrap();
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[11] = vector(&combined_first, 0);
    }
    execute_lifted_x86(&[0xC4, 0x62, 0x27, 0xDA, 0x48, 0x01], &mut ctx, &mut memory);

    ctx.write_vreg(rax, 0x1F0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
    }
    let fault = execute_lifted_x86(&[0xC4, 0x62, 0x27, 0xDA, 0x08], &mut ctx, &mut memory);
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
