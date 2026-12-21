use super::*;

#[test]
fn lifted_pabs_family_executes_minima_masks_broadcasts_and_faults() {
    fn seeded(bytes: &[u8], fill: u64) -> VecValue {
        let mut value = [fill; 16];
        for (index, chunk) in bytes.chunks_exact(8).enumerate() {
            value[index] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        value
    }

    fn bytes(value: &VecValue, len: usize) -> Vec<u8> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(len)
            .collect()
    }

    fn reference(input: &[u8], elem_bytes: usize) -> Vec<u8> {
        input
            .chunks_exact(elem_bytes)
            .flat_map(|lane| match elem_bytes {
                1 => vec![(lane[0] as i8).wrapping_abs() as u8],
                2 => i16::from_le_bytes(lane.try_into().unwrap())
                    .wrapping_abs()
                    .to_le_bytes()
                    .to_vec(),
                4 => i32::from_le_bytes(lane.try_into().unwrap())
                    .wrapping_abs()
                    .to_le_bytes()
                    .to_vec(),
                8 => i64::from_le_bytes(lane.try_into().unwrap())
                    .wrapping_abs()
                    .to_le_bytes()
                    .to_vec(),
                _ => unreachable!(),
            })
            .collect()
    }

    let mut byte_input = (0..64)
        .map(|lane| (lane * 37 + 0x41) as u8)
        .collect::<Vec<_>>();
    byte_input[0] = i8::MIN as u8;
    byte_input[1] = (-1i8) as u8;
    byte_input[2] = 0;
    byte_input[3] = i8::MAX as u8;
    let word_input = [
        i16::MIN,
        -1,
        0,
        i16::MAX,
        -0x1234,
        0x2345,
        -17,
        29,
        i16::MIN,
        -1,
        0,
        i16::MAX,
        -0x3456,
        0x4567,
        -31,
        43,
        i16::MIN,
        -1,
        0,
        i16::MAX,
        -0x1234,
        0x2345,
        -17,
        29,
        i16::MIN,
        -1,
        0,
        i16::MAX,
        -0x3456,
        0x4567,
        -31,
        43,
    ]
    .iter()
    .flat_map(|value| value.to_le_bytes())
    .collect::<Vec<_>>();
    let dword_input = [
        i32::MIN,
        -1,
        0,
        i32::MAX,
        -0x1234_567,
        0x2345_678,
        -17,
        29,
        i32::MIN,
        -1,
        0,
        i32::MAX,
        -0x3456_789,
        0x4567_89A,
        -31,
        43,
    ]
    .iter()
    .flat_map(|value| value.to_le_bytes())
    .collect::<Vec<_>>();
    let qword_input = [
        i64::MIN,
        -1,
        0,
        i64::MAX,
        -0x1234_5678_9ABC,
        0x2345_6789_ABCD,
        -17,
        29,
    ]
    .iter()
    .flat_map(|value| value.to_le_bytes())
    .collect::<Vec<_>>();
    let cases = [
        (0x1C, 1usize, byte_input.as_slice()),
        (0x1D, 2, word_input.as_slice()),
        (0x1E, 4, dword_input.as_slice()),
        (0x1F, 8, qword_input.as_slice()),
    ];

    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Prefix-free SSSE3 PABS operates on an MMX destination and an mm/m64
    // source.  Exercise every element width, the wrapping minimum value,
    // the x87/MMX state transition, and a destructive register alias.
    for &(opcode, elem_bytes, input) in &cases {
        if opcode == 0x1F {
            continue;
        }
        let input = &input[..8];
        let source = u64::from_le_bytes(input.try_into().unwrap());
        let expected = u64::from_le_bytes(reference(input, elem_bytes).try_into().unwrap());
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.mm[0] = source;
            x86.x87.tag_word = 0xFFFF;
            x86.x87.status_word = 5 << 11;
        }
        execute_lifted_x86(&[0x0F, 0x38, opcode, 0xC0], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.mm[0], expected, "MMX opcode={opcode:02X}");
            assert_eq!(x86.x87.tag_word, 0);
            assert_eq!(x86.x87.status_word & 0x3800, 5 << 11);
        }
    }

    // The m64 form has no mandatory 16-byte #GP alignment.  Its complete
    // source load faults before either the destination or MMX state changes.
    let mmx_word_expected = u64::from_le_bytes(reference(&word_input[..8], 2).try_into().unwrap());
    memory.write(0x81, &word_input[..8]).unwrap();
    ctx.write_vreg(rax, 0x80);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0xDEAD_BEEF_CAFE_BABE;
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0x38, 0x1D, 0x40, 0x01], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], mmx_word_expected);
        assert_eq!(x86.x87.tag_word, 0);
    }

    ctx.write_vreg(rax, 0x3FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0xDEAD_BEEF_CAFE_BABE;
        x86.x87.tag_word = 0xFFFF;
    }
    let mmx_fault = execute_lifted_x86(&[0x0F, 0x38, 0x1D, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        mmx_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
    }

    for (opcode, elem_bytes, input) in cases {
        let expected = reference(input, elem_bytes);
        assert_eq!(&expected[..elem_bytes], &input[..elem_bytes]);

        if opcode != 0x1F {
            if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                x86.xmm[0] = [upper; 16];
                x86.xmm[1] = seeded(&input[..16], 0);
            }
            execute_lifted_x86(&[0x66, 0x0F, 0x38, opcode, 0xC1], &mut ctx, &mut memory);
            if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
                assert_eq!(bytes(&x86.xmm[0], 16), expected[..16]);
                assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
            }

            let vex_p2 = 0x7D;
            if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                x86.xmm[0] = sentinel;
                x86.xmm[2] = seeded(&input[..32], 0);
            }
            execute_lifted_x86(&[0xC4, 0xE2, vex_p2, opcode, 0xC2], &mut ctx, &mut memory);
            if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
                assert_eq!(bytes(&x86.xmm[0], 32), expected[..32]);
                assert!(x86.xmm[0][4..].iter().all(|word| *word == 0));
            }
        }

        let evex_w = if opcode == 0x1F { 0xFD } else { 0x7D };
        let lanes = 64 / elem_bytes;
        let mask = 0xA55A_89AB_F00F_1357u64;
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = [0x6B6B_6B6B_6B6B_6B6B; 16];
            x86.xmm[2] = seeded(input, 0);
        }
        ctx.write_vreg(k1, mask);
        execute_lifted_x86(
            &[0x62, 0xF2, evex_w, 0x49, opcode, 0xC2],
            &mut ctx,
            &mut memory,
        );
        let mut masked = vec![0; 64];
        for lane in 0..lanes {
            let at = lane * elem_bytes;
            if mask >> lane & 1 != 0 {
                masked[at..at + elem_bytes].copy_from_slice(&expected[at..at + elem_bytes]);
            } else {
                masked[at..at + elem_bytes].fill(0x6B);
            }
        }
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(bytes(&x86.xmm[0], 64), masked);
            assert!(x86.xmm[0][8..].iter().all(|word| *word == 0));
        }
    }

    // Dword broadcast repeats one wrapping absolute value across all lanes.
    memory.write(0x100, &i32::MIN.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x100);
    execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x58, 0x1E, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 64),
            i32::MIN
                .to_le_bytes()
                .into_iter()
                .cycle()
                .take(64)
                .collect::<Vec<_>>()
        );
    }

    // A zero mask suppresses a broadcast memory fault; any active lane
    // requires the single scalar read and exposes it.
    ctx.write_vreg(rax, 0x1000);
    ctx.write_vreg(k1, 0);
    let suppressed =
        execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x59, 0x1E, 0x00], &mut ctx, &mut memory);
    assert!(!matches!(
        suppressed,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    ctx.write_vreg(k1, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let exposed = execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x59, 0x1E, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        exposed,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    // Normal masked memory accesses are per element.
    memory.write(0x3FF, &[i8::MIN as u8]).unwrap();
    ctx.write_vreg(rax, 0x3FF);
    ctx.write_vreg(k1, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let lane0 = execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x09, 0x1C, 0x00], &mut ctx, &mut memory);
    assert!(!matches!(
        lane0,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[0], 1), vec![i8::MIN as u8]);
        assert!(x86.xmm[0][2..].iter().all(|word| *word == 0));
    }
    ctx.write_vreg(k1, 1 << 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let lane1 = execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x09, 0x1C, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        lane1,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    memory.write(0x101, &word_input).unwrap();
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let misaligned = execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x1D, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x7D, 0x1D, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[0], 32), reference(&word_input[..32], 2));
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_palignr_executes_immediates_grouping_masks_aliases_and_faults() {
    fn seeded(bytes: &[u8], fill: u64) -> VecValue {
        let mut value = [fill; 16];
        for (index, chunk) in bytes.chunks_exact(8).enumerate() {
            value[index] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        value
    }

    fn bytes(value: &VecValue, len: usize) -> Vec<u8> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(len)
            .collect()
    }

    fn reference(high: &[u8], low: &[u8], imm: u8) -> Vec<u8> {
        let mut result = vec![0; high.len()];
        let block_bytes = usize::min(16, high.len());
        for block in 0..high.len() / block_bytes {
            let base = block * block_bytes;
            for lane in 0..block_bytes {
                let index = usize::from(imm) + lane;
                result[base + lane] = if index < block_bytes {
                    low[base + index]
                } else if index < block_bytes * 2 {
                    high[base + index - block_bytes]
                } else {
                    0
                };
            }
        }
        result
    }

    let high = (0..64).map(|lane| (lane + 1) as u8).collect::<Vec<_>>();
    let low = (0..64).map(|lane| (0x80 + lane) as u8).collect::<Vec<_>>();
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    for imm in [0u8, 1, 7, 8, 9, 15, 16, 255] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.mm[0] = u64::from_le_bytes(high[..8].try_into().unwrap());
            x86.mm[1] = u64::from_le_bytes(low[..8].try_into().unwrap());
            x86.x87.tag_word = 0xFFFF;
        }
        execute_lifted_x86(&[0x0F, 0x3A, 0x0F, 0xC1, imm], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                x86.mm[0],
                u64::from_le_bytes(reference(&high[..8], &low[..8], imm).try_into().unwrap()),
                "MMX imm={imm}"
            );
            assert_eq!(x86.x87.tag_word, 0);
        }
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = u64::from_le_bytes(high[..8].try_into().unwrap());
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0x3A, 0x0F, 0xC0, 5], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.mm[0],
            u64::from_le_bytes(reference(&high[..8], &high[..8], 5).try_into().unwrap())
        );
    }

    memory.write(0x181, &low[..8]).unwrap();
    ctx.write_vreg(rax, 0x180);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = u64::from_le_bytes(high[..8].try_into().unwrap());
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0x3A, 0x0F, 0x40, 0x01, 5], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.mm[0],
            u64::from_le_bytes(reference(&high[..8], &low[..8], 5).try_into().unwrap())
        );
        assert_eq!(x86.x87.tag_word, 0);
    }

    ctx.write_vreg(rax, 0x3FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0xDEAD_BEEF_CAFE_BABE;
        x86.x87.tag_word = 0xFFFF;
    }
    let mmx_fault = execute_lifted_x86(&[0x0F, 0x3A, 0x0F, 0x00, 5], &mut ctx, &mut memory);
    assert!(matches!(
        mmx_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
    }

    for imm in [0u8, 1, 15, 16, 17, 31, 32, 255] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = seeded(&high[..16], upper);
            x86.xmm[1] = seeded(&low[..16], 0);
        }
        execute_lifted_x86(&[0x66, 0x0F, 0x3A, 0x0F, 0xC1, imm], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                bytes(&x86.xmm[0], 16),
                reference(&high[..16], &low[..16], imm),
                "legacy imm={imm}"
            );
            assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
        }

        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = sentinel;
            x86.xmm[1] = seeded(&high[..32], 0);
            x86.xmm[2] = seeded(&low[..32], 0);
        }
        execute_lifted_x86(&[0xC4, 0xE3, 0x75, 0x0F, 0xC2, imm], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                bytes(&x86.xmm[0], 32),
                reference(&high[..32], &low[..32], imm),
                "VEX imm={imm}"
            );
            assert!(x86.xmm[0][4..].iter().all(|word| *word == 0));
        }
    }

    // Legacy destructive alias and both VEX destination alias directions.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = seeded(&high[..16], upper);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0x3A, 0x0F, 0xC0, 0x05], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 16),
            reference(&high[..16], &high[..16], 5)
        );
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = seeded(&high[..32], 0);
        x86.xmm[2] = seeded(&low[..32], 0);
    }
    execute_lifted_x86(&[0xC4, 0xE3, 0x7D, 0x0F, 0xC2, 0x05], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 32),
            reference(&high[..32], &low[..32], 5)
        );
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = seeded(&low[..32], 0);
        x86.xmm[1] = seeded(&high[..32], 0);
    }
    execute_lifted_x86(&[0xC4, 0xE3, 0x75, 0x0F, 0xC0, 0x05], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 32),
            reference(&high[..32], &low[..32], 5)
        );
    }

    let raw = reference(&high, &low, 5);
    let mask = 0xA55A_89AB_F00F_1357u64;
    for (p2, zeroing) in [(0x49, false), (0xC9, true)] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = [0x6B6B_6B6B_6B6B_6B6B; 16];
            x86.xmm[1] = seeded(&high, 0);
            x86.xmm[2] = seeded(&low, 0);
        }
        ctx.write_vreg(k1, mask);
        execute_lifted_x86(
            &[0x62, 0xF3, 0x75, p2, 0x0F, 0xC2, 0x05],
            &mut ctx,
            &mut memory,
        );
        let expected = (0..64)
            .map(|lane| {
                if mask >> lane & 1 != 0 {
                    raw[lane]
                } else if zeroing {
                    0
                } else {
                    0x6B
                }
            })
            .collect::<Vec<_>>();
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(bytes(&x86.xmm[0], 64), expected);
            assert!(x86.xmm[0][8..].iter().all(|word| *word == 0));
        }
    }

    memory.write(0x101, &low).unwrap();
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let misaligned =
        execute_lifted_x86(&[0x66, 0x0F, 0x3A, 0x0F, 0x00, 0x01], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = seeded(&high[..32], 0);
    }
    execute_lifted_x86(&[0xC4, 0xE3, 0x75, 0x0F, 0x00, 0x01], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 32),
            reference(&high[..32], &low[..32], 1)
        );
    }

    // Type E4NF.nb reads the complete memory operand before applying the
    // writemask. A single mapped byte at the end of memory therefore cannot
    // make either active-mask shape succeed.
    memory.write(0x3FF, &[low[0]]).unwrap();
    ctx.write_vreg(rax, 0x3FF);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = seeded(&high[..16], 0);
    }
    ctx.write_vreg(k1, 1);
    let lane0 = execute_lifted_x86(
        &[0x62, 0xF3, 0x75, 0x09, 0x0F, 0x00, 0x00],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        lane0,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }
    ctx.write_vreg(k1, 1 << 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let lane1 = execute_lifted_x86(
        &[0x62, 0xF3, 0x75, 0x09, 0x0F, 0x00, 0x00],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        lane1,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    // Even when imm=16 selects only src1, E4NF.nb retains the complete memory
    // access and faults before any destination commit.
    ctx.write_vreg(rax, 0x1000);
    ctx.write_vreg(k1, u64::MAX);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = seeded(&high[..16], 0);
    }
    let shifted_out = execute_lifted_x86(
        &[0x62, 0xF3, 0x75, 0x09, 0x0F, 0x00, 0x10],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        shifted_out,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    // Without a writemask, the complete memory operand is still read.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let full_fault = execute_lifted_x86(
        &[0x62, 0xF3, 0x75, 0x08, 0x0F, 0x00, 0x10],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        full_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_packed_extend_families_execute_sign_zero_masks_aliases_and_faults() {
    fn seeded(input: &[u8], fill: u64) -> VecValue {
        let mut value = [fill; 16];
        for (index, byte) in input.iter().copied().enumerate() {
            let word = index / 8;
            let shift = (index % 8) * 8;
            value[word] = (value[word] & !(0xFFu64 << shift)) | (u64::from(byte) << shift);
        }
        value
    }

    fn bytes(value: &VecValue, len: usize) -> Vec<u8> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(len)
            .collect()
    }

    fn reference(
        input: &[u8],
        source_bytes: usize,
        destination_bytes: usize,
        signed: bool,
        destination_len: usize,
    ) -> Vec<u8> {
        let lanes = destination_len / destination_bytes;
        assert_eq!(input.len(), lanes * source_bytes);
        let source_bits = source_bytes * 8;
        let mut result = Vec::with_capacity(destination_len);
        for lane in input.chunks_exact(source_bytes) {
            let mut raw_bytes = [0u8; 8];
            raw_bytes[..source_bytes].copy_from_slice(lane);
            let raw = u64::from_le_bytes(raw_bytes);
            let extended = if signed {
                let shift = 64 - source_bits;
                ((raw << shift) as i64 >> shift) as u64
            } else {
                raw
            };
            result.extend_from_slice(&extended.to_le_bytes()[..destination_bytes]);
        }
        assert_eq!(result.len(), destination_len);
        result
    }

    let cases = [
        (0x20, 1usize, 2usize, true),
        (0x21, 1, 4, true),
        (0x22, 1, 8, true),
        (0x23, 2, 4, true),
        (0x24, 2, 8, true),
        (0x25, 4, 8, true),
        (0x30, 1, 2, false),
        (0x31, 1, 4, false),
        (0x32, 1, 8, false),
        (0x33, 2, 4, false),
        (0x34, 2, 8, false),
        (0x35, 4, 8, false),
    ];
    // Keeping the high bit set in every byte guarantees discriminating
    // negative lanes for each 8-, 16-, and 32-bit source element width.
    let source = (0..32)
        .map(|index| 0x80 | (((index * 29 + 3) as u8) & 0x7F))
        .collect::<Vec<_>>();
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    for (opcode, source_bytes, destination_bytes, signed) in cases {
        let legacy_source_len = 16 / destination_bytes * source_bytes;
        let legacy_expected = reference(
            &source[..legacy_source_len],
            source_bytes,
            destination_bytes,
            signed,
            16,
        );
        if signed {
            assert_ne!(
                legacy_expected,
                reference(
                    &source[..legacy_source_len],
                    source_bytes,
                    destination_bytes,
                    false,
                    16,
                ),
                "signed opcode {opcode:02X} lacks a discriminating lane"
            );
        }
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = [upper; 16];
            x86.xmm[1] = seeded(&source[..legacy_source_len], 0);
        }
        execute_lifted_x86(&[0x66, 0x0F, 0x38, opcode, 0xC1], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                bytes(&x86.xmm[0], 16),
                legacy_expected,
                "legacy {opcode:02X}"
            );
            assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
        }

        let vex_source_len = 32 / destination_bytes * source_bytes;
        let vex_expected = reference(
            &source[..vex_source_len],
            source_bytes,
            destination_bytes,
            signed,
            32,
        );
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = sentinel;
            x86.xmm[2] = seeded(&source[..vex_source_len], 0);
        }
        execute_lifted_x86(&[0xC4, 0xE2, 0x7D, opcode, 0xC2], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(bytes(&x86.xmm[0], 32), vex_expected, "VEX {opcode:02X}");
            assert!(x86.xmm[0][4..].iter().all(|word| *word == 0));
        }

        let evex_source_len = 64 / destination_bytes * source_bytes;
        let evex_raw = reference(
            &source[..evex_source_len],
            source_bytes,
            destination_bytes,
            signed,
            64,
        );
        let mask = 0xA5A5u64;
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = [0x6B6B_6B6B_6B6B_6B6B; 16];
            x86.xmm[2] = seeded(&source[..evex_source_len], 0);
        }
        ctx.write_vreg(k1, mask);
        execute_lifted_x86(
            &[0x62, 0xF2, 0x7D, 0x49, opcode, 0xC2],
            &mut ctx,
            &mut memory,
        );
        let mut evex_expected = vec![0x6B; 64];
        for lane in 0..64 / destination_bytes {
            if mask >> lane & 1 != 0 {
                let at = lane * destination_bytes;
                evex_expected[at..at + destination_bytes]
                    .copy_from_slice(&evex_raw[at..at + destination_bytes]);
            }
        }
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(bytes(&x86.xmm[0], 64), evex_expected, "EVEX {opcode:02X}");
            assert!(x86.xmm[0][8..].iter().all(|word| *word == 0));
        }
    }

    // The source and destination may alias. All source bytes must be
    // captured before the VEX zeroing destination write begins.
    let alias_source = &source[..16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = seeded(alias_source, upper);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x7D, 0x20, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 32),
            reference(alias_source, 1, 2, true, 32)
        );
        assert!(x86.xmm[0][4..].iter().all(|word| *word == 0));
    }

    // Legacy PMOVSXBQ reads exactly two bytes, accepts an unaligned
    // address, and commits no destination state when the second read faults.
    memory.write(0x3FE, &[0x80, 0x7F]).unwrap();
    ctx.write_vreg(rax, 0x3FE);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [upper; 16];
    }
    let exact = execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x22, 0x00], &mut ctx, &mut memory);
    assert!(!matches!(
        exact,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0][0], 0xFFFF_FFFF_FFFF_FF80);
        assert_eq!(x86.xmm[0][1], 0x7F);
        assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
    }

    ctx.write_vreg(rax, 0x3FF);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let partial_fault = execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x22, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        partial_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    // EVEX VPMOVZXBQ maps destination mask bit n to source byte n.
    // A masked-off byte is not read, including at an invalid address.
    ctx.write_vreg(rax, 0x3FF);
    ctx.write_vreg(k1, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [0x6B6B_6B6B_6B6B_6B6B; 16];
    }
    let lane0 = execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x49, 0x32, 0x00], &mut ctx, &mut memory);
    assert!(!matches!(
        lane0,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0][0], 0x7F);
        assert!(
            x86.xmm[0][1..8]
                .iter()
                .all(|word| *word == 0x6B6B_6B6B_6B6B_6B6B)
        );
        assert!(x86.xmm[0][8..].iter().all(|word| *word == 0));
    }

    ctx.write_vreg(k1, 1 << 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let lane1 = execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x49, 0x32, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        lane1,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    ctx.write_vreg(rax, 0x1000);
    ctx.write_vreg(k1, 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let all_suppressed =
        execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x49, 0x32, 0x00], &mut ctx, &mut memory);
    assert!(!matches!(
        all_suppressed,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[0][..8], &sentinel[..8]);
        assert!(x86.xmm[0][8..].iter().all(|word| *word == 0));
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_packed_minmax_executes_signedness_masks_aliases_broadcasts_and_faults() {
    fn seeded(input: &[u8], fill: u64) -> VecValue {
        let mut value = [fill; 16];
        for (index, byte) in input.iter().copied().enumerate() {
            let word = index / 8;
            let shift = (index % 8) * 8;
            value[word] = (value[word] & !(0xFFu64 << shift)) | (u64::from(byte) << shift);
        }
        value
    }

    fn bytes(value: &VecValue, len: usize) -> Vec<u8> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(len)
            .collect()
    }

    fn reference(lhs: &[u8], rhs: &[u8], elem_bytes: usize, signed: bool, min: bool) -> Vec<u8> {
        assert_eq!(lhs.len(), rhs.len());
        let bits = elem_bytes * 8;
        let signed_value = |raw: u64| {
            let shift = 64 - bits;
            ((raw << shift) as i64) >> shift
        };
        lhs.chunks_exact(elem_bytes)
            .zip(rhs.chunks_exact(elem_bytes))
            .flat_map(|(a, b)| {
                let mut a_bytes = [0u8; 8];
                let mut b_bytes = [0u8; 8];
                a_bytes[..elem_bytes].copy_from_slice(a);
                b_bytes[..elem_bytes].copy_from_slice(b);
                let av = u64::from_le_bytes(a_bytes);
                let bv = u64::from_le_bytes(b_bytes);
                let take_a = if signed {
                    if min {
                        signed_value(av) < signed_value(bv)
                    } else {
                        signed_value(av) > signed_value(bv)
                    }
                } else if min {
                    av < bv
                } else {
                    av > bv
                };
                if take_a { a.to_vec() } else { b.to_vec() }
            })
            .collect()
    }

    let lhs = (0..64)
        .map(|index| [0x80, 0x7F, 0xFF, 0x00, 0x01, 0xFE, 0x40, 0xC0][index % 8])
        .collect::<Vec<_>>();
    let rhs = (0..64)
        .map(|index| [0x7F, 0x80, 0x00, 0xFF, 0xFE, 0x01, 0xC0, 0x40][index % 8])
        .collect::<Vec<_>>();
    let cases = [
        (0x38, 1usize, true, true),
        (0x39, 4, true, true),
        (0x3A, 2, false, true),
        (0x3B, 4, false, true),
        (0x3C, 1, true, false),
        (0x3D, 4, true, false),
        (0x3E, 2, false, false),
        (0x3F, 4, false, false),
    ];
    let qword_cases = [
        (0x39, true, true),
        (0x3B, false, true),
        (0x3D, true, false),
        (0x3F, false, false),
    ];
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    for (opcode, elem_bytes, signed, min) in cases {
        let legacy_expected = reference(&lhs[..16], &rhs[..16], elem_bytes, signed, min);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = seeded(&lhs[..16], upper);
            x86.xmm[1] = seeded(&rhs[..16], 0);
        }
        execute_lifted_x86(&[0x66, 0x0F, 0x38, opcode, 0xC1], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                bytes(&x86.xmm[0], 16),
                legacy_expected,
                "legacy {opcode:02X}"
            );
            assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
        }

        let vex_expected = reference(&lhs[..32], &rhs[..32], elem_bytes, signed, min);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = sentinel;
            x86.xmm[1] = seeded(&lhs[..32], 0);
            x86.xmm[2] = seeded(&rhs[..32], 0);
        }
        execute_lifted_x86(&[0xC4, 0xE2, 0x75, opcode, 0xC2], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(bytes(&x86.xmm[0], 32), vex_expected, "VEX {opcode:02X}");
            assert!(x86.xmm[0][4..].iter().all(|word| *word == 0));
        }

        let raw = reference(&lhs, &rhs, elem_bytes, signed, min);
        let mask = 0xA55Au64;
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = [0x6B6B_6B6B_6B6B_6B6B; 16];
            x86.xmm[1] = seeded(&lhs, 0);
            x86.xmm[2] = seeded(&rhs, 0);
        }
        ctx.write_vreg(k1, mask);
        execute_lifted_x86(
            &[0x62, 0xF2, 0x75, 0x49, opcode, 0xC2],
            &mut ctx,
            &mut memory,
        );
        let mut expected = vec![0x6B; 64];
        for lane in 0..64 / elem_bytes {
            if mask >> lane & 1 != 0 {
                let at = lane * elem_bytes;
                expected[at..at + elem_bytes].copy_from_slice(&raw[at..at + elem_bytes]);
            }
        }
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(bytes(&x86.xmm[0], 64), expected, "EVEX {opcode:02X}");
            assert!(x86.xmm[0][8..].iter().all(|word| *word == 0));
        }
    }

    for (opcode, signed, min) in qword_cases {
        let raw = reference(&lhs, &rhs, 8, signed, min);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = sentinel;
            x86.xmm[1] = seeded(&lhs, 0);
            x86.xmm[2] = seeded(&rhs, 0);
        }
        ctx.write_vreg(k1, u64::MAX);
        execute_lifted_x86(
            &[0x62, 0xF2, 0xF5, 0x49, opcode, 0xC2],
            &mut ctx,
            &mut memory,
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(bytes(&x86.xmm[0], 64), raw, "EVEX qword {opcode:02X}");
            assert!(x86.xmm[0][8..].iter().all(|word| *word == 0));
        }
    }

    // VEX permits destination aliasing with either input.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = seeded(&lhs[..32], 0);
        x86.xmm[2] = seeded(&rhs[..32], 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x7D, 0x38, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 32),
            reference(&lhs[..32], &rhs[..32], 1, true, true)
        );
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = seeded(&rhs[..32], 0);
        x86.xmm[1] = seeded(&lhs[..32], 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x38, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 32),
            reference(&lhs[..32], &rhs[..32], 1, true, true)
        );
    }

    memory.write(0x100, &rhs).unwrap();
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let misaligned = execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x38, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = seeded(&lhs[..32], 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x38, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 32),
            reference(&lhs[..32], &rhs[1..33], 1, true, true)
        );
    }

    // Masked byte memory accesses are fault-suppressed per destination lane.
    memory.write(0x3FF, &[rhs[0]]).unwrap();
    ctx.write_vreg(rax, 0x3FF);
    ctx.write_vreg(k1, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [0x6B6B_6B6B_6B6B_6B6B; 16];
        x86.xmm[1] = seeded(&lhs, 0);
    }
    let lane0 = execute_lifted_x86(&[0x62, 0xF2, 0x75, 0x49, 0x38, 0x00], &mut ctx, &mut memory);
    assert!(!matches!(
        lane0,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    ctx.write_vreg(k1, 1 << 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let lane1 = execute_lifted_x86(&[0x62, 0xF2, 0x75, 0x49, 0x38, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        lane1,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    // A zero mask suppresses a qword-broadcast fault. Any active lane
    // requires the scalar eight-byte read.
    ctx.write_vreg(rax, 0x1000);
    ctx.write_vreg(k1, 0);
    let suppressed =
        execute_lifted_x86(&[0x62, 0xF2, 0xF5, 0x59, 0x3F, 0x00], &mut ctx, &mut memory);
    assert!(!matches!(
        suppressed,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    ctx.write_vreg(k1, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let exposed = execute_lifted_x86(&[0x62, 0xF2, 0xF5, 0x59, 0x3F, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        exposed,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
