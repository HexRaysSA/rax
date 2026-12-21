use super::*;

#[test]
fn lifted_mmx_packed_multiply_executes_widths_aliases_state_and_faults() {
    fn words(value: u64) -> [u16; 4] {
        let bytes = value.to_le_bytes();
        std::array::from_fn(|lane| {
            u16::from_le_bytes(bytes[lane * 2..lane * 2 + 2].try_into().unwrap())
        })
    }

    fn pack_words(value: [u16; 4]) -> u64 {
        u64::from_le_bytes(
            value
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap(),
        )
    }

    fn reference(opcode: u8, lhs: u64, rhs: u64) -> u64 {
        if opcode == 0xF4 {
            return u64::from(lhs as u32) * u64::from(rhs as u32);
        }
        let lhs = words(lhs);
        let rhs = words(rhs);
        pack_words(std::array::from_fn(|lane| match opcode {
            0xD5 => lhs[lane].wrapping_mul(rhs[lane]),
            0xE4 => ((u32::from(lhs[lane]) * u32::from(rhs[lane])) >> 16) as u16,
            0xE5 => {
                let product = i32::from(lhs[lane] as i16) * i32::from(rhs[lane] as i16);
                (product >> 16) as i16 as u16
            }
            _ => unreachable!(),
        }))
    }

    let lhs = pack_words([0xFFFF, 0x8000, 0x1234, 0x7FFF]);
    let rhs = pack_words([0x0002, 0xFFFF, 0xFEDC, 0x8000]);
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    for opcode in [0xF4, 0xD5, 0xE4, 0xE5] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.mm[0] = lhs;
            x86.mm[1] = rhs;
            x86.x87.tag_word = 0xFFFF;
            x86.x87.status_word = 3 << 11;
        }
        execute_lifted_x86(&[0x0F, opcode, 0xC1], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                x86.mm[0],
                reference(opcode, lhs, rhs),
                "opcode={opcode:02X}"
            );
            assert_eq!(x86.x87.tag_word, 0);
            assert_eq!(x86.x87.status_word & 0x3800, 3 << 11);
        }
    }

    // Destructive register aliases snapshot every input lane before the
    // first architectural write.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = lhs;
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0xD5, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], reference(0xD5, lhs, lhs));
        assert_eq!(x86.x87.tag_word, 0);
    }

    // PMULUDQ fetches the complete unaligned m64 source even though only
    // its low doubleword participates in the single qword product.
    memory.write(0x181, &rhs.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x180);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = lhs;
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0xF4, 0x40, 0x01], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], reference(0xF4, lhs, rhs));
        assert_eq!(x86.x87.tag_word, 0);
    }

    // A source fault precedes both the destructive result and EnterMmx.
    ctx.write_vreg(rax, 0x3FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0xDEAD_BEEF_CAFE_BABE;
        x86.x87.tag_word = 0xFFFF;
    }
    let fault = execute_lifted_x86(&[0x0F, 0xF4, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_mmx_average_and_pmaddwd_execute_rounding_wrap_aliases_and_faults() {
    fn pavg(opcode: u8, lhs: u64, rhs: u64) -> u64 {
        if opcode == 0xE0 {
            let lhs = lhs.to_le_bytes();
            let rhs = rhs.to_le_bytes();
            return u64::from_le_bytes(std::array::from_fn(|lane| {
                ((u16::from(lhs[lane]) + u16::from(rhs[lane]) + 1) >> 1) as u8
            }));
        }
        let lhs = lhs.to_le_bytes();
        let rhs = rhs.to_le_bytes();
        u64::from_le_bytes(
            (0..4)
                .flat_map(|lane| {
                    let at = lane * 2;
                    let a = u16::from_le_bytes(lhs[at..at + 2].try_into().unwrap());
                    let b = u16::from_le_bytes(rhs[at..at + 2].try_into().unwrap());
                    ((u32::from(a) + u32::from(b) + 1) >> 1)
                        .to_le_bytes()
                        .into_iter()
                        .take(2)
                })
                .collect::<Vec<_>>()
                .try_into()
                .unwrap(),
        )
    }

    fn pmaddwd(lhs: u64, rhs: u64) -> u64 {
        let lhs = lhs.to_le_bytes();
        let rhs = rhs.to_le_bytes();
        u64::from_le_bytes(
            (0..2)
                .flat_map(|lane| {
                    let at = lane * 4;
                    let word = |bytes: &[u8], offset: usize| {
                        i32::from(i16::from_le_bytes(
                            bytes[offset..offset + 2].try_into().unwrap(),
                        ))
                    };
                    let sum = word(&lhs, at)
                        .wrapping_mul(word(&rhs, at))
                        .wrapping_add(word(&lhs, at + 2).wrapping_mul(word(&rhs, at + 2)));
                    sum.to_le_bytes()
                })
                .collect::<Vec<_>>()
                .try_into()
                .unwrap(),
        )
    }

    let lhs = 0xFFFF_8000_0100_00FFu64;
    let rhs = 0x8000_FFFF_00FF_0002u64;
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    for opcode in [0xE0, 0xE3] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.mm[0] = lhs;
            x86.mm[1] = rhs;
            x86.x87.tag_word = 0xFFFF;
            x86.x87.status_word = 5 << 11;
        }
        execute_lifted_x86(&[0x0F, opcode, 0xC1], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.mm[0], pavg(opcode, lhs, rhs), "opcode={opcode:02X}");
            assert_eq!(x86.x87.tag_word, 0);
            assert_eq!(x86.x87.status_word & 0x3800, 5 << 11);
        }
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = lhs;
        x86.mm[1] = rhs;
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0xF5, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], pmaddwd(lhs, rhs));
        assert_eq!(x86.x87.tag_word, 0);
    }

    // The only overflowing PMADDWD input wraps each pairwise sum to
    // 0x8000_0000 rather than saturating.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0x8000_8000_8000_8000;
        x86.mm[1] = 0x8000_8000_8000_8000;
    }
    execute_lifted_x86(&[0x0F, 0xF5, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0x8000_0000_8000_0000);
    }

    // A destructive self-alias remains unchanged under rounded averaging.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = lhs;
    }
    execute_lifted_x86(&[0x0F, 0xE0, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], lhs);
    }

    memory.write(0x181, &rhs.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x180);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = lhs;
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0xE3, 0x40, 0x01], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], pavg(0xE3, lhs, rhs));
        assert_eq!(x86.x87.tag_word, 0);
    }

    ctx.write_vreg(rax, 0x3FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0xDEAD_BEEF_CAFE_BABE;
        x86.x87.tag_word = 0xFFFF;
    }
    let fault = execute_lifted_x86(&[0x0F, 0xF5, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_original_packed_minmax_executes_values_masks_e4_and_faults() {
    fn seeded(input: &[u8], fill: u64) -> VecValue {
        let mut value = [fill; 16];
        for (index, byte) in input.iter().copied().enumerate() {
            let shift = (index % 8) * 8;
            value[index / 8] =
                (value[index / 8] & !(0xFFu64 << shift)) | (u64::from(byte) << shift);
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

    fn reference(opcode: u8, lhs: &[u8], rhs: &[u8]) -> Vec<u8> {
        match opcode {
            0xDA | 0xDE => lhs
                .iter()
                .zip(rhs)
                .map(|(a, b)| {
                    if opcode == 0xDA {
                        (*a).min(*b)
                    } else {
                        (*a).max(*b)
                    }
                })
                .collect(),
            0xEA | 0xEE => lhs
                .chunks_exact(2)
                .zip(rhs.chunks_exact(2))
                .flat_map(|(a, b)| {
                    let a = i16::from_le_bytes(a.try_into().unwrap());
                    let b = i16::from_le_bytes(b.try_into().unwrap());
                    if opcode == 0xEA { a.min(b) } else { a.max(b) }.to_le_bytes()
                })
                .collect(),
            _ => unreachable!(),
        }
    }

    let lhs = (0..64)
        .map(|lane| [0x80, 0x7F, 0xFF, 0x00, 0x01, 0xFE, 0x40, 0xC0][lane % 8])
        .collect::<Vec<_>>();
    let rhs = (0..64)
        .map(|lane| [0x7F, 0x80, 0x00, 0xFF, 0xFE, 0x01, 0xC0, 0x40][lane % 8])
        .collect::<Vec<_>>();
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let sentinel = [0x6B6B_6B6B_6B6B_6B6Bu64; 16];
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    for opcode in [0xDA, 0xDE, 0xEA, 0xEE] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.mm[0] = u64::from_le_bytes(lhs[..8].try_into().unwrap());
            x86.mm[1] = u64::from_le_bytes(rhs[..8].try_into().unwrap());
            x86.x87.tag_word = 0xFFFF;
            x86.x87.status_word = 3 << 11;
        }
        execute_lifted_x86(&[0x0F, opcode, 0xC1], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                x86.mm[0],
                u64::from_le_bytes(reference(opcode, &lhs[..8], &rhs[..8]).try_into().unwrap())
            );
            assert_eq!(x86.x87.tag_word, 0);
            assert_eq!(x86.x87.status_word & 0x3800, 3 << 11);
        }

        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = seeded(&lhs[..16], upper);
            x86.xmm[1] = seeded(&rhs[..16], 0);
        }
        execute_lifted_x86(&[0x66, 0x0F, opcode, 0xC1], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                bytes(&x86.xmm[0], 16),
                reference(opcode, &lhs[..16], &rhs[..16])
            );
            assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
        }

        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[8] = sentinel;
            x86.xmm[9] = seeded(&lhs[..32], 0);
            x86.xmm[10] = seeded(&rhs[..32], 0);
        }
        execute_lifted_x86(&[0xC4, 0x41, 0x35, opcode, 0xC2], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                bytes(&x86.xmm[8], 32),
                reference(opcode, &lhs[..32], &rhs[..32])
            );
            assert!(x86.xmm[8][4..].iter().all(|word| *word == 0));
        }

        let elem_bytes = if opcode < 0xE0 { 1 } else { 2 };
        let raw = reference(opcode, &lhs, &rhs);
        let mask = 0xA55Au64;
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[16] = sentinel;
            x86.xmm[17] = seeded(&lhs, 0);
            x86.xmm[18] = seeded(&rhs, 0);
        }
        ctx.write_vreg(k1, mask);
        execute_lifted_x86(
            &[0x62, 0xA1, 0x75, 0x41, opcode, 0xC2],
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
            assert_eq!(bytes(&x86.xmm[16], 64), expected);
            assert!(x86.xmm[16][8..].iter().all(|word| *word == 0));
        }
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = u64::from_le_bytes(lhs[..8].try_into().unwrap());
    }
    execute_lifted_x86(&[0x0F, 0xDA, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.mm[0],
            u64::from_le_bytes(reference(0xDA, &lhs[..8], &lhs[..8]).try_into().unwrap())
        );
    }

    memory.write(0x3FF, &rhs[..1]).unwrap();
    ctx.write_vreg(rax, 0x3FF);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = seeded(&lhs, 0);
    }
    ctx.write_vreg(k1, 1);
    let lane0 = execute_lifted_x86(&[0x62, 0xF1, 0x75, 0x49, 0xDA, 0x00], &mut ctx, &mut memory);
    assert!(!matches!(
        lane0,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));

    ctx.write_vreg(k1, 2);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let lane1 = execute_lifted_x86(&[0x62, 0xF1, 0x75, 0x49, 0xDA, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        lane1,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    ctx.write_vreg(rax, 0x1000);
    ctx.write_vreg(k1, 0);
    let suppressed =
        execute_lifted_x86(&[0x62, 0xF1, 0x75, 0x49, 0xEA, 0x00], &mut ctx, &mut memory);
    assert!(!matches!(
        suppressed,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));

    memory.write(0x181, &rhs[..8]).unwrap();
    ctx.write_vreg(rax, 0x181);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = u64::from_le_bytes(lhs[..8].try_into().unwrap());
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0xEE, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.mm[0],
            u64::from_le_bytes(reference(0xEE, &lhs[..8], &rhs[..8]).try_into().unwrap())
        );
        assert_eq!(x86.x87.tag_word, 0);
    }

    ctx.write_vreg(rax, 0x3FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0xDEAD_BEEF_CAFE_BABE;
        x86.x87.tag_word = 0xFFFF;
    }
    let mmx_fault = execute_lifted_x86(&[0x0F, 0xDA, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        mmx_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
    }

    memory.write(0x100, &rhs[..16]).unwrap();
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let misaligned = execute_lifted_x86(&[0x66, 0x0F, 0xEE, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_ptest_vptest_executes_flag_truth_table_widths_alignment_and_faults() {
    fn vec_from(input: &[u8], fill: u64) -> VecValue {
        let mut value = [fill; 16];
        for (index, byte) in input.iter().copied().enumerate() {
            let word = index / 8;
            let shift = (index % 8) * 8;
            value[word] = (value[word] & !(0xFFu64 << shift)) | (u64::from(byte) << shift);
        }
        value
    }

    fn expected_flags(before: u64, first: &[u8], second: &[u8]) -> u64 {
        assert_eq!(first.len(), second.len());
        let zf = first.iter().zip(second).all(|(a, b)| (*a & *b) == 0);
        let cf = first.iter().zip(second).all(|(a, b)| ((!*a) & *b) == 0);
        (before & !0x8D5) | u64::from(cf) | (u64::from(zf) << 6)
    }

    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);

    let truth_table = [
        ([0x00; 16], [0x00; 16]), // ZF=1, CF=1
        ([0xFF; 16], [0xFF; 16]), // ZF=0, CF=1
        ([0x00; 16], [0xFF; 16]), // ZF=1, CF=0
        ([0x0F; 16], [0xFF; 16]), // ZF=0, CF=0
    ];
    for (first, second) in truth_table {
        ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
        ctx.flags.lazy = None;
        let first_state = vec_from(&first, 0xA5A5_A5A5_A5A5_A5A5);
        let second_state = vec_from(&second, 0x5A5A_5A5A_5A5A_5A5A);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = first_state;
            x86.xmm[1] = second_state;
        }
        execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x17, 0xC1], &mut ctx, &mut memory);
        ctx.flags.materialize_all();
        assert_eq!(
            ctx.flags.materialized.to_rflags(),
            expected_flags(flags_before, &first, &second)
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[0], first_state);
            assert_eq!(x86.xmm[1], second_state);
        }
    }

    // Low 128 bits satisfy both zero reductions. Only the upper 128 bits
    // make both reductions nonzero, distinguishing VPTEST.128 from .256.
    let mut first = [0xFFu8; 32];
    let mut second = [0u8; 32];
    first[16..].fill(0x0F);
    second[16..].fill(0xFF);
    let first_state = vec_from(&first, 0xA5A5_A5A5_A5A5_A5A5);
    let second_state = vec_from(&second, 0x5A5A_5A5A_5A5A_5A5A);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = first_state;
        x86.xmm[1] = second_state;
    }
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;
    execute_lifted_x86(&[0xC4, 0xE2, 0x79, 0x17, 0xC1], &mut ctx, &mut memory);
    ctx.flags.materialize_all();
    assert_eq!(
        ctx.flags.materialized.to_rflags(),
        expected_flags(flags_before, &first[..16], &second[..16])
    );
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;
    execute_lifted_x86(&[0xC4, 0xE2, 0x7D, 0x17, 0xC1], &mut ctx, &mut memory);
    ctx.flags.materialize_all();
    assert_eq!(
        ctx.flags.materialized.to_rflags(),
        expected_flags(flags_before, &first, &second)
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], first_state);
        assert_eq!(x86.xmm[1], second_state);
    }

    memory.write(0x101, &second).unwrap();
    ctx.write_vreg(rax, 0x101);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;
    let misaligned = execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x17, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);

    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;
    execute_lifted_x86(&[0xC4, 0xE2, 0x7D, 0x17, 0x00], &mut ctx, &mut memory);
    ctx.flags.materialize_all();
    assert_eq!(
        ctx.flags.materialized.to_rflags(),
        expected_flags(flags_before, &first, &second)
    );

    // A faulting source read cannot expose any part of the flag update.
    ctx.write_vreg(rax, 0x3F0);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;
    let fault = execute_lifted_x86(&[0xC4, 0xE2, 0x7D, 0x17, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], first_state);
    }
}
#[test]
fn lifted_vperm2x128_executes_controls_aliases_memory_and_faults() {
    fn reference(src1: &[u64; 4], src2: &[u64; 4], imm: u8) -> [u64; 4] {
        let mut out = [0; 4];
        for (output_half, control_shift, zero_bit) in [(0usize, 0u8, 3u8), (1, 4, 7)] {
            if (imm >> zero_bit) & 1 != 0 {
                continue;
            }
            let control = (imm >> control_shift) & 3;
            let source = if control < 2 { src1 } else { src2 };
            let source_half = usize::from(control & 1);
            out[output_half * 2..output_half * 2 + 2]
                .copy_from_slice(&source[source_half * 2..source_half * 2 + 2]);
        }
        out
    }

    let src1 = [10, 11, 12, 13];
    let src2 = [20, 21, 22, 23];
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    for imm in [0x00, 0x31, 0x88, 0x82, 0xFF] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = [upper; 16];
            x86.xmm[1][..4].copy_from_slice(&src1);
            x86.xmm[2][..4].copy_from_slice(&src2);
        }
        assert!(matches!(
            execute_lifted_x86(&[0xC4, 0xE3, 0x75, 0x06, 0xC2, imm], &mut ctx, &mut memory,),
            BlockResult::Exit(ExitReason::Halt)
        ));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(&x86.xmm[0][..4], &reference(&src1, &src2, imm));
            assert!(x86.xmm[0][4..].iter().all(|word| *word == 0));
        }
    }

    // Destination aliases SRC2; all selected halves must be captured
    // before the architectural YMM write clears upper state.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0][..4].copy_from_slice(&src2);
        x86.xmm[1][..4].copy_from_slice(&src1);
    }
    execute_lifted_x86(&[0xC4, 0xE3, 0x75, 0x06, 0xC0, 0x23], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[0][..4], &reference(&src1, &src2, 0x23));
    }

    let memory_source = [30u64, 31, 32, 33];
    let raw = memory_source
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    memory.write(0x21, &raw).unwrap();
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    ctx.write_vreg(rax, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[8] = [upper; 16];
        x86.xmm[9][..4].copy_from_slice(&src1);
    }
    execute_lifted_x86(
        &[0xC4, 0x63, 0x35, 0x46, 0x40, 0x20, 0x82],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[8][..4], &reference(&src1, &memory_source, 0x82));
    }

    ctx.write_vreg(rax, 0xF0);
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[8] = sentinel;
    }
    let fault = execute_lifted_x86(
        &[0xC4, 0x63, 0x35, 0x46, 0x40, 0x20, 0x82],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[8], sentinel);
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_variable_blends_execute_mask_bits_aliases_widths_and_faults() {
    fn vec_from(input: &[u8], fill: u64) -> VecValue {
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

    fn mask_for(elem_bytes: usize, len: usize) -> Vec<u8> {
        let mut mask = vec![0x5A; len];
        for (lane, chunk) in mask.chunks_exact_mut(elem_bytes).enumerate() {
            chunk[elem_bytes - 1] = if lane % 3 == 1 { 0x80 } else { 0x7F };
        }
        mask
    }

    fn reference(src1: &[u8], src2: &[u8], mask: &[u8], elem_bytes: usize) -> Vec<u8> {
        assert_eq!(src1.len(), src2.len());
        assert_eq!(src1.len(), mask.len());
        src1.chunks_exact(elem_bytes)
            .zip(src2.chunks_exact(elem_bytes))
            .zip(mask.chunks_exact(elem_bytes))
            .flat_map(|((a, b), m)| {
                if m[elem_bytes - 1] & 0x80 != 0 {
                    b.to_vec()
                } else {
                    a.to_vec()
                }
            })
            .collect()
    }

    let src1 = (0..32)
        .map(|index| (index * 29 + 0x13) as u8)
        .collect::<Vec<_>>();
    let src2 = (0..32)
        .map(|index| (0xF1u8).wrapping_sub((index * 17) as u8))
        .collect::<Vec<_>>();
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    for (legacy_opcode, vex_opcode, elem_bytes) in
        [(0x10, 0x4C, 1usize), (0x14, 0x4A, 4), (0x15, 0x4B, 8)]
    {
        let mask128 = mask_for(elem_bytes, 16);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = vec_from(&mask128, 0);
            x86.xmm[1] = vec_from(&src2[..16], 0);
            x86.xmm[2] = vec_from(&src1[..16], upper);
        }
        execute_lifted_x86(
            &[0x66, 0x0F, 0x38, legacy_opcode, 0xD1],
            &mut ctx,
            &mut memory,
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                bytes(&x86.xmm[2], 16),
                reference(&src1[..16], &src2[..16], &mask128, elem_bytes),
                "legacy opcode {legacy_opcode:02X}"
            );
            assert!(x86.xmm[2][2..].iter().all(|word| *word == upper));
        }

        for (p2, width) in [(0x61, 16usize), (0x65, 32)] {
            let mask = mask_for(elem_bytes, width);
            if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                x86.xmm[1] = sentinel;
                x86.xmm[2] = vec_from(&src2[..width], 0);
                x86.xmm[3] = vec_from(&src1[..width], 0);
                x86.xmm[4] = vec_from(&mask, 0);
            }
            execute_lifted_x86(
                &[0xC4, 0xE3, p2, vex_opcode, 0xCA, 0x40],
                &mut ctx,
                &mut memory,
            );
            if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
                assert_eq!(
                    bytes(&x86.xmm[1], width),
                    reference(&src1[..width], &src2[..width], &mask, elem_bytes),
                    "VEX opcode {vex_opcode:02X} width {width}"
                );
                assert!(x86.xmm[1][width / 8..].iter().all(|word| *word == 0));
            }
        }
    }

    // Legacy destination=XMM0 aliases the implicit mask. Its original bits
    // are both source 1 data and the lane-selection mask.
    let alias_mask = mask_for(1, 16);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = vec_from(&alias_mask, upper);
        x86.xmm[1] = vec_from(&src2[..16], 0);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x10, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 16),
            reference(&alias_mask, &src2[..16], &alias_mask, 1)
        );
        assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
    }

    // VEX destination aliases the explicit mask register encoded by /is4.
    let explicit_mask = mask_for(1, 32);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = vec_from(&explicit_mask, 0);
        x86.xmm[2] = vec_from(&src2, 0);
        x86.xmm[3] = vec_from(&src1, 0);
    }
    execute_lifted_x86(&[0xC4, 0xE3, 0x65, 0x4C, 0xCA, 0x10], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[1], 32),
            reference(&src1, &src2, &explicit_mask, 1)
        );
        assert!(x86.xmm[1][4..].iter().all(|word| *word == 0));
    }

    memory.write(0x101, &src2).unwrap();
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = vec_from(&mask_for(1, 16), 0);
        x86.xmm[2] = sentinel;
    }
    let misaligned = execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x10, 0x10], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[2], sentinel);
    }

    let mask256 = mask_for(4, 32);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = sentinel;
        x86.xmm[3] = vec_from(&src1, 0);
        x86.xmm[4] = vec_from(&mask256, 0);
    }
    execute_lifted_x86(&[0xC4, 0xE3, 0x65, 0x4A, 0x10, 0x40], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[2], 32), reference(&src1, &src2, &mask256, 4));
    }

    ctx.write_vreg(rax, 0x3F0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = sentinel;
    }
    let fault = execute_lifted_x86(&[0xC4, 0xE3, 0x65, 0x4A, 0x10, 0x40], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[2], sentinel);
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
