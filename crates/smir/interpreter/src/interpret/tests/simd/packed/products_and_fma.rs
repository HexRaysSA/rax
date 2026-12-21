use super::*;

#[test]
fn lifted_pmuldq_executes_even_signed_lanes_masks_aliases_and_faults() {
    fn packed(values: &[i32], fill: u64) -> VecValue {
        let bytes = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let mut out = [fill; 16];
        for (i, byte) in bytes.into_iter().enumerate() {
            let shift = (i % 8) * 8;
            out[i / 8] = (out[i / 8] & !(0xFFu64 << shift)) | (u64::from(byte) << shift);
        }
        out
    }
    fn products(a: &[i32], b: &[i32]) -> Vec<u8> {
        a.iter()
            .step_by(2)
            .zip(b.iter().step_by(2))
            .flat_map(|(x, y)| (i64::from(*x) * i64::from(*y)).to_le_bytes())
            .collect()
    }
    fn bytes(v: &VecValue, len: usize) -> Vec<u8> {
        v.iter().flat_map(|w| w.to_le_bytes()).take(len).collect()
    }

    let a = [
        -1,
        0x1111,
        2,
        0x2222,
        i32::MIN,
        7,
        i32::MAX,
        -9,
        -3,
        4,
        5,
        6,
        -7,
        8,
        9,
        10,
    ];
    let b = [
        3,
        -1,
        i32::MAX,
        2,
        -1,
        5,
        2,
        6,
        -11,
        12,
        -13,
        14,
        15,
        -16,
        -17,
        18,
    ];
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = packed(&a[..4], upper);
        x86.xmm[1] = packed(&b[..4], 0);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x28, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[0], 16), products(&a[..4], &b[..4]));
        assert!(x86.xmm[0][2..].iter().all(|w| *w == upper));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = packed(&a[..8], 0);
        x86.xmm[2] = packed(&b[..8], 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x28, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[0], 32), products(&a[..8], &b[..8]));
        assert!(x86.xmm[0][4..].iter().all(|w| *w == 0));
    }

    let raw = products(&a, &b);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [0x6B6B_6B6B_6B6B_6B6B; 16];
        x86.xmm[1] = packed(&a, 0);
        x86.xmm[2] = packed(&b, 0);
    }
    ctx.write_vreg(k1, 0x55);
    execute_lifted_x86(&[0x62, 0xF2, 0xF5, 0x49, 0x28, 0xC2], &mut ctx, &mut memory);
    let mut expected = vec![0x6B; 64];
    for lane in 0..8 {
        if (0x55 >> lane) & 1 != 0 {
            expected[lane * 8..lane * 8 + 8].copy_from_slice(&raw[lane * 8..lane * 8 + 8]);
        }
    }
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[0], 64), expected);
    }

    // Same-register VEX source/destination must be captured before zeroing.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = packed(&a[..8], 0);
        x86.xmm[2] = packed(&b[..8], 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x7D, 0x28, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[0], 32), products(&a[..8], &b[..8]));
    }

    memory
        .write(
            0x3F8,
            &b[..2]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    ctx.write_vreg(rax, 0x3F8);
    ctx.write_vreg(k1, 1);
    let ok = execute_lifted_x86(&[0x62, 0xF2, 0xF5, 0x49, 0x28, 0x00], &mut ctx, &mut memory);
    assert!(!matches!(
        ok,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    ctx.write_vreg(k1, 2);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF2, 0xF5, 0x49, 0x28, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_pmuludq_executes_even_unsigned_lanes_widths_and_masks() {
    fn packed(values: &[u32], fill: u64) -> VecValue {
        let raw = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let mut out = [fill; 16];
        for (index, byte) in raw.into_iter().enumerate() {
            let shift = (index % 8) * 8;
            out[index / 8] = (out[index / 8] & !(0xFFu64 << shift)) | (u64::from(byte) << shift);
        }
        out
    }

    fn products(a: &[u32], b: &[u32]) -> Vec<u8> {
        a.iter()
            .step_by(2)
            .zip(b.iter().step_by(2))
            .flat_map(|(x, y)| (u64::from(*x) * u64::from(*y)).to_le_bytes())
            .collect()
    }

    fn bytes(value: &VecValue, len: usize) -> Vec<u8> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(len)
            .collect()
    }

    let a = [
        u32::MAX,
        1,
        0x8000_0000,
        2,
        3,
        4,
        0xFFFF_0001,
        5,
        7,
        6,
        11,
        8,
        13,
        9,
        17,
        10,
    ];
    let b = [
        u32::MAX,
        10,
        2,
        11,
        0xF000_0000,
        12,
        0x8000_0001,
        13,
        19,
        14,
        23,
        15,
        29,
        16,
        31,
        17,
    ];
    let flags_before = 0xCD7;
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(1);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = packed(&a[..4], upper);
        x86.xmm[1] = packed(&b[..4], 0);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0xF4, 0xD1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[2], 16), products(&a[..4], &b[..4]));
        assert!(x86.xmm[2][2..].iter().all(|word| *word == upper));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[8] = [upper; 16];
        x86.xmm[9] = packed(&a[..8], 0);
        x86.xmm[10] = packed(&b[..8], 0);
    }
    execute_lifted_x86(&[0xC4, 0x41, 0x35, 0xF4, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[8], 32), products(&a[..8], &b[..8]));
        assert!(x86.xmm[8][4..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[16] = [0x6B6B_6B6B_6B6B_6B6B; 16];
        x86.xmm[17] = packed(&a, 0);
        x86.xmm[18] = packed(&b, 0);
        x86.k[1] = 0x55;
    }
    execute_lifted_x86(&[0x62, 0xA1, 0xF5, 0x41, 0xF4, 0xC2], &mut ctx, &mut memory);
    let raw = products(&a, &b);
    let mut expected = vec![0x6B; 64];
    for lane in 0..8 {
        if (0x55 >> lane) & 1 != 0 {
            expected[lane * 8..lane * 8 + 8].copy_from_slice(&raw[lane * 8..lane * 8 + 8]);
        }
    }
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[16], 64), expected);
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_pmulld_pmulq_execute_widths_masks_broadcasts_and_fault_suppression() {
    fn packed32(values: &[u32], fill: u64) -> VecValue {
        let raw = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let mut out = [fill; 16];
        for (index, byte) in raw.into_iter().enumerate() {
            let shift = (index % 8) * 8;
            out[index / 8] = (out[index / 8] & !(0xFFu64 << shift)) | (u64::from(byte) << shift);
        }
        out
    }

    fn lanes32(value: &VecValue, count: usize) -> Vec<u32> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count * 4)
            .collect::<Vec<_>>()
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }

    let a32 = (0..16)
        .map(|lane| 0x8000_0001u32.wrapping_add(lane * 0x1111_1111))
        .collect::<Vec<_>>();
    let b32 = (0..16)
        .map(|lane| 0xFFFF_0001u32.wrapping_sub(lane * 0x0101_0101))
        .collect::<Vec<_>>();
    let a64 = [u64::MAX, 0x8000_0000_0000_0001, 3, 5, 7, 11, 13, 17];
    let b64 = [19, 23, u64::MAX, 29, 31, 37, 41, 43];
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = packed32(&a32, 0);
        x86.xmm[18] = packed32(&b32, 0);
    }
    execute_lifted_x86(&[0x62, 0xA2, 0x75, 0x40, 0x40, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            lanes32(&x86.xmm[16], 16),
            a32.iter()
                .zip(&b32)
                .map(|(a, b)| a.wrapping_mul(*b))
                .collect::<Vec<_>>(),
        );
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[20][..8].copy_from_slice(&a64);
        x86.xmm[21][..8].copy_from_slice(&b64);
    }
    execute_lifted_x86(&[0x62, 0xA2, 0xDD, 0x40, 0x40, 0xDD], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            &x86.xmm[19][..8],
            &a64.iter()
                .zip(&b64)
                .map(|(a, b)| a.wrapping_mul(*b))
                .collect::<Vec<_>>(),
        );
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    memory.write(0xFC, &7u32.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0xF8);
    ctx.write_vreg(k1, 0xA55A);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [0x6B6B_6B6B_6B6B_6B6B; 16];
        x86.xmm[1] = packed32(&a32, 0);
    }
    execute_lifted_x86(
        &[0x62, 0xF2, 0x75, 0xD9, 0x40, 0x40, 0x01],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let actual = lanes32(&x86.xmm[0], 16);
        for lane in 0..16 {
            assert_eq!(
                actual[lane],
                if (0xA55A >> lane) & 1 != 0 {
                    a32[lane].wrapping_mul(7)
                } else {
                    0
                },
            );
        }
    }

    ctx.write_vreg(rax, 0x100);
    ctx.write_vreg(k1, 0);
    assert!(matches!(
        execute_lifted_x86(
            &[0x62, 0xF2, 0x75, 0xD9, 0x40, 0x40, 0x01],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::Halt)
    ));
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    ctx.write_vreg(k1, 1);
    let fault = execute_lifted_x86(
        &[0x62, 0xF2, 0x75, 0xD9, 0x40, 0x40, 0x01],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_pmullw_executes_widths_masks_alignment_and_fault_suppression() {
    fn packed(values: &[u16], fill: u64) -> VecValue {
        let raw = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let mut out = [fill; 16];
        for (index, byte) in raw.into_iter().enumerate() {
            let shift = (index % 8) * 8;
            out[index / 8] = (out[index / 8] & !(0xFFu64 << shift)) | (u64::from(byte) << shift);
        }
        out
    }

    fn lanes(value: &VecValue, count: usize) -> Vec<u16> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count * 2)
            .collect::<Vec<_>>()
            .chunks_exact(2)
            .map(|chunk| u16::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }

    let a = (0..32)
        .map(|lane| 0x8001u16.wrapping_add((lane as u16).wrapping_mul(0x1111)))
        .collect::<Vec<_>>();
    let b = (0..32)
        .map(|lane| 0xFFF1u16.wrapping_sub((lane as u16).wrapping_mul(0x0101)))
        .collect::<Vec<_>>();
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = packed(&a[..8], upper);
        x86.xmm[1] = packed(&b[..8], 0);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0xD5, 0xD1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            lanes(&x86.xmm[2], 8),
            a[..8]
                .iter()
                .zip(&b[..8])
                .map(|(a, b)| a.wrapping_mul(*b))
                .collect::<Vec<_>>(),
        );
        assert!(x86.xmm[2][2..].iter().all(|word| *word == upper));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[8] = [upper; 16];
        x86.xmm[9] = packed(&a[..16], 0);
        x86.xmm[10] = packed(&b[..16], 0);
    }
    execute_lifted_x86(&[0xC4, 0x41, 0x35, 0xD5, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            lanes(&x86.xmm[8], 16),
            a[..16]
                .iter()
                .zip(&b[..16])
                .map(|(a, b)| a.wrapping_mul(*b))
                .collect::<Vec<_>>(),
        );
        assert!(x86.xmm[8][4..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[16] = [upper; 16];
        x86.xmm[17] = packed(&a, 0);
        x86.xmm[18] = packed(&b, 0);
        x86.k[1] = 0xA5A5_5A5A;
    }
    execute_lifted_x86(&[0x62, 0xA1, 0x75, 0x41, 0xD5, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let actual = lanes(&x86.xmm[16], 32);
        for lane in 0..32 {
            assert_eq!(
                actual[lane],
                if (0xA5A5_5A5Au64 >> lane) & 1 != 0 {
                    a[lane].wrapping_mul(b[lane])
                } else {
                    0xA5A5
                },
            );
        }
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let memory_words = (0..8).map(|lane| lane as u16 + 3).collect::<Vec<_>>();
    let raw = memory_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    memory.write(0xF0, &raw).unwrap();
    ctx.write_vreg(rax, 0xF0);
    ctx.write_vreg(k1, 0xFF);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [0; 16];
        x86.xmm[1] = packed(&a, 0);
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF1, 0x75, 0x49, 0xD5, 0x00], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    ctx.write_vreg(k1, 1 << 8);
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF1, 0x75, 0x49, 0xD5, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    // Legacy SSE requires 16-byte alignment before its source load.
    ctx.write_vreg(rax, 0x71);
    let misaligned = execute_lifted_x86(&[0x66, 0x0F, 0xD5, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_pmulhw_pmulhuw_execute_signedness_masks_alignment_and_faults() {
    fn packed(values: &[u16], fill: u64) -> VecValue {
        let raw = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let mut out = [fill; 16];
        for (index, byte) in raw.into_iter().enumerate() {
            let shift = (index % 8) * 8;
            out[index / 8] = (out[index / 8] & !(0xFFu64 << shift)) | (u64::from(byte) << shift);
        }
        out
    }

    fn lanes(value: &VecValue, count: usize) -> Vec<u16> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count * 2)
            .collect::<Vec<_>>()
            .chunks_exact(2)
            .map(|chunk| u16::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }

    fn signed_high(a: u16, b: u16) -> u16 {
        let product = i32::from(a as i16).wrapping_mul(i32::from(b as i16));
        ((product as u32) >> 16) as u16
    }

    fn unsigned_high(a: u16, b: u16) -> u16 {
        ((u32::from(a) * u32::from(b)) >> 16) as u16
    }

    let a = (0..32)
        .map(|lane| 0x8001u16.wrapping_add((lane as u16).wrapping_mul(0x1111)))
        .collect::<Vec<_>>();
    let b = (0..32)
        .map(|lane| 0xFFF1u16.wrapping_sub((lane as u16).wrapping_mul(0x0101)))
        .collect::<Vec<_>>();
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    for (opcode, reference) in [
        (0xE5u8, signed_high as fn(u16, u16) -> u16),
        (0xE4, unsigned_high as fn(u16, u16) -> u16),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[2] = packed(&a[..8], upper);
            x86.xmm[1] = packed(&b[..8], 0);
        }
        execute_lifted_x86(&[0x66, 0x0F, opcode, 0xD1], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                lanes(&x86.xmm[2], 8),
                a[..8]
                    .iter()
                    .zip(&b[..8])
                    .map(|(a, b)| reference(*a, *b))
                    .collect::<Vec<_>>(),
            );
            assert!(x86.xmm[2][2..].iter().all(|word| *word == upper));
        }
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[8] = [upper; 16];
        x86.xmm[9] = packed(&a[..16], 0);
        x86.xmm[10] = packed(&b[..16], 0);
    }
    execute_lifted_x86(&[0xC4, 0x41, 0x35, 0xE5, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            lanes(&x86.xmm[8], 16),
            a[..16]
                .iter()
                .zip(&b[..16])
                .map(|(a, b)| signed_high(*a, *b))
                .collect::<Vec<_>>(),
        );
        assert!(x86.xmm[8][4..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[16] = [upper; 16];
        x86.xmm[17] = packed(&a, 0);
        x86.xmm[18] = packed(&b, 0);
        x86.k[1] = 0xA5A5_5A5A;
    }
    execute_lifted_x86(&[0x62, 0xA1, 0x75, 0x41, 0xE4, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let actual = lanes(&x86.xmm[16], 32);
        for lane in 0..32 {
            assert_eq!(
                actual[lane],
                if (0xA5A5_5A5Au64 >> lane) & 1 != 0 {
                    unsigned_high(a[lane], b[lane])
                } else {
                    0xA5A5
                },
            );
        }
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let memory_words = (0..8).map(|lane| lane as u16 + 3).collect::<Vec<_>>();
    let raw = memory_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    memory.write(0xF0, &raw).unwrap();
    ctx.write_vreg(rax, 0xF0);
    ctx.write_vreg(k1, 0xFF);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [0; 16];
        x86.xmm[1] = packed(&a, 0);
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF1, 0x75, 0x49, 0xE5, 0x00], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    ctx.write_vreg(k1, 1 << 8);
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF1, 0x75, 0x49, 0xE5, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }
    ctx.write_vreg(rax, 0xF1);
    let misaligned = execute_lifted_x86(&[0x66, 0x0F, 0xE4, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn vfma_executes_fused_f32_f64_and_sign_controls() {
    let regs = [
        X86Reg::Xmm(0),
        X86Reg::Xmm(1),
        X86Reg::Xmm(2),
        X86Reg::Xmm(3),
    ]
    .map(|reg| VReg::Arch(ArchReg::X86(reg)));
    for (elem, values, expected) in [
        (
            VecElementType::F32,
            [
                f32::to_bits(1.5) as u64,
                f32::to_bits(4.0) as u64,
                f32::to_bits(2.0) as u64,
            ],
            f32::to_bits(-8.0) as u64,
        ),
        (
            VecElementType::F64,
            [f64::to_bits(1.5), f64::to_bits(4.0), f64::to_bits(2.0)],
            f64::to_bits(-8.0),
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0][0] = values[0];
            x86.xmm[1][0] = values[1];
            x86.xmm[2][0] = values[2];
        }
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        builder.push_op(
            0x1000,
            OpKind::VFma {
                dst: regs[3],
                src1: regs[0],
                src2: regs[1],
                acc: regs[2],
                elem,
                lanes: 1,
                negate_product: true,
                negate_acc: true,
            },
        );
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Halt,
        });
        let func = builder.finish();
        let mut memory = FlatMemory::new(0x100);
        assert!(matches!(
            SmirInterpreter::new().execute_block(&mut ctx, &mut memory, &func.blocks[0]),
            BlockResult::Exit(ExitReason::Halt)
        ));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[3][0], expected);
            assert!(x86.xmm[3][1..].iter().all(|word| *word == 0));
        }
    }
}
#[test]
fn reciprocal_estimates_execute_special_cases_and_accuracy_bound() {
    fn packed_f32(bits: &[u32]) -> VecValue {
        let mut out = [0; 16];
        for (lane, value) in bits.iter().copied().enumerate() {
            SmirInterpreter::set_lane(&mut out, lane as u8, 32, u64::from(value));
        }
        out
    }

    let mut ctx = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = packed_f32(&[0, 0x8000_0000, 1, 0x8000_0001]);
        x86.xmm[1] = packed_f32(&[
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            0x7FA1_2345,
            0xFFC5_4321,
        ]);
        x86.xmm[2] = packed_f32(&[
            7.0f32.to_bits(),
            (-11.0f32).to_bits(),
            f32::MAX.to_bits(),
            f32::MIN_POSITIVE.to_bits(),
        ]);
        x86.xmm[3] = packed_f32(&[
            4.0f32.to_bits(),
            (-4.0f32).to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
        ]);
    }
    let regs = (0..8)
        .map(|index| VReg::Arch(ArchReg::X86(X86Reg::Xmm(index))))
        .collect::<Vec<_>>();
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    for (dst, src, op) in [
        (4usize, 0usize, VecUnaryOp::FRecipEstimate),
        (5, 1, VecUnaryOp::FRecipEstimate),
        (6, 2, VecUnaryOp::FRecipEstimate),
        (7, 3, VecUnaryOp::FRsqrtEstimate),
    ] {
        builder.push_op(
            0x1000,
            OpKind::VUnary {
                dst: regs[dst],
                src: regs[src],
                elem: VecElementType::F32,
                lanes: 4,
                op,
            },
        );
    }
    builder.set_terminator(Terminator::Trap {
        kind: TrapKind::Halt,
    });
    let func = builder.finish();
    let mut memory = FlatMemory::new(0x100);
    assert!(matches!(
        SmirInterpreter::new().execute_block(&mut ctx, &mut memory, &func.blocks[0]),
        BlockResult::Exit(ExitReason::Halt)
    ));

    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            (0..4)
                .map(|lane| SmirInterpreter::get_lane(&x86.xmm[4], lane, 32) as u32)
                .collect::<Vec<_>>(),
            [
                f32::INFINITY.to_bits(),
                f32::NEG_INFINITY.to_bits(),
                f32::INFINITY.to_bits(),
                f32::NEG_INFINITY.to_bits(),
            ]
        );
        assert_eq!(
            (0..4)
                .map(|lane| SmirInterpreter::get_lane(&x86.xmm[5], lane, 32) as u32)
                .collect::<Vec<_>>(),
            [0, 0x8000_0000, 0x7FE1_2345, 0xFFC5_4321]
        );
        // Exact binary32 evaluation is a valid deterministic member of the
        // architectural estimate set. Verify the architectural error bound
        // independently in binary64 rather than requiring a hardware bit pattern.
        for (lane, input) in [(0u8, 7.0f64), (1, -11.0)] {
            let actual = f64::from(f32::from_bits(
                SmirInterpreter::get_lane(&x86.xmm[6], lane, 32) as u32,
            ));
            let exact = 1.0f64 / input;
            let relative_error = ((actual - exact) / exact).abs();
            assert!(relative_error <= 1.5 * 2.0f64.powi(-12));
        }
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[6], 2, 32), 0);
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[6], 3, 32),
            u64::from((1.0f32 / f32::MIN_POSITIVE).to_bits())
        );
        assert_eq!(
            (0..4)
                .map(|lane| SmirInterpreter::get_lane(&x86.xmm[7], lane, 32) as u32)
                .collect::<Vec<_>>(),
            [0.5f32.to_bits(), 0xFFC0_0000, 0, 0xFFC0_0000]
        );
    }
}
#[test]
fn lifted_vex_fma3_executes_orders_sign_families_alternation_scalar_and_faults() {
    fn packed_f32(values: &[f32], fill: u64) -> VecValue {
        let mut out = [fill; 16];
        for (lane, value) in values.iter().copied().enumerate() {
            SmirInterpreter::set_lane(&mut out, lane as u8, 32, u64::from(value.to_bits()));
        }
        out
    }

    let old = [1.5, -2.0, 3.25, -4.5, 5.0, -6.25, 7.5, -8.0];
    let vex = [0.5, 1.25, -1.5, 2.0, -2.5, 3.0, -3.5, 4.0];
    let rm = [2.0, -3.0, 4.0, -5.0, 6.0, -7.0, 8.0, -9.0];
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    for opcode in [
        0x96u8, 0x97, 0x98, 0x9A, 0x9C, 0x9E, 0xA6, 0xA7, 0xA8, 0xAA, 0xAC, 0xAE, 0xB6, 0xB7, 0xB8,
        0xBA, 0xBC, 0xBE,
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[2] = packed_f32(&old, 0xA5A5_A5A5_A5A5_A5A5);
            x86.xmm[1] = packed_f32(&vex, 0);
            x86.xmm[3] = packed_f32(&rm, 0);
        }
        execute_lifted_x86(&[0xC4, 0xE2, 0x75, opcode, 0xD3], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            for lane in 0..8u8 {
                let (a, b, c) = match opcode >> 4 {
                    9 => (old[lane as usize], rm[lane as usize], vex[lane as usize]),
                    10 => (vex[lane as usize], old[lane as usize], rm[lane as usize]),
                    11 => (vex[lane as usize], rm[lane as usize], old[lane as usize]),
                    _ => unreachable!(),
                };
                let low = opcode & 0xF;
                let alternating = matches!(low, 6 | 7);
                let negate_product = matches!(low, 0xC | 0xE);
                let negate_acc = if alternating {
                    (lane & 1 == 0) == (low == 6)
                } else {
                    matches!(low, 0xA | 0xE)
                };
                let expected = (if negate_product { -a } else { a })
                    .mul_add(b, if negate_acc { -c } else { c });
                assert_eq!(
                    SmirInterpreter::get_lane(&x86.xmm[2], lane, 32),
                    u64::from(expected.to_bits()),
                    "opcode {opcode:02X}, lane {lane}",
                );
            }
            assert!(x86.xmm[2][4..].iter().all(|word| *word == 0));
        }
    }

    // Scalar FMA replaces only lane zero, preserves the old destination's
    // remaining XMM lanes, and clears state above bit 127.
    let upper = [9.0f32, -10.0, 11.0];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = packed_f32(&[2.0, upper[0], upper[1], upper[2]], u64::MAX);
        x86.xmm[1] = packed_f32(&[3.0], 0);
        x86.xmm[3] = packed_f32(&[5.0], 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x71, 0xB9, 0xD3], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[2], 0, 32),
            17.0f32.to_bits() as u64
        );
        for lane in 1..4u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[2], lane, 32),
                u64::from(upper[(lane - 1) as usize].to_bits())
            );
        }
        assert!(x86.xmm[2][2..].iter().all(|word| *word == 0));
    }

    // A faulting source load occurs before any destination commit.
    let rdi = VReg::Arch(ArchReg::X86(X86Reg::Rdi));
    ctx.write_vreg(rdi, 0x1000);
    let sentinel = [0x6B6B_6B6B_6B6B_6B6B; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(&[0xC4, 0xE2, 0x71, 0x99, 0x17], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[2], sentinel);
    }

    // EVEX packed masking merges or zeroes per lane after the fused result.
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let evex_mask = 0xA55Au64;
    ctx.write_vreg(k1, evex_mask);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = packed_f32(&old, 0);
        x86.xmm[1] = packed_f32(&vex, 0);
        x86.xmm[3] = packed_f32(&rm, 0);
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x75, 0x49, 0x98, 0xD3], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16u8 {
            let expected = if lane < 8 && evex_mask >> lane & 1 != 0 {
                old[lane as usize].mul_add(rm[lane as usize], vex[lane as usize])
            } else if lane < 8 {
                old[lane as usize]
            } else {
                0.0
            };
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[2], lane, 32),
                u64::from(expected.to_bits())
            );
        }
    }

    // A zero EVEX mask suppresses a broadcast source fault and zeroing
    // clears every destination lane. Activating one lane exposes the fault
    // without committing the destination.
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    ctx.write_vreg(rax, 0x1000);
    ctx.write_vreg(k1, 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x75, 0xD9, 0x98, 0x10], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert!(x86.xmm[2].iter().all(|word| *word == 0));
    }
    ctx.write_vreg(k1, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x75, 0xD9, 0x98, 0x10], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[2], sentinel);
    }
}
