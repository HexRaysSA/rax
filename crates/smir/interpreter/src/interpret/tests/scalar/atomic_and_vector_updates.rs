use super::*;

#[test]
fn issue_21_cmpxchg32_match_preserves_rax_high() {
    // EAX(5) == ECX(5) → match: ECX takes EDX (zero-extended), EAX UNCHANGED.
    let (rax, rcx) = run_cmpxchg32(
        0xDEAD_BEEF_0000_0005,
        0xAAAA_0000_0000_0005,
        0xBBBB_0000_0000_0099,
    );
    assert_eq!(
        rax, 0xDEAD_BEEF_0000_0005,
        "RAX upper 32 bits must be preserved on a successful CMPXCHG",
    );
    assert_eq!(
        rcx, 0x0000_0000_0000_0099,
        "ECX takes the source on a match"
    );
}
#[test]
fn issue_21_cmpxchg32_mismatch_preserves_dst_high() {
    // EAX(5) != ECX(7) → mismatch: EAX takes ECX (zero-extended), ECX UNCHANGED.
    let (rax, rcx) = run_cmpxchg32(0x1111_0000_0000_0005, 0xDEAD_BEEF_0000_0007, 0);
    assert_eq!(
        rcx, 0xDEAD_BEEF_0000_0007,
        "destination upper 32 bits must be preserved on a failed CMPXCHG",
    );
    assert_eq!(
        rax, 0x0000_0000_0000_0007,
        "EAX takes the old destination on a mismatch",
    );
}
#[test]
fn cas_pair_failure_has_no_writeback_and_success_is_fault_precise() {
    let addr = VReg::Arch(ArchReg::RiscV(RiscVReg::X(10)));
    let lo = VReg::Arch(ArchReg::RiscV(RiscVReg::X(6)));
    let hi = VReg::Arch(ArchReg::RiscV(RiscVReg::X(7)));
    let new_lo = VReg::Arch(ArchReg::RiscV(RiscVReg::X(8)));
    let new_hi = VReg::Arch(ArchReg::RiscV(RiscVReg::X(9)));
    let success = VReg::Arch(ArchReg::RiscV(RiscVReg::X(11)));
    let old = [0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210u64];
    let replacement = [0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888u64];
    let mut inner = FlatMemory::new(0x100);
    inner.write(0x20, &old[0].to_le_bytes()).unwrap();
    inner.write(0x28, &old[1].to_le_bytes()).unwrap();
    let mut memory = StoreFaultMemory {
        inner,
        stores_before_fault: 0,
    };
    let mut ctx = SmirContext::new_riscv();
    ctx.write_vreg(addr, 0x20);
    ctx.write_vreg(lo, !old[0]);
    ctx.write_vreg(hi, old[1]);
    ctx.write_vreg(new_lo, replacement[0]);
    ctx.write_vreg(new_hi, replacement[1]);
    ctx.write_vreg(success, u64::MAX);
    let op = SmirOp::new(
        OpId(0),
        0x1000,
        OpKind::CasPair {
            dst_lo: lo,
            dst_hi: hi,
            success,
            addr: Address::Direct(addr),
            expected_lo: lo,
            expected_hi: hi,
            new_lo,
            new_hi,
            order: MemoryOrder::SeqCst,
            failure_order: MemoryOrder::Acquire,
        },
    );

    SmirInterpreter::new()
        .execute_op(&mut ctx, &mut memory, &op)
        .expect("comparison failure must not attempt a write");
    assert_eq!([ctx.read_vreg(lo), ctx.read_vreg(hi)], old);
    assert_eq!(ctx.read_vreg(success), 0);

    ctx.write_vreg(success, u64::MAX);
    let error = SmirInterpreter::new()
        .execute_op(&mut ctx, &mut memory, &op)
        .expect_err("successful comparison must surface the store fault");
    assert!(matches!(error, MemoryError::PageFault { write: true, .. }));
    assert_eq!([ctx.read_vreg(lo), ctx.read_vreg(hi)], old);
    assert_eq!(ctx.read_vreg(success), u64::MAX);
    let mut bytes = [0u8; 16];
    memory.inner.read(0x20, &mut bytes).unwrap();
    assert_eq!(bytes[..8], old[0].to_le_bytes());
    assert_eq!(bytes[8..], old[1].to_le_bytes());
}
#[test]
fn lifted_vtestps_vtestpd_execute_sign_only_truth_table_and_faults() {
    fn vector(signs: u8, elem_bytes: usize, lanes: usize) -> VecValue {
        let mut raw = [0u8; 128];
        for lane in 0..lanes {
            let chunk = &mut raw[lane * elem_bytes..(lane + 1) * elem_bytes];
            chunk.fill(0x7F);
            if signs & (1 << lane) != 0 {
                chunk[elem_bytes - 1] |= 0x80;
            }
        }
        let mut value = [0u64; 16];
        for (word, chunk) in value.iter_mut().zip(raw.chunks_exact(8)) {
            *word = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        value
    }

    fn expected(before: u64, first: u8, second: u8, lanes: usize) -> u64 {
        let lanes_mask = ((1u16 << lanes) - 1) as u8;
        let zf = first & second & lanes_mask == 0;
        let cf = (!first) & second & lanes_mask == 0;
        (before & !0x8D5) | u64::from(cf) | (u64::from(zf) << 6)
    }

    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x80);
    for (first, second) in [(0, 0), (0xF, 0xF), (0, 0xF), (0x5, 0xF)] {
        let first_state = vector(first, 4, 4);
        let second_state = vector(second, 4, 4);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[2] = first_state;
            x86.xmm[1] = second_state;
        }
        ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
        ctx.flags.lazy = None;
        assert!(matches!(
            execute_lifted_x86(&[0xC4, 0xE2, 0x79, 0x0E, 0xD1], &mut ctx, &mut memory,),
            BlockResult::Exit(ExitReason::Halt)
        ));
        ctx.flags.materialize_all();
        assert_eq!(
            ctx.flags.materialized.to_rflags(),
            expected(flags_before, first, second, 4),
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[2], first_state);
            assert_eq!(x86.xmm[1], second_state);
        }
    }

    let first = vector(0x5, 8, 4);
    let second = vector(0xC, 8, 4);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[10] = first;
        x86.xmm[9] = second;
    }
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;
    execute_lifted_x86(&[0xC4, 0x42, 0x7D, 0x0F, 0xD1], &mut ctx, &mut memory);
    ctx.flags.materialize_all();
    assert_eq!(
        ctx.flags.materialized.to_rflags(),
        expected(flags_before, 0x5, 0xC, 4),
    );

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let memory_source = vector(0xA5, 4, 8);
    let memory_bytes = memory_source
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .take(32)
        .collect::<Vec<_>>();
    memory.write(0x21, &memory_bytes).unwrap();
    ctx.write_vreg(rax, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = vector(0x3C, 4, 8);
    }
    assert!(matches!(
        execute_lifted_x86(&[0xC4, 0xE2, 0x7D, 0x0E, 0x58, 0x20], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));

    ctx.write_vreg(rax, 0x70);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;
    let fault = execute_lifted_x86(&[0xC4, 0xE2, 0x7D, 0x0E, 0x58, 0x20], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_phminposuw_executes_unsigned_ties_aliases_alignment_and_faults() {
    fn packed_words(values: &[u16], fill: u64) -> VecValue {
        let mut out = [fill; 16];
        out[0] = 0;
        out[1] = 0;
        for (lane, value) in values.iter().copied().enumerate() {
            out[lane / 4] |= u64::from(value) << ((lane % 4) * 16);
        }
        out
    }
    fn expected(values: &[u16; 8]) -> u64 {
        let (index, minimum) = values
            .iter()
            .copied()
            .enumerate()
            .min_by_key(|(_, value)| *value)
            .unwrap();
        u64::from(minimum) | ((index as u64) << 16)
    }

    let ties: [u16; 8] = [500, 0x8000, 7, 7, 0xFFFF, 7, 8, 7];
    let lane7: [u16; 8] = [0xFFFF, 900, 800, 700, 600, 500, 400, 0];
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    let tie_bytes = ties
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let lane7_bytes = lane7
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    memory.write(0x100, &tie_bytes).unwrap();
    memory.write(0x121, &lane7_bytes).unwrap();
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Equal minima retain the first index, unsigned 0x8000/0xFFFF remain
    // greater than 7, and legacy form preserves state above bit 127.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [upper; 16];
        x86.xmm[2] = packed_words(&ties, 0);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x41, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], expected(&ties));
        assert_eq!(x86.xmm[1][1], 0);
        assert!(x86.xmm[1][2..].iter().all(|word| *word == upper));
    }

    // Source/destination aliasing must capture every input word before the
    // architectural write, including a minimum in the final lane.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = packed_words(&lane7, upper);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x41, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0][0], expected(&lane7));
        assert_eq!(x86.xmm[0][1], 0);
        assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
    }

    // VEX high-register form zeros all state above bit 127.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[10] = packed_words(&ties, 0);
    }
    execute_lifted_x86(&[0xC4, 0x42, 0x79, 0x41, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[9][0], expected(&ties));
        assert!(x86.xmm[9][1..].iter().all(|word| *word == 0));
    }

    // The VEX memory form explicitly accepts an unaligned m128.
    ctx.write_vreg(rax, 0x121);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
    }
    execute_lifted_x86(&[0xC4, 0x62, 0x79, 0x41, 0x48, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[9][0], expected(&lane7));
        assert!(x86.xmm[9][1..].iter().all(|word| *word == 0));
    }

    // The same misalignment is a legacy #GP(0), preceding both the load and
    // any destination or flag modification.
    ctx.write_vreg(rax, 0x121);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
    }
    let misaligned =
        execute_lifted_x86(&[0x66, 0x44, 0x0F, 0x38, 0x41, 0x08], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[9], sentinel);
    }

    // An unaligned-capable VEX access still faults atomically when the full
    // 16-byte memory operand is unavailable.
    ctx.write_vreg(rax, 0x3F8);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
    }
    let fault = execute_lifted_x86(&[0xC4, 0x62, 0x79, 0x41, 0x08], &mut ctx, &mut memory);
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
fn lifted_0f3a_inserts_execute_merges_masks_aliases_tuples_faults_and_flags() {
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

    let merge = (0..16)
        .map(|lane| (lane * 17 + 3) as u8)
        .collect::<Vec<_>>();
    let second = (0..16)
        .map(|lane| (0xF1u16.wrapping_sub((lane * 11) as u16)) as u8)
        .collect::<Vec<_>>();
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let r8 = VReg::Arch(ArchReg::X86(X86Reg::R8));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Legacy PINSRB reads the low byte of r32, masks the immediate to four
    // bits, replaces only lane 15, and preserves state above bit 127.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vector(&merge, upper);
    }
    ctx.write_vreg(r8, 0xDEAD_BEEF_0123_45E7);
    execute_lifted_x86(
        &[0x66, 0x45, 0x0F, 0x3A, 0x20, 0xC8, 0x1F],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let mut expected = merge.clone();
        expected[15] = 0xE7;
        assert_eq!(bytes(&x86.xmm[9], 16), expected);
        assert!(x86.xmm[9][2..].iter().all(|word| *word == upper));
    }

    // The older map-0F PINSRW form has reversed ModR/M operand direction,
    // masks its selector to three bits, and has the same legacy upper rule.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vector(&merge, upper);
    }
    ctx.write_vreg(r8, 0xDEAD_BEEF_0123_A1B2);
    execute_lifted_x86(&[0x66, 0x45, 0x0F, 0xC4, 0xC8, 0x0F], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let mut expected = merge.clone();
        expected[14..16].copy_from_slice(&0xA1B2u16.to_le_bytes());
        assert_eq!(bytes(&x86.xmm[9], 16), expected);
        assert!(x86.xmm[9][2..].iter().all(|word| *word == upper));
    }

    // EVEX map-0F PINSRW uses Tuple1 Scalar disp8*2, high vector registers,
    // and clears all state above bit 127.
    memory.write(0x192, &0xC3D4u16.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x180);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.xmm[18] = vector(&second, upper);
    }
    execute_lifted_x86(
        &[0x62, 0xE1, 0x6D, 0x00, 0xC4, 0x48, 0x09, 0x0F],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let mut expected = second.clone();
        expected[14..16].copy_from_slice(&0xC3D4u16.to_le_bytes());
        assert_eq!(bytes(&x86.xmm[17], 16), expected);
        assert!(x86.xmm[17][2..].iter().all(|word| *word == 0));
    }

    // VEX memory insertion is unaligned-capable, reads exactly four bytes,
    // merges from xmm10, and zeros all state above bit 127.
    let dword = 0x8877_6655u32;
    memory.write(0x115, &dword.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[10] = vector(&merge, upper);
    }
    execute_lifted_x86(
        &[0xC4, 0x63, 0x29, 0x22, 0x48, 0x14, 0x07],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let mut expected = merge.clone();
        expected[12..16].copy_from_slice(&dword.to_le_bytes());
        assert_eq!(bytes(&x86.xmm[9], 16), expected);
        assert!(x86.xmm[9][2..].iter().all(|word| *word == 0));
    }

    // EVEX high-register qword insertion merges xmm18 into xmm17 and reads
    // the old GPR value before zeroing the destination's upper state.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.xmm[18] = vector(&merge, upper);
    }
    ctx.write_vreg(r8, 0x0123_4567_89AB_CDEF);
    execute_lifted_x86(
        &[0x62, 0xC3, 0xED, 0x00, 0x22, 0xC8, 0x01],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let mut expected = merge.clone();
        expected[8..16].copy_from_slice(&0x0123_4567_89AB_CDEFu64.to_le_bytes());
        assert_eq!(bytes(&x86.xmm[17], 16), expected);
        assert!(x86.xmm[17][2..].iter().all(|word| *word == 0));
    }

    // Full self-aliasing must snapshot the selected source lane and all
    // merge lanes before the destination write. ZMask then clears lanes 1/3.
    for insn in [
        &[0x66, 0x45, 0x0F, 0x3A, 0x21, 0xC9, 0x6A][..],
        &[0xC4, 0x43, 0x31, 0x21, 0xC9, 0x6A][..],
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[9] = vector(&merge, upper);
        }
        execute_lifted_x86(insn, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            let mut expected = vec![0u8; 16];
            expected[0..4].copy_from_slice(&merge[0..4]);
            expected[8..12].copy_from_slice(&merge[4..8]);
            assert_eq!(bytes(&x86.xmm[9], 16), expected);
            let expected_upper = if insn[0] == 0x66 { upper } else { 0 };
            assert!(x86.xmm[9][2..].iter().all(|word| *word == expected_upper));
        }
    }

    // Memory INSERTPS ignores Count_S=3. EVEX Tuple1 Scalar disp8 scales
    // by 4, so disp8=5 reads base+20 and inserts that dword into lane 2.
    let inserted = 0xA1B2_C3D4u32;
    memory.write(0x194, &inserted.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x180);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.xmm[18] = vector(&second, upper);
    }
    execute_lifted_x86(
        &[0x62, 0xE3, 0x6D, 0x00, 0x21, 0x48, 0x05, 0xE0],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let mut expected = second.clone();
        expected[8..12].copy_from_slice(&inserted.to_le_bytes());
        assert_eq!(bytes(&x86.xmm[17], 16), expected);
        assert!(x86.xmm[17][2..].iter().all(|word| *word == 0));
    }

    // A scalar source load fault precedes every architectural destination
    // write, including VEX/EVEX upper-state clearing.
    ctx.write_vreg(rax, 0x3FE);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = sentinel;
        x86.xmm[10] = vector(&merge, upper);
    }
    let fault = execute_lifted_x86(&[0xC4, 0x63, 0x29, 0x22, 0x08, 0x03], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[9], sentinel);
    }

    ctx.write_vreg(rax, 0x3FF);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.xmm[18] = vector(&second, upper);
    }
    let fault = execute_lifted_x86(
        &[0x62, 0xC1, 0x6D, 0x00, 0xC4, 0x08, 0x07],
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
fn x86_dot_product_softfloat_core_matches_ieee_nearest_and_directed_edges() {
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    let mut next = || {
        state = state
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0xBF58_476D_1CE4_E5B9);
        state
    };

    // For finite normal inputs the host's individual IEEE operation is an
    // independent nearest-even oracle. Products/additions are never fused.
    for _ in 0..20_000 {
        let a = next() as u32;
        let b = next() as u32;
        let a_exp = a & 0x7F80_0000;
        let b_exp = b & 0x7F80_0000;
        if a_exp == 0 || a_exp == 0x7F80_0000 || b_exp == 0 || b_exp == 0x7F80_0000 {
            continue;
        }
        let multiply = SmirInterpreter::x86_simd_fp_mul(
            u64::from(a),
            u64::from(b),
            X86_SIMD_F32,
            FpRoundMode::RoundNearest,
            0x1F80,
        );
        let add = SmirInterpreter::x86_simd_fp_add(
            u64::from(a),
            u64::from(b),
            X86_SIMD_F32,
            FpRoundMode::RoundNearest,
            0x1F80,
        );
        assert_eq!(
            multiply.bits as u32,
            (f32::from_bits(a) * f32::from_bits(b)).to_bits()
        );
        assert_eq!(
            add.bits as u32,
            (f32::from_bits(a) + f32::from_bits(b)).to_bits()
        );
    }

    for _ in 0..20_000 {
        let a = next();
        let b = next();
        let a_exp = a & 0x7FF0_0000_0000_0000;
        let b_exp = b & 0x7FF0_0000_0000_0000;
        if a_exp == 0
            || a_exp == 0x7FF0_0000_0000_0000
            || b_exp == 0
            || b_exp == 0x7FF0_0000_0000_0000
        {
            continue;
        }
        let multiply =
            SmirInterpreter::x86_simd_fp_mul(a, b, X86_SIMD_F64, FpRoundMode::RoundNearest, 0x1F80);
        let add =
            SmirInterpreter::x86_simd_fp_add(a, b, X86_SIMD_F64, FpRoundMode::RoundNearest, 0x1F80);
        assert_eq!(
            multiply.bits,
            (f64::from_bits(a) * f64::from_bits(b)).to_bits()
        );
        assert_eq!(add.bits, (f64::from_bits(a) + f64::from_bits(b)).to_bits());
    }

    for (format, one, half_ulp, next_up) in [
        (
            X86_SIMD_F32,
            u64::from(0x3F80_0000u32),
            u64::from(0x3380_0000u32),
            u64::from(0x3F80_0001u32),
        ),
        (
            X86_SIMD_F64,
            0x3FF0_0000_0000_0000,
            0x3CA0_0000_0000_0000,
            0x3FF0_0000_0000_0001,
        ),
    ] {
        for (mode, expected) in [
            (FpRoundMode::RoundNearest, one),
            (FpRoundMode::RoundTowardZero, one),
            (FpRoundMode::RoundDown, one),
            (FpRoundMode::RoundUp, next_up),
        ] {
            let result = SmirInterpreter::x86_simd_fp_add(one, half_ulp, format, mode, 0x1F80);
            assert_eq!(result.bits, expected);
            assert_ne!(result.status & (1 << 5), 0);
        }
    }
}
#[test]
fn lifted_vzero_execute_maxvl_register_limits_and_preserve_flags() {
    fn seeded(register: u64) -> VecValue {
        let mut value = [0; 16];
        for (lane, word) in value.iter_mut().enumerate() {
            *word = (register << 56) | lane as u64 + 1;
        }
        value
    }

    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(1);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for index in 0..32 {
            x86.xmm[index] = seeded(index as u64);
        }
    }

    assert!(matches!(
        execute_lifted_x86(&[0xC5, 0xF8, 0x77], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for index in 0..16 {
            assert_eq!(&x86.xmm[index][..2], &seeded(index as u64)[..2]);
            assert_eq!(&x86.xmm[index][2..], &[0; 14]);
        }
        for index in 16..32 {
            assert_eq!(x86.xmm[index], seeded(index as u64));
        }
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for index in 0..32 {
            x86.xmm[index] = seeded(index as u64 + 32);
        }
    }
    assert!(matches!(
        execute_lifted_x86(&[0xC5, 0xFC, 0x77], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for index in 0..16 {
            assert_eq!(x86.xmm[index], [0; 16]);
        }
        for index in 16..32 {
            assert_eq!(x86.xmm[index], seeded(index as u64 + 32));
        }
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
