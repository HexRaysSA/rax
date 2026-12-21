use super::*;

#[test]
fn executes_evex_mask_vector_conversions_all_elements_widths_and_high_registers() {
    let cases = [
        (
            &[0x62, 0xF2, 0x7E, 0x08, 0x28, 0xD1][..],
            true,
            8u32,
            16u8,
            2usize,
            1usize,
        ),
        (
            &[0x62, 0xF2, 0xFE, 0x28, 0x28, 0xE3][..],
            true,
            16,
            16,
            4,
            3,
        ),
        (
            &[0x62, 0xE2, 0x7E, 0x48, 0x38, 0xD2][..],
            true,
            32,
            16,
            18,
            2,
        ),
        (&[0x62, 0xF2, 0xFE, 0x08, 0x38, 0xD9][..], true, 64, 2, 3, 1),
        (
            &[0x62, 0xF2, 0x7E, 0x08, 0x29, 0xCA][..],
            false,
            8,
            16,
            2,
            1,
        ),
        (
            &[0x62, 0xF2, 0xFE, 0x28, 0x29, 0xDC][..],
            false,
            16,
            16,
            4,
            3,
        ),
        (
            &[0x62, 0xB2, 0x7E, 0x48, 0x39, 0xD2][..],
            false,
            32,
            16,
            18,
            2,
        ),
        (
            &[0x62, 0xF2, 0xFE, 0x08, 0x39, 0xCB][..],
            false,
            64,
            2,
            3,
            1,
        ),
    ];
    for (bytes, mask_to_vector, bits, lanes, vector_reg, mask_reg) in cases {
        let pattern = 0xA5A5_5AA5_F00F_9669u64;
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            if mask_to_vector {
                x86.k[mask_reg] = pattern;
                x86.xmm[vector_reg] = [u64::MAX; 16];
            } else {
                let mut source = [0u64; 16];
                for lane in 0..lanes {
                    let value = if pattern & (1u64 << lane) != 0 {
                        1u64 << (bits - 1)
                    } else {
                        (1u64 << (bits - 1)) - 1
                    };
                    SmirInterpreter::set_lane(&mut source, lane, bits, value);
                }
                x86.xmm[vector_reg] = source;
                x86.k[mask_reg] = u64::MAX;
            }
        }
        let mut memory = FlatMemory::new(0x100);
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            let lane_mask = if lanes == 64 {
                u64::MAX
            } else {
                (1u64 << lanes) - 1
            };
            if mask_to_vector {
                let elem_mask = if bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
                let mut expected = [0u64; 16];
                for lane in 0..lanes {
                    SmirInterpreter::set_lane(
                        &mut expected,
                        lane,
                        bits,
                        if pattern & (1u64 << lane) != 0 {
                            elem_mask
                        } else {
                            0
                        },
                    );
                }
                assert_eq!(x86.xmm[vector_reg], expected);
            } else {
                assert_eq!(x86.k[mask_reg], pattern & lane_mask);
            }
        }
    }
}
#[test]
fn lifted_legacy_vex_evex_movd_movq_execute_zeroing_widths_and_faults_exactly() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    let r8 = VReg::Arch(ArchReg::X86(X86Reg::R8));
    let flags_before = 0xCD7;
    let legacy_old = [0xA5A5_A5A5_A5A5_A5A5u64; 16];
    let mut memory = FlatMemory::new(0x400);
    let mut ctx = SmirContext::new_x86_64();
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Prefix-free MOVD/MOVQ address MMX state. MOVD zero-extends its
    // 32-bit source, enters MMX state, and preserves x87 TOP.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = u64::MAX;
        x86.x87.tag_word = 0xFFFF;
        x86.x87.status_word = 5 << 11;
    }
    ctx.write_vreg(rcx, 0x1122_3344_5566_7788);
    execute_lifted_x86(&[0x0F, 0x6E, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0x0000_0000_5566_7788);
        assert_eq!(x86.x87.tag_word, 0);
        assert_eq!(x86.x87.status_word & 0x3800, 5 << 11);
    }

    // REX.W MOVQ transfers all 64 bits from memory.
    memory
        .write(0x40, &0xFEDC_BA98_7654_3210u64.to_le_bytes())
        .unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0;
        x86.x87.tag_word = 0xFFFF;
    }
    ctx.write_vreg(rax, 0x40);
    execute_lifted_x86(&[0x48, 0x0F, 0x6E, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0xFEDC_BA98_7654_3210);
        assert_eq!(x86.x87.tag_word, 0);
    }

    // MMX MOVD to a GPR performs the architectural 32-bit zero-extension.
    ctx.write_vreg(rcx, u64::MAX);
    execute_lifted_x86(&[0x0F, 0x7E, 0xC1], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rcx), 0x7654_3210);

    // Faulting MMX loads and stores do not enter MMX state or mutate MMX
    // data, because the explicit state transition follows memory access.
    let mm_fault_sentinel = 0xA5A5_5A5A_C3C3_3C3C;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = mm_fault_sentinel;
        x86.x87.tag_word = 0xFFFF;
    }
    ctx.write_vreg(rax, 0x1000);
    let load_exit = execute_lifted_x86(&[0x48, 0x0F, 0x6E, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        load_exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], mm_fault_sentinel);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
    }
    let store_exit = execute_lifted_x86(&[0x48, 0x0F, 0x7E, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        store_exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: true, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], mm_fault_sentinel);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
    }

    // Legacy MOVD clears bits 127:32 but preserves the shared backing state
    // above bit 127.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = legacy_old;
    }
    ctx.write_vreg(rcx, 0x1122_3344_5566_7788);
    execute_lifted_x86(&[0x66, 0x0F, 0x6E, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0][0], 0x0000_0000_5566_7788);
        assert_eq!(x86.xmm[0][1], 0);
        assert_eq!(&x86.xmm[0][2..], &legacy_old[2..]);
    }

    // Legacy MOVQ has the same upper-state rule and reads exactly 8 bytes.
    memory
        .write(0x80, &0x0123_4567_89AB_CDEFu64.to_le_bytes())
        .unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = legacy_old;
    }
    ctx.write_vreg(rax, 0x80);
    execute_lifted_x86(&[0x66, 0x48, 0x0F, 0x6E, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0][0], 0x0123_4567_89AB_CDEF);
        assert_eq!(x86.xmm[0][1], 0);
        assert_eq!(&x86.xmm[0][2..], &legacy_old[2..]);
    }

    // VEX MOVD and EVEX MOVQ zero all state above the scalar result.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [u64::MAX; 16];
    }
    ctx.write_vreg(rcx, 0xFFFF_FFFF_CAFE_BABE);
    execute_lifted_x86(&[0xC5, 0xF9, 0x6E, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0][0], 0xCAFE_BABE);
        assert!(x86.xmm[0][1..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = [u64::MAX; 16];
    }
    ctx.write_vreg(r8, 0xDEAD_BEEF_0123_4567);
    execute_lifted_x86(&[0x62, 0xC1, 0xFD, 0x08, 0x6E, 0xC8], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[17][0], 0xDEAD_BEEF_0123_4567);
        assert!(x86.xmm[17][1..].iter().all(|word| *word == 0));
    }

    // MOVD to a GPR is a 32-bit write and therefore zero-extends RCX.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0][0] = 0x1122_3344_89AB_CDEF;
    }
    ctx.write_vreg(rcx, u64::MAX);
    execute_lifted_x86(&[0x66, 0x0F, 0x7E, 0xC1], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rcx), 0x89AB_CDEF);

    // MOVQ to memory writes exactly the low qword.
    ctx.write_vreg(rax, 0x100);
    execute_lifted_x86(&[0x66, 0x48, 0x0F, 0x7E, 0x00], &mut ctx, &mut memory);
    let mut qword = [0u8; 8];
    memory.read(0x100, &mut qword).unwrap();
    assert_eq!(u64::from_le_bytes(qword), 0x1122_3344_89AB_CDEF);

    // EVEX disp8*N uses N=8 for VMOVQ.
    memory
        .write(0x180, &0x8877_6655_4433_2211u64.to_le_bytes())
        .unwrap();
    ctx.write_vreg(rax, 0x100);
    execute_lifted_x86(
        &[0x62, 0xF1, 0xFD, 0x08, 0x6E, 0x40, 0x10],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0][0], 0x8877_6655_4433_2211);
        assert!(x86.xmm[0][1..].iter().all(|word| *word == 0));
    }

    // VMOVW reads only the low word of a GPR and clears all remaining
    // architectural vector state, including state above bit 127.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = [u64::MAX; 16];
    }
    ctx.write_vreg(r8, 0xDEAD_BEEF_CAFE_A1B2);
    execute_lifted_x86(&[0x62, 0xC5, 0x7D, 0x08, 0x6E, 0xC8], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[17][0], 0xA1B2);
        assert!(x86.xmm[17][1..].iter().all(|word| *word == 0));
    }

    // The reverse register form writes a zero-extended 32-bit GPR result.
    ctx.write_vreg(r8, u64::MAX);
    execute_lifted_x86(&[0x62, 0xC5, 0xFD, 0x08, 0x7E, 0xC8], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(r8), 0xA1B2);

    // Type E9NF scalar memory tuples scale disp8 by 2 and transfer exactly
    // one word in either direction.
    memory.write(0x1FE, &0x5AA5u16.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x100);
    execute_lifted_x86(
        &[0x62, 0xF5, 0x7D, 0x08, 0x6E, 0x48, 0x7F],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x5AA5);
        assert!(x86.xmm[1][1..].iter().all(|word| *word == 0));
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1][0] = 0x0123_4567_89AB_CDEF;
    }
    execute_lifted_x86(
        &[0x62, 0xF5, 0x7D, 0x08, 0x7E, 0x48, 0x7F],
        &mut ctx,
        &mut memory,
    );
    let mut word = [0u8; 2];
    memory.read(0x1FE, &mut word).unwrap();
    assert_eq!(u16::from_le_bytes(word), 0xCDEF);

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);

    // A load fault occurs before any architectural vector write.
    let fault_sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = fault_sentinel;
    }
    ctx.write_vreg(rax, 0x1000);
    let exit = execute_lifted_x86(&[0xC5, 0xF9, 0x6E, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], fault_sentinel);
    }

    // A faulting VMOVW load likewise precedes every architectural vector
    // write despite the expanded zero-and-insert representation.
    let word_fault_sentinel = [0x5A5A_A5A5_5A5A_A5A5u64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = word_fault_sentinel;
    }
    let exit = execute_lifted_x86(&[0x62, 0xF5, 0x7D, 0x08, 0x6E, 0x08], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], word_fault_sentinel);
    }
}
#[test]
fn lifted_evex_immediate_integer_compares_execute_predicates_masks_and_fault_suppression() {
    fn packed(values: &[u64], elem_bytes: usize) -> VecValue {
        let mut bytes = Vec::with_capacity(values.len() * elem_bytes);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes()[..elem_bytes]);
        }
        vec_from_bytes(&bytes)
    }

    fn signed_value(value: u64, bits: u32) -> i64 {
        let shift = 64 - bits;
        ((value << shift) as i64) >> shift
    }

    fn predicate(predicate: u8, lhs: u64, rhs: u64, bits: u32, signed: bool) -> bool {
        let relation = if signed {
            signed_value(lhs, bits).cmp(&signed_value(rhs, bits))
        } else {
            lhs.cmp(&rhs)
        };
        match predicate & 7 {
            0 => relation.is_eq(),
            1 => relation.is_lt(),
            2 => !relation.is_gt(),
            3 => false,
            4 => !relation.is_eq(),
            5 => !relation.is_lt(),
            6 => relation.is_gt(),
            7 => true,
            _ => unreachable!(),
        }
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k3 = VReg::Arch(ArchReg::X86(X86Reg::K(3)));
    let k4 = VReg::Arch(ArchReg::X86(X86Reg::K(4)));
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Signed and unsigned dword forms execute all predicates. High imm8
    // bits are ignored, so the second pass also probes imm8[7:3].
    let lhs = (0..16)
        .map(|lane| [0, 0x8000_0000, 7, 5][lane % 4])
        .collect::<Vec<_>>();
    let rhs = (0..16)
        .map(|lane| [0, 1, 3, 5][lane % 4])
        .collect::<Vec<_>>();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = packed(&lhs, 4);
        x86.xmm[2] = packed(&rhs, 4);
    }
    for (opcode, signed) in [(0x1F, true), (0x1E, false)] {
        for low_predicate in 0u8..8 {
            for immediate in [low_predicate, low_predicate | 0xF8] {
                ctx.write_vreg(k3, u64::MAX);
                execute_lifted_x86(
                    &[0x62, 0xF3, 0x75, 0x48, opcode, 0xDA, immediate],
                    &mut ctx,
                    &mut memory,
                );
                let expected =
                    lhs.iter()
                        .zip(&rhs)
                        .enumerate()
                        .fold(0u64, |mask, (lane, (&a, &b))| {
                            mask | (u64::from(predicate(immediate, a, b, 32, signed)) << lane)
                        });
                assert_eq!(
                    ctx.read_vreg(k3),
                    expected,
                    "opcode {opcode:02X}, predicate {immediate:02X}",
                );
            }
        }
    }

    // Every B/W/D/Q signed form orders the element sign bit below zero;
    // every unsigned counterpart orders the identical bits above zero.
    for (opcode, w, elem_bytes, signed) in [
        (0x3F, false, 1usize, true),
        (0x3E, false, 1, false),
        (0x3F, true, 2, true),
        (0x3E, true, 2, false),
        (0x1F, false, 4, true),
        (0x1E, false, 4, false),
        (0x1F, true, 8, true),
        (0x1E, true, 8, false),
    ] {
        let lanes = 16 / elem_bytes;
        let sign_bit = 1u64 << (elem_bytes * 8 - 1);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[1] = packed(&vec![sign_bit; lanes], elem_bytes);
            x86.xmm[2] = packed(&vec![0; lanes], elem_bytes);
        }
        let p1 = if w { 0xF5 } else { 0x75 };
        execute_lifted_x86(
            &[0x62, 0xF3, p1, 0x08, opcode, 0xDA, 0x01],
            &mut ctx,
            &mut memory,
        );
        let lane_mask = (1u64 << lanes) - 1;
        assert_eq!(
            ctx.read_vreg(k3),
            if signed { lane_mask } else { 0 },
            "opcode {opcode:02X}, W={w}",
        );
    }

    // High ZMM sources and an input writemask produce a zeroing-only K3
    // result. The destination is committed only after both sources exist.
    let high_lhs = (0..16)
        .map(|lane| if lane % 3 == 0 { 20 } else { lane as u64 })
        .collect::<Vec<_>>();
    let high_rhs = vec![10; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = packed(&high_lhs, 4);
        x86.xmm[18] = packed(&high_rhs, 4);
    }
    ctx.write_vreg(k4, 0xA55A);
    execute_lifted_x86(
        &[0x62, 0xB3, 0x75, 0x44, 0x1E, 0xDA, 0x06],
        &mut ctx,
        &mut memory,
    );
    let raw = high_lhs
        .iter()
        .zip(&high_rhs)
        .enumerate()
        .fold(0u64, |mask, (lane, (&a, &b))| {
            mask | (u64::from(a > b) << lane)
        });
    assert_eq!(ctx.read_vreg(k3), raw & 0xA55A);

    // Broadcast disp8*N uses N=4. Only active lanes access the scalar and
    // inactive destination bits are zero, including bits above KL.
    memory.write(0x104, &0u32.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x100);
    let broadcast_lhs = (0..16)
        .map(|lane| if lane % 2 == 0 { u32::MAX as u64 } else { 1 })
        .collect::<Vec<_>>();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = packed(&broadcast_lhs, 4);
    }
    ctx.write_vreg(k4, 0x5555);
    execute_lifted_x86(
        &[0x62, 0xF3, 0x75, 0x5C, 0x1F, 0x58, 0x01, 0x01],
        &mut ctx,
        &mut memory,
    );
    assert_eq!(ctx.read_vreg(k3), 0x5555);

    // Full-vector disp8*N uses N=64. TRUE still performs each active load
    // and writes exactly the input writemask.
    memory.write(0x140, &[0xA5; 64]).unwrap();
    ctx.write_vreg(rax, 0x100);
    ctx.write_vreg(k4, 0x8421);
    execute_lifted_x86(
        &[0x62, 0xF3, 0x75, 0x4C, 0x1F, 0x58, 0x01, 0x07],
        &mut ctx,
        &mut memory,
    );
    assert_eq!(ctx.read_vreg(k3), 0x8421);

    // An all-zero writemask suppresses every E4 memory access, including
    // a TRUE predicate. Activating one lane exposes the fault and leaves
    // the complete destination unchanged.
    ctx.write_vreg(rax, 0x1000);
    ctx.write_vreg(k4, 0);
    ctx.write_vreg(k3, u64::MAX);
    let suppressed = execute_lifted_x86(
        &[0x62, 0xF3, 0x75, 0x4C, 0x1F, 0x18, 0x07],
        &mut ctx,
        &mut memory,
    );
    assert!(!matches!(
        suppressed,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    assert_eq!(ctx.read_vreg(k3), 0);

    ctx.write_vreg(k4, 1);
    ctx.write_vreg(k3, 0xDEAD_BEEF);
    let exposed = execute_lifted_x86(
        &[0x62, 0xF3, 0x75, 0x4C, 0x1F, 0x18, 0x07],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        exposed,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    assert_eq!(ctx.read_vreg(k3), 0xDEAD_BEEF);

    // FALSE is not permission to elide an unmasked memory operand.
    ctx.write_vreg(k3, 0xC0DE_CAFE);
    let false_fault = execute_lifted_x86(
        &[0x62, 0xF3, 0x75, 0x48, 0x1F, 0x18, 0x03],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        false_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    assert_eq!(ctx.read_vreg(k3), 0xC0DE_CAFE);

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_evex_chunk_extract_insert_execute_masks_aliases_tuples_and_e6nf_faults() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k2 = VReg::Arch(ArchReg::X86(X86Reg::K(2)));
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // A high-register 128-bit extract selects imm8[1:0], applies zeroing
    // masking at dword granularity, and clears all backing state above XMM.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..16u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[18], lane, 32, 0x1000 + u64::from(lane));
        }
        x86.xmm[17] = [u64::MAX; 16];
        x86.k[3] = 0b1010;
    }
    execute_lifted_x86(
        &[0x62, 0xA3, 0x7D, 0xCB, 0x19, 0xD1, 0x03],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..4u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[17], lane, 32),
                if 0b1010 & (1u64 << lane) != 0 {
                    0x1000 + u64::from(12 + lane)
                } else {
                    0
                }
            );
        }
        assert!(x86.xmm[17][2..].iter().all(|word| *word == 0));
    }

    // Insert captures both high-register inputs before committing an
    // aliased destination and applies the writemask after chunk assembly.
    let insert_mask = 0xA55Au64;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..16u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[18], lane, 32, 0x2000 + u64::from(lane));
        }
        for lane in 0..4u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[19], lane, 32, 0x3000 + u64::from(lane));
        }
        x86.xmm[17] = [u64::MAX; 16];
        x86.k[3] = insert_mask;
    }
    execute_lifted_x86(
        &[0x62, 0xA3, 0x6D, 0xC3, 0x18, 0xCB, 0x02],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16u8 {
            let raw = if (8..12).contains(&lane) {
                0x3000 + u64::from(lane - 8)
            } else {
                0x2000 + u64::from(lane)
            };
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[17], lane, 32),
                if insert_mask & (1u64 << lane) != 0 {
                    raw
                } else {
                    0
                }
            );
        }
    }

    // Masked extract-to-memory uses Tuple4 scaling (disp8*16), preserves
    // inactive dwords, and selects the upper half of the YMM source.
    let old_dwords = [0xAAAA_0000u32, 0xBBBB_0001, 0xCCCC_0002, 0xDDDD_0003];
    for (lane, value) in old_dwords.into_iter().enumerate() {
        memory
            .write(0x120 + lane as u64 * 4, &value.to_le_bytes())
            .unwrap();
    }
    ctx.write_vreg(rax, 0x100);
    ctx.write_vreg(k2, 0b0101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..8u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[3], lane, 32, 0x4000 + u64::from(lane));
        }
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x2A, 0x39, 0x58, 0x02, 0x01],
        &mut ctx,
        &mut memory,
    );
    let mut extracted = [0u8; 16];
    memory.read(0x120, &mut extracted).unwrap();
    for lane in 0..4usize {
        let actual = u32::from_le_bytes(extracted[lane * 4..lane * 4 + 4].try_into().unwrap());
        assert_eq!(
            actual,
            if 0b0101 & (1 << lane) != 0 {
                0x4000 + 4 + lane as u32
            } else {
                old_dwords[lane]
            }
        );
    }

    // Insert-from-memory also scales disp8 by 16 bytes. E6NF performs the
    // complete read before merging or zeroing any destination element.
    let inserted_qwords = [0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888];
    for (lane, value) in inserted_qwords.into_iter().enumerate() {
        memory
            .write(0x120 + lane as u64 * 8, &value.to_le_bytes())
            .unwrap();
    }
    ctx.write_vreg(k2, 0b1010);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..4u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[4], lane, 64, 0x5000 + u64::from(lane));
            SmirInterpreter::set_lane(&mut x86.xmm[3], lane, 64, 0x6000 + u64::from(lane));
        }
        x86.xmm[3][4..].fill(u64::MAX);
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0xDD, 0x2A, 0x18, 0x58, 0x02, 0x01],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[3][0], 0x6000);
        assert_eq!(x86.xmm[3][1], 0x5001);
        assert_eq!(x86.xmm[3][2], 0x6002);
        assert_eq!(x86.xmm[3][3], inserted_qwords[1]);
        assert!(x86.xmm[3][4..].iter().all(|word| *word == 0));
    }

    // Unlike E1/E4, an all-zero E6NF writemask does not suppress either
    // an insert source fault or an extract destination access fault.
    let sentinel = [0xA5A5_A5A5_A5A5_A5A5; 16];
    ctx.write_vreg(rax, 0x400);
    ctx.write_vreg(k2, 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = sentinel;
    }
    let insert_fault = execute_lifted_x86(
        &[0x62, 0xF3, 0xDD, 0x2A, 0x18, 0x18, 0x01],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        insert_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[3], sentinel);
    }

    let extract_fault = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x2A, 0x39, 0x18, 0x01],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        extract_fault,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_evex_shuffle_128_chunks_executes_selectors_masks_broadcasts_and_e4nf_faults() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k2 = VReg::Arch(ArchReg::X86(X86Reg::K(2)));
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // imm8=0x4e selects SRC1 chunks 2,3 and SRC2 chunks 0,1. Masking is
    // applied afterward at dword granularity to high ZMM registers.
    let mask = 0xA55Au64;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..16u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[18], lane, 32, 0x1000 + u64::from(lane));
            SmirInterpreter::set_lane(&mut x86.xmm[19], lane, 32, 0x2000 + u64::from(lane));
        }
        x86.xmm[17] = [u64::MAX; 16];
        x86.k[3] = mask;
    }
    execute_lifted_x86(
        &[0x62, 0xA3, 0x6D, 0xC3, 0x23, 0xCB, 0x4E],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16u8 {
            let raw = match lane / 4 {
                0 | 1 => 0x1000 + u64::from(lane + 8),
                2 | 3 => 0x2000 + u64::from(lane - 8),
                _ => unreachable!(),
            };
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[17], lane, 32),
                if mask & (1u64 << lane) != 0 { raw } else { 0 }
            );
        }
    }

    // The 256-bit qword form uses imm8 bits 0 and 1 only: SRC1 chunk 1
    // supplies the low half and SRC2 chunk 0 supplies the high half.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..4u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[21], lane, 64, 0x3000 + u64::from(lane));
            SmirInterpreter::set_lane(&mut x86.xmm[22], lane, 64, 0x4000 + u64::from(lane));
            SmirInterpreter::set_lane(&mut x86.xmm[20], lane, 64, 0x5000 + u64::from(lane));
        }
        x86.xmm[20][4..].fill(u64::MAX);
        x86.k[4] = 0b1010;
    }
    execute_lifted_x86(
        &[0x62, 0xA3, 0xD5, 0x24, 0x43, 0xE6, 0xB1],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[20][0], 0x5000);
        assert_eq!(x86.xmm[20][1], 0x3003);
        assert_eq!(x86.xmm[20][2], 0x5002);
        assert_eq!(x86.xmm[20][3], 0x4001);
        assert!(x86.xmm[20][4..].iter().all(|word| *word == 0));
    }

    // A dword broadcast uses disp8*4. It fills both SRC2-selected chunks,
    // while the low chunks retain their independent SRC1 selectors.
    memory.write(0x104, &0xDEAD_BEEFu32.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x100);
    ctx.write_vreg(k2, u64::MAX);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..16u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[2], lane, 32, 0x6000 + u64::from(lane));
        }
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x6D, 0x5A, 0x23, 0x48, 0x01, 0x1B],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 32),
                if lane < 4 {
                    0x6000 + u64::from(lane + 12)
                } else if lane < 8 {
                    0x6000 + u64::from(lane + 4)
                } else {
                    0xDEAD_BEEF
                }
            );
        }
    }

    // E4NF does not suppress the scalar broadcast read when every
    // destination mask bit is clear; a fault precedes all destination state.
    ctx.write_vreg(rax, 0x400);
    ctx.write_vreg(k2, 0);
    let sentinel = [0xA5A5_A5A5_A5A5_A5A5; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
    }
    let fault = execute_lifted_x86(
        &[0x62, 0xF3, 0x6D, 0x5A, 0x23, 0x08, 0x1B],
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
fn lifted_evex_gfni_executes_field_algebra_masks_and_memory_fault_classes() {
    fn packed(bytes: &[u8], fill: u64) -> VecValue {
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

    fn gf_mul(mut a: u8, mut b: u8) -> u8 {
        let mut result = 0;
        for _ in 0..8 {
            if b & 1 != 0 {
                result ^= a;
            }
            let carry = a & 0x80 != 0;
            a <<= 1;
            if carry {
                a ^= 0x1B;
            }
            b >>= 1;
        }
        result
    }

    fn gf_inverse(value: u8) -> u8 {
        if value == 0 {
            return 0;
        }
        let mut result = 1;
        for _ in 0..254 {
            result = gf_mul(result, value);
        }
        result
    }

    fn affine(matrix: &[u8], input: u8, imm: u8) -> u8 {
        let mut result = 0;
        for bit in 0..8 {
            let parity = (matrix[7 - bit] & input).count_ones() as u8 & 1;
            result |= (parity ^ ((imm >> bit) & 1)) << bit;
        }
        result
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let flags_before = 0xCD7;
    let sentinel = [0xA5A5_A5A5_A5A5_A5A5; 16];
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Legacy SSE is destructive and preserves shared state above XMM,
    // while VEX.256 is three-operand and clears state above YMM.
    let legacy_left = (0..16u8)
        .map(|lane| lane.wrapping_mul(0x57).wrapping_add(0x13))
        .collect::<Vec<_>>();
    let legacy_right = (0..16u8)
        .map(|lane| lane.wrapping_mul(0x83).wrapping_add(0x29))
        .collect::<Vec<_>>();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[8] = packed(&legacy_left, 0xA5A5_A5A5_A5A5_A5A5);
        x86.xmm[9] = packed(&legacy_right, 0);
    }
    execute_lifted_x86(&[0x66, 0x45, 0x0F, 0x38, 0xCF, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[8], 16),
            legacy_left
                .iter()
                .copied()
                .zip(legacy_right.iter().copied())
                .map(|(left, right)| gf_mul(left, right))
                .collect::<Vec<_>>()
        );
        assert!(
            x86.xmm[8][2..]
                .iter()
                .all(|word| *word == 0xA5A5_A5A5_A5A5_A5A5)
        );
    }

    let vex_left = (0..32u8)
        .map(|lane| lane.wrapping_mul(0x31).wrapping_add(0xC7))
        .collect::<Vec<_>>();
    let vex_right = (0..32u8)
        .map(|lane| lane.wrapping_mul(0xA7).wrapping_add(0x02))
        .collect::<Vec<_>>();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[8] = sentinel;
        x86.xmm[9] = packed(&vex_left, 0);
        x86.xmm[10] = packed(&vex_right, 0);
    }
    execute_lifted_x86(&[0xC4, 0x42, 0x35, 0xCF, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[8], 32),
            vex_left
                .iter()
                .copied()
                .zip(vex_right.iter().copied())
                .map(|(left, right)| gf_mul(left, right))
                .collect::<Vec<_>>()
        );
        assert!(x86.xmm[8][4..].iter().all(|word| *word == 0));
    }

    // The immediate affine forms additionally validate VEX source
    // ordering and legacy destructive inverse composition.
    let identity_matrix = [0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01];
    let vex_affine_input = (0..32u8)
        .map(|lane| lane.wrapping_mul(0x5D).wrapping_add(0x21))
        .collect::<Vec<_>>();
    let vex_affine_matrices = identity_matrix.repeat(4);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[8] = sentinel;
        x86.xmm[9] = packed(&vex_affine_input, 0);
        x86.xmm[10] = packed(&vex_affine_matrices, 0);
    }
    execute_lifted_x86(&[0xC4, 0x43, 0xB5, 0xCE, 0xC2, 0x63], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[8], 32),
            vex_affine_input
                .iter()
                .copied()
                .map(|value| affine(&identity_matrix, value, 0x63))
                .collect::<Vec<_>>()
        );
        assert!(x86.xmm[8][4..].iter().all(|word| *word == 0));
    }

    let legacy_inverse_input = (0..16u8)
        .map(|lane| lane.wrapping_mul(0x97).wrapping_add(0x53))
        .collect::<Vec<_>>();
    let legacy_inverse_matrices = identity_matrix.repeat(2);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[8] = packed(&legacy_inverse_input, 0x5A5A_5A5A_5A5A_5A5A);
        x86.xmm[9] = packed(&legacy_inverse_matrices, 0);
    }
    execute_lifted_x86(
        &[0x66, 0x45, 0x0F, 0x3A, 0xCF, 0xC1, 0x63],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[8], 16),
            legacy_inverse_input
                .iter()
                .copied()
                .map(|value| affine(&identity_matrix, gf_inverse(value), 0x63))
                .collect::<Vec<_>>()
        );
        assert!(
            x86.xmm[8][2..]
                .iter()
                .all(|word| *word == 0x5A5A_5A5A_5A5A_5A5A)
        );
    }

    // Only the legacy m128 form imposes 16-byte alignment. The same
    // unaligned address is valid for VEX.128.
    memory.write(0x101, &legacy_right).unwrap();
    ctx.write_vreg(rax, 0x101);
    let legacy_before = packed(&legacy_left, 0xA5A5_A5A5_A5A5_A5A5);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = legacy_before;
        x86.xmm[1] = packed(&legacy_left, 0);
    }
    let misaligned = execute_lifted_x86(&[0x66, 0x0F, 0x38, 0xCF, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], legacy_before);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x71, 0xCF, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 16),
            legacy_left
                .iter()
                .copied()
                .zip(legacy_right.iter().copied())
                .map(|(left, right)| gf_mul(left, right))
                .collect::<Vec<_>>()
        );
        assert!(x86.xmm[0][2..].iter().all(|word| *word == 0));
    }

    // High ZMM sources and destination exercise every EVEX extension bit;
    // k3 zeroing applies independently to each of the 64 byte products.
    let multiplicands = (0..64u8)
        .map(|lane| lane.wrapping_mul(0x53).wrapping_add(0xCA))
        .collect::<Vec<_>>();
    let multipliers = (0..64u8)
        .map(|lane| lane.wrapping_mul(0x87).wrapping_add(0x11))
        .collect::<Vec<_>>();
    let multiply_mask = 0xA55A_C33C_F00F_8111u64;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.xmm[18] = packed(&multiplicands, 0);
        x86.xmm[19] = packed(&multipliers, 0);
        x86.k[3] = multiply_mask;
    }
    execute_lifted_x86(&[0x62, 0xA2, 0x6D, 0xC3, 0xCF, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let actual = bytes(&x86.xmm[17], 64);
        for lane in 0..64 {
            assert_eq!(
                actual[lane],
                if multiply_mask >> lane & 1 != 0 {
                    gf_mul(multiplicands[lane], multipliers[lane])
                } else {
                    0
                },
                "multiply lane {lane}",
            );
        }
    }

    // Two independent 64-bit matrices validate row selection at qword
    // boundaries. Merge-masked bytes retain the old XMM1 value.
    let affine_input = (0..16u8)
        .map(|lane| lane.wrapping_mul(0x31).wrapping_add(7))
        .collect::<Vec<_>>();
    let identity = [0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01];
    let reverse = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80];
    let matrices = [identity, reverse].concat();
    let affine_mask = 0xA55Au64;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3] = packed(&affine_input, 0);
        x86.xmm[4] = packed(&matrices, 0);
        x86.k[2] = affine_mask;
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0xE5, 0x0A, 0xCE, 0xCC, 0x00],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let actual = bytes(&x86.xmm[1], 16);
        for lane in 0..16 {
            assert_eq!(
                actual[lane],
                if affine_mask >> lane & 1 != 0 {
                    affine(
                        &matrices[lane / 8 * 8..lane / 8 * 8 + 8],
                        affine_input[lane],
                        0,
                    )
                } else {
                    0xA5
                },
                "affine lane {lane}",
            );
        }
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    }

    // An identity affine matrix exposes the multiplicative inverse
    // directly. Four batches cover all 256 possible field elements.
    let identity_matrices = identity.repeat(8);
    for batch in 0..4u16 {
        let inputs = (0..64u16)
            .map(|lane| (batch * 64 + lane) as u8)
            .collect::<Vec<_>>();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[1] = packed(&inputs, 0);
            x86.xmm[2] = packed(&identity_matrices, 0);
        }
        execute_lifted_x86(
            &[0x62, 0xF3, 0xF5, 0x48, 0xCF, 0xC2, 0x00],
            &mut ctx,
            &mut memory,
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                bytes(&x86.xmm[0], 64),
                inputs.iter().copied().map(gf_inverse).collect::<Vec<_>>(),
                "inverse batch {batch}",
            );
        }
    }

    // The SDM's AES S-box matrix provides a fixed affine-inverse
    // composition: S(0x53) = 0xED with imm8=0x63.
    let sbox_matrix = 0xF1E3_C78F_1F3E_7CF8u64.to_le_bytes().repeat(8);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = packed(&[0x53; 64], 0);
        x86.xmm[2] = packed(&sbox_matrix, 0);
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0xF5, 0x48, 0xCF, 0xC2, 0x63],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[0], 64), vec![0xED; 64]);
    }

    // A valid 64-bit broadcast is applied to every qword. Inactive bytes
    // merge from ZMM4 after the unconditional Type E4NF memory read.
    memory.write(0x108, &identity).unwrap();
    ctx.write_vreg(rax, 0x100);
    let inverse_mask = 0x0F0F_F0F0_55AA_AA55u64;
    let inverse_input = (0..64u8)
        .map(|lane| lane.wrapping_mul(0x29).wrapping_add(3))
        .collect::<Vec<_>>();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[4] = sentinel;
        x86.xmm[6] = packed(&inverse_input, 0);
        x86.k[5] = inverse_mask;
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0xCD, 0x5D, 0xCF, 0x60, 0x01, 0x00],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let actual = bytes(&x86.xmm[4], 64);
        for lane in 0..64 {
            assert_eq!(
                actual[lane],
                if inverse_mask >> lane & 1 != 0 {
                    gf_inverse(inverse_input[lane])
                } else {
                    0xA5
                },
                "broadcast inverse lane {lane}",
            );
        }
    }

    // MULB is Type E4: an all-zero mask suppresses every invalid byte
    // access. Affine is Type E4NF: the same mask cannot suppress its m64
    // broadcast access, and the destination remains unchanged on fault.
    ctx.write_vreg(rax, 0x400);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[4] = sentinel;
        x86.k[5] = 0;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x4D, 0x4D, 0xCF, 0x20], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[4][..8], &sentinel[..8]);
        assert!(x86.xmm[4][8..].iter().all(|word| *word == 0));
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[4] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(
            &[0x62, 0xF3, 0xCD, 0x5D, 0xCF, 0x20, 0x63],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[4], sentinel);
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
