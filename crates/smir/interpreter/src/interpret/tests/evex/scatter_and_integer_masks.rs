use super::*;

#[test]
fn executes_evex_scatter_vsib_masks_signed_indices_and_partial_faults() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.write_vreg(rax, 0x100);
    let indices = [0i32, 2, -1, 4];
    let values = [0x1111_1111u32, 0x2222_2222, 0x3333_3333, 0x4444_4444];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..4u8 {
            SmirInterpreter::set_lane(
                &mut x86.xmm[2],
                lane,
                32,
                indices[usize::from(lane)] as u32 as u64,
            );
            SmirInterpreter::set_lane(
                &mut x86.xmm[1],
                lane,
                32,
                u64::from(values[usize::from(lane)]),
            );
        }
        x86.k[1] = 0b1111;
    }
    execute_lifted_x86(
        &[0x62, 0xF2, 0x7D, 0x09, 0xA0, 0x0C, 0x90],
        &mut ctx,
        &mut memory,
    );
    for lane in 0..4usize {
        let address = (0x100i64 + i64::from(indices[lane]) * 4) as u64;
        let mut actual = [0u8; 4];
        memory.read(address, &mut actual).unwrap();
        assert_eq!(u32::from_le_bytes(actual), values[lane]);
    }
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[1], 0);
        for lane in 0..4u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 32),
                u64::from(values[usize::from(lane)])
            );
        }
    }

    // Inactive lanes suppress invalid addresses completely.
    ctx.write_vreg(rax, 0x400);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[1] = 0;
    }
    let suppressed = execute_lifted_x86(
        &[0x62, 0xF2, 0x7D, 0x09, 0xA0, 0x0C, 0x90],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(suppressed, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[1], 0);
    }

    // Completed stores clear their mask bits. A faulting lane retains its
    // bit and stops later lanes, while earlier memory writes remain visible.
    ctx.write_vreg(rax, 0x1FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 32, 0);
        SmirInterpreter::set_lane(&mut x86.xmm[2], 1, 32, 1);
        SmirInterpreter::set_lane(&mut x86.xmm[1], 0, 32, 0xAABB_CCDD);
        SmirInterpreter::set_lane(&mut x86.xmm[1], 1, 32, 0xEEFF_0011);
        x86.k[1] = 0b11;
    }
    let fault = execute_lifted_x86(
        &[0x62, 0xF2, 0x7D, 0x09, 0xA0, 0x0C, 0x90],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: true, .. })
    ));
    let mut stored = [0u8; 4];
    memory.read(0x1FC, &mut stored).unwrap();
    assert_eq!(u32::from_le_bytes(stored), 0xAABB_CCDD);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[1], 0b10);
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn executes_evex_vector_align_wrap_masks_aliases_broadcast_and_e4nf_faults() {
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..4u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[2], lane, 32, 10 + u64::from(lane));
            SmirInterpreter::set_lane(&mut x86.xmm[3], lane, 32, u64::from(lane));
        }
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x6D, 0x08, 0x03, 0xCB, 5],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for (lane, expected) in [1u64, 2, 3, 10].into_iter().enumerate() {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane as u8, 32),
                expected
            );
        }
        assert_eq!(&x86.xmm[1][2..], &[0; 14]);
    }

    // Source 3 may alias the destination; all extracts precede masked writes.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..4u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[1], lane, 32, 20 + u64::from(lane));
            SmirInterpreter::set_lane(&mut x86.xmm[2], lane, 32, 30 + u64::from(lane));
        }
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x6D, 0x08, 0x03, 0xC9, 3],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            (0..4u8)
                .map(|lane| SmirInterpreter::get_lane(&x86.xmm[1], lane, 32))
                .collect::<Vec<_>>(),
            [23, 30, 31, 32]
        );
    }

    // Scalar memory broadcast and compressed disp8 with byte-mask merge.
    memory.write(508, &99u32.to_le_bytes()).unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::R13)), 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = [0xA5A5_A5A5_A5A5_A5A5; 16];
        for lane in 0..16u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[18], lane, 32, 100 + u64::from(lane));
        }
        x86.k[7] = 0x5555;
    }
    execute_lifted_x86(
        &[0x62, 0xC3, 0x6D, 0x57, 0x03, 0x4D, 0x7F, 15],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[17], lane, 32),
                if lane & 1 == 0 {
                    if lane == 0 {
                        99
                    } else {
                        100 + u64::from(lane - 1)
                    }
                } else {
                    0xA5A5_A5A5
                }
            );
        }
    }

    // E4NF full-vector memory access is not suppressed by an empty mask.
    let sentinel = [0x4242_4242_4242_4242; 16];
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::R13)), 0x3C0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.k[7] = 0;
    }
    let fault = execute_lifted_x86(
        &[0x62, 0xC3, 0x6D, 0x47, 0x03, 0x4D, 0x01, 31],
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
fn executes_evex_integer_test_masks_all_elements_polarities_masks_and_faults() {
    let cases = [
        (&[0x62, 0xF2, 0x65, 0x08, 0x26, 0xD4][..], 8u32, false),
        (&[0x62, 0xF2, 0xE5, 0x08, 0x26, 0xD4][..], 16, false),
        (&[0x62, 0xF2, 0x65, 0x08, 0x27, 0xD4][..], 32, false),
        (&[0x62, 0xF2, 0xE5, 0x08, 0x27, 0xD4][..], 64, false),
        (&[0x62, 0xF2, 0x66, 0x08, 0x26, 0xD4][..], 8, true),
        (&[0x62, 0xF2, 0xE6, 0x08, 0x26, 0xD4][..], 16, true),
        (&[0x62, 0xF2, 0x66, 0x08, 0x27, 0xD4][..], 32, true),
        (&[0x62, 0xF2, 0xE6, 0x08, 0x27, 0xD4][..], 64, true),
    ];
    let mut memory = FlatMemory::new(0x400);
    for (bytes, bits, inverted) in cases {
        let lanes = 128 / bits;
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            for lane in 0..lanes as u8 {
                let (a, b) = match lane % 3 {
                    0 => (u64::MAX, u64::MAX),
                    1 => (0, u64::MAX),
                    _ => (u64::MAX, 0),
                };
                SmirInterpreter::set_lane(&mut x86.xmm[3], lane, bits, a);
                SmirInterpreter::set_lane(&mut x86.xmm[4], lane, bits, b);
            }
            x86.k[2] = u64::MAX;
        }
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        let valid = (1u64 << lanes) - 1;
        let nonzero = (0..lanes).fold(0u64, |mask, lane| mask | u64::from(lane % 3 == 0) << lane);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.k[2], if inverted { valid ^ nonzero } else { nonzero });
        }
    }

    // Destination writemask is zeroing and may alias the destination K reg.
    let mut ctx = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = [u64::MAX; 16];
        x86.xmm[4] = [u64::MAX; 16];
        x86.k[2] = 0x5;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x65, 0x0A, 0x27, 0xD4], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[2], 0x5);
    }

    // Type E4 suppresses a broadcast memory fault when every lane is
    // inactive, but an active lane faults before the K destination write.
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x400);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[2] = 0;
        x86.k[4] = 0xA5;
    }
    let suppressed =
        execute_lifted_x86(&[0x62, 0xF2, 0x75, 0x52, 0x27, 0x20], &mut ctx, &mut memory);
    assert!(matches!(suppressed, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[4], 0);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[2] = 1;
        x86.k[4] = 0xA5;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF2, 0x75, 0x52, 0x27, 0x20], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[4], 0xA5);
    }
}
#[test]
fn executes_evex_pair_intersect_duplicates_pairing_and_e4nf_faults() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    let flags_before = 0xCD7;
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for (lane, value) in [1u32, 2, 2, 5].into_iter().enumerate() {
            SmirInterpreter::set_lane(&mut x86.xmm[3], lane as u8, 32, u64::from(value));
        }
        for (lane, value) in [3u32, 2, 4, 1].into_iter().enumerate() {
            SmirInterpreter::set_lane(&mut x86.xmm[4], lane as u8, 32, u64::from(value));
        }
        x86.k[2] = u64::MAX;
        x86.k[3] = u64::MAX;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x67, 0x08, 0x68, 0xD4], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[2], 0b0111);
        assert_eq!(x86.k[3], 0b1010);
    }

    // E4NF broadcast source faults before either architectural K write.
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x400);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[6] = 0xA5;
        x86.k[7] = 0x5A;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF2, 0x77, 0x50, 0x68, 0x30], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!((x86.k[6], x86.k[7]), (0xA5, 0x5A));
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn executes_evex_packed_fp_arithmetic_masks_broadcasts_aliases_and_e4_faults() {
    let mut memory = FlatMemory::new(0x400);
    let mut ctx = SmirContext::new_x86_64();
    let flags_before = 0xCD7;
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    let control = 0xA55Au64;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..16u8 {
            SmirInterpreter::set_lane(
                &mut x86.xmm[16],
                lane,
                32,
                (f32::from(lane) + 1.0).to_bits().into(),
            );
            SmirInterpreter::set_lane(
                &mut x86.xmm[18],
                lane,
                32,
                (f32::from(lane) + 2.0).to_bits().into(),
            );
            SmirInterpreter::set_lane(&mut x86.xmm[17], lane, 32, 0x7FC0_0000);
        }
        x86.k[3] = control;
    }
    execute_lifted_x86(&[0x62, 0xA1, 0x7C, 0xC3, 0x58, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16u8 {
            let expected = if control & (1u64 << lane) != 0 {
                (f32::from(lane) * 2.0 + 3.0).to_bits()
            } else {
                0
            };
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[17], lane, 32),
                u64::from(expected)
            );
        }
    }

    // A broadcast memory source is read under each destination mask bit;
    // simple exact operands make division results reproducible.
    memory
        .write(0x100, &2.0f64.to_bits().to_le_bytes())
        .unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0xC0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..8u8 {
            SmirInterpreter::set_lane(
                &mut x86.xmm[2],
                lane,
                64,
                (f64::from(lane) * 2.0 + 4.0).to_bits(),
            );
        }
        x86.k[1] = u64::MAX;
    }
    execute_lifted_x86(
        &[0x62, 0xF1, 0xED, 0x59, 0x5E, 0x48, 0x08],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 64),
                (f64::from(lane) + 2.0).to_bits()
            );
        }
    }

    // Type E4 suppresses every masked-off full-vector load and commits no
    // destination state when an active lane faults.
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x400);
    let mut sentinel = [0u64; 16];
    sentinel[..8].fill(0xA5A5_A5A5_A5A5_A5A5);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[1] = 0;
    }
    let suppressed =
        execute_lifted_x86(&[0x62, 0xF1, 0x6C, 0x49, 0x5C, 0x08], &mut ctx, &mut memory);
    assert!(matches!(suppressed, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[1] = 1;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF1, 0x6C, 0x49, 0x5C, 0x08], &mut ctx, &mut memory);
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
fn executes_evex_packed_sqrt_masks_zeroes_and_suppresses_e4_faults() {
    let mut memory = FlatMemory::new(0x400);
    let mut ctx = SmirContext::new_x86_64();
    let flags_before = 0xCD7;
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    let mask32 = 0xA55Au64;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..16u8 {
            let root = f32::from(lane) + 1.0;
            SmirInterpreter::set_lane(&mut x86.xmm[0], lane, 32, (root * root).to_bits().into());
            SmirInterpreter::set_lane(&mut x86.xmm[4], lane, 32, 0xDEAD_0000 | u64::from(lane));
        }
        x86.k[1] = mask32;
    }
    execute_lifted_x86(&[0x62, 0xF1, 0x7C, 0x49, 0x51, 0xE0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16u8 {
            let expected = if mask32 & (1u64 << lane) != 0 {
                (f32::from(lane) + 1.0).to_bits()
            } else {
                0xDEAD_0000 | u32::from(lane)
            };
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[4], lane, 32),
                u64::from(expected)
            );
        }
    }

    let mask64 = 0x5Au64;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..8u8 {
            let root = f64::from(lane) + 1.0;
            SmirInterpreter::set_lane(&mut x86.xmm[1], lane, 64, (root * root).to_bits());
            SmirInterpreter::set_lane(&mut x86.xmm[7], lane, 64, u64::MAX);
        }
        x86.k[2] = mask64;
    }
    execute_lifted_x86(&[0x62, 0xF1, 0xFD, 0xCA, 0x51, 0xF9], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[7], lane, 64),
                if mask64 & (1u64 << lane) != 0 {
                    (f64::from(lane) + 1.0).to_bits()
                } else {
                    0
                }
            );
        }
    }

    // An all-zero E4 mask suppresses every memory element access; the
    // first active lane exposes the fault without modifying the result.
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x400);
    let sentinel = [0xA5A5_A5A5_A5A5_A5A5; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[1] = 0;
    }
    let suppressed =
        execute_lifted_x86(&[0x62, 0xF1, 0x7C, 0x49, 0x51, 0x08], &mut ctx, &mut memory);
    assert!(matches!(suppressed, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][..8], sentinel[..8]);
        assert!(x86.xmm[1][8..].iter().all(|word| *word == 0));
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[1] = 1;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF1, 0x7C, 0x49, 0x51, 0x08], &mut ctx, &mut memory);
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
fn executes_evex_mask_blends_select_sources_zero_and_suppress_e4_faults() {
    let mut memory = FlatMemory::new(0x200);
    let mut ctx = SmirContext::new_x86_64();
    let control = 0xA55Au64;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..16u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[16], lane, 32, 0x1000 + u64::from(lane));
            SmirInterpreter::set_lane(&mut x86.xmm[18], lane, 32, 0x2000 + u64::from(lane));
            SmirInterpreter::set_lane(&mut x86.xmm[17], lane, 32, 0xDEAD_BEEF);
        }
        x86.k[3] = control;
    }
    execute_lifted_x86(&[0x62, 0xA2, 0x7D, 0xC3, 0x65, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[17], lane, 32),
                if control & (1u64 << lane) != 0 {
                    0x2000 + u64::from(lane)
                } else {
                    0
                }
            );
        }
    }

    let byte_control = 0xA55A_F00F_9669_3CC3u64;
    let (byte_src1, byte_src2) = match &mut ctx.arch_regs {
        ArchRegState::X86_64(x86) => {
            x86.k[3] = byte_control;
            (x86.xmm[16], x86.xmm[18])
        }
        _ => unreachable!(),
    };
    execute_lifted_x86(&[0x62, 0xA2, 0x7D, 0xC3, 0x66, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..64u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[17], lane, 8),
                if byte_control & (1u64 << lane) != 0 {
                    SmirInterpreter::get_lane(&byte_src2, lane, 8)
                } else {
                    0
                },
                "byte lane {lane}; inactive source would be {}",
                SmirInterpreter::get_lane(&byte_src1, lane, 8)
            );
        }
    }

    // Merging mask selects SRC1, not the previous destination value.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..4u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[2], lane, 64, 0x3000 + u64::from(lane));
            SmirInterpreter::set_lane(&mut x86.xmm[3], lane, 64, 0x4000 + u64::from(lane));
            SmirInterpreter::set_lane(&mut x86.xmm[1], lane, 64, u64::MAX);
        }
        x86.k[2] = 0b0101;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0xED, 0x2A, 0x64, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..4u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 64),
                if 0b0101 & (1u64 << lane) != 0 {
                    0x4000 + u64::from(lane)
                } else {
                    0x3000 + u64::from(lane)
                }
            );
        }
    }

    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x200);
    let mut sentinel = [0u64; 16];
    sentinel[..8].fill(0xA5A5_A5A5_A5A5_A5A5);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[1] = 0;
    }
    let suppressed =
        execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0xC9, 0x64, 0x08], &mut ctx, &mut memory);
    assert!(matches!(suppressed, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], [0; 16]);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[1] = 1;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0xC9, 0x64, 0x08], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
    }
}
#[test]
fn executes_evex_integer_narrow_all_modes_ratios_masks_aliases_memory_and_faults() {
    let mut memory = FlatMemory::new(0x400);
    for high in [0x10u8, 0x20, 0x30] {
        for (low, src_bits, dst_bits, lanes) in [
            (0u8, 16u32, 8u32, 8u8),
            (1, 32, 8, 4),
            (2, 64, 8, 2),
            (3, 32, 16, 4),
            (4, 64, 16, 2),
            (5, 64, 32, 2),
        ] {
            let opcode = high | low;
            let bytes = [0x62, 0xF2, 0x7E, 0x09, opcode, 0xD1];
            let src_mask = if src_bits == 64 {
                u64::MAX
            } else {
                (1u64 << src_bits) - 1
            };
            let dst_mask = (1u64 << dst_bits) - 1;
            let values = [
                1u64 << (src_bits - 1),
                src_mask,
                0,
                (1u64 << (src_bits - 1)) - 1,
                1u64 << dst_bits,
                src_mask - 7,
                (1u64 << (dst_bits - 1)) - 1,
                1u64 << (dst_bits - 1),
            ];
            let control = 0b1010_0101u64 & ((1u64 << lanes) - 1);
            let mut source = [0u64; 16];
            let mut old = [0xA5A5_A5A5_A5A5_A5A5; 16];
            let mut expected = [0u64; 16];
            for lane in 0..lanes {
                let raw = values[lane as usize];
                SmirInterpreter::set_lane(&mut source, lane, src_bits, raw);
                SmirInterpreter::set_lane(&mut old, lane, dst_bits, 0x5A & dst_mask);
                if control & (1u64 << lane) != 0 {
                    let shift = 128 - src_bits;
                    let signed = (i128::from(raw) << shift) >> shift;
                    let narrowed = match high {
                        0x10 => raw.min(dst_mask),
                        0x20 => {
                            let low = -(1i128 << (dst_bits - 1));
                            let high = (1i128 << (dst_bits - 1)) - 1;
                            signed.clamp(low, high) as u64 & dst_mask
                        }
                        0x30 => raw & dst_mask,
                        _ => unreachable!(),
                    };
                    SmirInterpreter::set_lane(&mut expected, lane, dst_bits, narrowed);
                } else {
                    SmirInterpreter::set_lane(&mut expected, lane, dst_bits, 0x5A & dst_mask);
                }
            }
            let mut ctx = SmirContext::new_x86_64();
            if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                x86.xmm[1] = old;
                x86.xmm[2] = source;
                x86.k[1] = control;
            }
            execute_lifted_x86(&bytes, &mut ctx, &mut memory);
            if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
                assert_eq!(x86.xmm[1], expected, "opcode {opcode:02X}");
            }
        }
    }

    // The source and narrowed destination may alias the shared ZMM state.
    let mut ctx = SmirContext::new_x86_64();
    let mut alias = [0u64; 16];
    for lane in 0..32u8 {
        SmirInterpreter::set_lane(&mut alias, lane, 16, u64::from(lane) + 0x100);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = alias;
        x86.k[1] = u32::MAX as u64;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x7E, 0x49, 0x30, 0xC9], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..32u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 8),
                u64::from(lane)
            );
        }
        assert_eq!(&x86.xmm[1][4..], &[0; 12]);
    }

    // Memory destinations retain inactive bytes and suppress their faults.
    memory.write(0x100, &[0xCC; 16]).unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        let mut source = [0u64; 16];
        for (lane, value) in [i32::MIN, -1, 0, 300].into_iter().enumerate() {
            SmirInterpreter::set_lane(&mut source, lane as u8, 32, value as u32 as u64);
        }
        x86.xmm[2] = source;
        x86.k[1] = 0b1011;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x7E, 0x09, 0x21, 0x10], &mut ctx, &mut memory);
    let mut narrowed = [0u8; 4];
    memory.read(0x100, &mut narrowed).unwrap();
    assert_eq!(narrowed, [0x80, 0xFF, 0xCC, 0x7F]);

    memory.write(0x3FF, &[0xCC]).unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x3FF);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[1] = 0;
    }
    let suppressed =
        execute_lifted_x86(&[0x62, 0xF2, 0x7E, 0x09, 0x31, 0x10], &mut ctx, &mut memory);
    assert!(matches!(suppressed, BlockResult::Exit(ExitReason::Halt)));

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[1] = 0b11;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF2, 0x7E, 0x09, 0x31, 0x10], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: true, .. })
    ));
    let mut first = [0u8; 1];
    memory.read(0x3FF, &mut first).unwrap();
    assert_eq!(first[0], 0);
}
