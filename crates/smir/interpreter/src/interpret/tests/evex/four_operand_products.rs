use super::*;

#[test]
fn lifted_avx512_four_fma_executes_sequential_rounding_masks_scalar_and_aliases() {
    let gradual = SmirInterpreter::x86_f32_fma_boundary(
        0x0080_0000,
        0x3F00_0000,
        0,
        false,
        FpRoundMode::RoundNearest,
        0x1F80,
    );
    assert_eq!(gradual.bits, 0x0040_0000);
    assert_eq!(gradual.status, 0);
    let flushed = SmirInterpreter::x86_f32_fma_boundary(
        0x0080_0000,
        0x3F00_0000,
        0,
        false,
        FpRoundMode::RoundNearest,
        0x9F80,
    );
    assert_eq!(flushed.bits, 0);
    assert_eq!(flushed.status, (1 << 4) | (1 << 5));

    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    let write_tuple = |memory: &mut FlatMemory, values: [f32; 4]| {
        let bytes = values
            .into_iter()
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect::<Vec<_>>();
        memory.write(0x80, &bytes).unwrap();
    };
    write_tuple(&mut memory, [10.0, 20.0, 30.0, 40.0]);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.gpr[0] = 0x80;
        x86.mxcsr = 0x1F80;
        for lane in 0..16u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[1], lane, 32, u64::from(1.0f32.to_bits()));
            for (reg, value) in [(4, 2.0f32), (5, 3.0), (6, 4.0), (7, 5.0)] {
                SmirInterpreter::set_lane(&mut x86.xmm[reg], lane, 32, u64::from(value.to_bits()));
            }
        }
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0x48, 0x9A, 0x08], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 32),
                u64::from(401.0f32.to_bits())
            );
        }
        assert!(x86.xmm[1][8..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..16u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[1], lane, 32, u64::from(1.0f32.to_bits()));
        }
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0x48, 0xAA, 0x08], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[1], 0, 32),
            u64::from((-399.0f32).to_bits())
        );
    }

    // Four half-ULP additions round independently. RN-even retains 1.0 at
    // every boundary; RU advances by one ULP at each boundary.
    write_tuple(&mut memory, [1.0; 4]);
    for (mxcsr, expected) in [(0x1F80, 0x3F80_0000u32), (0x5F80, 0x3F80_0004)] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.mxcsr = mxcsr;
            for lane in 0..16u8 {
                SmirInterpreter::set_lane(&mut x86.xmm[1], lane, 32, 0x3F80_0000);
                for reg in 4..=7 {
                    SmirInterpreter::set_lane(&mut x86.xmm[reg], lane, 32, 0x3380_0000);
                }
            }
        }
        execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0x48, 0x9A, 0x08], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], 0, 32),
                u64::from(expected)
            );
            assert_ne!(x86.mxcsr & (1 << 5), 0, "each half-ULP FMA is inexact");
        }
    }

    // Packed zeroing applies only to inactive destination lanes and scalar
    // operation preserves bits 127:32 while clearing bits above 127.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[1] = 1 << 1;
        x86.mxcsr = 0x1F80;
        for lane in 0..16u8 {
            SmirInterpreter::set_lane(
                &mut x86.xmm[1],
                lane,
                32,
                u64::from((100.0f32 + f32::from(lane)).to_bits()),
            );
            for reg in 4..=7 {
                SmirInterpreter::set_lane(&mut x86.xmm[reg], lane, 32, u64::from(1.0f32.to_bits()));
            }
        }
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0xC9, 0x9A, 0x08], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 32),
                if lane == 1 {
                    u64::from(105.0f32.to_bits())
                } else {
                    0
                }
            );
        }
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[1] = 1;
        x86.xmm[1] = [0xA5A5_A5A5_A5A5_A5A5; 16];
        SmirInterpreter::set_lane(&mut x86.xmm[1], 0, 32, 0x3F80_0000);
        for reg in 4..=7 {
            SmirInterpreter::set_lane(&mut x86.xmm[reg], 0, 32, 0x3F80_0000);
        }
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0x09, 0x9B, 0x08], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 32), 0x40A0_0000);
        for lane in 1..4u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 32),
                0xA5A5_A5A5
            );
        }
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    }

    // Destination ZMM5 overlaps source block ZMM4..ZMM7. Stage one must
    // observe the pre-instruction ZMM5 snapshot, not a partial result.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[5] = [0; 16];
        SmirInterpreter::set_lane(&mut x86.xmm[5], 0, 32, 10.0f32.to_bits().into());
        for (reg, value) in [(4, 1.0f32), (6, 1.0), (7, 1.0)] {
            SmirInterpreter::set_lane(&mut x86.xmm[reg], 0, 32, u64::from(value.to_bits()));
        }
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0x48, 0x9A, 0x28], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[5], 0, 32),
            u64::from(23.0f32.to_bits())
        );
    }
}
#[test]
fn lifted_avx512_four_fma_orders_exceptions_and_suppresses_whole_tuple_faults() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let sentinel = [0xDEAD_BEEF_CAFE_BABEu64; 16];
    ctx.write_vreg(rax, 0x100);
    ctx.write_vreg(k1, 1 << 16);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0x49, 0x9A, 0x08], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[1][..8], &sentinel[..8]);
        assert!(x86.xmm[1][8..].iter().all(|word| *word == 0));
    }

    ctx.write_vreg(k1, 1 << 15);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0x49, 0x9A, 0x08], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
    }

    ctx.write_vreg(k1, 2);
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0x09, 0x9B, 0x08], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    ctx.write_vreg(k1, 1);
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0x09, 0x9B, 0x08], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));

    let tuple = [
        1.0f32.to_bits(),
        f32::INFINITY.to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect::<Vec<_>>();
    memory.write(0x80, &tuple).unwrap();
    ctx.write_vreg(rax, 0x80);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mxcsr = 0x1F80 & !(1 << 7); // Unmask invalid only.
        x86.xmm[1] = sentinel;
        for lane in 0..16u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[1], lane, 32, 0x3F80_0000);
            SmirInterpreter::set_lane(&mut x86.xmm[4], lane, 32, 0x3380_0000);
            SmirInterpreter::set_lane(&mut x86.xmm[5], lane, 32, 0);
            SmirInterpreter::set_lane(&mut x86.xmm[6], lane, 32, 1);
            SmirInterpreter::set_lane(&mut x86.xmm[7], lane, 32, 0x3F80_0000);
        }
    }
    let before = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.xmm[1],
        _ => unreachable!(),
    };
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0x48, 0x9A, 0x08], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.xmm[1], before,
            "faulting FMA must not commit destination"
        );
        assert_ne!(x86.mxcsr & 1, 0, "stage 1 invalid status");
        assert_ne!(x86.mxcsr & (1 << 5), 0, "stage 0 precision status");
        assert_eq!(x86.mxcsr & (1 << 1), 0, "stage 2 must not execute");
    }
}
#[test]
fn lifted_avx512_four_dot_product_wraps_saturates_masks_aliases_and_suppresses_faults() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let write_tuple = |memory: &mut FlatMemory, pairs: [(i16, i16); 4]| {
        let bytes = pairs
            .into_iter()
            .flat_map(|(low, high)| low.to_le_bytes().into_iter().chain(high.to_le_bytes()))
            .collect::<Vec<_>>();
        memory.write(0x80, &bytes).unwrap();
    };
    let seed_sources = |ctx: &mut SmirContext, pairs: [(i16, i16); 4]| {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            for (stage, (low, high)) in pairs.into_iter().enumerate() {
                x86.xmm[4 + stage] = [0; 16];
                for lane in 0..16u8 {
                    SmirInterpreter::set_lane(
                        &mut x86.xmm[4 + stage],
                        lane * 2,
                        16,
                        u64::from(low as u16),
                    );
                    SmirInterpreter::set_lane(
                        &mut x86.xmm[4 + stage],
                        lane * 2 + 1,
                        16,
                        u64::from(high as u16),
                    );
                }
            }
        }
    };

    ctx.write_vreg(rax, 0x80);
    write_tuple(&mut memory, [(3, 4), (7, 8), (10, 11), (4, 5)]);
    seed_sources(&mut ctx, [(1, 2), (5, 6), (1, -1), (2, 3)]);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..16u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[1], lane, 32, 10);
        }
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0x48, 0x52, 0x08], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16u8 {
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], lane, 32), 126);
        }
        assert!(x86.xmm[1][8..].iter().all(|word| *word == 0));
    }

    write_tuple(&mut memory, [(1, 0); 4]);
    seed_sources(&mut ctx, [(1, 0), (0, 0), (0, 0), (0, 0)]);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[1], 0, 32, i32::MAX as u64);
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0x48, 0x52, 0x08], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[1], 0, 32),
            i32::MIN as u32 as u64
        );
    }

    // Signed saturation occurs after every iteration. Stage 0 clamps
    // MAX-5 + 10 to MAX before stage 1 subtracts 20.
    write_tuple(&mut memory, [(1, 0); 4]);
    seed_sources(&mut ctx, [(10, 0), (-20, 0), (0, 0), (0, 0)]);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..16u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[1], lane, 32, (i32::MAX - 5) as u32 as u64);
        }
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0x48, 0x53, 0x08], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[1], 0, 32),
            (i32::MAX - 20) as u32 as u64
        );
    }

    // Packed zero masking applies to inactive dword lanes.
    seed_sources(&mut ctx, [(1, 0); 4]);
    ctx.write_vreg(k1, 1 << 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..16u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[1], lane, 32, 100 + u64::from(lane));
        }
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0xC9, 0x52, 0x08], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 32),
                if lane == 1 { 105 } else { 0 }
            );
        }
    }

    // ZMM5 aliases the second register of source block ZMM4..ZMM7. Its
    // contribution must use the pre-instruction value 10.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[5] = [0; 16];
        SmirInterpreter::set_lane(&mut x86.xmm[5], 0, 32, 10);
        for reg in [4, 6, 7] {
            x86.xmm[reg] = [0; 16];
            SmirInterpreter::set_lane(&mut x86.xmm[reg], 0, 16, 1);
        }
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0x48, 0x52, 0x28], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[5], 0, 32), 23);
    }

    // Mask bits above KL=16 cannot trigger the Tuple1_4X read; bit 15 can.
    let sentinel = [0xDEAD_BEEF_CAFE_BABEu64; 16];
    ctx.write_vreg(rax, 0x200);
    ctx.write_vreg(k1, 1 << 16);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0x49, 0x52, 0x08], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[1][..8], &sentinel[..8]);
        assert!(x86.xmm[1][8..].iter().all(|word| *word == 0));
    }
    ctx.write_vreg(k1, 1 << 15);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x5F, 0x49, 0x52, 0x08], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
    }
}
