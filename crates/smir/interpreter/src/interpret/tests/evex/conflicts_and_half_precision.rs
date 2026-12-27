use super::*;

#[test]
fn executes_evex_vpconflict_prefix_dependencies_and_fault_atomicity() {
    fn vec_u32(values: &[u32]) -> VecValue {
        vec_from_bytes(
            &values
                .iter()
                .copied()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
    }

    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [u64::MAX; 16];
        x86.xmm[1] = vec_u32(&[1, 2, 1, 1]);
        x86.k[1] = 0xF;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x89, 0xC4, 0xC1], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], vec_u32(&[0, 0, 1, 5]));
        assert_eq!(&x86.xmm[0][2..], &[0; 14]);
    }

    memory
        .write(
            0x3F0,
            &[1u32, 2, 1, 9]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x3F0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [u64::MAX; 16];
        x86.k[1] = 1 << 2;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x89, 0xC4, 0x00], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], vec_u32(&[0, 0, 1, 0]));
    }

    // The last element is behind the end of memory. Exception class E4NF does
    // not suppress its fault, whichever elements the opmask selects.
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x3F4);
    let sentinel = [0x6E6E_6E6E_6E6E_6E6E; 16];
    for mask in [0, 1 << 2, 1 << 3] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = sentinel;
            x86.k[1] = mask;
        }
        assert!(
            matches!(
                execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x89, 0xC4, 0x00], &mut ctx, &mut memory),
                BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
            ),
            "mask {mask:#x}"
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[0], sentinel, "mask {mask:#x}");
        }
    }
}

#[test]
fn executes_vpmadd52_low_high_accumulator_masks_broadcast_and_fault_atomicity() {
    fn vec_u64(values: &[u64]) -> VecValue {
        vec_from_bytes(
            &values
                .iter()
                .copied()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>(),
        )
    }
    const MASK52: u64 = (1u64 << 52) - 1;
    let reference = |acc: u64, a: u64, b: u64, high: bool| {
        let product = u128::from(a & MASK52) * u128::from(b & MASK52);
        let addend = if high {
            ((product >> 52) as u64) & MASK52
        } else {
            product as u64 & MASK52
        };
        acc.wrapping_add(addend)
    };
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = vec_u64(&[5, 7]);
        x86.xmm[2] = vec_u64(&[MASK52, 0x12345]);
        x86.xmm[3] = vec_u64(&[3, 0x6789A]);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0xE9, 0xB4, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.xmm[1],
            vec_u64(&[
                reference(5, MASK52, 3, false),
                reference(7, 0x12345, 0x6789A, false),
            ])
        );
        assert_eq!(&x86.xmm[1][2..], &[0; 14]);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = vec_u64(&[10, 20, 30, 40, 50, 60, 70, 80]);
        x86.xmm[18] = vec_u64(&[MASK52; 8]);
        x86.xmm[19] = vec_u64(&[MASK52; 8]);
        x86.k[2] = 0x55;
    }
    execute_lifted_x86(&[0x62, 0xA2, 0xED, 0xC2, 0xB4, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[17], lane, 64),
                if lane % 2 == 0 {
                    reference(10 * (lane as u64 + 1), MASK52, MASK52, false)
                } else {
                    0
                }
            );
        }
    }

    memory.write(0x3F8, &MASK52.to_le_bytes()).unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x3F8);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[20] = vec_u64(&[1, 2, 3, 4]);
        x86.xmm[21] = vec_u64(&[MASK52; 4]);
        x86.k[3] = 1;
    }
    execute_lifted_x86(&[0x62, 0xE2, 0xD5, 0x33, 0xB5, 0x20], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[20], 0, 64),
            reference(1, MASK52, MASK52, true)
        );
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[20], 1, 64), 2);
    }

    let sentinel = [0x7171_7171_7171_7171; 16];
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x400);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[20] = sentinel;
        x86.k[3] = 1;
    }
    let exit = execute_lifted_x86(&[0x62, 0xE2, 0xD5, 0x33, 0xB5, 0x20], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[20], sentinel);
    }
}
#[test]
fn executes_evex_map5_fp16_arithmetic_masks_and_zeroes_upper_state() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    let mask = 0xa55a_a55au64;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [u64::MAX; 16];
        x86.xmm[2] = [0x3c00_3c00_3c00_3c00; 16];
        x86.xmm[3] = [0x4000_4000_4000_4000; 16];
        x86.k[4] = mask;
    }

    execute_lifted_x86(&[0x62, 0xF5, 0x6C, 0xCC, 0x58, 0xCB], &mut ctx, &mut memory);

    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..32u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 16),
                if mask & (1u64 << lane) != 0 {
                    0x4200
                } else {
                    0
                }
            );
        }
        assert_eq!(&x86.xmm[1][8..], &[0; 8]);
    }

    // 1.0 + 2^-11 is exactly halfway between adjacent FP16 values at 1.0;
    // MXCSR round-toward-positive must select the upper value.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = [0x3c00_3c00_3c00_3c00; 16];
        x86.xmm[3] = [0x1000_1000_1000_1000; 16];
        x86.mxcsr = 0x5f80;
    }
    execute_lifted_x86(&[0x62, 0xF5, 0x6C, 0x48, 0x58, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 16), 0x3c01);
    }

    memory
        .write(0x80, &[0x00, 0x40].repeat(32))
        .expect("FP16 full-width source");
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.gpr[0] = 0x80;
        x86.xmm[2] = [0x3c00_3c00_3c00_3c00; 16];
    }
    execute_lifted_x86(&[0x62, 0xF5, 0x6C, 0x48, 0x58, 0x08], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..32u8 {
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], lane, 16), 0x4200);
        }
    }

    memory
        .write(0xC0, &0x4000u16.to_le_bytes())
        .expect("FP16 broadcast source");
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.gpr[0] = 0xC0;
        x86.xmm[2] = [0x3c00_3c00_3c00_3c00; 16];
    }
    execute_lifted_x86(&[0x62, 0xF5, 0x6C, 0x58, 0x59, 0x08], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..32u8 {
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], lane, 16), 0x4000);
        }
    }

    let sentinel = [0xA55A_A55A_A55A_A55A; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.gpr[0] = 0x200;
        x86.xmm[1] = sentinel;
        x86.k[4] = 0;
    }
    let suppressed =
        execute_lifted_x86(&[0x62, 0xF5, 0x6C, 0x0C, 0x5C, 0x08], &mut ctx, &mut memory);
    assert!(matches!(suppressed, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[1][..2], &sentinel[..2]);
        assert_eq!(&x86.xmm[1][2..], &[0; 14]);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[4] = 1;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF5, 0x6C, 0x0C, 0x5E, 0x08], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel, "fault must not commit destination");
    }
}
#[test]
fn executes_evex_fp16_minmax_selection_exceptions_masks_and_scalar_merge() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    let sentinel = [0xA55A_A55A_A55A_A55A; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[2] = [0; 16];
        x86.xmm[3] = [0; 16];
        for (lane, a, b) in [
            (0, 0x3C00, 0x4000), // 1 < 2: select source 1.
            (1, 0x0000, 0x8000), // Equal zero: preserve source-2 sign.
            (2, 0x7E11, 0x3C00), // Source-1 QNaN: select source 2.
            (3, 0x3C00, 0xFE22), // Source-2 QNaN: preserve its payload.
            (4, 0x3C00, 0x7C01), // Source-2 SNaN remains signaling.
            (5, 0x0001, 0x3C00), // FP16 denormal remains nonzero with DAZ.
        ] {
            SmirInterpreter::set_lane(&mut x86.xmm[2], lane, 16, a);
            SmirInterpreter::set_lane(&mut x86.xmm[3], lane, 16, b);
        }
        x86.mxcsr |= 1 << 6; // DAZ does not zero AVX512-FP16 inputs.
    }

    let exit = execute_lifted_x86(&[0x62, 0xF5, 0x6C, 0x08, 0x5D, 0xCB], &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for (lane, expected) in [
            (0, 0x3C00),
            (1, 0x8000),
            (2, 0x3C00),
            (3, 0xFE22),
            (4, 0x7C01),
            (5, 0x0001),
        ] {
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], lane, 16), expected);
        }
        assert_eq!(x86.mxcsr & 0x3, 0x3, "invalid and denormal status");
        assert_eq!(&x86.xmm[1][2..], &[0; 14]);
    }

    // Inactive lanes neither inspect exceptional inputs nor access memory.
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x200);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[2] = [0x3C00_3C00_3C00_3C00; 16];
        x86.k[2] = 0;
        x86.mxcsr = 0x1F80;
    }
    let suppressed =
        execute_lifted_x86(&[0x62, 0xF5, 0x6C, 0x0A, 0x5F, 0x08], &mut ctx, &mut memory);
    assert!(matches!(suppressed, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mxcsr, 0x1F80);
        assert_eq!(&x86.xmm[1][..2], &sentinel[..2]);
        assert_eq!(&x86.xmm[1][2..], &[0; 14]);
    }

    // An unmasked invalid exception records MXCSR.IE and traps before the
    // architectural destination is committed.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[2] = [0x3C00_3C00_3C00_3C00; 16];
        x86.xmm[3] = [0x7C01_7C01_7C01_7C01; 16];
        x86.mxcsr = 0x1F80 & !(1 << 7);
    }
    let trap = execute_lifted_x86(&[0x62, 0xF5, 0x6C, 0x08, 0x5F, 0xCB], &mut ctx, &mut memory);
    assert!(matches!(
        trap,
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mxcsr & 1, 1);
        assert_eq!(x86.xmm[1], sentinel);
    }

    // Packed SAE suppresses status and traps while preserving source-2
    // SNaN bits in every selected lane.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.mxcsr = 0x1F80 & !(1 << 7);
    }
    let sae = execute_lifted_x86(&[0x62, 0xF5, 0x6C, 0x18, 0x5F, 0xCB], &mut ctx, &mut memory);
    assert!(matches!(sae, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mxcsr & 1, 0);
        for lane in 0..32u8 {
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], lane, 16), 0x7C01);
        }
    }

    // Scalar VMINSH updates only lane 0, merges lanes 1..7 from source 1,
    // and clears all architectural state above bit 127.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[2] = [0; 16];
        x86.xmm[3] = [0; 16];
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 16, 0x4000);
        SmirInterpreter::set_lane(&mut x86.xmm[3], 0, 16, 0x3C00);
        for lane in 1..8u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[2], lane, 16, 0x4400 + u64::from(lane));
        }
        x86.mxcsr = 0x1F80;
    }
    let scalar = execute_lifted_x86(&[0x62, 0xF5, 0x6E, 0x08, 0x5D, 0xCB], &mut ctx, &mut memory);
    assert!(matches!(scalar, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 16), 0x3C00);
        for lane in 1..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 16),
                0x4400 + u64::from(lane)
            );
        }
        assert_eq!(&x86.xmm[1][2..], &[0; 14]);
    }
}
/// As for the wider formats, a quiet NaN reports invalid too, and an element with
/// a NaN reports no denormal operand.
#[test]
fn fp16_minmax_reports_every_nan_and_no_denormal_beside_it() {
    const INVALID: u32 = 1 << 0;
    const DENORMAL: u32 = 1 << 1;
    for opcode in [0x5D, 0x5F] {
        for (first, second, flags) in [
            (0x7E11, 0x3C00, INVALID),
            (0x3C00, 0xFE22, INVALID),
            (0x7E11, 0x0001, INVALID),
            (0x0001, 0x7C01, INVALID),
            (0x0001, 0x3C00, DENORMAL),
            (0x3C00, 0x8001, DENORMAL),
            (0x3C00, 0x7C00, 0),
        ] {
            let mut ctx = SmirContext::new_x86_64();
            let mut memory = FlatMemory::new(0x200);
            if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                for lane in 0..8 {
                    SmirInterpreter::set_lane(&mut x86.xmm[2], lane, 16, first);
                    SmirInterpreter::set_lane(&mut x86.xmm[3], lane, 16, second);
                }
                x86.mxcsr = 0x1F80;
            }
            let bytes = [0x62, 0xF5, 0x6C, 0x08, opcode, 0xCB];
            let exit = execute_lifted_x86(&bytes, &mut ctx, &mut memory);
            assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
            let ArchRegState::X86_64(x86) = &ctx.arch_regs else {
                unreachable!("the context is one of x86-64");
            };
            assert_eq!(
                x86.mxcsr,
                0x1F80 | flags,
                "{opcode:02X} {first:04X} {second:04X}"
            );
        }
    }
}
#[test]
fn executes_evex_map5_fp16_embedded_rounding_independent_of_mxcsr() {
    for (p2, mxcsr_rounding, expected_positive, expected_negative) in [
        (0x18, 2u32, 0x3c00, 0xbc00), // RN-SAE; MXCSR requests RU.
        (0x38, 2u32, 0x3c00, 0xbc01), // RD-SAE; MXCSR requests RU.
        (0x58, 1u32, 0x3c01, 0xbc00), // RU-SAE; MXCSR requests RD.
        (0x78, 2u32, 0x3c00, 0xbc00), // RZ-SAE; MXCSR requests RU.
    ] {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(0x10);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.mxcsr = (x86.mxcsr & !(3 << 13)) | (mxcsr_rounding << 13);
            for lane in 0..32u8 {
                let negative = lane & 1 != 0;
                SmirInterpreter::set_lane(
                    &mut x86.xmm[2],
                    lane,
                    16,
                    if negative { 0xbc00 } else { 0x3c00 },
                );
                SmirInterpreter::set_lane(
                    &mut x86.xmm[3],
                    lane,
                    16,
                    if negative { 0x9000 } else { 0x1000 },
                );
            }
        }

        let result = execute_lifted_x86(&[0x62, 0xF5, 0x6C, p2, 0x58, 0xCB], &mut ctx, &mut memory);
        assert!(matches!(result, BlockResult::Exit(ExitReason::Halt)));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            for lane in 0..32u8 {
                assert_eq!(
                    SmirInterpreter::get_lane(&x86.xmm[1], lane, 16),
                    if lane & 1 != 0 {
                        expected_negative
                    } else {
                        expected_positive
                    },
                    "P2={p2:#04x}, lane={lane}"
                );
            }
        }
    }
}
#[test]
fn lifted_evex_fp16_sqrt_executes_masks_merges_aliases_and_suppresses_faults() {
    let expected = |raw: u16, rounding: u8| {
        SmirInterpreter::x86_f32_to_fp16(SmirInterpreter::x86_fp16_to_f32(raw).sqrt(), rounding)
    };
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    let sentinel = [0xA55A_A55A_A55A_A55A; 16];
    let mask = 0xA55A_C33Cu64;
    let flags_before = 0xCD7;
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        for lane in 0..32u8 {
            SmirInterpreter::set_lane(
                &mut x86.xmm[19],
                lane,
                16,
                u64::from([0x0000u16, 0x3C00, 0x4400, 0x4880][usize::from(lane & 3)]),
            );
        }
        x86.k[3] = mask;
    }
    execute_lifted_x86(&[0x62, 0xA5, 0x7C, 0xCB, 0x51, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..32u8 {
            let input = [0x0000u16, 0x3C00, 0x4400, 0x4880][usize::from(lane & 3)];
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[17], lane, 16),
                if mask & (1u64 << lane) != 0 {
                    u64::from(expected(input, 0))
                } else {
                    0
                },
                "VSQRTPH lane {lane}",
            );
        }
        assert_eq!(&x86.xmm[17][8..], &[0; 8]);
    }

    // Scalar masking applies only to lane 0; lanes 1..7 always merge from
    // SRC1 and all state above bit 127 is cleared.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.xmm[18] = [0; 16];
        x86.xmm[19] = [0; 16];
        for lane in 0..8u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[18], lane, 16, 0x1100 + u64::from(lane));
        }
        SmirInterpreter::set_lane(&mut x86.xmm[19], 0, 16, 0x4400);
        x86.k[3] = 1;
    }
    execute_lifted_x86(&[0x62, 0xA5, 0x6E, 0x83, 0x51, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[17], 0, 16), 0x4000);
        for lane in 1..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[17], lane, 16),
                0x1100 + u64::from(lane),
            );
        }
        assert_eq!(&x86.xmm[17][2..], &[0; 14]);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.k[3] = 0;
    }
    execute_lifted_x86(&[0x62, 0xA5, 0x6E, 0x03, 0x51, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[17], 0, 16), 0xA55A);
        for lane in 1..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[17], lane, 16),
                0x1100 + u64::from(lane),
            );
        }
    }

    // All architectural operands may alias; source bits are snapshotted
    // before the scalar XMM reconstruction clears upper state.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[8] = [0; 16];
        for lane in 0..8u8 {
            SmirInterpreter::set_lane(
                &mut x86.xmm[8],
                lane,
                16,
                if lane == 0 {
                    0x4880
                } else {
                    0x2200 + u64::from(lane)
                },
            );
        }
    }
    execute_lifted_x86(&[0x62, 0x55, 0x3E, 0x08, 0x51, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[8], 0, 16), 0x4200);
        for lane in 1..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[8], lane, 16),
                0x2200 + u64::from(lane),
            );
        }
        assert_eq!(&x86.xmm[8][2..], &[0; 14]);
    }

    // Type E2/E3 mask fault suppression applies to both packed broadcast
    // and scalar memory operands, and faults precede destination writes.
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x200);
    for (bytes, dst, mask_reg) in [
        (&[0x62, 0xF5, 0x7C, 0x5A, 0x51, 0x08][..], 1usize, 2usize),
        (&[0x62, 0xF5, 0x6E, 0x0A, 0x51, 0x08][..], 1usize, 2usize),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[dst] = sentinel;
            x86.k[mask_reg] = 0;
        }
        let suppressed = execute_lifted_x86(bytes, &mut ctx, &mut memory);
        assert!(matches!(suppressed, BlockResult::Exit(ExitReason::Halt)));

        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[dst] = sentinel;
            x86.k[mask_reg] = 1;
        }
        let fault = execute_lifted_x86(bytes, &mut ctx, &mut memory);
        assert!(matches!(
            fault,
            BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
        ));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[dst], sentinel);
        }
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_evex_vmovsh_executes_aliases_masks_load_store_and_fault_suppression() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    let sentinel = [0xA55A_A55A_A55A_A55A; 16];
    let flags_before = 0xCD7;
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[2] = [0; 16];
        x86.xmm[3] = [0; 16];
        SmirInterpreter::set_lane(&mut x86.xmm[3], 0, 16, 0x4567);
        for lane in 1..8u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[2], lane, 16, 0x1200 + u64::from(lane));
        }
    }
    execute_lifted_x86(&[0x62, 0xF5, 0x6E, 0x08, 0x10, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 16), 0x4567);
        for lane in 1..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 16),
                0x1200 + u64::from(lane),
            );
        }
        assert_eq!(&x86.xmm[1][2..], &[0; 14]);
    }

    // The opcode 11h register alias accepts complete operand aliasing.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[8] = [0; 16];
        for lane in 0..8u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[8], lane, 16, 0x2200 + u64::from(lane));
        }
    }
    execute_lifted_x86(&[0x62, 0x55, 0x3E, 0x08, 0x11, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[8], lane, 16),
                0x2200 + u64::from(lane),
            );
        }
        assert_eq!(&x86.xmm[8][2..], &[0; 14]);
    }

    // A masked-off register move merges or zeroes only the low lane;
    // lanes 1..=7 still come from SRC1.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[2] = 0;
    }
    execute_lifted_x86(&[0x62, 0xF5, 0x6E, 0x0A, 0x10, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 16), 0xA55A);
        for lane in 1..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 16),
                0x1200 + u64::from(lane),
            );
        }
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
    }
    execute_lifted_x86(&[0x62, 0xF5, 0x6E, 0x8A, 0x10, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 16), 0);
        for lane in 1..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 16),
                0x1200 + u64::from(lane),
            );
        }
    }

    memory.write(0x100, &0xBEEFu16.to_le_bytes()).unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
    }
    execute_lifted_x86(&[0x62, 0xF5, 0x7E, 0x08, 0x10, 0x08], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 16), 0xBEEF);
        assert_eq!(&x86.xmm[1][1..], &[0; 15]);
    }

    // Type E5 suppresses masked-off memory accesses. A two-operand load
    // still clears everything above the selected low lane when it retires.
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x200);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[2] = 0;
    }
    let suppressed =
        execute_lifted_x86(&[0x62, 0xF5, 0x7E, 0x0A, 0x10, 0x08], &mut ctx, &mut memory);
    assert!(matches!(suppressed, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 16), 0xA55A);
        assert_eq!(&x86.xmm[1][1..], &[0; 15]);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[2] = 1;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF5, 0x7E, 0x0A, 0x10, 0x08], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
    }

    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x100);
    memory.write(0x100, &[0xAA, 0xBB]).unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = [0; 16];
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 16, 0x1234);
        x86.k[2] = 0;
    }
    execute_lifted_x86(&[0x62, 0xF5, 0x7E, 0x0A, 0x11, 0x10], &mut ctx, &mut memory);
    let mut stored = [0u8; 2];
    memory.read(0x100, &mut stored).unwrap();
    assert_eq!(stored, [0xAA, 0xBB]);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[2] = 1;
    }
    execute_lifted_x86(&[0x62, 0xF5, 0x7E, 0x0A, 0x11, 0x10], &mut ctx, &mut memory);
    memory.read(0x100, &mut stored).unwrap();
    assert_eq!(u16::from_le_bytes(stored), 0x1234);

    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x200);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[2] = 0;
    }
    let suppressed =
        execute_lifted_x86(&[0x62, 0xF5, 0x7E, 0x0A, 0x11, 0x10], &mut ctx, &mut memory);
    assert!(matches!(suppressed, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[2] = 1;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF5, 0x7E, 0x0A, 0x11, 0x10], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: true, .. })
    ));

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_evex_fp16_scalar_arithmetic_executes_ops_masks_aliases_and_faults() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    let sentinel = [0xA55A_A55A_A55A_A55A; 16];
    let flags_before = 0xCD7;
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    for (opcode, first, second, expected) in [
        (0x58, 0x3C00u16, 0x4000u16, 0x4200u16), // 1 + 2 = 3
        (0x59, 0x4200, 0x4000, 0x4600),          // 3 * 2 = 6
        (0x5C, 0x4500, 0x4000, 0x4200),          // 5 - 2 = 3
        (0x5E, 0x4600, 0x4000, 0x4200),          // 6 / 2 = 3
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[1] = sentinel;
            x86.xmm[2] = [0; 16];
            x86.xmm[3] = [0; 16];
            for lane in 0..8u8 {
                SmirInterpreter::set_lane(
                    &mut x86.xmm[2],
                    lane,
                    16,
                    if lane == 0 {
                        u64::from(first)
                    } else {
                        0x1100 + u64::from(lane)
                    },
                );
            }
            SmirInterpreter::set_lane(&mut x86.xmm[3], 0, 16, u64::from(second));
            x86.mxcsr = 0x1F80;
        }
        execute_lifted_x86(
            &[0x62, 0xF5, 0x6E, 0x08, opcode, 0xCB],
            &mut ctx,
            &mut memory,
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], 0, 16),
                u64::from(expected),
                "scalar FP16 opcode {opcode:#04x}",
            );
            for lane in 1..8u8 {
                assert_eq!(
                    SmirInterpreter::get_lane(&x86.xmm[1], lane, 16),
                    0x1100 + u64::from(lane),
                );
            }
            assert_eq!(&x86.xmm[1][2..], &[0; 14]);
            assert_eq!(
                x86.mxcsr, 0x1F80,
                "scalar FP16 opcode {opcode:#04x} evaluated an upper temporary lane"
            );
        }
    }

    // The low destination lane observes merge/zero masking independently
    // of the seven upper lanes, which always come from SRC1.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[2] = [0; 16];
        x86.xmm[3] = [0; 16];
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 16, 0x3C00);
        SmirInterpreter::set_lane(&mut x86.xmm[3], 0, 16, 0x4000);
        for lane in 1..8u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[2], lane, 16, 0x3300 + u64::from(lane));
        }
        x86.k[2] = 0;
    }
    execute_lifted_x86(&[0x62, 0xF5, 0x6E, 0x0A, 0x58, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 16), 0xA55A);
        for lane in 1..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 16),
                0x3300 + u64::from(lane),
            );
        }
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[2] = 0;
    }
    execute_lifted_x86(&[0x62, 0xF5, 0x6E, 0x8A, 0x59, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 16), 0);
        for lane in 1..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 16),
                0x3300 + u64::from(lane),
            );
        }
    }

    // All operands may alias without consuming reconstructed destination
    // lanes as inputs to the scalar operation.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[8] = [0; 16];
        SmirInterpreter::set_lane(&mut x86.xmm[8], 0, 16, 0x4000);
        for lane in 1..8u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[8], lane, 16, 0x4400 + u64::from(lane));
        }
    }
    execute_lifted_x86(&[0x62, 0x55, 0x3E, 0x08, 0x58, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[8], 0, 16), 0x4400);
        for lane in 1..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[8], lane, 16),
                0x4400 + u64::from(lane),
            );
        }
        assert_eq!(&x86.xmm[8][2..], &[0; 14]);
    }

    // Type E3 all-zero masking suppresses the scalar source read; an
    // active mask faults before any destination lane is committed.
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x200);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[2] = 0;
    }
    let suppressed =
        execute_lifted_x86(&[0x62, 0xF5, 0x6E, 0x0A, 0x5E, 0x08], &mut ctx, &mut memory);
    assert!(matches!(suppressed, BlockResult::Exit(ExitReason::Halt)));

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[2] = 1;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF5, 0x6E, 0x0A, 0x5E, 0x08], &mut ctx, &mut memory);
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
