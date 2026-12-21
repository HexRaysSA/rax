use super::*;

#[test]
fn executes_evex_compress_expand_all_elements_aliases_dense_memory_and_faults() {
    let cases = [
        (
            &[0x62, 0xF2, 0x7D, 0x09, 0x63, 0xD1][..],
            true,
            8u32,
            16u8,
            1usize,
            2usize,
            1usize,
            false,
        ),
        (
            &[0x62, 0xF2, 0xFD, 0xAB, 0x63, 0xEC][..],
            true,
            16,
            16,
            4,
            5,
            3,
            true,
        ),
        (
            &[0x62, 0xA2, 0x7D, 0x4A, 0x8B, 0xD1][..],
            true,
            32,
            16,
            17,
            18,
            2,
            false,
        ),
        (
            &[0x62, 0xF2, 0xFD, 0x89, 0x8B, 0xD9][..],
            true,
            64,
            2,
            1,
            3,
            1,
            true,
        ),
        (
            &[0x62, 0xF2, 0x7D, 0x2B, 0x8A, 0xF4][..],
            true,
            32,
            8,
            4,
            6,
            3,
            false,
        ),
        (
            &[0x62, 0xA2, 0xFD, 0xCA, 0x8A, 0xD9][..],
            true,
            64,
            8,
            17,
            19,
            2,
            true,
        ),
        (
            &[0x62, 0xF2, 0x7D, 0x09, 0x62, 0xCA][..],
            false,
            8,
            16,
            1,
            2,
            1,
            false,
        ),
        (
            &[0x62, 0xF2, 0xFD, 0xAB, 0x62, 0xE5][..],
            false,
            16,
            16,
            4,
            5,
            3,
            true,
        ),
        (
            &[0x62, 0xA2, 0x7D, 0x4A, 0x89, 0xCA][..],
            false,
            32,
            16,
            17,
            18,
            2,
            false,
        ),
        (
            &[0x62, 0xF2, 0xFD, 0x89, 0x89, 0xCB][..],
            false,
            64,
            2,
            1,
            3,
            1,
            true,
        ),
        (
            &[0x62, 0xF2, 0x7D, 0x2B, 0x88, 0xE6][..],
            false,
            32,
            8,
            4,
            6,
            3,
            false,
        ),
        (
            &[0x62, 0xA2, 0xFD, 0xCA, 0x88, 0xCB][..],
            false,
            64,
            8,
            17,
            19,
            2,
            true,
        ),
    ];
    let mut memory = FlatMemory::new(0x400);
    for (bytes, compress, bits, lanes, dst, src, mask_reg, zeroing) in cases {
        let mask = match lanes {
            2 => 0b10,
            8 => 0b1010_0101,
            16 => 0b1010_0101_1100_0011,
            _ => unreachable!(),
        };
        let mut source = [0x1111_1111_1111_1111; 16];
        let mut old = [0x2222_2222_2222_2222; 16];
        for lane in 0..lanes {
            SmirInterpreter::set_lane(&mut source, lane, bits, u64::from(lane) + 1);
            SmirInterpreter::set_lane(&mut old, lane, bits, u64::from(lane) + 0x80);
        }
        let mut expected = [0u64; 16];
        if compress {
            let mut output = 0;
            for lane in 0..lanes {
                if mask & (1u64 << lane) != 0 {
                    SmirInterpreter::set_lane(
                        &mut expected,
                        output,
                        bits,
                        SmirInterpreter::get_lane(&source, lane, bits),
                    );
                    output += 1;
                }
            }
            if !zeroing {
                for lane in output..lanes {
                    SmirInterpreter::set_lane(
                        &mut expected,
                        lane,
                        bits,
                        SmirInterpreter::get_lane(&old, lane, bits),
                    );
                }
            }
        } else {
            let mut input = 0;
            for lane in 0..lanes {
                if mask & (1u64 << lane) != 0 {
                    SmirInterpreter::set_lane(
                        &mut expected,
                        lane,
                        bits,
                        SmirInterpreter::get_lane(&source, input, bits),
                    );
                    input += 1;
                } else if !zeroing {
                    SmirInterpreter::set_lane(
                        &mut expected,
                        lane,
                        bits,
                        SmirInterpreter::get_lane(&old, lane, bits),
                    );
                }
            }
        }

        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[dst] = old;
            x86.xmm[src] = source;
            x86.k[mask_reg] = mask;
        }
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[dst], expected, "case {bytes:02X?}");
        }
    }

    // Source/destination aliasing uses the complete original register.
    let mut ctx = SmirContext::new_x86_64();
    let mut alias = [0u64; 16];
    for lane in 0..16u8 {
        SmirInterpreter::set_lane(&mut alias, lane, 8, u64::from(lane) + 1);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = alias;
        x86.k[1] = 0b1010_0101_1100_0011;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x09, 0x63, 0xC9], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let selected = [1u8, 2, 7, 8, 9, 11, 14, 16];
        for (lane, value) in selected.into_iter().enumerate() {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane as u8, 8),
                u64::from(value)
            );
        }
    }

    // Dense memory stores contain only selected elements, in source order.
    memory.write(0x100, &[0xCC; 64]).unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        let mut source = [0u64; 16];
        for lane in 0..16u8 {
            SmirInterpreter::set_lane(&mut source, lane, 32, u64::from(lane) + 100);
        }
        x86.xmm[18] = source;
        x86.k[2] = (1 << 0) | (1 << 3) | (1 << 5);
    }
    execute_lifted_x86(&[0x62, 0xE2, 0x7D, 0x4A, 0x8B, 0x10], &mut ctx, &mut memory);
    let mut stored = [0u8; 16];
    memory.read(0x100, &mut stored).unwrap();
    assert_eq!(
        &stored[..12],
        &[100u32, 103, 105].map(u32::to_le_bytes).concat()
    );
    assert_eq!(&stored[12..], &[0xCC; 4]);

    // Dense memory loads are distributed to sparse destination lanes.
    memory
        .write(0x180, &[11u32, 22, 33].map(u32::to_le_bytes).concat())
        .unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x180);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = [0xDEAD_BEEF_DEAD_BEEF; 16];
        x86.k[2] = (1 << 0) | (1 << 3) | (1 << 5);
    }
    execute_lifted_x86(&[0x62, 0xE2, 0x7D, 0xCA, 0x89, 0x08], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[17], lane, 32),
                match lane {
                    0 => 11,
                    3 => 22,
                    5 => 33,
                    _ => 0,
                }
            );
        }
        assert_eq!(&x86.xmm[17][8..], &[0; 8]);
    }

    // A faulting expand leaves the architectural destination unchanged;
    // a faulting compress may have completed earlier dense stores.
    memory.write(0x3FF, &[0x5A]).unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x3FF);
    let sentinel = [0x4242_4242_4242_4242; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[1] = 0b11;
    }
    let load_fault =
        execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x09, 0x62, 0x08], &mut ctx, &mut memory);
    assert!(matches!(
        load_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = alias;
        x86.k[1] = 0b11;
    }
    let store_fault =
        execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x09, 0x63, 0x10], &mut ctx, &mut memory);
    assert!(matches!(
        store_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: true, .. })
    ));
    let mut first = [0u8; 1];
    memory.read(0x3FF, &mut first).unwrap();
    assert_eq!(first[0], 1);
}
#[test]
fn executes_evex_packed_rotates_counts_masks_aliases_broadcasts_and_faults() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    let flags_before = 0xCD7;
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Immediate D-word rotate covers count reduction and upper-state zeroing.
    let dwords = [0x0123_4567u32, 0x8000_0001, 0xFFFF_FFFF, 0x1357_9BDF];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [0xCCCC_CCCC_CCCC_CCCC; 16];
        for (lane, value) in dwords.into_iter().enumerate() {
            SmirInterpreter::set_lane(&mut x86.xmm[2], lane as u8, 32, u64::from(value));
        }
    }
    execute_lifted_x86(
        &[0x62, 0xF1, 0x75, 0x08, 0x72, 0xCA, 39],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for (lane, value) in dwords.into_iter().enumerate() {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane as u8, 32),
                u64::from(value.rotate_left(39 % 32))
            );
        }
        assert_eq!(&x86.xmm[1][2..], &[0; 14]);
    }

    // Per-lane counts use the complete element and reduce modulo its width.
    let counts = [0u32, 1, 32, 255];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..4u8 {
            SmirInterpreter::set_lane(
                &mut x86.xmm[2],
                lane,
                32,
                u64::from(dwords[usize::from(lane)]),
            );
            SmirInterpreter::set_lane(
                &mut x86.xmm[3],
                lane,
                32,
                u64::from(counts[usize::from(lane)]),
            );
        }
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x08, 0x15, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..4usize {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane as u8, 32),
                u64::from(dwords[lane].rotate_left(counts[lane] % 32))
            );
        }
    }

    // All three operands may alias; reads must be snapshotted before write.
    let mut alias = [0u64; 16];
    for (lane, value) in [1u32, 7, 31, 0x8000_0001].into_iter().enumerate() {
        SmirInterpreter::set_lane(&mut alias, lane as u8, 32, u64::from(value));
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = alias;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x75, 0x08, 0x15, 0xC9], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..4u8 {
            let value = SmirInterpreter::get_lane(&alias, lane, 32) as u32;
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 32),
                u64::from(value.rotate_left(value % 32))
            );
        }
    }

    // Merge masking and right rotation preserve inactive destination lanes.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[5] = [0xA5A5_A5A5_A5A5_A5A5; 16];
        for lane in 0..4u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[6], lane, 32, 1u64 << lane);
        }
        x86.k[1] = 0b0101;
    }
    execute_lifted_x86(
        &[0x62, 0xF1, 0x55, 0x09, 0x72, 0xC6, 5],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..4u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[5], lane, 32),
                if lane & 1 == 0 {
                    u64::from((1u32 << lane).rotate_right(5))
                } else {
                    0xA5A5_A5A5
                }
            );
        }
    }

    // Compressed disp8 broadcast plus zero masking.
    memory.write(508, &0x8000_0001u32.to_le_bytes()).unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = [u64::MAX; 16];
        x86.k[2] = 0b1010_0101;
    }
    execute_lifted_x86(
        &[0x62, 0xF1, 0x65, 0xBA, 0x72, 0x48, 0x7F, 31],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[3], lane, 32),
                if 0b1010_0101 & (1 << lane) != 0 {
                    u64::from(0x8000_0001u32.rotate_left(31))
                } else {
                    0
                }
            );
        }
        assert_eq!(&x86.xmm[3][4..], &[0; 12]);
    }

    // E4 suppresses all memory access for an all-zero mask. If one lane is
    // active, a fault occurs before the architectural destination commits.
    let sentinel = [0x4242_4242_4242_4242; 16];
    let mut architectural_sentinel = [0u64; 16];
    architectural_sentinel[..8].copy_from_slice(&sentinel[..8]);
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x3FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[5] = sentinel;
        x86.xmm[6] = alias;
        x86.k[2] = 0;
    }
    let suppressed = execute_lifted_x86(
        &[0x62, 0xF2, 0x4D, 0x5A, 0x14, 0x68, 0x01],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(suppressed, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[5], architectural_sentinel);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[2] = 1;
    }
    let fault = execute_lifted_x86(
        &[0x62, 0xF2, 0x4D, 0x5A, 0x14, 0x68, 0x01],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[5], architectural_sentinel);
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn executes_evex_ternary_logic_all_tables_masks_aliases_memory_and_faults() {
    fn ternary(a: u64, b: u64, c: u64, imm: u8) -> u64 {
        let mut out = 0u64;
        for bit in 0..64 {
            let index = (((a >> bit) & 1) << 2) | (((b >> bit) & 1) << 1) | ((c >> bit) & 1);
            out |= u64::from((imm >> index) & 1) << bit;
        }
        out
    }

    let a = [0x0123_4567_89AB_CDEFu64, 0xFFFF_0000_AAAA_5555];
    let b = [0x1357_9BDF_2468_ACE0u64, 0x0F0F_F0F0_3333_CCCC];
    let c = [0xCAFE_BABE_DEAD_BEEFu64, 0x55AA_55AA_FF00_00FF];
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    let flags_before = 0xCD7;
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Exhaust the complete imm8 truth-table space. Destination input A is
    // read before the same architectural register is overwritten.
    for imm in 0u8..=u8::MAX {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[1] = [0xCCCC_CCCC_CCCC_CCCC; 16];
            x86.xmm[1][..2].copy_from_slice(&a);
            x86.xmm[2][..2].copy_from_slice(&b);
            x86.xmm[3][..2].copy_from_slice(&c);
        }
        execute_lifted_x86(
            &[0x62, 0xF3, 0x6D, 0x08, 0x25, 0xCB, imm],
            &mut ctx,
            &mut memory,
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[1][0], ternary(a[0], b[0], c[0], imm), "imm={imm}");
            assert_eq!(x86.xmm[1][1], ternary(a[1], b[1], c[1], imm), "imm={imm}");
            assert_eq!(&x86.xmm[1][2..], &[0; 14], "imm={imm}");
        }
    }

    // High YMM registers, Q-word granularity, and zero masking.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[20] = [0xAAAA_AAAA_AAAA_AAAA; 16];
        x86.xmm[21][..4].copy_from_slice(&[
            0x1111_1111_1111_1111,
            0x2222_2222_2222_2222,
            0x3333_3333_3333_3333,
            0x4444_4444_4444_4444,
        ]);
        x86.xmm[22][..4].copy_from_slice(&[
            0xFFFF_0000_FFFF_0000,
            0x0000_FFFF_0000_FFFF,
            0x55AA_55AA_55AA_55AA,
            0xAA55_AA55_AA55_AA55,
        ]);
        x86.k[3] = 0b0101;
    }
    let old = [0xAAAA_AAAA_AAAA_AAAAu64; 4];
    let src2 = [
        0x1111_1111_1111_1111u64,
        0x2222_2222_2222_2222,
        0x3333_3333_3333_3333,
        0x4444_4444_4444_4444,
    ];
    let src3 = [
        0xFFFF_0000_FFFF_0000u64,
        0x0000_FFFF_0000_FFFF,
        0x55AA_55AA_55AA_55AA,
        0xAA55_AA55_AA55_AA55,
    ];
    execute_lifted_x86(
        &[0x62, 0xA3, 0xD5, 0xA3, 0x25, 0xE6, 0xE2],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..4usize {
            assert_eq!(
                x86.xmm[20][lane],
                if lane & 1 == 0 {
                    ternary(old[lane], src2[lane], src3[lane], 0xE2)
                } else {
                    0
                }
            );
        }
        assert_eq!(&x86.xmm[20][4..], &[0; 12]);
    }

    // E4 broadcast source uses compressed disp8 and preserves inactive
    // destination lanes under merge masking.
    memory.write(508, &0x8000_0001u32.to_le_bytes()).unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::R13)), 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = [0xA5A5_A5A5_A5A5_A5A5; 16];
        x86.xmm[18] = [0x5A5A_5A5A_5A5A_5A5A; 16];
        x86.k[7] = 0x5555;
    }
    execute_lifted_x86(
        &[0x62, 0xC3, 0x6D, 0x57, 0x25, 0x4D, 0x7F, 0xE4],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[17], lane, 32),
                if lane & 1 == 0 {
                    ternary(0xA5A5_A5A5, 0x5A5A_5A5A, 0x8000_0001, 0xE4) & 0xFFFF_FFFF
                } else {
                    0xA5A5_A5A5
                }
            );
        }
        assert_eq!(&x86.xmm[17][8..], &[0; 8]);
    }

    // An all-zero mask suppresses the out-of-range broadcast access; an
    // active lane faults before any architectural destination write.
    let mut sentinel = [0u64; 16];
    sentinel[..8].fill(0x4242_4242_4242_4242);
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::R13)), 0x204);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.k[7] = 0;
    }
    let suppressed = execute_lifted_x86(
        &[0x62, 0xC3, 0x6D, 0x57, 0x25, 0x4D, 0x7F, 0xE4],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(suppressed, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[17], sentinel);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[7] = 1;
    }
    let fault = execute_lifted_x86(
        &[0x62, 0xC3, 0x6D, 0x57, 0x25, 0x4D, 0x7F, 0xE4],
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
fn executes_evex_packed_funnel_shifts_all_forms_masks_memory_and_faults() {
    fn reference(src: u64, fill: u64, count: u64, bits: u32, left: bool) -> u64 {
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let count = (count % u64::from(bits)) as u32;
        if count == 0 {
            src & mask
        } else if left {
            ((src << count) | (fill >> (bits - count))) & mask
        } else {
            (src >> count) | ((fill << (bits - count)) & mask)
        }
    }

    let cases = [
        (
            &[0x62, 0xF3, 0xED, 0x08, 0x70, 0xCB, 23][..],
            16,
            true,
            false,
            23,
        ),
        (
            &[0x62, 0xF3, 0x6D, 0x08, 0x71, 0xCB, 47][..],
            32,
            true,
            false,
            47,
        ),
        (
            &[0x62, 0xF3, 0xED, 0x08, 0x71, 0xCB, 79][..],
            64,
            true,
            false,
            79,
        ),
        (
            &[0x62, 0xF3, 0xED, 0x08, 0x72, 0xCB, 17][..],
            16,
            false,
            false,
            17,
        ),
        (
            &[0x62, 0xF3, 0x6D, 0x08, 0x73, 0xCB, 39][..],
            32,
            false,
            false,
            39,
        ),
        (
            &[0x62, 0xF3, 0xED, 0x08, 0x73, 0xCB, 65][..],
            64,
            false,
            false,
            65,
        ),
        (&[0x62, 0xF2, 0xED, 0x08, 0x70, 0xCB][..], 16, true, true, 0),
        (&[0x62, 0xF2, 0x6D, 0x08, 0x71, 0xCB][..], 32, true, true, 0),
        (&[0x62, 0xF2, 0xED, 0x08, 0x71, 0xCB][..], 64, true, true, 0),
        (
            &[0x62, 0xF2, 0xED, 0x08, 0x72, 0xCB][..],
            16,
            false,
            true,
            0,
        ),
        (
            &[0x62, 0xF2, 0x6D, 0x08, 0x73, 0xCB][..],
            32,
            false,
            true,
            0,
        ),
        (
            &[0x62, 0xF2, 0xED, 0x08, 0x73, 0xCB][..],
            64,
            false,
            true,
            0,
        ),
    ];
    let flags_before = 0xCD7;
    let mut memory = FlatMemory::new(0x400);
    for (bytes, bits, left, variable, immediate) in cases {
        let mut ctx = SmirContext::new_x86_64();
        ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
        ctx.flags.lazy = None;
        let lanes = 128 / bits;
        let mut old = [0u64; 16];
        let mut second = [0u64; 16];
        let mut third = [0u64; 16];
        for lane in 0..lanes as u8 {
            SmirInterpreter::set_lane(
                &mut old,
                lane,
                bits,
                0xA5A5_A5A5_A5A5_A5A5u64.rotate_left(u32::from(lane)),
            );
            SmirInterpreter::set_lane(
                &mut second,
                lane,
                bits,
                0x1357_9BDF_2468_ACE0u64.rotate_right(u32::from(lane)),
            );
            SmirInterpreter::set_lane(
                &mut third,
                lane,
                bits,
                if variable {
                    [0, 1, u64::from(bits), u64::MAX][usize::from(lane) & 3]
                } else {
                    0xCAFE_BABE_DEAD_BEEFu64.rotate_left(u32::from(lane))
                },
            );
        }
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[1] = old;
            x86.xmm[2] = second;
            x86.xmm[3] = third;
        }
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            for lane in 0..lanes as u8 {
                let primary =
                    SmirInterpreter::get_lane(if variable { &old } else { &second }, lane, bits);
                let fill =
                    SmirInterpreter::get_lane(if variable { &second } else { &third }, lane, bits);
                let count = if variable {
                    SmirInterpreter::get_lane(&third, lane, bits)
                } else {
                    immediate
                };
                assert_eq!(
                    SmirInterpreter::get_lane(&x86.xmm[1], lane, bits),
                    reference(primary, fill, count, bits, left),
                    "bits={bits} left={left} variable={variable} lane={lane}"
                );
            }
            assert_eq!(&x86.xmm[1][2..], &[0; 14]);
        }
        ctx.flags.materialize_all();
        assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
    }

    // Broadcast source, compressed disp8, zero mask, and E4 fault behavior.
    let mut ctx = SmirContext::new_x86_64();
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    memory.write(508, &0x8000_0001u32.to_le_bytes()).unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[4] = [u64::MAX; 16];
        x86.xmm[5] = [0x1234_5678_9ABC_DEF0; 16];
        x86.k[2] = 0b0101_1010;
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x55, 0xBA, 0x71, 0x60, 0x7F, 31],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..8u8 {
            let primary = SmirInterpreter::get_lane(&x86.xmm[5], lane, 32);
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[4], lane, 32),
                if 0b0101_1010 & (1 << lane) != 0 {
                    reference(primary, 0x8000_0001, 31, 32, true)
                } else {
                    0
                }
            );
        }
        assert_eq!(&x86.xmm[4][4..], &[0; 12]);
    }

    let mut sentinel = [0u64; 16];
    sentinel[..4].fill(0x4242_4242_4242_4242);
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x204);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[4] = sentinel;
        x86.k[2] = 0;
    }
    let suppressed = execute_lifted_x86(
        &[0x62, 0xF3, 0x55, 0xBA, 0x71, 0x60, 0x7F, 31],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(suppressed, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[4], [0; 16]);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[4] = sentinel;
        x86.k[2] = 1;
    }
    let fault = execute_lifted_x86(
        &[0x62, 0xF3, 0x55, 0xBA, 0x71, 0x60, 0x7F, 31],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[4], sentinel);
    }
}
#[test]
fn executes_evex_multishift_qb_controls_masks_broadcast_and_e4nf_faults() {
    let controls = [
        0u8, 1, 7, 8, 15, 31, 56, 63, 64, 65, 71, 72, 79, 95, 120, 127,
    ];
    let sources = [0x0123_4567_89AB_CDEFu64, 0xFEDC_BA98_7654_3210];
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for (lane, control) in controls.into_iter().enumerate() {
            SmirInterpreter::set_lane(&mut x86.xmm[2], lane as u8, 8, u64::from(control));
        }
        x86.xmm[3][..2].copy_from_slice(&sources);
        x86.xmm[1] = [u64::MAX; 16];
    }
    execute_lifted_x86(&[0x62, 0xF2, 0xED, 0x08, 0x83, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 8),
                sources[usize::from(lane / 8)]
                    .rotate_right(u32::from(controls[usize::from(lane)] & 63))
                    & 0xFF
            );
        }
        assert_eq!(&x86.xmm[1][2..], &[0; 14]);
    }

    // Broadcast supplies the same qword to every block; byte-granular
    // merge masking preserves inactive destination bytes.
    memory
        .write(1016, &0x8040_2010_0804_0201u64.to_le_bytes())
        .unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::R13)), 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = [0xA5A5_A5A5_A5A5_A5A5; 16];
        for lane in 0..64u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[18], lane, 8, u64::from(lane));
        }
        x86.k[7] = 0x5555_5555_5555_5555;
    }
    execute_lifted_x86(
        &[0x62, 0xC2, 0xED, 0x57, 0x83, 0x4D, 0x7F],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..64u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[17], lane, 8),
                if lane & 1 == 0 {
                    0x8040_2010_0804_0201u64.rotate_right(u32::from(lane & 63)) & 0xFF
                } else {
                    0xA5
                }
            );
        }
        assert_eq!(&x86.xmm[17][8..], &[0; 8]);
    }

    // E4NF performs the complete full-vector access even when k1 is zero.
    let sentinel = [0x4242_4242_4242_4242; 16];
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x3C0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[31] = sentinel;
        x86.k[1] = 0;
    }
    let fault = execute_lifted_x86(
        &[0x62, 0x62, 0x8D, 0xC1, 0x83, 0x78, 0x01],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[31], sentinel);
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
