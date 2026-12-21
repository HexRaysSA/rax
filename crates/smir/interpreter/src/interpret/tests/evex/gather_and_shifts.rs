use super::*;

#[test]
fn lifted_vex_evex_gather_executes_vsib_masks_and_restartable_faults() {
    fn packed_lanes(values: &[u64], bits: u32, fill: u64) -> VecValue {
        let mut out = [fill; 16];
        for (lane, value) in values.iter().copied().enumerate() {
            SmirInterpreter::set_lane(&mut out, lane as u8, bits, value);
        }
        out
    }

    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k3 = VReg::Arch(ArchReg::X86(X86Reg::K(3)));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // VEX.256 VPGATHERDD uses signed dword indices, the sign bit of each
    // dword mask element, and scale four. Inactive lanes retain DEST.
    let base = 0x100u64;
    let indices = [0i32, 1, -1, 3, 4, 5, 6, 7];
    let gathered = [
        0x1000_0000u32,
        0x1000_0001,
        0x1000_00FF,
        0x1000_0003,
        0x1000_0004,
        0x1000_0005,
        0x1000_0006,
        0x1000_0007,
    ];
    for (index, value) in indices.into_iter().zip(gathered) {
        memory
            .write(
                base.wrapping_add_signed(i64::from(index) * 4),
                &value.to_le_bytes(),
            )
            .unwrap();
    }
    let old = (0..8).map(|lane| 0xA000_0000u64 + lane).collect::<Vec<_>>();
    let active = [true, false, true, false, true, true, false, true];
    let masks = active
        .into_iter()
        .map(|set| {
            if set {
                u64::from(u32::MAX)
            } else {
                0x7FFF_FFFF
            }
        })
        .collect::<Vec<_>>();
    ctx.write_vreg(rax, base);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = packed_lanes(&masks, 32, u64::MAX);
        x86.xmm[2] = packed_lanes(
            &indices
                .into_iter()
                .map(|value| u64::from(value as u32))
                .collect::<Vec<_>>(),
            32,
            0,
        );
        x86.xmm[3] = packed_lanes(&old, 32, u64::MAX);
    }
    assert!(matches!(
        execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x90, 0x1C, 0x90], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[3], lane, 32),
                if active[lane as usize] {
                    u64::from(gathered[lane as usize])
                } else {
                    old[lane as usize]
                }
            );
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], lane, 32), 0);
        }
        assert!(x86.xmm[3][4..].iter().all(|word| *word == 0));
        assert!(x86.xmm[1][4..].iter().all(|word| *word == 0));
    }

    // A 67h override truncates the GPR base and performs VSIB arithmetic
    // modulo 2^32 before memory access. FS is added after ordinary 64-bit
    // base/index/displacement arithmetic in the segment-prefixed form.
    memory.write(0x44, &0x4455_6677u32.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0xFFFF_FFFF_0000_0040);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = packed_lanes(&[u64::from(u32::MAX)], 32, 0);
        x86.xmm[2] = [0; 16];
        x86.xmm[3] = [0; 16];
    }
    assert!(matches!(
        execute_lifted_x86(
            &[0x67, 0xC4, 0xE2, 0x75, 0x90, 0x5C, 0x90, 0x04],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[3], 0, 32), 0x4455_6677);
    }
    let fs_base = VReg::Arch(ArchReg::X86(X86Reg::FsBase));
    memory.write(0x144, &0x8899_AABBu32.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x40);
    ctx.write_vreg(fs_base, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = packed_lanes(&[u64::from(u32::MAX)], 32, 0);
    }
    assert!(matches!(
        execute_lifted_x86(
            &[0x64, 0xC4, 0xE2, 0x75, 0x90, 0x5C, 0x90, 0x04],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[3], 0, 32), 0x8899_AABB);
    }
    ctx.write_vreg(fs_base, 0);

    // A lane-two fault occurs only after lanes zero and one have committed.
    // Their mask elements are cleared; the faulting and later active mask
    // elements remain normalized to all ones for restart.
    let fault_base = 0x3F8u64;
    memory
        .write(fault_base, &0x1111_1111u32.to_le_bytes())
        .unwrap();
    memory
        .write(fault_base + 4, &0x2222_2222u32.to_le_bytes())
        .unwrap();
    ctx.write_vreg(rax, fault_base);
    let fault_indices = (0..8).map(|lane| lane as u64).collect::<Vec<_>>();
    let fault_masks = (0..8)
        .map(|lane| if lane < 4 { u64::from(u32::MAX) } else { 1 })
        .collect::<Vec<_>>();
    let sentinel = (0..8).map(|lane| 0xB000_0000u64 + lane).collect::<Vec<_>>();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = packed_lanes(&fault_masks, 32, u64::MAX);
        x86.xmm[2] = packed_lanes(&fault_indices, 32, 0);
        x86.xmm[3] = packed_lanes(&sentinel, 32, u64::MAX);
    }
    assert!(matches!(
        execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x90, 0x1C, 0x90], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[3], 0, 32), 0x1111_1111);
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[3], 1, 32), 0x2222_2222);
        for lane in 2..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[3], lane, 32),
                sentinel[lane as usize]
            );
        }
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 32), 0);
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 1, 32), 0);
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[1], 2, 32),
            u64::from(u32::MAX)
        );
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[1], 3, 32),
            u64::from(u32::MAX)
        );
        for lane in 4..8u8 {
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], lane, 32), 0);
        }
    }

    // EVEX.512 VGATHERDPS uses an opmask and high ZMM index/destination
    // registers. A successful instruction clears the complete opmask.
    let evex_base = 0x180u64;
    let evex_values = (0..16)
        .map(|lane| 0xC000_0000u32 + lane)
        .collect::<Vec<_>>();
    for (lane, value) in evex_values.iter().copied().enumerate() {
        memory
            .write(evex_base + (lane * 4) as u64, &value.to_le_bytes())
            .unwrap();
    }
    let evex_mask = 0xA55Au64;
    let evex_old = (0..16)
        .map(|lane| 0xD000_0000u64 + lane)
        .collect::<Vec<_>>();
    ctx.write_vreg(rax, evex_base);
    ctx.write_vreg(k3, evex_mask | (u64::MAX << 16));
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = packed_lanes(&(0..16).collect::<Vec<_>>(), 32, 0);
        x86.xmm[18] = packed_lanes(&evex_old, 32, 0);
    }
    assert!(matches!(
        execute_lifted_x86(
            &[0x62, 0xE2, 0x7D, 0x43, 0x92, 0x14, 0x88],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[18], lane, 32),
                if evex_mask >> lane & 1 != 0 {
                    u64::from(evex_values[lane as usize])
                } else {
                    evex_old[lane as usize]
                }
            );
        }
    }
    assert_eq!(ctx.read_vreg(k3), 0);

    // EVEX disp8 is compressed by the scalar data tuple (N=8 here).
    // This also covers dword indices feeding qword results in high regs.
    let r8 = VReg::Arch(ArchReg::X86(X86Reg::R8));
    let k5 = VReg::Arch(ArchReg::X86(X86Reg::K(5)));
    let compressed_base = 0x240u64;
    let qwords = (0..8)
        .map(|lane| 0x1122_3344_5566_7700u64 + lane)
        .collect::<Vec<_>>();
    for (lane, value) in qwords.iter().copied().enumerate() {
        memory
            .write(
                compressed_base + 16 + (lane * 8) as u64,
                &value.to_le_bytes(),
            )
            .unwrap();
    }
    ctx.write_vreg(r8, compressed_base);
    ctx.write_vreg(k5, 0xFF);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[19] = packed_lanes(&(0..8).collect::<Vec<_>>(), 32, 0);
        x86.xmm[20] = [u64::MAX; 16];
    }
    assert!(matches!(
        execute_lifted_x86(
            &[0x62, 0xC2, 0xFD, 0x45, 0x90, 0x64, 0xD8, 0x02],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..8u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[20], lane, 64),
                qwords[lane as usize]
            );
        }
        assert!(x86.xmm[20][8..].iter().all(|word| *word == 0));
    }
    assert_eq!(ctx.read_vreg(k5), 0);

    // An all-zero EVEX mask suppresses every memory access, including an
    // otherwise faulting VSIB base, and leaves the full-width destination.
    ctx.write_vreg(rax, 0x1000);
    ctx.write_vreg(k3, 0);
    let zero_mask_sentinel = [0xE5E5_E5E5_E5E5_E5E5; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[18] = zero_mask_sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(
            &[0x62, 0xE2, 0x7D, 0x43, 0x92, 0x14, 0x88],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[18][..8], &zero_mask_sentinel[..8]);
        assert!(x86.xmm[18][8..].iter().all(|word| *word == 0));
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn x86_fp16_to_fp32_is_exhaustive_over_binary16_encoding_space() {
    for bits in 0..=u16::MAX {
        let sign = u32::from(bits >> 15) << 31;
        let exponent = u32::from((bits >> 10) & 0x1F);
        let fraction = u32::from(bits & 0x03FF);
        let expected = if exponent == 0x1F {
            if fraction == 0 {
                sign | 0x7F80_0000
            } else {
                sign | 0x7FC0_0000 | (fraction << 13)
            }
        } else if exponent == 0 && fraction == 0 {
            sign
        } else {
            // Independent numerical oracle: every binary16 finite value is
            // exactly representable in binary32, including subnormals.
            let magnitude = if exponent == 0 {
                (fraction as f32) * 2.0f32.powi(-24)
            } else {
                ((1024 + fraction) as f32) * 2.0f32.powi(exponent as i32 - 25)
            };
            if sign == 0 {
                magnitude.to_bits()
            } else {
                (-magnitude).to_bits()
            }
        };
        assert_eq!(
            SmirInterpreter::x86_fp16_to_fp32_bits(bits),
            expected,
            "binary16 input {bits:#06x}",
        );
    }
}
#[test]
fn lifted_legacy_evex_packed_immediate_shifts_execute_masks_and_fault_classes() {
    fn bytes(value: &VecValue, count: usize) -> Vec<u8> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count)
            .collect()
    }

    fn shifted_mmx(value: u64, bits: u32, amount: u8, shift: ShiftOp) -> u64 {
        let lane_mask = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let mut result = 0;
        for lane in 0..64 / bits {
            let lane_shift = lane * bits;
            let input = value >> lane_shift & lane_mask;
            let output = if u32::from(amount) >= bits {
                if shift == ShiftOp::Asr && input & (1u64 << (bits - 1)) != 0 {
                    lane_mask
                } else {
                    0
                }
            } else {
                match shift {
                    ShiftOp::Lsl => input << amount & lane_mask,
                    ShiftOp::Lsr => input >> amount,
                    ShiftOp::Asr => {
                        let signed = if bits == 64 {
                            input as i64
                        } else {
                            ((input << (64 - bits)) as i64) >> (64 - bits)
                        };
                        (signed >> amount) as u64 & lane_mask
                    }
                    _ => unreachable!(),
                }
            };
            result |= output << lane_shift;
        }
        result
    }

    let sentinel = [0x6B6B_6B6B_6B6B_6B6Bu64; 16];
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    let mmx_source = 0x8001_7FFF_F00F_00F0;
    for (opcode, group, bits, shift) in [
        (0x71, 2, 16, ShiftOp::Lsr),
        (0x71, 4, 16, ShiftOp::Asr),
        (0x71, 6, 16, ShiftOp::Lsl),
        (0x72, 2, 32, ShiftOp::Lsr),
        (0x72, 4, 32, ShiftOp::Asr),
        (0x72, 6, 32, ShiftOp::Lsl),
        (0x73, 2, 64, ShiftOp::Lsr),
        (0x73, 6, 64, ShiftOp::Lsl),
    ] {
        for amount in [0, bits as u8 - 1, bits as u8, bits as u8 + 1, u8::MAX] {
            if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                x86.mm[0] = mmx_source;
                x86.x87.tag_word = 0xFFFF;
                x86.x87.status_word = 3 << 11;
            }
            execute_lifted_x86(
                &[0x0F, opcode, 0xC0 | (group << 3), amount],
                &mut ctx,
                &mut memory,
            );
            if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
                assert_eq!(
                    x86.mm[0],
                    shifted_mmx(mmx_source, bits, amount, shift),
                    "MMX opcode {opcode:02X}, count {amount}",
                );
                assert_eq!(x86.x87.tag_word, 0);
                assert_eq!(x86.x87.status_word & 0x3800, 3 << 11);
            }
        }
    }

    let words = (0..8)
        .flat_map(|lane| if lane % 2 == 0 { 0x8001u16 } else { 0x7FFF }.to_le_bytes())
        .collect::<Vec<_>>();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vec_from_bytes(&words);
        x86.xmm[9][2..].fill(upper);
    }
    execute_lifted_x86(&[0x66, 0x41, 0x0F, 0x71, 0xE1, 17], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let expected = (0..8)
            .flat_map(|lane| if lane % 2 == 0 { u16::MAX } else { 0 }.to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(bytes(&x86.xmm[9], 16), expected);
        assert!(x86.xmm[9][2..].iter().all(|word| *word == upper));
    }

    let lane_bytes = (0u8..16).collect::<Vec<_>>();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[9] = vec_from_bytes(&lane_bytes);
        x86.xmm[9][2..].fill(upper);
    }
    execute_lifted_x86(&[0x66, 0x41, 0x0F, 0x73, 0xF9, 1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[9], 16),
            [0].into_iter().chain(0u8..15).collect::<Vec<_>>()
        );
        assert!(x86.xmm[9][2..].iter().all(|word| *word == upper));
    }

    // EVEX.W=1 selects arithmetic qword shifts and masks each qword.
    let qwords = [
        0x8000_0000_0000_0010,
        0x7FFF_FFFF_FFFF_FFF0,
        0xF000_0000_0000_0000,
        0x1000_0000_0000_0000,
        0xFFFF_FFFF_FFFF_FFFF,
        1,
        0x9000_0000_0000_0000,
        0x7000_0000_0000_0000,
    ];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[16] = sentinel;
        x86.xmm[18][..8].copy_from_slice(&qwords);
    }
    ctx.write_vreg(k1, 0xA5);
    execute_lifted_x86(
        &[0x62, 0xB1, 0xFD, 0x41, 0x72, 0xE2, 0x04],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for (lane, value) in qwords.iter().copied().enumerate() {
            assert_eq!(
                x86.xmm[16][lane],
                if 0xA5u64 >> lane & 1 != 0 {
                    ((value as i64) >> 4) as u64
                } else {
                    sentinel[lane]
                },
            );
        }
    }

    // Type E4 full-tuple memory suppresses faults independently per active
    // dword. Only lane 0 at 0xFC is mapped.
    memory.write(0xFC, &0x8000_0018u32.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0xFC);
    ctx.write_vreg(k1, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let active_lane = execute_lifted_x86(
        &[0x62, 0xF1, 0x7D, 0x49, 0x72, 0x10, 0x03],
        &mut ctx,
        &mut memory,
    );
    assert!(!matches!(
        active_lane,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[0], 0, 32), 0x1000_0003);
        for lane in 1..16 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[0], lane, 32),
                0x6B6B_6B6B
            );
        }
    }

    ctx.write_vreg(k1, 2);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let exposed = execute_lifted_x86(
        &[0x62, 0xF1, 0x7D, 0x49, 0x72, 0x10, 0x03],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        exposed,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    // Word immediate shifts are E4NF.nb: the complete vector load faults
    // despite a mask selecting only the mapped first word.
    ctx.write_vreg(k1, 1);
    let e4nf = execute_lifted_x86(
        &[0x62, 0xF1, 0x7D, 0x49, 0x71, 0x10, 0x03],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        e4nf,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));

    // A masked-off broadcast performs no memory access at all.
    ctx.write_vreg(rax, 0x100);
    ctx.write_vreg(k1, 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let broadcast = execute_lifted_x86(
        &[0x62, 0xF1, 0x7D, 0x59, 0x72, 0x10, 0x03],
        &mut ctx,
        &mut memory,
    );
    assert!(!matches!(
        broadcast,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert!(x86.xmm[0][..8].iter().all(|word| *word == sentinel[0]));
        assert!(x86.xmm[0][8..].iter().all(|word| *word == 0));
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
