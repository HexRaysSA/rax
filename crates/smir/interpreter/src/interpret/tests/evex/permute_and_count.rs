use super::*;

#[test]
fn executes_evex_two_table_permute_overwrite_masks_and_complete_memory_faults() {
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
        x86.xmm[0] = vec_u32(&[0, 5, 2, 7]);
        x86.xmm[1] = vec_u32(&[10, 11, 12, 13]);
        x86.xmm[2] = vec_u32(&[20, 21, 22, 23]);
        x86.k[1] = 0xB;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x75, 0x89, 0x76, 0xC2], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], vec_u32(&[10, 21, 0, 23]));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = vec_u32(&[10, 11, 12, 13]);
        x86.xmm[1] = vec_u32(&[0, 5, 2, 7]);
        x86.xmm[2] = vec_u32(&[20, 21, 22, 23]);
        x86.k[1] = 0xB;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x75, 0x09, 0x7E, 0xC2], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], vec_u32(&[10, 21, 12, 23]));
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    ctx.write_vreg(rax, 0x400);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = vec_u32(&[0, 0, 0, 0]);
        x86.xmm[1] = vec_u32(&[0xAA, 0xBB, 0xCC, 0xDD]);
        x86.k[1] = 0;
    }
    let before = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.xmm[0],
        _ => unreachable!(),
    };
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x75, 0x89, 0x76, 0x00], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], before, "empty mask suppressed E4NF read");
    }

    memory.write(0x3FC, &0x1234_5678u32.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x3FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = vec_u32(&[4, 0, 0, 0]);
        x86.k[1] = 1;
    }
    let before = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.xmm[0],
        _ => unreachable!(),
    };
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x75, 0x89, 0x76, 0x00], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.xmm[0], before,
            "partial Full Mem tuple committed destination"
        );
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = vec_u32(&[4, 5, 0, 7]);
        x86.k[1] = 0xB;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x75, 0x99, 0x76, 0x00], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.xmm[0],
            vec_u32(&[0x1234_5678, 0x1234_5678, 0, 0x1234_5678])
        );
    }

    let sentinel = [0xA5A5_A5A5_A5A5_A5A5; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = vec_u32(&[7, 0, 0, 0]);
        x86.xmm[0][2..].copy_from_slice(&sentinel[2..]);
        x86.k[1] = 1;
    }
    let before = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.xmm[0],
        _ => unreachable!(),
    };
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x75, 0x89, 0x76, 0x00], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], before);
    }
}
#[test]
fn executes_evex_vpopcnt_elements_masks_broadcast_and_fault_atomicity() {
    fn bytes(value: &VecValue, count: usize) -> Vec<u8> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count)
            .collect()
    }

    let input = [
        0u8, 1, 3, 7, 15, 31, 63, 127, 255, 0x55, 0xAA, 0x81, 0x18, 0xF0, 0xFE, 0x80,
    ];
    let mask = 0xA55Au64;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0x8D5);
    ctx.flags.lazy = None;
    let flags_before = ctx.flags.materialized.to_rflags();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = [u64::MAX; 16];
        x86.xmm[18] = vec_from_bytes(&input);
        x86.k[2] = mask;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xA2, 0x7D, 0x8A, 0x54, 0xCA], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let actual = bytes(&x86.xmm[17], 16);
        for lane in 0..16 {
            assert_eq!(
                actual[lane],
                if mask & (1 << lane) != 0 {
                    input[lane].count_ones() as u8
                } else {
                    0
                }
            );
        }
        assert_eq!(&x86.xmm[17][2..], &[0; 14]);
    }

    let scalar = 0xF0F0_0F0Fu32;
    memory.write(0x3FC, &scalar.to_le_bytes()).unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x3FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = [u64::MAX; 16];
        x86.k[6] = 0x8001;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xE2, 0x7D, 0xDE, 0x55, 0x08], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[17], lane, 32),
                if matches!(lane, 0 | 15) {
                    u64::from(scalar.count_ones())
                } else {
                    0
                }
            );
        }
    }

    let sentinel = [0x5C5C_5C5C_5C5C_5C5C; 16];
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x400);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = sentinel;
        x86.k[6] = 1;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xE2, 0x7D, 0xDE, 0x55, 0x08], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[17], sentinel);
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn executes_evex_vplzcnt_zero_values_masks_broadcast_and_fault_atomicity() {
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
        x86.xmm[17] = [u64::MAX; 16];
        x86.xmm[18] = vec_u32(&[0, 1, 0x8000_0000, 0x00F0_0000]);
        x86.k[2] = 0xB;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xA2, 0x7D, 0x8A, 0x44, 0xCA], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[17], vec_u32(&[32, 31, 0, 8]));
        assert_eq!(&x86.xmm[17][2..], &[0; 14]);
    }

    memory.write(0x3FC, &0x0000_0001u32.to_le_bytes()).unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x3FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[21] = [u64::MAX; 16];
        x86.k[4] = 0x8001;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xE2, 0x7D, 0xDC, 0x44, 0x28], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..16 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[21], lane, 32),
                if matches!(lane, 0 | 15) { 31 } else { 0 }
            );
        }
    }

    let sentinel = [0x3D3D_3D3D_3D3D_3D3D; 16];
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x400);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[21] = sentinel;
        x86.k[4] = 1;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xE2, 0x7D, 0xDC, 0x44, 0x28], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[21], sentinel);
    }
}
