use super::*;

#[test]
fn lifted_saturating_packs_execute_lane_groups_masks_and_fault_boundaries() {
    fn seeded(bytes: &[u8], fill: u64) -> VecValue {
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

    fn pack_reference(
        first: &[u8],
        second: &[u8],
        src_bytes: usize,
        block_bytes: usize,
        to_unsigned: bool,
    ) -> Vec<u8> {
        let dst_bytes = src_bytes / 2;
        let block_lanes = block_bytes / src_bytes;
        let source_lanes = first.len() / src_bytes;
        let read_signed = |source: &[u8], lane: usize| -> i64 {
            let at = lane * src_bytes;
            match src_bytes {
                2 => i16::from_le_bytes(source[at..at + 2].try_into().unwrap()) as i64,
                4 => i32::from_le_bytes(source[at..at + 4].try_into().unwrap()) as i64,
                _ => unreachable!(),
            }
        };
        let saturate = |value: i64| -> u64 {
            if to_unsigned {
                value.clamp(0, (1i64 << (dst_bytes * 8)) - 1) as u64
            } else {
                let high = (1i64 << (dst_bytes * 8 - 1)) - 1;
                let low = -(1i64 << (dst_bytes * 8 - 1));
                value.clamp(low, high) as u64
            }
        };
        let mut result = Vec::with_capacity(first.len());
        for block_base in (0..source_lanes).step_by(block_lanes) {
            for source in [first, second] {
                for lane in block_base..block_base + block_lanes {
                    result.extend_from_slice(
                        &saturate(read_signed(source, lane)).to_le_bytes()[..dst_bytes],
                    );
                }
            }
        }
        result
    }

    let words1 = [
        -400i16,
        -129,
        -128,
        -1,
        0,
        1,
        127,
        128,
        255,
        256,
        i16::MAX,
        i16::MIN,
        42,
        -42,
        300,
        -300,
    ];
    let words2 = [
        500i16, 129, 128, 2, -2, 126, -127, -500, 254, 257, 1000, -1000, 7, -7, 200, -200,
    ];
    let dwords1 = [-100_000i32, -32_769, -32_768, -1, 0, 32_767, 65_535, 65_536];
    let dwords2 = [i32::MAX, i32::MIN, 1, 32_768, 65_534, 70_000, -2, 1234];
    let words1_bytes = words1
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    let words2_bytes = words2
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    let dwords1_bytes = dwords1
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    let dwords2_bytes = dwords2
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    for (opcode, first, second, src_bytes, to_unsigned) in [
        (
            0x63,
            words1_bytes.as_slice(),
            words2_bytes.as_slice(),
            2,
            false,
        ),
        (
            0x67,
            words1_bytes.as_slice(),
            words2_bytes.as_slice(),
            2,
            true,
        ),
        (
            0x6B,
            dwords1_bytes.as_slice(),
            dwords2_bytes.as_slice(),
            4,
            false,
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.mm[0] = u64::from_le_bytes(first[..8].try_into().unwrap());
            x86.mm[1] = u64::from_le_bytes(second[..8].try_into().unwrap());
            x86.x87.tag_word = 0xFFFF;
            x86.x87.status_word = 6 << 11;
        }
        execute_lifted_x86(&[0x0F, opcode, 0xC1], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                x86.mm[0].to_le_bytes().as_slice(),
                pack_reference(&first[..8], &second[..8], src_bytes, 8, to_unsigned),
                "MMX opcode {opcode:02X}",
            );
            assert_eq!(x86.x87.tag_word, 0);
            assert_eq!(x86.x87.status_word & 0x3800, 6 << 11);
        }
    }

    // MMX memory packs consume exactly one 8-byte source before entering
    // MMX state and committing their destructive result.
    memory.write(0x3F8, &words2_bytes[..8]).unwrap();
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    ctx.write_vreg(rax, 0x3F8);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = u64::from_le_bytes(words1_bytes[..8].try_into().unwrap());
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0x63, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.mm[0].to_le_bytes().as_slice(),
            pack_reference(&words1_bytes[..8], &words2_bytes[..8], 2, 8, false)
        );
        assert_eq!(x86.x87.tag_word, 0);
    }

    // A source fault changes neither MMX data nor the x87 tag word.
    ctx.write_vreg(rax, 0x1000);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0xA5A5_5A5A_C3C3_3C3C;
        x86.x87.tag_word = 0xFFFF;
    }
    let mmx_fault = execute_lifted_x86(&[0x0F, 0x63, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        mmx_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0xA5A5_5A5A_C3C3_3C3C);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
    }

    for (legacy, vex, first, second, src_bytes, to_unsigned) in [
        (
            &[0x66, 0x0F, 0x63, 0xC1][..],
            &[0xC5, 0xF5, 0x63, 0xC2][..],
            words1_bytes.as_slice(),
            words2_bytes.as_slice(),
            2,
            false,
        ),
        (
            &[0x66, 0x0F, 0x67, 0xC1][..],
            &[0xC5, 0xF5, 0x67, 0xC2][..],
            words1_bytes.as_slice(),
            words2_bytes.as_slice(),
            2,
            true,
        ),
        (
            &[0x66, 0x0F, 0x6B, 0xC1][..],
            &[0xC5, 0xF5, 0x6B, 0xC2][..],
            dwords1_bytes.as_slice(),
            dwords2_bytes.as_slice(),
            4,
            false,
        ),
        (
            &[0x66, 0x0F, 0x38, 0x2B, 0xC1][..],
            &[0xC4, 0xE2, 0x75, 0x2B, 0xC2][..],
            dwords1_bytes.as_slice(),
            dwords2_bytes.as_slice(),
            4,
            true,
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = seeded(&first[..16], upper);
            x86.xmm[1] = seeded(&second[..16], 0);
        }
        execute_lifted_x86(legacy, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                bytes(&x86.xmm[0], 16),
                pack_reference(&first[..16], &second[..16], src_bytes, 16, to_unsigned),
                "legacy {legacy:02X?}",
            );
            assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
        }

        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = [u64::MAX; 16];
            x86.xmm[1] = seeded(first, 0);
            x86.xmm[2] = seeded(second, 0);
        }
        execute_lifted_x86(vex, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(
                bytes(&x86.xmm[0], 32),
                pack_reference(first, second, src_bytes, 16, to_unsigned),
                "VEX {vex:02X?}",
            );
            assert!(x86.xmm[0][4..].iter().all(|word| *word == 0));
        }
    }

    // EVEX masking is applied to the packed word result, after independent
    // 128-bit groups. Merging and zeroing both clear backing state above VL.
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let raw = pack_reference(&dwords1_bytes, &dwords2_bytes, 4, 16, true);
    let mask = 0xA55Au64;
    for (p2, zeroing) in [(0x29, false), (0xA9, true)] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = seeded(&[0xEE; 32], u64::MAX);
            x86.xmm[1] = seeded(&dwords1_bytes, 0);
            x86.xmm[2] = seeded(&dwords2_bytes, 0);
        }
        ctx.write_vreg(k1, mask);
        execute_lifted_x86(&[0x62, 0xF2, 0x75, p2, 0x2B, 0xC2], &mut ctx, &mut memory);
        let mut expected = Vec::with_capacity(32);
        for lane in 0..16 {
            if mask >> lane & 1 != 0 {
                expected.extend_from_slice(&raw[lane * 2..lane * 2 + 2]);
            } else if zeroing {
                expected.extend_from_slice(&[0, 0]);
            } else {
                expected.extend_from_slice(&[0xEE, 0xEE]);
            }
        }
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(bytes(&x86.xmm[0], 32), expected);
            assert!(x86.xmm[0][4..].iter().all(|word| *word == 0));
        }
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);

    // Non-EVEX memory forms retain their full-width all-or-fault boundary.
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    ctx.write_vreg(rax, 0x3F0);
    let exit = execute_lifted_x86(&[0xC5, 0xF5, 0x63, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }
}
#[test]
fn lifted_pshufb_executes_msb_zeroing_lane_locality_masks_and_faults() {
    fn seeded(bytes: &[u8], fill: u64) -> VecValue {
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

    fn reference(source: &[u8], control: &[u8]) -> Vec<u8> {
        let mut result = vec![0; source.len()];
        for block_base in (0..source.len()).step_by(16) {
            for lane in 0..16 {
                let selector = control[block_base + lane];
                if selector & 0x80 == 0 {
                    result[block_base + lane] = source[block_base + usize::from(selector & 0x0F)];
                }
            }
        }
        result
    }

    let source = (0x10u8..=0x4F).collect::<Vec<_>>();
    let control_block = [
        0x00, 0x01, 0x0F, 0x10, 0x1F, 0x7F, 0x80, 0x8F, 0x02, 0x0E, 0x12, 0x2E, 0xFF, 0x04, 0x08,
        0x0C,
    ];
    let control = control_block.repeat(4);
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    let mmx_source = u64::from_le_bytes([0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17]);
    let mmx_control = u64::from_le_bytes([0x00, 0x07, 0x08, 0x87, 0x02, 0x06, 0x80, 0x03]);
    let mmx_expected = [0x10, 0x17, 0x10, 0x00, 0x12, 0x16, 0x00, 0x13];

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = mmx_source;
        x86.mm[1] = mmx_control;
        x86.x87.tag_word = 0xFFFF;
        x86.x87.status_word = 6 << 11;
    }
    execute_lifted_x86(&[0x0F, 0x38, 0x00, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0].to_le_bytes(), mmx_expected);
        assert_eq!(x86.mm[1], mmx_control);
        assert_eq!(x86.x87.tag_word, 0);
        assert_eq!(x86.x87.status_word & 0x3800, 6 << 11);
    }

    // The MMX control source is m64 and has no mandatory #GP alignment.
    // A faulting complete load leaves the destructive destination and the
    // x87/MMX state unchanged.
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    memory.write(0x81, &mmx_control.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x80);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = mmx_source;
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0x38, 0x00, 0x40, 0x01], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0].to_le_bytes(), mmx_expected);
        assert_eq!(x86.x87.tag_word, 0);
    }

    ctx.write_vreg(rax, 0x3FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0xDEAD_BEEF_CAFE_BABE;
        x86.x87.tag_word = 0xFFFF;
    }
    let mmx_fault = execute_lifted_x86(&[0x0F, 0x38, 0x00, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        mmx_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = seeded(&source[..16], upper);
        x86.xmm[1] = seeded(&control[..16], 0);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x00, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 16),
            reference(&source[..16], &control[..16])
        );
        assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
    }

    // The legacy memory form checks its mandatory 16-byte alignment before
    // reading controls or modifying the destructive destination.
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    memory.write(0x101, &control[..16]).unwrap();
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let misaligned = execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x00, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    // Destructive legacy aliasing must snapshot both data and controls
    // before the first architectural destination-byte write.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = seeded(&source[..16], upper);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x00, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 16),
            reference(&source[..16], &source[..16])
        );
    }

    // VEX.256 uses two independent 16-byte tables and clears all backing
    // state above bit 255.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [u64::MAX; 16];
        x86.xmm[1] = seeded(&source[..32], 0);
        x86.xmm[2] = seeded(&control[..32], 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x00, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 32),
            reference(&source[..32], &control[..32])
        );
        assert!(x86.xmm[0][4..].iter().all(|word| *word == 0));
    }

    // EVEX masking operates on the shuffled byte result. Both merge and
    // zero forms clear backing state above the selected vector length.
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let raw = reference(&source, &control);
    let mask = 0xA55A_F00F_1234_89ABu64;
    for (p2, zeroing) in [(0x49, false), (0xC9, true)] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = seeded(&[0xEE; 64], u64::MAX);
            x86.xmm[1] = seeded(&source, 0);
            x86.xmm[2] = seeded(&control, 0);
        }
        ctx.write_vreg(k1, mask);
        execute_lifted_x86(&[0x62, 0xF2, 0x75, p2, 0x00, 0xC2], &mut ctx, &mut memory);
        let mut expected = Vec::with_capacity(64);
        for lane in 0..64 {
            expected.push(if mask >> lane & 1 != 0 {
                raw[lane]
            } else if zeroing {
                0
            } else {
                0xEE
            });
        }
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(bytes(&x86.xmm[0], 64), expected);
            assert!(x86.xmm[0][8..].iter().all(|word| *word == 0));
        }
    }

    // EVEX VPSHUFB is Type E4NF.nb: every writemask state performs one
    // complete Full Mem tuple read before any destination byte can commit.
    // Put only one byte at the final valid address; even lane 0 active (or an
    // entirely empty mask) must fault because the remaining 15 bytes are
    // unmapped.
    memory.write(0x3FF, &[0]).unwrap();
    ctx.write_vreg(rax, 0x3FF);
    for mask in [0, 1, 1 << 1] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = sentinel;
            x86.xmm[1] = seeded(&source[..16], 0);
        }
        ctx.write_vreg(k1, mask);
        let fault =
            execute_lifted_x86(&[0x62, 0xF2, 0x75, 0x09, 0x00, 0x00], &mut ctx, &mut memory);
        assert!(matches!(
            fault,
            BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
        ));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[0], sentinel);
        }
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);

    // VEX memory controls are full-width all-or-fault loads.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    ctx.write_vreg(rax, 0x3F0);
    let fault = execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x00, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }
}
#[test]
fn vdotproduct_executes_vnni_accumulation_wrapping_saturation_and_signed_words() {
    fn seeded(bytes: &[u8]) -> VecValue {
        let mut value = [0; 16];
        for (index, chunk) in bytes.chunks_exact(8).enumerate() {
            value[index] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        value
    }

    fn run(
        acc: VecValue,
        src1: VecValue,
        src2: VecValue,
        src_elem: VecElementType,
        src1_unsigned: bool,
        saturate: bool,
        masking: Option<(u64, bool)>,
    ) -> VecValue {
        let dst = VReg::Arch(ArchReg::X86(X86Reg::Zmm(0)));
        let first = VReg::Arch(ArchReg::X86(X86Reg::Zmm(1)));
        let second = VReg::Arch(ArchReg::X86(X86Reg::Zmm(2)));
        let k4 = VReg::Arch(ArchReg::X86(X86Reg::K(4)));
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = acc;
            x86.xmm[1] = src1;
            x86.xmm[2] = src2;
            x86.k[4] = masking.map_or(0, |(mask, _)| mask);
        }
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        builder.push_op(
            0x1000,
            OpKind::VDotProduct {
                dst,
                acc: dst,
                src1: first,
                src2: second,
                mask: masking.map(|_| k4),
                src_elem,
                acc_elem: VecElementType::I32,
                width: VecWidth::V128,
                src1_unsigned,
                saturate,
                zeroing: masking.is_some_and(|(_, zeroing)| zeroing),
            },
        );
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Halt,
        });
        let block = &builder.finish().blocks[0];
        let exit =
            SmirInterpreter::new().execute_block(&mut ctx, &mut FlatMemory::new(0x100), block);
        assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
        match &ctx.arch_regs {
            ArchRegState::X86_64(x86) => x86.xmm[0],
            _ => unreachable!(),
        }
    }

    let acc = [1_000i32, i32::MAX - 10, i32::MIN + 10, -100];
    let first = [
        1u8, 2, 3, 4, 255, 255, 255, 255, 255, 255, 255, 255, 0, 128, 255, 4,
    ];
    let second = [
        1i8, -2, 3, -4, 127, 127, 127, 127, -128, -128, -128, -128, -1, 1, -1, 127,
    ];
    let acc_vec = seeded(
        &acc.iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let first_vec = seeded(&first);
    let second_vec = seeded(&second.iter().map(|value| *value as u8).collect::<Vec<_>>());
    let sums = (0..4)
        .map(|lane| {
            i64::from(acc[lane])
                + (0..4)
                    .map(|term| {
                        i64::from(first[lane * 4 + term]) * i64::from(second[lane * 4 + term])
                    })
                    .sum::<i64>()
        })
        .collect::<Vec<_>>();
    let saturated = run(
        acc_vec,
        first_vec,
        second_vec,
        VecElementType::I8,
        true,
        true,
        None,
    );
    let wrapping = run(
        acc_vec,
        first_vec,
        second_vec,
        VecElementType::I8,
        true,
        false,
        None,
    );
    for lane in 0..4 {
        assert_eq!(
            SmirInterpreter::get_lane(&saturated, lane as u8, 32) as u32,
            sums[lane].clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32 as u32
        );
        assert_eq!(
            SmirInterpreter::get_lane(&wrapping, lane as u8, 32) as u32,
            sums[lane] as i32 as u32
        );
    }
    assert!(saturated[2..].iter().all(|word| *word == 0));

    let word_acc = [17i32, -33, 44, -55];
    let word_first = [-32768i16, 32767, -123, 456, 1000, -2000, 3000, -4000];
    let word_second = [-1i16, 2, 300, -400, -30, 40, -50, 60];
    let word_result = run(
        seeded(
            &word_acc
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        seeded(
            &word_first
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        seeded(
            &word_second
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        VecElementType::I16,
        false,
        false,
        None,
    );
    for lane in 0..4 {
        let expected = word_acc[lane].wrapping_add(
            i32::from(word_first[lane * 2]) * i32::from(word_second[lane * 2])
                + i32::from(word_first[lane * 2 + 1]) * i32::from(word_second[lane * 2 + 1]),
        );
        assert_eq!(
            SmirInterpreter::get_lane(&word_result, lane as u8, 32) as u32,
            expected as u32
        );
    }

    for (zeroing, masked_off) in [(false, acc[1] as u32), (true, 0)] {
        let masked = run(
            acc_vec,
            first_vec,
            second_vec,
            VecElementType::I8,
            true,
            false,
            Some((0b0101, zeroing)),
        );
        assert_eq!(
            SmirInterpreter::get_lane(&masked, 0, 32) as u32,
            sums[0] as i32 as u32
        );
        assert_eq!(SmirInterpreter::get_lane(&masked, 1, 32) as u32, masked_off);
        assert_eq!(
            SmirInterpreter::get_lane(&masked, 2, 32) as u32,
            sums[2] as i32 as u32
        );
        assert_eq!(
            SmirInterpreter::get_lane(&masked, 3, 32) as u32,
            if zeroing { 0 } else { acc[3] as u32 }
        );
    }
}
#[test]
fn lifted_pmaddubsw_executes_products_saturation_masks_aliases_and_faults() {
    fn seeded(bytes: &[u8], fill: u64) -> VecValue {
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

    fn reference(unsigned: &[u8], signed: &[u8]) -> Vec<u8> {
        unsigned
            .chunks_exact(2)
            .zip(signed.chunks_exact(2))
            .flat_map(|(a, b)| {
                let sum = i32::from(a[0]) * i32::from(b[0] as i8)
                    + i32::from(a[1]) * i32::from(b[1] as i8);
                (sum.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16).to_le_bytes()
            })
            .collect()
    }

    let mut unsigned = (0..64)
        .map(|lane| (lane * 37 + 11) as u8)
        .collect::<Vec<_>>();
    let mut signed = (0..64)
        .map(|lane| ((lane as i8).wrapping_mul(29)).wrapping_sub(93) as u8)
        .collect::<Vec<_>>();
    unsigned[0..4].copy_from_slice(&[255, 255, 255, 255]);
    signed[0..4].copy_from_slice(&[127, 127, 0x80, 0x80]);
    let expected = reference(&unsigned, &signed);
    assert_eq!(
        i16::from_le_bytes(expected[0..2].try_into().unwrap()),
        i16::MAX
    );
    assert_eq!(
        i16::from_le_bytes(expected[2..4].try_into().unwrap()),
        i16::MIN
    );

    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = u64::from_le_bytes(unsigned[..8].try_into().unwrap());
        x86.mm[1] = u64::from_le_bytes(signed[..8].try_into().unwrap());
        x86.x87.tag_word = 0xFFFF;
        x86.x87.status_word = 3 << 11;
    }
    execute_lifted_x86(&[0x0F, 0x38, 0x04, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.mm[0],
            u64::from_le_bytes(expected[..8].try_into().unwrap())
        );
        assert_eq!(x86.x87.tag_word, 0);
        assert_eq!(x86.x87.status_word & 0x3800, 3 << 11);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = seeded(&unsigned[..16], upper);
        x86.xmm[1] = seeded(&signed[..16], 0);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x04, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[0], 16), expected[..16]);
        assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = seeded(&unsigned[..32], 0);
        x86.xmm[2] = seeded(&signed[..32], 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x04, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[0], 32), expected[..32]);
        assert!(x86.xmm[0][4..].iter().all(|word| *word == 0));
    }

    // Destructive legacy aliasing must read every unsigned and signed byte
    // before merging any result word back into the shared destination.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = seeded(&unsigned[..16], upper);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x04, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 16),
            reference(&unsigned[..16], &unsigned[..16])
        );
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = u64::from_le_bytes(unsigned[..8].try_into().unwrap());
    }
    execute_lifted_x86(&[0x0F, 0x38, 0x04, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.mm[0],
            u64::from_le_bytes(
                reference(&unsigned[..8], &unsigned[..8])
                    .try_into()
                    .unwrap()
            )
        );
    }

    // EVEX applies each mask bit to one signed-word result. Validate both
    // merge and zero modes over all 32 ZMM result lanes.
    let raw = reference(&unsigned, &signed);
    let mask = 0xA55A_89ABu64;
    for (p2, zeroing) in [(0x49, false), (0xC9, true)] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = [0x6B6B_6B6B_6B6B_6B6B; 16];
            x86.xmm[1] = seeded(&unsigned, 0);
            x86.xmm[2] = seeded(&signed, 0);
        }
        ctx.write_vreg(k1, mask);
        execute_lifted_x86(&[0x62, 0xF2, 0x75, p2, 0x04, 0xC2], &mut ctx, &mut memory);
        let mut masked = vec![0; 64];
        for lane in 0..32 {
            let at = lane * 2;
            if mask >> lane & 1 != 0 {
                masked[at..at + 2].copy_from_slice(&raw[at..at + 2]);
            } else if !zeroing {
                masked[at..at + 2].copy_from_slice(&[0x6B, 0x6B]);
            }
        }
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(bytes(&x86.xmm[0], 64), masked);
            assert!(x86.xmm[0][8..].iter().all(|word| *word == 0));
        }
    }

    // Independently encoded high-register EVEX form: zmm16 := zmm17,zmm18.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[16] = sentinel;
        x86.xmm[17] = seeded(&unsigned, 0);
        x86.xmm[18] = seeded(&signed, 0);
    }
    execute_lifted_x86(&[0x62, 0xA2, 0x75, 0x40, 0x04, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[16], 64), expected);
    }

    memory.write(0x101, &signed).unwrap();
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let misaligned = execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x04, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = u64::from_le_bytes(unsigned[..8].try_into().unwrap());
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0x38, 0x04, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.mm[0],
            u64::from_le_bytes(expected[..8].try_into().unwrap())
        );
        assert_eq!(x86.x87.tag_word, 0);
    }

    ctx.write_vreg(rax, 0x3FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0xDEAD_BEEF_CAFE_BABE;
        x86.x87.tag_word = 0xFFFF;
    }
    let mmx_fault = execute_lifted_x86(&[0x0F, 0x38, 0x04, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        mmx_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
    }

    // VEX accepts the identical unaligned address and performs a complete
    // all-or-fault 32-byte load.
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = seeded(&unsigned[..32], 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x04, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[0], 32), expected[..32]);
    }

    // E4NF: destination masking never suppresses the complete memory read.
    // Only two of the required 16 bytes are mapped, so both a single-bit
    // mask and an all-zero mask fault before modifying the destination.
    memory.write(0x3FE, &signed[..2]).unwrap();
    ctx.write_vreg(rax, 0x3FE);
    for mask in [1, 0] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = sentinel;
            x86.xmm[1] = seeded(&unsigned[..16], 0);
        }
        ctx.write_vreg(k1, mask);
        let fault =
            execute_lifted_x86(&[0x62, 0xF2, 0x75, 0x09, 0x04, 0x00], &mut ctx, &mut memory);
        assert!(matches!(
            fault,
            BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
        ));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[0], sentinel);
        }
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    ctx.write_vreg(rax, 0x3F0);
    let fault = execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x04, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }
}
#[test]
fn lifted_pmulhrsw_executes_rounding_masks_aliases_and_faults() {
    fn seeded(bytes: &[u8], fill: u64) -> VecValue {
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

    fn reference(first: &[u8], second: &[u8]) -> Vec<u8> {
        first
            .chunks_exact(2)
            .zip(second.chunks_exact(2))
            .flat_map(|(a, b)| {
                let a = i32::from(i16::from_le_bytes(a.try_into().unwrap()));
                let b = i32::from(i16::from_le_bytes(b.try_into().unwrap()));
                (((a * b + 0x4000) >> 15) as i16).to_le_bytes()
            })
            .collect()
    }

    let first_words = [
        i16::MIN,
        i16::MAX,
        0x4000,
        -0x4000,
        1,
        -1,
        0x1234,
        -0x2345,
        i16::MIN,
        i16::MAX,
        0x2000,
        -0x2000,
        0x7FFE,
        -0x7FFF,
        17,
        -29,
        i16::MIN,
        i16::MAX,
        0x4000,
        -0x4000,
        1,
        -1,
        0x1234,
        -0x2345,
        i16::MIN,
        i16::MAX,
        0x2000,
        -0x2000,
        0x7FFE,
        -0x7FFF,
        17,
        -29,
    ];
    let second_words = [
        i16::MIN,
        i16::MIN,
        0x4000,
        0x4000,
        i16::MAX,
        i16::MAX,
        -0x3456,
        0x4567,
        i16::MIN,
        i16::MAX,
        -0x2000,
        -0x2000,
        0x7FFF,
        -0x7FFF,
        -31,
        43,
        i16::MIN,
        i16::MIN,
        0x4000,
        0x4000,
        i16::MAX,
        i16::MAX,
        -0x3456,
        0x4567,
        i16::MIN,
        i16::MAX,
        -0x2000,
        -0x2000,
        0x7FFF,
        -0x7FFF,
        -31,
        43,
    ];
    let first = first_words
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let second = second_words
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let expected = reference(&first, &second);
    assert_eq!(expected[..2], i16::MIN.to_le_bytes());

    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = u64::from_le_bytes(first[..8].try_into().unwrap());
        x86.mm[1] = u64::from_le_bytes(second[..8].try_into().unwrap());
        x86.x87.tag_word = 0xFFFF;
        x86.x87.status_word = 3 << 11;
    }
    execute_lifted_x86(&[0x0F, 0x38, 0x0B, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.mm[0],
            u64::from_le_bytes(expected[..8].try_into().unwrap())
        );
        assert_eq!(x86.x87.tag_word, 0);
        assert_eq!(x86.x87.status_word & 0x3800, 3 << 11);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = seeded(&first[..16], upper);
        x86.xmm[1] = seeded(&second[..16], 0);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x0B, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[0], 16), expected[..16]);
        assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = seeded(&first[..32], 0);
        x86.xmm[2] = seeded(&second[..32], 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x0B, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[0], 32), expected[..32]);
        assert!(x86.xmm[0][4..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = seeded(&first[..16], upper);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x0B, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            bytes(&x86.xmm[0], 16),
            reference(&first[..16], &first[..16])
        );
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = u64::from_le_bytes(first[..8].try_into().unwrap());
    }
    execute_lifted_x86(&[0x0F, 0x38, 0x0B, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.mm[0],
            u64::from_le_bytes(reference(&first[..8], &first[..8]).try_into().unwrap())
        );
    }

    let raw = reference(&first, &second);
    let mask = 0xA55A_89ABu64;
    for (p2, zeroing) in [(0x49, false), (0xC9, true)] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = [0x6B6B_6B6B_6B6B_6B6B; 16];
            x86.xmm[1] = seeded(&first, 0);
            x86.xmm[2] = seeded(&second, 0);
        }
        ctx.write_vreg(k1, mask);
        execute_lifted_x86(&[0x62, 0xF2, 0x75, p2, 0x0B, 0xC2], &mut ctx, &mut memory);
        let mut masked = vec![0; 64];
        for lane in 0..32 {
            let at = lane * 2;
            if mask >> lane & 1 != 0 {
                masked[at..at + 2].copy_from_slice(&raw[at..at + 2]);
            } else if !zeroing {
                masked[at..at + 2].copy_from_slice(&[0x6B, 0x6B]);
            }
        }
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(bytes(&x86.xmm[0], 64), masked);
            assert!(x86.xmm[0][8..].iter().all(|word| *word == 0));
        }
    }

    memory.write(0x101, &second).unwrap();
    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let misaligned = execute_lifted_x86(&[0x66, 0x0F, 0x38, 0x0B, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = u64::from_le_bytes(first[..8].try_into().unwrap());
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0x38, 0x0B, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            x86.mm[0],
            u64::from_le_bytes(expected[..8].try_into().unwrap())
        );
        assert_eq!(x86.x87.tag_word, 0);
    }

    ctx.write_vreg(rax, 0x3FC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0xDEAD_BEEF_CAFE_BABE;
        x86.x87.tag_word = 0xFFFF;
    }
    let mmx_fault = execute_lifted_x86(&[0x0F, 0x38, 0x0B, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        mmx_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
    }

    ctx.write_vreg(rax, 0x101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = seeded(&first[..32], 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x0B, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[0], 32), expected[..32]);
    }

    memory.write(0x3FE, &second[..2]).unwrap();
    ctx.write_vreg(rax, 0x3FE);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = seeded(&first[..16], 0);
    }
    ctx.write_vreg(k1, 1);
    let suppressed =
        execute_lifted_x86(&[0x62, 0xF2, 0x75, 0x09, 0x0B, 0x00], &mut ctx, &mut memory);
    assert!(!matches!(
        suppressed,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(bytes(&x86.xmm[0], 2), expected[..2]);
        assert!(x86.xmm[0][2..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    ctx.write_vreg(k1, 1 << 1);
    let exposed = execute_lifted_x86(&[0x62, 0xF2, 0x75, 0x09, 0x0B, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        exposed,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    ctx.write_vreg(rax, 0x3F0);
    let fault = execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x0B, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }
}
