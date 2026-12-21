use super::*;

#[test]
fn lifted_sse3_addsub_horizontal_executes_values_lane_groups_alignment_and_upper_state() {
    fn packed_f32(values: &[f32], fill: u64) -> VecValue {
        let mut out = [fill; 16];
        for (lane, value) in values.iter().copied().enumerate() {
            SmirInterpreter::set_lane(&mut out, lane as u8, 32, u64::from(value.to_bits()));
        }
        out
    }
    fn packed_f64(values: &[f64], fill: u64) -> VecValue {
        let mut out = [fill; 16];
        for (lane, value) in values.iter().copied().enumerate() {
            SmirInterpreter::set_lane(&mut out, lane as u8, 64, value.to_bits());
        }
        out
    }

    let a32 = [1.0, -2.0, 3.5, -4.5, 5.25, -6.75, 7.0, -8.0];
    let b32 = [0.5, 1.25, -2.5, 3.75, -4.25, 5.5, -6.5, 7.75];
    let a64 = [1.5, -2.25, 3.75, -4.5];
    let b64 = [0.25, 1.75, -2.5, 3.125];
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);

    for opcode in [0xD0u8, 0x7C, 0x7D] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = packed_f32(&a32, 0);
            x86.xmm[1] = packed_f32(&b32, 0);
        }
        execute_lifted_x86(&[0xC5, 0xFF, opcode, 0xD1], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            let expected = if opcode == 0xD0 {
                (0..8)
                    .map(|lane| {
                        if lane & 1 == 0 {
                            a32[lane] - b32[lane]
                        } else {
                            a32[lane] + b32[lane]
                        }
                    })
                    .collect::<Vec<_>>()
            } else {
                let op = |x: f32, y: f32| if opcode == 0x7C { x + y } else { x - y };
                vec![
                    op(a32[0], a32[1]),
                    op(a32[2], a32[3]),
                    op(b32[0], b32[1]),
                    op(b32[2], b32[3]),
                    op(a32[4], a32[5]),
                    op(a32[6], a32[7]),
                    op(b32[4], b32[5]),
                    op(b32[6], b32[7]),
                ]
            };
            for lane in 0..8u8 {
                assert_eq!(
                    SmirInterpreter::get_lane(&x86.xmm[2], lane, 32),
                    u64::from(expected[lane as usize].to_bits()),
                    "PS opcode {opcode:02X}, lane {lane}",
                );
            }
            assert!(x86.xmm[2][4..].iter().all(|word| *word == 0));
        }

        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = packed_f64(&a64, 0);
            x86.xmm[1] = packed_f64(&b64, 0);
        }
        execute_lifted_x86(&[0xC5, 0xFD, opcode, 0xD1], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            let expected = if opcode == 0xD0 {
                vec![
                    a64[0] - b64[0],
                    a64[1] + b64[1],
                    a64[2] - b64[2],
                    a64[3] + b64[3],
                ]
            } else {
                let op = |x: f64, y: f64| if opcode == 0x7C { x + y } else { x - y };
                vec![
                    op(a64[0], a64[1]),
                    op(b64[0], b64[1]),
                    op(a64[2], a64[3]),
                    op(b64[2], b64[3]),
                ]
            };
            for lane in 0..4u8 {
                assert_eq!(
                    SmirInterpreter::get_lane(&x86.xmm[2], lane, 64),
                    expected[lane as usize].to_bits(),
                    "PD opcode {opcode:02X}, lane {lane}",
                );
            }
        }
    }

    // Legacy destructive semantics retain all state above bit 127.
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = packed_f32(&a32[..4], upper);
        x86.xmm[1] = packed_f32(&b32[..4], 0);
    }
    execute_lifted_x86(&[0xF2, 0x0F, 0xD0, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    ctx.write_vreg(rax, 1);
    assert!(matches!(
        execute_lifted_x86(&[0x66, 0x0F, 0x7C, 0x00], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
}
#[test]
fn lifted_reciprocal_estimates_execute_merges_upper_state_alignment_and_faults() {
    fn packed_f32(values: &[f32], fill: u64) -> VecValue {
        let mut out = [fill; 16];
        for (lane, value) in values.iter().copied().enumerate() {
            SmirInterpreter::set_lane(&mut out, lane as u8, 32, u64::from(value.to_bits()));
        }
        out
    }

    let flags_before = 0xCD7;
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Legacy packed RCPPS is destructive below bit 128 and preserves all
    // architectural vector state above bit 127.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = packed_f32(&[99.0; 4], upper);
        x86.xmm[1] = packed_f32(&[2.0, 4.0, 8.0, 16.0], 0);
    }
    assert!(matches!(
        execute_lifted_x86(&[0x0F, 0x53, 0xC1], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for (lane, expected) in [0.5f32, 0.25, 0.125, 0.0625].into_iter().enumerate() {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[0], lane as u8, 32),
                u64::from(expected.to_bits())
            );
        }
        assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
    }

    // Legacy scalar RSQRTSS sources lane zero from r/m32, merges lanes
    // 1..3 from the old destination, and also preserves state above XMM.
    let scalar_merge = [10.0f32, 11.0, 12.0, 13.0];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = packed_f32(&scalar_merge, upper);
        x86.xmm[1] = packed_f32(&[16.0], 0);
    }
    execute_lifted_x86(&[0xF3, 0x0F, 0x52, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[0], 0, 32),
            u64::from(0.25f32.to_bits())
        );
        for lane in 1..4u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[0], lane, 32),
                u64::from(scalar_merge[lane as usize].to_bits())
            );
        }
        assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
    }

    // VEX.256 computes eight lanes and clears state above bit 255.
    let packed = [1.0f32, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = packed_f32(&packed, 0);
        x86.xmm[2] = [u64::MAX; 16];
    }
    execute_lifted_x86(&[0xC5, 0xFC, 0x53, 0xD1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for (lane, input) in packed.into_iter().enumerate() {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[2], lane as u8, 32),
                u64::from((1.0f32 / input).to_bits())
            );
        }
        assert!(x86.xmm[2][4..].iter().all(|word| *word == 0));
    }

    // VEX scalar merge comes from vvvv, not the old destination or r/m32;
    // all architectural state above bit 127 is cleared.
    let vex_merge = [20.0f32, 21.0, 22.0, 23.0];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = packed_f32(&vex_merge, 0);
        x86.xmm[2] = [u64::MAX; 16];
        x86.xmm[3] = packed_f32(&[4.0, 31.0, 32.0, 33.0], 0);
    }
    execute_lifted_x86(&[0xC5, 0xF2, 0x53, 0xD3], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[2], 0, 32),
            u64::from(0.25f32.to_bits())
        );
        for lane in 1..4u8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[2], lane, 32),
                u64::from(vex_merge[lane as usize].to_bits())
            );
        }
        assert!(x86.xmm[2][2..].iter().all(|word| *word == 0));
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    ctx.write_vreg(rax, 1);
    let sentinel = [0x6B6B_6B6B_6B6B_6B6B; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x0F, 0x53, 0x00], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    // The scalar m32 form has no alignment requirement.
    memory.write(1, &4.0f32.to_le_bytes()).unwrap();
    assert!(matches!(
        execute_lifted_x86(&[0xF3, 0x0F, 0x53, 0x00], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[0], 0, 32),
            u64::from(0.25f32.to_bits())
        );
    }

    // All loads precede the destination commit.
    ctx.write_vreg(rax, 0x1000);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(&[0xC5, 0xFC, 0x53, 0x10], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[2], sentinel);
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_aesni_vaes_executes_fips_vectors_lanes_upper_state_and_faults() {
    use rax_model_x86_64::crypto::aes;

    fn block(bytes: [u8; 16]) -> [u64; 2] {
        [
            u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            u64::from_le_bytes(bytes[8..].try_into().unwrap()),
        ]
    }
    fn packed_blocks(blocks: &[[u64; 2]], fill: u64) -> VecValue {
        let mut out = [fill; 16];
        for (lane, words) in blocks.iter().enumerate() {
            out[lane * 2..lane * 2 + 2].copy_from_slice(words);
        }
        out
    }

    // FIPS 197 AES-128 round-one and final-round intermediate values.
    let round0 = block([
        0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xA0, 0xB0, 0xC0, 0xD0, 0xE0,
        0xF0,
    ]);
    let round1_key = block([
        0xD6, 0xAA, 0x74, 0xFD, 0xD2, 0xAF, 0x72, 0xFA, 0xDA, 0xA6, 0x78, 0xF1, 0xD6, 0xAB, 0x76,
        0xFE,
    ]);
    let round1 = block([
        0x89, 0xD8, 0x10, 0xE8, 0x85, 0x5A, 0xCE, 0x68, 0x2D, 0x18, 0x43, 0xD8, 0xCB, 0x12, 0x8F,
        0xE4,
    ]);
    let round9 = block([
        0xBD, 0x6E, 0x7C, 0x3D, 0xF2, 0xB5, 0x77, 0x9E, 0x0B, 0x61, 0x21, 0x6E, 0x8B, 0x10, 0xB6,
        0x89,
    ]);
    let round10_key = block([
        0x13, 0x11, 0x1D, 0x7F, 0xE3, 0x94, 0x4A, 0x17, 0xF3, 0x07, 0xA7, 0x8B, 0x4D, 0x2B, 0x30,
        0xC5,
    ]);
    let ciphertext = block([
        0x69, 0xC4, 0xE0, 0xD8, 0x6A, 0x7B, 0x04, 0x30, 0xD8, 0xCD, 0xB7, 0x80, 0x70, 0xB4, 0xC5,
        0x5A,
    ]);
    let flags_before = 0xCD7;
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Legacy AESENC is destructive and preserves architectural state above XMM.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = packed_blocks(&[round0], upper);
        x86.xmm[1] = packed_blocks(&[round1_key], 0);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0x38, 0xDC, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[0][..2], &round1);
        assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
    }

    // Legacy AESKEYGENASSIST is checked against the explicit SubWord,
    // RotWord, and RCON=1 result for the AES-128 key 00..0f.
    let original_key = block([
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E,
        0x0F,
    ]);
    let keygen_expected = block([
        0xF2, 0x6B, 0x6F, 0xC5, 0x6A, 0x6F, 0xC5, 0xF2, 0xFE, 0xD7, 0xAB, 0x76, 0xD6, 0xAB, 0x76,
        0xFE,
    ]);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [upper; 16];
        x86.xmm[1] = packed_blocks(&[original_key], 0);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0x3A, 0xDF, 0xC1, 0x01], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[0][..2], &keygen_expected);
        assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
    }

    // VEX.256 applies AESENCLAST independently to each 128-bit lane and
    // clears all state above YMM. Lane zero is the FIPS final round.
    let lane1_state = [0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210];
    let lane1_key = [0x0F1E_2D3C_4B5A_6978, 0x8796_A5B4_C3D2_E1F0];
    let lane1_expected =
        aes::aesenclast(lane1_state[0], lane1_state[1], lane1_key[0], lane1_key[1]);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = packed_blocks(&[round9, lane1_state], 0);
        x86.xmm[2] = [u64::MAX; 16];
        x86.xmm[3] = packed_blocks(&[round10_key, lane1_key], 0);
    }
    execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0xDD, 0xD3], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[2][..2], &ciphertext);
        assert_eq!(x86.xmm[2][2], lane1_expected.0);
        assert_eq!(x86.xmm[2][3], lane1_expected.1);
        assert!(x86.xmm[2][4..].iter().all(|word| *word == 0));
    }

    // EVEX.512 handles four lanes and high registers without masking.
    let states = [round0, round9, lane1_state, original_key];
    let keys = [round1_key, round10_key, lane1_key, keygen_expected];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[17] = packed_blocks(&keys, 0);
        x86.xmm[18] = packed_blocks(&states, 0);
        x86.xmm[19] = [u64::MAX; 16];
    }
    execute_lifted_x86(&[0x62, 0xA2, 0x6D, 0x40, 0xDC, 0xD9], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..4 {
            let expected = aes::aesenc(
                states[lane][0],
                states[lane][1],
                keys[lane][0],
                keys[lane][1],
            );
            assert_eq!(x86.xmm[19][lane * 2], expected.0);
            assert_eq!(x86.xmm[19][lane * 2 + 1], expected.1);
        }
        assert!(x86.xmm[19][8..].iter().all(|word| *word == 0));
    }

    // AESIMC and VEX AESKEYGENASSIST use the same primitive with different
    // legacy/VEX upper-state rules.
    let imc_expected = aes::aesimc(round10_key[0], round10_key[1]);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = [upper; 16];
        x86.xmm[3] = packed_blocks(&[round10_key], 0);
        x86.xmm[10] = packed_blocks(&[original_key], 0);
        x86.xmm[11] = [u64::MAX; 16];
    }
    execute_lifted_x86(&[0x66, 0x0F, 0x38, 0xDB, 0xD3], &mut ctx, &mut memory);
    execute_lifted_x86(&[0xC4, 0x43, 0x79, 0xDF, 0xDA, 0x5A], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[2][..2], &[imc_expected.0, imc_expected.1]);
        assert!(x86.xmm[2][2..].iter().all(|word| *word == upper));
        let expected = aes::aeskeygenassist(original_key[0], original_key[1], 0x5A);
        assert_eq!(&x86.xmm[11][..2], &[expected.0, expected.1]);
        assert!(x86.xmm[11][2..].iter().all(|word| *word == 0));
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let sentinel = [0x6B6B_6B6B_6B6B_6B6B; 16];
    ctx.write_vreg(rax, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x66, 0x0F, 0x38, 0xDE, 0x00], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    // VEX memory is unaligned-capable, and any load fault precedes the
    // destination commit.
    memory.write(1, &round10_key[0].to_le_bytes()).unwrap();
    memory.write(9, &round10_key[1].to_le_bytes()).unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = packed_blocks(&[round9], 0);
        x86.xmm[3] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(&[0xC4, 0xE2, 0x69, 0xDD, 0x18], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[3][..2], &ciphertext);
    }
    ctx.write_vreg(rax, 0x1000);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(&[0xC4, 0xE2, 0x69, 0xDD, 0x18], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[3], sentinel);
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_vex_masked_memory_executes_zeroing_stores_and_element_faults() {
    fn packed_lanes(values: &[u64], bits: u32, fill: u64) -> VecValue {
        let mut value = [fill; 16];
        for (lane, scalar) in values.iter().copied().enumerate() {
            SmirInterpreter::set_lane(&mut value, lane as u8, bits, scalar);
        }
        value
    }

    let flags_before = 0xCD7;
    let rdi = VReg::Arch(ArchReg::X86(X86Reg::Rdi));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    let dwords = (0..8)
        .map(|lane| 0x1020_3040u32.wrapping_add(lane * 0x1111_1111))
        .collect::<Vec<_>>();
    let bytes = dwords
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    memory.write(0x40, &bytes).unwrap();
    ctx.write_vreg(rdi, 0x40);
    let mask32 = (0..8)
        .map(|lane| {
            if lane % 2 == 0 {
                0x8000_0000
            } else {
                0x7FFF_FFFF
            }
        })
        .collect::<Vec<_>>();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = packed_lanes(&mask32, 32, 0);
        x86.xmm[2] = [0xA5A5_A5A5_A5A5_A5A5; 16];
    }
    assert!(matches!(
        execute_lifted_x86(&[0xC4, 0xE2, 0x75, 0x2C, 0x17], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[2], lane, 32),
                if lane % 2 == 0 {
                    u64::from(dwords[lane as usize])
                } else {
                    0
                }
            );
        }
        assert!(x86.xmm[2][4..].iter().all(|word| *word == 0));
    }

    let qwords = [0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00];
    let mask64 = [u64::MAX, i64::MAX as u64];
    memory.write(0x80, &[0x55; 16]).unwrap();
    ctx.write_vreg(rdi, 0x80);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = packed_lanes(&mask64, 64, 0);
        x86.xmm[2] = packed_lanes(&qwords, 64, 0);
    }
    assert!(matches!(
        execute_lifted_x86(&[0xC4, 0xE2, 0xF1, 0x8E, 0x17], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    let mut stored = [0; 16];
    memory.read(0x80, &mut stored).unwrap();
    assert_eq!(&stored[..8], &qwords[0].to_le_bytes());
    assert_eq!(&stored[8..], &[0x55; 8]);

    // Only an active qword may fault. A faulting load leaves the vector
    // destination unchanged because all memory reads precede its commit.
    ctx.write_vreg(rdi, 0x1F8);
    memory.write(0x1F8, &qwords[0].to_le_bytes()).unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = packed_lanes(&[u64::MAX, 0], 64, 0);
    }
    assert!(matches!(
        execute_lifted_x86(&[0xC4, 0xE2, 0xF1, 0x8C, 0x17], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[2][0], qwords[0]);
        assert_eq!(x86.xmm[2][1], 0);
    }

    let sentinel = [0x6B6B_6B6B_6B6B_6B6B; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = packed_lanes(&[0, u64::MAX], 64, 0);
        x86.xmm[2] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(&[0xC4, 0xE2, 0xF1, 0x8C, 0x17], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[2], sentinel);
    }

    ctx.write_vreg(rdi, 0x1_0000);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [0; 16];
        x86.xmm[2] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(&[0xC4, 0xE2, 0xF1, 0x8C, 0x17], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert!(x86.xmm[2].iter().all(|word| *word == 0));
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_pmaddwd_executes_wrap_widths_masks_complete_memory_and_faults() {
    fn packed_words(values: &[u16], fill: u64) -> VecValue {
        let mut out = [fill; 16];
        for (lane, value) in values.iter().copied().enumerate() {
            let shift = (lane % 4) * 16;
            out[lane / 4] = (out[lane / 4] & !(0xFFFFu64 << shift)) | (u64::from(value) << shift);
        }
        out
    }

    fn dwords(value: &VecValue, count: usize) -> Vec<u32> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count * 4)
            .collect::<Vec<_>>()
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }
    fn reference(a: &[u16], b: &[u16]) -> Vec<u32> {
        a.chunks_exact(2)
            .zip(b.chunks_exact(2))
            .map(|(a, b)| {
                let lo = i32::from(a[0] as i16).wrapping_mul(i32::from(b[0] as i16));
                let hi = i32::from(a[1] as i16).wrapping_mul(i32::from(b[1] as i16));
                lo.wrapping_add(hi) as u32
            })
            .collect()
    }

    let mut a = (0..32)
        .map(|lane| 0x8101u16.wrapping_add((lane as u16).wrapping_mul(0x1237)))
        .collect::<Vec<_>>();
    let mut b = (0..32)
        .map(|lane| 0xFEDCu16.wrapping_sub((lane as u16).wrapping_mul(0x091D)))
        .collect::<Vec<_>>();
    a[..2].copy_from_slice(&[0x8000, 0x8000]);
    b[..2].copy_from_slice(&[0x8000, 0x8000]);
    let expected = reference(&a, &b);
    assert_eq!(expected[0], 0x8000_0000);

    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let sentinel = [0x6B6B_6B6B_6B6B_6B6Bu64; 16];
    let flags_before = 0xCD7;
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2] = packed_words(&a[..8], upper);
        x86.xmm[1] = packed_words(&b[..8], 0);
    }
    execute_lifted_x86(&[0x66, 0x0F, 0xF5, 0xD1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(dwords(&x86.xmm[2], 4), expected[..4]);
        assert!(x86.xmm[2][2..].iter().all(|word| *word == upper));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[8] = sentinel;
        x86.xmm[9] = packed_words(&a[..16], 0);
        x86.xmm[10] = packed_words(&b[..16], 0);
    }
    execute_lifted_x86(&[0xC4, 0x41, 0x35, 0xF5, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(dwords(&x86.xmm[8], 8), expected[..8]);
        assert!(x86.xmm[8][4..].iter().all(|word| *word == 0));
    }

    let mask = 0xA55Au64;
    for (p2, zeroing) in [(0x41, false), (0xC1, true)] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[16] = sentinel;
            x86.xmm[17] = packed_words(&a, 0);
            x86.xmm[18] = packed_words(&b, 0);
        }
        ctx.write_vreg(k1, mask);
        execute_lifted_x86(&[0x62, 0xA1, 0x75, p2, 0xF5, 0xC2], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            let actual = dwords(&x86.xmm[16], 16);
            for lane in 0..16 {
                assert_eq!(
                    actual[lane],
                    if mask >> lane & 1 != 0 {
                        expected[lane]
                    } else if zeroing {
                        0
                    } else {
                        0x6B6B_6B6B
                    },
                );
            }
        }
    }

    let memory_bytes = b[..8]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    memory.write(0x80, &memory_bytes).unwrap();
    ctx.write_vreg(rax, 0x80);
    ctx.write_vreg(k1, 0b0101);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = packed_words(&a[..8], 0);
    }
    execute_lifted_x86(&[0x62, 0xF1, 0x75, 0x09, 0xF5, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let actual = dwords(&x86.xmm[0], 4);
        for lane in 0..4 {
            assert_eq!(
                actual[lane],
                if 0b0101 >> lane & 1 != 0 {
                    expected[lane]
                } else {
                    0x6B6B_6B6B
                },
            );
        }
    }

    // E4NF requires the entire m128 even with an all-zero destination mask.
    ctx.write_vreg(rax, 0xF8);
    ctx.write_vreg(k1, 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF1, 0x75, 0x09, 0xF5, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    ctx.write_vreg(rax, 0x81);
    let misaligned = execute_lifted_x86(&[0x66, 0x0F, 0xF5, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn lifted_packed_shift_count_executes_full_counts_masks_mem128_and_faults() {
    fn packed(values: &[u64], bits: u32, fill: u64) -> VecValue {
        let mut out = [fill; 16];
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        for (lane, value) in values.iter().copied().enumerate() {
            let bit = lane * bits as usize;
            let word = bit / 64;
            let shift = bit % 64;
            out[word] = (out[word] & !(mask << shift)) | ((value & mask) << shift);
        }
        out
    }

    fn lanes(value: &VecValue, bits: u32, count: usize) -> Vec<u64> {
        (0..count)
            .map(|lane| SmirInterpreter::get_lane(value, lane as u8, bits))
            .collect()
    }

    fn source(bits: u32, count: usize) -> Vec<u64> {
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        (0..count)
            .map(|lane| {
                (0xA55A_C33C_F00F_8111u64 ^ (lane as u64).wrapping_mul(0x1111_2222_3333_4445))
                    & mask
            })
            .collect()
    }

    fn shifted(value: u64, bits: u32, amount: u64, shift: ShiftOp) -> u64 {
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let value = value & mask;
        if amount >= u64::from(bits) {
            return if shift == ShiftOp::Asr && value & (1u64 << (bits - 1)) != 0 {
                mask
            } else {
                0
            };
        }
        match shift {
            ShiftOp::Lsl => (value << amount) & mask,
            ShiftOp::Lsr => value >> amount,
            ShiftOp::Asr => {
                let signed = if bits == 64 {
                    value as i64
                } else {
                    ((value << (64 - bits)) as i64) >> (64 - bits)
                };
                ((signed >> amount) as u64) & mask
            }
            _ => unreachable!(),
        }
    }

    let flags_before = 0xCD7;
    let upper = 0xA5A5_A5A5_A5A5_A5A5;
    let sentinel = [0x6B6B_6B6B_6B6B_6B6Bu64; 16];
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // The prefix-free forms shift a 64-bit MMX destination by the complete
    // low 64-bit count from mm/m64, then enter MMX state without changing
    // x87 TOP or integer flags.
    for (opcode, bits, shift) in [
        (0xD1, 16, ShiftOp::Lsr),
        (0xD2, 32, ShiftOp::Lsr),
        (0xD3, 64, ShiftOp::Lsr),
        (0xE1, 16, ShiftOp::Asr),
        (0xE2, 32, ShiftOp::Asr),
        (0xF1, 16, ShiftOp::Lsl),
        (0xF2, 32, ShiftOp::Lsl),
        (0xF3, 64, ShiftOp::Lsl),
    ] {
        let input = source(bits, 64 / bits as usize);
        let packed_input = packed(&input, bits, 0)[0];
        for amount in [
            0,
            u64::from(bits - 1),
            u64::from(bits),
            u64::from(bits + 1),
            1 << 40,
        ] {
            if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                x86.mm[0] = packed_input;
                x86.mm[1] = amount;
                x86.x87.tag_word = 0xFFFF;
                x86.x87.status_word = 5 << 11;
            }
            execute_lifted_x86(&[0x0F, opcode, 0xC1], &mut ctx, &mut memory);
            if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
                let actual = packed(&[x86.mm[0]], 64, 0);
                assert_eq!(
                    lanes(&actual, bits, input.len()),
                    input
                        .iter()
                        .map(|value| shifted(*value, bits, amount, shift))
                        .collect::<Vec<_>>(),
                    "MMX opcode {opcode:02X}, count {amount}",
                );
                assert_eq!(x86.x87.tag_word, 0);
                assert_eq!(x86.x87.status_word & 0x3800, 5 << 11);
            }
        }
    }

    // Destructive aliases must read the complete original destination as
    // the count before committing the result.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 4;
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0xF1, 0xC0], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 64);
        assert_eq!(x86.x87.tag_word, 0);
    }

    // An unaligned m64 count is legal and is fully read before either the
    // destination or x87 tags are changed.
    memory.write(0x81, &3u64.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x81);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0x8001_7FFF_F00F_00F0;
        x86.x87.tag_word = 0xFFFF;
    }
    execute_lifted_x86(&[0x0F, 0xD1, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0x1000_0FFF_1E01_001E);
        assert_eq!(x86.x87.tag_word, 0);
    }

    ctx.write_vreg(rax, 0xFC);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mm[0] = 0xA55A_C33C_F00F_8111;
        x86.x87.tag_word = 0xFFFF;
    }
    let mmx_fault = execute_lifted_x86(&[0x0F, 0xD1, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        mmx_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mm[0], 0xA55A_C33C_F00F_8111);
        assert_eq!(x86.x87.tag_word, 0xFFFF);
    }

    for (opcode, bits, shift) in [
        (0xD1, 16, ShiftOp::Lsr),
        (0xD2, 32, ShiftOp::Lsr),
        (0xD3, 64, ShiftOp::Lsr),
        (0xE1, 16, ShiftOp::Asr),
        (0xE2, 32, ShiftOp::Asr),
        (0xF1, 16, ShiftOp::Lsl),
        (0xF2, 32, ShiftOp::Lsl),
        (0xF3, 64, ShiftOp::Lsl),
    ] {
        let input = source(bits, 128 / bits as usize);
        for amount in [
            0,
            u64::from(bits - 1),
            u64::from(bits),
            u64::from(bits + 1),
            1 << 40,
        ] {
            if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                x86.xmm[0] = sentinel;
                x86.xmm[1] = packed(&input, bits, 0);
                x86.xmm[2] = [amount, u64::MAX, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            }
            execute_lifted_x86(&[0xC5, 0xF1, opcode, 0xC2], &mut ctx, &mut memory);
            if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
                assert_eq!(
                    lanes(&x86.xmm[0], bits, input.len()),
                    input
                        .iter()
                        .map(|value| shifted(*value, bits, amount, shift))
                        .collect::<Vec<_>>(),
                    "opcode {opcode:02X}, count {amount}",
                );
                assert!(x86.xmm[0][2..].iter().all(|word| *word == 0));
            }
        }
    }

    // Legacy destructive semantics preserve all state above bit 127.
    let input16 = source(16, 8);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = packed(&input16, 16, upper);
        x86.xmm[1] = [16, u64::MAX, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    }
    execute_lifted_x86(&[0x66, 0x0F, 0xE1, 0xC1], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            lanes(&x86.xmm[0], 16, 8),
            input16
                .iter()
                .map(|value| shifted(*value, 16, 16, ShiftOp::Asr))
                .collect::<Vec<_>>(),
        );
        assert!(x86.xmm[0][2..].iter().all(|word| *word == upper));
    }

    // A 256-bit data source still takes its single count from xmm10; the
    // upper 64 bits of that XMM count operand are ignored.
    let input32 = source(32, 8);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[8] = sentinel;
        x86.xmm[9] = packed(&input32, 32, 0);
        x86.xmm[10] = [3, u64::MAX, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    }
    execute_lifted_x86(&[0xC4, 0x41, 0x35, 0xD2, 0xC2], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            lanes(&x86.xmm[8], 32, 8),
            input32
                .iter()
                .map(|value| shifted(*value, 32, 3, ShiftOp::Lsr))
                .collect::<Vec<_>>(),
        );
        assert!(x86.xmm[8][4..].iter().all(|word| *word == 0));
    }

    // EVEX.W=1 selects VPSRAQ. Validate both merge and zero destination
    // masks over independently encoded high registers.
    let input64 = source(64, 8);
    let mask = 0xA5u64;
    for (p2, zeroing) in [(0x41, false), (0xC1, true)] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[16] = sentinel;
            x86.xmm[17] = packed(&input64, 64, 0);
            x86.xmm[18] = [4, u64::MAX, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        }
        ctx.write_vreg(k1, mask);
        execute_lifted_x86(&[0x62, 0xA1, 0xF5, p2, 0xE2, 0xC2], &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            let actual = lanes(&x86.xmm[16], 64, 8);
            for lane in 0..8 {
                assert_eq!(
                    actual[lane],
                    if mask >> lane & 1 != 0 {
                        shifted(input64[lane], 64, 4, ShiftOp::Asr)
                    } else if zeroing {
                        0
                    } else {
                        0x6B6B_6B6B_6B6B_6B6B
                    },
                );
            }
        }
    }

    let count_bytes = [3u64, u64::MAX]
        .into_iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    memory.write(0x81, &count_bytes).unwrap();
    ctx.write_vreg(rax, 0x81);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = packed(&input32, 32, 0);
    }
    execute_lifted_x86(&[0xC5, 0xF5, 0xD2, 0x00], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            lanes(&x86.xmm[0], 32, 8),
            input32
                .iter()
                .map(|value| shifted(*value, 32, 3, ShiftOp::Lsr))
                .collect::<Vec<_>>(),
        );
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
    }
    let misaligned = execute_lifted_x86(&[0x66, 0x0F, 0xD2, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        misaligned,
        BlockResult::Exit(ExitReason::GeneralProtection { error_code: 0, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], sentinel);
    }

    // E4NF Mem128 is all-or-fault even when every destination mask bit is 0.
    ctx.write_vreg(rax, 0xF8);
    ctx.write_vreg(k1, 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.xmm[1] = packed(&input16, 16, 0);
    }
    let fault = execute_lifted_x86(&[0x62, 0xF1, 0x75, 0x09, 0xE1, 0x00], &mut ctx, &mut memory);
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
