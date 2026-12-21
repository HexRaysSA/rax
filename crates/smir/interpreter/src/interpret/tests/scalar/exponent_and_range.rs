use super::*;

#[test]
fn lifted_get_exponent_executes_exact_specials_daz_masks_sae_and_faults() {
    fn vector_u32(values: &[u32], fill: u64) -> VecValue {
        let mut bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let mut result = [fill; 16];
        for (index, chunk) in bytes.chunks_exact(8).enumerate() {
            result[index] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        result
    }
    fn lanes_u32(value: &VecValue, count: usize) -> Vec<u32> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count * 4)
            .collect::<Vec<_>>()
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }
    fn vector_u16(values: &[u16], fill: u64) -> VecValue {
        let mut bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let mut result = [fill; 16];
        for (index, chunk) in bytes.chunks_exact(8).enumerate() {
            result[index] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        result
    }
    fn lanes_u16(value: &VecValue, count: usize) -> Vec<u16> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count * 2)
            .collect::<Vec<_>>()
            .chunks_exact(2)
            .map(|chunk| u16::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }

    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);

    // Normal, zero, and denormal FP32 lanes use floor(log2(abs(x))). A
    // preserved denormal records DE and every integer result is exact.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3] = vector_u32(
            &[1.0f32.to_bits(), 3.0f32.to_bits(), (-0.0f32).to_bits(), 1],
            0,
        );
        x86.mxcsr = 0x1F80;
    }
    let packed = execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x08, 0x42, 0xCB], &mut ctx, &mut memory);
    assert!(matches!(packed, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            lanes_u32(&x86.xmm[1], 4),
            [
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                f32::NEG_INFINITY.to_bits(),
                (-149.0f32).to_bits(),
            ]
        );
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
        assert_eq!(x86.mxcsr & 0x3F, 1 << 1);
    }

    // FP32/FP64 DAZ converts a denormal to signed zero before GETEXP,
    // whereas AVX512-FP16 ignores DAZ and still reports DE.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = vector_u32(&[1, 0, 0, 0], 0);
        x86.mxcsr = 0x1F80 | (1 << 6);
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x08, 0x42, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes_u32(&x86.xmm[1], 1), [f32::NEG_INFINITY.to_bits()]);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = vector_u16(&[1, 0, 0, 0, 0, 0, 0, 0], 0);
        x86.mxcsr = 0x1F80 | (1 << 6);
    }
    execute_lifted_x86(&[0x62, 0xF6, 0x7D, 0x08, 0x42, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes_u16(&x86.xmm[1], 1), [0xCE00]); // -24.0h
        assert_ne!(x86.mxcsr & (1 << 1), 0);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0xFD, 0x08, 0x42, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], (-1074.0f64).to_bits());
        assert_ne!(x86.mxcsr & (1 << 1), 0);
    }

    // Scalar writemasking affects only the low element. Upper XMM lanes
    // always come from EVEX.vvvv, and state above bit 127 is cleared.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = vector_u32(&[7.0f32.to_bits(); 4], sentinel[0]);
        x86.xmm[2] = vector_u32(
            &[
                99.0f32.to_bits(),
                11.0f32.to_bits(),
                12.0f32.to_bits(),
                13.0f32.to_bits(),
            ],
            sentinel[0],
        );
        x86.xmm[3] = vector_u32(&[8.0f32.to_bits(), 0, 0, 0], 0);
        x86.k[2] = 0;
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x0A, 0x43, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            lanes_u32(&x86.xmm[1], 4),
            [7.0f32, 11.0, 12.0, 13.0].map(f32::to_bits)
        );
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x8A, 0x43, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes_u32(&x86.xmm[1], 1), [0]);
    }

    // SNaN quieting preserves sign and payload. Unmasked IE commits MXCSR
    // but traps atomically; SAE suppresses both status and the trap.
    let snan = 0xFF80_1234u32;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3] = vector_u32(&[snan, 0, 0, 0], 0);
        x86.mxcsr = 0x1F80 & !(1 << 7);
    }
    let invalid = execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x08, 0x42, 0xCB], &mut ctx, &mut memory);
    assert!(matches!(
        invalid,
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
        assert_ne!(x86.mxcsr & 1, 0);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3] = vector_u32(&[snan; 16], 0);
        x86.mxcsr = 0x1F80 & !(1 << 7);
    }
    let sae = execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x18, 0x42, 0xCB], &mut ctx, &mut memory);
    assert!(matches!(sae, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes_u32(&x86.xmm[1], 1), [snan | 0x0040_0000]);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }

    // An inactive lane neither examines its SNaN nor accesses memory.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3] = vector_u32(&[snan; 4], 0);
        x86.k[2] = 0;
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x0A, 0x42, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[1][..2], &sentinel[..2]);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }

    ctx.write_vreg(rax, 0x300);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[2] = vector_u32(
            &[
                0.0f32.to_bits(),
                11.0f32.to_bits(),
                12.0f32.to_bits(),
                13.0f32.to_bits(),
            ],
            0,
        );
        x86.k[2] = 0;
    }
    let suppressed_fault =
        execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x0A, 0x43, 0x08], &mut ctx, &mut memory);
    assert!(matches!(
        suppressed_fault,
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[2] = 1;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x0A, 0x43, 0x08], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
    }

    // Packed broadcasts aggregate only the mask bits corresponding to
    // encoded lanes: no applicable lane performs no read, while any
    // applicable active lane performs the single scalar memory access.
    let mut broadcast_preserved = sentinel;
    broadcast_preserved[8..].fill(0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.k[2] = 1 << 63;
    }
    let suppressed_broadcast =
        execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x5A, 0x42, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        suppressed_broadcast,
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], broadcast_preserved);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[2] = 1;
    }
    let broadcast_fault =
        execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x5A, 0x42, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        broadcast_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], broadcast_preserved);
    }
}
#[test]
fn lifted_get_mantissa_executes_controls_specials_daz_masks_sae_and_faults() {
    fn vector_u32(values: &[u32], fill: u64) -> VecValue {
        let mut bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let mut result = [fill; 16];
        for (index, chunk) in bytes.chunks_exact(8).enumerate() {
            result[index] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        result
    }
    fn lanes_u32(value: &VecValue, count: usize) -> Vec<u32> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count * 4)
            .collect::<Vec<_>>()
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }
    fn vector_u16(values: &[u16], fill: u64) -> VecValue {
        let mut bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let mut result = [fill; 16];
        for (index, chunk) in bytes.chunks_exact(8).enumerate() {
            result[index] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        result
    }
    fn lanes_u16(value: &VecValue, count: usize) -> Vec<u16> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count * 2)
            .collect::<Vec<_>>()
            .chunks_exact(2)
            .map(|chunk| u16::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }

    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);

    // The four normalization intervals are exact exponent-field rewrites.
    // Reserved high immediate bits are encoded and ignored semantically.
    for (imm, expected) in [
        (0x00, 1.5f32),
        (0x01, 0.75),
        (0x02, 0.75),
        (0x03, 0.75),
        (0xF3, 0.75),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[1] = sentinel;
            x86.xmm[3] = vector_u32(&[3.0f32.to_bits(); 4], 0);
            x86.mxcsr = 0x1F80;
        }
        let result = execute_lifted_x86(
            &[0x62, 0xF3, 0x7D, 0x08, 0x26, 0xCB, imm],
            &mut ctx,
            &mut memory,
        );
        assert!(matches!(result, BlockResult::Exit(ExitReason::Halt)));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(lanes_u32(&x86.xmm[1], 4), [expected.to_bits(); 4]);
            assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
            assert_eq!(x86.mxcsr & 0x3F, 0);
        }
    }

    // SC=00 preserves a negative sign, SC=01 forces positive, and SC=1x
    // rejects negative nonzero inputs with canonical indefinite and IE.
    for (imm, expected, status) in [
        (0x00, (-1.5f32).to_bits(), 0),
        (0x04, 1.5f32.to_bits(), 0),
        (0x08, 0xFFC0_0000, 1),
        (0x0C, 0xFFC0_0000, 1),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[3] = vector_u32(&[(-3.0f32).to_bits(); 4], 0);
            x86.mxcsr = 0x1F80;
        }
        execute_lifted_x86(
            &[0x62, 0xF3, 0x7D, 0x08, 0x26, 0xCB, imm],
            &mut ctx,
            &mut memory,
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(lanes_u32(&x86.xmm[1], 1), [expected]);
            assert_eq!(x86.mxcsr & 1, status);
        }
    }

    // Special values ignore interval control. NaN payload/sign survive
    // quieting; negative zero and infinity still obey SC[0].
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = vector_u32(
            &[
                0.0f32.to_bits(),
                (-0.0f32).to_bits(),
                f32::INFINITY.to_bits(),
                f32::NEG_INFINITY.to_bits(),
            ],
            0,
        );
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x08, 0x26, 0xCB, 0x03],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            lanes_u32(&x86.xmm[1], 4),
            [1.0f32, -1.0, 1.0, -1.0].map(f32::to_bits)
        );
    }
    let qnan = 0xFFC0_1234u32;
    let snan = 0xFF80_5678u32;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = vector_u32(&[qnan, snan, qnan, snan], 0);
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x08, 0x26, 0xCB, 0x08],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            lanes_u32(&x86.xmm[1], 4),
            [qnan, snan | 0x0040_0000, qnan, snan | 0x0040_0000]
        );
        assert_ne!(x86.mxcsr & 1, 0);
    }

    // FP32 DAZ converts a denormal to signed zero. FP16 ignores DAZ and
    // reports DE; interval 01 exposes the source exponent parity.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = vector_u32(&[1, 0, 0, 0], 0);
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x08, 0x26, 0xCB, 0x01],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes_u32(&x86.xmm[1], 1), [0.5f32.to_bits()]);
        assert_ne!(x86.mxcsr & (1 << 1), 0);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = vector_u32(&[0x8000_0001, 0, 0, 0], 0);
        x86.mxcsr = 0x1F80 | (1 << 6);
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x08, 0x26, 0xCB, 0x08],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes_u32(&x86.xmm[1], 1), [(-1.0f32).to_bits()]);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = vector_u16(&[1; 8], 0);
        x86.mxcsr = 0x1F80 | (1 << 6);
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x7C, 0x08, 0x26, 0xCB, 0x01],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes_u16(&x86.xmm[1], 1), [0x3C00]); // +1.0h
        assert_ne!(x86.mxcsr & (1 << 1), 0);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = [
            1,
            3.0f64.to_bits(),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0xFD, 0x08, 0x26, 0xCB, 0x01],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 1.0f64.to_bits()); // exponent -1074 is even
        assert_eq!(x86.xmm[1][1], 0.75f64.to_bits());
        assert_ne!(x86.mxcsr & (1 << 1), 0);
    }

    // An inactive lane neither classifies its SNaN nor updates MXCSR.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3] = vector_u32(&[snan; 4], 0);
        x86.k[2] = 0;
        x86.mxcsr = 0x1F80 & !(1 << 7);
    }
    let masked_snan = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x0A, 0x26, 0xCB, 0x08],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(masked_snan, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[1][..2], &sentinel[..2]);
        assert_eq!(x86.mxcsr & 1, 0);
    }

    // Unmasked IE/DE trap atomically. SAE suppresses both status and trap
    // while retaining the architecturally selected indefinite result.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3] = vector_u32(&[(-3.0f32).to_bits(); 4], 0);
        x86.mxcsr = 0x1F80 & !(1 << 7);
    }
    let invalid = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x08, 0x26, 0xCB, 0x08],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        invalid,
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
        assert_ne!(x86.mxcsr & 1, 0);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3] = vector_u32(&[1; 4], 0);
        x86.mxcsr = 0x1F80 & !(1 << 8);
    }
    let denormal = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x08, 0x26, 0xCB, 0x00],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        denormal,
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
        assert_ne!(x86.mxcsr & (1 << 1), 0);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3] = vector_u32(&[(-3.0f32).to_bits(); 16], 0);
        x86.mxcsr = 0x1F80 & !(1 << 7);
    }
    let sae = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x18, 0x26, 0xCB, 0x08],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(sae, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes_u32(&x86.xmm[1], 1), [0xFFC0_0000]);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }

    // Scalar writemasking applies only to the low element; upper XMM bits
    // come from EVEX.vvvv and state above bit 127 is cleared.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = vector_u32(&[7.0f32.to_bits(); 4], sentinel[0]);
        x86.xmm[2] = vector_u32(
            &[
                99.0f32.to_bits(),
                11.0f32.to_bits(),
                12.0f32.to_bits(),
                13.0f32.to_bits(),
            ],
            sentinel[0],
        );
        x86.xmm[3] = vector_u32(&[3.0f32.to_bits(), 0, 0, 0], 0);
        x86.k[2] = 0;
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x6D, 0x0A, 0x27, 0xCB, 0x03],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            lanes_u32(&x86.xmm[1], 4),
            [7.0f32, 11.0, 12.0, 13.0].map(f32::to_bits)
        );
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x6D, 0x8A, 0x27, 0xCB, 0x03],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes_u32(&x86.xmm[1], 1), [0]);
    }

    // Inactive masks suppress source exceptions and invalid memory. An
    // applicable active bit exposes the scalar memory fault atomically.
    ctx.write_vreg(rax, 0x300);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[2] = 0;
        x86.mxcsr = 0x1F80;
    }
    let suppressed_fault = execute_lifted_x86(
        &[0x62, 0xF3, 0x6D, 0x0A, 0x27, 0x08, 0x03],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        suppressed_fault,
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[2] = 1;
    }
    let fault = execute_lifted_x86(
        &[0x62, 0xF3, 0x6D, 0x0A, 0x27, 0x08, 0x03],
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

    let mut packed_preserved = sentinel;
    packed_preserved[8..].fill(0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = sentinel;
        x86.k[2] = 1 << 63;
    }
    let suppressed_broadcast = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x5A, 0x26, 0x00, 0x03],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        suppressed_broadcast,
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], packed_preserved);
    }
}
#[test]
fn lifted_reduce_executes_remainders_special_cases_exceptions_masks_and_faults() {
    fn vector_u32(values: &[u32], fill: u64) -> VecValue {
        let mut bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let mut result = [fill; 16];
        for (index, chunk) in bytes.chunks_exact(8).enumerate() {
            result[index] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        result
    }
    fn lanes_u32(value: &VecValue, count: usize) -> Vec<u32> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count * 4)
            .collect::<Vec<_>>()
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }
    fn vector_u16(values: &[u16], fill: u64) -> VecValue {
        let mut bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let mut result = [fill; 16];
        for (index, chunk) in bytes.chunks_exact(8).enumerate() {
            result[index] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        result
    }
    fn lanes_u16(value: &VecValue, count: usize) -> Vec<u16> {
        value
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(count * 2)
            .collect::<Vec<_>>()
            .chunks_exact(2)
            .map(|chunk| u16::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }

    const IE: u32 = 1;
    const UE: u32 = 1 << 4;
    const PE: u32 = 1 << 5;
    const DAZ: u32 = 1 << 6;
    const IM: u32 = 1 << 7;
    const PM: u32 = 1 << 12;
    const FTZ: u32 = 1 << 15;

    let sentinel = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);

    // M=0 selects the integer grid. REDUCE returns source minus the grid
    // point selected by each immediate rounding mode.
    let source = [1.5f32, 2.5, -1.5, -2.5].map(f32::to_bits);
    for (imm, expected) in [
        (0x00, [-0.5f32, 0.5, 0.5, -0.5]),
        (0x01, [0.5f32, 0.5, 0.5, 0.5]),
        (0x02, [-0.5f32, -0.5, -0.5, -0.5]),
        (0x03, [0.5f32, 0.5, -0.5, -0.5]),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[1] = sentinel;
            x86.xmm[3] = vector_u32(&source, 0);
            x86.mxcsr = 0x1F80;
        }
        let result = execute_lifted_x86(
            &[0x62, 0xF3, 0x7D, 0x08, 0x56, 0xCB, imm],
            &mut ctx,
            &mut memory,
        );
        assert!(matches!(result, BlockResult::Exit(ExitReason::Halt)));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(lanes_u32(&x86.xmm[1], 4), expected.map(f32::to_bits));
            assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
            assert_eq!(x86.mxcsr & PE, 0);
        }
    }

    // imm[2] selects MXCSR.RC. Here round-up maps 1.25 to 2.0, leaving
    // -0.75. The internal round-to-grid step does not itself report precision.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3] = vector_u32(&[1.25f32.to_bits(); 4], 0);
        x86.mxcsr = (0x1F80 & !(3 << 13)) | (2 << 13);
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x08, 0x56, 0xCB, 0x04],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes_u32(&x86.xmm[1], 4), [(-0.75f32).to_bits(); 4]);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3] = vector_u32(&[1; 4], 0);
        x86.mxcsr = (0x1F80 | FTZ) & !PM;
    }
    let precision = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x08, 0x56, 0xCB, 0x00],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        precision,
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
        assert_ne!(x86.mxcsr & PE, 0);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.mxcsr = (0x1F80 | FTZ) & !PM;
    }
    let precision_suppressed = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x08, 0x56, 0xCB, 0x08],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        precision_suppressed,
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes_u32(&x86.xmm[1], 4), [0; 4]);
        assert_eq!(x86.mxcsr & PE, 0);
    }

    // Infinities reduce to +0. Exact zero signs are determined by RC:
    // round-down produces -0 and every other mode produces +0.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = vector_u32(
            &[
                0.0f32.to_bits(),
                (-0.0f32).to_bits(),
                f32::INFINITY.to_bits(),
                f32::NEG_INFINITY.to_bits(),
            ],
            0,
        );
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x08, 0x56, 0xCB, 0x01],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes_u32(&x86.xmm[1], 4), [0x8000_0000, 0x8000_0000, 0, 0]);
    }

    // QNaN payloads survive; SNaNs quiet and raise IE unless SAE applies.
    let qnan = 0xFFC0_1234u32;
    let snan = 0xFF80_5678u32;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3] = vector_u32(&[qnan, snan, qnan, snan], 0);
        x86.mxcsr = 0x1F80 & !IM;
    }
    let invalid = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x08, 0x56, 0xCB, 0x00],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        invalid,
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
        assert_ne!(x86.mxcsr & IE, 0);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3] = vector_u32(&[snan; 16], 0);
        x86.mxcsr = 0x1F80 & !IM;
    }
    let sae = execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x18, 0x56, 0xCB, 0x00],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(sae, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes_u32(&x86.xmm[1], 1), [snan | 0x0040_0000]);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }

    // FP32 DAZ consumes denormals as zero. An exact tiny remainder does not
    // report precision unless FTZ flushes it. FP16 ignores DAZ and FTZ.
    for (mxcsr, expected) in [(0x1F80, 1u32), (0x1F80 | DAZ, 0u32)] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[3] = vector_u32(&[1; 4], 0);
            x86.mxcsr = mxcsr;
        }
        execute_lifted_x86(
            &[0x62, 0xF3, 0x7D, 0x08, 0x56, 0xCB, 0x00],
            &mut ctx,
            &mut memory,
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(lanes_u32(&x86.xmm[1], 4), [expected; 4]);
            assert_eq!(x86.mxcsr & (UE | PE), 0);
        }
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = vector_u32(&[1; 4], 0);
        x86.mxcsr = 0x1F80 | FTZ;
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x7D, 0x08, 0x56, 0xCB, 0x08],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes_u32(&x86.xmm[1], 4), [0; 4]);
        assert_eq!(x86.mxcsr & (UE | PE), 0);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3] = vector_u16(&[1; 8], 0);
        x86.mxcsr = 0x1F80 | DAZ | FTZ;
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x7C, 0x08, 0x56, 0xCB, 0xF0],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes_u16(&x86.xmm[1], 8), [1; 8]);
        assert_eq!(x86.mxcsr & (UE | PE), 0);
    }

    // Scalar writemasking changes only the low element, sources upper XMM
    // bits from vvvv, and suppresses inactive source exceptions/faults.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = vector_u32(&[7.0f32.to_bits(); 4], sentinel[0]);
        x86.xmm[2] = vector_u32(
            &[
                99.0f32.to_bits(),
                11.0f32.to_bits(),
                12.0f32.to_bits(),
                13.0f32.to_bits(),
            ],
            sentinel[0],
        );
        x86.xmm[3] = vector_u32(&[snan, 0, 0, 0], 0);
        x86.k[2] = 0;
        x86.mxcsr = 0x1F80 & !IM;
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x6D, 0x0A, 0x57, 0xCB, 0x00],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            lanes_u32(&x86.xmm[1], 4),
            [7.0f32, 11.0, 12.0, 13.0].map(f32::to_bits)
        );
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
        assert_eq!(x86.mxcsr & IE, 0);
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x6D, 0x8A, 0x57, 0xCB, 0x00],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(lanes_u32(&x86.xmm[1], 1), [0]);
    }

    ctx.write_vreg(rax, 0x300);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[2] = 0;
        x86.mxcsr = 0x1F80;
    }
    let suppressed_fault = execute_lifted_x86(
        &[0x62, 0xF3, 0x6D, 0x0A, 0x57, 0x08, 0x00],
        &mut ctx,
        &mut memory,
    );
    assert!(matches!(
        suppressed_fault,
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[2] = 1;
    }
    let fault = execute_lifted_x86(
        &[0x62, 0xF3, 0x6D, 0x0A, 0x57, 0x08, 0x00],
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
}
#[test]
fn x86_range_exact_semantics_cover_controls_nans_daz_and_ties() {
    let first = u64::from((-2.0f32).to_bits());
    let second = u64::from(3.0f32.to_bits());
    for sign_control in 0..4u8 {
        for compare in 0..4u8 {
            let imm = compare | (sign_control << 2);
            let selected = match compare {
                0 | 2 => first,
                _ => second,
            };
            let expected_sign = match sign_control {
                0 => first & 0x8000_0000,
                1 => selected & 0x8000_0000,
                2 => 0,
                _ => 0x8000_0000,
            };
            let result = SmirInterpreter::x86_simd_range(first, second, X86_SIMD_F32, 0x1F80, imm);
            assert_eq!(
                result.bits,
                expected_sign | (selected & 0x7FFF_FFFF),
                "imm={imm:#04x}"
            );
            assert_eq!(result.status, 0);
        }
    }

    let positive_zero = u64::from(0.0f32.to_bits());
    let negative_zero = u64::from((-0.0f32).to_bits());
    for (a, b) in [
        (positive_zero, negative_zero),
        (negative_zero, positive_zero),
    ] {
        for compare in 0..4u8 {
            let result = SmirInterpreter::x86_simd_range(a, b, X86_SIMD_F32, 0x1F80, compare | 4);
            assert_eq!(
                result.bits,
                if compare & 1 == 0 {
                    negative_zero
                } else {
                    positive_zero
                },
                "opposite-zero compare={compare}, a={a:#x}, b={b:#x}"
            );
        }
    }

    let positive_two = u64::from(2.0f32.to_bits());
    let negative_two = u64::from((-2.0f32).to_bits());
    for (a, b) in [(positive_two, negative_two), (negative_two, positive_two)] {
        assert_eq!(
            SmirInterpreter::x86_simd_range(a, b, X86_SIMD_F32, 0x1F80, 6).bits,
            negative_two
        );
        assert_eq!(
            SmirInterpreter::x86_simd_range(a, b, X86_SIMD_F32, 0x1F80, 7).bits,
            positive_two
        );
    }

    let first_snan = 0x7F80_1234u64;
    let second_snan = 0xFF80_5678u64;
    let first_qnan = 0xFFC1_2345u64;
    let second_qnan = 0x7FC5_6789u64;
    let both_snan =
        SmirInterpreter::x86_simd_range(first_snan, second_snan, X86_SIMD_F32, 0x1F80, 0x0C);
    assert_eq!(both_snan.bits, first_snan | 0x0040_0000);
    assert_eq!(both_snan.status, 1);
    let second_snan_result =
        SmirInterpreter::x86_simd_range(first_qnan, second_snan, X86_SIMD_F32, 0x1F80, 0);
    assert_eq!(second_snan_result.bits, second_snan | 0x0040_0000);
    assert_eq!(second_snan_result.status, 1);
    assert_eq!(
        SmirInterpreter::x86_simd_range(first_qnan, second_qnan, X86_SIMD_F32, 0x1F80, 8,).bits,
        first_qnan & 0x7FFF_FFFF
    );
    let negative_three = u64::from((-3.0f32).to_bits());
    assert_eq!(
        SmirInterpreter::x86_simd_range(first_qnan, negative_three, X86_SIMD_F32, 0x1F80, 4,).bits,
        negative_three
    );
    assert_eq!(
        SmirInterpreter::x86_simd_range(negative_three, second_qnan, X86_SIMD_F32, 0x1F80, 8,).bits,
        negative_three & 0x7FFF_FFFF
    );

    let denormal = 1u64;
    let one = u64::from(1.0f32.to_bits());
    for (a, b) in [(denormal, one), (one, denormal)] {
        let result = SmirInterpreter::x86_simd_range(a, b, X86_SIMD_F32, 0x1F80, 4);
        assert_eq!(result.bits, denormal);
        assert_eq!(result.status, 1 << 1);
    }
    let daz = SmirInterpreter::x86_simd_range(denormal, one, X86_SIMD_F32, 0x1FC0, 4);
    assert_eq!(daz.bits, positive_zero);
    assert_eq!(daz.status, 0);
    for (a, b) in [(denormal, second_qnan), (first_qnan, denormal)] {
        let result = SmirInterpreter::x86_simd_range(a, b, X86_SIMD_F32, 0x1F80, 4);
        assert_eq!(result.bits, denormal);
        assert_eq!(result.status, 0, "qNaN counterpart suppresses DE");
    }
}
