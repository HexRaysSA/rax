//! End-to-end differential tests for Track A SSE2 XMM16 and AVX/AVX2 YMM16
//! direct & memory vector bridges on non-AVX-512 x86-64 hosts.

use super::*;

fn seed_full_vector_state(vcpu: &mut X86_64Vcpu) {
    let mut regs = vcpu.get_regs().unwrap();
    for i in 0..16 {
        regs.xmm[i] = [
            0x1100_0000_0000_0001u64.wrapping_add(i as u64 * 0x0101_0101),
            0x2200_0000_0000_0002u64.wrapping_add(i as u64 * 0x0202_0202),
        ];
        regs.ymm_high[i] = [
            0xAA00_0000_0000_0000u64 | (i as u64),
            0xBB00_0000_0000_0000u64 | (i as u64),
        ];
        regs.zmm_high[i] = [
            0xCC00_0000_0000_0000u64 | (i as u64),
            0xDD00_0000_0000_0000u64 | (i as u64),
            0xEE00_0000_0000_0000u64 | (i as u64),
            0xFF00_0000_0000_0000u64 | (i as u64),
        ];
        regs.zmm_ext[i] = [
            0x9000_0000_0000_0000u64 | (i as u64),
            0x9100_0000_0000_0000u64 | (i as u64),
            0x9200_0000_0000_0000u64 | (i as u64),
            0x9300_0000_0000_0000u64 | (i as u64),
            0x9400_0000_0000_0000u64 | (i as u64),
            0x9500_0000_0000_0000u64 | (i as u64),
            0x9600_0000_0000_0000u64 | (i as u64),
            0x9700_0000_0000_0000u64 | (i as u64),
        ];
    }
    regs.k = [
        0x1111, 0x2222, 0x3333, 0x4444, 0x5555, 0x6666, 0x7777, 0x8888,
    ];
    vcpu.set_regs(&regs).unwrap();
}

#[test]
fn jit_sse_xmm16_direct_and_memory_vector_region_matches_interpreter_and_preserves_upper() {
    // movdqu xmm0, [rdi]
    // paddd  xmm0, xmm1
    // pcmpeqb xmm0, xmm2
    // pmovmskb eax, xmm0
    // movdqu [rsi], xmm0
    // hlt
    let code = [
        0xF3, 0x0F, 0x6F, 0x07, // movdqu xmm0, [rdi]
        0x66, 0x0F, 0xFE, 0xC1, // paddd xmm0, xmm1
        0x66, 0x0F, 0x74, 0xC2, // pcmpeqb xmm0, xmm2
        0x66, 0x0F, 0xD7, 0xC0, // pmovmskb eax, xmm0
        0xF3, 0x0F, 0x7F, 0x06, // movdqu [rsi], xmm0
        0xF4, // hlt
    ];
    let src_addr = 0x20_0000u64;
    let dst_addr = 0x20_1000u64;
    let src_bytes: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

    let (mut jit, jit_mem) = make_vcpu_mem(&code);
    let (mut interp, interp_mem) = make_vcpu_mem(&code);
    jit_mem
        .write_slice(&src_bytes, GuestAddress(src_addr))
        .unwrap();
    interp_mem
        .write_slice(&src_bytes, GuestAddress(src_addr))
        .unwrap();

    for vcpu in [&mut jit, &mut interp] {
        seed_full_vector_state(vcpu);
        let mut r = vcpu.get_regs().unwrap();
        r.rdi = src_addr;
        r.rsi = dst_addr;
        vcpu.set_regs(&r).unwrap();
    }

    assert!(
        jit.jit_try_block()
            .expect("SSE2 direct+memory vector region must compile and execute natively")
    );
    while interp.get_regs().unwrap().rip != LOAD_ADDR + (code.len() as u64 - 1) {
        assert!(interp.step().unwrap().is_none());
    }

    let jr = jit.get_regs().unwrap();
    let ir = interp.get_regs().unwrap();
    assert_eq!(jr.rip, ir.rip);
    assert_eq!(jr.rax, ir.rax);
    assert_eq!(jr.xmm, ir.xmm);
    assert_eq!(
        jr.ymm_high, ir.ymm_high,
        "legacy SSE must preserve YMM high"
    );
    assert_eq!(
        jr.zmm_high, ir.zmm_high,
        "legacy SSE must preserve ZMM high"
    );
    assert_eq!(jr.zmm_ext, ir.zmm_ext);
    assert_eq!(jr.k, ir.k);

    let mut jit_out = [0u8; 16];
    let mut interp_out = [0u8; 16];
    jit_mem
        .read_slice(&mut jit_out, GuestAddress(dst_addr))
        .unwrap();
    interp_mem
        .read_slice(&mut interp_out, GuestAddress(dst_addr))
        .unwrap();
    assert_eq!(jit_out, interp_out);
}

#[test]
fn jit_avx_ymm16_direct_vex_and_mixed_sse_matches_interpreter_without_avx512() {
    if !std::is_x86_feature_detected!("avx") || !std::is_x86_feature_detected!("avx2") {
        return;
    }
    // vmovdqu ymm0, [rdi]
    // vpaddd  ymm0, ymm0, ymm1
    // vpxor   xmm2, xmm2, xmm3      (VEX.128 -> clears ymm_high[2] & zmm_high[2])
    // vpslld  ymm4, ymm4, 3         (VEX.256 -> clears zmm_high[4])
    // paddd   xmm1, xmm5            (legacy SSE -> preserves ymm_high[1] & zmm_high[1])
    // vmovdqu [rsi], ymm0
    // hlt
    let code = [
        0xC5, 0xFE, 0x6F, 0x07, // vmovdqu ymm0, [rdi]
        0xC5, 0xFD, 0xFE, 0xC1, // vpaddd ymm0, ymm0, ymm1
        0xC5, 0xE9, 0xEF, 0xD3, // vpxor xmm2, xmm2, xmm3
        0xC5, 0xDD, 0x72, 0xF4, 0x03, // vpslld ymm4, ymm4, 3
        0x66, 0x0F, 0xFE, 0xCD, // paddd xmm1, xmm5
        0xC5, 0xFE, 0x7F, 0x06, // vmovdqu [rsi], ymm0
        0xF4, // hlt
    ];
    let src_addr = 0x20_2000u64;
    let dst_addr = 0x20_3000u64;
    let src_bytes: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));

    let (mut jit, jit_mem) = make_vcpu_mem(&code);
    let (mut interp, interp_mem) = make_vcpu_mem(&code);
    jit_mem
        .write_slice(&src_bytes, GuestAddress(src_addr))
        .unwrap();
    interp_mem
        .write_slice(&src_bytes, GuestAddress(src_addr))
        .unwrap();

    for vcpu in [&mut jit, &mut interp] {
        seed_full_vector_state(vcpu);
        let mut r = vcpu.get_regs().unwrap();
        r.rdi = src_addr;
        r.rsi = dst_addr;
        vcpu.set_regs(&r).unwrap();
    }

    assert!(jit.jit_try_block().expect(
        "AVX2 direct+memory+mixed SSE vector region must execute natively without AVX-512"
    ));
    while interp.get_regs().unwrap().rip != LOAD_ADDR + (code.len() as u64 - 1) {
        assert!(interp.step().unwrap().is_none());
    }

    let jr = jit.get_regs().unwrap();
    let ir = interp.get_regs().unwrap();
    assert_eq!(jr.rip, ir.rip);
    assert_eq!(jr.xmm, ir.xmm);
    assert_eq!(jr.ymm_high, ir.ymm_high);
    assert_eq!(jr.zmm_high, ir.zmm_high);
    assert_eq!(jr.zmm_ext, ir.zmm_ext);
    assert_eq!(jr.k, ir.k);

    // Explicit sanity checks on architectural upper-lane clearing/preservation.
    assert_eq!(
        jr.zmm_high[0], [0; 4],
        "VEX.256 ymm0 must clear zmm_high[0]"
    );
    assert_eq!(
        jr.ymm_high[2], [0; 2],
        "VEX.128 xmm2 must clear ymm_high[2]"
    );
    assert_eq!(
        jr.zmm_high[2], [0; 4],
        "VEX.128 xmm2 must clear zmm_high[2]"
    );
    assert_eq!(
        jr.zmm_high[4], [0; 4],
        "VEX.256 ymm4 must clear zmm_high[4]"
    );
    assert_ne!(
        jr.ymm_high[1], [0; 2],
        "legacy SSE xmm1 must preserve ymm_high[1]"
    );
    assert_ne!(
        jr.zmm_high[1], [0; 4],
        "legacy SSE xmm1 must preserve zmm_high[1]"
    );

    let mut jit_out = [0u8; 32];
    let mut interp_out = [0u8; 32];
    jit_mem
        .read_slice(&mut jit_out, GuestAddress(dst_addr))
        .unwrap();
    interp_mem
        .read_slice(&mut interp_out, GuestAddress(dst_addr))
        .unwrap();
    assert_eq!(jit_out, interp_out);
}
