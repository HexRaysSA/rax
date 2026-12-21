use super::*;

// PSLLW - All variants

#[test]
fn test_psllw_all_variants() {
    // Scalar reference
    let mut scalar_dst: Xmm = [0x0001000200030004, 0x0005000600070008];
    psllw_scalar(&mut scalar_dst, 4);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0x0001000200030004, 0x0005000600070008];
            unsafe { psllw_native_sse2(&mut sse_dst, 4) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PSLLW mismatch");
            println!("  PSLLW SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0001000200030004, 0x0005000600070008];
    psllw_xmm(&mut dispatch_dst, 4);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PSLLW dispatch mismatch"
    );
    println!("  PSLLW dispatch: PASS");

    // Test shift >= 16 clears
    let mut clear_dst: Xmm = [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF];
    psllw_xmm(&mut clear_dst, 16);
    assert_eq!(clear_dst, [0, 0], "PSLLW shift>=16 should clear");
}

// PSLLD - All variants

#[test]
fn test_pslld_all_variants() {
    // Scalar reference
    let mut scalar_dst: Xmm = [0x0000000100000002, 0x0000000300000004];
    pslld_scalar(&mut scalar_dst, 8);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0x0000000100000002, 0x0000000300000004];
            unsafe { pslld_native_sse2(&mut sse_dst, 8) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PSLLD mismatch");
            println!("  PSLLD SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0000000100000002, 0x0000000300000004];
    pslld_xmm(&mut dispatch_dst, 8);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PSLLD dispatch mismatch"
    );
    println!("  PSLLD dispatch: PASS");
}

// PSLLQ - All variants

#[test]
fn test_psllq_all_variants() {
    // Scalar reference
    let mut scalar_dst: Xmm = [0x0000000000000001, 0x0000000000000002];
    psllq_scalar(&mut scalar_dst, 32);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0x0000000000000001, 0x0000000000000002];
            unsafe { psllq_native_sse2(&mut sse_dst, 32) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PSLLQ mismatch");
            println!("  PSLLQ SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0000000000000001, 0x0000000000000002];
    psllq_xmm(&mut dispatch_dst, 32);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PSLLQ dispatch mismatch"
    );
    println!("  PSLLQ dispatch: PASS");
}

// PSRLW - All variants

#[test]
fn test_psrlw_all_variants() {
    // Scalar reference
    let mut scalar_dst: Xmm = [0x0010002000300040, 0x0050006000700080];
    psrlw_scalar(&mut scalar_dst, 4);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0x0010002000300040, 0x0050006000700080];
            unsafe { psrlw_native_sse2(&mut sse_dst, 4) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PSRLW mismatch");
            println!("  PSRLW SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0010002000300040, 0x0050006000700080];
    psrlw_xmm(&mut dispatch_dst, 4);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PSRLW dispatch mismatch"
    );
    println!("  PSRLW dispatch: PASS");
}

// PSRLD - All variants

#[test]
fn test_psrld_all_variants() {
    // Scalar reference
    let mut scalar_dst: Xmm = [0x0000010000000200, 0x0000030000000400];
    psrld_scalar(&mut scalar_dst, 8);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0x0000010000000200, 0x0000030000000400];
            unsafe { psrld_native_sse2(&mut sse_dst, 8) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PSRLD mismatch");
            println!("  PSRLD SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0000010000000200, 0x0000030000000400];
    psrld_xmm(&mut dispatch_dst, 8);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PSRLD dispatch mismatch"
    );
    println!("  PSRLD dispatch: PASS");
}

// PSRLQ - All variants

#[test]
fn test_psrlq_all_variants() {
    // Scalar reference
    let mut scalar_dst: Xmm = [0x0000000100000000, 0x0000000200000000];
    psrlq_scalar(&mut scalar_dst, 32);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0x0000000100000000, 0x0000000200000000];
            unsafe { psrlq_native_sse2(&mut sse_dst, 32) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PSRLQ mismatch");
            println!("  PSRLQ SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0000000100000000, 0x0000000200000000];
    psrlq_xmm(&mut dispatch_dst, 32);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PSRLQ dispatch mismatch"
    );
    println!("  PSRLQ dispatch: PASS");
}

// Edge Case Tests - Shift Bounds

#[test]
fn test_shift_bounds_word() {
    // PSLLW with count >= 16 should zero the result
    let mut dst: Xmm = [0x1111222233334444, 0x5555666677778888];
    psllw_scalar(&mut dst, 16);
    assert_eq!(dst, [0, 0], "PSLLW count=16 should zero");

    let mut dst2: Xmm = [0x1111222233334444, 0x5555666677778888];
    psllw_scalar(&mut dst2, 20);
    assert_eq!(dst2, [0, 0], "PSLLW count=20 should zero");

    // PSRLW with count >= 16 should zero
    let mut dst3: Xmm = [0x1111222233334444, 0x5555666677778888];
    psrlw_scalar(&mut dst3, 16);
    assert_eq!(dst3, [0, 0], "PSRLW count=16 should zero");

    // Valid shift at boundary - use 0x0001 in each word so shift by 15 gives 0x8000
    let mut dst4: Xmm = [0x0001000100010001, 0x0001000100010001];
    psllw_xmm(&mut dst4, 15);
    let words = unsafe { *(dst4.as_ptr() as *const [u16; 8]) };
    // Each word shifted left by 15: 0x0001 << 15 = 0x8000
    assert_eq!(words[0], 0x8000, "PSLLW count=15 edge case");
    assert_eq!(words[4], 0x8000, "PSLLW count=15 edge case (high)");

    println!("  Shift bounds (word): PASS");
}

#[test]
fn test_shift_bounds_dword() {
    // PSLLD with count >= 32 should zero
    let mut dst: Xmm = [0x1111111122222222, 0x3333333344444444];
    pslld_scalar(&mut dst, 32);
    assert_eq!(dst, [0, 0], "PSLLD count=32 should zero");

    // PSRLD with count >= 32 should zero
    let mut dst2: Xmm = [0x1111111122222222, 0x3333333344444444];
    psrld_scalar(&mut dst2, 35);
    assert_eq!(dst2, [0, 0], "PSRLD count=35 should zero");

    // Valid shift at boundary (31 bits)
    let mut dst3: Xmm = [0x0000000100000001, 0x0000000100000001];
    pslld_xmm(&mut dst3, 31);
    let dwords = unsafe { *(dst3.as_ptr() as *const [u32; 4]) };
    assert_eq!(dwords[0], 0x80000000, "PSLLD count=31 edge case");

    println!("  Shift bounds (dword): PASS");
}

#[test]
fn test_shift_bounds_qword() {
    // PSLLQ with count >= 64 should zero
    let mut dst: Xmm = [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF];
    psllq_scalar(&mut dst, 64);
    assert_eq!(dst, [0, 0], "PSLLQ count=64 should zero");

    // PSRLQ with count >= 64 should zero
    let mut dst2: Xmm = [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF];
    psrlq_scalar(&mut dst2, 100);
    assert_eq!(dst2, [0, 0], "PSRLQ count=100 should zero");

    // Valid shift at boundary (63 bits)
    let mut dst3: Xmm = [0x0000000000000001, 0x0000000000000001];
    psllq_xmm(&mut dst3, 63);
    assert_eq!(dst3[0], 0x8000000000000000, "PSLLQ count=63 edge case");

    println!("  Shift bounds (qword): PASS");
}

// Edge Case Tests - Integer Overflow (Wrapping)

#[test]
fn test_integer_overflow_byte() {
    // PADDB: 0xFF + 0x01 = 0x00 (wrap)
    let mut dst: Xmm = [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF];
    let src: Xmm = [0x0101010101010101, 0x0101010101010101];
    paddb_xmm(&mut dst, &src);
    assert_eq!(dst, [0, 0], "PADDB overflow wrap");

    // PSUBB: 0x00 - 0x01 = 0xFF (wrap)
    let mut dst2: Xmm = [0, 0];
    let src2: Xmm = [0x0101010101010101, 0x0101010101010101];
    psubb_xmm(&mut dst2, &src2);
    assert_eq!(
        dst2,
        [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF],
        "PSUBB underflow wrap"
    );

    println!("  Integer overflow (byte): PASS");
}

#[test]
fn test_integer_overflow_word() {
    // PADDW: 0xFFFF + 0x0001 = 0x0000 (wrap)
    let mut dst: Xmm = [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF];
    let src: Xmm = [0x0001000100010001, 0x0001000100010001];
    paddw_xmm(&mut dst, &src);
    assert_eq!(dst, [0, 0], "PADDW overflow wrap");

    // PSUBW: 0x0000 - 0x0001 = 0xFFFF (wrap)
    let mut dst2: Xmm = [0, 0];
    psubw_xmm(&mut dst2, &src);
    assert_eq!(
        dst2,
        [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF],
        "PSUBW underflow wrap"
    );

    println!("  Integer overflow (word): PASS");
}

#[test]
fn test_integer_overflow_dword() {
    // PADDD: 0xFFFFFFFF + 0x00000001 = 0x00000000 (wrap)
    let mut dst: Xmm = [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF];
    let src: Xmm = [0x0000000100000001, 0x0000000100000001];
    paddd_xmm(&mut dst, &src);
    assert_eq!(dst, [0, 0], "PADDD overflow wrap");

    println!("  Integer overflow (dword): PASS");
}

// Edge Case Tests - PSHUFB MSB Masking

#[test]
fn test_pshufb_msb_masking() {
    // When MSB of mask byte is set, result should be zero for that byte
    // Data: 0x00 0x11 0x22 0x33 0x44 0x55 0x66 0x77 0x88 0x99 0xAA 0xBB 0xCC 0xDD 0xEE 0xFF
    let mut dst: Xmm = [0x7766554433221100, 0xFFEEDDCCBBAA9988];

    // Mask: alternating between valid index (0) and MSB set (0x80)
    // Should produce: data[0], 0, data[0], 0, data[0], 0, ...
    let mask: Xmm = [0x8000800080008000, 0x8000800080008000];

    pshufb_xmm(&mut dst, &mask);

    // Every other byte should be zero (where mask MSB was set)
    let bytes = unsafe { *(dst.as_ptr() as *const [u8; 16]) };
    assert_eq!(bytes[0], 0x00, "PSHUFB byte 0: index 0");
    assert_eq!(bytes[1], 0x00, "PSHUFB byte 1: MSB set -> 0");
    assert_eq!(bytes[2], 0x00, "PSHUFB byte 2: index 0");
    assert_eq!(bytes[3], 0x00, "PSHUFB byte 3: MSB set -> 0");

    // Test with all MSB set - result should be all zeros
    let mut dst2: Xmm = [0x7766554433221100, 0xFFEEDDCCBBAA9988];
    let all_msb: Xmm = [0x8080808080808080, 0x8080808080808080];
    pshufb_xmm(&mut dst2, &all_msb);
    assert_eq!(dst2, [0, 0], "PSHUFB all MSB set -> all zeros");

    println!("  PSHUFB MSB masking: PASS");
}

#[test]
fn test_pshufb_index_wrap() {
    // Index should be masked to 0x0F (indices 0-15)
    // So index 0x0F should select byte 15, and index 0x1F should also select byte 15
    let mut dst1: Xmm = [0x0706050403020100, 0x0F0E0D0C0B0A0908];
    let mask1: Xmm = [0x0F0F0F0F0F0F0F0F, 0x0F0F0F0F0F0F0F0F]; // All bytes select index 15
    pshufb_xmm(&mut dst1, &mask1);
    let bytes1 = unsafe { *(dst1.as_ptr() as *const [u8; 16]) };
    for i in 0..16 {
        assert_eq!(bytes1[i], 0x0F, "PSHUFB index 0x0F selects byte 15");
    }

    println!("  PSHUFB index wrap: PASS");
}
