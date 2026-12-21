use super::*;

// PADDB - All variants

#[test]
fn test_paddb_all_variants() {
    let src: Xmm = [0x0101010101010101, 0x0202020202020202];

    // Scalar reference
    let mut scalar_dst: Xmm = [0x0102030405060708, 0x090A0B0C0D0E0F10];
    paddb_scalar(&mut scalar_dst, &src);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0x0102030405060708, 0x090A0B0C0D0E0F10];
            unsafe { paddb_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PADDB mismatch");
            println!("  PADDB SSE2: PASS");
        }

        if caps.avx2 {
            // Test YMM variant
            let src_ymm: Ymm = [
                [0x0101010101010101, 0x0101010101010101],
                [0x0202020202020202, 0x0202020202020202],
            ];
            let mut scalar_ymm: Ymm = [
                [0x0102030405060708, 0x090A0B0C0D0E0F10],
                [0x1112131415161718, 0x191A1B1C1D1E1F20],
            ];
            paddb_scalar(&mut scalar_ymm[0], &src_ymm[0]);
            paddb_scalar(&mut scalar_ymm[1], &src_ymm[1]);

            let mut avx2_ymm: Ymm = [
                [0x0102030405060708, 0x090A0B0C0D0E0F10],
                [0x1112131415161718, 0x191A1B1C1D1E1F20],
            ];
            unsafe { paddb_native_avx2(&mut avx2_ymm, &src_ymm) };
            assert!(ymm_eq(&avx2_ymm, &scalar_ymm), "AVX2 PADDB YMM mismatch");
            println!("  PADDB AVX2 YMM: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0102030405060708, 0x090A0B0C0D0E0F10];
    paddb_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PADDB dispatch mismatch"
    );
    println!("  PADDB dispatch: PASS");
}

// PADDW - All variants

#[test]
fn test_paddw_all_variants() {
    let src: Xmm = [0x0001000100010001, 0x0002000200020002];

    // Scalar reference
    let mut scalar_dst: Xmm = [0x0102030405060708, 0x090A0B0C0D0E0F10];
    paddw_scalar(&mut scalar_dst, &src);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0x0102030405060708, 0x090A0B0C0D0E0F10];
            unsafe { paddw_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PADDW mismatch");
            println!("  PADDW SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0102030405060708, 0x090A0B0C0D0E0F10];
    paddw_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PADDW dispatch mismatch"
    );
    println!("  PADDW dispatch: PASS");
}

// PADDD - All variants

#[test]
fn test_paddd_all_variants() {
    let src: Xmm = [0x0000000100000001, 0x0000000200000002];

    // Scalar reference
    let mut scalar_dst: Xmm = [0x0000001000000020, 0x0000003000000040];
    paddd_scalar(&mut scalar_dst, &src);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0x0000001000000020, 0x0000003000000040];
            unsafe { paddd_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PADDD mismatch");
            println!("  PADDD SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0000001000000020, 0x0000003000000040];
    paddd_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PADDD dispatch mismatch"
    );
    println!("  PADDD dispatch: PASS");
}

// PADDQ - All variants

#[test]
fn test_paddq_all_variants() {
    let src: Xmm = [1, 2];

    // Scalar reference
    let mut scalar_dst: Xmm = [100, 200];
    paddq_scalar(&mut scalar_dst, &src);
    assert_eq!(scalar_dst, [101, 202]);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [100, 200];
            unsafe { paddq_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PADDQ mismatch");
            println!("  PADDQ SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [100, 200];
    paddq_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PADDQ dispatch mismatch"
    );
    println!("  PADDQ dispatch: PASS");
}

// PSUBB - All variants

#[test]
fn test_psubb_all_variants() {
    let src: Xmm = [0x0101010101010101, 0x0101010101010101];

    // Scalar reference
    let mut scalar_dst: Xmm = [0x0203040506070809, 0x0A0B0C0D0E0F1011];
    psubb_scalar(&mut scalar_dst, &src);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0x0203040506070809, 0x0A0B0C0D0E0F1011];
            unsafe { psubb_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PSUBB mismatch");
            println!("  PSUBB SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0203040506070809, 0x0A0B0C0D0E0F1011];
    psubb_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PSUBB dispatch mismatch"
    );
    println!("  PSUBB dispatch: PASS");
}

// PAND - All variants

#[test]
fn test_pand_all_variants() {
    let src: Xmm = [0xF0F0F0F0F0F0F0F0, 0x0F0F0F0F0F0F0F0F];

    // Scalar reference
    let mut scalar_dst: Xmm = [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF];
    pand_scalar(&mut scalar_dst, &src);
    assert_eq!(scalar_dst, [0xF0F0F0F0F0F0F0F0, 0x0F0F0F0F0F0F0F0F]);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF];
            unsafe { pand_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PAND mismatch");
            println!("  PAND SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF];
    pand_xmm(&mut dispatch_dst, &src);
    assert!(xmm_eq(&dispatch_dst, &scalar_dst), "PAND dispatch mismatch");
    println!("  PAND dispatch: PASS");
}

// POR - All variants

#[test]
fn test_por_all_variants() {
    let src: Xmm = [0xF0F0F0F0F0F0F0F0, 0x0F0F0F0F0F0F0F0F];

    // Scalar reference
    let mut scalar_dst: Xmm = [0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0];
    por_scalar(&mut scalar_dst, &src);
    assert_eq!(scalar_dst, [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF]);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0];
            unsafe { por_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 POR mismatch");
            println!("  POR SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0];
    por_xmm(&mut dispatch_dst, &src);
    assert!(xmm_eq(&dispatch_dst, &scalar_dst), "POR dispatch mismatch");
    println!("  POR dispatch: PASS");
}

// PXOR - All variants

#[test]
fn test_pxor_all_variants() {
    let src: Xmm = [0xFFFFFFFFFFFFFFFF, 0x5555555555555555];

    // Scalar reference
    let mut scalar_dst: Xmm = [0xFFFFFFFFFFFFFFFF, 0xAAAAAAAAAAAAAAAA];
    pxor_scalar(&mut scalar_dst, &src);
    assert_eq!(scalar_dst, [0, 0xFFFFFFFFFFFFFFFF]);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0xFFFFFFFFFFFFFFFF, 0xAAAAAAAAAAAAAAAA];
            unsafe { pxor_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PXOR mismatch");
            println!("  PXOR SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0xFFFFFFFFFFFFFFFF, 0xAAAAAAAAAAAAAAAA];
    pxor_xmm(&mut dispatch_dst, &src);
    assert!(xmm_eq(&dispatch_dst, &scalar_dst), "PXOR dispatch mismatch");
    println!("  PXOR dispatch: PASS");
}

// PANDN - All variants

#[test]
fn test_pandn_all_variants() {
    let src: Xmm = [0xFFFFFFFFFFFFFFFF, 0xAAAAAAAAAAAAAAAA];

    // Scalar reference: result = ~dst & src
    let mut scalar_dst: Xmm = [0xF0F0F0F0F0F0F0F0, 0x0F0F0F0F0F0F0F0F];
    pandn_scalar(&mut scalar_dst, &src);
    // ~0xF0F0F0F0F0F0F0F0 = 0x0F0F0F0F0F0F0F0F
    // 0x0F0F0F0F0F0F0F0F & 0xFFFFFFFFFFFFFFFF = 0x0F0F0F0F0F0F0F0F
    assert_eq!(scalar_dst[0], 0x0F0F0F0F0F0F0F0F);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0xF0F0F0F0F0F0F0F0, 0x0F0F0F0F0F0F0F0F];
            unsafe { pandn_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PANDN mismatch");
            println!("  PANDN SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0xF0F0F0F0F0F0F0F0, 0x0F0F0F0F0F0F0F0F];
    pandn_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PANDN dispatch mismatch"
    );
    println!("  PANDN dispatch: PASS");
}

// PCMPEQB - All variants

#[test]
fn test_pcmpeqb_all_variants() {
    let src: Xmm = [0x0102030401020305, 0x0506070805060708];

    // Scalar reference
    let mut scalar_dst: Xmm = [0x0102030401020304, 0x0506070805060708];
    pcmpeqb_scalar(&mut scalar_dst, &src);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0x0102030401020304, 0x0506070805060708];
            unsafe { pcmpeqb_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PCMPEQB mismatch");
            println!("  PCMPEQB SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0102030401020304, 0x0506070805060708];
    pcmpeqb_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PCMPEQB dispatch mismatch"
    );
    println!("  PCMPEQB dispatch: PASS");
}

// PCMPEQD - All variants

#[test]
fn test_pcmpeqd_all_variants() {
    let src: Xmm = [0x0000000100000002, 0x0000000300000004];

    // Scalar reference
    let mut scalar_dst: Xmm = [0x0000000100000003, 0x0000000300000004];
    pcmpeqd_scalar(&mut scalar_dst, &src);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0x0000000100000003, 0x0000000300000004];
            unsafe { pcmpeqd_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PCMPEQD mismatch");
            println!("  PCMPEQD SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0000000100000003, 0x0000000300000004];
    pcmpeqd_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PCMPEQD dispatch mismatch"
    );
    println!("  PCMPEQD dispatch: PASS");
}

// PSHUFB - All variants (SSSE3)

#[test]
fn test_pshufb_all_variants() {
    // Mask: 0x80 means zero, otherwise index into dst
    let mask: Xmm = [0x0001020380808080, 0x0F0E0D0C0B0A0908];

    // Scalar reference
    let mut scalar_dst: Xmm = [0x0706050403020100, 0x0F0E0D0C0B0A0908];
    pshufb_scalar(&mut scalar_dst, &mask);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.ssse3 {
            let mut ssse3_dst: Xmm = [0x0706050403020100, 0x0F0E0D0C0B0A0908];
            unsafe { pshufb_native_ssse3(&mut ssse3_dst, &mask) };
            assert!(xmm_eq(&ssse3_dst, &scalar_dst), "SSSE3 PSHUFB mismatch");
            println!("  PSHUFB SSSE3: PASS");
        }

        if caps.avx2 {
            // YMM variant
            let mask_ymm: Ymm = [
                [0x0001020380808080, 0x0F0E0D0C0B0A0908],
                [0x0302010003020100, 0x0706050407060504],
            ];
            let mut scalar_ymm: Ymm = [
                [0x0706050403020100, 0x0F0E0D0C0B0A0908],
                [0x1716151413121110, 0x1F1E1D1C1B1A1918],
            ];
            pshufb_scalar(&mut scalar_ymm[0], &mask_ymm[0]);
            pshufb_scalar(&mut scalar_ymm[1], &mask_ymm[1]);

            let mut avx2_ymm: Ymm = [
                [0x0706050403020100, 0x0F0E0D0C0B0A0908],
                [0x1716151413121110, 0x1F1E1D1C1B1A1918],
            ];
            unsafe { pshufb_native_avx2(&mut avx2_ymm, &mask_ymm) };
            assert!(ymm_eq(&avx2_ymm, &scalar_ymm), "AVX2 PSHUFB YMM mismatch");
            println!("  PSHUFB AVX2 YMM: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0706050403020100, 0x0F0E0D0C0B0A0908];
    pshufb_xmm(&mut dispatch_dst, &mask);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PSHUFB dispatch mismatch"
    );
    println!("  PSHUFB dispatch: PASS");
}

// PMULLW - All variants

#[test]
fn test_pmullw_all_variants() {
    let src: Xmm = [0x0002000200020002, 0x0003000300030003];

    // Scalar reference
    let mut scalar_dst: Xmm = [0x0004000300020001, 0x0008000700060005];
    pmullw_scalar(&mut scalar_dst, &src);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0x0004000300020001, 0x0008000700060005];
            unsafe { pmullw_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PMULLW mismatch");
            println!("  PMULLW SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0004000300020001, 0x0008000700060005];
    pmullw_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PMULLW dispatch mismatch"
    );
    println!("  PMULLW dispatch: PASS");
}

// PMULLD - All variants (SSE4.1)

#[test]
fn test_pmulld_all_variants() {
    let src: Xmm = [0x0000000200000003, 0x0000000400000005];

    // Scalar reference
    let mut scalar_dst: Xmm = [0x0000000500000004, 0x0000000300000002];
    pmulld_scalar(&mut scalar_dst, &src);
    // 5*2=10, 4*3=12, 3*4=12, 2*5=10

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse4_1 {
            let mut sse41_dst: Xmm = [0x0000000500000004, 0x0000000300000002];
            unsafe { pmulld_native_sse41(&mut sse41_dst, &src) };
            assert!(xmm_eq(&sse41_dst, &scalar_dst), "SSE4.1 PMULLD mismatch");
            println!("  PMULLD SSE4.1: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0000000500000004, 0x0000000300000002];
    pmulld_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PMULLD dispatch mismatch"
    );
    println!("  PMULLD dispatch: PASS");
}

// PMADDWD - All variants

#[test]
fn test_pmaddwd_all_variants() {
    // src: [1, 2, 3, 4, 5, 6, 7, 8]
    let src: Xmm = [0x0002000100040003, 0x0006000500080007];
    // dst: [1, 1, 1, 1, 1, 1, 1, 1]
    let base: Xmm = [0x0001000100010001, 0x0001000100010001];

    // Scalar reference
    let mut scalar_dst = base;
    pmaddwd_scalar(&mut scalar_dst, &src);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst = base;
            unsafe { pmaddwd_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PMADDWD mismatch");
            println!("  PMADDWD SSE2: PASS");
        }
    }

    let mut dispatch_dst = base;
    pmaddwd_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PMADDWD dispatch mismatch"
    );
    println!("  PMADDWD dispatch: PASS");
}

// PMINUB - All variants

#[test]
fn test_pminub_all_variants() {
    let src: Xmm = [0x0506070801020304, 0x0D0E0F10090A0B0C];

    // Scalar reference
    let mut scalar_dst: Xmm = [0x0102030405060708, 0x090A0B0C0D0E0F10];
    pminub_scalar(&mut scalar_dst, &src);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0x0102030405060708, 0x090A0B0C0D0E0F10];
            unsafe { pminub_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PMINUB mismatch");
            println!("  PMINUB SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0102030405060708, 0x090A0B0C0D0E0F10];
    pminub_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PMINUB dispatch mismatch"
    );
    println!("  PMINUB dispatch: PASS");
}

// PMAXUB - All variants

#[test]
fn test_pmaxub_all_variants() {
    let src: Xmm = [0x0506070801020304, 0x0D0E0F10090A0B0C];

    // Scalar reference
    let mut scalar_dst: Xmm = [0x0102030405060708, 0x090A0B0C0D0E0F10];
    pmaxub_scalar(&mut scalar_dst, &src);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst: Xmm = [0x0102030405060708, 0x090A0B0C0D0E0F10];
            unsafe { pmaxub_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 PMAXUB mismatch");
            println!("  PMAXUB SSE2: PASS");
        }
    }

    let mut dispatch_dst: Xmm = [0x0102030405060708, 0x090A0B0C0D0E0F10];
    pmaxub_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "PMAXUB dispatch mismatch"
    );
    println!("  PMAXUB dispatch: PASS");
}
