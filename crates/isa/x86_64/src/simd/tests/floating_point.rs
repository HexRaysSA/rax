use super::*;

// ADDPS - All variants

#[test]
fn test_addps_all_variants() {
    let src: Xmm = make_f32_xmm(5.0, 6.0, 7.0, 8.0);

    // Scalar reference
    let mut scalar_dst = make_f32_xmm(1.0, 2.0, 3.0, 4.0);
    addps_scalar(&mut scalar_dst, &src);
    let expected = read_f32_xmm(&scalar_dst);
    assert_eq!(expected, [6.0, 8.0, 10.0, 12.0]);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        // SSE native (XMM)
        if caps.sse2 {
            let mut sse_dst = make_f32_xmm(1.0, 2.0, 3.0, 4.0);
            unsafe { addps_native_sse(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE ADDPS mismatch");
            println!("  ADDPS SSE: PASS");
        }

        // AVX native (YMM - tests the 256-bit version)
        if caps.avx {
            let src_ymm: Ymm = [src, make_f32_xmm(9.0, 10.0, 11.0, 12.0)];
            let mut scalar_ymm: Ymm = [
                make_f32_xmm(1.0, 2.0, 3.0, 4.0),
                make_f32_xmm(1.0, 2.0, 3.0, 4.0),
            ];
            addps_scalar(&mut scalar_ymm[0], &src_ymm[0]);
            addps_scalar(&mut scalar_ymm[1], &src_ymm[1]);

            let mut avx_dst: Ymm = [
                make_f32_xmm(1.0, 2.0, 3.0, 4.0),
                make_f32_xmm(1.0, 2.0, 3.0, 4.0),
            ];
            unsafe { addps_native_avx(&mut avx_dst, &src_ymm) };
            assert!(ymm_eq(&avx_dst, &scalar_ymm), "AVX YMM ADDPS mismatch");
            println!("  ADDPS AVX YMM: PASS");
        }
    }

    // Dispatch function
    let mut dispatch_dst = make_f32_xmm(1.0, 2.0, 3.0, 4.0);
    addps_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "ADDPS dispatch mismatch"
    );
    println!("  ADDPS dispatch: PASS");
}

#[test]
fn test_addps_ymm_dispatch() {
    let src: Ymm = [
        make_f32_xmm(1.0, 2.0, 3.0, 4.0),
        make_f32_xmm(5.0, 6.0, 7.0, 8.0),
    ];

    // Scalar reference
    let mut scalar_dst: Ymm = [
        make_f32_xmm(10.0, 20.0, 30.0, 40.0),
        make_f32_xmm(50.0, 60.0, 70.0, 80.0),
    ];
    addps_scalar(&mut scalar_dst[0], &src[0]);
    addps_scalar(&mut scalar_dst[1], &src[1]);

    // Dispatch
    let mut dispatch_dst: Ymm = [
        make_f32_xmm(10.0, 20.0, 30.0, 40.0),
        make_f32_xmm(50.0, 60.0, 70.0, 80.0),
    ];
    addps_ymm(&mut dispatch_dst, &src);
    assert!(
        ymm_eq(&dispatch_dst, &scalar_dst),
        "ADDPS YMM dispatch mismatch"
    );
    println!("  ADDPS YMM dispatch: PASS");
}

// SUBPS - All variants

#[test]
fn test_subps_all_variants() {
    let src: Xmm = make_f32_xmm(1.0, 2.0, 3.0, 4.0);

    // Scalar reference
    let mut scalar_dst = make_f32_xmm(10.0, 20.0, 30.0, 40.0);
    subps_scalar(&mut scalar_dst, &src);
    let expected = read_f32_xmm(&scalar_dst);
    assert_eq!(expected, [9.0, 18.0, 27.0, 36.0]);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst = make_f32_xmm(10.0, 20.0, 30.0, 40.0);
            unsafe { subps_native_sse(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE SUBPS mismatch");
            println!("  SUBPS SSE: PASS");
        }

        if caps.avx {
            let src_ymm: Ymm = [src, make_f32_xmm(5.0, 6.0, 7.0, 8.0)];
            let mut scalar_ymm: Ymm = [
                make_f32_xmm(10.0, 20.0, 30.0, 40.0),
                make_f32_xmm(50.0, 60.0, 70.0, 80.0),
            ];
            subps_scalar(&mut scalar_ymm[0], &src_ymm[0]);
            subps_scalar(&mut scalar_ymm[1], &src_ymm[1]);

            let mut avx_dst: Ymm = [
                make_f32_xmm(10.0, 20.0, 30.0, 40.0),
                make_f32_xmm(50.0, 60.0, 70.0, 80.0),
            ];
            unsafe { subps_native_avx(&mut avx_dst, &src_ymm) };
            assert!(ymm_eq(&avx_dst, &scalar_ymm), "AVX YMM SUBPS mismatch");
            println!("  SUBPS AVX YMM: PASS");
        }
    }

    let mut dispatch_dst = make_f32_xmm(10.0, 20.0, 30.0, 40.0);
    subps_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "SUBPS dispatch mismatch"
    );
    println!("  SUBPS dispatch: PASS");
}

// MULPS - All variants

#[test]
fn test_mulps_all_variants() {
    let src: Xmm = make_f32_xmm(2.0, 3.0, 4.0, 5.0);

    // Scalar reference
    let mut scalar_dst = make_f32_xmm(1.0, 2.0, 3.0, 4.0);
    mulps_scalar(&mut scalar_dst, &src);
    let expected = read_f32_xmm(&scalar_dst);
    assert_eq!(expected, [2.0, 6.0, 12.0, 20.0]);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst = make_f32_xmm(1.0, 2.0, 3.0, 4.0);
            unsafe { mulps_native_sse(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE MULPS mismatch");
            println!("  MULPS SSE: PASS");
        }

        if caps.avx {
            let src_ymm: Ymm = [src, make_f32_xmm(2.0, 2.0, 2.0, 2.0)];
            let mut scalar_ymm: Ymm = [
                make_f32_xmm(1.0, 2.0, 3.0, 4.0),
                make_f32_xmm(5.0, 6.0, 7.0, 8.0),
            ];
            mulps_scalar(&mut scalar_ymm[0], &src_ymm[0]);
            mulps_scalar(&mut scalar_ymm[1], &src_ymm[1]);

            let mut avx_dst: Ymm = [
                make_f32_xmm(1.0, 2.0, 3.0, 4.0),
                make_f32_xmm(5.0, 6.0, 7.0, 8.0),
            ];
            unsafe { mulps_native_avx(&mut avx_dst, &src_ymm) };
            assert!(ymm_eq(&avx_dst, &scalar_ymm), "AVX YMM MULPS mismatch");
            println!("  MULPS AVX YMM: PASS");
        }
    }

    let mut dispatch_dst = make_f32_xmm(1.0, 2.0, 3.0, 4.0);
    mulps_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "MULPS dispatch mismatch"
    );
    println!("  MULPS dispatch: PASS");
}

// DIVPS - All variants

#[test]
fn test_divps_all_variants() {
    let src: Xmm = make_f32_xmm(2.0, 4.0, 5.0, 8.0);

    // Scalar reference
    let mut scalar_dst = make_f32_xmm(10.0, 20.0, 30.0, 40.0);
    divps_scalar(&mut scalar_dst, &src);
    let expected = read_f32_xmm(&scalar_dst);
    assert_eq!(expected, [5.0, 5.0, 6.0, 5.0]);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst = make_f32_xmm(10.0, 20.0, 30.0, 40.0);
            unsafe { divps_native_sse(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE DIVPS mismatch");
            println!("  DIVPS SSE: PASS");
        }

        if caps.avx {
            let src_ymm: Ymm = [src, make_f32_xmm(2.0, 5.0, 10.0, 4.0)];
            let mut scalar_ymm: Ymm = [
                make_f32_xmm(10.0, 20.0, 30.0, 40.0),
                make_f32_xmm(20.0, 25.0, 30.0, 40.0),
            ];
            divps_scalar(&mut scalar_ymm[0], &src_ymm[0]);
            divps_scalar(&mut scalar_ymm[1], &src_ymm[1]);

            let mut avx_dst: Ymm = [
                make_f32_xmm(10.0, 20.0, 30.0, 40.0),
                make_f32_xmm(20.0, 25.0, 30.0, 40.0),
            ];
            unsafe { divps_native_avx(&mut avx_dst, &src_ymm) };
            assert!(ymm_eq(&avx_dst, &scalar_ymm), "AVX YMM DIVPS mismatch");
            println!("  DIVPS AVX YMM: PASS");
        }
    }

    let mut dispatch_dst = make_f32_xmm(10.0, 20.0, 30.0, 40.0);
    divps_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "DIVPS dispatch mismatch"
    );
    println!("  DIVPS dispatch: PASS");
}

// ADDPD - All variants

#[test]
fn test_addpd_all_variants() {
    let src: Xmm = make_f64_xmm(5.0, 6.0);

    // Scalar reference
    let mut scalar_dst = make_f64_xmm(1.0, 2.0);
    addpd_scalar(&mut scalar_dst, &src);
    let expected = read_f64_xmm(&scalar_dst);
    assert_eq!(expected, [6.0, 8.0]);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst = make_f64_xmm(1.0, 2.0);
            unsafe { addpd_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 ADDPD mismatch");
            println!("  ADDPD SSE2: PASS");
        }
    }

    let mut dispatch_dst = make_f64_xmm(1.0, 2.0);
    addpd_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "ADDPD dispatch mismatch"
    );
    println!("  ADDPD dispatch: PASS");
}

// SUBPD - All variants

#[test]
fn test_subpd_all_variants() {
    let src: Xmm = make_f64_xmm(1.0, 2.0);

    // Scalar reference
    let mut scalar_dst = make_f64_xmm(10.0, 20.0);
    subpd_scalar(&mut scalar_dst, &src);
    let expected = read_f64_xmm(&scalar_dst);
    assert_eq!(expected, [9.0, 18.0]);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst = make_f64_xmm(10.0, 20.0);
            unsafe { subpd_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 SUBPD mismatch");
            println!("  SUBPD SSE2: PASS");
        }
    }

    let mut dispatch_dst = make_f64_xmm(10.0, 20.0);
    subpd_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "SUBPD dispatch mismatch"
    );
    println!("  SUBPD dispatch: PASS");
}

// MULPD - All variants

#[test]
fn test_mulpd_all_variants() {
    let src: Xmm = make_f64_xmm(2.0, 3.0);

    // Scalar reference
    let mut scalar_dst = make_f64_xmm(5.0, 10.0);
    mulpd_scalar(&mut scalar_dst, &src);
    let expected = read_f64_xmm(&scalar_dst);
    assert_eq!(expected, [10.0, 30.0]);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst = make_f64_xmm(5.0, 10.0);
            unsafe { mulpd_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 MULPD mismatch");
            println!("  MULPD SSE2: PASS");
        }
    }

    let mut dispatch_dst = make_f64_xmm(5.0, 10.0);
    mulpd_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "MULPD dispatch mismatch"
    );
    println!("  MULPD dispatch: PASS");
}

// DIVPD - All variants

#[test]
fn test_divpd_all_variants() {
    let src: Xmm = make_f64_xmm(2.0, 5.0);

    // Scalar reference
    let mut scalar_dst = make_f64_xmm(10.0, 25.0);
    divpd_scalar(&mut scalar_dst, &src);
    let expected = read_f64_xmm(&scalar_dst);
    assert_eq!(expected, [5.0, 5.0]);

    #[cfg(target_arch = "x86_64")]
    {
        let caps = SimdCapabilities::get();

        if caps.sse2 {
            let mut sse_dst = make_f64_xmm(10.0, 25.0);
            unsafe { divpd_native_sse2(&mut sse_dst, &src) };
            assert!(xmm_eq(&sse_dst, &scalar_dst), "SSE2 DIVPD mismatch");
            println!("  DIVPD SSE2: PASS");
        }
    }

    let mut dispatch_dst = make_f64_xmm(10.0, 25.0);
    divpd_xmm(&mut dispatch_dst, &src);
    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "DIVPD dispatch mismatch"
    );
    println!("  DIVPD dispatch: PASS");
}
