use super::*;

// NEON vs Scalar Correctness Tests

#[test]
fn test_neon_vs_scalar_addps() {
    let src: Xmm = make_f32_xmm(1.5, 2.5, 3.5, 4.5);

    let mut scalar_dst = make_f32_xmm(10.0, 20.0, 30.0, 40.0);
    addps_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst = make_f32_xmm(10.0, 20.0, 30.0, 40.0);
    addps_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar ADDPS mismatch"
    );
    println!("  NEON vs scalar ADDPS: PASS");
}

#[test]
fn test_neon_vs_scalar_paddb() {
    let src: Xmm = [0x0102030405060708, 0x090A0B0C0D0E0F10];

    let mut scalar_dst: Xmm = [0xF0F0F0F0F0F0F0F0, 0xF0F0F0F0F0F0F0F0];
    paddb_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0xF0F0F0F0F0F0F0F0, 0xF0F0F0F0F0F0F0F0];
    paddb_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PADDB mismatch"
    );
    println!("  NEON vs scalar PADDB: PASS");
}

#[test]
fn test_neon_vs_scalar_pand() {
    let src: Xmm = [0xF0F0F0F0F0F0F0F0, 0x0F0F0F0F0F0F0F0F];

    let mut scalar_dst: Xmm = [0xFFFF0000FFFF0000, 0x0000FFFF0000FFFF];
    pand_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0xFFFF0000FFFF0000, 0x0000FFFF0000FFFF];
    pand_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PAND mismatch"
    );
    println!("  NEON vs scalar PAND: PASS");
}

#[test]
fn test_neon_vs_scalar_pcmpeqb() {
    let src: Xmm = [0x0102030405060708, 0x090A0B0C0D0E0F10];

    // Some bytes match, some don't
    let mut scalar_dst: Xmm = [0x0102000005060008, 0x0900000C0D000F00];
    pcmpeqb_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0x0102000005060008, 0x0900000C0D000F00];
    pcmpeqb_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PCMPEQB mismatch"
    );
    println!("  NEON vs scalar PCMPEQB: PASS");
}

#[test]
fn test_neon_vs_scalar_psllw() {
    let mut scalar_dst: Xmm = [0x0001000200030004, 0x0005000600070008];
    psllw_scalar(&mut scalar_dst, 4);

    let mut dispatch_dst: Xmm = [0x0001000200030004, 0x0005000600070008];
    psllw_xmm(&mut dispatch_dst, 4);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PSLLW mismatch"
    );
    println!("  NEON vs scalar PSLLW: PASS");
}

#[test]
fn test_neon_vs_scalar_psrlw() {
    let mut scalar_dst: Xmm = [0x0010002000300040, 0x0050006000700080];
    psrlw_scalar(&mut scalar_dst, 4);

    let mut dispatch_dst: Xmm = [0x0010002000300040, 0x0050006000700080];
    psrlw_xmm(&mut dispatch_dst, 4);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PSRLW mismatch"
    );
    println!("  NEON vs scalar PSRLW: PASS");
}

#[test]
fn test_neon_vs_scalar_pminub() {
    let src: Xmm = [0x8080808080808080, 0x4040404040404040];

    let mut scalar_dst: Xmm = [0x4040404040404040, 0x8080808080808080];
    pminub_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0x4040404040404040, 0x8080808080808080];
    pminub_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PMINUB mismatch"
    );
    println!("  NEON vs scalar PMINUB: PASS");
}

#[test]
fn test_neon_vs_scalar_pmaddwd() {
    // PMADDWD: multiply pairs of words and add adjacent products
    // [a0, a1, a2, a3, a4, a5, a6, a7] * [b0, b1, b2, b3, b4, b5, b6, b7]
    // = [a0*b0 + a1*b1, a2*b2 + a3*b3, a4*b4 + a5*b5, a6*b6 + a7*b7]
    let src: Xmm = [0x0002000100020001, 0x0002000100020001]; // [1,2,1,2, 1,2,1,2]

    let mut scalar_dst: Xmm = [0x0003000300030003, 0x0003000300030003]; // [3,3,3,3, 3,3,3,3]
    pmaddwd_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0x0003000300030003, 0x0003000300030003];
    pmaddwd_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PMADDWD mismatch"
    );
    println!("  NEON vs scalar PMADDWD: PASS");
}

#[test]
fn test_neon_vs_scalar_addpd() {
    let src: Xmm = make_f64_xmm(1.5, 2.5);

    let mut scalar_dst = make_f64_xmm(10.0, 20.0);
    addpd_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst = make_f64_xmm(10.0, 20.0);
    addpd_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar ADDPD mismatch"
    );
    println!("  NEON vs scalar ADDPD: PASS");
}

#[test]
fn test_neon_vs_scalar_subps() {
    let src: Xmm = make_f32_xmm(1.5, 2.5, 3.5, 4.5);

    let mut scalar_dst = make_f32_xmm(10.0, 20.0, 30.0, 40.0);
    subps_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst = make_f32_xmm(10.0, 20.0, 30.0, 40.0);
    subps_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar SUBPS mismatch"
    );
    println!("  NEON vs scalar SUBPS: PASS");
}

#[test]
fn test_neon_vs_scalar_subpd() {
    let src: Xmm = make_f64_xmm(1.5, 2.5);

    let mut scalar_dst = make_f64_xmm(10.0, 20.0);
    subpd_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst = make_f64_xmm(10.0, 20.0);
    subpd_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar SUBPD mismatch"
    );
    println!("  NEON vs scalar SUBPD: PASS");
}

#[test]
fn test_neon_vs_scalar_mulps() {
    let src: Xmm = make_f32_xmm(2.0, 3.0, 4.0, 5.0);

    let mut scalar_dst = make_f32_xmm(1.5, 2.5, 3.5, 4.5);
    mulps_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst = make_f32_xmm(1.5, 2.5, 3.5, 4.5);
    mulps_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar MULPS mismatch"
    );
    println!("  NEON vs scalar MULPS: PASS");
}

#[test]
fn test_neon_vs_scalar_mulpd() {
    let src: Xmm = make_f64_xmm(2.0, 3.0);

    let mut scalar_dst = make_f64_xmm(1.5, 2.5);
    mulpd_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst = make_f64_xmm(1.5, 2.5);
    mulpd_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar MULPD mismatch"
    );
    println!("  NEON vs scalar MULPD: PASS");
}

#[test]
fn test_neon_vs_scalar_divps() {
    let src: Xmm = make_f32_xmm(2.0, 4.0, 5.0, 8.0);

    let mut scalar_dst = make_f32_xmm(10.0, 20.0, 30.0, 40.0);
    divps_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst = make_f32_xmm(10.0, 20.0, 30.0, 40.0);
    divps_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar DIVPS mismatch"
    );
    println!("  NEON vs scalar DIVPS: PASS");
}

#[test]
fn test_neon_vs_scalar_divpd() {
    let src: Xmm = make_f64_xmm(2.0, 4.0);

    let mut scalar_dst = make_f64_xmm(10.0, 20.0);
    divpd_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst = make_f64_xmm(10.0, 20.0);
    divpd_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar DIVPD mismatch"
    );
    println!("  NEON vs scalar DIVPD: PASS");
}

#[test]
fn test_neon_vs_scalar_paddw() {
    let src: Xmm = [0x0001000200030004, 0x0005000600070008];

    let mut scalar_dst: Xmm = [0x1000200030004000, 0x5000600070008000];
    paddw_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0x1000200030004000, 0x5000600070008000];
    paddw_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PADDW mismatch"
    );
    println!("  NEON vs scalar PADDW: PASS");
}

#[test]
fn test_neon_vs_scalar_paddd() {
    let src: Xmm = [0x0000000100000002, 0x0000000300000004];

    let mut scalar_dst: Xmm = [0x1000000020000000, 0x3000000040000000];
    paddd_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0x1000000020000000, 0x3000000040000000];
    paddd_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PADDD mismatch"
    );
    println!("  NEON vs scalar PADDD: PASS");
}

#[test]
fn test_neon_vs_scalar_paddq() {
    let src: Xmm = [0x0000000000000001, 0x0000000000000002];

    let mut scalar_dst: Xmm = [0x1000000000000000, 0x2000000000000000];
    paddq_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0x1000000000000000, 0x2000000000000000];
    paddq_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PADDQ mismatch"
    );
    println!("  NEON vs scalar PADDQ: PASS");
}

#[test]
fn test_neon_vs_scalar_psubb() {
    let src: Xmm = [0x0102030405060708, 0x090A0B0C0D0E0F10];

    let mut scalar_dst: Xmm = [0xF0F0F0F0F0F0F0F0, 0xF0F0F0F0F0F0F0F0];
    psubb_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0xF0F0F0F0F0F0F0F0, 0xF0F0F0F0F0F0F0F0];
    psubb_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PSUBB mismatch"
    );
    println!("  NEON vs scalar PSUBB: PASS");
}

#[test]
fn test_neon_vs_scalar_psubw() {
    let src: Xmm = [0x0001000200030004, 0x0005000600070008];

    let mut scalar_dst: Xmm = [0x1000200030004000, 0x5000600070008000];
    psubw_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0x1000200030004000, 0x5000600070008000];
    psubw_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PSUBW mismatch"
    );
    println!("  NEON vs scalar PSUBW: PASS");
}

#[test]
fn test_neon_vs_scalar_psubd() {
    let src: Xmm = [0x0000000100000002, 0x0000000300000004];

    let mut scalar_dst: Xmm = [0x1000000020000000, 0x3000000040000000];
    psubd_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0x1000000020000000, 0x3000000040000000];
    psubd_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PSUBD mismatch"
    );
    println!("  NEON vs scalar PSUBD: PASS");
}

#[test]
fn test_neon_vs_scalar_psubq() {
    let src: Xmm = [0x0000000000000001, 0x0000000000000002];

    let mut scalar_dst: Xmm = [0x1000000000000000, 0x2000000000000000];
    psubq_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0x1000000000000000, 0x2000000000000000];
    psubq_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PSUBQ mismatch"
    );
    println!("  NEON vs scalar PSUBQ: PASS");
}

#[test]
fn test_neon_vs_scalar_por() {
    let src: Xmm = [0xF0F0F0F0F0F0F0F0, 0x0F0F0F0F0F0F0F0F];

    let mut scalar_dst: Xmm = [0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0];
    por_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0];
    por_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar POR mismatch"
    );
    println!("  NEON vs scalar POR: PASS");
}

#[test]
fn test_neon_vs_scalar_pxor() {
    let src: Xmm = [0xFFFFFFFFFFFFFFFF, 0x0000000000000000];

    let mut scalar_dst: Xmm = [0xAAAAAAAAAAAAAAAA, 0x5555555555555555];
    pxor_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0xAAAAAAAAAAAAAAAA, 0x5555555555555555];
    pxor_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PXOR mismatch"
    );
    println!("  NEON vs scalar PXOR: PASS");
}

#[test]
fn test_neon_vs_scalar_pandn() {
    let src: Xmm = [0xFFFFFFFF00000000, 0x00000000FFFFFFFF];

    let mut scalar_dst: Xmm = [0xF0F0F0F0F0F0F0F0, 0x0F0F0F0F0F0F0F0F];
    pandn_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0xF0F0F0F0F0F0F0F0, 0x0F0F0F0F0F0F0F0F];
    pandn_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PANDN mismatch"
    );
    println!("  NEON vs scalar PANDN: PASS");
}

#[test]
fn test_neon_vs_scalar_pcmpeqd() {
    let src: Xmm = [0x0000000100000002, 0x0000000300000004];

    // Some dwords match, some don't
    let mut scalar_dst: Xmm = [0x0000000100000099, 0x0000009900000004];
    pcmpeqd_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0x0000000100000099, 0x0000009900000004];
    pcmpeqd_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PCMPEQD mismatch"
    );
    println!("  NEON vs scalar PCMPEQD: PASS");
}

#[test]
fn test_neon_vs_scalar_pshufb() {
    // Shuffle mask: byte indices with some MSB set (which should zero output)
    let mask: Xmm = [0x8003020100050403, 0x0F0E0D0C80808080];

    let mut scalar_dst: Xmm = [0x0F0E0D0C0B0A0908, 0x0706050403020100];
    pshufb_scalar(&mut scalar_dst, &mask);

    let mut dispatch_dst: Xmm = [0x0F0E0D0C0B0A0908, 0x0706050403020100];
    pshufb_xmm(&mut dispatch_dst, &mask);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PSHUFB mismatch"
    );
    println!("  NEON vs scalar PSHUFB: PASS");
}

#[test]
fn test_neon_vs_scalar_pmullw() {
    let src: Xmm = [0x0002000300040005, 0x0006000700080009];

    let mut scalar_dst: Xmm = [0x0010002000300040, 0x0050006000700080];
    pmullw_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0x0010002000300040, 0x0050006000700080];
    pmullw_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PMULLW mismatch"
    );
    println!("  NEON vs scalar PMULLW: PASS");
}

#[test]
fn test_neon_vs_scalar_pmulld() {
    let src: Xmm = [0x0000000200000003, 0x0000000400000005];

    let mut scalar_dst: Xmm = [0x0000001000000020, 0x0000003000000040];
    pmulld_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0x0000001000000020, 0x0000003000000040];
    pmulld_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PMULLD mismatch"
    );
    println!("  NEON vs scalar PMULLD: PASS");
}

#[test]
fn test_neon_vs_scalar_pmaxub() {
    let src: Xmm = [0xF0E0D0C0B0A09080, 0x7060504030201000];

    let mut scalar_dst: Xmm = [0x8090A0B0C0D0E0F0, 0x0010203040506070];
    pmaxub_scalar(&mut scalar_dst, &src);

    let mut dispatch_dst: Xmm = [0x8090A0B0C0D0E0F0, 0x0010203040506070];
    pmaxub_xmm(&mut dispatch_dst, &src);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PMAXUB mismatch"
    );
    println!("  NEON vs scalar PMAXUB: PASS");
}

#[test]
fn test_neon_vs_scalar_pslld() {
    let mut scalar_dst: Xmm = [0x0000000100000002, 0x0000000300000004];
    pslld_scalar(&mut scalar_dst, 4);

    let mut dispatch_dst: Xmm = [0x0000000100000002, 0x0000000300000004];
    pslld_xmm(&mut dispatch_dst, 4);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PSLLD mismatch"
    );
    println!("  NEON vs scalar PSLLD: PASS");
}

#[test]
fn test_neon_vs_scalar_psllq() {
    let mut scalar_dst: Xmm = [0x0000000000000001, 0x0000000000000002];
    psllq_scalar(&mut scalar_dst, 8);

    let mut dispatch_dst: Xmm = [0x0000000000000001, 0x0000000000000002];
    psllq_xmm(&mut dispatch_dst, 8);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PSLLQ mismatch"
    );
    println!("  NEON vs scalar PSLLQ: PASS");
}

#[test]
fn test_neon_vs_scalar_psrld() {
    let mut scalar_dst: Xmm = [0x1000000020000000, 0x3000000040000000];
    psrld_scalar(&mut scalar_dst, 4);

    let mut dispatch_dst: Xmm = [0x1000000020000000, 0x3000000040000000];
    psrld_xmm(&mut dispatch_dst, 4);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PSRLD mismatch"
    );
    println!("  NEON vs scalar PSRLD: PASS");
}

#[test]
fn test_neon_vs_scalar_psrlq() {
    let mut scalar_dst: Xmm = [0x1000000000000000, 0x2000000000000000];
    psrlq_scalar(&mut scalar_dst, 8);

    let mut dispatch_dst: Xmm = [0x1000000000000000, 0x2000000000000000];
    psrlq_xmm(&mut dispatch_dst, 8);

    assert!(
        xmm_eq(&dispatch_dst, &scalar_dst),
        "NEON/dispatch vs scalar PSRLQ mismatch"
    );
    println!("  NEON vs scalar PSRLQ: PASS");
}
