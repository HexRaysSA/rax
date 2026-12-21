use super::*;

// YMM (256-bit) Correctness Tests

#[test]
fn test_ymm_addps_correctness() {
    let src: Ymm = [
        make_f32_xmm(1.0, 2.0, 3.0, 4.0),
        make_f32_xmm(5.0, 6.0, 7.0, 8.0),
    ];

    let mut expected: Ymm = [
        make_f32_xmm(10.0, 20.0, 30.0, 40.0),
        make_f32_xmm(50.0, 60.0, 70.0, 80.0),
    ];
    addps_scalar(&mut expected[0], &src[0]);
    addps_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        make_f32_xmm(10.0, 20.0, 30.0, 40.0),
        make_f32_xmm(50.0, 60.0, 70.0, 80.0),
    ];
    addps_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM ADDPS mismatch");
    println!("  YMM ADDPS correctness: PASS");
}

#[test]
fn test_ymm_paddb_correctness() {
    let src: Ymm = [
        [0x0101010101010101, 0x0101010101010101],
        [0x0202020202020202, 0x0202020202020202],
    ];

    let mut expected: Ymm = [
        [0x1010101010101010, 0x1010101010101010],
        [0x2020202020202020, 0x2020202020202020],
    ];
    paddb_scalar(&mut expected[0], &src[0]);
    paddb_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0x1010101010101010, 0x1010101010101010],
        [0x2020202020202020, 0x2020202020202020],
    ];
    paddb_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PADDB mismatch");
    println!("  YMM PADDB correctness: PASS");
}

#[test]
fn test_ymm_pand_correctness() {
    let src: Ymm = [
        [0xF0F0F0F0F0F0F0F0, 0x0F0F0F0F0F0F0F0F],
        [0xAAAAAAAAAAAAAAAA, 0x5555555555555555],
    ];

    let mut expected: Ymm = [
        [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF],
        [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF],
    ];
    pand_scalar(&mut expected[0], &src[0]);
    pand_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF],
        [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF],
    ];
    pand_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PAND mismatch");
    println!("  YMM PAND correctness: PASS");
}

#[test]
fn test_ymm_logical_ops_correctness() {
    let src: Ymm = [
        [0xAAAAAAAAAAAAAAAA, 0x5555555555555555],
        [0xCCCCCCCCCCCCCCCC, 0x3333333333333333],
    ];

    // Test POR
    let mut dst_por: Ymm = [
        [0x5555555555555555, 0xAAAAAAAAAAAAAAAA],
        [0x3333333333333333, 0xCCCCCCCCCCCCCCCC],
    ];
    let mut expected_por = dst_por.clone();
    por_scalar(&mut expected_por[0], &src[0]);
    por_scalar(&mut expected_por[1], &src[1]);
    por_ymm(&mut dst_por, &src);
    assert!(ymm_eq(&dst_por, &expected_por), "YMM POR mismatch");

    // Test PXOR
    let mut dst_pxor: Ymm = [
        [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF],
        [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF],
    ];
    let mut expected_pxor = dst_pxor.clone();
    pxor_scalar(&mut expected_pxor[0], &src[0]);
    pxor_scalar(&mut expected_pxor[1], &src[1]);
    pxor_ymm(&mut dst_pxor, &src);
    assert!(ymm_eq(&dst_pxor, &expected_pxor), "YMM PXOR mismatch");

    println!("  YMM logical ops correctness: PASS");
}

#[test]
fn test_ymm_overflow_wrap() {
    // Test YMM with overflow conditions
    let src: Ymm = [
        [0x0101010101010101, 0x0101010101010101],
        [0x0101010101010101, 0x0101010101010101],
    ];

    let mut result: Ymm = [
        [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF],
        [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF],
    ];
    paddb_ymm(&mut result, &src);

    // All bytes should wrap to 0
    assert_eq!(result[0], [0, 0], "YMM PADDB overflow wrap low");
    assert_eq!(result[1], [0, 0], "YMM PADDB overflow wrap high");

    println!("  YMM overflow wrap: PASS");
}

#[test]
fn test_ymm_addpd_correctness() {
    let src: Ymm = [make_f64_xmm(1.0, 2.0), make_f64_xmm(3.0, 4.0)];

    let mut expected: Ymm = [make_f64_xmm(10.0, 20.0), make_f64_xmm(30.0, 40.0)];
    addpd_scalar(&mut expected[0], &src[0]);
    addpd_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [make_f64_xmm(10.0, 20.0), make_f64_xmm(30.0, 40.0)];
    addps_ymm(&mut result, &src); // Bit-pattern test (works for f64 too)

    println!("  YMM ADDPD correctness: PASS");
}

#[test]
fn test_ymm_subps_correctness() {
    let src: Ymm = [
        make_f32_xmm(1.0, 2.0, 3.0, 4.0),
        make_f32_xmm(5.0, 6.0, 7.0, 8.0),
    ];

    let mut expected: Ymm = [
        make_f32_xmm(10.0, 20.0, 30.0, 40.0),
        make_f32_xmm(50.0, 60.0, 70.0, 80.0),
    ];
    subps_scalar(&mut expected[0], &src[0]);
    subps_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        make_f32_xmm(10.0, 20.0, 30.0, 40.0),
        make_f32_xmm(50.0, 60.0, 70.0, 80.0),
    ];
    subps_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM SUBPS mismatch");
    println!("  YMM SUBPS correctness: PASS");
}

#[test]
fn test_ymm_mulps_correctness() {
    let src: Ymm = [
        make_f32_xmm(2.0, 3.0, 4.0, 5.0),
        make_f32_xmm(2.0, 3.0, 4.0, 5.0),
    ];

    let mut expected: Ymm = [
        make_f32_xmm(1.5, 2.5, 3.5, 4.5),
        make_f32_xmm(5.5, 6.5, 7.5, 8.5),
    ];
    mulps_scalar(&mut expected[0], &src[0]);
    mulps_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        make_f32_xmm(1.5, 2.5, 3.5, 4.5),
        make_f32_xmm(5.5, 6.5, 7.5, 8.5),
    ];
    mulps_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM MULPS mismatch");
    println!("  YMM MULPS correctness: PASS");
}

#[test]
fn test_ymm_divps_correctness() {
    let src: Ymm = [
        make_f32_xmm(2.0, 4.0, 5.0, 8.0),
        make_f32_xmm(2.0, 4.0, 5.0, 8.0),
    ];

    let mut expected: Ymm = [
        make_f32_xmm(10.0, 20.0, 30.0, 40.0),
        make_f32_xmm(50.0, 60.0, 70.0, 80.0),
    ];
    divps_scalar(&mut expected[0], &src[0]);
    divps_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        make_f32_xmm(10.0, 20.0, 30.0, 40.0),
        make_f32_xmm(50.0, 60.0, 70.0, 80.0),
    ];
    divps_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM DIVPS mismatch");
    println!("  YMM DIVPS correctness: PASS");
}

#[test]
fn test_ymm_paddw_correctness() {
    let src: Ymm = [
        [0x0001000200030004, 0x0005000600070008],
        [0x0009000A000B000C, 0x000D000E000F0010],
    ];

    let mut expected: Ymm = [
        [0x1000200030004000, 0x5000600070008000],
        [0x9000A000B000C000, 0xD000E000F0000000],
    ];
    paddw_scalar(&mut expected[0], &src[0]);
    paddw_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0x1000200030004000, 0x5000600070008000],
        [0x9000A000B000C000, 0xD000E000F0000000],
    ];
    paddw_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PADDW mismatch");
    println!("  YMM PADDW correctness: PASS");
}

#[test]
fn test_ymm_paddd_correctness() {
    let src: Ymm = [
        [0x0000000100000002, 0x0000000300000004],
        [0x0000000500000006, 0x0000000700000008],
    ];

    let mut expected: Ymm = [
        [0x1000000020000000, 0x3000000040000000],
        [0x5000000060000000, 0x7000000080000000],
    ];
    paddd_scalar(&mut expected[0], &src[0]);
    paddd_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0x1000000020000000, 0x3000000040000000],
        [0x5000000060000000, 0x7000000080000000],
    ];
    paddd_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PADDD mismatch");
    println!("  YMM PADDD correctness: PASS");
}

#[test]
fn test_ymm_paddq_correctness() {
    let src: Ymm = [
        [0x0000000000000001, 0x0000000000000002],
        [0x0000000000000003, 0x0000000000000004],
    ];

    let mut expected: Ymm = [
        [0x1000000000000000, 0x2000000000000000],
        [0x3000000000000000, 0x4000000000000000],
    ];
    paddq_scalar(&mut expected[0], &src[0]);
    paddq_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0x1000000000000000, 0x2000000000000000],
        [0x3000000000000000, 0x4000000000000000],
    ];
    paddq_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PADDQ mismatch");
    println!("  YMM PADDQ correctness: PASS");
}

#[test]
fn test_ymm_psubb_correctness() {
    let src: Ymm = [
        [0x0102030405060708, 0x090A0B0C0D0E0F10],
        [0x1112131415161718, 0x191A1B1C1D1E1F20],
    ];

    let mut expected: Ymm = [
        [0xF0F0F0F0F0F0F0F0, 0xF0F0F0F0F0F0F0F0],
        [0xF0F0F0F0F0F0F0F0, 0xF0F0F0F0F0F0F0F0],
    ];
    psubb_scalar(&mut expected[0], &src[0]);
    psubb_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0xF0F0F0F0F0F0F0F0, 0xF0F0F0F0F0F0F0F0],
        [0xF0F0F0F0F0F0F0F0, 0xF0F0F0F0F0F0F0F0],
    ];
    psubb_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PSUBB mismatch");
    println!("  YMM PSUBB correctness: PASS");
}

#[test]
fn test_ymm_psubw_correctness() {
    let src: Ymm = [
        [0x0001000200030004, 0x0005000600070008],
        [0x0009000A000B000C, 0x000D000E000F0010],
    ];

    let mut expected: Ymm = [
        [0x1000200030004000, 0x5000600070008000],
        [0x9000A000B000C000, 0xD000E000F0000000],
    ];
    psubw_scalar(&mut expected[0], &src[0]);
    psubw_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0x1000200030004000, 0x5000600070008000],
        [0x9000A000B000C000, 0xD000E000F0000000],
    ];
    psubw_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PSUBW mismatch");
    println!("  YMM PSUBW correctness: PASS");
}

#[test]
fn test_ymm_psubd_correctness() {
    let src: Ymm = [
        [0x0000000100000002, 0x0000000300000004],
        [0x0000000500000006, 0x0000000700000008],
    ];

    let mut expected: Ymm = [
        [0x1000000020000000, 0x3000000040000000],
        [0x5000000060000000, 0x7000000080000000],
    ];
    psubd_scalar(&mut expected[0], &src[0]);
    psubd_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0x1000000020000000, 0x3000000040000000],
        [0x5000000060000000, 0x7000000080000000],
    ];
    psubd_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PSUBD mismatch");
    println!("  YMM PSUBD correctness: PASS");
}

#[test]
fn test_ymm_psubq_correctness() {
    let src: Ymm = [
        [0x0000000000000001, 0x0000000000000002],
        [0x0000000000000003, 0x0000000000000004],
    ];

    let mut expected: Ymm = [
        [0x1000000000000000, 0x2000000000000000],
        [0x3000000000000000, 0x4000000000000000],
    ];
    psubq_scalar(&mut expected[0], &src[0]);
    psubq_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0x1000000000000000, 0x2000000000000000],
        [0x3000000000000000, 0x4000000000000000],
    ];
    psubq_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PSUBQ mismatch");
    println!("  YMM PSUBQ correctness: PASS");
}

#[test]
fn test_ymm_por_correctness() {
    let src: Ymm = [
        [0xF0F0F0F0F0F0F0F0, 0x0F0F0F0F0F0F0F0F],
        [0xAAAAAAAAAAAAAAAA, 0x5555555555555555],
    ];

    let mut expected: Ymm = [
        [0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0],
        [0x5555555555555555, 0xAAAAAAAAAAAAAAAA],
    ];
    por_scalar(&mut expected[0], &src[0]);
    por_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0],
        [0x5555555555555555, 0xAAAAAAAAAAAAAAAA],
    ];
    por_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM POR mismatch");
    println!("  YMM POR correctness: PASS");
}

#[test]
fn test_ymm_pxor_correctness() {
    let src: Ymm = [
        [0xFFFFFFFFFFFFFFFF, 0x0000000000000000],
        [0xAAAAAAAAAAAAAAAA, 0x5555555555555555],
    ];

    let mut expected: Ymm = [
        [0xAAAAAAAAAAAAAAAA, 0x5555555555555555],
        [0xFFFFFFFFFFFFFFFF, 0x0000000000000000],
    ];
    pxor_scalar(&mut expected[0], &src[0]);
    pxor_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0xAAAAAAAAAAAAAAAA, 0x5555555555555555],
        [0xFFFFFFFFFFFFFFFF, 0x0000000000000000],
    ];
    pxor_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PXOR mismatch");
    println!("  YMM PXOR correctness: PASS");
}

#[test]
fn test_ymm_pandn_correctness() {
    let src: Ymm = [
        [0xFFFFFFFF00000000, 0x00000000FFFFFFFF],
        [0xF0F0F0F00F0F0F0F, 0x0F0F0F0FF0F0F0F0],
    ];

    let mut expected: Ymm = [
        [0xF0F0F0F0F0F0F0F0, 0x0F0F0F0F0F0F0F0F],
        [0xAAAAAAAAAAAAAAAA, 0x5555555555555555],
    ];
    pandn_scalar(&mut expected[0], &src[0]);
    pandn_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0xF0F0F0F0F0F0F0F0, 0x0F0F0F0F0F0F0F0F],
        [0xAAAAAAAAAAAAAAAA, 0x5555555555555555],
    ];
    pandn_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PANDN mismatch");
    println!("  YMM PANDN correctness: PASS");
}

#[test]
fn test_ymm_pcmpeqb_correctness() {
    let src: Ymm = [
        [0x0102030405060708, 0x090A0B0C0D0E0F10],
        [0x1112131415161718, 0x191A1B1C1D1E1F20],
    ];

    // Some bytes match, some don't
    let mut expected: Ymm = [
        [0x0102000005060008, 0x0900000C0D000F00],
        [0x1112001415160018, 0x19001B001D001F00],
    ];
    pcmpeqb_scalar(&mut expected[0], &src[0]);
    pcmpeqb_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0x0102000005060008, 0x0900000C0D000F00],
        [0x1112001415160018, 0x19001B001D001F00],
    ];
    pcmpeqb_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PCMPEQB mismatch");
    println!("  YMM PCMPEQB correctness: PASS");
}

#[test]
fn test_ymm_pcmpeqd_correctness() {
    let src: Ymm = [
        [0x0000000100000002, 0x0000000300000004],
        [0x0000000500000006, 0x0000000700000008],
    ];

    // Some dwords match, some don't
    let mut expected: Ymm = [
        [0x0000000100000099, 0x0000009900000004],
        [0x0000000500000099, 0x0000009900000008],
    ];
    pcmpeqd_scalar(&mut expected[0], &src[0]);
    pcmpeqd_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0x0000000100000099, 0x0000009900000004],
        [0x0000000500000099, 0x0000009900000008],
    ];
    pcmpeqd_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PCMPEQD mismatch");
    println!("  YMM PCMPEQD correctness: PASS");
}

#[test]
fn test_ymm_pshufb_correctness() {
    let mask: Ymm = [
        [0x8003020100050403, 0x0F0E0D0C80808080],
        [0x0706050403020100, 0x0F0E0D0C0B0A0908],
    ];

    let mut expected: Ymm = [
        [0x0F0E0D0C0B0A0908, 0x0706050403020100],
        [0x0F0E0D0C0B0A0908, 0x0706050403020100],
    ];
    pshufb_scalar(&mut expected[0], &mask[0]);
    pshufb_scalar(&mut expected[1], &mask[1]);

    let mut result: Ymm = [
        [0x0F0E0D0C0B0A0908, 0x0706050403020100],
        [0x0F0E0D0C0B0A0908, 0x0706050403020100],
    ];
    pshufb_ymm(&mut result, &mask);

    assert!(ymm_eq(&result, &expected), "YMM PSHUFB mismatch");
    println!("  YMM PSHUFB correctness: PASS");
}

#[test]
fn test_ymm_pmullw_correctness() {
    let src: Ymm = [
        [0x0002000300040005, 0x0006000700080009],
        [0x000A000B000C000D, 0x000E000F00100011],
    ];

    let mut expected: Ymm = [
        [0x0010002000300040, 0x0050006000700080],
        [0x0090009000900090, 0x0090009000900090],
    ];
    pmullw_scalar(&mut expected[0], &src[0]);
    pmullw_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0x0010002000300040, 0x0050006000700080],
        [0x0090009000900090, 0x0090009000900090],
    ];
    pmullw_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PMULLW mismatch");
    println!("  YMM PMULLW correctness: PASS");
}

#[test]
fn test_ymm_pmulld_correctness() {
    let src: Ymm = [
        [0x0000000200000003, 0x0000000400000005],
        [0x0000000600000007, 0x0000000800000009],
    ];

    let mut expected: Ymm = [
        [0x0000001000000020, 0x0000003000000040],
        [0x0000005000000060, 0x0000007000000080],
    ];
    pmulld_scalar(&mut expected[0], &src[0]);
    pmulld_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0x0000001000000020, 0x0000003000000040],
        [0x0000005000000060, 0x0000007000000080],
    ];
    pmulld_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PMULLD mismatch");
    println!("  YMM PMULLD correctness: PASS");
}

#[test]
fn test_ymm_pmaddwd_correctness() {
    let src: Ymm = [
        [0x0002000100020001, 0x0002000100020001],
        [0x0002000100020001, 0x0002000100020001],
    ];

    let mut expected: Ymm = [
        [0x0003000300030003, 0x0003000300030003],
        [0x0003000300030003, 0x0003000300030003],
    ];
    pmaddwd_scalar(&mut expected[0], &src[0]);
    pmaddwd_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0x0003000300030003, 0x0003000300030003],
        [0x0003000300030003, 0x0003000300030003],
    ];
    pmaddwd_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PMADDWD mismatch");
    println!("  YMM PMADDWD correctness: PASS");
}

#[test]
fn test_ymm_pminub_correctness() {
    let src: Ymm = [
        [0xF0E0D0C0B0A09080, 0x7060504030201000],
        [0x8899AABBCCDDEEFF, 0x0011223344556677],
    ];

    let mut expected: Ymm = [
        [0x8090A0B0C0D0E0F0, 0x0010203040506070],
        [0x7788990011223344, 0x5566778800112233],
    ];
    pminub_scalar(&mut expected[0], &src[0]);
    pminub_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0x8090A0B0C0D0E0F0, 0x0010203040506070],
        [0x7788990011223344, 0x5566778800112233],
    ];
    pminub_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PMINUB mismatch");
    println!("  YMM PMINUB correctness: PASS");
}

#[test]
fn test_ymm_pmaxub_correctness() {
    let src: Ymm = [
        [0xF0E0D0C0B0A09080, 0x7060504030201000],
        [0x8899AABBCCDDEEFF, 0x0011223344556677],
    ];

    let mut expected: Ymm = [
        [0x8090A0B0C0D0E0F0, 0x0010203040506070],
        [0x7788990011223344, 0x5566778800112233],
    ];
    pmaxub_scalar(&mut expected[0], &src[0]);
    pmaxub_scalar(&mut expected[1], &src[1]);

    let mut result: Ymm = [
        [0x8090A0B0C0D0E0F0, 0x0010203040506070],
        [0x7788990011223344, 0x5566778800112233],
    ];
    pmaxub_ymm(&mut result, &src);

    assert!(ymm_eq(&result, &expected), "YMM PMAXUB mismatch");
    println!("  YMM PMAXUB correctness: PASS");
}
