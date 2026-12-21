use super::*;

mod floating_point;
mod integer;
mod neon;
mod shifts;
mod ymm;

fn make_f32_xmm(a: f32, b: f32, c: f32, d: f32) -> Xmm {
    [
        a.to_bits() as u64 | ((b.to_bits() as u64) << 32),
        c.to_bits() as u64 | ((d.to_bits() as u64) << 32),
    ]
}

fn make_f64_xmm(a: f64, b: f64) -> Xmm {
    [a.to_bits(), b.to_bits()]
}

fn read_f32_xmm(xmm: &Xmm) -> [f32; 4] {
    unsafe { *(xmm.as_ptr() as *const [f32; 4]) }
}

fn read_f64_xmm(xmm: &Xmm) -> [f64; 2] {
    unsafe { *(xmm.as_ptr() as *const [f64; 2]) }
}

fn xmm_eq(a: &Xmm, b: &Xmm) -> bool {
    a[0] == b[0] && a[1] == b[1]
}

fn ymm_eq(a: &Ymm, b: &Ymm) -> bool {
    xmm_eq(&a[0], &b[0]) && xmm_eq(&a[1], &b[1])
}

// Host capability detection test

#[test]
fn test_host_capabilities() {
    let caps = SimdCapabilities::get();
    println!("Host SIMD capabilities:");
    println!("  SSE2:     {}", caps.sse2);
    println!("  SSE3:     {}", caps.sse3);
    println!("  SSSE3:    {}", caps.ssse3);
    println!("  SSE4.1:   {}", caps.sse4_1);
    println!("  SSE4.2:   {}", caps.sse4_2);
    println!("  AVX:      {}", caps.avx);
    println!("  AVX2:     {}", caps.avx2);
    println!("  FMA:      {}", caps.fma);
    println!("  AVX-512F: {}", caps.avx512f);
    println!("  AVX-512BW:{}", caps.avx512bw);
    println!("  AVX-512VL:{}", caps.avx512vl);
    println!("  NEON:     {}", caps.neon);

    #[cfg(target_arch = "x86_64")]
    assert!(caps.sse2, "x86_64 should have SSE2");

    #[cfg(target_arch = "aarch64")]
    assert!(caps.neon, "aarch64 should have NEON");
}

// Comprehensive summary test

#[test]
fn test_simd_variant_summary() {
    let caps = SimdCapabilities::get();
    println!("\n=== SIMD Variant Test Summary ===");
    println!("Host capabilities:");
    println!("  SSE2:     {}", caps.sse2);
    println!("  SSE3:     {}", caps.sse3);
    println!("  SSSE3:    {}", caps.ssse3);
    println!("  SSE4.1:   {}", caps.sse4_1);
    println!("  SSE4.2:   {}", caps.sse4_2);
    println!("  AVX:      {}", caps.avx);
    println!("  AVX2:     {}", caps.avx2);
    println!("  FMA:      {}", caps.fma);
    println!("  AVX-512F: {}", caps.avx512f);

    let mut tested_variants = Vec::new();
    tested_variants.push("scalar");
    if caps.sse2 {
        tested_variants.push("SSE2");
    }
    if caps.ssse3 {
        tested_variants.push("SSSE3");
    }
    if caps.sse4_1 {
        tested_variants.push("SSE4.1");
    }
    if caps.avx {
        tested_variants.push("AVX");
    }
    if caps.avx2 {
        tested_variants.push("AVX2");
    }

    println!("\nTested variants: {}", tested_variants.join(", "));
    println!("=================================\n");
}
