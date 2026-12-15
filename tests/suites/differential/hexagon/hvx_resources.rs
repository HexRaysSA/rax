//! Saturate independent HVX units with real packets and compare the
//! complete register file on the direct and optimized SMIR paths.
use super::*;

#[test]
fn diff_independent_hvx_units() {
    run_family(
        "hvx_resources",
        &[
            (
                "two_mpy",
                "{ v0.h=vmpyi(v1.h,r5.b); v8.h=vmpyi(v9.h,r7.b) }",
            ),
            (
                "v69_mpy",
                "{ v0.h=vmpy(v1.h,r5.h):<<1:sat; v8.h=vmpy(v9.h,r7.h):<<1:sat }",
            ),
            (
                "v69_mpy_round",
                "{ v0.h=vmpy(v1.h,r5.h):<<1:rnd:sat; v8.h=vmpy(v9.h,r7.h):<<1:rnd:sat }",
            ),
            (
                "v69_mpy_vector",
                "{ v0.h=vmpy(v1.h,v2.h):<<1:rnd:sat; v8.h=vmpy(v9.h,v10.h):<<1:rnd:sat }",
            ),
            (
                "v69_dot",
                "{ v0.w=vdmpy(v1.h,r5.h):sat; v8.w=vdmpy(v9.h,r7.h):sat }",
            ),
            (
                "v69_dot_acc",
                "{ v0.w+=vdmpy(v1.h,r5.h):sat; v8.w+=vdmpy(v9.h,r7.h):sat }",
            ),
            (
                "v69_dot_unsigned",
                "{ v0.w=vdmpy(v1.h,r5.uh):sat; v8.w=vdmpy(v9.h,r7.uh):sat }",
            ),
            (
                "v69_dot_unsigned_acc",
                "{ v0.w+=vdmpy(v1.h,r5.uh):sat; v8.w+=vdmpy(v9.h,r7.uh):sat }",
            ),
            (
                "v69_dot_vector",
                "{ v0.w=vdmpy(v1.h,v2.h):sat; v8.w=vdmpy(v9.h,v10.h):sat }",
            ),
            (
                "v69_reduce",
                "{ v0.w+=vrmpy(v1.b,v2.b); v8.w+=vrmpy(v9.b,v10.b) }",
            ),
            (
                "v69_reduce_mixed",
                "{ v0.w+=vrmpy(v1.ub,v2.b); v8.w+=vrmpy(v9.ub,v10.b) }",
            ),
            (
                "v69_reduce_unsigned",
                "{ v0.uw+=vrmpy(v1.ub,v2.ub); v8.uw+=vrmpy(v9.ub,v10.ub) }",
            ),
            ("v62_pack", "{ v8.h=vasl(v9.h,r5); v0.ub=vsat(v1.h,v2.h) }"),
            (
                "v62_pack_half",
                "{ v8.h=vasl(v9.h,r5); v0.h=vsat(v1.w,v2.w) }",
            ),
            (
                "both_mpy",
                "{ v0.h=vmpyi(v1.h,v2.h); v8.h=vasl(v9.h,r5); v16=vror(v17,r7) }",
            ),
            (
                "one_alu",
                "{ v0.h=vmpyi(v1.h,v2.h); v8.b=vadd(v9.b,v10.b); v16=vror(v17,r7) }",
            ),
            (
                "both_pairs",
                "{ v1:0=vcombine(v3,v2); v9:8=vcombine(v11,v10) }",
            ),
            (
                "paired_permute",
                "{ v1:0=vcombine(v3,v2); v9:8=vshuff(v11,v10,r4) }",
            ),
        ],
        32,
        0x1690_2124,
    );
}

#[test]
fn diff_flexible_alu_placement_in_every_word_order() {
    let Some(bin) = oracle_hvx() else {
        return oracle_wire::unavailable("HVX unit permutation oracle");
    };
    let asm =
        "{ v0.b=vadd(v1.b,v2.b); v8.b=vadd(v9.b,v10.b); v16=vror(v17,r7); v24.h=vasl(v25.h,r11) }";
    let code = assemble(&[asm.to_string()])
        .expect("assemble four HVX words")
        .remove(0);
    assert_eq!(code.len(), 4);
    let mut rng = Rng::new(0x4091_0362);
    let mut batch = Vec::new();
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                if a == b || b == c || c == a {
                    continue;
                }
                let mut words = [a, b, c, 6 - a - b - c].map(|i| code[i] & !0x8000);
                words[3] |= 0x8000;
                for sample in 0..8 {
                    let mut st = [0; ST_WORDS];
                    st[..NREG].fill_with(|| rng.next() as u32);
                    st[I_PRED] = rng.next() as u32;
                    st[I_USR] = [0, 1, 0x20, 0x21][sample % 4];
                    batch.push(Case {
                        words: words.to_vec(),
                        st,
                        v: std::array::from_fn(|_| std::array::from_fn(|_| rng.next() as u32)),
                    });
                }
            }
        }
    }
    assert_eq!(batch.len(), 24 * 8);
    let results = run_oracle(&bin, &batch);
    for (input, expected) in batch.iter().zip(&results) {
        let words = &input.words;
        let actual = run_rax(words, input).unwrap_or_else(|| panic!("rejected {words:08x?}"));
        assert_eq!(&actual.st[..=I_USR], &expected.st[..=I_USR], "{words:08x?}");
        for v in 0..VREGS {
            assert_eq!(actual.v[v], expected.v[v], "{words:08x?} V{v}");
        }
        hvx_pairs::compare_smir(words, input, expected, &format!("{words:08x?}"));
    }
}

#[test]
fn diff_v69_vector_narrowing_and_legal_companions() {
    // All four forms from V69 HVX p.259. Check both source orders
    // through the pair permutation runner as well.
    run_family(
        "hvx_v69_narrow",
        &[
            ("vasrvuhubrndsat", "{ v2.ub=vasr(v1:0.uh,v3.ub):rnd:sat }"),
            ("vasrvuhubsat", "{ v2.ub=vasr(v1:0.uh,v3.ub):sat }"),
            ("vasrvwuhrndsat", "{ v2.uh=vasr(v1:0.w,v3.uh):rnd:sat }"),
            ("vasrvwuhsat", "{ v2.uh=vasr(v1:0.w,v3.uh):sat }"),
            ("unary", "{ v2.ub=vasr(v1:0.uh,v3.ub):sat; v7=vnot(v8) }"),
            ("move", "{ v2.uh=vasr(v1:0.w,v3.uh):sat; v7=v8 }"),
            (
                "multiply",
                "{ v2.uh=vasr(v1:0.w,v3.uh):rnd:sat; v7.h=vmpy(v8.h,r4.h):<<1:sat }",
            ),
        ],
        24,
        0x6925_9000,
    );
}
