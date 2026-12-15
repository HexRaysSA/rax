//! V69 temporary assignment and implicit histogram input.
use super::*;

#[test]
fn diff_hvx_temporary_assignments() {
    // All single-vector operands are disjoint from explicitly named pairs
    // so the register-permutation oracle can reverse either pair as well.
    run_family(
        "hvx_temporary",
        &[
            ("assign_dead", "{ v1.tmp = v5 }"),
            ("combine_dead", "{ v1:0.tmp = vcombine(v5,v4) }"),
            ("assign", "{ v1.tmp = v5; v2.w = vadd(v0.w,v1.w) }"),
            ("alias", "{ v1.tmp = v5; v1.w = vadd(v0.w,v1.w) }"),
            (
                "twice",
                "{ v1.tmp = v5; v2 = vor(v0,v1); v3 = vxor(v1,v7) }",
            ),
            (
                "source_write",
                "{ v1.tmp = v5; v5 = vxor(v2,v6); v7 = vor(v1,v2) }",
            ),
            (
                "other_write",
                "{ v1.tmp = v5; v6 = vxor(v3,v4); v2 = vxor(v1,v7) }",
            ),
            (
                "combined",
                "{ v1:0.tmp = vcombine(v5,v4); v3:2.h = vadd(v1:0.h,v7:6.h) }",
            ),
            (
                "combined_top",
                "{ v31:30.tmp = vcombine(v5,v4); v3:2.h = vadd(v31:30.h,v7:6.h) }",
            ),
        ],
        16,
        0x69_0069,
    );
}

#[test]
fn diff_hvx_temporary_histograms() {
    run_family(
        "hvx_register_histogram",
        &[
            ("vhist0", "{ v0.tmp = v5; vhist }"),
            ("vhist31", "{ v31.tmp = v5; vhist }"),
            ("vhist7", "{ v7.tmp = v5; vhist }"),
            ("vhistq", "{ v1.tmp = v5; vhist(q0) }"),
            ("vwhist128", "{ v3.tmp = v17; vwhist128 }"),
            ("vwhist128m", "{ v4.tmp = v7; vwhist128(#1) }"),
            ("vwhist128q", "{ v6.tmp = v5; vwhist128(q1) }"),
            ("vwhist128qm", "{ v1.tmp = v5; vwhist128(q2,#0) }"),
            ("vwhist256", "{ v11.tmp = v8; vwhist256 }"),
            ("vwhist256_sat", "{ v23.tmp = v5; vwhist256:sat }"),
            ("vwhist256q", "{ v13.tmp = v22; vwhist256(q3) }"),
            ("vwhist256q_sat", "{ v1.tmp = v5; vwhist256(q0):sat }"),
        ],
        12,
        0x69_4501,
    );
}

#[test]
fn diff_hvx_histogram_input_alias() {
    // QEMU 11.0.3 reads stale packet scratch for Vd.tmp=Vd. A fresh
    // process tallies zeros, and a preceding Vx.tmp=Vy changes the result.
    // V69 HVX §4.5.1 and p.69: change only the temporary's NAME on the
    // reference, leaving all registers (including the old bins) identical.
    // A separate bare-metal test derives the complete result byte by byte.
    let Some(bin) = oracle_hvx() else {
        return oracle_wire::unavailable("HVX histogram input alias");
    };
    let mut packets = Vec::new();
    for reg in 0..32 {
        packets.push(format!("{{ v{}.tmp=v{reg}; vhist }}", reg ^ 1));
        packets.push(format!("{{ v{reg}.tmp=v{reg}; vhist }}"));
    }
    let words = assemble(&packets).expect("assemble histogram aliases");
    let mut rng = Rng::new(0x69_4502);
    let inputs: Vec<_> = words
        .chunks_exact(2)
        .map(|pair| Case {
            words: pair[0].clone(),
            st: [0; ST_WORDS],
            v: std::array::from_fn(|_| std::array::from_fn(|_| rng.next() as u32)),
        })
        .collect();
    assert_eq!(inputs.len(), 32);
    let reference = run_oracle(&bin, &inputs);
    let mut native = hvx_native::Coverage::default();
    for (r, (input, expected)) in inputs.iter().zip(&reference).enumerate() {
        let alias = &words[2 * r + 1];
        assert_eq!(alias[0] ^ input.words[0], 1);
        assert_eq!(alias[1..], input.words[1..]);
        let actual = run_rax(alias, input).expect("temporary alias");
        for i in 0..32 {
            assert_eq!(actual.v[i], expected.v[i], "V{r}.tmp, bin register V{i}");
        }
        assert_eq!(&actual.st[..=I_USR], &expected.st[..=I_USR]);
        let label = &packets[r * 2 + 1];
        hvx_pairs::compare_smir(alias, input, expected, label);
        native.check("hvx_histogram_alias", label, alias, input, expected);
    }
    native.report("hvx_histogram_alias", false);
}
