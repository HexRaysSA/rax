//! V69 HVX p.43. A false gate cancels the entire copy. A true
//! combine captures both sources before overwriting either destination.
use super::*;

fn conditional(packets: &[&str]) {
    let Some(oracle) = oracle_hvx() else {
        return oracle_wire::unavailable("[hexagon_hvx_diff] conditional HVX oracle unavailable");
    };
    // QEMU 11 does not write reversed pairs to the XOR partner. Apply a
    // bijection to the entire packet, including aliased single sources.
    // These fragments use only single-digit vector indices.
    let mut forms = Vec::new();
    for &asm in packets {
        let reversed = asm
            .replace("v1:0", "<pair>")
            .replace("v0", "<low>")
            .replace("v1", "v0")
            .replace("<low>", "v1")
            .replace("<pair>", "v0:1");
        forms.push(asm.to_string());
        forms.push(reversed);
    }
    let encoded = assemble(&forms).expect("LLVM conditional HVX packets");
    let mut batch = Vec::new();
    let mut rng = Rng::new(0x875a_425b);
    let predicates = [0u32, 1, 0x80, 0xff, 0x0100, 0x0180, 0x80ff, 0xffff];
    for pair in encoded.chunks_exact(2) {
        assert_ne!(pair[0], pair[1]);
        for p in predicates {
            let mut st = [0u32; ST_WORDS];
            st[1] = 0x1122_3344;
            st[2] = 0x5566_7788;
            st[I_PRED] = p;
            st[I_USR] = 0x21;
            let v = std::array::from_fn(|_| std::array::from_fn(|_| rng.next() as u32));
            batch.push(Case {
                words: pair[0].clone(),
                st,
                v,
            });
        }
    }
    let expected = run_oracle(&oracle, &batch);
    let mut coverage = hvx_native::Coverage::default();
    for (i, (case, out)) in batch.iter().zip(expected).enumerate() {
        for reverse in [false, true] {
            let index = (i / predicates.len()) * 2 + usize::from(reverse);
            let mut input = case.clone();
            let mut result = out.clone();
            input.words = encoded[index].clone();
            if reverse {
                input.v.swap(0, 1);
                result.v.swap(0, 1);
            }
            let label = format!("{} P={:#x}", forms[index], input.st[I_PRED]);
            let actual = run_rax(&input.words, &input).unwrap_or_else(|| panic!("{label}"));
            for r in 0..VREGS {
                assert_eq!(actual.v[r], result.v[r], "{label} V{r}");
            }
            assert_eq!(actual.st[..=I_USR], result.st[..=I_USR], "{label}");
            hvx_pairs::compare_smir(&input.words, &input, &result, &label);
            coverage.check("hvx_conditional", &label, &input.words, &input, &result);
        }
    }
    coverage.report("hvx_conditional", true);
}

#[test]
fn diff_conditional_combine_overlapping_sources() {
    conditional(&[
        "{ if (p0) v1:0 = vcombine(v0,v1) }",
        "{ if (!p0) v1:0 = vcombine(v0,v1) }",
        "{ if (p0) v1:0 = vcombine(v0,v3) }",
        "{ if (!p0) v1:0 = vcombine(v3,v0) }",
        "{ if (p0) v1:0 = vcombine(v1,v0) }",
        "{ if (!p0) v1:0 = vcombine(v1,v1) }",
    ]);
}

#[test]
fn diff_conditional_destination_is_not_the_temporary_input() {
    conditional(&[
        "{ v0.tmp = v4; if (p0) v0 = v7 }",
        "{ v0.tmp = v4; if (!p0) v0 = v0 }",
        "{ v0.tmp = v4; if (p0) v1:0 = vcombine(v0,v1) }",
        "{ v1.tmp = v4; if (!p0) v1:0 = vcombine(v1,v0) }",
        "{ v0.tmp = v4; if (p0) v1:0 = vcombine(v2,v3) }",
    ]);
}

#[test]
fn diff_cancelled_move_keeps_the_earlier_enabled_result() {
    conditional(&[
        "{ if (p0) v0 = v7; if (!p0) v0 = v4 }",
        "{ if (!p0) v1 = v4; if (p0) v1 = v7 }",
        "{ if (p0) v1:0 = vcombine(v4,v5); if (!p0) v0 = v7 }",
        "{ if (!p0) v1 = v4; if (p0) v1:0 = vcombine(v0,v1) }",
        "{ if (p0) v1:0 = vcombine(v0,v1); if (!p0) v1:0 = vcombine(v5,v6) }",
    ]);
}

#[test]
fn diff_conditional_hvx_uses_packet_old_scalar_predicate() {
    conditional(&[
        "{ p0 = cmp.eq(r1,r2); if (p0) v1:0 = vcombine(v0,v1) }",
        "{ p0 = cmp.eq(r1,r1); if (!p0) v1:0 = vcombine(v3,v0) }",
        "{ p0 = cmp.eq(r1,r2); if (p0) v0 = v3 }",
        "{ p0 = cmp.eq(r1,r1); if (!p0) v1 = v4 }",
        "{ p0 = cmp.eq(r1,r2); if (!p0) v1 = v4; if (p0) v1 = v7 }",
        "{ p0 = cmp.eq(r1,r1); if (p0) v1 = v4; if (!p0) v1 = v7 }",
    ]);
}
