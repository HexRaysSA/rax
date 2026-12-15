//! V69 PRM §§5.4–5.6. Verify both issue orders with the same arena,
//! including exact aliases, partial overlap, and independent addresses.
use super::*;

fn check(packets: &[(&str, u32, u32)], ordered: bool) {
    let Some((bin, base)) = oracle_mem() else {
        oracle_wire::unavailable("[hexagon_mem_diff] scalar pairs need the memory oracle");
        return;
    };
    let sources: Vec<_> = packets
        .iter()
        .map(|(body, _, _)| {
            let attr = if ordered { ":mem_noshuf" } else { "" };
            format!("{{ {body} }}{attr}")
        })
        .collect();
    let encodings = assemble(&sources).expect("paired memory encodings");
    let mut rng = Rng::new(0x5_0405);
    let mut cases = Vec::new();
    for (words, &(_, left, right)) in encodings.iter().zip(packets) {
        for separation in [0, 32] {
            for predicates in 0..4 {
                let mut st = [0; ST_WORDS];
                st[..NREG].fill_with(|| rng.next() as u32);
                st[1] = base + BASE_OFF + left;
                st[4] = base + BASE_OFF + right + separation;
                st[24] = st[1]; // old destination also serves as a valid address
                st[7] = st[6] ^ (predicates >> 1);
                st[I_PRED] = (predicates & 1) * 0xff | (predicates >> 1) * 0xff00;
                cases.push(Case {
                    words: words.clone(),
                    st,
                    arena: std::array::from_fn(|_| rng.next() as u8),
                });
            }
        }
    }
    assert_eq!(cases.len(), packets.len() * 8);
    for (cpu, profiles) in common_memory_profiles() {
        let replies = run_oracle_cpu(&bin, &cases, cpu);
        for (i, (case, expected)) in cases.iter().zip(&replies).enumerate() {
            for &isa in profiles {
                use HexagonIsa::*;
                if ordered && matches!(isa, V4 | V5 | V55 | V60 | V62) {
                    continue;
                }
                let label = format!("{isa:?} vs {cpu} case {i} {}", sources[i / 8]);
                let direct = run_rax_isa(&case.words, case, base, isa)
                    .unwrap_or_else(|| panic!("rejected {label} {:08x?}", case.words));
                assert_eq!(direct.st[..=I_USR], expected.st[..=I_USR], "{label}");
                assert_eq!(direct.arena, expected.arena, "{label}");
                memory_extended::check_lifted_isa(case, expected, base, &label, isa);
            }
        }
    }
}

#[test]
fn diff_scalar_store_then_load_from_v65() {
    check(
        &[
            ("memb(r1)=r2; r25:24=memd(r4)", 7, 0),
            ("memh(r1)=r2.h; r24=memw(r4)", 2, 0),
            ("memw(r1)=r2; r24=memb(r4)", 0, 3),
            ("memd(r1)=r3:2; r24=memuh(r4)", 0, 6),
            ("memd(r1)=r3:2; r25:24=memd(r4)", 0, 0),
            ("memw(r1++#4)=r2; r24=memw(r4++#4)", 0, 0),
            ("memw(r1)=#7; r24=memw(r4)", 0, 0),
            ("memw(r1)=r2; if (!p0) r24=memw(r4)", 0, 0),
            ("if (p0) memw(r1)=r2; r24=memw(r4)", 0, 0),
            (
                "p1=cmp.eq(r6,r7); if (p1.new) memh(r1)=r2.h; if (p0) r24=memw(r4)",
                2,
                0,
            ),
        ],
        true,
    );
}

#[test]
fn diff_scalar_dual_load_dual_store_and_load_then_store() {
    check(
        &[
            ("r24=memw(r4); memw(r1)=r2", 0, 0),
            ("r24=memw(r4); memw(r1)+=#1", 0, 0),
            ("r24=memb(r4); memh(r1)|=r2", 0, 1),
            ("r25:24=memd(r4); memb(r1)=setbit(#5)", 5, 0),
            ("memw(r1)=r2; memw(r4)=r3", 0, 0),
            ("r24=memw(r4); memw(r1)=r24.new", 0, 0),
            ("r24=memw(r4); memw(r24)=r24.new", 0, 0),
            ("r24=memw(r4); r25=memw(r24)", 0, 0),
            ("r24=memw(r4++#4); memw(r4)=r24.new", 0, 0),
            ("r24=memw(r4++#4); memw(r1++#4)=r24.new", 0, 0),
            ("r24=memb(r4); memh(r1)=r24.new", 0, 1),
            ("memw(r1)=r2; memh(r4)=r3.h", 0, 2),
            ("memd(r1)=r3:2; memw(r4)=r6", 0, 4),
            ("if (p0) memw(r1)=r2; if (p1) memw(r4)=r3", 0, 0),
            ("r25:24=memd(r1); r20=memuh(r4)", 0, 6),
            ("r6=memw(r1); r7=memw(r4)", 0, 0),
            ("if (p0) r24=memw(r4); if (!p1) memw(r1)=r2", 0, 0),
        ],
        false,
    );
}
