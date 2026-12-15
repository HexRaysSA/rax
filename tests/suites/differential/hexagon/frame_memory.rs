//! V69 §7.3.2 and V68 pp.270,329. The QEMU 11.0.3 idef parser
//! broadcasts the key into both halves, in conflict with its own genptr.c
//! and the manual. Use zero-key reference frames and ordinary XOR on the
//! link. This compares the entire arena on either QEMU build.
use super::*;

#[test]
fn diff_frame_transfers_and_keyed_stack_memory() {
    let Some((bin, base)) = oracle_mem() else {
        return oracle_wire::unavailable("Hexagon frame memory oracle unavailable");
    };
    let mut programs = Vec::new();
    for alloc in [
        "allocframe(#0)",
        "allocframe(#16)",
        "allocframe(#16376)",
        "allocframe(r20,#16):raw",
        "r5=#5; allocframe(#16)",
    ] {
        programs.push((
            format!("{{ framekey=r4 }}\n{{ {alloc} }}"),
            format!(
                "{{ framekey=r0 }}\n{{ r31=xor(r31,r4) }}\n{{ {alloc} }}\n{{ r31=xor(r31,r4) }}"
            ),
        ));
    }
    for (free, high) in [
        ("deallocframe", 31),
        ("r7:6=deallocframe(r20):raw", 7),
        ("r21:20=deallocframe(r20):raw", 21),
        ("r5=#5; deallocframe", 31),
    ] {
        programs.push((
            format!("{{ framekey=r4 }}\n{{ {free} }}"),
            format!("{{ framekey=r0 }}\n{{ {free} }}\n{{ r{high}=xor(r{high},r4) }}"),
        ));
    }
    for text in [
        "{ c17:16=r5:4 }\n{ r9:8=c17:16 }",
        "{ framelimit=r3 }\n{ framekey=r4 }\n{ r6=framelimit }\n{ r7=framekey }",
    ] {
        programs.push((text.to_owned(), text.to_owned()));
    }
    let streams: Vec<_> = programs
        .iter()
        .flat_map(|(guest, reference)| [guest.clone(), reference.clone()])
        .collect();
    let Some(words) = assemble(&streams) else {
        return oracle_wire::unavailable("Hexagon frame assembler unavailable");
    };
    const SEEDS: usize = 64;
    let mut oracle_cases = Vec::new();
    for pair in words.chunks_exact(2) {
        for seed in 0..SEEDS as u32 {
            let mut st = [0u32; ST_WORDS];
            for (i, value) in st[..NREG].iter_mut().enumerate() {
                *value = (0x9e37_79b9u32.wrapping_mul(i as u32 + seed)).rotate_left(seed);
            }
            st[0] = 0;
            st[4] = match seed {
                0 => 0,
                1 => u32::MAX,
                2 => 0x8000_0000,
                3 => 1,
                _ => st[4],
            };
            st[20] = base + 128;
            st[29] = base + 192;
            st[30] = base + 64;
            st[I_PRED] = 0x1234_5678 ^ seed;
            let arena =
                std::array::from_fn(|i| (i as u8).wrapping_mul(47).wrapping_add(seed as u8));
            oracle_cases.push(Case {
                words: pair[1].clone(),
                st,
                arena,
            });
        }
    }
    let answers = run_oracle(&bin, &oracle_cases);
    assert_eq!(answers.len(), programs.len() * SEEDS);
    for (i, (mut case, expected)) in oracle_cases.into_iter().zip(&answers).enumerate() {
        let n = i / SEEDS;
        case.words.clone_from(&words[2 * n]);
        let label = format!("{} seed {}", programs[n].0, i % SEEDS);
        let direct = run_rax(&case.words, &case, base).unwrap_or_else(|| panic!("{label}"));
        assert_eq!(direct.st[..=I_USR], expected.st[..=I_USR], "{label}");
        assert_eq!(direct.arena, expected.arena, "{label}");
        memory_extended::check_lifted_memory(&case, expected, base, &label);
    }
}
