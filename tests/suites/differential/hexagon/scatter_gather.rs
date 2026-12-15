//! HVX scatter/gather references and packet cases.

use super::*;

/// Offset-vector layout for a scatter/gather case. Decides how the harness seeds
/// the offset register(s) with valid, in-range, element-aligned byte offsets
/// (random 32-bit offsets are virtually all out-of-range, so nothing would
/// scatter/gather). The bounded batch keeps gather sources below the target.
#[derive(Clone, Copy)]
enum SgKind {
    /// 32 word offsets in `v1` (esz = 4).
    Word,
    /// 64 halfword offsets in `v1` (esz = 2).
    Half,
    /// 64 word-sized offsets in the `v1:0` register pair (v0 = low, v1 = high),
    /// feeding 64 halfword data elements (esz = 2).
    Hw,
}

/// Seed the offset register(s) for `kind` into `v` with distinct, element-aligned
/// byte offsets. The mixed batch deliberately exceeds the architectural limit.
/// Distinct offsets avoid same-address scatter-collision ambiguity. `region` is
/// the exclusive upper bound for a full element to fit.
fn seed_offsets(
    v: &mut [[u32; VWORDS]; VREGS],
    kind: SgKind,
    region: u32,
    rng: &mut Rng,
    mixed: bool,
) {
    // Pick `count` distinct aligned offsets, mostly in [0, region - align] but
    // ~1/4 deliberately out-of-range (aligned, but >= region) so the drop /
    // destination-preserve paths are exercised in the mixed batch. For the
    // halfword layout offsets must fit in 16 bits, so out-of-range stays < 0x10000.
    let pick = |count: usize, align: u32, rng: &mut Rng| -> Vec<u32> {
        let slots = (region / align).max(1);
        let oor_cap = 0x1_0000 / align; // keep halfword offsets within 16 bits
        let mut used = std::collections::HashSet::new();
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let oor = mixed && rng.next() & 3 == 0;
            let slot = if oor {
                slots + (rng.next() as u32) % (oor_cap - slots)
            } else {
                (rng.next() as u32) % slots
            };
            if !oor && slot * align + align > region {
                continue;
            }
            if used.insert(slot) {
                out.push(slot.wrapping_mul(align));
            }
        }
        out
    };
    match kind {
        SgKind::Word => {
            let offs = pick(32, 4, rng);
            for (w, o) in offs.iter().enumerate() {
                v[1][w] = *o;
            }
        }
        SgKind::Half => {
            // 64 halfword offsets packed two-per-word into v1.
            let offs = pick(64, 2, rng);
            for w in 0..32 {
                v[1][w] = (offs[2 * w] & 0xffff) | (offs[2 * w + 1] << 16);
            }
        }
        SgKind::Hw => {
            // 64 word-sized offsets: low halves in v0, high halves in v1.
            let offs = pick(64, 2, rng);
            for i in 0..32 {
                v[0][i] = offs[2 * i]; // even element k=2i  (low vector of pair)
                v[1][i] = offs[2 * i + 1]; // odd element  k=2i+1 (high vector)
            }
        }
    }
}

/// Scatter/gather differential harness. Each case carries its offset layout
/// (`SgKind`). The harness seeds M0 = ARENA-1 (the whole arena is the region),
/// r6 = arena + GATHER_OFF (gather store target), and constrains the offset
/// register(s); Q0..Q3 are seeded from random per-byte LSBs for the predicated
/// (`q`) forms. The diff over the arena + register file then verifies the op.
fn run_family_sg(name: &str, cases: &[(&str, &str, SgKind)], n: usize, seed: u64, gather: bool) {
    let (bin, varena) = match oracle() {
        Some(x) => x,
        None => {
            oracle_wire::unavailable(&format!(
                "[hexagon_hvx_mem_diff] {name}: toolchain unavailable"
            ));
            return;
        }
    };
    let asms: Vec<String> = cases.iter().map(|(_, a, _)| a.to_string()).collect();
    let words_per =
        assemble(&asms).unwrap_or_else(|| panic!("[hexagon_hvx_mem_diff] {name}: assembly failed"));
    // The mixed batch preserves the original seeds, including offsets that
    // alias the gather destination. The model always reads packet-entry bytes.
    let region = if gather { GATHER_OFF } else { ARENA as u32 };
    let mut rng = Rng::new(seed);
    let mut batch = Vec::new();
    let mut labels = Vec::new();
    for ((label, _, kind), words) in cases.iter().zip(words_per.iter()) {
        for _ in 0..n {
            let mut st = [0u32; ST_WORDS];
            for r in 0..NREG {
                st[r] = rng.next() as u32;
            }
            st[BASE_REG] = varena; // r4 = region base (128-aligned arena)
            st[I_M0] = ARENA as u32 - 1; // M0 = length-1: whole arena is the region
            st[I_M1] = ARENA as u32 - 1;
            if gather {
                st[GATHER_REG] = varena + GATHER_OFF; // r6 = gather store target
            }
            let mut pred = 0u32;
            for k in 0..4 {
                if rng.next() & 1 == 1 {
                    pred |= 0xffu32 << (8 * k);
                }
            }
            st[I_PRED] = pred;
            let mut v = [[0u32; VWORDS]; VREGS];
            for r in 0..VREGS {
                for w in 0..VWORDS {
                    v[r][w] = rng.next() as u32;
                }
            }
            seed_offsets(&mut v, *kind, region, &mut rng, true);
            let mut arena = [0u8; ARENA];
            for b in arena.iter_mut() {
                *b = rng.next() as u8;
            }
            // Q0..Q3 from random per-byte LSBs (predicated forms read OLD Q).
            let mut qsrc = [[0u8; 128]; QSRC_VECS];
            for q in qsrc.iter_mut() {
                for b in q.iter_mut() {
                    *b = rng.next() as u8;
                }
            }
            labels.push((*label, *kind));
            batch.push(Case {
                words: words.clone(),
                st,
                v,
                arena,
                qsrc,
            });
        }
    }
    assert_eq!(batch.len(), cases.len() * n);
    // QEMU 11.0.3 linux-user reads beyond the mapped arena for out-of-region
    // offsets. Independently check all mixed cases against the PRM, then run
    // the same inputs with bounded offsets against BOTH references.
    let mut dropped = 0;
    let mut masked = 0;
    for (i, (c, &(label, kind))) in batch.iter_mut().zip(&labels).enumerate() {
        let expected = model(c, label, kind, gather, &mut dropped, &mut masked);
        let got = run_rax(&c.words, c, varena).expect("mixed scatter/gather rejected");
        check_result(label, i, c, &got, &expected);
        let reference = Out {
            st: c.st,
            v: c.v,
            arena: expected,
        };
        hvx_vmem::check(c, &reference, varena, HexagonIsa::V68, label);
        seed_offsets(&mut c.v, kind, region, &mut rng, false);
    }
    assert!(
        dropped > 0 && masked > 0,
        "{name} did not exercise drop and masking"
    );
    eprintln!(
        "{name}: {} mixed cases, {dropped} dropped elements, {masked} masked bytes",
        batch.len()
    );
    let outs = run_oracle(&bin, &batch);
    for (i, (c, &(label, kind))) in batch.iter().zip(&labels).enumerate() {
        let mut bounded_drops = 0;
        let expected = model(c, label, kind, gather, &mut bounded_drops, &mut masked);
        assert_eq!(bounded_drops, 0);
        check_result(label, i, c, &outs[i], &expected);
        hvx_vmem::check(c, &outs[i], varena, HexagonIsa::V68, label);
        let got = run_rax(&c.words, c, varena).expect("bounded scatter/gather rejected");
        check_result(label, i, c, &got, &expected);
    }
}

fn check_result(label: &str, i: usize, c: &Case, got: &Out, expected: &[u8; ARENA]) {
    assert_eq!(&got.st[..NREG], &c.st[..NREG], "{label} case {i} GPRs");
    assert_eq!(&got.v, &c.v, "{label} case {i} vectors");
    if let Some(j) = got.arena.iter().zip(expected).position(|(a, b)| a != b) {
        panic!(
            "{label} case {i} arena[{j}] got {:#04x}, expected {:#04x}",
            got.arena[j], expected[j]
        );
    }
}

/// Byte model from the V69 HVX manual, Vector gather and Vector scatter.
/// Distinct aligned offsets avoid architecturally unordered write collisions.
/// Dropped elements and masked bytes preserve the old destination.
fn model(
    c: &Case,
    label: &str,
    kind: SgKind,
    gather: bool,
    dropped: &mut usize,
    masked: &mut usize,
) -> [u8; ARENA] {
    let mut arena = c.arena;
    let width = if matches!(kind, SgKind::Word) { 4 } else { 2 };
    let data = c.v[2].map(u32::to_le_bytes);
    let add = label.ends_with("_add");
    let predicated = label.ends_with('q');
    for k in 0..128 / width {
        let offset = match kind {
            SgKind::Word => c.v[1][k],
            SgKind::Half => (c.v[1][k / 2] >> ((k % 2) * 16)) & 0xffff,
            SgKind::Hw => c.v[k % 2][k / 2],
        };
        if u64::from(offset) + width as u64 > u64::from(c.st[I_M0]) + 1 {
            *dropped += 1;
            continue;
        }
        let start = offset as usize;
        let mut carry = 0u16;
        for byte in 0..width {
            let lane = k * width + byte;
            if predicated && c.qsrc[0][lane] & 1 == 0 {
                *masked += 1;
                continue;
            }
            let addr = start + byte;
            let source = data[lane / 4][lane % 4];
            if gather {
                arena[GATHER_OFF as usize + lane] = c.arena[addr];
            } else if add {
                let sum = u16::from(c.arena[addr]) + u16::from(source) + carry;
                arena[addr] = sum as u8;
                carry = sum >> 8;
            } else {
                arena[addr] = source;
            }
        }
    }
    arena
}

#[test]
fn diff_hvx_scatter() {
    // HVX V65 scatter family. r4 = arena base, M0 = ARENA-1 (whole-arena region).
    // The offset vector v1 (and v0 for the `hw` pair forms) holds valid in-range,
    // element-aligned byte offsets; v2 is the data. Plain forms store, `_add`
    // forms accumulate, and `q` forms gate per-element on the OLD vector predicate
    // Q0. The arena diff verifies the scattered result.
    run_family_sg(
        "hvx_scatter",
        &[
            ("vscattermw", "{ vscatter(r4,m0,v1.w).w=v2 }", SgKind::Word),
            ("vscattermh", "{ vscatter(r4,m0,v1.h).h=v2 }", SgKind::Half),
            ("vscattermhw", "{ vscatter(r4,m0,v1:0.w).h=v2 }", SgKind::Hw),
            (
                "vscattermw_add",
                "{ vscatter(r4,m0,v1.w).w+=v2 }",
                SgKind::Word,
            ),
            (
                "vscattermh_add",
                "{ vscatter(r4,m0,v1.h).h+=v2 }",
                SgKind::Half,
            ),
            (
                "vscattermhw_add",
                "{ vscatter(r4,m0,v1:0.w).h+=v2 }",
                SgKind::Hw,
            ),
            (
                "vscattermwq",
                "{ if (q0) vscatter(r4,m0,v1.w).w=v2 }",
                SgKind::Word,
            ),
            (
                "vscattermhq",
                "{ if (q0) vscatter(r4,m0,v1.h).h=v2 }",
                SgKind::Half,
            ),
            (
                "vscattermhwq",
                "{ if (q0) vscatter(r4,m0,v1:0.w).h=v2 }",
                SgKind::Hw,
            ),
        ],
        24,
        0x5ca7,
        false,
    );
}

#[test]
fn diff_hvx_gather() {
    // HVX V65 gather family. r4 = arena base, M0 = ARENA-1; offsets in v1 (and v0
    // for `hw`) point into the lower arena half. The gather collects the in-range
    // (and, for `q` forms, predicate-on) bytes into an internal vtmp; the paired
    // `vmem(r6+#0)=vtmp.new` store (r6 = arena+512) commits only those bytes,
    // leaving the rest of the destination intact (matching hardware, which seeds
    // the gather temp from the destination memory). Diffing the upper arena half
    // against the oracle verifies the gather.
    run_family_sg(
        "hvx_gather",
        &[
            (
                "vgathermw",
                "{ vmem(r6+#0)=vtmp.new; vtmp.w=vgather(r4,m0,v1.w).w }",
                SgKind::Word,
            ),
            (
                "vgathermh",
                "{ vmem(r6+#0)=vtmp.new; vtmp.h=vgather(r4,m0,v1.h).h }",
                SgKind::Half,
            ),
            (
                "vgathermhw",
                "{ vmem(r6+#0)=vtmp.new; vtmp.h=vgather(r4,m0,v1:0.w).h }",
                SgKind::Hw,
            ),
            (
                "vgathermwq",
                "{ vmem(r6+#0)=vtmp.new; if (q0) vtmp.w=vgather(r4,m0,v1.w).w }",
                SgKind::Word,
            ),
            (
                "vgathermhq",
                "{ vmem(r6+#0)=vtmp.new; if (q0) vtmp.h=vgather(r4,m0,v1.h).h }",
                SgKind::Half,
            ),
            (
                "vgathermhwq",
                "{ vmem(r6+#0)=vtmp.new; if (q0) vtmp.h=vgather(r4,m0,v1:0.w).h }",
                SgKind::Hw,
            ),
        ],
        24,
        0x6a73,
        true,
    );
}

#[test]
fn indexed_memory_in_complete_packets() {
    let Some((bin, base)) = oracle() else {
        oracle_wire::unavailable("indexed packet oracle");
        return;
    };
    let packets = [
        "{ v0.tmp=vmem(r5+#0); vscatter(r4,m0,v1.w).w=v0 }",
        "{ v0.cur=vmem(r5+#0); vscatter(r4,m0,v1.w).w=v0 }",
        "{ v2.w=vadd(v3.w,v4.w); vscatter(r4,m0,v1.w).w=v2 }",
        "{ r0=memb(r5); vscatter(r4,m0,v1.w).w+=v2 }",
        "{ vtmp.w=vgather(r4,m0,v1.w).w; vmem(r6++#1)=vtmp.new }",
        "{ vtmp.w=vgather(r4,m0,v1.w).w; if (p0) vmem(r6+#0)=vtmp.new }",
        "{ v0=v1; vtmp.w=vgather(r4,m0,v1.w).w; vmem(r6+#0)=vtmp.new }",
        "{ if (q0) vtmp.w=vgather(r4,m0,v1.w).w; vmem(r6++m1)=vtmp.new }",
    ];
    let asm: Vec<_> = packets.iter().map(|s| s.to_string()).collect();
    let encodings = assemble(&asm).expect("LLVM indexed packet assembly");
    let mut batch = Vec::new();
    let mut rng = Rng::new(0x69_98_12);
    for words in encodings {
        for i in 0..16 {
            let mut st = [0u32; ST_WORDS];
            st[4] = base;
            st[5] = base + 768;
            st[6] = base + GATHER_OFF;
            st[I_PRED] = if i & 1 == 0 { 0xff } else { 0 };
            st[I_M0] = 511;
            st[I_M1] = if i & 2 == 0 { 64 } else { (-128i32) as u32 };
            let mut v = std::array::from_fn(|_| std::array::from_fn(|_| rng.next() as u32));
            seed_offsets(&mut v, SgKind::Word, 512, &mut rng, false);
            let arena = std::array::from_fn(|_| rng.next() as u8);
            let qsrc = std::array::from_fn(|_| std::array::from_fn(|_| rng.next() as u8));
            batch.push(Case {
                words: words.clone(),
                st,
                v,
                arena,
                qsrc,
            });
        }
    }
    assert_eq!(batch.len(), 16 * packets.len());
    let reference = run_oracle(&bin, &batch);
    for (i, (case, expected)) in batch.iter().zip(&reference).enumerate() {
        let label = packets[i / 16];
        let got = run_rax(&case.words, case, base).unwrap_or_else(|| panic!("{label} rejected"));
        assert_eq!(
            &got.st[..NREG],
            &expected.st[..NREG],
            "{label} case {i} GPRs"
        );
        assert_eq!(got.v, expected.v, "{label} case {i} vectors");
        if let Some(b) = got
            .arena
            .iter()
            .zip(&expected.arena)
            .position(|(a, b)| a != b)
        {
            panic!(
                "{label} case {i} arena[{b}] = {} expected {}",
                got.arena[b], expected.arena[b]
            );
        }
        hvx_vmem::check(case, expected, base, HexagonIsa::V68, label);
    }
}
