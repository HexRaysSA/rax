//! Absolute, extended addressing, atomic and splice cases.

use super::*;

#[test]
fn diff_pred_load_abs() {
    // Predicated absolute loads (`if ([!]Pv[.new]) Rd=memX(##addr)`,
    // L4_ploadr*_abs). The address is a constant-extended literal baked to a
    // width-aligned arena slot. p0 drives plain forms; the producer sets p1.new.
    let (bin, arena_addr) = match oracle_mem() {
        Some(x) => x,
        None => {
            oracle_wire::unavailable(&format!(
                "[hexagon_mem_diff] pred_load_abs: toolchain unavailable"
            ));
            return;
        }
    };
    let a_b = arena_addr + 5;
    let a_h = arena_addr + 10;
    let a_w = arena_addr + 16;
    let a_d = arena_addr + 24;
    let asms = vec![
        format!("{{ if (p0) r0 = memb(##0x{a_b:x}) }}"),
        format!("{{ if (!p0) r0 = memub(##0x{a_b:x}) }}"),
        format!("{{ if (p0) r0 = memh(##0x{a_h:x}) }}"),
        format!("{{ if (!p0) r0 = memuh(##0x{a_h:x}) }}"),
        format!("{{ if (p0) r0 = memw(##0x{a_w:x}) }}"),
        format!("{{ if (!p0) r0 = memw(##0x{a_w:x}) }}"),
        format!("{{ if (p0) r1:0 = memd(##0x{a_d:x}) }}"),
        format!("{{ if (!p0) r1:0 = memd(##0x{a_d:x}) }}"),
        format!("{{ p1 = cmp.eq(r2,r2); if (p1.new) r0 = memb(##0x{a_b:x}) }}"),
        format!("{{ p1 = cmp.eq(r2,r3); if (!p1.new) r0 = memw(##0x{a_w:x}) }}"),
    ];
    let labels = [
        "ploadrbt_abs",
        "ploadrubf_abs",
        "ploadrht_abs",
        "ploadruhf_abs",
        "ploadrit_abs",
        "ploadrif_abs",
        "ploadrdt_abs",
        "ploadrdf_abs",
        "ploadrbtnew_abs",
        "ploadrifnew_abs",
    ];
    run_abs_batch(&bin, arena_addr, &asms, &labels, 0x7202);
}

/// Run a batch of absolute-addressed packets (address baked into the asm) over
/// random states/arenas, comparing all GPRs + arena vs the oracle. Used by the
/// abs / ap / ur tests where the effective address is a runtime arena literal.
fn run_abs_batch(bin: &PathBuf, arena_addr: u32, asms: &[String], labels: &[&str], seed: u64) {
    let words_per =
        assemble(asms).unwrap_or_else(|| panic!("[hexagon_mem_diff] abs_batch: assembly failed"));
    let mut rng = Rng::new(seed);
    let mut batch = Vec::new();
    let mut lbl = Vec::new();
    for (i, words) in words_per.iter().enumerate() {
        for _ in 0..16 {
            let mut st = [0u32; ST_WORDS];
            for r in 0..NREG {
                st[r] = rng.next() as u32;
            }
            st[I_USR] = 0;
            let mut pred = 0u32;
            for k in 0..4 {
                if rng.next() & 1 == 1 {
                    pred |= 0xffu32 << (8 * k);
                }
            }
            st[I_PRED] = pred;
            // Index register for the _ur forms: small in-range element offset.
            st[6] = (rng.next() % 8) as u32;
            let mut arena = [0u8; ARENA];
            for b in arena.iter_mut() {
                *b = rng.next() as u8;
            }
            lbl.push(labels[i]);
            batch.push(Case {
                words: words.clone(),
                st,
                arena,
            });
        }
    }
    let outs = run_oracle(bin, &batch);
    let mut mismatches = Vec::new();
    for (i, c) in batch.iter().enumerate() {
        let rax = match run_rax(&c.words, c, arena_addr) {
            Some(r) => r,
            None => {
                mismatches.push(format!("[{}] rax rejected", lbl[i]));
                continue;
            }
        };
        let mut diffs = Vec::new();
        for r in 0..NREG {
            if rax.st[r] != outs[i].st[r] {
                diffs.push(format!("r{r}:rax={:#x},hw={:#x}", rax.st[r], outs[i].st[r]));
            }
        }
        if rax.arena != outs[i].arena {
            let j = (0..ARENA)
                .find(|&j| rax.arena[j] != outs[i].arena[j])
                .unwrap();
            diffs.push(format!(
                "arena[{j}]:rax={:#x},hw={:#x}",
                rax.arena[j], outs[i].arena[j]
            ));
        }
        if !diffs.is_empty() {
            mismatches.push(format!("[{}] {}", lbl[i], diffs.join(" ")));
        }
    }
    if !mismatches.is_empty() {
        eprintln!("\n==== abs_batch: {} mismatches ====", mismatches.len());
        for m in mismatches.iter().take(25) {
            eprintln!("  {m}");
        }
        panic!("abs_batch: {} divergences vs oracle", mismatches.len());
    }
}

#[test]
fn diff_loadalign() {
    // LOADALIGN (`Ryy = memX_fifo(...)`): read-modify register PAIR. The loaded
    // byte/half is shifted into the TOP of Ryy as the rest shifts right. Covers
    // byte (shift 8) and half (shift 16) across io / pi / pr / pbr / pci / pcr.
    // Ryy = r1:0 is part of the random input, so its prior contents are
    // exercised (and the shift-in is verified bit-exactly vs the oracle).
    // io and pi forms (base r4 inside the arena).
    run_custom(
        "loadalign_io_pi",
        &[
            ("alignb_io", "{ r1:0 = memb_fifo(r4+#1) }"),
            ("alignh_io", "{ r1:0 = memh_fifo(r4+#2) }"),
            ("alignb_io0", "{ r1:0 = memb_fifo(r4+#0) }"),
            ("alignb_pi", "{ r1:0 = memb_fifo(r4++#1) }"),
            ("alignh_pi", "{ r1:0 = memh_fifo(r4++#2) }"),
            ("alignb_pin", "{ r1:0 = memb_fifo(r4++#-1) }"),
        ],
        16,
        0x7203,
        |_, arena, st, _| {
            st[4] = arena + BASE_OFF;
        },
    );
    // pr / pbr (register / bit-reverse post-increment).
    run_custom(
        "loadalign_pr_pbr",
        &[
            ("alignb_pr", "{ r1:0 = memb_fifo(r4++m0) }"),
            ("alignh_pr", "{ r1:0 = memh_fifo(r4++m1) }"),
        ],
        16,
        0x7204,
        |rng, arena, st, _| {
            st[4] = arena + BASE_OFF;
            st[I_M0] = ((rng.next() % 17) as i32 - 8) as u32;
            st[I_M1] = ((rng.next() % 17) as i32 - 8) as u32;
        },
    );
    run_custom(
        "loadalign_pbr",
        &[
            ("alignb_pbr", "{ r1:0 = memb_fifo(r4++m0:brev) }"),
            ("alignh_pbr", "{ r1:0 = memh_fifo(r4++m1:brev) }"),
        ],
        16,
        0x7205,
        |rng, arena, st, _| {
            let off = ((rng.next() % 31) * 8) as u32;
            st[4] = brev16(arena + off);
            st[I_M0] = ((rng.next() % 9) as i32 - 4) as u32;
            st[I_M1] = ((rng.next() % 9) as i32 - 4) as u32;
        },
    );
    // pci / pcr (circular).
    run_custom(
        "loadalign_circ",
        &[
            ("alignb_pci", "{ r1:0 = memb_fifo(r4++#1:circ(m0)) }"),
            ("alignh_pci", "{ r1:0 = memh_fifo(r4++#2:circ(m1)) }"),
            ("alignb_pcr", "{ r1:0 = memb_fifo(r4++I:circ(m0)) }"),
            ("alignh_pcr", "{ r1:0 = memh_fifo(r4++I:circ(m1)) }"),
        ],
        16,
        0x7206,
        |rng, arena, st, _| {
            let length = 16 + ((rng.next() % 15) * 8) as u32;
            let i_field = ((rng.next() % 5) as i32 - 2) as u32 & 0x7ff;
            let m = circ_m(length) | (((i_field >> 7) & 0xf) << 28) | ((i_field & 0x7f) << 17);
            st[4] = arena;
            st[I_CS0] = arena;
            st[I_CS1] = arena;
            st[I_M0] = m;
            st[I_M1] = m;
        },
    );
}

#[test]
fn diff_load_bsw_bzw() {
    // BSW (membh, sign-extend byte->halfword unpack) and BZW (memubh,
    // zero-extend). bsw2/bzw2 load 2 bytes into a 32-bit Rd; bsw4/bzw4 load 4
    // bytes into the Rdd pair. Covers io / pi / pr / pbr / pci / pcr.
    run_custom(
        "bsw_bzw_io_pi",
        &[
            ("bsw2_io", "{ r0 = membh(r4+#0) }"),
            ("bzw2_io", "{ r0 = memubh(r4+#0) }"),
            ("bsw4_io", "{ r1:0 = membh(r4+#0) }"),
            ("bzw4_io", "{ r1:0 = memubh(r4+#0) }"),
            ("bsw2_pi", "{ r0 = membh(r4++#2) }"),
            ("bzw2_pi", "{ r0 = memubh(r4++#2) }"),
            ("bsw4_pi", "{ r1:0 = membh(r4++#4) }"),
            ("bzw4_pi", "{ r1:0 = memubh(r4++#4) }"),
        ],
        16,
        0x7207,
        |_, arena, st, _| {
            st[4] = arena + BASE_OFF;
        },
    );
    run_custom(
        "bsw_bzw_pr_pbr",
        &[
            ("bsw2_pr", "{ r0 = membh(r4++m0) }"),
            ("bzw4_pr", "{ r1:0 = memubh(r4++m1) }"),
        ],
        16,
        0x7208,
        |rng, arena, st, _| {
            st[4] = arena + BASE_OFF;
            st[I_M0] = ((rng.next() % 17) as i32 - 8) as u32;
            st[I_M1] = ((rng.next() % 17) as i32 - 8) as u32;
        },
    );
    run_custom(
        "bsw_bzw_pbr",
        &[
            ("bsw2_pbr", "{ r0 = membh(r4++m0:brev) }"),
            ("bzw4_pbr", "{ r1:0 = memubh(r4++m1:brev) }"),
        ],
        16,
        0x7209,
        |rng, arena, st, _| {
            let off = ((rng.next() % 31) * 8) as u32;
            st[4] = brev16(arena + off);
            st[I_M0] = ((rng.next() % 9) as i32 - 4) as u32;
            st[I_M1] = ((rng.next() % 9) as i32 - 4) as u32;
        },
    );
    run_custom(
        "bsw_bzw_circ",
        &[
            ("bsw2_pci", "{ r0 = membh(r4++#2:circ(m0)) }"),
            ("bzw4_pci", "{ r1:0 = memubh(r4++#4:circ(m1)) }"),
            ("bsw2_pcr", "{ r0 = membh(r4++I:circ(m0)) }"),
            ("bzw4_pcr", "{ r1:0 = memubh(r4++I:circ(m1)) }"),
        ],
        16,
        0x720a,
        |rng, arena, st, _| {
            let length = 32 + ((rng.next() % 13) * 8) as u32;
            let i_field = ((rng.next() % 5) as i32 - 2) as u32 & 0x7ff;
            let m = circ_m(length) | (((i_field >> 7) & 0xf) << 28) | ((i_field & 0x7f) << 17);
            st[4] = arena;
            st[I_CS0] = arena;
            st[I_CS1] = arena;
            st[I_M0] = m;
            st[I_M1] = m;
        },
    );
}

#[test]
fn diff_load_l4modes() {
    // L4 absolute-set (`_ap`: Re=##abs, also WRITES Re) and scaled-index-abs
    // (`_ur`: ##abs + Ru<<#u2) addressing across base / loadalign / bsw / bzw.
    // Addresses are baked to arena slots; the harness checks all GPRs so the
    // _ap address-register write (r3) is verified too.
    let (bin, arena_addr) = match oracle_mem() {
        Some(x) => x,
        None => {
            oracle_wire::unavailable(&format!(
                "[hexagon_mem_diff] load_l4modes: toolchain unavailable"
            ));
            return;
        }
    };
    let a_b = arena_addr + 8;
    let a_w = arena_addr + 16;
    let a_d = arena_addr + 24;
    // _ur: EA = ##abs + r6<<#shift; r6 in [0,7]. Use a base low in the arena.
    let u = arena_addr;
    let asms = vec![
        // base loads, _ap (writes r3).
        format!("{{ r0 = memb(r3=##0x{a_b:x}) }}"),
        format!("{{ r0 = memub(r3=##0x{a_b:x}) }}"),
        format!("{{ r0 = memh(r3=##0x{a_w:x}) }}"),
        format!("{{ r0 = memw(r3=##0x{a_w:x}) }}"),
        format!("{{ r1:0 = memd(r3=##0x{a_d:x}) }}"),
        // base loads, _ur (scaled index r6).
        format!("{{ r0 = memb(r6<<#0+##0x{u:x}) }}"),
        format!("{{ r0 = memh(r6<<#1+##0x{u:x}) }}"),
        format!("{{ r0 = memw(r6<<#2+##0x{u:x}) }}"),
        format!("{{ r1:0 = memd(r6<<#3+##0x{u:x}) }}"),
        // loadalign _ap / _ur.
        format!("{{ r1:0 = memb_fifo(r3=##0x{a_b:x}) }}"),
        format!("{{ r1:0 = memh_fifo(r3=##0x{a_w:x}) }}"),
        format!("{{ r1:0 = memb_fifo(r6<<#0+##0x{u:x}) }}"),
        format!("{{ r1:0 = memh_fifo(r6<<#1+##0x{u:x}) }}"),
        // bsw / bzw _ap / _ur.
        format!("{{ r0 = membh(r3=##0x{a_w:x}) }}"),
        format!("{{ r0 = memubh(r3=##0x{a_w:x}) }}"),
        format!("{{ r1:0 = membh(r3=##0x{a_d:x}) }}"),
        format!("{{ r1:0 = memubh(r3=##0x{a_d:x}) }}"),
        format!("{{ r0 = membh(r6<<#1+##0x{u:x}) }}"),
        format!("{{ r0 = memubh(r6<<#1+##0x{u:x}) }}"),
        format!("{{ r1:0 = membh(r6<<#2+##0x{u:x}) }}"),
        format!("{{ r1:0 = memubh(r6<<#2+##0x{u:x}) }}"),
    ];
    let labels = [
        "loadrb_ap",
        "loadrub_ap",
        "loadrh_ap",
        "loadri_ap",
        "loadrd_ap",
        "loadrb_ur",
        "loadrh_ur",
        "loadri_ur",
        "loadrd_ur",
        "alignb_ap",
        "alignh_ap",
        "alignb_ur",
        "alignh_ur",
        "bsw2_ap",
        "bzw2_ap",
        "bsw4_ap",
        "bzw4_ap",
        "bsw2_ur",
        "bzw2_ur",
        "bsw4_ur",
        "bzw4_ur",
    ];
    run_abs_batch(&bin, arena_addr, &asms, &labels, 0x720b);
}

#[test]
fn diff_load_atomic() {
    // Atomic loads: load-locked sets a reservation, load-acquire is an ordering
    // barrier; in single-thread user mode both are PLAIN word/dword loads with
    // no register/memory side effects beyond the loaded value. Verify the value.
    run_custom(
        "load_atomic",
        &[
            ("loadw_locked", "{ r0 = memw_locked(r4) }"),
            ("loadd_locked", "{ r1:0 = memd_locked(r4) }"),
            ("loadw_aq", "{ r0 = memw_aq(r4) }"),
            ("loadd_aq", "{ r1:0 = memd_aq(r4) }"),
        ],
        12,
        0x720c,
        |_, arena, st, _| {
            st[4] = arena + BASE_OFF;
        },
    );
}

/// Run a family whose asm contains constant-extended *runtime* arena addresses
/// (built by `make_asms` from the resolved `arena_addr`). `fixup` post-processes
/// each random input state (e.g. to clamp an index register into the arena).
/// Compares all GPRs, USR, predicates, and the arena. Used by `_ap`/`_ur`/gp
/// store families that must bake the live arena address into the literal.
fn run_baked(
    name: &str,
    n: usize,
    seed: u64,
    make_asms: impl Fn(u32) -> Vec<(String, String)>,
    fixup: impl Fn(&mut Rng, u32, &mut [u32; ST_WORDS]),
) {
    let (bin, arena_addr) = match oracle_mem() {
        Some(x) => x,
        None => {
            oracle_wire::unavailable(&format!("[hexagon_mem_diff] {name}: toolchain unavailable"));
            return;
        }
    };
    let cases = make_asms(arena_addr);
    let asms: Vec<String> = cases.iter().map(|(_, a)| a.clone()).collect();
    let words_per =
        assemble(&asms).unwrap_or_else(|| panic!("[hexagon_mem_diff] {name}: assembly failed"));
    let mut rng = Rng::new(seed);
    let mut labels = Vec::new();
    let mut batch = Vec::new();
    for ((label, _), words) in cases.iter().zip(words_per.iter()) {
        for _ in 0..n {
            let mut st = [0u32; ST_WORDS];
            for r in 0..NREG {
                st[r] = rng.next() as u32;
            }
            st[I_USR] = 0;
            let mut pred = 0u32;
            for k in 0..4 {
                if rng.next() & 1 == 1 {
                    pred |= 0xffu32 << (8 * k);
                }
            }
            st[I_PRED] = pred;
            let mut arena = [0u8; ARENA];
            for b in arena.iter_mut() {
                *b = rng.next() as u8;
            }
            fixup(&mut rng, arena_addr, &mut st);
            labels.push(label.clone());
            batch.push(Case {
                words: words.clone(),
                st,
                arena,
            });
        }
    }
    let outs = run_oracle(&bin, &batch);
    let mut mismatches = Vec::new();
    for (i, c) in batch.iter().enumerate() {
        let rax = match run_rax(&c.words, c, arena_addr) {
            Some(r) => r,
            None => {
                mismatches.push(format!("[{}] rax rejected", labels[i]));
                continue;
            }
        };
        let mut diffs = Vec::new();
        for r in 0..NREG {
            if rax.st[r] != outs[i].st[r] {
                diffs.push(format!("r{r}:rax={:#x},hw={:#x}", rax.st[r], outs[i].st[r]));
            }
        }
        if rax.st[I_USR] != outs[i].st[I_USR] {
            diffs.push(format!(
                "USR:rax={:#x},hw={:#x}",
                rax.st[I_USR], outs[i].st[I_USR]
            ));
        }
        if rax.st[I_PRED] != outs[i].st[I_PRED] {
            diffs.push(format!(
                "P:rax={:#x},hw={:#x}",
                rax.st[I_PRED], outs[i].st[I_PRED]
            ));
        }
        if rax.arena != outs[i].arena {
            let j = (0..ARENA)
                .find(|&j| rax.arena[j] != outs[i].arena[j])
                .unwrap();
            diffs.push(format!(
                "arena[{j}]:rax={:#x},hw={:#x}",
                rax.arena[j], outs[i].arena[j]
            ));
        }
        if !diffs.is_empty() {
            mismatches.push(format!("[{}] {}", labels[i], diffs.join(" ")));
        }
    }
    if !mismatches.is_empty() {
        eprintln!("\n==== {name}: {} mismatches ====", mismatches.len());
        for m in mismatches.iter().take(25) {
            eprintln!("  {m}");
        }
        panic!("{name}: {} memory divergences vs oracle", mismatches.len());
    }
}

#[test]
fn diff_store_l4modes() {
    // S4 base register-offset (`_rr`: Rs+Ru<<#u2), absolute-set (`_ap`: Re=##abs,
    // also WRITES Re), and scaled-index-abs (`_ur`: ##abs+Ru<<#u2) stores, in
    // b/h/i/d/f widths plus the new-value (`new`) forms. The `_rr` forms use a
    // register base (r4=arena); `_ap`/`_ur` bake the live arena address. The
    // harness checks all GPRs, so the `_ap` address-register (r6) write and the
    // post-increment-free index are verified too.

    // `_rr`: base r4 = arena, index r6 in [0,7] elements (shift<=3 stays in arena).
    run_custom(
        "store_rr",
        &[
            ("storerb_rr", "{ memb(r4+r6<<#0) = r5 }"),
            ("storerh_rr", "{ memh(r4+r6<<#1) = r5 }"),
            ("storeri_rr", "{ memw(r4+r6<<#2) = r5 }"),
            ("storerd_rr", "{ memd(r4+r6<<#3) = r5:4 }"),
            ("storerf_rr", "{ memh(r4+r6<<#1) = r5.h }"),
            (
                "storerbnew_rr",
                "{ r5 = add(r2,r3); memb(r4+r6<<#0) = r5.new }",
            ),
            (
                "storerhnew_rr",
                "{ r5 = or(r2,r3); memh(r4+r6<<#1) = r5.new }",
            ),
            (
                "storerinew_rr",
                "{ r5 = xor(r2,r3); memw(r4+r6<<#2) = r5.new }",
            ),
        ],
        16,
        0x7301,
        |rng, arena, st, _| {
            st[4] = arena;
            st[6] = (rng.next() % 8) as u32;
        },
    );

    // `_ap` / `_ur`: bake live arena addresses (word/dword aligned per width).
    run_baked(
        "store_l4_apur",
        16,
        0x7302,
        |arena_addr| {
            let a_b = arena_addr + 8;
            let a_w = arena_addr + 16;
            let a_d = arena_addr + 24;
            let u = arena_addr; // _ur base; r6<<#shift stays in-arena (r6 small).
            vec![
                // _ap base stores (write r6 = abs address).
                (
                    "storerb_ap".into(),
                    format!("{{ memb(r6=##0x{a_b:x}) = r5 }}"),
                ),
                (
                    "storerh_ap".into(),
                    format!("{{ memh(r6=##0x{a_w:x}) = r5 }}"),
                ),
                (
                    "storeri_ap".into(),
                    format!("{{ memw(r6=##0x{a_w:x}) = r5 }}"),
                ),
                (
                    "storerd_ap".into(),
                    format!("{{ memd(r6=##0x{a_d:x}) = r5:4 }}"),
                ),
                (
                    "storerf_ap".into(),
                    format!("{{ memh(r6=##0x{a_w:x}) = r5.h }}"),
                ),
                (
                    "storerbnew_ap".into(),
                    format!("{{ r5 = add(r2,r3); memb(r6=##0x{a_b:x}) = r5.new }}"),
                ),
                (
                    "storerhnew_ap".into(),
                    format!("{{ r5 = or(r2,r3); memh(r6=##0x{a_w:x}) = r5.new }}"),
                ),
                (
                    "storerinew_ap".into(),
                    format!("{{ r5 = xor(r2,r3); memw(r6=##0x{a_w:x}) = r5.new }}"),
                ),
                // _ur scaled-index-abs stores (r7 small index, shift = access size).
                (
                    "storerb_ur".into(),
                    format!("{{ memb(r7<<#0+##0x{u:x}) = r5 }}"),
                ),
                (
                    "storerh_ur".into(),
                    format!("{{ memh(r7<<#1+##0x{u:x}) = r5 }}"),
                ),
                (
                    "storeri_ur".into(),
                    format!("{{ memw(r7<<#2+##0x{u:x}) = r5 }}"),
                ),
                (
                    "storerd_ur".into(),
                    format!("{{ memd(r7<<#3+##0x{u:x}) = r5:4 }}"),
                ),
                (
                    "storerf_ur".into(),
                    format!("{{ memh(r7<<#1+##0x{u:x}) = r5.h }}"),
                ),
                (
                    "storerbnew_ur".into(),
                    format!("{{ r5 = add(r2,r3); memb(r7<<#0+##0x{u:x}) = r5.new }}"),
                ),
                (
                    "storerhnew_ur".into(),
                    format!("{{ r5 = or(r2,r3); memh(r7<<#1+##0x{u:x}) = r5.new }}"),
                ),
                (
                    "storerinew_ur".into(),
                    format!("{{ r5 = xor(r2,r3); memw(r7<<#2+##0x{u:x}) = r5.new }}"),
                ),
            ]
        },
        |rng, _arena, st| {
            // `_ur` index r7 in [0,7] elements keeps `##abs + r7<<#shift` in-arena.
            st[7] = (rng.next() % 8) as u32;
        },
    );
}

#[test]
fn diff_storerf_modes() {
    // S2 high-half store `memh(...)=Rt.h` (stores Rt[31:16]) in all base/post-inc
    // address modes: io, pi, pr, pbr, pci, pcr. Register/brev/circular forms need
    // the M0/M1/CS0/CS1 seeding `run_custom` provides; base r4 points at arena.
    // pbr (bit-reverse): Rx = brev(target) so the effective address lands
    // in-arena. M1 holds a small post-increment.
    run_custom(
        "storerf_pbr",
        &[("storerf_pbr", "{ memh(r4++m1:brev) = r5.h }")],
        16,
        0x7303,
        |rng, arena, st, _| {
            let off = ((rng.next() % 31) * 8) as u32;
            st[4] = brev16(arena + off);
            st[I_M1] = ((rng.next() % 9) as i32 - 4) as u32;
        },
    );
    // io / pi / pr use a plain in-arena base; the M register holds a small raw
    // byte post-increment for pr.
    run_custom(
        "storerf_base",
        &[
            ("storerf_io", "{ memh(r4+#2) = r5.h }"),
            ("storerf_io0", "{ memh(r4+#0) = r5.h }"),
            ("storerf_pi", "{ memh(r4++#2) = r5.h }"),
            ("storerf_pin", "{ memh(r4++#-2) = r5.h }"),
            ("storerf_pr", "{ memh(r4++m0) = r5.h }"),
        ],
        16,
        0x7304,
        |rng, arena, st, _| {
            st[4] = arena + BASE_OFF;
            st[I_M0] = ((rng.next() % 17) as i32 - 8) as u32;
        },
    );
    // pci / pcr (circular): CS base = arena, M holds K=0 + a buffer length (and,
    // for pcr, a small signed I field). Rx starts at the buffer base.
    run_custom(
        "storerf_circ",
        &[
            ("storerf_pci", "{ memh(r4++#2:circ(m0)) = r5.h }"),
            ("storerf_pcin", "{ memh(r4++#-2:circ(m0)) = r5.h }"),
            ("storerf_pcr", "{ memh(r4++I:circ(m1)) = r5.h }"),
        ],
        16,
        0x7305,
        |rng, arena, st, _| {
            let length = 16 + ((rng.next() % 15) * 8) as u32;
            st[4] = arena;
            st[I_CS0] = arena;
            st[I_CS1] = arena;
            let i_field = ((rng.next() % 5) as i32 - 2) as u32 & 0x7ff;
            st[I_M0] = circ_m(length);
            st[I_M1] = circ_m(length) | (((i_field >> 7) & 0xf) << 28) | ((i_field & 0x7f) << 17);
        },
    );
}

#[test]
fn diff_store_gp() {
    // GP-relative stores: storerfgp (high-half) and the new-value gp stores
    // (storer{b,h,i}newgp). The base is GP (C11). The immediate is GP-relative
    // and constant-extended; with no extender it is scaled by the access size.
    // We exercise the non-extended (GP+scaled #u16) form: base GP -> arena.
    run_custom(
        "store_gp",
        &[
            ("storerfgp", "{ memh(gp+#2) = r5.h }"),
            ("storerfgp0", "{ memh(gp+#0) = r5.h }"),
            ("storerbnewgp", "{ r5 = add(r2,r3); memb(gp+#1) = r5.new }"),
            ("storerhnewgp", "{ r5 = or(r2,r3); memh(gp+#2) = r5.new }"),
            ("storerinewgp", "{ r5 = xor(r2,r3); memw(gp+#4) = r5.new }"),
        ],
        16,
        0x7401,
        |_, arena, st, _| {
            st[I_GP] = arena + BASE_OFF;
        },
    );
    // Extended GP-relative store forms: `memX(##addr)` assembles to the gp-store
    // opcodes (storerfgp / storer*newgp) with a constant extender that supplies
    // the full byte address (GP unused). Bake the live arena address. Covers the
    // high-half (storerfgp) and new-value gp stores in their extended form.
    run_baked(
        "store_gp_ext",
        16,
        0x7402,
        |arena_addr| {
            let a_b = arena_addr + 5;
            let a_h = arena_addr + 10;
            let a_w = arena_addr + 16;
            vec![
                (
                    "storerfgp_ext".into(),
                    format!("{{ memh(##0x{a_h:x}) = r5.h }}"),
                ),
                (
                    "storerbnewgp_ext".into(),
                    format!("{{ r5 = add(r2,r3); memb(##0x{a_b:x}) = r5.new }}"),
                ),
                (
                    "storerhnewgp_ext".into(),
                    format!("{{ r5 = or(r2,r3); memh(##0x{a_h:x}) = r5.new }}"),
                ),
                (
                    "storerinewgp_ext".into(),
                    format!("{{ r5 = xor(r2,r3); memw(##0x{a_w:x}) = r5.new }}"),
                ),
            ]
        },
        |_, _, _| {},
    );
}

#[path = "../../../support/hexagon_memory.rs"]
mod locked_fixture;

pub(super) fn check_lifted_memory(case: &Case, reference: &Out, base: u32, label: &str) {
    check_lifted_isa(case, reference, base, label, HexagonIsa::V68);
}

pub(super) fn check_lifted_isa(
    case: &Case,
    reference: &Out,
    base: u32,
    label: &str,
    isa: HexagonIsa,
) {
    use rax::smir::ir::context::ArchRegState;
    use rax::smir::ir::memory::SmirMemory;
    use rax::smir::optimize::OptLevel;
    use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};

    let mut regs = HexagonRegisters::default();
    regs.r.copy_from_slice(&case.st[..NREG]);
    regs.p = case.st[I_PRED].to_le_bytes();
    regs.c[8] = case.st[I_USR];
    regs.set_pc(CODE_ADDR);
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let function = locked_fixture::function_for_isa(&case.words, level, isa);
        let mut ctx = locked_fixture::context(&regs);
        let mut memory = FlatMemory::with_base(u64::from(base), ARENA);
        memory.load(0, &case.arena);
        let result = SmirInterpreter::new().execute_block(
            &mut ctx,
            &mut memory,
            function.entry_block().unwrap(),
        );
        assert!(
            matches!(result, BlockResult::Exit(ExitReason::Halt)),
            "{label} {level:?} {result:?}"
        );
        let ArchRegState::Hexagon(state) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(state.r, &reference.st[..NREG], "{label} {level:?}");
        assert_eq!(
            state.p,
            reference.st[I_PRED].to_le_bytes(),
            "{label} {level:?}"
        );
        assert_eq!(state.usr, reference.st[I_USR], "{label} {level:?}");
        let mut bytes = [0; ARENA];
        memory.read(u64::from(base), &mut bytes).unwrap();
        assert_eq!(bytes, reference.arena, "{label} {level:?}");
    }
}

#[test]
fn diff_store_cond() {
    // Store-conditional (`memw_locked(Rs,Pd)=Rt`, `memd_locked(Rs,Pd)=Rtt`) and
    // store-release (`memX_rl(Rs):at/:st`). A bare store-conditional FAILS on
    // hardware/qemu (no reservation): the store is skipped and Pd is cleared. A
    // store-conditional that follows a matching load-locked SUCCEEDS — the store
    // happens and Pd is set TRUE (0xff). To exercise the success path we run a
    // `memX_locked(Rs)` LOAD packet immediately before the SC packet (two packets
    // concatenated into one test sequence; the oracle's testslot and rax both run
    // them in order). The release stores are plain stores (no reservation). Base
    // r4 = arena; the LL loads into a scratch pair (r9:8).
    let (bin, arena_addr) = match oracle_mem() {
        Some(x) => x,
        None => {
            oracle_wire::unavailable(&format!(
                "[hexagon_mem_diff] store_cond: toolchain unavailable"
            ));
            return;
        }
    };
    // Each entry: (label, optional LL setup packet, the test packet). The setup
    // packet (if any) runs first; its words are prepended to the sequence.
    let cases: &[(&str, &str, &str)] = &[
        (
            "storew_locked",
            "{ r9 = memw_locked(r4) }",
            "{ memw_locked(r4,p0) = r5 }",
        ),
        (
            "stored_locked",
            "{ r9:8 = memd_locked(r4) }",
            "{ memd_locked(r4,p1) = r5:4 }",
        ),
        (
            "storew_locked_p2",
            "{ r9 = memw_locked(r4) }",
            "{ memw_locked(r4,p2) = r5 }",
        ),
        (
            "stored_locked_p3",
            "{ r9:8 = memd_locked(r4) }",
            "{ memd_locked(r4,p3) = r5:4 }",
        ),
        // A companion ALU reads and writes packet-old inputs. Updating
        // the base during LL makes the following SC use another address.
        (
            "word_companions",
            "{ r6=add(r7,r8); r9=memw_locked(r4) }",
            "{ r5=#7; memw_locked(r4,p1)=r5 }",
        ),
        (
            "double_companions",
            "{ r6=add(r7,r8); r9:8=memd_locked(r4) }",
            "{ r5=#7; memd_locked(r4,p1)=r5:4 }",
        ),
        (
            "word_changed_address",
            "{ r4=add(r4,#8); r9=memw_locked(r4) }",
            "{ memw_locked(r4,p0)=r5 }",
        ),
        (
            "double_changed_address",
            "{ r4=add(r4,#8); r9:8=memd_locked(r4) }",
            "{ memd_locked(r4,p3)=r5:4 }",
        ),
        // Bare SC (no LL): fails on the oracle, Pd cleared, no store. rax must
        // model the reservation so it agrees (no store, Pd=0).
        ("storew_locked_bare", "", "{ memw_locked(r4,p0) = r5 }"),
        ("stored_locked_bare", "", "{ memd_locked(r4,p1) = r5:4 }"),
        // Release stores: plain word/dword stores (no reservation needed).
        ("storew_rl_at", "", "{ memw_rl(r4):at = r5 }"),
        ("storew_rl_st", "", "{ memw_rl(r4):st = r5 }"),
        ("stored_rl_at", "", "{ memd_rl(r4):at = r5:4 }"),
        ("stored_rl_st", "", "{ memd_rl(r4):st = r5:4 }"),
    ];
    // Assemble the setup + test packets (one llvm-mc invocation each).
    let mut asms: Vec<String> = Vec::new();
    for (_, pre, test) in cases {
        if !pre.is_empty() {
            asms.push((*pre).to_string());
        }
        asms.push((*test).to_string());
    }
    let words_per =
        assemble(&asms).unwrap_or_else(|| panic!("[hexagon_mem_diff] store_cond: assembly failed"));
    // Re-split the flat word list back into per-case sequences (pre ++ test).
    let mut seqs: Vec<(&str, Vec<u32>)> = Vec::new();
    let mut idx = 0;
    for (label, pre, _) in cases {
        let mut seq = Vec::new();
        if !pre.is_empty() {
            seq.extend_from_slice(&words_per[idx]);
            idx += 1;
        }
        seq.extend_from_slice(&words_per[idx]);
        idx += 1;
        seqs.push((label, seq));
    }
    let mut rng = Rng::new(0x7307);
    let mut labels = Vec::new();
    let mut batch = Vec::new();
    for (label, seq) in &seqs {
        for _ in 0..16 {
            let mut st = [0u32; ST_WORDS];
            for r in 0..NREG {
                st[r] = rng.next() as u32;
            }
            st[I_USR] = 0;
            let mut pred = 0u32;
            for k in 0..4 {
                if rng.next() & 1 == 1 {
                    pred |= 0xffu32 << (8 * k);
                }
            }
            st[I_PRED] = pred;
            st[4] = arena_addr + BASE_OFF;
            let mut arena = [0u8; ARENA];
            for b in arena.iter_mut() {
                *b = rng.next() as u8;
            }
            labels.push(*label);
            batch.push(Case {
                words: seq.clone(),
                st,
                arena,
            });
        }
    }
    let outs = run_oracle(&bin, &batch);
    assert_eq!(batch.len(), 14 * 16);
    assert_eq!(outs.len(), batch.len());
    for (index, case) in batch.iter().enumerate() {
        check_lifted_memory(case, &outs[index], arena_addr, labels[index]);
    }
    let mut mismatches = Vec::new();
    for (i, c) in batch.iter().enumerate() {
        let rax = match run_rax(&c.words, c, arena_addr) {
            Some(r) => r,
            None => {
                mismatches.push(format!("[{}] rax rejected", labels[i]));
                continue;
            }
        };
        let mut diffs = Vec::new();
        for r in 0..NREG {
            if rax.st[r] != outs[i].st[r] {
                diffs.push(format!("r{r}:rax={:#x},hw={:#x}", rax.st[r], outs[i].st[r]));
            }
        }
        if rax.st[I_PRED] != outs[i].st[I_PRED] {
            diffs.push(format!(
                "P:rax={:#x},hw={:#x}",
                rax.st[I_PRED], outs[i].st[I_PRED]
            ));
        }
        if rax.arena != outs[i].arena {
            let j = (0..ARENA)
                .find(|&j| rax.arena[j] != outs[i].arena[j])
                .unwrap();
            diffs.push(format!(
                "arena[{j}]:rax={:#x},hw={:#x}",
                rax.arena[j], outs[i].arena[j]
            ));
        }
        if !diffs.is_empty() {
            mismatches.push(format!("[{}] {}", labels[i], diffs.join(" ")));
        }
    }
    if !mismatches.is_empty() {
        eprintln!("\n==== store_cond: {} mismatches ====", mismatches.len());
        for m in mismatches.iter().take(25) {
            eprintln!("  {m}");
        }
        panic!(
            "store_cond: {} memory divergences vs oracle",
            mismatches.len()
        );
    }
}

#[test]
fn diff_vsplice() {
    // Vector byte splice (`Rdd=vspliceb(Rss,Rtt,#u3|Pu)`): low N bytes from Rss,
    // high (8-N) bytes from Rtt. A pure register-pair op (no memory). The harness
    // checks all GPRs, so the Rdd pair write is verified. N spans 0..=7 via the
    // immediate; the Pu form reads p0..p3 from the random state.
    run_custom(
        "vsplice",
        &[
            ("vsplice_i0", "{ r1:0 = vspliceb(r5:4,r7:6,#0) }"),
            ("vsplice_i1", "{ r1:0 = vspliceb(r5:4,r7:6,#1) }"),
            ("vsplice_i3", "{ r1:0 = vspliceb(r5:4,r7:6,#3) }"),
            ("vsplice_i4", "{ r1:0 = vspliceb(r5:4,r7:6,#4) }"),
            ("vsplice_i7", "{ r1:0 = vspliceb(r5:4,r7:6,#7) }"),
            ("vsplice_p0", "{ r1:0 = vspliceb(r5:4,r7:6,p0) }"),
            ("vsplice_p1", "{ r1:0 = vspliceb(r5:4,r7:6,p1) }"),
            ("vsplice_p2", "{ r3:2 = vspliceb(r5:4,r7:6,p2) }"),
            ("vsplice_p3", "{ r9:8 = vspliceb(r5:4,r7:6,p3) }"),
        ],
        16,
        0x7308,
        |rng, _arena, st, _| {
            // Predicates carry arbitrary low-3-bit splice counts for the Pu form.
            let mut pred = 0u32;
            for k in 0..4 {
                pred |= ((rng.next() & 0xff) as u32) << (8 * k);
            }
            st[I_PRED] = pred;
        },
    );
}

#[test]
fn diff_store_immediate_signed_ranges_and_extended_data() {
    // PRM V68 Store immediate. Verify the whole arena, including each
    // unmodified byte around a cancelled store or truncated value.
    let mut cases = Vec::new();
    for (width, offset) in [("b", 3), ("h", 6), ("w", 12)] {
        for guard in [
            "",
            "if(p0)",
            "if(!p0)",
            "p0=cmp.eq(r2,r3); if(p0.new)",
            "p0=cmp.eq(r2,r3); if(!p0.new)",
        ] {
            let inline: &[&str] = if guard.is_empty() {
                &[
                    "#-128", "#-127", "#-33", "#-32", "#31", "#32", "#126", "#127",
                ]
            } else {
                &["#-32", "#-31", "#30", "#31"]
            };
            for imm in inline.iter().copied().chain([
                "##0x80000000",
                "##0xc00020ec",
                "##0x12345678",
                "##0x7fffffff",
            ]) {
                cases.push(format!("{{ {guard} mem{width}(r4+#{offset})={imm} }}"));
            }
        }
        // Force satisfaction of the positive .new guard as well.
        cases.push(format!(
            "{{ p0=cmp.eq(r2,r2); if(p0.new) mem{width}(r4+#{offset})=##0x80000031 }}"
        ));
    }
    let cases: Vec<_> = cases.iter().map(|s| (s.as_str(), s.as_str())).collect();
    run_family("store_immediate_data", &cases, 4, 8, 0x68_53_38);
}

#[test]
fn diff_predicated_extended_offsets() {
    let Some((bin, arena_addr)) = oracle_mem() else {
        return oracle_wire::unavailable("[hexagon_mem_diff] extended offsets require QEMU");
    };
    // V68 §10.9. Explicit ## forces extension even for a displacement
    // representable as a scaled u6. Both senses, old/new guards, all
    // register and forwarded-data widths, including Rt.h.
    let mut samples = Vec::new();
    for (producer, guard) in [
        ("", "p0"),
        ("", "!p0"),
        ("p0=cmp.eq(r6,#0);", "p0.new"),
        ("p0=cmp.eq(r6,#0);", "!p0.new"),
    ] {
        for off in [-56, -16, 0, 40, 120] {
            for (width, dest) in [
                ("b", "r2"),
                ("ub", "r2"),
                ("h", "r2"),
                ("uh", "r2"),
                ("w", "r2"),
                ("d", "r3:2"),
            ] {
                samples.push(format!(
                    "{{ {producer} if({guard}) {dest}=mem{width}(r4+##{off}) }}"
                ));
            }
            for (width, src) in [
                ("b", "r2"),
                ("h", "r2"),
                ("h", "r2.h"),
                ("w", "r2"),
                ("d", "r3:2"),
                ("b", "r5.new"),
                ("h", "r5.new"),
                ("w", "r5.new"),
            ] {
                let data = if src.ends_with(".new") {
                    "r5=add(r5,#1);"
                } else {
                    ""
                };
                samples.push(format!(
                    "{{ {producer} {data} if({guard}) mem{width}(r4+##{off})={src} }}"
                ));
            }
        }
    }
    let encoded = assemble(&samples).expect("LLVM assembler rejected a predicated offset");
    let mut batch = Vec::new();
    for words in encoded {
        for old in [false, true] {
            for new in [false, true] {
                let mut st = [0; ST_WORDS];
                st[2..6].copy_from_slice(&[
                    0x8172_63f4,
                    0x55aa_cc33,
                    arena_addr + BASE_OFF,
                    0x1234_5677,
                ]);
                st[6] = u32::from(!new);
                st[I_PRED] = if old { 0xff } else { 0 };
                let arena = std::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(0x87));
                batch.push(Case {
                    words: words.clone(),
                    st,
                    arena,
                });
            }
        }
    }
    assert_eq!(batch.len(), 1120);
    for (i, (case, expected)) in batch.iter().zip(run_oracle(&bin, &batch)).enumerate() {
        let label = &samples[i / 4];
        let direct =
            run_rax(&case.words, case, arena_addr).unwrap_or_else(|| panic!("rejected {label}"));
        assert_eq!(&direct.st[..=I_USR], &expected.st[..=I_USR], "{label}");
        assert_eq!(direct.arena, expected.arena, "{label}");
        check_lifted_memory(case, &expected, arena_addr, label);
    }
}

#[test]
fn diff_memop_extended_byte_offsets() {
    let Some((bin, arena_addr)) = oracle_mem() else {
        return oracle_wire::unavailable("[hexagon_mem_diff] extended memops require QEMU");
    };
    // V69 §11.6. Force an extender even when the value fits in the
    // unextended field. Keep the 5-bit data operand independent.
    let mut samples = Vec::new();
    let mut offsets = Vec::new();
    for width in ["b", "h", "w"] {
        for operation in [
            "+=r5",
            "-=r5",
            "&=r5",
            "|=r5",
            "+=#31",
            "-=#29",
            "=setbit(#5)",
            "=clrbit(#3)",
        ] {
            for offset in [0, 4, 60, 68, 0xffff_ffd0u32, 0x7fff_fff0, 0x8000_0010] {
                samples.push(format!("{{ mem{width}(r4+##0x{offset:x}){operation} }}"));
                offsets.push(offset);
            }
        }
    }
    let encoded = assemble(&samples).expect("assemble extended MEMOPs");
    let mut batch = Vec::new();
    for (words, offset) in encoded.into_iter().zip(offsets) {
        assert_eq!(words.len(), 2);
        for (i, fill) in [0, 0xff, 0x8c, 0x73].into_iter().enumerate() {
            let mut st = [0; ST_WORDS];
            // Vary the target, including both ends of the observable arena.
            let destination = arena_addr + [0, 252, 128, 28][i];
            st[4] = destination.wrapping_sub(offset);
            st[5] = [0x8000_0001, 0xff, 0x81d0_49e7, 0xffff_ffff][i];
            st[I_PRED] = 0xff00_ff00;
            st[I_USR] = [0, 1, 0x20, 0x21][i];
            let mut arena = std::array::from_fn(|j| (j as u8).wrapping_mul(37).wrapping_add(0x87));
            let start = (destination - arena_addr) as usize;
            arena[start..start + 4].fill(fill);
            batch.push(Case {
                words: words.clone(),
                st,
                arena,
            });
        }
    }
    assert_eq!(batch.len(), 24 * 7 * 4);
    for (i, (case, expected)) in batch.iter().zip(run_oracle(&bin, &batch)).enumerate() {
        let label = &samples[i / 4];
        let direct =
            run_rax(&case.words, case, arena_addr).unwrap_or_else(|| panic!("rejected {label}"));
        assert_eq!(&direct.st[..=I_USR], &expected.st[..=I_USR], "{label}");
        assert_eq!(direct.arena, expected.arena, "{label}");
        check_lifted_memory(case, &expected, arena_addr, label);
    }
}

#[test]
fn diff_unpack_extended_displacements_and_index_wrap() {
    let Some((bin, arena_addr)) = oracle_mem() else {
        return oracle_wire::unavailable("[hexagon_mem_diff] extended unpack loads require QEMU");
    };
    // V69 PRM p.254. Make the effective address naturally aligned, even
    // when adding the lane number to the signed displacement would overflow.
    let mut samples = Vec::new();
    let mut inputs = Vec::new();
    for dst in ["r0", "r1:0"] {
        for load in ["membh", "memubh"] {
            for shift in 0..4 {
                for base in [0x8000_0000u32, 0, 0x8000_0010] {
                    let offset = base.wrapping_sub(1 << shift);
                    samples.push(format!("{{ {dst}={load}(r6<<#{shift}+##0x{offset:x}) }}"));
                    inputs.push((shift, offset));
                }
            }
            for offset in [0x7fff_ffff, 0x8000_0000, 0xffff_ffff] {
                samples.push(format!("{{ {dst}={load}(r6+##0x{offset:x}) }}"));
                inputs.push((0, offset));
            }
        }
    }
    let encoded = assemble(&samples).expect("assemble extended unpack loads");
    assert_eq!(encoded.len(), inputs.len());
    let mut batch = Vec::new();
    for (words, (shift, offset)) in encoded.into_iter().zip(inputs) {
        assert_eq!(words.len(), 2);
        for (start, data) in [(0, [0x80, 0x7f, 0xff, 0]), (248, [1, 255, 128, 127])] {
            let mut st = [0; ST_WORDS];
            st[1] = 0xa5a5_5a5a;
            let address = arena_addr + start as u32;
            st[6] = address.wrapping_sub(offset) >> shift;
            assert_eq!(offset.wrapping_add(st[6] << shift), address);
            st[I_PRED] = 0x017f_ff80;
            st[I_USR] = 0x21;
            let mut arena = [0xa5; ARENA];
            arena[start..start + 4].copy_from_slice(&data);
            batch.push(Case {
                words: words.clone(),
                st,
                arena,
            });
        }
    }
    assert_eq!(batch.len(), 4 * (4 * 3 + 3) * 2);
    for (cpu, revisions) in common_memory_profiles() {
        let replies = run_oracle_cpu(&bin, &batch, cpu);
        for &isa in revisions {
            for (i, (case, expected)) in batch.iter().zip(&replies).enumerate() {
                let label = format!("{isa:?} vs {cpu}: {}", samples[i / 2]);
                let direct = run_rax_isa(&case.words, case, arena_addr, isa)
                    .unwrap_or_else(|| panic!("rejected {label}"));
                assert_eq!(&direct.st[..=I_USR], &expected.st[..=I_USR], "{label}");
                assert_eq!(direct.arena, expected.arena, "{label}");
                check_lifted_isa(case, expected, arena_addr, &label, isa);
            }
        }
    }
}

#[test]
fn diff_locked_packet_inputs_and_store_status() {
    // V69 PRM §5.12 and pp.349-350. LL and SC are separate packets,
    // each with packet-old inputs. The SC can write a predicate that a
    // companion reads. A mismatched address does not store any data.
    let Some((bin, base)) = oracle_mem() else {
        return oracle_wire::unavailable("[hexagon_mem_diff] locked packet inputs require QEMU");
    };
    let mut samples = Vec::new();
    let mut loads = Vec::new();
    let mut stores = Vec::new();
    for (width, dst, src) in [("w", "r4", "r2"), ("d", "r5:4", "r3:2")] {
        for alu in ["", "r2=#7;", "r1=#0;", "r0=p0;"] {
            for register in ["r1", "r6"] {
                loads.push(format!("{{ {dst}=mem{width}_locked(r1) }}"));
                stores.push(format!(
                    "{{ {alu} mem{width}_locked({register},p0)={src} }}"
                ));
                samples.push((width, register));
            }
        }
    }
    let encoded = assemble(&loads).expect("assemble load locked");
    let conditional = assemble(&stores).expect("assemble store conditional");
    let mut batch = Vec::new();
    for (i, (load, store)) in encoded.iter().zip(&conditional).enumerate() {
        for reserve in [false, true] {
            let mut st = [0; ST_WORDS];
            st[1] = base;
            st[2] = 0x4433_2211;
            st[3] = 0x8877_6655;
            st[6] = base + 16;
            st[I_PRED] = 0x5aa5_ff80;
            st[I_USR] = 0x21;
            let mut words = if reserve { load.clone() } else { Vec::new() };
            words.extend(store);
            assert!(words.len() <= 3, "{}", stores[i]);
            batch.push(Case {
                words,
                st,
                arena: [0xa5; ARENA],
            });
        }
    }
    assert_eq!(batch.len(), 32);
    for (cpu, revisions) in common_memory_profiles() {
        let replies = run_oracle_cpu(&bin, &batch, cpu);
        for (i, (case, expected)) in batch.iter().zip(&replies).enumerate() {
            let (width, register) = samples[i / 2];
            let success = i % 2 == 1 && register == "r1";
            let mut bytes = case.arena;
            if success {
                let n = if width == "w" { 4 } else { 8 };
                bytes[..n].copy_from_slice(&0x8877_6655_4433_2211u64.to_le_bytes()[..n]);
            }
            assert_eq!(
                expected.st[I_PRED],
                0x5aa5_ff00 | if success { 0xff } else { 0 }
            );
            assert_eq!(expected.arena, bytes);
            for &isa in revisions {
                let label = format!(
                    "{isa:?} vs {cpu}: {} reserved={}",
                    stores[i / 2],
                    i % 2 == 1
                );
                let direct = run_rax_isa(&case.words, case, base, isa)
                    .unwrap_or_else(|| panic!("rejected {label}"));
                assert_eq!(direct.st[..=I_USR], expected.st[..=I_USR], "{label}");
                assert_eq!(direct.arena, expected.arena, "{label}");
                check_lifted_isa(case, expected, base, &label, isa);
            }
        }
    }
}
