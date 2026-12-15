//! LLVM supplies the instruction bytes. Qualcomm's linux-user target supplies
//! independently executed answers for the V68 optional IEEE and QFloat units.
//! The distribution QEMU guest used by the integer suite lacks these forms.

use super::*;

const HALF: [u32; 20] = [
    0, 0x8000, 1, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3bff, 0x3c00, 0xbc00, 0x3c01, 0x7bff,
    0xfbff, 0x7c00, 0xfc00, 0x7c01, 0xfd55, 0x7eaa, 0xffff,
];
const SINGLE: [u32; 20] = [
    0,
    0x8000_0000,
    1,
    0x8000_0001,
    0x007f_ffff,
    0x807f_ffff,
    0x0080_0000,
    0x8080_0000,
    0x3f7f_ffff,
    0x3f80_0000,
    0xbf80_0000,
    0x3f80_0001,
    0x7f7f_ffff,
    0xff7f_ffff,
    0x7f80_0000,
    0xff80_0000,
    0x7f80_0001,
    0xffa5_5555,
    0x7fc0_1234,
    0xffff_ffff,
];

fn sample(words: &[u32], index: usize, rng: &mut Rng) -> Case {
    let mut st = [0; ST_WORDS];
    for reg in &mut st[..=I_PRED] {
        *reg = rng.next() as u32;
    }
    st[I_USR] = ((index as u32 & 3) << 22) | [0, 1, 0x2a, 0x3f][index / 4 % 4];
    let mut v = [[0; VWORDS]; VREGS];
    for vector in &mut v {
        for word in vector {
            *word = rng.next() as u32;
        }
    }
    // Project every Q bit through a byte of all ones or all zeros.
    v[12] = [u32::MAX; VWORDS];
    v[13] = [0; VWORDS];
    Case {
        words: words.to_vec(),
        st,
        v,
    }
}

fn seed_pairs(c: &mut Case, half: bool, index: usize) {
    let values = if half { HALF } else { SINGLE };
    let elements = if half { 2 } else { 1 };
    let pairs = values.len().pow(2);
    for word in 0..VWORDS {
        let start = (index * VWORDS + word) * elements;
        if start >= pairs {
            break;
        }
        let mut a = 0;
        let mut b = 0;
        for i in 0..elements {
            let pair = start + i;
            a |= values[pair / values.len()] << (16 * i);
            b |= values[pair % values.len()] << (16 * i);
        }
        c.v[4][word] = a;
        c.v[6][word] = b;
    }
}

fn oracle() -> Option<(PathBuf, PathBuf)> {
    let Some(path) = std::env::var_os("RAX_HEXAGON_QCOM_QEMU") else {
        oracle_wire::unavailable("set RAX_HEXAGON_QCOM_QEMU to the Qualcomm qemu-hexagon binary");
        return None;
    };
    let emulator = PathBuf::from(path);
    let Some(bin) = oracle_hvx() else {
        oracle_wire::unavailable("HVX oracle guest toolchain missing");
        return None;
    };
    Some((emulator, bin))
}

fn run(name: &str, programs: &[(String, bool)], samples: usize, seed: fn(&mut Case, bool, usize)) {
    let Some((emulator, bin)) = oracle() else {
        return;
    };
    let sources: Vec<_> = programs.iter().map(|(src, _)| src.clone()).collect();
    let mut reference = None;
    for (isa, cpu, opts) in [
        (
            HexagonIsa::V68,
            "v68",
            &["-mcpu=hexagonv68", "-mhvx", "-mattr=+hvx-ieee-fp"] as &[_],
        ),
        (
            HexagonIsa::V69,
            "v69",
            &["-mcpu=hexagonv69", "-mhvx", "-mattr=+hvx-ieee-fp"],
        ),
    ] {
        let assembled = hexagon_asm::assemble(&sources, opts).expect("assemble HVX FP");
        assert_eq!(assembled.len(), programs.len());
        if let Some(first) = &reference {
            assert_eq!(first, &assembled, "V68/V69 encoding mismatch");
        }
        let mut rng = Rng::new(0x5bad_f002);
        let mut batch = Vec::new();
        for (words, (_, half)) in assembled.iter().zip(programs) {
            for i in 0..samples {
                let mut c = sample(words, i, &mut rng);
                seed(&mut c, *half, i);
                batch.push(c);
            }
        }
        let expected = run_oracle_on(&emulator, &bin, cpu, &batch);
        assert_eq!(expected.len(), batch.len());
        let mut coverage = hvx_native::Coverage::default();
        for (n, (input, output)) in batch.iter().zip(&expected).enumerate() {
            let label = format!("{cpu} {} sample {}", sources[n / samples], n % samples);
            let words = &input.words;
            let direct =
                run_rax_isa(words, input, isa).unwrap_or_else(|| panic!("rejected {label}"));
            for r in 0..VREGS {
                assert_eq!(direct.v[r], output.v[r], "{label} V{r}");
            }
            assert_eq!(
                &direct.st[..=I_USR],
                &output.st[..=I_USR],
                "{label} scalar state"
            );
            hvx_pairs::compare_smir_isa(words, input, output, &label, isa);
            coverage.check_isa(name, &label, words, input, output, isa);
        }
        coverage.report(&format!("{name} {cpu}"), false);
        reference = Some(assembled);
    }
}

#[test]
fn sign_order_extrema_and_predicates() {
    let mut programs = Vec::new();
    for dst in [31, 4] {
        programs.push((format!("{{ v{dst}.w = vfmv(v4.w) }}"), false));
        for ty in ["hf", "sf"] {
            let half = ty == "hf";
            for op in ["vabs", "vfneg"] {
                programs.push((format!("{{ v{dst}.{ty} = {op}(v4.{ty}) }}"), half));
            }
            for op in ["vmin", "vmax", "vfmin", "vfmax"] {
                programs.push((format!("{{ v{dst}.{ty} = {op}(v4.{ty},v6.{ty}) }}"), half));
            }
            let q = if dst == 31 { 3 } else { 0 };
            for combine in ["=", "&=", "|=", "^="] {
                programs.push((format!(
                    "{{ q{q} = vcmp.gt(v8.b,v9.b) }}\n{{ q{q} {combine} vcmp.gt(v4.{ty},v6.{ty}) }}\n{{ v{dst} = vmux(q{q},v12,v13) }}"
                ), half));
            }
        }
    }
    assert_eq!(programs.len(), 2 * 21);
    run("hvx_float_selection", &programs, 18, seed_pairs);
}

/// Fixed raw packets also exercise the three execution paths on machines
/// without an LLVM assembler or external emulator.
#[test]
fn half_precision_special_values_and_mixed_byte_predicates() {
    // LLVM 22: v0.hf = vfmin/vfmax(v4.hf,v6.hf), and
    // q0 = vcmp.gt(v4.hf,v6.hf) followed by v31 = vmux(q0,v12,v13).
    let inputs = [0x0001_8001, 0x8000_0000, 0x7d55_fc00, 0x8400_0400];
    let other = [0x8000_0000, 0x0000_8000, 0x3c00_fe00, 0x83ff_03ff];
    let min = [0x8000_8001, 0x8000_8000, 0x7fff_7fff, 0x8400_03ff];
    let max = [0x0001_0000, 0x0000_0000, 0x7fff_7fff, 0x83ff_0400];
    let compare = [0, 0, 0, 0x0000_ffff];
    for isa in [HexagonIsa::V68, HexagonIsa::V69] {
        for (words, dst, lanes) in [
            (&[0x1c66_e400][..], 0, min),
            (&[0x1c66_e440][..], 0, max),
            (&[0x1fc6_e480][..], 0, min),
            (&[0x1fc6_e460][..], 0, max),
            (&[0x1c86_e474, 0x1eed_ec1f][..], 31, compare),
        ] {
            let mut input = sample(words, 15, &mut Rng::new(0x6869));
            for i in 0..VWORDS {
                input.v[4][i] = inputs[i % 4];
                input.v[6][i] = other[i % 4];
            }
            let mut expected = Out {
                st: input.st,
                v: input.v,
            };
            expected.v[dst] = std::array::from_fn(|i| lanes[i % 4]);
            let pred = if dst == 31 { 0x3000_3000 } else { 0 };
            fixed(isa, input, expected, pred);
        }
    }
}

fn fixed(isa: HexagonIsa, input: Case, expected: Out, pred: u32) {
    let words = input.words.as_slice();
    let mut coverage = hvx_native::Coverage::default();
    let label = format!("{isa:?} {words:08x?}");
    hvx_pairs::compare_smir_isa(words, &input, &expected, &label, isa);
    coverage.check_isa("hvx_float_fixed", &label, words, &input, &expected, isa);
    let mut regs = HexagonRegisters::default();
    regs.r.copy_from_slice(&input.st[..NREG]);
    regs.c[8] = input.st[I_USR];
    regs.p = input.st[I_PRED].to_le_bytes();
    regs.v = input.v;
    regs.set_pc(CODE_ADDR);
    let ram = Arc::new(
        GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(CODE_ADDR.into()), 4096)]).unwrap(),
    );
    for (i, &word) in words.iter().enumerate() {
        ram.write_obj(
            word.to_le(),
            GuestAddress(u64::from(CODE_ADDR) + 4 * i as u64),
        )
        .unwrap();
    }
    let mut cpu = HexagonVcpu::new(0, ram, isa, Endianness::Little);
    cpu.set_state(&CpuState::hexagon(regs)).unwrap();
    for _ in words {
        assert!(cpu.step_insn().unwrap().is_none(), "{label}");
    }
    let CpuState::Hexagon(after) = cpu.get_state().unwrap() else {
        unreachable!()
    };
    assert_eq!(after.regs.v, expected.v, "{label}");
    assert_eq!(after.regs.usr(), expected.st[I_USR], "{label}");
    assert_eq!(after.regs.q, [[pred; 4], [0; 4], [0; 4], [0; 4]], "{label}");
}

fn seed_conversions(c: &mut Case, half: bool, index: usize) {
    // All four USR rounding modes see the same ties, saturation thresholds
    // and neighboring binary32 encodings. The last samples retain random data.
    const SINGLE_BOUNDARIES: [u32; 16] = [
        0x32ff_ffff,
        0x3300_0000,
        0x3300_0001,
        0x3380_0000,
        0x387f_dfff,
        0x387f_e000,
        0x387f_e001,
        0x3880_0000,
        0x3f80_0fff,
        0x3f80_1000,
        0x3f80_1001,
        0x3f80_3000,
        0x477f_e000,
        0x477f_efff,
        0x477f_f000,
        0x477f_f001,
    ];
    const HALF_BOUNDARIES: [u32; 16] = [
        0x37ff, 0x3800, 0x3801, 0x3e00, 0x4100, 0x4300, 0x57e8, 0x57f8, 0x5800, 0x5bf4, 0x5bf8,
        0x5bfc, 0x77ff, 0x7800, 0x7801, 0x7bff,
    ];
    const INTEGER: [u32; 16] = [
        0, 1, 127, 128, 255, 256, 2047, 2048, 2049, 2051, 32767, 32768, 65504, 65519, 65520, 65535,
    ];
    match index {
        0..=3 => {
            for word in 0..32 {
                let i = word % 16;
                let x = if half {
                    let v = HALF_BOUNDARIES[i];
                    v | ((v ^ 0x8000) << 16)
                } else {
                    SINGLE_BOUNDARIES[i] ^ if word >= 16 { 1 << 31 } else { 0 }
                };
                c.v[4][word] = x;
                c.v[6][word] = if half {
                    x.rotate_left(16)
                } else {
                    x ^ (1 << 31)
                };
            }
        }
        4..=7 => {
            for word in 0..32 {
                let v = INTEGER[word % 16];
                c.v[4][word] = v | (v.wrapping_neg() << 16);
            }
        }
        _ => seed_pairs(c, half, index - 8),
    }
}

#[test]
fn conversions_pack_expand_alias_and_round() {
    let mut programs = Vec::new();
    for dst in [30, 4] {
        for ty in ["b", "ub", "h", "uh", "sf"] {
            let pair = matches!(ty, "b" | "ub");
            let to_half = if pair {
                format!("v{}:{dst}.hf = vcvt(v4.{ty})", dst + 1)
            } else if ty == "sf" {
                format!("v{dst}.hf = vcvt(v4.sf,v6.sf)")
            } else {
                format!("v{dst}.hf = vcvt(v4.{ty})")
            };
            let from_half = if pair {
                format!("v{dst}.{ty} = vcvt(v4.hf,v6.hf)")
            } else if ty == "sf" {
                format!("v{}:{dst}.sf = vcvt(v4.hf)", dst + 1)
            } else {
                format!("v{dst}.{ty} = vcvt(v4.hf)")
            };
            programs.push((format!("{{ {to_half} }}"), ty != "sf"));
            programs.push((format!("{{ {from_half} }}"), true));
        }
    }
    assert_eq!(programs.len(), 20);
    run("hvx_float_convert", &programs, 26, seed_conversions);
}

#[test]
fn reversed_conversion_writes_the_xor_partner_including_source_aliases() {
    reversed_pairs(
        "hvx_convert",
        &["sf = vcvt(v4.hf)", "hf = vcvt(v4.b)", "hf = vcvt(v4.ub)"],
    );
}

#[test]
fn ieee_reversed_pairs_read_both_old_accumulators() {
    reversed_pairs(
        "hvx_arithmetic",
        &[
            "sf = vadd(v4.hf,v6.hf)",
            "sf = vsub(v4.hf,v6.hf)",
            "sf = vmpy(v4.hf,v6.hf)",
            "sf += vmpy(v4.hf,v6.hf)",
        ],
    );
}

fn reversed_pairs(family: &str, expressions: &[&str]) {
    // The pinned oracle assumes an even base for Vdd/Vxx, including in V69
    // mode. Copy both old accumulator values into a disjoint V1:0, obtain
    // the two results, then apply the V69 §2.1.1 register permutation.
    let Some((emulator, bin)) = oracle() else {
        return;
    };
    let mut rng = Rng::new(0xc0de_69);
    let mut batch = Vec::new();
    let mut variants = Vec::new();
    for expression in expressions {
        for low in [5, 31] {
            let source = |d: usize| format!("{{ v{}:{d}.{expression} }}", d ^ 1);
            let assembled = hexagon_asm::assemble(
                &[source(0), source(low)],
                &["-mcpu=hexagonv69", "-mhvx", "-mattr=+hvx-ieee-fp"],
            )
            .unwrap();
            assert_eq!(assembled[1], [assembled[0][0] | low as u32]);
            for i in 0..12 {
                let input = sample(&assembled[1], i, &mut rng);
                let mut reference = input.clone();
                reference.words = assembled[0].clone();
                reference.v[0] = input.v[low];
                reference.v[1] = input.v[low ^ 1];
                batch.push(reference);
                variants.push((low, input, source(low)));
            }
        }
    }
    let expected = run_oracle_on(&emulator, &bin, "v69", &batch);
    assert_eq!(expected.len(), variants.len());
    let mut coverage = hvx_native::Coverage::default();
    for (mut answer, (lo, input, label)) in expected.into_iter().zip(variants) {
        let pair = [answer.v[0], answer.v[1]];
        answer.v = input.v;
        [answer.v[lo], answer.v[lo ^ 1]] = pair;
        let direct = run_rax_isa(&input.words, &input, HexagonIsa::V69).expect("reversed V pair");
        assert_eq!(direct.v, answer.v, "{label}");
        assert_eq!(&direct.st[..=I_USR], &answer.st[..=I_USR], "{label}");
        hvx_pairs::compare_smir(&input.words, &input, &answer, &label);
        coverage.check(family, &label, &input.words, &input, &answer);
    }
    coverage.report(family, true);
}

#[test]
fn raw_conversions_preserve_ties_subnormals_and_pre_packet_sources() {
    // The pair aliases its input. V68 writes the low result into the source
    // register, V69 uses a reversed pair and writes the high result there.
    for (isa, low) in [(HexagonIsa::V68, 4), (HexagonIsa::V69, 5)] {
        for mode in 0..4 {
            let mut input = sample(
                &[0x1e04_e480 | low as u32],
                mode + 12,
                &mut Rng::new(0x6801),
            );
            let pairs = [0x4100_3e00, 0xc100_be00, 0x8000_0001, 0x7d55_fc00];
            let even = [0x3fc0_0000, 0xbfc0_0000, 0x3380_0000, 0xff80_0000];
            let odd = [0x4020_0000, 0xc020_0000, 0x8000_0000, 0x7fff_ffff];
            input.v[4] = std::array::from_fn(|i| pairs[i % 4]);
            let mut expected = Out {
                st: input.st,
                v: input.v,
            };
            expected.v[low] = std::array::from_fn(|i| even[i % 4]);
            expected.v[low ^ 1] = std::array::from_fn(|i| odd[i % 4]);
            fixed(isa, input.clone(), expected, 0);

            // 1.5 and 2.5 tie at 2 in magnitude. Negative infinity
            // saturates to the minimum and even a signaling NaN to the maximum.
            input.words = vec![0x1e06_e404];
            let mut expected = Out {
                st: input.st,
                v: input.v,
            };
            expected.v[4] =
                std::array::from_fn(|i| [0x0002_0002, 0xfffe_fffe, 0, 0x7fff_8000][i % 4]);
            fixed(isa, input.clone(), expected, 0);

            input.words = vec![0x1f66_e426];
            input.v[4] = std::array::from_fn(|i| {
                [0x3f80_1000, 0x477f_f000, 0x3300_0000, 0x8000_0000][i % 4]
            });
            input.v[6] = std::array::from_fn(|i| {
                [0x3f80_3000, 0x477f_efff, 0x3300_0001, 0xff80_0001][i % 4]
            });
            let mut expected = Out {
                st: input.st,
                v: input.v,
            };
            expected.v[6] = std::array::from_fn(|i| {
                [0x3c02_3c00, 0x7bff_7c00, 0x0001_0000, 0x7fff_8000][i % 4]
            });
            fixed(isa, input, expected, 0);
        }
    }
}

fn seed_arithmetic(c: &mut Case, half: bool, index: usize) {
    seed_pairs(c, half, index);
    if index < 16 {
        for word in 0..VWORDS {
            let at = (index * VWORDS + word) % SINGLE.len();
            c.v[30][word] = SINGLE[at];
            c.v[31][word] = SINGLE[(at + 7) % SINGLE.len()];
            c.v[29][word] = HALF[at] | (HALF[(at + 11) % HALF.len()] << 16);
        }
    }
}

#[test]
fn ieee_arithmetic_rounds_once_with_old_accumulators() {
    let mut programs = Vec::new();
    for alias in [false, true] {
        let single = if alias { "v4" } else { "v30" };
        let pair = if alias { "v5:4" } else { "v31:30" };
        for op in ["vadd", "vsub", "vmpy"] {
            for (dst, out, ty) in [
                (single, "hf", "hf"),
                (single, "sf", "sf"),
                (pair, "sf", "hf"),
            ] {
                programs.push((
                    format!("{{ {dst}.{out} = {op}(v4.{ty},v6.{ty}) }}"),
                    ty == "hf",
                ));
            }
        }
        let half = if alias { "v6" } else { "v29" };
        for (dst, ty, assign, op) in [
            (single, "sf", "=", "vdmpy"),
            (single, "sf", "+=", "vdmpy"),
            (half, "hf", "+=", "vmpy"),
            (pair, "sf", "+=", "vmpy"),
        ] {
            programs.push((format!("{{ {dst}.{ty} {assign} {op}(v4.hf,v6.hf) }}"), true));
        }
    }
    run("HVX IEEE arithmetic", &programs, 32, seed_arithmetic);
}

#[test]
fn ieee_fused_cancellation_preserves_subnormals_and_midpoint_tails() {
    // At 1.5 * (1 + 2^-10) the product lies exactly halfway between
    // adjacent binary16 results. Perturbing it by ±2^-24 must affect
    // the final bit even when the binary32 sum rounds to the midpoint.
    let half = [
        (0x3c01_3c01, 0x3e00_3e00, 0x0001_8001, 0x3e02_3e01),
        (0x7bff_0001, 0x7bff_3800, 0xfbff_0001, 0x7c00_0002),
        (0x3c00_7bff, 0x8000_3c00, 0x8000_fbff, 0x8000_0000),
        (0x7c00_7c00, 0x0000_3c00, 0x3c00_fc00, 0x7fff_7fff),
    ];
    // Each product of two finite halves is exact in binary32. The two
    // products and the accumulator must be summed before any rounding.
    let dot = [
        (0x3c00_0001, 0x3c00_0001, 0xbf80_0000, 0x2780_0000), // 1 + 2^-48 - 1
        (0x3c00_0001, 0x3c00_0001, 0x3380_0000, 0x3f80_0001), // 1 + 2^-48 + 2^-24
        (0x3c00_3c00, 0x3c00_bc00, 1, 1),
        (0x3c00_3c00, 0x3c00_bc00, 0x8000_0001, 0x8000_0001),
        (0x3c00_3c00, 0x3c00_0001, 1, 0x3f80_0001), // midpoint + 2^-149
        (0x3c00_3c00, 0x3c00_0001, 0x8000_0001, 0x3f80_0000),
        // At an exponent gap of 26, both negative terms can cross
        // the lower midpoint. With a gap of 27, they cannot.
        (0x3c00_0800, 0x3c00_8800, 0xb280_0000, 0x3f80_0000),
        (0x3c00_0800, 0x3c00_8800, 0xb280_0001, 0x3f7f_ffff),
        (0x3c00_0800, 0x3c00_8400, 0xb200_0001, 0x3f80_0000),
        (0x8000_0000, 0x3c00_bc00, 0x8000_0000, 0x8000_0000),
        (0x7c00_fc00, 0x3c00_3c00, 0, 0x7fff_ffff),
    ];
    for isa in [HexagonIsa::V68, HexagonIsa::V69] {
        for mode in 0..4 {
            for (word, table) in [(0x1c46_e440, &half[..]), (0x1c46_e460, &dot[..])] {
                let mut input = sample(&[word], mode + 12, &mut Rng::new(0x6802));
                for j in 0..VWORDS {
                    let (x, y, acc, _) = table[j % table.len()];
                    input.v[4][j] = x;
                    input.v[6][j] = y;
                    input.v[0][j] = acc;
                }
                let mut expected = Out {
                    st: input.st,
                    v: input.v,
                };
                expected.v[0] = std::array::from_fn(|j| table[j % table.len()].3);
                fixed(isa, input, expected, 0);
            }
        }
    }
}

fn seed_qfloat_conversion(c: &mut Case, half: bool, index: usize) {
    // All possible exponent fields, on both sides of the sign boundary
    // and around the two smallest and two largest fraction magnitudes.
    const FRAC: [u32; 12] = [
        0, 1, 2, 0x3f_ffff, 0x40_0000, 0x7f_fffe, 0x7f_ffff, 0x80_0000, 0x80_0001, 0xc0_0000,
        0xff_fffe, 0xff_ffff,
    ];
    let (n, exp_bits) = if half { (2, 5) } else { (1, 8) };
    for word in 0..VWORDS {
        let start = (index * VWORDS + word) * n;
        if start >= FRAC.len() << exp_bits {
            break;
        }
        let mut packed = 0;
        for i in 0..n {
            let at = start + i;
            let fraction = FRAC[at >> exp_bits];
            let fraction = if half {
                (fraction >> 13) | (fraction & 1)
            } else {
                fraction
            };
            let exp = (at & ((1 << exp_bits) - 1)) as u32;
            packed |= ((fraction << exp_bits) | exp) << (16 * i);
        }
        c.v[4][word] = packed;
        c.v[5][word] = !packed;
    }
}

#[test]
fn qfloat_conversion_exponents_and_aliases() {
    let mut programs = Vec::new();
    for dst in [31, 4, 5] {
        for (src, to, half) in [
            ("v4.qf16", "hf", true),
            ("v4.qf32", "sf", false),
            ("v5:4.qf32", "hf", false),
        ] {
            programs.push((format!("{{ v{dst}.{to} = {src} }}"), half));
        }
    }
    run("hvx_qfloat_convert", &programs, 104, seed_qfloat_conversion);
}

#[test]
fn qfloat_conversion_observes_implicit_one_and_reversed_pair_sources() {
    // QF16 fraction 0 has an implicit 1 in units of 2^-10. Exponent
    // field zero scales it by 2^-15, exactly halfway to the first half
    // subnormal. A negative tie preserves the sign of the rounded zero.
    let half = [
        (0xffe0_0000, 0x8000_0000),
        (0xffc0_0020, 0x8002_0002),
        (0x401f_400f, 0x7c01_3c01),
        (0x801f_7fff, 0xffff_7fff),
    ];
    let single = [
        (0, 0, 0),
        (1, 1, 0),
        (0xffff_ff00, 0x8000_0000, 0x8000),
        (0x4000_007f, 0x3f80_0001, 0x3c00),
        (0x4000_00ff, 0x7f80_0001, 0x7fff),
        (0x8000_00ff, 0xffff_ffff, 0xffff),
        (0x7fff_ff8e, 0x477f_ffff, 0x7c00),
        (0x8000_008e, 0xc77f_ffff, 0xfc00),
    ];
    for (isa, lo) in [(HexagonIsa::V68, 4usize), (HexagonIsa::V69, 5)] {
        for mode in 0..4 {
            let mut input = sample(&[0x1e04_e464], mode + 12, &mut Rng::new(0x6803));
            input.v[4] = std::array::from_fn(|i| half[i % half.len()].0);
            let mut output = Out {
                st: input.st,
                v: input.v,
            };
            output.v[4] = std::array::from_fn(|i| half[i % half.len()].1);
            fixed(isa, input.clone(), output, 0);

            input.words = vec![0x1e04_e404];
            input.v[4] = std::array::from_fn(|i| single[i % single.len()].0);
            input.v[5] = std::array::from_fn(|i| single[(i + 3) % single.len()].0);
            let mut output = Out {
                st: input.st,
                v: input.v,
            };
            output.v[4] = std::array::from_fn(|i| single[i % single.len()].1);
            fixed(isa, input.clone(), output, 0);

            for dst in [4usize, 5] {
                input.words = vec![0x1e04_e0c0 | ((lo as u32) << 8) | dst as u32];
                let mut output = Out {
                    st: input.st,
                    v: input.v,
                };
                output.v[dst] = std::array::from_fn(|i| {
                    let a = single[i % single.len()].2;
                    let b = single[(i + 3) % single.len()].2;
                    if lo == 4 {
                        a | (b << 16)
                    } else {
                        b | (a << 16)
                    }
                });
                fixed(isa, input.clone(), output, 0);
            }
        }
    }
}

fn seed_qfloat_arithmetic(c: &mut Case, half: bool, index: usize) {
    if index < 16 {
        seed_pairs(c, half, index);
    } else if index < 32 {
        // Adjoining odd fractions, extreme exponents and non-normal inputs.
        let values = if half {
            [
                0, 1, 0x1f, 0x20, 0xffe0, 0xffff, 0x400f, 0xc00f, 0x7fff, 0x801f, 0x8000, 0x7fe0,
                0x1600, 0x1601, 0x1900, 0x1901, 0x3c00, 0xbc00, 0x0400, 0x8400,
            ]
        } else {
            [
                0,
                1,
                0xff,
                0x100,
                0xffff_ff00,
                0xffff_ffff,
                0x4000_007f,
                0xc000_007f,
                0x7fff_ffff,
                0x8000_00ff,
                0x8000_0000,
                0x7fff_ff00,
                0x3440_0000,
                0x3440_0001,
                0x34a0_0000,
                0x34a0_0001,
                0x3f80_0000,
                0xbf80_0000,
                0x0080_0000,
                0x8080_0000,
            ]
        };
        for i in 0..VWORDS {
            let at = ((index - 16) * VWORDS + i) % values.len().pow(2);
            let pack = |x: usize| {
                if half {
                    values[x] | (values[values.len() - 1 - x] << 16)
                } else {
                    values[x]
                }
            };
            c.v[4][i] = pack(at / values.len());
            c.v[6][i] = pack(at % values.len());
        }
    }
}

#[test]
fn qfloat_arithmetic_rounding_signs_and_non_normal_inputs() {
    let mut programs = Vec::new();
    for alias in [false, true] {
        let dst = if alias { "v4" } else { "v31" };
        for (out, ty) in [("qf16", "hf"), ("qf32", "sf")] {
            for (a, b) in [(out, out), (ty, ty), (out, ty)] {
                for op in ["vadd", "vsub", "vmpy"] {
                    if op == "vmpy" && out == "qf32" && a != b {
                        continue;
                    }
                    programs.push((
                        format!("{{ {dst}.{out} = {op}(v4.{a},v6.{b}) }}"),
                        ty == "hf",
                    ));
                }
            }
        }
        let dst = if alias { "v5:4" } else { "v31:30" };
        for (a, b) in [("qf16", "qf16"), ("hf", "hf"), ("qf16", "hf")] {
            programs.push((format!("{{ {dst}.qf32 = vmpy(v4.{a},v6.{b}) }}"), true));
        }
    }
    assert_eq!(programs.len(), 40);
    run(
        "hvx_qfloat_arithmetic",
        &programs,
        48,
        seed_qfloat_arithmetic,
    );
}

#[test]
fn qfloat_arithmetic_reversed_widening_preserves_the_original_lanes() {
    reversed_pairs(
        "hvx_qfloat_arithmetic",
        &[
            "qf32 = vmpy(v4.qf16,v6.qf16)",
            "qf32 = vmpy(v4.hf,v6.hf)",
            "qf32 = vmpy(v4.qf16,v6.hf)",
        ],
    );
}

#[test]
fn qfloat_arithmetic_odd_rounding_and_exact_cancellation() {
    // At 1, the scaled significand of a half has unit 2^-10. Adding
    // 1.5 or 2.5 units and their immediate successors exercises both
    // thresholds for representing a result at the next exponent.
    let sums = [
        (0x8000_3c00, 0x8000_3c00, 0xffe0_4010),
        (0x3c00_3c00, 0x1601_1600, 0x2010_400f),
        (0x3c00_3c00, 0x1901_1900, 0x402f_2010),
        (0x7fff_7c00, 0x7c00_7fff, 0x7fff_7fff),
    ];
    // Zero after cancellation is encoded as the tiniest positive value.
    // The full 255-step exponent gap must not wrap a host shift count.
    let differences = [
        (0x4000_007f, 0x4000_007f, 0),
        (0x4000_007f, 0x4000_0000, 0x4000_007f),
        (0, 0x4000_007f, 0xbfff_ff7f),
        (0x7fff_ffff, 0x8000_00ff, 0x7fff_ffff),
        (0x4000_00ff, 0, 0x4000_00ff),
    ];
    for isa in [HexagonIsa::V68, HexagonIsa::V69] {
        for mode in 0..4 {
            for (word, table) in [(0x1f66_e464, &sums[..]), (0x1fa6_e464, &differences[..])] {
                let mut input = sample(&[word], mode + 12, &mut Rng::new(0x6804));
                input.v[4] = std::array::from_fn(|i| table[i % table.len()].0);
                input.v[6] = std::array::from_fn(|i| table[i % table.len()].1);
                let mut out = Out {
                    st: input.st,
                    v: input.v,
                };
                out.v[4] = std::array::from_fn(|i| table[i % table.len()].2);
                fixed(isa, input, out, 0);
            }
            // Even and odd half products are deposited in different registers.
            let lo = if isa == HexagonIsa::V69 { 5usize } else { 4 };
            let mut input = sample(&[0x1f86_e400 | lo as u32], mode + 12, &mut Rng::new(0x6805));
            input.v[4] = [0x400f_c00f; VWORDS];
            input.v[6] = [0xc000_4000; VWORDS];
            let mut out = Out {
                st: input.st,
                v: input.v,
            };
            out.v[lo] = [0xc010_0080; VWORDS];
            out.v[lo ^ 1] = [0xbfef_ff80; VWORDS];
            fixed(isa, input, out, 0);
        }
    }
}
