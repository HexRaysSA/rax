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

fn run(name: &str, programs: &[(String, bool)], samples: usize) {
    let Some(path) = std::env::var_os("RAX_HEXAGON_QCOM_QEMU") else {
        return oracle_wire::unavailable(
            "set RAX_HEXAGON_QCOM_QEMU to the Qualcomm qemu-hexagon binary",
        );
    };
    let emulator = PathBuf::from(path);
    let Some(bin) = oracle_hvx() else {
        return oracle_wire::unavailable("HVX oracle guest toolchain missing");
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
                seed_pairs(&mut c, *half, i);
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
    run("hvx_float_selection", &programs, 18);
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
        let mut coverage = hvx_native::Coverage::default();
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
                GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(CODE_ADDR.into()), 4096)])
                    .unwrap(),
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
            let pred = if dst == 31 { 0x3000_3000 } else { 0 };
            assert_eq!(after.regs.q, [[pred; 4], [0; 4], [0; 4], [0; 4]], "{label}");
        }
    }
}
