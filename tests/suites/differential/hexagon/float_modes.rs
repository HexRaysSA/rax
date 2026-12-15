//! Independent V68 arithmetic, conversions, predicate results and status under
//! every FPRND value. One QEMU batch supplies direct, SMIR and native expectations.
use super::*;
use rax::smir::ir::context::ArchRegState;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};

#[path = "../../../support/hexagon_memory.rs"]
mod fixture;

// Use the same bit patterns as integer inputs to the reverse conversions.
// Add both sides of 2^31, 2^32, 2^63, 2^64 and the binary32 normal boundary.
fn operands(pair: bool) -> Vec<u64> {
    let mut values = if pair {
        let mut v = f64_values();
        v.extend([
            0x3ca0_0000_0000_0000,
            0x3ff0_0000_1000_0000,
            0x380f_ffff_e000_0000,
            0x3690_0000_0000_0000,
            0x47ef_ffff_e000_0000,
            i64::MAX as u64,
            u64::MAX,
        ]);
        for limit in [31, 32, 63, 64] {
            let raw = (1023u64 + limit) << 52;
            v.extend([raw - 1, raw, raw + 1]);
        }
        v
    } else {
        let mut v: Vec<_> = f32_values().into_iter().map(u64::from).collect();
        v.extend([
            0x3380_0000,
            0x00ff_ffff,
            0x3f7f_ffff,
            0x3f80_0001,
            0x7fff_ffff,
            0xffff_ffff,
        ]);
        for limit in [31, 32, 63, 64] {
            let raw = (127u64 + limit) << 23;
            v.extend([raw - 1, raw, raw + 1]);
        }
        v
    };
    let sign = 1u64 << if pair { 63 } else { 31 };
    for i in 0..values.len() {
        values.push(values[i] ^ sign);
    }
    values.sort_unstable();
    values.dedup();
    values
}

fn input(pair: bool, index: usize, mode: u32, values: &[u64]) -> HexState {
    let mut s = HexState::zeroed();
    // A nonzero predicate seed detects accidental writes to neighbouring
    // bytes. P3 supplies signed scale values at both ends of the i8 range.
    let scale = [0, 1, 0xff, 0x7f, 0x80, 0x40, 0xc0, 0x81][index % 8];
    s.w[I_PRED] = (scale << 24) | 0x00ab_55aa;
    s.w[I_USR] = (mode << 22) | [0, 1, 0x04, 0x0b, 0x11][index % 5];
    let a = values[index];
    let b = values[(index * 17 + 5) % values.len()];
    let c = values[(index * 23 + 3) % values.len()];
    if pair {
        for (dst, bits) in s.w[..6].chunks_exact_mut(2).zip([a, b, c]) {
            dst[0] = bits as u32;
            dst[1] = (bits >> 32) as u32;
        }
    } else {
        s.w[1] = a as u32;
        s.w[2] = b as u32;
        s.w[4] = c as u32;
    }
    s
}

fn compare_modes(pair: bool, forms: &[&str]) {
    let values = operands(pair);
    let mut inputs = Vec::new();
    for mode in 0..4 {
        for i in 0..values.len() {
            inputs.push(input(pair, i, mode, &values));
        }
    }
    compare_inputs(forms, &inputs);
}

fn compare_inputs(forms: &[&str], inputs: &[HexState]) {
    let Some(oracle) = oracle_path() else {
        return oracle_wire::unavailable("Hexagon FP oracle unavailable");
    };
    let packets: Vec<_> = forms.iter().map(|form| format!("{{ {form} }}")).collect();
    let Some(encodings) = assemble_packets(&packets) else {
        return oracle_wire::unavailable("Hexagon assembler unavailable");
    };
    assert_eq!(encodings.len(), forms.len());
    let mut cases = Vec::new();
    for words in &encodings {
        assert_eq!(words.len(), 1);
        cases.extend(inputs.iter().map(|state| (words.clone(), state.clone())));
    }
    let per_form = inputs.len();
    assert_eq!(cases.len(), forms.len() * per_form);
    let expected = run_oracle(&oracle, &cases);
    assert_eq!(expected.len(), cases.len());
    let mut memory = FlatMemory::new(0x100);
    let mut interpreter = SmirInterpreter::new();
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    let mut native_counts = [0u64; 3];
    for (index, (words, form)) in encodings.iter().zip(forms).enumerate() {
        let functions = [OptLevel::O0, OptLevel::O1, OptLevel::O2]
            .map(|level| (level, fixture::function(words, level)));
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let mut native = std::array::from_fn::<_, 3, _>(|_| {
            fixture::machine(words[0], 0, CODE_ADDR, Endianness::Little).0
        });
        let range = (index * per_form)..((index + 1) * per_form);
        for ((_, state), reference) in cases[range.clone()].iter().zip(&expected[range]) {
            let detail = || {
                format!(
                    "{form}, inputs={:08x?} p={:08x} usr={:08x}",
                    &state.w[..6],
                    state.w[I_PRED],
                    state.w[I_USR]
                )
            };
            let cpu = run_rax(words, state).unwrap_or_else(|| panic!("CPU rejected {}", detail()));
            assert_eq!(cpu.w[..=I_USR], reference.w[..=I_USR], "CPU {}", detail());
            let before = rax_regs_from_state(state);
            for (_position, (level, function)) in functions.iter().enumerate() {
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                {
                    let jit = &mut native[_position];
                    jit.set_state(&CpuState::hexagon(before.clone())).unwrap();
                    let exit = jit.step_jit(*level).unwrap();
                    assert!(exit.is_none(), "JIT {level:?} {exit:?} {}", detail());
                    let result = fixture::regs(jit);
                    assert_eq!(result.r, reference.w[..NREG], "JIT {level:?} {}", detail());
                    assert_eq!(
                        u32::from_le_bytes(result.p),
                        reference.w[I_PRED],
                        "JIT {level:?} {}",
                        detail()
                    );
                    assert_eq!(
                        result.usr(),
                        reference.w[I_USR],
                        "JIT {level:?} {}",
                        detail()
                    );
                    assert_eq!(result.pc(), CODE_ADDR + 4);
                }
                let mut ctx = fixture::context(&before);
                let result = interpreter.execute_block(
                    &mut ctx,
                    &mut memory,
                    function.entry_block().unwrap(),
                );
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{level:?} {result:?} {}",
                    detail()
                );
                assert_eq!(ctx.insn_count, 1, "{level:?} {}", detail());
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.r, reference.w[..NREG], "{level:?} {}", detail());
                assert_eq!(
                    u32::from_le_bytes(h.p),
                    reference.w[I_PRED],
                    "{level:?} {}",
                    detail()
                );
                assert_eq!(h.usr, reference.w[I_USR], "{level:?} {}", detail());
            }
        }
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        for (total, cpu) in native_counts.iter_mut().zip(&native) {
            *total += cpu.jit_stats().native_packets;
        }
    }
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        eprintln!(
            "Hexagon native FP O0/O1/O2 {native_counts:?} of {}",
            cases.len()
        );
        if std::env::var_os("RAX_NO_JIT").is_some() {
            assert_eq!(native_counts, [0; 3]);
        } else {
            assert_eq!(native_counts, [cases.len() as u64; 3]);
        }
    }
    eprintln!(
        "[hexagon_float_diff] {} encodings, {} QEMU cases, CPU and SMIR O0/O1/O2",
        forms.len(),
        cases.len()
    );
}

#[test]
fn single_source_and_word_conversions() {
    compare_modes(
        false,
        &[
            "p0 = sfcmp.eq(r1,r2)",
            "p0 = sfcmp.ge(r1,r2)",
            "p0 = sfcmp.gt(r1,r2)",
            "p0 = sfcmp.uo(r1,r2)",
            "p0 = sfclass(r1,#5)",
            "r4 = sfadd(r1,r2)",
            "r4 = sfsub(r1,r2)",
            "r4 = sfmpy(r1,r2)",
            "r4 = sfmax(r1,r2)",
            "r4 = sfmin(r1,r2)",
            "r4 += sfmpy(r1,r2)",
            "r4 += sfmpy(r1,r2):lib",
            "r4 -= sfmpy(r1,r2)",
            "r4 -= sfmpy(r1,r2):lib",
            "r4 += sfmpy(r1,r2,p3):scale",
            "r4 = sffixupd(r1,r2)",
            "r4 = sffixupn(r1,r2)",
            "r4 = sffixupr(r1)",
            "r4,p0 = sfinvsqrta(r1)",
            "r4,p0 = sfrecipa(r1,r2)",
            "r4 = convert_sf2w(r1)",
            "r4 = convert_sf2w(r1):chop",
            "r4 = convert_sf2uw(r1)",
            "r4 = convert_sf2uw(r1):chop",
            "r5:4 = convert_sf2d(r1)",
            "r5:4 = convert_sf2d(r1):chop",
            "r5:4 = convert_sf2ud(r1)",
            "r5:4 = convert_sf2ud(r1):chop",
            "r5:4 = convert_sf2df(r1)",
            "r4 = convert_w2sf(r1)",
            "r4 = convert_uw2sf(r1)",
            "r5:4 = convert_w2df(r1)",
            "r5:4 = convert_uw2df(r1)",
        ],
    );
}

#[test]
fn double_source_and_pair_conversions() {
    compare_modes(
        true,
        &[
            "p0 = dfcmp.eq(r1:0,r3:2)",
            "p0 = dfcmp.ge(r1:0,r3:2)",
            "p0 = dfcmp.gt(r1:0,r3:2)",
            "p0 = dfcmp.uo(r1:0,r3:2)",
            "p0 = dfclass(r1:0,#5)",
            "r5:4 = dfadd(r1:0,r3:2)",
            "r5:4 = dfsub(r1:0,r3:2)",
            "r5:4 = dfmax(r1:0,r3:2)",
            "r5:4 = dfmin(r1:0,r3:2)",
            "r5:4 = dfmpyfix(r1:0,r3:2)",
            "r5:4 += dfmpyhh(r1:0,r3:2)",
            "r4 = convert_df2w(r1:0)",
            "r4 = convert_df2w(r1:0):chop",
            "r4 = convert_df2uw(r1:0)",
            "r4 = convert_df2uw(r1:0):chop",
            "r5:4 = convert_df2d(r1:0)",
            "r5:4 = convert_df2d(r1:0):chop",
            "r5:4 = convert_df2ud(r1:0)",
            "r5:4 = convert_df2ud(r1:0):chop",
            "r4 = convert_df2sf(r1:0)",
            "r4 = convert_d2sf(r1:0)",
            "r4 = convert_ud2sf(r1:0)",
            "r5:4 = convert_d2df(r1:0)",
            "r5:4 = convert_ud2df(r1:0)",
        ],
    );
}

#[test]
fn classification_all_masks_signed_categories_and_signaling_nans() {
    for pair in [false, true] {
        let values: &[u64] = if pair {
            &[
                0,
                1,
                1 << 52,
                0x7ff0_0000_0000_0000,
                0x7ff0_0000_0000_0001,
                0x7ff8_0000_0000_0001,
            ]
        } else {
            &[0, 1, 1 << 23, 0x7f80_0000, 0x7f80_0001, 0x7fc0_0001]
        };
        let mut inputs = Vec::new();
        for sign in [0, if pair { 1u64 << 63 } else { 1 << 31 }] {
            for &value in values {
                let bits = value | sign;
                let mut state = HexState::zeroed();
                state.w[usize::from(!pair)] = bits as u32;
                if pair {
                    state.w[1] = (bits >> 32) as u32;
                }
                state.w[I_USR] = 0x00c0_0021;
                state.w[I_PRED] = 0x7f01_80fe;
                inputs.push(state);
            }
        }
        let source = if pair { "dfclass(r1:0" } else { "sfclass(r1" };
        let forms: Vec<_> = (0..32)
            .map(|mask| format!("p2 = {source},#{mask})"))
            .collect();
        let refs: Vec<_> = forms.iter().map(String::as_str).collect();
        compare_inputs(&refs, &inputs);
    }
}

#[test]
fn seed_tables_cover_every_byte_and_adjustment_boundary() {
    let mut inputs = Vec::new();
    for index in 0..128 {
        for low_bits in [0, 0xffff] {
            let mut s = HexState::zeroed();
            // The square-root index includes the low exponent bit. Use
            // exponents 126 and 127 so the fixup leaves them unchanged.
            s.w[1] = 0x3f00_0000 | (index << 17) | low_bits;
            s.w[2] = 0x3f80_0000 | (index << 16) | low_bits;
            s.w[I_PRED] = 0x8001_fe55;
            inputs.push(s);
        }
    }
    // Neighbours of every reciprocal adjustment threshold. Use both
    // signs and nonzero low fractions, including denormal inputs.
    for (n, d) in [
        (23, 127),
        (24, 127),
        (230, 127),
        (231, 127),
        (25, 20),
        (26, 20),
        (60, 1),
        (60, 2),
        (220, 252),
        (220, 253),
        (0, 0),
        (1, 254),
    ] {
        for sign in [0, 0x8000_0000] {
            let mut s = HexState::zeroed();
            s.w[1] = (n << 23) | 1;
            s.w[2] = (d << 23) | sign | 0x70_0001;
            s.w[I_PRED] = 0xff00_aa55;
            inputs.push(s);
        }
    }
    compare_inputs(
        &[
            "r4,p1=sfrecipa(r1,r2)",
            "r4,p1=sfinvsqrta(r1)",
            "r4=sffixupn(r1,r2)",
            "r4=sffixupd(r1,r2)",
            "r4=sffixupr(r1)",
        ],
        &inputs,
    );
}

#[test]
fn all_signed_scale_bytes_after_exact_fused_cancellation() {
    let mut inputs = Vec::new();
    for scale in 0..=255 {
        for mode in 0..4 {
            let mut s = HexState::zeroed();
            // (1+2^-23)(1-2^-23)-1 is exactly -2^-46. Premature
            // rounding of the 48-bit product can erase the entire sum.
            s.w[1] = 0x3f80_0001;
            s.w[2] = 0x3f7f_fffe;
            s.w[4] = 0xbf80_0000;
            s.w[I_PRED] = (scale << 24) | 0x00aa_ff01;
            s.w[I_USR] = mode << 22;
            inputs.push(s);
        }
    }
    compare_inputs(&["r4+=sfmpy(r1,r2,p3):scale"], &inputs);
}

#[test]
fn high_product_partial_carry_and_alignment_residues() {
    let mut inputs = Vec::new();
    for (a, b) in [
        (0x3ff0_0000_0000_0000u64, 0x3ff0_0000_0000_0000u64),
        (0x3fff_ffff_ffff_ffff, 0xbfff_ffff_ffff_fffe),
        (0x0010_0000_0000_0000, 0xbfe0_0000_0000_0000),
        (0x7fef_ffff_ffff_ffff, 0x4000_0000_0000_0000),
        (0x3ff0_0000_0000_0000, 0x3c90_0000_0000_0001),
        (0x3ff0_0000_0000_0000, 0x3bb0_0000_0000_0001),
        (0x3ff0_0000_0000_0000, 0x8000_0000_0000_0001),
    ] {
        for acc in [0, 1, 0x1fff, 0x2000, 0x0010_0000, 0x0010_0001, u64::MAX] {
            for mode in 0..4 {
                let mut s = HexState::zeroed();
                for (pair, value) in s.w[..6].chunks_exact_mut(2).zip([a, b, acc]) {
                    pair[0] = value as u32;
                    pair[1] = (value >> 32) as u32;
                }
                s.w[I_USR] = mode << 22;
                inputs.push(s);
            }
        }
    }
    compare_inputs(
        &[
            "r5:4+=dfmpyhh(r1:0,r3:2)",
            "r5:4=dfadd(r1:0,r3:2)",
            "r5:4=dfsub(r1:0,r3:2)",
        ],
        &inputs,
    );
}
