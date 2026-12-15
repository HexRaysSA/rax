//! Independent V68 arithmetic, conversions, predicate results and status under
//! every FPRND value. One QEMU batch supplies both direct and SMIR expectations.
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
    let Some(oracle) = oracle_path() else {
        return oracle_wire::unavailable("Hexagon FP oracle unavailable");
    };
    let packets: Vec<_> = forms.iter().map(|form| format!("{{ {form} }}")).collect();
    let Some(encodings) = assemble_packets(&packets) else {
        return oracle_wire::unavailable("Hexagon assembler unavailable");
    };
    assert_eq!(encodings.len(), forms.len());
    let values = operands(pair);
    let mut cases = Vec::new();
    for words in &encodings {
        assert_eq!(words.len(), 1);
        for mode in 0..4 {
            for i in 0..values.len() {
                cases.push((words.clone(), input(pair, i, mode, &values)));
            }
        }
    }
    let per_form = 4 * values.len();
    assert_eq!(cases.len(), forms.len() * per_form);
    let expected = run_oracle(&oracle, &cases);
    assert_eq!(expected.len(), cases.len());
    let mut memory = FlatMemory::new(0x100);
    let mut interpreter = SmirInterpreter::new();
    for (index, (words, form)) in encodings.iter().zip(forms).enumerate() {
        let functions = [OptLevel::O0, OptLevel::O1, OptLevel::O2]
            .map(|level| (level, fixture::function(words, level)));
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
            for (level, function) in &functions {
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
