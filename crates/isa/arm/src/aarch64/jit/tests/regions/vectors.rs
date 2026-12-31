//! Advanced SIMD and floating-point instructions with FPCR at its reset value
//! and mostly ordinary operands, compared with the interpreter.
//!
//! Native code asks the CPU for special operands and for other values of FPCR,
//! which the sweep over all encodings prefers. These operands instead have
//! exact, inexact and tied results close to the limits of the integers.

use std::collections::BTreeMap;

use super::encodings::{Side, difference};
use super::*;
use crate::aarch64::jit::plan::{Execution, Planner};
use crate::aarch64::jit::tests::walker::{Random, a64_encodings};
use rax_smir::ir::ops::{ArmRuntimeOp, OpKind};

/// Words per encoding, unless `RAX_A64_JIT_VECTOR_WORDS` is set.
const WORDS_PER_ENCODING: u64 = 48;
/// Repetitions of the instruction in a program, each on the results of the ones
/// before it.
const REPETITIONS: usize = 3;

fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |value| value.parse().unwrap())
}

/// An integer, a multiple of one half, or a number next to one of them or to a
/// power of two up to 2^65.
fn number(random: &mut Random) -> f64 {
    let whole = match random.below(4) {
        0 => random.below(20) as f64,
        1 => random.below(1 << 24) as f64,
        2 => 2f64.powi(random.below(66) as i32),
        _ => random.next() as f64 / 2f64.powi(random.below(66) as i32),
    };
    let moved = whole + [0.0, 0.0, 0.5, 0.25, -0.5][random.below(5) as usize];
    if random.below(2) == 0 { moved } else { -moved }
}

/// The bits of one element. Neighbors of a number differ in the last place.
fn element(random: &mut Random, bits: u32) -> u64 {
    let number = number(random);
    let step = [0, 0, 0, 1, u64::MAX][random.below(5) as usize];
    match bits {
        32 => (number as f32).to_bits().wrapping_add(step as u32).into(),
        64 => number.to_bits().wrapping_add(step),
        // Small integers, or halfwords and bytes at the limits of saturation.
        _ => {
            let any = random.next();
            random.pick(&[0, 1, 2, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, any])
        }
    }
}

/// The bits of a finite number of half precision, mostly between 2^-6 and 2^8.
fn half(random: &mut Random) -> u64 {
    let exponent = if random.below(8) == 0 {
        random.below(31)
    } else {
        9 + random.below(14)
    };
    let fraction = random.next() & random.pick(&[0, 0x200, 0x3f8, 0x3ff]);
    random.below(2) << 15 | exponent << 10 | fraction
}

fn vector(random: &mut Random) -> u128 {
    let bits = random.pick(&[16, 16, 32, 32, 64, 64]);
    let halves = bits == 16 && random.below(3) != 0;
    (0..128).step_by(bits as usize).fold(0, |value, shift| {
        let element = if halves {
            half(random)
        } else {
            element(random, bits) & (u64::MAX >> (64 - bits))
        };
        value | u128::from(element) << shift
    })
}

/// Fill the registers with ordinary numbers and put `word` at the PC.
fn prepare(side: &mut Side, word: u32, seed: u64) {
    side.prepare(word, 1, seed);
    let random = &mut Random(seed ^ 0x0f10);
    let cpu = &mut side.cpu;
    for index in 0..REPETITIONS as u64 {
        let address = PHYSICAL + CODE + 4 * index;
        cpu.memory.write_u32(address, word).unwrap();
    }
    let end = PHYSICAL + CODE + 4 * REPETITIONS as u64;
    cpu.memory.write_u32(end, ADD_X0_1).unwrap();
    cpu.memory.write_u32(end + 4, UDF).unwrap();
    cpu.clear_jit_cache();
    cpu.fpcr = 0;
    cpu.fpsr = 0;
    for index in 0..32 {
        cpu.set_simd(index, vector(random));
    }
    for index in (0..31).step_by(2) {
        let value = number(random);
        cpu.set_x(index, value as i64 as u64);
    }
}

/// Whether native code computes the data-processing instruction `word` of
/// Advanced SIMD, floating point or SVE.
pub(super) fn is_native_vector(cpu: &AArch64Cpu, word: u32) -> bool {
    let is_vector = word >> 25 & 7 == 7 || word >> 25 & 15 == 0b0010;
    let planned = is_vector.then(|| Planner::new(cpu).plan(CODE, word));
    planned.is_some_and(|planned| {
        let other = planned.ops.iter().any(|op| {
            op.kind.reads_memory()
                || op.kind.writes_memory()
                || matches!(op.kind, OpKind::ArmRuntime(ArmRuntimeOp::Execute { .. }))
        });
        planned.execution == Execution::Native && !other
    })
}

#[test]
fn ordinary_vector_operands_have_the_results_of_the_interpreter() {
    let words = setting("RAX_A64_JIT_VECTOR_WORDS", WORDS_PER_ENCODING);
    let random = &mut Random(setting("RAX_A64_JIT_SWEEP_SEED", 0));
    let sides = || [true, false].map(|jit| Side::with_every_extension(SCTLR_M, jit));
    let mut current = sides();
    let mut failures = BTreeMap::<String, String>::new();
    // Instructions by encoding that ran, and that needed the CPU.
    let mut counts = BTreeMap::<String, [u64; 2]>::new();
    for encoding in &a64_encodings() {
        for index in 0..words {
            let word = encoding.word(random);
            // The many SVE encodings consist of the same few instructions.
            let is_scalable = word >> 25 & 15 == 0b0010;
            if is_scalable && index % 4 != 0 || !is_native_vector(&current[0].cpu, word) {
                continue;
            }
            let seed = random.next();
            let [native, direct] = &mut current;
            prepare(native, word, seed);
            prepare(direct, word, seed);
            let mode = native.cpu.jit_mode_tag();
            let Some(region) = native.cpu.jit_promote_head(mode) else {
                continue;
            };
            let helped = |side: &Side| side.cpu.jit.stats.as_ref().unwrap().helped_instructions;
            let before = helped(native);
            let retired = native.cpu.jit_run_fast_chain(region, 64, false).attempts;
            for _ in 0..retired {
                direct.cpu.step_system().unwrap();
            }
            let count = counts.entry(encoding.name.clone()).or_default();
            count[0] += retired;
            count[1] += helped(native) - before;
            if let Some(difference) = difference(native, direct) {
                prepare(direct, word, seed);
                let [n, m] = [5, 16].map(|field| direct.cpu.v[(word >> field) as usize & 31]);
                let context = format!("{word:#010x}, Vn {n:#x}, Vm {m:#x}: {difference}");
                failures.entry(encoding.name.clone()).or_insert(context);
                current = sides();
            }
        }
    }
    if std::env::var_os("RAX_A64_JIT_VECTOR_LIST").is_some() {
        for (name, [all, helped]) in &counts {
            println!("{name}: {helped} of {all} instructions needed the CPU");
        }
    }
    let [all, helped] = counts
        .values()
        .fold([0, 0], |sum, count| [sum[0] + count[0], sum[1] + count[1]]);
    println!(
        "{all} instructions of {} encodings, {helped} needed the CPU",
        counts.len()
    );
    let report: Vec<_> = failures
        .iter()
        .map(|(name, failure)| format!("{name}: {failure}"))
        .collect();
    assert!(report.is_empty(), "{}", report.join("\n"));
    assert!(counts.len() >= 160, "only {} encodings ran", counts.len());
}
