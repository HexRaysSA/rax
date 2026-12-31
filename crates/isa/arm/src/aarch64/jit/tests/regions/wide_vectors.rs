//! SVE instructions on vectors of 256 bits in native code, compared with the
//! interpreter. LLVM 23 gave the instruction words.

use super::encodings::{Side, difference, permit_vectors, run_region};
use super::*;
use crate::aarch64::jit::plan::Planner;
use crate::aarch64::jit::tests::walker::{Random, a64_encodings};
use crate::aarch64::jit::words::is_scalable;
use rax_model_arm::common::cpu::ArmError;

const SOURCE: u64 = USER_DATA + 0x40;
const DESTINATION: u64 = USER_DATA + 0x800;

const PTRUE_P0: u32 = 0x2518_e3e0; // ptrue p0.b

fn setup() -> Setup {
    Setup {
        features: ArmFeatures::armv9_2_base(),
        ..Setup::at(1)
    }
}

/// Instructions of a region that the CPU executed.
fn interpreted(cpu: &AArch64Cpu) -> u64 {
    let stats = cpu.jit.stats.as_ref().unwrap();
    stats.fallback_instructions + stats.helped_instructions
}

#[test]
fn every_form_matches_the_interpreter() {
    const WORDS_PER_ENCODING: usize = 40;
    let mut sides = [true, false].map(|jit| {
        let mut side = Side::with_every_extension(Setup::at(1).sctlr, jit);
        side.cpu.set_wide_vectors(true);
        side
    });
    let registers = sides[0].cpu.sysregs.clone();
    let mut random = Random(0x256);
    let mut native_forms = 0;
    for encoding in a64_encodings() {
        for _ in 0..WORDS_PER_ENCODING {
            let word = encoding.word(&mut random);
            if !is_scalable(word) {
                continue;
            }
            let seed = random.next();
            let el = random.below(2) as u8;
            let context = format!("{} {word:#010x} at EL{el}, seed {seed:#x}", encoding.name);
            for side in &mut sides {
                // An earlier word may have taken an exception.
                side.cpu.sysregs = registers.clone();
                side.prepare_wide(word, el, seed);
            }
            let [native, direct] = &mut sides;
            let planned = Planner::new(&mut native.cpu).plan(CODE, word);
            let is_interpreted = planned.calls_interpreter(native.cpu.config.features);
            let attempts = run_region(&mut native.cpu);
            for attempt in 0..attempts {
                let result = direct.cpu.step_system();
                assert!(result.is_ok(), "{context}, step {attempt}: {result:?}");
            }
            assert_eq!(difference(native, direct), None, "{context}");
            if attempts == 0 {
                // The interpreter does not have the form either.
                let result = direct.cpu.step_system();
                let is_unsupported = matches!(result, Err(ArmError::UnsupportedExecutionState(_)));
                assert!(
                    is_unsupported || took_exception(&direct.cpu),
                    "{context}: not compiled"
                );
            } else if is_interpreted {
                let is_undefined = exception_class(&direct.cpu) == EC_UNKNOWN;
                assert!(
                    took_exception(&direct.cpu) && is_undefined,
                    "{context}: the interpreter runs it"
                );
            } else {
                native_forms += 1;
            }
        }
    }
    assert!(native_forms > 1700, "only {native_forms} native words");
}

/// Loads and stores of vectors around the end of a page whose neighbour is
/// unmapped or read-only, with predicates that select some elements before or
/// behind it.
#[test]
fn accesses_at_the_end_of_a_page_have_the_effect_of_the_interpreter() {
    const PREDICATES: [u32; 6] = [u32::MAX, 0, 0xffff, 0xffff_0000, 0x0000_0101, 0x1111_1111];
    let words = [
        0x8580_4001, // ldr z1, [x0]
        0xe580_4001, // str z1, [x0]
        0xa400_a001, // ld1b {z1.b}, p0/z, [x0]
        0xa420_a001, // ld1b {z1.h}, p0/z, [x0]
        0xa5a0_a001, // ld1sb {z1.s}, p0/z, [x0]
        0xa500_a001, // ld1sh {z1.d}, p0/z, [x0]
        0xa540_a001, // ld1w {z1.s}, p0/z, [x0]
        0xa5e0_a001, // ld1d {z1.d}, p0/z, [x0]
        0xe400_e001, // st1b {z1.b}, p0, [x0]
        0xe420_e001, // st1b {z1.h}, p0, [x0]
        0xe4a0_e001, // st1h {z1.h}, p0, [x0]
        0xe440_e001, // st1b {z1.s}, p0, [x0]
        0xe4e0_e001, // st1h {z1.d}, p0, [x0]
        0xe540_e001, // st1w {z1.s}, p0, [x0]
        0xe5e0_e001, // st1d {z1.d}, p0, [x0]
    ];
    // The pages behind these are unmapped and read-only.
    for (end, name) in [(MAPPED_END, "unmapped"), (VECTORS, "read-only")] {
        for word in words {
            for predicate in PREDICATES {
                for distance in [0, 1, 4, 16, 17, 31, 32, 40] {
                    let context = format!(
                        "{word:#010x}, {distance} bytes before the {name} page, P0 = {predicate:#x}"
                    );
                    // The first access puts the page in the TLB.
                    let program = [word, 0xaa04_03e0, word, ADD_X0_1]; // mov x0, x4
                    compare(&context, setup(), &program, |cpu| {
                        permit_vectors(cpu);
                        cpu.set_wide_vectors(true);
                        cpu.set_x(0, SOURCE);
                        cpu.set_x(4, end - distance);
                        cpu.set_z_upper(1, 0x1f1e_1d1c_1b1a_1918_1716_1514_1312_1110);
                        cpu.sve_p[0] = predicate;
                    });
                }
            }
        }
    }
}

#[test]
fn both_halves_of_a_vector_are_added() {
    let program = [
        PTRUE_P0,
        0x04c0_0040, // add z0.d, p0/m, z0.d, z2.d
        0x04e0_e3e3, // cntd x3
        ADD_X0_1,
    ];
    for (wide, upper, doublewords) in [(false, 5, 2), (true, 5 + 7, 4)] {
        let name = format!("wide {wide}");
        let cpu = compare(&name, setup(), &program, |cpu| {
            permit_vectors(cpu);
            cpu.set_wide_vectors(wide);
            cpu.set_z_upper(0, 5);
            cpu.set_z_upper(2, 7);
        });
        assert_eq!(cpu.z_upper(0), upper, "{name}");
        assert_eq!(cpu.get_x(3), doublewords, "{name}");
        let program = program.len() as u64;
        assert_eq!(native_instructions(&cpu), program, "{name}: native");
        assert_eq!(interpreted(&cpu), 0, "{name}: interpreted");
    }
}

/// A region is only for one length of the vectors.
#[test]
fn another_vector_length_has_other_code() {
    let program = [
        0x04a0_e3e3, // cntw x3
        ADD_X0_1,
    ];
    let mut cpu = setup().cpu(&program, true);
    permit_vectors(&mut cpu);
    for (pass, wide) in [false, true, false, true].into_iter().enumerate() {
        cpu.set_wide_vectors(wide);
        cpu.set_pc(CODE);
        run_until(&mut cpu, CODE + 8, "cntw");
        let words = if wide { 8 } else { 4 };
        assert_eq!(cpu.get_x(3), words, "pass {pass}");
        assert_eq!(native_instructions(&cpu), 2 * (pass as u64 + 1));
    }
}

#[test]
fn a_loop_over_arrays_processes_whole_vectors() {
    // for (i = 0; i < n; i++) y[i] += x[i];
    let program = [
        0x25a2_1fe0, // whilelo p0.s, xzr, x2
        0x5400_0120, // b.none end
        0xa540_a001, // loop: ld1w {z1.s}, p0/z, [x0]
        0xa540_a022, // ld1w {z2.s}, p0/z, [x1]
        0x0480_0041, // add z1.s, p0/m, z1.s, z2.s
        0xe540_e021, // st1w {z1.s}, p0, [x1]
        0x0420_5020, // addvl x0, x0, #1
        0x0421_5021, // addvl x1, x1, #1
        0x04a0_e3e3, // cntw x3
        0x8b03_0084, // add x4, x4, x3
        0x25a2_1c80, // whilelo p0.s, x4, x2
        0x54ff_fec4, // b.first loop
    ];
    let word = |cpu: &AArch64Cpu, address: u64| {
        let mut bytes = [0; 4];
        cpu.memory.read(PHYSICAL + address, &mut bytes).unwrap();
        u32::from_le_bytes(bytes)
    };
    let initial = setup().cpu(&[], false);
    for length in [0, 1, 7, 8, 9, 63, 200] {
        let context = format!("sum of {length} words");
        let cpu = compare(&context, setup(), &program, |cpu| {
            permit_vectors(cpu);
            cpu.set_wide_vectors(true);
            cpu.set_x(0, SOURCE);
            cpu.set_x(1, DESTINATION);
            cpu.set_x(2, length);
            cpu.set_x(4, 0);
        });
        assert!(!took_exception(&cpu), "{context}: exception");
        assert_eq!(cpu.get_x(4), length.next_multiple_of(8), "{context}");
        for index in 0..=length {
            let [x, y] = [SOURCE, DESTINATION].map(|array| word(&initial, array + 4 * index));
            let expected = if index < length { x.wrapping_add(y) } else { y };
            let stored = word(&cpu, DESTINATION + 4 * index);
            assert_eq!(stored, expected, "{context}, word {index}");
        }
        // The first accesses fill the TLB.
        assert!(interpreted(&cpu) <= 3, "{context}: {}", interpreted(&cpu));
    }
}
