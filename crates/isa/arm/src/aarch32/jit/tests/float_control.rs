//! Tests of the floating-point control bits across blocks.
//!
//! Advanced SIMD arithmetic rounds to the nearest number and flushes
//! subnormal numbers whatever the FPSCR says. A host with one control
//! register for both kinds of arithmetic switches it, and blocks agree on
//! what the register holds when a jump connects them.

use super::differential::interpret;
use super::env::{CODE, TestEnv};
use crate::aarch32::jit::{RegionJit, RunExit};
use rax_core::guest::Aarch32Isa;

/// Vector loops between scalar code, with a callout in one of the blocks.
const PROGRAM: [u32; 18] = [
    0xee31_0a02, // start: vadd.f32 s0, s2, s4
    0xe3a0_1005, // mov r1, #5
    0xf208_8d4a, // loop: vadd.f32 q4, q4, q5
    0xe251_1001, // subs r1, r1, #1
    0x1aff_fffc, // bne loop
    0xe312_0001, // tst r2, #1
    0x0a00_0004, // beq skip
    0xf208_cd5a, // vmla.f32 q6, q4, q5
    0xe312_0002, // tst r2, #2
    0x0a00_0001, // beq skip
    0xee0d_2f50, // mcr p15, 0, r2, c13, c0, 2
    0xf20c_ed4a, // vadd.f32 q7, q6, q5
    0xe282_2001, // skip: add r2, r2, #1
    0xee40_0a21, // vmla.f32 s1, s0, s3
    0xe352_0028, // cmp r2, #40
    0x0e70_2aa1, // vaddeq.f32 s5, s1, s3
    0x1aff_ffee, // bne start
    0xeaff_fffe, // b .
];

/// Words that give inexact sums, and subnormal numbers.
const VALUES: [f32; 5] = [1.0 / 3.0, 3.0e-9, 1.0e-39, -7.0e-40, 1.000_000_1];

#[test]
fn blocks_agree_on_the_control_bits() {
    // Round to nearest, up, down and to zero; then with flush to zero and
    // default NaNs, for which both kinds of arithmetic have the same bits.
    for control in [0, 1 << 22, 2 << 22, 3 << 22, 3 << 24, 3 << 24 | 3 << 22] {
        let mut start = TestEnv::new(Aarch32Isa::V7A);
        start.load_words(CODE, &PROGRAM);
        start.cpu.vfp.write_fpscr(control);
        for (index, register) in start.cpu.vfp.dregs.iter_mut().enumerate() {
            let word = |index: usize| u64::from(VALUES[index % VALUES.len()].to_bits());
            *register = word(index) | word(index + 2) << 32;
        }
        // Small budgets enter the code at every block.
        for budget in [1000, 7, 13, 29] {
            let mut jit = RegionJit::new();
            jit.set_threshold(1);
            jit.set_verify(false);
            let (mut actual, mut expected) = (start.clone(), start.clone());
            for run in 0..1000 / budget {
                assert_eq!(jit.run(&mut actual, budget), RunExit::Budget);
                interpret(&mut expected, budget);
                assert_eq!(
                    actual.observe(),
                    expected.observe(),
                    "control {control:#x}, run {run} of {budget} instructions"
                );
            }
            if budget == 1000 {
                let stats = jit.stats();
                assert!(stats.native_instructions > 900, "{stats:?}");
            }
        }
        // The host has its own control bits again.
        let tiny = std::hint::black_box(f32::MIN_POSITIVE) / std::hint::black_box(2.0);
        assert_ne!(tiny.to_bits(), 0);
        let third = std::hint::black_box(1.0f32) / std::hint::black_box(3.0f32);
        assert_eq!(third.to_bits(), 0x3eaa_aaab);
    }
}
