//! Forms that the lifter leaves to the interpreter because the IR operations
//! would give another result, next to the closest forms that it lifts.

use super::*;
use crate::lift::SmirLifter;

const PC: u64 = 0x1_0000;

fn try_lift(word: u32) -> Result<LiftResult, LiftError> {
    let mut context = LiftContext::new(SourceArch::Aarch64);
    Aarch64Lifter::new().lift_insn(PC, &word.to_le_bytes(), &mut context)
}

fn lift(word: u32) -> Vec<OpKind> {
    let lifted = try_lift(word).unwrap_or_else(|error| panic!("{word:#010x}: {error}"));
    lifted.ops.into_iter().map(|op| op.kind).collect()
}

fn assert_interpreted(words: &[u32]) {
    for &word in words {
        let result = try_lift(word);
        assert!(
            matches!(result, Err(LiftError::Unsupported { addr: PC, .. })),
            "{word:#010x}: {result:?}"
        );
    }
}

#[test]
fn load_pair_signed_word_is_one_access_to_two_words() {
    for word in [
        0x6940_0c22, // ldpsw x2, x3, [x1]
        0x68c1_0c22, // ldpsw x2, x3, [x1], #8
        0x69c1_0c22, // ldpsw x2, x3, [x1, #8]!
        0x6940_0422, // ldpsw x2, x1, [x1]
        0x6940_0821, // ldpsw x1, x2, [x1]
        0x6940_0fff, // ldpsw xzr, x3, [sp]
    ] {
        let ops = lift(word);
        let accesses: Vec<_> = ops.iter().filter(|op| op.reads_memory()).collect();
        let [OpKind::LoadPair { dst1, dst2, .. }] = accesses[..] else {
            panic!("{word:#010x}: {ops:?}");
        };
        let extended = ops.iter().filter_map(|op| match op {
            OpKind::SignExtend {
                src,
                from_width: OpWidth::W32,
                to_width: OpWidth::W64,
                ..
            } => Some(src),
            _ => None,
        });
        assert!(extended.eq([dst1, dst2]), "{word:#010x}: {ops:?}");
    }
}

#[test]
fn loads_into_their_writeback_base_are_interpreted() {
    assert_interpreted(&[
        0x7897_b58c, // ldrsh x12, [x12], #-133
        0xf840_0421, // ldr x1, [x1], #0
        0xf840_8421, // ldr x1, [x1], #8
        0xf840_8c21, // ldr x1, [x1, #8]!
        0xa8c1_0821, // ldp x1, x2, [x1], #16
        0xa8c1_0422, // ldp x2, x1, [x1], #16
    ]);
    for word in [
        0xf840_8422, // ldr x2, [x1], #8
        0xf840_0021, // ldur x1, [x1]
        0xf840_87ff, // ldr xzr, [sp], #8
        0xa940_0821, // ldp x1, x2, [x1]
        0xa8c1_0fe2, // ldp x2, x3, [sp], #16
    ] {
        assert!(!lift(word).is_empty(), "{word:#010x}");
    }
}

#[test]
fn pre_indexed_stores_of_their_base_are_interpreted() {
    assert_interpreted(&[
        0xf800_8c21, // str x1, [x1, #8]!
        0xb800_8c21, // str w1, [x1, #8]!
        0x7800_8c21, // strh w1, [x1, #8]!
        0x3800_8c21, // strb w1, [x1, #8]!
        0xa981_0821, // stp x1, x2, [x1, #16]!
        0xa981_0422, // stp x2, x1, [x1, #16]!
        0x2981_0422, // stp w2, w1, [x1, #8]!
    ]);
    for word in [
        0xf800_8421, // str x1, [x1], #8
        0xf900_0421, // str x1, [x1, #8]
        0xf800_8c22, // str x2, [x1, #8]!
        0xf81f_0fff, // str xzr, [sp, #-16]!
        0xa881_0821, // stp x1, x2, [x1], #16
        0xa981_0c22, // stp x2, x3, [x1, #16]!
        0xa981_0fff, // stp xzr, x3, [sp, #16]!
        0xfc00_8c21, // str d1, [x1, #8]!
        0xad81_0821, // stp q1, q2, [x1, #32]!
    ] {
        assert!(!lift(word).is_empty(), "{word:#010x}");
    }
}

#[test]
fn load_pairs_with_equal_destinations_are_interpreted() {
    assert_interpreted(&[
        0xa940_0822, // ldp x2, x2, [x1]
        0x2940_0822, // ldp w2, w2, [x1]
        0x6940_0822, // ldpsw x2, x2, [x1]
        0xa856_5bf6, // ldnp x22, x22, [sp, #352]
        0xa940_7c3f, // ldp xzr, xzr, [x1]
        0xad40_0822, // ldp q2, q2, [x1]
    ]);
    // stp x2, x2, [x1]
    assert!(try_lift(0xa900_0822).is_ok());
}

#[test]
fn scalar_minimum_and_maximum_lift_only_as_the_number_forms() {
    assert_interpreted(&[
        0x1e22_4820, // fmax s0, s1, s2
        0x1e62_4820, // fmax d0, d1, d2
        0x1e22_5820, // fmin s0, s1, s2
        0x1e62_5820, // fmin d0, d1, d2
        0x1e27_4020, // frintx s0, s1
        0x1e67_4020, // frintx d0, d1
        0x7e30_c820, // fmaxnmp s0, v1.2s
        0x7e70_d820, // faddp d0, v1.2d
        0x7eb0_f820, // fminp s0, v1.2s
    ]);
    for (word, is_maximum) in [
        (0x1e22_6820, true),  // fmaxnm s0, s1, s2
        (0x1e62_7820, false), // fminnm d0, d1, d2
    ] {
        let ops = lift(word);
        let lifted_as_maximum = ops.iter().any(|op| matches!(op, OpKind::FMax { .. }));
        let lifted_as_minimum = ops.iter().any(|op| matches!(op, OpKind::FMin { .. }));
        assert_eq!(
            (lifted_as_maximum, lifted_as_minimum),
            (is_maximum, !is_maximum),
            "{word:#010x}: {ops:?}"
        );
    }
}

#[test]
fn only_the_e_form_of_a_comparison_signals_quiet_nans() {
    for (word, signals, with_zero) in [
        (0x1e22_2020, false, false), // fcmp s1, s2
        (0x1e22_2030, true, false),  // fcmpe s1, s2
        (0x1e62_2020, false, false), // fcmp d1, d2
        (0x1e62_2030, true, false),  // fcmpe d1, d2
        (0x1e20_2028, false, true),  // fcmp s1, #0.0
        (0x1e60_2038, true, true),   // fcmpe d1, #0.0
    ] {
        let ops = lift(word);
        let comparisons: Vec<_> = ops
            .iter()
            .filter_map(|op| match op {
                OpKind::FCmp {
                    src2, signaling, ..
                } => Some((*signaling, *src2 == VReg::Imm(0))),
                _ => None,
            })
            .collect();
        assert_eq!(comparisons, [(signals, with_zero)], "{word:#010x}: {ops:?}");
    }
}
