//! SVE instructions on vectors as sequences of Advanced SIMD instructions, which
//! AArch64 hosts execute. The lowerer for x86-64 hosts translates them.
//!
//! The vector length of this CPU is 128 bits, so a scalable vector register is
//! the Advanced SIMD register of the same name. Most instructions compute the
//! results of all elements in a temporary register, expand the governing
//! predicate to a mask with one bit for every bit of the vector, and insert the
//! active elements. Elements that are inactive must not raise floating-point
//! exceptions, so their operands are replaced by zero.
//!
//! The module gives `None` for instructions that have no such sequence, or that
//! this host lacks an instruction for. A helper executes them.

mod builder;
mod compare;
mod float;
mod integer;
mod memory;
mod permute;
mod widening;

use super::*;
use crate::aarch64::execute::sve::admission::{Access, reserved, selected};
use builder::Builder;
use rax_smir::ir::ops::{ArmRuntimeOp, OpKind};

/// The operation for `word`, or `None` if it has none, or if a CPU with
/// `features` does not execute it as an SVE instruction.
pub(super) fn vector_operation(word: u32, features: ArmFeatures) -> Option<OpKind> {
    if word >> 25 & 15 != 0b0010
        || !features.contains(ArmFeatures::SVE)
        || reserved(word)
        || selected(word, features)?.access != Access::Sve
    {
        return None;
    }
    let mut builder = Builder::new(word);
    match word >> 24 {
        0x04 => builder.integer(),
        0x05 => builder.permutation(),
        0x24 => builder.integer_comparison(),
        0x25 => builder
            .integer_comparison()
            .or_else(|| builder.integer_with_immediate()),
        0x44 => builder
            .predicated_sve2()
            .or_else(|| builder.multiplication()),
        0x45 => builder.widening(),
        0x64 | 0x65 => builder.floating_point(),
        0x84 | 0x85 | 0xa4 | 0xa5 => builder.load(),
        0xe4 | 0xe5 => builder.store(),
        _ => None,
    }?;
    let sequence = builder.finish()?;
    #[cfg(target_arch = "x86_64")]
    if !rax_smir::lower::cross::arm::aarch64::x86_64::lowers_sequence(&sequence) {
        return None;
    }
    let operation = ArmRuntimeOp::Sequence(Box::new(sequence));
    operation.valid().then_some(OpKind::ArmRuntime(operation))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::ir::ops::{ArmSequence, ArmStep};

    fn sequence(word: u32) -> Option<ArmSequence> {
        let features = ArmFeatures::armv9_2_base() | ArmFeatures::SVE2_AES | ArmFeatures::SVE2_SHA3;
        match vector_operation(word, features)? {
            OpKind::ArmRuntime(ArmRuntimeOp::Sequence(sequence)) => Some(*sequence),
            other => panic!("{word:#010x}: {other:?}"),
        }
    }

    #[test]
    fn active_elements_are_inserted() {
        // add z1.s, p2/m, z1.s, z3.s
        let sequence = sequence(0x0480_0861).unwrap();
        let words: Vec<u32> = sequence
            .steps
            .iter()
            .filter_map(|step| match *step {
                ArmStep::Instruction { word, .. } => Some(word),
                _ => None,
            })
            .collect();
        assert_eq!(
            words,
            [
                0x4ea3_843f, // add v31.4s, v1.4s, v3.4s
                0x4e04_0c1e, // dup v30.4s, <0>
                0x4ebd_8fde, // cmtst v30.4s, v30.4s, v29.4s
                0x6ebe_1fe1, // bit v1.16b, v31.16b, v30.16b
            ]
        );
        assert!(sequence.steps.iter().any(|step| matches!(
            step,
            ArmStep::Constant {
                vector: 29,
                value: 0x0000_1000_0000_0100_0000_0010_0000_0001,
            }
        )));
        assert_eq!(sequence.vector_temporaries, 0b111 << 29);
        assert_eq!(sequence.vector_destinations, 1 << 1);
        assert_eq!(sequence.vector_sources, 1 << 1 | 1 << 3);
        assert!(!sequence.writes_flags && sequence.access.is_none());
    }

    #[test]
    fn temporaries_are_registers_that_the_instruction_does_not_name() {
        // add z31.s, p2/m, z31.s, z30.s
        let sequence = sequence(0x0480_0bdf).unwrap();
        assert_eq!(sequence.vector_temporaries, 0b111 << 27);
        assert_eq!(sequence.vector_destinations, 1 << 31);
    }

    #[test]
    fn stores_need_all_elements_or_store_each() {
        // st1b {z0.b}, p0, [x0] only stores all bytes at once.
        let bytes = sequence(0xe400_e000).unwrap();
        assert!(bytes.requires_zero.is_some() && !bytes.checks.is_empty());
        // st1w {z0.s}, p0, [x0] has a conditional store for each of 4 elements.
        let words = sequence(0xe540_e000).unwrap();
        assert!(words.requires_zero.is_none() && words.checks.is_empty());
        let access = words.access.unwrap();
        assert!(access.stores && access.bytes == 16);
    }

    #[test]
    fn instructions_without_a_sequence_or_a_feature_have_none() {
        for word in [
            0x8400_4000, // ld1b {z0.s}, p0/z, [x0, z0.s, uxtw]
            0x4500_b400, // bdep z0.b, z0.b, z0.b
            0x4ea3_8441, // add v1.4s, v2.4s, v3.4s
        ] {
            assert!(sequence(word).is_none(), "{word:#010x}");
        }
        let add = 0x0480_0861;
        assert!(vector_operation(add, ArmFeatures::empty()).is_none());
        assert!(vector_operation(add, ArmFeatures::SVE).is_some());
        // sqadd z0.b, p0/m, z0.b, z0.b is an instruction of SVE2.
        assert!(vector_operation(0x4418_8000, ArmFeatures::SVE).is_none());
    }
}
