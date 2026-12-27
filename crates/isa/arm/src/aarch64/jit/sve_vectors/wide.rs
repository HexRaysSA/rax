//! Instructions for vectors of 256 bits.
//!
//! The upper halves of the vector registers are fields of the CPU. An
//! instruction whose elements only depend on the same elements of its operands
//! has the same steps for both halves. Those for the upper ones find their
//! operands in the registers of the guest, which get their values back at the
//! end.

use std::mem::offset_of;

use super::super::sve::{Equivalent, element_count, equivalent};
use super::super::sve_predicates::wide_predicate_operations;
use super::builder::{Builder, G0};
use super::*;
use rax_smir::ir::ops::{ArmCpuField, ArmStep};
use rax_smir::ir::types::VReg;

const VECTOR_BYTES: i64 = 32;

/// CNTB to CNTD, RDVL, ADDVL and ADDPL.
fn is_length(word: u32) -> bool {
    word & 0xff30_fc00 == 0x0420_e000
        || word & 0xffff_f800 == 0x04bf_5000
        || word & 0xffa0_f800 == 0x0420_5000
}

/// ADD, SUB, AND, ORR, EOR and BIC without a predicate, and MOVPRFX.
fn is_unpredicated(word: u32) -> bool {
    word & 0xffff_fc00 == 0x0420_bc00
        || word & 0xff20_f800 == 0x0420_0000
        || word & 0xff20_fc00 == 0x0420_3000
}

/// The integer instructions with a predicate and two operands.
fn is_predicated(word: u32) -> bool {
    word & 0xff20_e000 == 0x0400_0000
}

/// Whether the interpreter executes the SVE instruction `word` on a CPU with
/// `features` whose vectors have 256 bits.
pub(in crate::aarch64::jit) fn has_wide_form(word: u32, features: ArmFeatures) -> bool {
    let is_known = is_length(word)
        || is_unpredicated(word)
        || is_predicated(word)
        || matches!(word & 0xffc0_a000, 0x8580_0000 | 0xe580_0000) // LDR and STR
        || matches!(word & 0xfe10_e000, 0xa400_a000 | 0xe400_e000) // LD1 and ST1
        || word & 0xff20_e400 == 0x2520_0400 // WHILE
        || word & 0xff3f_fc10 == 0x2518_e000 // PTRUE
        || word & 0xffff_fff0 == 0x2518_e400 // PFALSE
        || word & 0xffff_fff0 == 0x2519_f000 // RDFFR
        || word == 0x252c_9000; // SETFFR
    match selected(word, features).map(|selection| selection.access) {
        Some(Access::Sve) => is_known && features.contains(ArmFeatures::SVE),
        // The lengths of streaming vectors, which have 128 bits.
        Some(Access::Sme) => features.contains(ArmFeatures::SME),
        _ => false,
    }
}

/// The operations for `word` with vectors of 256 bits, or `None` if the
/// interpreter executes it. A CPU with `features` [has the form](has_wide_form).
/// `temporary` names a new virtual register.
pub(in crate::aarch64::jit) fn wide_operations(
    word: u32,
    features: ArmFeatures,
    temporary: impl FnMut() -> VReg,
) -> Option<Vec<OpKind>> {
    if let Some(kinds) = wide_predicate_operations(word, temporary) {
        return Some(kinds);
    }
    if selected(word, features)?.access == Access::Sme {
        return match equivalent(word, features)? {
            Equivalent::Operation(kind) => Some(vec![kind]),
            Equivalent::Vector(_) => None,
        };
    }
    if is_length(word) {
        return Some(vec![element_count(word, VECTOR_BYTES)?]);
    }
    let mut builder = Builder::new(word);
    builder.both_halves(features)?;
    Some(vec![sequence_operation(builder)?])
}

/// Half `index` of the upper half of Z`number`.
fn upper_field(number: u32, index: u32) -> ArmCpuField {
    let offset = offset_of!(AArch64Cpu, z_upper) + 16 * number as usize + 8 * index as usize;
    ArmCpuField {
        offset: offset as u32,
        bytes: 8,
    }
}

/// The numbers of the registers in `mask`.
fn registers(mask: u32) -> impl Iterator<Item = u32> {
    (0..32).filter(move |number| mask >> number & 1 != 0)
}

impl Builder {
    fn both_halves(&mut self, features: ArmFeatures) -> Option<()> {
        self.elementwise(features)?;
        let (sources, destinations) = self.vectors();
        let saved: Vec<_> = registers(sources | destinations)
            .map(|register| (register, self.copied(register)))
            .collect();
        for register in registers(sources) {
            for index in 0..2 {
                self.step(ArmStep::Load {
                    general: G0 as u8,
                    field: upper_field(register, index),
                });
                if index == 0 {
                    self.general_to_vector(true, register, G0);
                } else {
                    self.general_to_element(3, register, index, G0);
                }
            }
        }
        self.use_upper_half();
        self.elementwise(features)?;
        for register in registers(destinations) {
            for index in 0..2 {
                self.element_to_general(3, G0, register, index);
                self.step(ArmStep::Store {
                    general: G0 as u8,
                    field: upper_field(register, index),
                });
            }
        }
        for (register, value) in saved {
            self.copy(register, value);
        }
        Some(())
    }

    /// The instruction for the elements of one half.
    fn elementwise(&mut self, features: ArmFeatures) -> Option<()> {
        if is_predicated(self.word) {
            return self.integer();
        }
        if !is_unpredicated(self.word) {
            return None;
        }
        let Equivalent::Vector(equivalent) = equivalent(self.word, features)? else {
            return None;
        };
        self.reads(equivalent >> 5 & 31);
        self.reads(equivalent >> 16 & 31);
        self.writes(equivalent & 31);
        self.vector_word(equivalent, 0);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::ir::ops::ArmSequence;

    fn sequence(word: u32) -> ArmSequence {
        let features = ArmFeatures::armv9_2_base();
        let kinds = wide_operations(word, features, || VReg::virt(0)).unwrap();
        match kinds.into_iter().next() {
            Some(OpKind::ArmRuntime(ArmRuntimeOp::Sequence(sequence))) => *sequence,
            other => panic!("{word:#010x}: {other:?}"),
        }
    }

    fn words(sequence: &ArmSequence) -> Vec<u32> {
        let words = sequence.steps.iter().filter_map(|step| match *step {
            ArmStep::Instruction { word, .. } => Some(word),
            _ => None,
        });
        words.collect()
    }

    #[test]
    fn the_upper_half_uses_the_registers_of_the_guest() {
        // add z1.s, z2.s, z3.s
        let sequence = sequence(0x04a3_0041);
        assert_eq!(
            words(&sequence),
            [
                0x4ea3_8441, // add v1.4s, v2.4s, v3.4s
                0x4ea1_1c3f, // mov v31.16b, v1.16b
                0x4ea2_1c5e, // mov v30.16b, v2.16b
                0x4ea3_1c7d, // mov v29.16b, v3.16b
                0x9e67_0002, // fmov d2, <0>
                0x4e18_1c02, // mov v2.d[1], <0>
                0x9e67_0003, // fmov d3, <0>
                0x4e18_1c03, // mov v3.d[1], <0>
                0x4ea3_8441, // add v1.4s, v2.4s, v3.4s
                0x4e08_3c20, // mov <0>, v1.d[0]
                0x4e18_3c20, // mov <0>, v1.d[1]
                0x4ebf_1fe1, // mov v1.16b, v31.16b
                0x4ebe_1fc2, // mov v2.16b, v30.16b
                0x4ebd_1fa3, // mov v3.16b, v29.16b
            ]
        );
        assert_eq!(sequence.vector_temporaries, 0b111 << 29);
        assert!(sequence.valid() && sequence.writes_fields());
    }

    #[test]
    fn the_upper_half_has_the_upper_bits_of_the_predicate() {
        const LSR_16: u32 = 0x5310_7c00; // lsr <0>, <0>, #16
        // add z1.s, p2/m, z1.s, z3.s
        let words = words(&sequence(0x0480_0861));
        let shifts = words.iter().filter(|&&word| word == LSR_16);
        assert_eq!(shifts.count(), 1);
        let is_merge = |word: u32| word & 0xffe0_fc00 == 0x6ea0_1c00; // bit
        let merges = words.iter().filter(|&&word| is_merge(word));
        assert_eq!(merges.count(), 2);
    }

    #[test]
    fn other_instructions_have_no_operation() {
        for word in [
            0x0520_6000, // zip1 z0.b, z0.b, z0.b
            0x04b0_e3e0, // incw x0
            0x6500_0000, // fadd z0.h, z0.h, z0.h with an element size of 0
            0xa540_a000, // ld1w {z0.s}, p0/z, [x0]
        ] {
            let kinds = wide_operations(word, ArmFeatures::armv9_2_base(), || VReg::virt(0));
            assert!(kinds.is_none(), "{word:#010x}");
        }
    }
}
