//! Native code for hosts without FEAT_AFP while FPCR sets FIZ, AH or NEP.
//!
//! Such a host computes as if the three bits were clear. [`conditions`] has the
//! operands for which FIZ and AH make no difference. The sequences here compare
//! the operands with these ranges, and the runtime executes the instruction if one
//! is outside. NEP takes an insertion of the scalar result. Regions are compiled
//! for one FPCR, because the ranges depend on it.

mod conditions;
mod encodings;

use rax_model_arm::aarch64::scalar_float::upper_elements;
use rax_smir::ir::ops::{ArmHostOp, ArmRuntimeOp, ArmSequence, ArmStep, OpKind};
use rax_smir::ir::types::VReg;

use super::builder::{ADD, AND, Builder, CMEQ, CMHI, CMTST, G0, G1, ORR, RD, RM, RN, SUB, splat};
use conditions::{Controls, Range};
use encodings::{Instruction, Lanes, Operand};

/// `ordinary`, the native code for the guest instruction `raw` while FIZ, AH and NEP
/// are clear, with everything that `fpcr` needs. `None` if only the CPU can execute
/// the instruction.
pub(in super::super) fn with_hidden_controls(
    raw: u32,
    ordinary: &OpKind,
    fpcr: u32,
) -> Option<OpKind> {
    let controls = Controls(fpcr);
    let instruction = encodings::decode(raw)?;
    let mut builder = Builder::new(raw);
    let is_same = !builder.require_same_result(&instruction, controls);
    if is_same {
        return Some(ordinary.clone());
    }
    if let OpKind::ArmRuntime(ArmRuntimeOp::Sequence(sequence)) = ordinary {
        builder.reserve_temporaries(sequence);
    }
    let emit = |builder: &mut Builder| match ordinary {
        OpKind::ArmHost(operation) => builder.execute(*operation, controls),
        OpKind::ArmRuntime(ArmRuntimeOp::Sequence(sequence)) => builder.append(sequence),
        _ => builder.reject(),
    };
    if controls.has_alternate_handling() && instruction.is_silent() {
        builder.silently(controls, emit);
    } else {
        emit(&mut builder);
    }
    let operation = ArmRuntimeOp::Sequence(Box::new(builder.finish()?));
    operation.valid().then_some(OpKind::ArmRuntime(operation))
}

/// The number of bits after the point in the integer that `raw` converts to half
/// precision, if the result can round to the smallest normal number, 2 to the
/// power of -14. A number that does has more than 11 bits.
fn small_fixed_point(raw: u32) -> Option<u32> {
    let fraction_bits = 64 - (raw >> 10 & 63);
    // SCVTF and UCVTF of a general-purpose register.
    (raw & 0x7ffe_0000 == 0x1ec2_0000 && fraction_bits >= 25).then_some(fraction_bits)
}

/// The vector registers that compare the operands with their ranges.
#[derive(Default)]
struct Comparison {
    /// All ones in the elements outside of the ranges.
    outside: Option<u32>,
    value: Option<u32>,
    nonzero: Option<u32>,
    /// The constants with their registers.
    limits: [Option<(u32, u128)>; 3],
}

impl Builder {
    /// Require the runtime for operands that need it. Returns whether the
    /// instruction needs a sequence at all.
    fn require_same_result(&mut self, instruction: &Instruction, controls: Controls) -> bool {
        let has_alternates = controls.has_alternate_handling();
        let mut comparison = Comparison::default();
        for operand in &instruction.operands {
            if let Some(range) = operand.role.range(operand.format, controls) {
                self.compare_with_range(&mut comparison, operand, range);
            }
        }
        if let Some(outside) = comparison.outside {
            self.require_zeros(instruction, outside, has_alternates);
        }

        let fraction_bits = small_fixed_point(self.word).filter(|_| has_alternates);
        if let Some(fraction_bits) = fraction_bits {
            self.require_large_integer(fraction_bits);
        }
        comparison.outside.is_some()
            || fraction_bits.is_some()
            || has_alternates && instruction.is_silent()
            || controls.keeps_elements() && upper_elements(self.word).is_some()
    }

    /// Let the runtime convert integers whose value is less than 2 to the power
    /// of -14.
    fn require_large_integer(&mut self, fraction_bits: u32) {
        const SXTW: u32 = 0x9340_7c00;
        const MOV_WORD: u32 = 0x2a00_03e0;
        /// `EOR` with the operand shifted right by 63.
        const EOR_SIGN: u32 = 0xca80_fc00;
        const LSR: u32 = 0xd340_fc00;
        let is_word = self.field(31, 1) == 0;
        let is_signed = self.field(16, 1) == 0;
        self.fetch(G0, self.zn(), VReg::Imm(0));
        if is_word && is_signed {
            self.general(SXTW | G0 << 5 | G0, RD | RN);
        } else if is_word {
            self.general(MOV_WORD | G0 << 16 | G0, RD | RM);
        }
        if is_signed {
            self.general_binary(EOR_SIGN, G0, G0, G0);
        }
        let amount = fraction_bits - 14;
        self.general(LSR | amount << 16 | G0 << 5 | G0, RD | RN);
        self.is_zero(G0);
        self.step(ArmStep::RequireZero { general: G0 as u8 });
    }

    /// Replace the temporary `general` by 1 if it is zero, or by 0.
    fn is_zero(&mut self, general: u32) {
        const CLZ: u32 = 0xdac0_1000;
        const LSR_6: u32 = 0xd346_fc00;
        self.general(CLZ | general << 5 | general, RD | RN);
        self.general(LSR_6 | general << 5 | general, RD | RN);
    }

    /// Let the runtime execute `instruction` unless the elements of `outside` that
    /// it uses are zero.
    fn require_zeros(&mut self, instruction: &Instruction, outside: u32, has_alternates: bool) {
        const ORR_GENERAL: u32 = 0xaa00_0000;
        let mut needs_element = false;
        if let Some(predicate) = instruction.predicate {
            let mask = self.mask(predicate.size);
            self.three(AND, outside, outside, mask);
            // The sign of the NaN follows AH.
            needs_element = predicate.gives_nan && has_alternates;
            if needs_element {
                self.reduce(mask, Lanes::Full, G1);
                self.is_zero(G1);
            }
        }
        self.reduce(outside, instruction.lanes, G0);
        if needs_element {
            self.general_binary(ORR_GENERAL, G0, G0, G1);
        }
        self.step(ArmStep::RequireZero { general: G0 as u8 });
    }

    /// Set `general` to zero if the `lanes` of the temporary register `value` are.
    /// Overwrites the register.
    fn reduce(&mut self, value: u32, lanes: Lanes, general: u32) {
        const UMAXP: u32 = 0x6ea0_a400;
        match lanes {
            Lanes::Scalar(size) => self.element_to_general(size, general, value, 0),
            Lanes::Low => self.vector_to_general(true, general, value),
            Lanes::Full => {
                self.three(UMAXP, value, value, value);
                self.vector_to_general(true, general, value);
            }
        }
    }

    /// Add the elements of `operand` outside of `range` to those in `comparison`.
    fn compare_with_range(&mut self, comparison: &mut Comparison, operand: &Operand, range: Range) {
        const DUP: u32 = 0x4e00_0400;
        let size = operand.format.size();
        let magnitude = operand.format.magnitude();
        let ones = magnitude << 1 | 1;
        let sized = |opcode: u32| opcode | size << 22;
        // The first result stays in its register.
        let value = match comparison.outside {
            None => self.temporary(),
            Some(_) => match comparison.value {
                Some(register) => register,
                None => *comparison.value.insert(self.temporary()),
            },
        };

        let mut source = operand.register;
        if let Some(index) = operand.element {
            let lane = (index << 1 | 1) << size;
            self.two(DUP | lane << 16, value, source);
            source = value;
        }
        let excludes_negative_zero = range.negative && !range.negative_zero && range.zero;
        let negative_zero = excludes_negative_zero.then(|| {
            let zero = self.limit(comparison, 2, splat(size, magnitude + 1));
            self.binary(sized(CMEQ), source, zero)
        });
        // The limits are for numbers without a sign, which an addition shifts out.
        let mut scale = 1;
        if range.negative {
            self.three(sized(ADD), value, source, source);
            source = value;
            scale = 2;
        }
        let scaled = |limit: u64| splat(size, limit.wrapping_mul(scale) & ones);

        if range.zero && range.high == magnitude {
            // Only denormal numbers are outside. The number before zero is the largest.
            let low = self.limit(comparison, 0, splat(size, range.low * scale - 1));
            let minus_one = self.limit(comparison, 1, splat(size, ones));
            self.three(sized(ADD), value, source, minus_one);
            self.three(sized(CMHI), value, low, value);
        } else if range.low == 0 {
            let high = self.limit(comparison, 1, scaled(range.high));
            self.three(sized(CMHI), value, source, high);
        } else {
            let nonzero = range.zero.then(|| {
                let register = match comparison.nonzero {
                    Some(register) => register,
                    None => *comparison.nonzero.insert(self.temporary()),
                };
                self.three(sized(CMTST), register, source, source);
                register
            });
            let low = self.limit(comparison, 0, scaled(range.low));
            let length = scaled(range.high.wrapping_sub(range.low));
            let length = self.limit(comparison, 1, length);
            self.three(sized(SUB), value, source, low);
            self.three(sized(CMHI), value, value, length);
            if let Some(nonzero) = nonzero {
                self.three(AND, value, value, nonzero);
            }
        }
        if let Some(negative_zero) = negative_zero {
            self.three(ORR, value, value, negative_zero);
        }
        match comparison.outside {
            Some(outside) => self.three(ORR, outside, outside, value),
            None => comparison.outside = Some(value),
        }
    }

    /// The register of `comparison` for the constant `index`, with `value`.
    fn limit(&mut self, comparison: &mut Comparison, index: usize, value: u128) -> u32 {
        let register = match comparison.limits[index] {
            Some((register, known)) if known == value => return register,
            Some((register, _)) => {
                self.constant_in(register, value);
                register
            }
            None => self.constant(value),
        };
        comparison.limits[index] = Some((register, value));
        register
    }

    /// Execute `operation` on the host.
    fn execute(&mut self, operation: ArmHostOp, controls: Controls) {
        let kept = upper_elements(operation.raw).filter(|_| controls.keeps_elements());
        let kept = kept.map(|elements| {
            let size = u32::from(elements.bits).trailing_zeros() - 3;
            (self.copied(u32::from(elements.register)), size)
        });
        self.host_instruction(operation);
        if let Some((register, size)) = kept {
            let rd = operation.raw & 31;
            self.insert(size, register, 0, rd, 0);
            self.copy(rd, register);
        }
    }

    /// Emit instructions that round to nearest and raise no exceptions. A vector
    /// register keeps FPSR and FPCR, because `emit` may use all other temporaries.
    fn silently(&mut self, controls: Controls, emit: impl FnOnce(&mut Self)) {
        const READ_FPSR: u32 = 0xd53b_4420;
        const WRITE_FPSR: u32 = 0xd51b_4420;
        const READ_FPCR: u32 = 0xd53b_4400;
        const WRITE_FPCR: u32 = 0xd51b_4400;
        /// `AND` with all bits but [23:22].
        const WITHOUT_ROUNDING: u32 = 0x9268_f400;
        let saved = self.temporary();
        self.general(READ_FPSR | G0, RD);
        self.general_to_vector(true, saved, G0);
        if !controls.rounds_to_nearest() {
            self.general(READ_FPCR | G0, RD);
            self.general_to_element(3, saved, 1, G0);
            self.general(WITHOUT_ROUNDING | G0 << 5 | G0, RD | RN);
            self.general(WRITE_FPCR | G0, RD);
        }
        emit(self);
        if !controls.rounds_to_nearest() {
            self.element_to_general(3, G0, saved, 1);
            self.general(WRITE_FPCR | G0, RD);
        }
        self.vector_to_general(true, G0, saved);
        self.general(WRITE_FPSR | G0, RD);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aarch64::execute::math::{FPCR_AH, FPCR_FIZ, FPCR_NEP};
    use rax_smir::ir::types::{ArchReg, ArmReg};

    fn sequence(raw: u32, fpcr: u32) -> Option<ArmSequence> {
        let ordinary = OpKind::ArmHost(ArmHostOp::decode(raw).unwrap());
        match with_hidden_controls(raw, &ordinary, fpcr).unwrap() {
            OpKind::ArmRuntime(ArmRuntimeOp::Sequence(sequence)) => Some(*sequence),
            OpKind::ArmHost(operation) if operation.raw == raw => None,
            operation => panic!("{raw:#010x}: {operation:?}"),
        }
    }

    fn gives_up(sequence: &ArmSequence) -> bool {
        let mut steps = sequence.steps.iter();
        steps.any(|step| matches!(step, ArmStep::RequireZero { .. }))
    }

    #[test]
    fn instructions_only_change_where_a_control_matters() {
        const FADD: u32 = 0x1e63_2841; // fadd d1, d2, d3
        const FADD_VECTOR: u32 = 0x4e63_d441; // fadd v1.2d, v2.2d, v3.2d
        const SCVTF: u32 = 0x9e62_0041; // scvtf d1, x2
        const FABS: u32 = 0x4ee0_f841; // fabs v1.2d, v2.2d
        const FCMP: u32 = 0x1e63_2040; // fcmp d2, d3
        for (raw, fpcr, is_sequence, has_condition) in [
            (FADD, FPCR_FIZ, true, true),
            (FADD, FPCR_NEP, true, false),
            (FADD_VECTOR, FPCR_NEP, false, false),
            (FADD_VECTOR, FPCR_AH, true, true),
            (SCVTF, FPCR_FIZ | FPCR_AH, false, false),
            (SCVTF, FPCR_NEP, true, false),
            (FABS, FPCR_FIZ, false, false),
            (FABS, FPCR_AH, true, true),
            (FCMP, FPCR_NEP, false, false),
            (FCMP, FPCR_FIZ, true, true),
        ] {
            let sequence = sequence(raw, fpcr);
            assert_eq!(sequence.is_some(), is_sequence, "{raw:#010x}, {fpcr:#x}");
            if let Some(sequence) = sequence {
                assert_eq!(gives_up(&sequence), has_condition, "{raw:#010x}, {fpcr:#x}");
                assert_eq!(sequence.writes_flags, raw == FCMP);
            }
        }
    }

    #[test]
    fn general_registers_have_a_temporary() {
        let general = |step: &ArmStep| match *step {
            ArmStep::Fetch { register, .. } | ArmStep::Deliver { register, .. } => Some(register),
            _ => None,
        };
        for (raw, is_delivered, name) in [
            (0x9e62_0041, false, "scvtf d1, x2"),
            (0x1e78_0022, true, "fcvtzs w2, d1"),
        ] {
            let sequence = sequence(raw, FPCR_FIZ | FPCR_NEP).unwrap();
            let registers: Vec<VReg> = sequence.steps.iter().filter_map(general).collect();
            let expected = VReg::Arch(ArchReg::Arm(ArmReg::X(2)));
            assert_eq!(registers, [expected], "{name}");
            let last = sequence.steps.last().and_then(general);
            assert_eq!(last.is_some(), is_delivered, "{name}");
        }
    }
}
