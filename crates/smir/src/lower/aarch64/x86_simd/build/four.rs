//! AVX512_4FMAPS and AVX512_4VNNIW.
//!
//! Each instruction has four steps. Step `n` multiplies register `n` of a block
//! of four by element `n` of a 128-bit memory operand and adds the products to
//! the result of the step before it.

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{FpRoundMode, VReg, VecElementType, VecWidth};

use super::super::encoding::{FMLA, FMLS, fp_type, vector_fp};
use super::super::graph::{Id, Inline};
use super::Builder;
use super::fp::{Destination, FpShape};

const STEPS: usize = 4;
/// Bytes of a destination lane and of a memory element.
const LANE: u32 = 4;
/// FMADD and FMSUB.
const SCALAR_MULTIPLY_ADD: u32 = 0x1f00_0000;
const SCALAR_NEGATED_MULTIPLY_ADD: u32 = 0x1f00_8000;

impl Builder {
    pub(super) fn four_step_op(&mut self, op: &SmirOp) -> Inline<bool> {
        match &op.kind {
            OpKind::X86FourFma {
                dst,
                src0,
                src1,
                src2,
                src3,
                mem,
                mask,
                scalar,
                negate_product,
                mask_zeroing,
            } => {
                let lanes = if *scalar { 1 } else { 16 };
                let sources = [*src0, *src1, *src2, *src3];
                let results = self.four_fused_multiply_adds(
                    *dst,
                    sources,
                    *mem,
                    *mask,
                    lanes,
                    *negate_product,
                )?;
                let to = Destination {
                    dst: *dst,
                    merge: scalar.then_some(*dst),
                    lane: LANE,
                    lanes,
                    bytes: if *scalar { 16 } else { 64 },
                    zero_upper: true,
                    mask: *mask,
                    zeroing: *mask_zeroing,
                };
                let results = self.graph().pieces(&results);
                self.write_destination(&to, &results)?;
            }
            OpKind::X86FourDotProduct {
                dst,
                src0,
                src1,
                src2,
                src3,
                mem,
                mask,
                saturating,
                mask_zeroing,
            } => {
                let width = VecWidth::V512;
                let elements = self.memory_elements(*mem)?;
                let mut results = self.vector_ids(*dst, width.bytes())?;
                for (source, element) in [src0, src1, src2, src3].into_iter().zip(elements) {
                    let words = self.vector_ids(*source, width.bytes())?;
                    for (result, words) in results.iter_mut().zip(words) {
                        *result = self.graph().signed_word_dot_product(
                            *saturating,
                            *result,
                            words,
                            element,
                        );
                    }
                }
                let elem = VecElementType::I32;
                self.write_masked(*dst, &results, elem, width, *mask, *mask_zeroing, false)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// For each step a register whose lanes are all equal to its element.
    fn memory_elements(&mut self, memory: VReg) -> Inline<[Id; STEPS]> {
        let memory = self.vector_ids(memory, 16)?[0];
        let graph = self.graph();
        Ok([0, 1, 2, 3].map(|step| graph.duplicate(LANE, memory, step)))
    }

    fn four_fused_multiply_adds(
        &mut self,
        accumulator: VReg,
        sources: [VReg; STEPS],
        memory: VReg,
        mask: Option<VReg>,
        lanes: u32,
        negate_product: bool,
    ) -> Inline<Vec<Id>> {
        let env = self.fp_env(FpRoundMode::Dynamic, false)?;
        let shape = FpShape::new(LANE, lanes, env);
        let active = self.active_lanes(mask, LANE, lanes)?;
        let elements = self.memory_elements(memory)?;
        let mut results = self.active_ids(accumulator, lanes, &active)?;
        self.check_operands(shape, &results)?;
        for (source, element) in sources.into_iter().zip(elements) {
            let factors = self.active_ids(source, lanes, &active)?;
            self.check_operands(shape, &factors)?;
            for (index, factor) in factors.into_iter().enumerate() {
                // An inactive lane multiplies and adds zeros.
                let element = match active[index] {
                    Some(active) => self.graph().and(element, active),
                    None => element,
                };
                self.check_operands(shape, &[element])?;
                let (graph, addend) = (self.graph(), results[index]);
                results[index] = if shape.scalar {
                    let word = if negate_product {
                        SCALAR_NEGATED_MULTIPLY_ADD
                    } else {
                        SCALAR_MULTIPLY_ADD
                    };
                    let word = word | fp_type(LANE);
                    graph.fp(word, env, &[factor, element, addend], LANE as u8)
                } else {
                    let word = vector_fp(if negate_product { FMLS } else { FMLA }, LANE);
                    graph.fp_tied(word, env, addend, &[factor, element], 16)
                };
            }
            self.check_results(shape, &results);
        }
        Ok(results)
    }

    /// The registers of a vector with zeros in the inactive lanes.
    fn active_ids(&mut self, source: VReg, lanes: u32, active: &[Option<Id>]) -> Inline<Vec<Id>> {
        let mut ids = self.vector_ids(source, LANE * lanes)?;
        for (id, active) in ids.iter_mut().zip(active) {
            if let Some(active) = active {
                *id = self.graph().and(*id, *active);
            }
        }
        Ok(ids)
    }
}
