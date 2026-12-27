//! AVX512_4FMAPS and AVX512_4VNNIW.
//!
//! Each instruction has four steps. Step `n` multiplies register `n` of a block
//! of four by element `n` of a 128-bit memory operand and adds the products to
//! the result of the step before it.

use super::emit::{Operand, Split, VMOVDQU_LOAD, VPAND, Vex, broadcast, memory_operand, vex};
use super::encoding::Evex;
use crate::LowerError;

const STEPS: u8 = 4;
/// Bytes of a destination lane and of a memory element.
const LANE: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FourSteps {
    /// `V4FMADDPS` and `V4FNMADDPS`, with the fused operation of a step.
    Fused(Vex),
    /// `V4FMADDSS` and `V4FNMADDSS`.
    FusedScalar(Vex),
    /// `VP4DPWSSD` and `VP4DPWSSDS`.
    Dot { saturate: bool },
}

pub(super) fn four_steps(insn: &Evex) -> Option<FourSteps> {
    if !insn.memory || insn.w || (insn.map, insn.pp) != (2, 3) {
        return None;
    }
    Some(match insn.opcode {
        // VFMADD231PS and VFNMADD231PS.
        0x9A => FourSteps::Fused(vex(2, 1, 0xB8)),
        0xAA => FourSteps::Fused(vex(2, 1, 0xBC)),
        // VFMADD231SS and VFNMADD231SS.
        0x9B => FourSteps::FusedScalar(vex(2, 1, 0xB9)),
        0xAB => FourSteps::FusedScalar(vex(2, 1, 0xBD)),
        0x52 => FourSteps::Dot { saturate: false },
        0x53 => FourSteps::Dot { saturate: true },
        _ => return None,
    })
}

impl FourSteps {
    /// Bytes of the memory operand.
    pub(super) const MEMORY_BYTES: u32 = STEPS as u32 * LANE;

    pub(super) fn raises_exceptions(self) -> bool {
        !matches!(self, Self::Dot { .. })
    }
}

impl Split<'_> {
    pub(super) fn four_step_operation(&mut self, operation: FourSteps) -> Result<(), LowerError> {
        for step in 0..STEPS {
            self.reserve(self.step_number(step));
        }
        match operation {
            FourSteps::Fused(insn) => {
                self.each_half(LANE, |split, half| split.fused_steps(insn, half))
            }
            FourSteps::FusedScalar(insn) => {
                // The vector length is ignored.
                self.insn.length = 0;
                self.scoped(|split| split.scalar_fused_steps(insn))
            }
            FourSteps::Dot { saturate } => self.each_half(LANE, |split, half| {
                let sum = split.temporary()?;
                let old = split.half(split.insn.reg, half);
                split.half_op(VMOVDQU_LOAD, sum, 0, old);
                for step in 0..STEPS {
                    split.scoped(|split| {
                        let factor = split.load(split.step_register(step, half))?;
                        let element = split.step_element(step)?;
                        let old = Operand::Register(sum);
                        let factors = [factor, element];
                        let next = split.dot_product(true, [true; 2], saturate, factors, old)?;
                        split.half_op(VMOVDQU_LOAD, sum, 0, Operand::Register(next));
                        Ok(())
                    })?;
                }
                Ok(sum)
            }),
        }
    }

    /// Register `step` of the block of four. The lowest two bits of the number
    /// in the instruction are ignored.
    fn step_number(&self, step: u8) -> u8 {
        self.insn.source & !3 | step
    }

    fn step_register(&self, step: u8, half: usize) -> Operand {
        self.half(self.step_number(step), half)
    }

    /// Temporary with memory element `step` in every lane.
    fn step_element(&mut self, step: u8) -> Result<u8, LowerError> {
        let element = self.temporary()?;
        let source = memory_operand(i32::from(step) * LANE as i32);
        self.half_op(broadcast(LANE), element, 0, source);
        Ok(element)
    }

    fn fused_steps(&mut self, insn: Vex, half: usize) -> Result<u8, LowerError> {
        // A lane that the writemask clears multiplies and adds zeros, which
        // raises no exception.
        let mask = self.writemask(half, LANE)?;
        let sum = self.temporary()?;
        let old = self.half(self.insn.reg, half);
        match mask {
            Some(mask) => self.half_op(VPAND, sum, mask, old),
            None => self.half_op(VMOVDQU_LOAD, sum, 0, old),
        }
        for step in 0..STEPS {
            self.scoped(|split| {
                let mut factor = split.step_register(step, half);
                let element = split.step_element(step)?;
                if let Some(mask) = mask {
                    factor = split.keep_selected(mask, factor)?;
                    split.half_op(VPAND, element, element, Operand::Register(mask));
                }
                let factor = split.load(factor)?;
                split.half_op(insn, sum, factor, Operand::Register(element));
                Ok(())
            })?;
        }
        Ok(sum)
    }

    /// The same for the lowest lane. The destination gives the lanes above it.
    fn scalar_fused_steps(&mut self, insn: Vex) -> Result<(), LowerError> {
        let mask = self.low_mask(LANE)?;
        let sum = self.temporary()?;
        let old = self.half(self.insn.reg, 0);
        match mask {
            Some(mask) => self.half_op(VPAND, sum, mask, old),
            None => self.half_op(VMOVDQU_LOAD, sum, 0, old),
        }
        for step in 0..STEPS {
            self.scoped(|split| {
                let mut factor = split.step_register(step, 0);
                let mut element = memory_operand(i32::from(step) * LANE as i32);
                if let Some(mask) = mask {
                    factor = split.keep_selected(mask, factor)?;
                    let loaded = split.step_element(step)?;
                    element = split.keep_selected(mask, Operand::Register(loaded))?;
                }
                let factor = split.load(factor)?;
                split.half_op(insn, sum, factor, element);
                Ok(())
            })?;
        }
        self.commit_scalar(sum, mask)
    }
}
