//! Single-width integer multiply-add (volume I, section 30.11.13).

use std::ops::Range;

use super::{Insn, Op, VectorUnit};

impl VectorUnit<'_> {
    /// Write the active elements of `body`. The multiplier comes from `vs1` or
    /// `x[rs1]`. The other factor and the addend are `vs2` and `vd` in the
    /// order that the instruction defines.
    pub(super) fn multiply_add(&mut self, insn: &Insn, unmasked: bool, body: Range<usize>) {
        const OPMVV: u8 = 0b010;
        let bytes = self.sew_bytes();
        let scalar = self.scalar(insn.rs1);
        for element in body {
            if !unmasked && !self.vmask_bit(element) {
                continue;
            }
            let multiplier = if insn.funct3 == OPMVV {
                self.velem(insn.rs1, element, bytes)
            } else {
                scalar
            };
            let source = self.velem(insn.rs2, element, bytes);
            let old = self.velem(insn.rd, element, bytes);
            let (factor, addend) = match insn.op {
                Op::Vmacc | Op::Vnmsac => (source, old),
                _ => (old, source),
            };
            let product = multiplier.wrapping_mul(factor);
            let result = match insn.op {
                Op::Vmacc | Op::Vmadd => addend.wrapping_add(product),
                _ => addend.wrapping_sub(product),
            };
            self.set_velem(insn.rd, element, bytes, result);
        }
    }
}
