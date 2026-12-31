//! Shifts with a distance for every element.

use super::super::emit::{Operand, Split, Vex, vex};
use super::{PBLENDW, PSHUFD, RIGHT, RIGHT_BYTES, SHIFT_QWORDS};

const PMOVZXDQ: Vex = vex(2, 1, 0x35);

impl Split<'_> {
    /// `VPSRLVD`, `VPSRLVQ`, `VPSRAVD`, `VPSLLVD`, `VPSLLVQ`.
    ///
    /// SSE shifts all elements by the lowest quadword of a register. A shift for
    /// each of the distances leaves one element of the result.
    pub(super) fn shift_by_elements(
        &mut self,
        insn: Vex,
        long: bool,
        target: u8,
        sources: [Operand; 2],
    ) {
        let opcode = match (insn.opcode, insn.w) {
            (0x45, false) => 0xD2,
            (0x45, true) => 0xD3,
            (0x46, _) => 0xE2,
            (_, false) => 0xF2,
            (_, true) => 0xF3,
        };
        let shift = vex(1, 1, opcode);
        self.write_halves(long, target, |split, upper| {
            let [value, distances] = sources.map(|source| split.part(source, upper));
            let distances = split.whole(distances, 3);
            let elements = if insn.w { 2 } else { 4 };
            let result = split.spare(0);
            for element in 0..elements {
                let distance = split.spare(1);
                match (insn.w, element) {
                    (true, 0) => split.get(distance, distances),
                    (true, _) => split.sse_op(PSHUFD, distance, distances, Some(0xEE)),
                    (false, 0) => split.sse_op(PMOVZXDQ, distance, distances, None),
                    (false, 1) => {
                        split.get(distance, distances);
                        split.sse_shift(SHIFT_QWORDS, RIGHT, distance, 32);
                    }
                    (false, 2) => {
                        split.sse_op(PSHUFD, distance, distances, Some(0xEE));
                        split.sse_registers(PMOVZXDQ, distance, distance);
                    }
                    (false, _) => {
                        split.get(distance, distances);
                        split.sse_shift(SHIFT_QWORDS, RIGHT_BYTES, distance, 12);
                    }
                }
                if element == 0 {
                    split.get(result, value);
                    split.sse_registers(shift, result, distance);
                    continue;
                }
                let shifted = split.spare(2);
                split.get(shifted, value);
                split.sse_registers(shift, shifted, distance);
                let words = if insn.w { 0xF0 } else { 3 << (2 * element) };
                split.sse_op(PBLENDW, result, Operand::Register(shifted), Some(words));
            }
            result
        });
    }
}
