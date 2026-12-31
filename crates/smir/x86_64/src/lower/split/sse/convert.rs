//! Conversions between elements of different sizes.

use super::super::emit::{Operand, Split, Vex, vex};
use super::{RIGHT_BYTES, SHIFT_QWORDS};

const UNPCKLPD: Vex = vex(1, 1, 0x14);

impl Split<'_> {
    /// `VPMOVSX`, `VPMOVZX`, `VCVTPS2PD`, `VCVTDQ2PD`: each half takes the next
    /// bytes of a source with up to 128 bits.
    pub(super) fn convert_to_wider(&mut self, insn: Vex, long: bool, target: u8, source: Operand) {
        // Bytes of the source for one half of the result.
        let taken = match (insn.map, insn.opcode & 0x0F) {
            (2, 1 | 4) => 4,
            (2, 2) => 2,
            _ => 8,
        };
        self.write_halves(long, target, |split, upper| {
            let half = split.part(source, false);
            let half = if upper {
                split.behind(half, taken)
            } else {
                half
            };
            let result = split.room(target, upper, None);
            split.sse_op(insn, result, half, None);
            result
        });
    }

    /// The bytes of `half` from the one with the number `distance`, as an operand
    /// of eight bytes. The register 1 of the spares can hold them.
    pub(super) fn behind(&mut self, half: Operand, distance: u8) -> Operand {
        match half {
            Operand::State(offset) => Operand::State(offset + i32::from(distance)),
            Operand::Stack(offset) => Operand::Stack(offset + i32::from(distance)),
            _ => {
                let shifted = self.spare(1);
                self.get(shifted, half);
                self.sse_shift(SHIFT_QWORDS, RIGHT_BYTES, shifted, distance);
                Operand::Register(shifted)
            }
        }
    }

    /// `VCVTPD2PS`, `VCVTPD2DQ`, `VCVTTPD2DQ`: the target has half of the size.
    pub(super) fn convert_to_narrower(
        &mut self,
        insn: Vex,
        long: bool,
        target: u8,
        source: Operand,
    ) {
        let [lower, upper] = [false, true].map(|upper| self.part(source, upper));
        let result = self.spare(0);
        let half = self.whole(lower, 2);
        self.sse_op(insn, result, half, None);
        if long {
            let other = self.spare(1);
            let half = self.whole(upper, 2);
            self.sse_op(insn, other, half, None);
            self.sse_registers(UNPCKLPD, result, other);
        }
        self.put_lower(target, result);
        self.clear_upper(target);
    }
}
