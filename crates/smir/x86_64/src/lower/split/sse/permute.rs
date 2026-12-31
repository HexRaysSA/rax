//! Broadcasts and permutations of AVX and AVX2.

use super::super::emit::{Operand, Split, VPAND, VPOR, Vex, constant, dwords, qwords, vex};
use super::{LEFT, PADDB, PSHUFB, PSHUFD, PSUBB, SHIFT_DWORDS, SHIFT_QWORDS, ZERO, is_register};

const MOVDDUP: Vex = vex(1, 3, 0x12);
const SHUFPD: Vex = vex(1, 1, 0xC6);
const PSHUFLW: Vex = vex(1, 3, 0x70);
const PUNPCKLQDQ: Vex = vex(1, 1, 0x6C);
const MOVD: Vex = vex(1, 1, 0x6E);

/// Immediate of `PSHUFD` that takes the quadwords that the bits of `quadwords`
/// name.
fn quadword_order(quadwords: u8) -> u8 {
    let doublewords = |bit: u8| if quadwords >> bit & 1 == 0 { 0x4 } else { 0xE };
    doublewords(0) | doublewords(1) << 4
}

impl Split<'_> {
    /// Replace a permutation, or return false for another instruction.
    pub(super) fn permute(
        &mut self,
        insn: Vex,
        long: bool,
        target: u8,
        [first, second]: [Operand; 2],
        immediate: u8,
    ) -> bool {
        let part = |split: &Self, operand, upper| split.part(operand, upper);
        match (insn.map, insn.pp, insn.opcode) {
            // VBROADCASTSS, VBROADCASTSD, VPBROADCASTD, VPBROADCASTQ.
            (2, 1, 0x18 | 0x58) => self.repeat(4, long, target, second),
            (2, 1, 0x19 | 0x59) => self.repeat(8, long, target, second),
            (2, 1, 0x78) => self.repeat(1, long, target, second),
            (2, 1, 0x79) => self.repeat(2, long, target, second),
            // VBROADCASTF128, VBROADCASTI128.
            (2, 1, 0x1A | 0x5A) => {
                let lane = part(self, second, false);
                self.put_lanes(target, [lane, lane]);
            }
            // VINSERTF128, VINSERTI128.
            (3, 1, 0x18 | 0x38) => {
                let inserted = part(self, second, false);
                let lanes = if immediate & 1 == 0 {
                    [inserted, part(self, first, true)]
                } else {
                    [part(self, first, false), inserted]
                };
                self.put_lanes(target, lanes);
            }
            // VEXTRACTF128, VEXTRACTI128 with the target as the operand.
            (3, 1, 0x19 | 0x39) => {
                let lane = self.register_part(target, immediate & 1 != 0);
                let value = self.host(lane, 1);
                if let Operand::Register(register) = second {
                    // The value may be in the register whose upper half is cleared.
                    self.clear_upper(register);
                    self.put_lower(register, value);
                } else {
                    self.put(second, value);
                }
            }
            // VPERM2F128, VPERM2I128.
            (3, 1, 0x06 | 0x46) => {
                let lanes = [0, 4].map(|position| {
                    let selection = immediate >> position;
                    let source = if selection & 2 == 0 { first } else { second };
                    match selection & 8 {
                        0 => part(self, source, selection & 1 != 0),
                        _ => ZERO,
                    }
                });
                self.put_lanes(target, lanes);
            }
            // VPERMQ, VPERMPD.
            (3, 1, 0x00 | 0x01) => {
                let lanes = [false, true].map(|upper| part(self, second, upper));
                let results = [0, 4].map(|position| {
                    let result = self.spare(position / 4);
                    self.take_quadwords(result, lanes, immediate >> position & 15);
                    result
                });
                self.put_upper(target, results[1]);
                self.put_lower(target, results[0]);
            }
            // VPERMILPS, VPERMILPD by an immediate.
            (3, 1, 0x04 | 0x05) => self.write_halves(long, target, |split, upper| {
                let half = split.part(second, upper);
                let order = match (insn.opcode, upper) {
                    (0x04, _) => immediate,
                    (_, false) => quadword_order(immediate),
                    (_, true) => quadword_order(immediate >> 2),
                };
                split.unary_part(PSHUFD, (target, upper), half, Some(order))
            }),
            // VPERMILPS, VPERMILPD by a register.
            (2, 1, 0x0C | 0x0D) => self.write_halves(long, target, |split, upper| {
                let [value, control] = [first, second].map(|source| split.part(source, upper));
                let bytes = split.spare(1);
                split.byte_positions(insn.opcode == 0x0D, bytes, control, 3);
                let result = split.spare(0);
                split.get(result, value);
                split.sse_registers(PSHUFB, result, bytes);
                result
            }),
            // VPERMPS, VPERMD.
            (2, 1, 0x16 | 0x36) => {
                let lanes = [false, true].map(|upper| part(self, second, upper));
                let indices = [false, true].map(|upper| part(self, first, upper));
                let results = [4, 0].map(|spare| {
                    let result = self.spare(spare);
                    self.look_up_doublewords(result, lanes, indices[usize::from(spare == 0)]);
                    result
                });
                self.put_upper(target, results[1]);
                self.put_lower(target, results[0]);
            }
            _ => return false,
        }
        true
    }

    /// Write both halves of `target`, which may be sources of each other.
    fn put_lanes(&mut self, target: u8, [lower, upper]: [Operand; 2]) {
        let [low, high] = [self.spare(0), self.spare(1)];
        self.get(low, lower);
        self.get(high, upper);
        self.put_upper(target, high);
        self.put_lower(target, low);
    }

    /// Repeat the lowest element of `source`.
    fn repeat(&mut self, element: u32, long: bool, target: u8, source: Operand) {
        let source = self.part(source, false);
        let result = self.spare(0);
        match element {
            8 if is_register(source) => self.sse_op(PSHUFD, result, source, Some(0x44)),
            8 => self.sse_op(MOVDDUP, result, source, None),
            _ => {
                // The memory operand is a part of the state or of a stack slot, so
                // that a doubleword can be read.
                if !is_register(source) {
                    self.sse_op(MOVD, result, source, None);
                }
                let value = if is_register(source) {
                    source
                } else {
                    Operand::Register(result)
                };
                match element {
                    4 => self.sse_op(PSHUFD, result, value, Some(0)),
                    2 => {
                        self.sse_op(PSHUFLW, result, value, Some(0));
                        self.sse_registers(PUNPCKLQDQ, result, result);
                    }
                    _ => {
                        self.get(result, value);
                        self.sse_op(PSHUFB, result, ZERO, None);
                    }
                }
            }
        }
        self.put_lower(target, result);
        if long {
            self.put_upper(target, result);
        } else {
            self.clear_upper(target);
        }
    }

    /// Write two of the four quadwords in `lanes`. The low bits of `selection`
    /// are the number of the first one, and the bits above them of the second.
    fn take_quadwords(&mut self, result: u8, lanes: [Operand; 2], selection: u8) {
        let [first, second] = [selection & 3, selection >> 2 & 3];
        let lane = |quadword: u8| lanes[usize::from(quadword >> 1)];
        let bits = (first & 1) | (second & 1) << 1;
        if first >> 1 == second >> 1 {
            let lane = self.whole(lane(first), 2);
            self.sse_op(PSHUFD, result, lane, Some(quadword_order(bits)));
        } else {
            self.get(result, lane(first));
            let second = self.whole(lane(second), 2);
            self.sse_op(SHUFPD, result, second, Some(bits));
        }
    }

    /// Turn element numbers into the numbers of the bytes in the elements, as
    /// `PSHUFB` takes them. `mask` selects the bits of a doubleword number. A
    /// quadword number is in bit 1.
    fn byte_positions(&mut self, is_quadword: bool, target: u8, numbers: Operand, mask: u32) {
        self.get(target, numbers);
        if is_quadword {
            self.sse_shift(SHIFT_QWORDS, LEFT, target, 2);
            self.sse_op(VPAND, target, qwords(8), None);
            let repeated = constant(1, |byte| u64::from(byte % 16 / 8 * 8));
            self.sse_op(PSHUFB, target, repeated, None);
            self.sse_op(PADDB, target, constant(1, |byte| u64::from(byte % 8)), None);
        } else {
            self.sse_op(VPAND, target, dwords(mask), None);
            self.sse_shift(SHIFT_DWORDS, LEFT, target, 2);
            let repeated = constant(1, |byte| u64::from(byte % 16 / 4 * 4));
            self.sse_op(PSHUFB, target, repeated, None);
            self.sse_op(PADDB, target, constant(1, |byte| u64::from(byte % 4)), None);
        }
    }

    /// The doublewords of `lanes` with the numbers in `indices`.
    fn look_up_doublewords(&mut self, result: u8, lanes: [Operand; 2], indices: Operand) {
        let [bytes, positions, other] = [self.spare(1), self.spare(2), self.spare(3)];
        self.byte_positions(false, bytes, indices, 7);
        // PSHUFB clears a byte with a negative number. These are 16 to 31 for the
        // lower lane, and 0 to 15 for the upper one.
        self.get(positions, Operand::Register(bytes));
        self.sse_op(PADDB, positions, constant(1, |_| 0x70), None);
        self.sse_op(PSUBB, bytes, constant(1, |_| 0x10), None);
        self.get(result, lanes[0]);
        self.sse_registers(PSHUFB, result, positions);
        self.get(other, lanes[1]);
        self.sse_registers(PSHUFB, other, bytes);
        self.sse_registers(VPOR, result, other);
    }
}
