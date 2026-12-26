//! Shifts, rotates and three-operand bitwise functions.
//!
//! `USHL` and `SSHL` shift each lane by the signed value in the low byte of the
//! count lane, to the right if it is negative. A count of the lane width or more
//! gives zero, or copies of the sign for `SSHL` to the right.

use crate::ir::ops::{OpKind, SmirOp, X86XopPackedBitKind};
use crate::ir::types::{ShiftOp, SrcOperand, VReg, VecElementType, VecWidth};

use super::super::encoding::{
    ABS, BIC, CMHI, NEG, ORN, SHL, SLI, SRI, SSHL, SSHR, SUB, UMIN, USHL, USHR,
};
use super::super::graph::{Bits, Byte, Graph, Id, Inline, NoInline, ZERO_PIECE, constant_value};
use super::{Builder, pieces};

/// Description of a shift with a variable count.
#[derive(Clone, Copy)]
struct LaneShift {
    shift: ShiftOp,
    lane: u32,
}

impl Builder {
    pub(super) fn shift_op(&mut self, op: &SmirOp) -> Inline<bool> {
        match &op.kind {
            OpKind::VShift {
                dst,
                src,
                amount: SrcOperand::Imm(amount),
                shift,
                elem,
                lanes,
            } => {
                let lane = elem.bytes();
                let bytes = u32::from(*lanes) * lane;
                let amount = *amount as u32 % (8 * lane);
                let ids = self.shift_by_constant(*src, bytes, lane, *shift, amount)?;
                self.write_ids(*dst, &ids, bytes, false)?;
            }
            OpKind::X86PackedShiftImm {
                dst,
                src,
                width,
                elem: _,
                shift,
                amount,
                byte_lane: true,
            } => {
                let source = self.read_vector(*src)?;
                let amount = usize::from(*amount);
                let mut value = [ZERO_PIECE; 4];
                for (from, to) in source.iter().zip(&mut value).take(pieces(width.bytes())) {
                    for (index, byte) in to.iter_mut().enumerate() {
                        let position = match shift {
                            ShiftOp::Lsl => index.checked_sub(amount),
                            _ => Some(index + amount),
                        };
                        *byte = position
                            .and_then(|position| from.get(position))
                            .copied()
                            .unwrap_or(Byte::Const(0));
                    }
                }
                self.write_vector(*dst, &value, false)?;
            }
            OpKind::X86PackedShiftImm {
                dst,
                src,
                width,
                elem,
                shift,
                amount,
                byte_lane: false,
            } => {
                let bytes = width.bytes();
                let amount = u32::from(*amount);
                let ids = self.shift_by_constant(*src, bytes, elem.bytes(), *shift, amount)?;
                self.write_ids(*dst, &ids, bytes, false)?;
            }
            OpKind::X86PackedShift {
                dst,
                src,
                count,
                width,
                elem,
                shift,
            } => {
                let count = self.read_scalar(*count)?;
                let shape = LaneShift {
                    shift: *shift,
                    lane: elem.bytes(),
                };
                let ids = self.shift_by_scalar(*src, width.bytes(), shape, &count)?;
                self.write_ids(*dst, &ids, width.bytes(), false)?;
            }
            OpKind::X86PackedShiftVariable {
                dst,
                src,
                count,
                mask,
                width,
                elem,
                shift,
                zeroing,
            } => {
                let shape = LaneShift {
                    shift: *shift,
                    lane: elem.bytes(),
                };
                let source = self.vector_ids(*src, width.bytes())?;
                let counts = self.vector_ids(*count, width.bytes())?;
                let ids: Vec<Id> = source
                    .iter()
                    .zip(&counts)
                    .map(|(source, count)| self.graph().shift_lanes(shape, *source, *count))
                    .collect();
                self.write_masked(*dst, &ids, *elem, *width, *mask, *zeroing, false)?;
            }
            OpKind::X86PackedRotate {
                dst,
                src,
                count,
                mask,
                amount,
                width,
                elem,
                left,
                zeroing,
            } => {
                let ids = self.funnel((*src, *src), *count, *amount, *elem, *width, *left)?;
                self.write_masked(*dst, &ids, *elem, *width, *mask, *zeroing, false)?;
            }
            OpKind::X86PackedFunnelShift {
                dst,
                src,
                fill,
                count,
                mask,
                amount,
                width,
                elem,
                left,
                zeroing,
            } => {
                let ids = self.funnel((*src, *fill), *count, *amount, *elem, *width, *left)?;
                self.write_masked(*dst, &ids, *elem, *width, *mask, *zeroing, false)?;
            }
            OpKind::X86XopPackedBit {
                dst,
                src,
                count,
                elem,
                kind,
            } => {
                let lane = elem.bytes();
                let source = self.vector_ids(*src, 16)?[0];
                let count = match count {
                    SrcOperand::Reg(count) => self.vector_ids(*count, 16)?[0],
                    SrcOperand::Imm(count) => {
                        let count = i64::from(*count as i8) as u64;
                        self.graph().splat(lane, count)
                    }
                    _ => return Err(NoInline),
                };
                let id = self.graph().signed_shift(*kind, lane, source, count);
                self.write_ids(*dst, &[id], 16, false)?;
            }
            OpKind::X86TernaryLogic {
                dst,
                src1,
                src2,
                src3,
                mask,
                imm,
                width,
                elem,
                zeroing,
            } => {
                let first = self.vector_ids(*src1, width.bytes())?;
                let second = self.vector_ids(*src2, width.bytes())?;
                let third = self.vector_ids(*src3, width.bytes())?;
                let ids: Vec<Id> = (0..first.len())
                    .map(|piece| {
                        let sources = [first[piece], second[piece], third[piece]];
                        self.graph().ternary(*imm, sources)
                    })
                    .collect();
                self.write_masked(*dst, &ids, *elem, *width, *mask, *zeroing, false)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Shift every lane by the same amount, which can exceed the lane width.
    fn shift_by_constant(
        &mut self,
        src: VReg,
        bytes: u32,
        lane: u32,
        shift: ShiftOp,
        amount: u32,
    ) -> Inline<Vec<Id>> {
        let source = self.vector_ids(src, bytes)?;
        source
            .iter()
            .map(|source| {
                self.graph()
                    .shift_constant(shift, lane, *source, amount)
                    .ok_or(NoInline)
            })
            .collect()
    }

    /// Shift every lane by the same 64-bit count.
    fn shift_by_scalar(
        &mut self,
        src: VReg,
        bytes: u32,
        shape: LaneShift,
        count: &Bits,
    ) -> Inline<Vec<Id>> {
        let lane = shape.lane;
        if let Some(count) = constant_value(count) {
            let amount = count.min(u64::from(8 * lane)) as u32;
            return self.shift_by_constant(src, bytes, lane, shape.shift, amount);
        }
        let source = self.vector_ids(src, bytes)?;
        let bytes = self.lane_bytes(count, 8)?;
        let both = self
            .graph()
            .register(&std::array::from_fn(|index| bytes[index % 8]))?;
        let graph = self.graph();
        let width = graph.splat(8, u64::from(8 * lane));
        let in_range = graph.v3s(CMHI, 8, width, both);
        // All lanes shift by the low byte of the count.
        let counts = if shape.shift == ShiftOp::Asr {
            let limit = graph.splat(8, u64::from(8 * lane));
            let limited = graph.select(in_range, both, limit);
            graph.duplicate(1, limited, 0)
        } else {
            graph.duplicate(1, both, 0)
        };
        Ok(source
            .iter()
            .map(|source| match shape.shift {
                ShiftOp::Asr => {
                    let counts = graph.v2s(NEG, 1, counts);
                    graph.v3s(SSHL, lane, *source, counts)
                }
                shift => {
                    let counts = if shift == ShiftOp::Lsl {
                        counts
                    } else {
                        graph.v2s(NEG, 1, counts)
                    };
                    let shifted = graph.v3s(USHL, lane, *source, counts);
                    graph.and(shifted, in_range)
                }
            })
            .collect())
    }

    /// Shift lanes of the first source and fill them from the second one.
    fn funnel(
        &mut self,
        (value, fill): (VReg, VReg),
        count: Option<VReg>,
        amount: u8,
        elem: VecElementType,
        width: VecWidth,
        left: bool,
    ) -> Inline<Vec<Id>> {
        let lane = elem.bytes();
        let values = self.vector_ids(value, width.bytes())?;
        let fills = self.vector_ids(fill, width.bytes())?;
        let Some(count) = count else {
            let amount = u32::from(amount) % (8 * lane);
            return Ok(values
                .iter()
                .zip(&fills)
                .map(|(value, fill)| {
                    self.graph()
                        .funnel_constant(left, lane, *value, *fill, amount)
                })
                .collect());
        };
        let counts = self.vector_ids(count, width.bytes())?;
        Ok((0..values.len())
            .map(|piece| {
                self.graph()
                    .funnel_lanes(left, lane, values[piece], fills[piece], counts[piece])
            })
            .collect())
    }
}

impl Graph {
    fn shift_constant(&mut self, shift: ShiftOp, lane: u32, n: Id, amount: u32) -> Option<Id> {
        let bits = 8 * lane;
        Some(match shift {
            _ if amount == 0 => n,
            ShiftOp::Asr => self.shr(SSHR, lane, n, amount.min(bits)),
            _ if amount >= bits => self.zero(),
            ShiftOp::Lsl => self.shl(SHL, lane, n, amount),
            ShiftOp::Lsr => self.shr(USHR, lane, n, amount),
            _ => return None,
        })
    }

    /// Shift each lane by the unsigned count in the same lane.
    fn shift_lanes(&mut self, shape: LaneShift, n: Id, counts: Id) -> Id {
        let LaneShift { shift, lane } = shape;
        let width = self.splat(lane, u64::from(8 * lane));
        if shift == ShiftOp::Asr {
            let limited = if lane == 8 {
                let in_range = self.v3s(CMHI, 8, width, counts);
                self.select(in_range, counts, width)
            } else {
                self.v3s(UMIN, lane, counts, width)
            };
            let counts = self.v2s(NEG, lane, limited);
            return self.v3s(SSHL, lane, n, counts);
        }
        let in_range = self.v3s(CMHI, lane, width, counts);
        let counts = if shift == ShiftOp::Lsl {
            counts
        } else {
            self.v2s(NEG, lane, counts)
        };
        let shifted = self.v3s(USHL, lane, n, counts);
        self.and(shifted, in_range)
    }

    fn funnel_constant(&mut self, left: bool, lane: u32, value: Id, fill: Id, amount: u32) -> Id {
        if amount == 0 {
            return value;
        }
        let bits = 8 * lane;
        // SRI and SLI insert the shifted source below or above the kept bits.
        if left {
            let shifted = self.shl(SHL, lane, value, amount);
            let word = SRI | ((lane * 16 - (bits - amount)) << 16);
            self.tied(word, shifted, &[fill])
        } else {
            let shifted = self.shr(USHR, lane, value, amount);
            let word = SLI | ((bits + (bits - amount)) << 16);
            self.tied(word, shifted, &[fill])
        }
    }

    fn funnel_lanes(&mut self, left: bool, lane: u32, value: Id, fill: Id, counts: Id) -> Id {
        let bits = u64::from(8 * lane);
        let low_bits = self.splat(lane, bits - 1);
        let counts = self.and(counts, low_bits);
        let width = self.splat(lane, bits);
        let (value_counts, fill_counts) = if left {
            (counts, self.v3s(SUB, lane, counts, width))
        } else {
            (
                self.v2s(NEG, lane, counts),
                self.v3s(SUB, lane, width, counts),
            )
        };
        let value = self.v3s(USHL, lane, value, value_counts);
        let fill = self.v3s(USHL, lane, fill, fill_counts);
        self.orr(value, fill)
    }

    /// XOP shift or rotate. The low byte of each count lane is signed.
    fn signed_shift(&mut self, kind: X86XopPackedBitKind, lane: u32, n: Id, counts: Id) -> Id {
        if kind == X86XopPackedBitKind::Rotate {
            return self.funnel_lanes(true, lane, n, n, counts);
        }
        // Reduce the magnitude of the count modulo the lane width.
        let unused = 8 * lane - 8;
        let counts = self.shl(SHL, lane, counts, unused);
        let counts = self.shr(SSHR, lane, counts, unused);
        let negative = self.sign_mask(lane, counts);
        let magnitude = self.v2s(ABS, lane, counts);
        let low_bits = self.splat(lane, u64::from(8 * lane - 1));
        let magnitude = self.and(magnitude, low_bits);
        let inverted = self.eor(magnitude, negative);
        let counts = self.v3s(SUB, lane, inverted, negative);
        let word = if kind == X86XopPackedBitKind::ArithmeticShift {
            SSHL
        } else {
            USHL
        };
        self.v3s(word, lane, n, counts)
    }

    /// The function whose value for bits a, b and c is bit `4 a + 2 b + c` of
    /// `table`.
    fn ternary(&mut self, table: u8, [a, b, c]: [Id; 3]) -> Id {
        let bit = |index: u8| table >> index & 1;
        // Split the table by the value of each variable.
        let by_a = (table & 0xf, table >> 4);
        let by_b = (
            bit(0) | bit(1) << 1 | bit(4) << 2 | bit(5) << 3,
            bit(2) | bit(3) << 1 | bit(6) << 2 | bit(7) << 3,
        );
        let by_c = (
            bit(0) | bit(2) << 1 | bit(4) << 2 | bit(6) << 3,
            bit(1) | bit(3) << 1 | bit(5) << 2 | bit(7) << 3,
        );
        let splits = [(by_a, a, b, c), (by_b, b, a, c), (by_c, c, a, b)];
        let ((off, on), selector, left, right) = splits
            .into_iter()
            .min_by_key(|((off, on), ..)| split_cost(*off, *on))
            .unwrap_or((by_a, a, b, c));
        if on == off {
            return self.binary(on, left, right);
        }
        if on == !off & 0xf {
            let off = self.binary(off, left, right);
            return self.eor(selector, off);
        }
        match (off, on) {
            (0, _) => {
                let on = self.binary(on, left, right);
                self.and(on, selector)
            }
            (0xf, _) => {
                let on = self.binary(on, left, right);
                self.bitwise(ORN, on, selector)
            }
            (_, 0) => {
                let off = self.binary(off, left, right);
                self.bitwise(BIC, off, selector)
            }
            (_, 0xf) => {
                let off = self.binary(off, left, right);
                self.orr(off, selector)
            }
            _ => {
                let on = self.binary(on, left, right);
                let off = self.binary(off, left, right);
                self.select(selector, on, off)
            }
        }
    }

    /// The function whose value for bits a and b is bit `2 a + b` of `table`.
    fn binary(&mut self, table: u8, a: Id, b: Id) -> Id {
        match table & 0xf {
            0x0 => self.zero(),
            0x1 => {
                let either = self.orr(a, b);
                self.not(either)
            }
            0x2 => self.bitwise(BIC, b, a),
            0x3 => self.not(a),
            0x4 => self.bitwise(BIC, a, b),
            0x5 => self.not(b),
            0x6 => self.eor(a, b),
            0x7 => {
                let both = self.and(a, b);
                self.not(both)
            }
            0x8 => self.and(a, b),
            0x9 => {
                let difference = self.eor(a, b);
                self.not(difference)
            }
            0xa => b,
            0xb => self.bitwise(ORN, b, a),
            0xc => a,
            0xd => self.bitwise(ORN, a, b),
            0xe => self.orr(a, b),
            _ => self.ones(),
        }
    }
}

/// Instructions for a function of two variables.
fn binary_cost(table: u8) -> u32 {
    match table & 0xf {
        0xa | 0xc => 0,
        0x1 | 0x7 | 0x9 => 2,
        _ => 1,
    }
}

/// Instructions for a function that is split by one variable.
fn split_cost(off: u8, on: u8) -> u32 {
    if on == off {
        binary_cost(on)
    } else if on == !off & 0xf || on == 0 || on == 0xf {
        1 + binary_cost(off)
    } else if off == 0 || off == 0xf {
        1 + binary_cost(on)
    } else {
        1 + binary_cost(on) + binary_cost(off)
    }
}
