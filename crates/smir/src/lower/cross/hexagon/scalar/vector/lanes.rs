//! Hexagon V69 HVX chapter 6. Arithmetic is exact in i64 for two
//! extended 32-bit lanes and a one-bit rounding bias. HVX saturation
//! never contributes to the scalar overflow flag.
use super::*;
use Condition::{Sgt, Slt};
use VLaneOp as L;

pub(super) fn clamp(e: &Expr, value: Value, bits: u32, signed: bool) -> Value {
    let (lo, hi) = if signed {
        let sign = 1u64 << (bits - 1);
        (sign.wrapping_neg(), sign - 1)
    } else {
        (0, mask(bits))
    };
    let nonnegative_or_signed = e.select(e.cmp(Slt, value, lo), lo, value);
    e.select(e.cmp(Sgt, value, hi), hi, nonnegative_or_signed)
}

fn arithmetic(e: &Expr, op: L, x: Value, y: Value, bits: u32, signed: bool) -> Option<Value> {
    Some(match op {
        L::Add => e.bin(Add, x, y),
        L::Sub => e.bin(Sub, x, y),
        L::Mul => e.bin(Mul, x, y),
        L::Min => e.select(e.cmp(Slt, x, y), x, y),
        L::Max => e.select(e.cmp(Sgt, x, y), x, y),
        L::AddSat => clamp(e, e.bin(Add, x, y), bits, signed),
        L::SubSat => clamp(e, e.bin(Sub, x, y), bits, signed),
        L::Avg | L::AvgRnd => {
            let sum = e.bin(Add, x, y);
            let biased = if matches!(op, L::AvgRnd) {
                e.bin(Add, sum, 1)
            } else {
                sum
            };
            e.bin(Sar, biased, 1)
        }
        L::AbsDiff => {
            let diff = e.bin(Sub, x, y);
            e.select(e.cmp(Slt, diff, 0), e.negate(diff), diff)
        }
        _ => return None,
    })
}

fn bit_count(e: &Expr, x: Value) -> Value {
    let pairs = e.bin(Sub, x, e.bin(And, e.bin(Shr, x, 1), 0x5555_5555));
    let nibbles = e.bin(
        Add,
        e.bin(And, pairs, 0x3333_3333),
        e.bin(And, e.bin(Shr, pairs, 2), 0x3333_3333),
    );
    let bytes = e.bin(
        And,
        e.bin(Add, nibbles, e.bin(Shr, nibbles, 4)),
        0x0f0f_0f0f,
    );
    e.bin(And, e.bin(Shr, e.bin(Mul, bytes, 0x0101_0101), 24), 0xff)
}

impl<H: Host> Compiler<'_, H> {
    pub(super) fn vector_binary(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        elem: VecElementType,
        lanes: u8,
        op: L,
        signed: bool,
    ) -> Option<()> {
        let shape = if elem == VecElementType::I64 && lanes == 2 {
            Predicate
        } else {
            lane_bits(elem, lanes)?;
            Vector
        };
        let left = self.vectors.read(src1, shape)?;
        let right = self.vectors.read(src2, shape)?;
        if left == right && matches!(op, L::Or | L::And) {
            // The packet lifter expresses a full 1024-bit copy as a
            // self-OR. Immutability makes this a pure name binding.
            return self.bind_vector(dst, left);
        }
        let x = Chunk(left);
        let y = Chunk(right);
        let e = Expr::default();
        let value = match op {
            L::And => e.bin(And, x, y),
            L::AndNot => e.bin(And, x, e.bin(Xor, y, u64::MAX)),
            L::Or => e.bin(Or, x, y),
            L::OrNot => e.bin(Or, x, e.bin(Xor, y, u64::MAX)),
            L::Xor => e.bin(Xor, x, y),
            L::Not => e.bin(Xor, x, u64::MAX),
            _ => {
                let bits = lane_bits(elem, lanes)?;
                pack(&e, bits, |offset| {
                    let a = lane(&e, x, offset, bits, signed);
                    let b = lane(&e, y, offset, bits, signed);
                    arithmetic(&e, op, a, b, bits, signed)
                })?
            }
        };
        self.result_vector(dst, shape, e, value)
    }

    pub(super) fn vector_unary(
        &mut self,
        dst: VReg,
        src: VReg,
        bits: u32,
        op: u8,
        signed: bool,
    ) -> Option<()> {
        let x = Chunk(self.vectors.read(src, Vector)?);
        let e = Expr::default();
        let value = if op == 0 {
            e.bin(Xor, x, u64::MAX)
        } else {
            pack(&e, bits, |offset| {
                let a = lane(&e, x, offset, bits, matches!(op, 1 | 2));
                Some(match op {
                    1 | 2 if signed => {
                        let abs = e.select(e.cmp(Slt, a, 0), e.negate(a), a);
                        if op == 1 {
                            abs
                        } else {
                            clamp(&e, abs, bits, true)
                        }
                    }
                    3 => e.bin(Sub, e.clz(a), u64::from(64 - bits)),
                    4 => bit_count(&e, a),
                    5 | 7 => {
                        // Complement a negative lane. Its leading ones
                        // become zeros, including the sign bit itself.
                        let invert = e.select(e.bit(a, bits - 1), mask(bits), 0);
                        let leading = e.clz(e.bin(Xor, a, invert));
                        e.bin(Sub, leading, u64::from(64 - bits) + u64::from(op == 5))
                    }
                    _ => return None,
                })
            })?
        };
        self.result_vector(dst, Vector, e, value)
    }
}
