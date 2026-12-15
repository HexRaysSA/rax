//! Grouped products. A signed 64-bit sum holds even two full unsigned
//! 16-by-16 products plus an accumulator. Narrow only on the final sum.
use super::*;
use VecElementType::{I8, I16, I32};

/// When the second factor has narrower elements than the first, the
/// same number of lanes occupies only a fraction of a cell. Calculate
/// the source index and the bit position independently of guest data.
pub(super) fn factor_chunk(e: &Expr, span: Span, ratio: u32) -> Option<Value> {
    match ratio {
        1 => Some(Chunk(span)),
        2 | 4 => {
            let index = e.bin(Shr, Value::ChunkIndex, u64::from(ratio.ilog2()));
            let within = e.bin(And, Value::ChunkIndex, u64::from(ratio - 1));
            let shift = e.bin(Mul, within, u64::from(64 / ratio));
            Some(e.bin(Shr, e.indexed(span, index), shift))
        }
        _ => None,
    }
}

impl<H: Host> Compiler<'_, H> {
    pub(super) fn reduce_products(&mut self, op: &OpKind) -> Option<()> {
        match *op {
            K::VReduceMul {
                dst,
                src1,
                src2,
                src1_elem,
                src2_elem,
                out_elem,
                taps,
                signed1,
                signed2,
                sat,
                set_ovf: false,
                acc,
            } => {
                match (src1_elem, src2_elem, out_elem, taps, sat) {
                    (I8, I8, I16, 2, false)
                    | (I8, I8, I32, 4, false)
                    | (I16, I8, I16, 1, false)
                    | (I16, I8, I32, 2, false)
                    | (I16, I16, I32, 2, true)
                    | (I32, I8 | I16, I32, 1, false) => {}
                    _ => return None,
                }
                let bits = src1_elem.bytes() * 8;
                let rhs_bits = src2_elem.bytes() * 8;
                let width = out_elem.bytes() * 8;
                let e = Expr::default();
                let a = Chunk(self.vectors.read(src1, Vector)?);
                let b = factor_chunk(&e, self.vectors.read(src2, Vector)?, bits / rhs_bits)?;
                let prev = self.vector_accumulator(dst, acc)?;
                let result = pack(&e, width, |offset| {
                    let mut sum = lane(&e, prev, offset, width, true);
                    for k in 0..u32::from(taps) {
                        let i = offset / bits + k;
                        let x = lane(&e, a, i * bits, bits, signed1);
                        let y = lane(&e, b, i * rhs_bits, rhs_bits, signed2);
                        sum = e.bin(Add, sum, e.bin(Mul, x, y));
                    }
                    Some(if sat {
                        lanes::clamp(&e, sum, width, true)
                    } else {
                        sum
                    })
                })?;
                self.result_vector(dst, Vector, e, result)
            }
            K::VPairReduceMul {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                src2,
                pair_elem,
                rt_elem: I8,
                out_elem,
                signed1,
                signed2,
                acc,
            } => {
                let bits = match (pair_elem, out_elem) {
                    (I8, I16) => 8,
                    (I16, I32) => 16,
                    _ => return None,
                };
                let e = Expr::default();
                let a = self.vector_pair([src_lo, src_hi])?;
                let coefficients = e.indexed(self.vectors.read(src2, Vector)?, 0.into());
                let dst = [dst_lo, dst_hi];
                let mut half = |side: usize| {
                    let old = self.vector_accumulator(dst[side], acc)?;
                    let first = lane(&e, coefficients, 16 * side as u32, 8, signed2);
                    let second = lane(&e, coefficients, 16 * side as u32 + 8, 8, signed2);
                    pack(&e, bits * 2, |offset| {
                        let pos = offset + side as u32 * bits;
                        let x = lane(&e, a[0], pos, bits, signed1);
                        let y = lane(&e, a[1], pos, bits, signed1);
                        let sum = e.bin(Add, e.bin(Mul, x, first), e.bin(Mul, y, second));
                        Some(e.bin(Add, sum, lane(&e, old, offset, bits * 2, false)))
                    })
                };
                let values = [half(0)?, half(1)?];
                self.result_pair(dst, e, values)
            }
            K::VPairPairReduceMul {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                src2_lo,
                src2_hi,
                narrow_elem: I8,
                out_elem: I16,
                signed1,
                signed2,
            } => {
                let e = Expr::default();
                let x = self.vector_pair([src_lo, src_hi])?;
                let y = self.vector_pair([src2_lo, src2_hi])?;
                let half = |side: u32| {
                    pack(&e, 16, |offset| {
                        let pos = offset + side * 8;
                        let product = |i: usize| {
                            e.bin(
                                Mul,
                                lane(&e, x[i], pos, 8, signed1),
                                lane(&e, y[i], pos, 8, signed2),
                            )
                        };
                        Some(e.bin(Add, product(0), product(1)))
                    })
                };
                let values = [half(0)?, half(1)?];
                self.result_pair([dst_lo, dst_hi], e, values)
            }
            _ => None,
        }
    }
}
