//! Sliding dot products and sums of absolute differences. Window
//! placement is fixed by the opcode and immediate, never by guest data.
use super::*;
use VecElementType::{I8, I16, I32};

fn term(e: &Expr, a: Value, b: Value, difference: bool) -> Value {
    if difference {
        let d = e.bin(Sub, a, b);
        e.select(e.cmp(Condition::Slt, d, 0), e.negate(d), d)
    } else {
        e.bin(Mul, a, b)
    }
}

impl<H: Host> Compiler<'_, H> {
    pub(super) fn window_products(&mut self, op: &OpKind) -> Option<()> {
        match *op {
            K::VSlideReduceMul {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                src2,
                src_elem,
                rt_elem,
                out_elem,
                mode,
                signed1,
                signed2,
                sat,
                set_ovf: false,
                acc,
            } => {
                let bits = match (src_elem, rt_elem, out_elem, mode, sat) {
                    (I8, I8, I16, 0 | 1, false) => 8,
                    (I16, I8, I32, 0 | 1, false) | (I16, I16, I32, 2, true) => 16,
                    _ => return None,
                };
                let cbits = rt_elem.bytes() * 8;
                let width = bits * 2;
                let e = Expr::default();
                let input = self.vector_pair([src_lo, src_hi])?;
                let factor = self.vectors.read(src2, Vector)?;
                let dst = [dst_lo, dst_hi];
                if mode == 2 {
                    // Single result with the inner two halfwords and
                    // a signed word accumulator. Clamp the final sum.
                    let old = self.vector_accumulator(dst_lo, acc)?;
                    let coefficients = e.indexed(factor, 0.into());
                    let c0 = lane(&e, coefficients, 0, 16, signed2);
                    let c1 = lane(&e, coefficients, 16, 16, signed2);
                    let result = pack(&e, 32, |offset| {
                        let u = lane(&e, input[0], offset + 16, 16, signed1);
                        let v = lane(&e, input[1], offset, 16, signed1);
                        let sum = e.bin(Add, e.bin(Mul, u, c0), e.bin(Mul, v, c1));
                        let full = e.bin(Add, sum, lane(&e, old, offset, 32, true));
                        Some(lanes::clamp(&e, full, 32, true))
                    })?;
                    return self.result_vector(dst_lo, Vector, e, result);
                }
                let coefficients = reduce::factor_chunk(&e, factor, bits / cbits)?;
                let mut half = |side: usize| {
                    let old = self.vector_accumulator(dst[side], acc)?;
                    pack(&e, width, |offset| {
                        // Each window starts at narrow element 0 or 1
                        // of [u0,u1,v0,v1]. Only vtmpy adds a third term.
                        let data = |j: usize| {
                            lane(
                                &e,
                                input[j / 2],
                                offset + (j % 2) as u32 * bits,
                                bits,
                                signed1,
                            )
                        };
                        let coeff = |j: u32| {
                            lane(
                                &e,
                                coefficients,
                                (offset / bits + j) * cbits,
                                cbits,
                                signed2,
                            )
                        };
                        let mut sum = e.bin(
                            Add,
                            e.bin(Mul, data(side), coeff(0)),
                            e.bin(Mul, data(side + 1), coeff(1)),
                        );
                        if mode == 1 {
                            sum = e.bin(Add, sum, data(side + 2));
                        }
                        Some(e.bin(Add, sum, lane(&e, old, offset, width, false)))
                    })
                };
                let values = [half(0)?, half(1)?];
                self.result_pair(dst, e, values)
            }
            K::VRotReduceMulPair {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                src2,
                src_elem,
                rt_elem,
                out_elem: I32,
                imm,
                mode,
                signed1,
                signed2,
                acc,
                abs_diff,
            } => {
                match (src_elem, rt_elem, mode, imm, abs_diff) {
                    (I8, I8, 0, 0..=1, _) | (I16, I16, 1, 0, true) => {}
                    _ => return None,
                }
                let e = Expr::default();
                let input = self.vector_pair([src_lo, src_hi])?;
                let r = e.indexed(self.vectors.read(src2, Vector)?, 0.into());
                let dst = [dst_lo, dst_hi];
                let mut half = |side: usize| {
                    let old = self.vector_accumulator(dst[side], acc)?;
                    pack(&e, 32, |offset| {
                        let mut sum = lane(&e, old, offset, 32, true);
                        if mode == 1 {
                            for k in 0..2usize {
                                let pos = side + k;
                                let x = lane(
                                    &e,
                                    input[pos / 2],
                                    offset + 16 * (pos % 2) as u32,
                                    16,
                                    signed1,
                                );
                                let y = lane(&e, r, 16 * k as u32, 16, signed2);
                                sum = e.bin(Add, sum, term(&e, x, y, true));
                            }
                        } else {
                            // For immediate 1 the window crosses into
                            // the second vector one byte earlier.
                            let window = if side == 0 {
                                [imm, 0, 0, 0]
                            } else {
                                [1, 1, imm, 0]
                            };
                            for (k, which) in window.into_iter().enumerate() {
                                let coeff = (k + 2 * side + 4 - usize::from(imm)) % 4;
                                let x = lane(
                                    &e,
                                    input[usize::from(which)],
                                    offset + 8 * k as u32,
                                    8,
                                    signed1,
                                );
                                let y = lane(&e, r, 8 * coeff as u32, 8, signed2);
                                sum = e.bin(Add, sum, term(&e, x, y, abs_diff));
                            }
                        }
                        Some(sum)
                    })
                };
                let values = [half(0)?, half(1)?];
                self.result_pair(dst, e, values)
            }
            _ => None,
        }
    }
}
