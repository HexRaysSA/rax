//! Widening arithmetic, products and sums of products. A sum wraps unless the
//! operation saturates it, so the lanes of the result are wide enough.
use super::*;
use VecElementType::{I8, I16, I32};

/// Second factor of an operation with lanes of its first factor.
#[derive(Clone, Copy)]
enum Factor {
    Line(usize),
    /// A vector of equal words. Its lanes have half or a quarter of the width.
    Word {
        cell: usize,
        bits: u8,
        signed: bool,
    },
}

impl Factor {
    /// Lanes of `bits` in one block.
    fn load(self, k: &mut Kernel, block: usize, bits: u8) -> V {
        match self {
            Factor::Line(cell) => k.load(cell, block),
            Factor::Word {
                cell,
                bits: narrow,
                signed,
            } => {
                // Put each narrow lane into the top of its wide lanes.
                let mut lanes = k.repeat(32, cell, 0);
                let mut width = narrow;
                while width < bits {
                    lanes = k.zip_low(width, lanes, lanes);
                    width *= 2;
                }
                k.shr(bits, signed, lanes, bits - narrow)
            }
        }
    }
}

/// Even or odd lanes, extended to twice the width.
fn widen(k: &mut Kernel, bits: u8, signed: bool, odd: bool, a: V) -> V {
    if odd {
        k.odd(bits, signed, a)
    } else {
        k.even(bits, signed, a)
    }
}

impl<H: Host> Compiler<'_, H> {
    fn factor(
        &mut self,
        reg: VReg,
        elem: VecElementType,
        bits: u8,
        signed: bool,
    ) -> Option<Factor> {
        let cell = self.vector(reg)?;
        let narrow = element(elem)?;
        if narrow == bits {
            Some(Factor::Line(cell))
        } else if narrow < bits && self.vectors.is_uniform(cell) {
            Some(Factor::Word {
                cell,
                bits: narrow,
                signed,
            })
        } else {
            None
        }
    }

    /// One result, with the prior value as an optional last input.
    fn accumulate<const I: usize>(
        &mut self,
        dst: VReg,
        acc: bool,
        inputs: [usize; I],
        mut compute: impl FnMut(&mut Kernel, usize, [V; I], Option<V>) -> Option<V>,
    ) -> Option<()> {
        self.accumulate_all([dst], acc, inputs, |k, block, values, [old]| {
            Some([compute(k, block, values, old)?])
        })
    }

    fn accumulate_all<const I: usize, const O: usize>(
        &mut self,
        dst: [VReg; O],
        acc: bool,
        inputs: [usize; I],
        mut compute: impl FnMut(&mut Kernel, usize, [V; I], [Option<V>; O]) -> Option<[V; O]>,
    ) -> Option<()> {
        let mut old = [None; O];
        for (old, reg) in old.iter_mut().zip(dst) {
            *old = self.previous(reg, acc)?;
        }
        let mut block = 0;
        self.vertical(inputs, dst.map(|reg| (reg, Vector)), |k, values| {
            let old = old.map(|cell| cell.map(|cell| k.load(cell, block)));
            let results = compute(k, block, values, old);
            block += 1;
            results
        })
    }

    fn widening(
        &mut self,
        dst: [VReg; 2],
        src: [VReg; 2],
        elem: VecElementType,
        acc: bool,
        mut compute: impl FnMut(&mut Kernel, u8, bool, [V; 2]) -> V,
    ) -> Option<()> {
        if dst[0] == dst[1] || !matches!(elem, I8 | I16) {
            return None;
        }
        let bits = element(elem)?;
        let inputs = [self.vector(src[0])?, self.vector(src[1])?];
        self.accumulate_all(dst, acc, inputs, |k, _, values, old| {
            Some([false, true].map(|odd| {
                let value = compute(k, bits, odd, values);
                match old[usize::from(odd)] {
                    Some(old) => k.add(2 * bits, value, old),
                    None => value,
                }
            }))
        })
    }

    /// Products of words and halfwords with 48 significant bits.
    fn fractional(&mut self, op: &OpKind) -> Option<()> {
        let K::VMulSubLaneFrac {
            dst,
            src1,
            src2,
            out_elem: I32,
            sub_elem: I16,
            odd,
            signed1: true,
            signed2,
            shl1: false,
            rnd: false,
            shift,
            sat,
            acc,
            rnd2,
        } = *op
        else {
            return None;
        };
        match (odd, signed2, shift, sat, acc, rnd2) {
            (false, false, 16, false, false, false) | (true, true, 15, true, _, _) => {}
            _ => return None,
        }
        let inputs = [self.vector(src1)?, self.vector(src2)?];
        self.accumulate(dst, acc, inputs, |k, _, [a, b], old| {
            let b = widen(k, 16, signed2, odd, b);
            let mut sums = k.word_products(true, a, b);
            if let Some(old) = old {
                let old = k.extend_words(old);
                sums = [0, 1].map(|part| k.add(64, sums[part], old[part]));
            }
            if !sat {
                let shifted = sums.map(|sum| k.shr(64, false, sum, 16));
                return Some(k.merge_words(shifted));
            }
            let scaled = sums.map(|sum| {
                if !rnd2 {
                    return k.shr(64, true, sum, 15);
                }
                let partial = k.shr(64, true, sum, 14);
                let one = k.fill(64, 1);
                let raised = k.add(64, partial, one);
                k.shr(64, true, raised, 1)
            });
            Some(k.saturate_words(scaled))
        })
    }

    /// The two steps of a product of words. The second one adds to the first.
    fn word_steps(&mut self, dst: [VReg; 2], src: [VReg; 2], second: bool) -> Option<()> {
        if dst[0] == dst[1] {
            return None;
        }
        let inputs = [self.vector(src[0])?, self.vector(src[1])?];
        self.accumulate_all(dst, second, inputs, |k, _, [a, b], [old_low, old_high]| {
            let b = widen(k, 16, second, second, b);
            let mut sums = k.word_products(true, a, b);
            if let Some(old) = old_high {
                let old = k.extend_words(old);
                sums = [0, 1].map(|part| k.add(64, sums[part], old[part]));
            }
            let low = k.merge_words(sums);
            let mut low = k.shl(32, low, 16);
            if let Some(old) = old_low {
                let kept = k.shr(32, false, old, 16);
                low = k.or(low, kept);
            }
            let upper = sums.map(|sum| k.shr(64, false, sum, 16));
            Some([low, k.merge_words(upper)])
        })
    }

    /// Products of unsigned bytes and coefficients of ten bits. A word has
    /// the low bytes of three coefficients and their high bits in byte 3.
    fn matrix_blocks(
        &mut self,
        dst: [VReg; 2],
        src: [VReg; 4],
        terms: &[(u8, u8, u8, u8)],
        acc: bool,
    ) -> Option<()> {
        if dst[0] == dst[1] {
            return None;
        }
        let mut inputs = [0; 4];
        for (cell, reg) in inputs.iter_mut().zip(src) {
            *cell = self.vector(reg)?;
        }
        self.accumulate_all(dst, acc, inputs, |k, _, inputs, mut sums| {
            for &(vector, byte, coefficient, target) in terms {
                let data = k.shl(32, inputs[usize::from(vector)], 24 - 8 * byte);
                let data = k.shr(32, false, data, 24);
                // Join the parts at the top of the word, then extend the sign.
                let word = inputs[2 + usize::from(coefficient / 3)];
                let place = coefficient % 3;
                let low = k.shl(32, word, 24 - 8 * place);
                let low = k.shr(32, false, low, 2);
                let high = k.shl(32, word, 6 - 2 * place);
                let highest = k.fill(32, 3 << 30);
                let high = k.and(high, highest);
                let joined = k.or(high, low);
                let factor = k.shr(32, true, joined, 22);
                let product = k.mul(32, data, factor);
                let sum = &mut sums[usize::from(target)];
                *sum = Some(match *sum {
                    Some(sum) => k.add(32, sum, product),
                    None => product,
                });
            }
            Some(sums.map(|sum| sum.unwrap_or_else(|| k.fill(32, 0))))
        })
    }

    fn reduce(&mut self, op: &OpKind) -> Option<()> {
        let K::VReduceMul {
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
        } = *op
        else {
            return None;
        };
        match (src1_elem, src2_elem, out_elem, taps, sat) {
            (I8, I8, I16, 2, false)
            | (I8, I8, I32, 4, false)
            | (I16, I8, I16, 1, false)
            | (I16, I8, I32, 2, false)
            | (I16, I16, I32, 2, true)
            | (I32, I8 | I16, I32, 1, false) => {}
            _ => return None,
        }
        if sat && !signed1 && !signed2 {
            // The products need 32 bits without a sign.
            return None;
        }
        let bits = element(src1_elem)?;
        let factor = self.factor(src2, src2_elem, bits, signed2)?;
        let inputs = [self.vector(src1)?];
        // An extended factor has a sign in any case and keeps its value.
        let signed = [signed1, signed2 || !matches!(factor, Factor::Line(_))];
        self.accumulate(dst, acc, inputs, |k, block, [a], old| {
            let b = factor.load(k, block, bits);
            if sat {
                let even = k.products(16, false, signed, a, b);
                let odd = k.products(16, true, signed, a, b);
                return Some(match old {
                    Some(old) => k.add_three_sat(old, even, odd),
                    None => k.add_sat(32, true, even, odd),
                });
            }
            let sum = match taps {
                1 => k.mul(bits, a, b),
                2 => k.dot_products(bits, signed, a, b),
                _ => k.byte_dot_products(signed, a, b),
            };
            Some(match old {
                Some(old) => k.add(taps * bits, sum, old),
                None => sum,
            })
        })
    }

    fn reduce_pairs(&mut self, op: &OpKind) -> Option<()> {
        match *op {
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
                let table = self.vector(src2)?;
                self.widening(
                    [dst_lo, dst_hi],
                    [src_lo, src_hi],
                    pair_elem,
                    acc,
                    |k, _, odd, [a, b]| {
                        let first = 2 * u8::from(odd);
                        let [x, y] = [(a, first), (b, first + 1)].map(|(value, byte)| {
                            let factor = k.repeat(8, table, byte);
                            // Extend the byte from the top of a narrow lane.
                            let factor = k.shr(bits, signed2, factor, bits - 8);
                            let value = widen(k, bits, signed1, odd, value);
                            let factor = k.even(bits, signed2, factor);
                            k.mul(2 * bits, value, factor)
                        });
                        k.add(2 * bits, x, y)
                    },
                )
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
            } if dst_lo != dst_hi => {
                let inputs = [
                    self.vector(src_lo)?,
                    self.vector(src2_lo)?,
                    self.vector(src_hi)?,
                    self.vector(src2_hi)?,
                ];
                let results = [(dst_lo, Vector), (dst_hi, Vector)];
                self.vertical(inputs, results, |k, [a, b, c, d]| {
                    Some([false, true].map(|odd| {
                        let x = k.products(8, odd, [signed1, signed2], a, b);
                        let y = k.products(8, odd, [signed1, signed2], c, d);
                        k.add(16, x, y)
                    }))
                })
            }
            _ => None,
        }
    }

    /// Windows that start at the first or the second lane of a pair.
    fn slide(&mut self, op: &OpKind) -> Option<()> {
        let K::VSlideReduceMul {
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
        } = *op
        else {
            return None;
        };
        let inputs = [self.vector(src_lo)?, self.vector(src_hi)?];
        let bits = element(src_elem)?;
        let factor = self.factor(src2, rt_elem, bits, signed2)?;
        match (src_elem, rt_elem, out_elem, mode, sat) {
            (I8, I8, I16, 0 | 1, false) | (I16, I8, I32, 0 | 1, false) if dst_lo != dst_hi => {}
            (I16, I16, I32, 2, true) if signed1 || signed2 => {
                let table = self.vector(src2)?;
                let signed = [signed1, signed2];
                return self.accumulate(dst_lo, acc, inputs, |k, _, [u, v], old| {
                    let (first, second) = (k.repeat(16, table, 0), k.repeat(16, table, 2));
                    let x = k.products(16, true, signed, u, first);
                    let y = k.products(16, false, signed, v, second);
                    Some(match old {
                        Some(old) => k.add_three_sat(old, x, y),
                        None => k.add_sat(32, true, x, y),
                    })
                });
            }
            _ => return None,
        }
        self.accumulate_all([dst_lo, dst_hi], acc, inputs, |k, block, values, old| {
            let factor = factor.load(k, block, bits);
            let factors = [false, true].map(|odd| widen(k, bits, signed2, odd, factor));
            Some([0, 1].map(|side: usize| {
                let lane = |k: &mut Kernel, index: usize| {
                    widen(k, bits, signed1, index % 2 != 0, values[index / 2])
                };
                let (a, b) = (lane(k, side), lane(k, side + 1));
                let x = k.mul(2 * bits, a, factors[0]);
                let y = k.mul(2 * bits, b, factors[1]);
                let mut sum = k.add(2 * bits, x, y);
                if mode == 1 {
                    let last = lane(k, side + 2);
                    sum = k.add(2 * bits, sum, last);
                }
                match old[side] {
                    Some(old) => k.add(2 * bits, sum, old),
                    None => sum,
                }
            }))
        })
    }

    fn rotated(&mut self, op: &OpKind) -> Option<()> {
        let K::VRotReduceMulPair {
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
        } = *op
        else {
            return None;
        };
        match (src_elem, rt_elem, mode, imm, abs_diff) {
            (I8, I8, 0, 0..=1, _) | (I16, I16, 1, 0, true) => {}
            _ => return None,
        }
        if dst_lo == dst_hi || (abs_diff && (signed1 || signed2)) {
            return None;
        }
        let bits = element(src_elem)?;
        let inputs = [self.vector(src_lo)?, self.vector(src_hi)?];
        let table = self.vector(src2)?;
        self.accumulate_all([dst_lo, dst_hi], acc, inputs, |k, _, values, old| {
            Some([0, 1].map(|side: usize| {
                // Bytes of a word that come from the second vector.
                let second = match (side, imm) {
                    (0, 0) => 0,
                    (0, _) => 0x0000_00ff,
                    (_, 0) => 0x0000_ffff,
                    _ => 0x00ff_ffff,
                };
                let data = if second == 0 {
                    values[0]
                } else {
                    let mask = k.fill(32, second);
                    k.select(mask, values[1], values[0])
                };
                // The first byte takes this coefficient, and the others follow.
                let first = 8 * ((2 * side as u8 + 4 - imm) % 4);
                let word = k.repeat(32, table, 0);
                let factor = if first == 0 {
                    word
                } else {
                    let low = k.shr(32, false, word, first);
                    let high = k.shl(32, word, 32 - first);
                    k.or(low, high)
                };
                let mut sum = if abs_diff {
                    let mut sums = k.difference(bits, false, data, factor);
                    let mut width = bits;
                    while width < 32 {
                        sums = k.pair_sums(width, false, sums);
                        width *= 2;
                    }
                    sums
                } else {
                    k.byte_dot_products([signed1, signed2], data, factor)
                };
                if let Some(old) = old[side] {
                    sum = k.add(32, sum, old);
                }
                sum
            }))
        })
    }

    pub(super) fn product_blocks(&mut self, op: &OpKind) -> Option<()> {
        match *op {
            K::VWidenAddSub {
                dst_lo,
                dst_hi,
                src1,
                src2,
                src_elem,
                signed1,
                signed2,
                sub,
                acc,
            } => self.widening(
                [dst_lo, dst_hi],
                [src1, src2],
                src_elem,
                acc,
                |k, bits, odd, [a, b]| {
                    let a = widen(k, bits, signed1, odd, a);
                    let b = widen(k, bits, signed2, odd, b);
                    if sub {
                        k.sub(2 * bits, a, b)
                    } else {
                        k.add(2 * bits, a, b)
                    }
                },
            ),
            K::VWidenMul {
                dst_lo,
                dst_hi,
                src1,
                src2,
                src_elem,
                signed1,
                signed2,
                acc,
            } => self.widening(
                [dst_lo, dst_hi],
                [src1, src2],
                src_elem,
                acc,
                |k, bits, odd, [a, b]| k.products(bits, odd, [signed1, signed2], a, b),
            ),
            K::VMulEvenWiden {
                dst,
                src1,
                src2,
                src_elem: I16,
                signed1: false,
                signed2: false,
                acc,
            } => {
                let inputs = [self.vector(src1)?, self.vector(src2)?];
                self.accumulate(dst, acc, inputs, |k, _, [a, b], old| {
                    let product = k.products(16, false, [false; 2], a, b);
                    Some(match old {
                        Some(old) => k.add(32, product, old),
                        None => product,
                    })
                })
            }
            K::VMpyHsatAcc {
                dst_lo,
                dst_hi,
                src,
                scalar,
            } if dst_lo != dst_hi => {
                let e = Expr::default();
                let upper = e.bin(Shr, scalar, 16);
                let factors = self.scalars(e, [scalar.into(), upper])?;
                let inputs = [self.vector(src)?];
                self.accumulate_all([dst_lo, dst_hi], true, inputs, |k, _, [a], old| {
                    let mut half = |side: usize| {
                        let factor = k.splat(16, factors[side]);
                        let product = k.products(16, side != 0, [true; 2], a, factor);
                        Some(k.add_sat(32, true, old[side]?, product))
                    };
                    Some([half(0)?, half(1)?])
                })
            }
            K::VMulShiftSat {
                dst,
                src1,
                src2,
                src_elem: I16,
                lanes: 64,
                signed1,
                signed2,
                shift_left,
                round,
                sat_bits,
                out_shift: 16,
            } => {
                match (signed1, signed2, shift_left, round, sat_bits) {
                    (true, true, 1, _, 32) | (false, false, 0, false, 0) => {}
                    _ => return None,
                }
                let inputs = [self.vector(src1)?, self.vector(src2)?];
                self.vertical(inputs, [(dst, Vector)], |k, [a, b]| {
                    Some([if signed1 {
                        k.doubled_products(round, a, b)
                    } else {
                        k.high_products(a, b)
                    }])
                })
            }
            K::VMulSubLane {
                dst,
                src1,
                src2,
                out_elem: I32,
                sub_elem: I16,
                odd,
                signed1: true,
                signed2,
                acc,
            } => {
                let inputs = [self.vector(src1)?, self.vector(src2)?];
                self.accumulate(dst, acc, inputs, |k, _, [a, b], old| {
                    let b = widen(k, 16, signed2, odd, b);
                    let product = k.mul(32, a, b);
                    Some(match old {
                        Some(old) => k.add(32, product, old),
                        None => product,
                    })
                })
            }
            K::VMulSubLaneSh {
                dst,
                src1,
                src2,
                out_elem: I32,
                sub_elem: I16,
                odd1: false,
                odd2: true,
                signed1: true,
                signed2: true,
                shl: 16,
            } => {
                let inputs = [self.vector(src1)?, self.vector(src2)?];
                self.vertical(inputs, [(dst, Vector)], |k, [a, b]| {
                    let b = k.odd(16, false, b);
                    let product = k.mul(16, a, b);
                    Some([k.shl(32, product, 16)])
                })
            }
            K::VMulSubLaneFrac { .. } => self.fractional(op),
            K::VMpaHhSat {
                dst,
                src,
                table,
                signed_u,
                signed_t,
                shl,
                sub,
            } => {
                match (signed_u, signed_t, shl, sub) {
                    (true, true, 1, false) | (false, false, 0, _) => {}
                    _ => return None,
                }
                let [table] = self.scalars(Expr::default(), [table.into()])?;
                let inputs = [self.vector(dst)?, self.vector(src)?];
                self.vertical(inputs, [(dst, Vector)], |k, [a, b]| {
                    // The high two bits of a halfword select a bias.
                    let index = k.shr(16, false, b, 14);
                    let (scale, second) = (k.fill(16, 0x0202), k.fill(16, 0x0100));
                    let bytes = k.mul(16, index, scale);
                    let bytes = k.or(bytes, second);
                    let table = k.splat(64, table);
                    let biases = k.shuffle(table, bytes);
                    let mut half = |odd| {
                        let product = k.products(16, odd, [true, signed_u], a, b);
                        let bias = widen(k, 16, signed_t, odd, biases);
                        // The sums have 33 bits. All bits below bit 15 of
                        // the bias are clear, so one of the shifts can be
                        // done before the addition.
                        let sum = if signed_u {
                            let bias = k.shl(32, bias, 14);
                            k.add(32, product, bias)
                        } else {
                            let bias = k.shl(32, bias, 15);
                            if sub {
                                k.halving_sub(32, true, product, bias)
                            } else {
                                k.average(32, true, false, product, bias)
                            }
                        };
                        let result = k.shr(32, true, sum, 15);
                        k.clamp(32, true, result, 0xffff_8000, 0x7fff)
                    };
                    let (even, odd) = (half(false), half(true));
                    Some([k.merge(16, even, odd)])
                })
            }
            K::VMulWord64Pair {
                dst_lo,
                dst_hi,
                src1,
                src2,
                mode: mode @ 0..=1,
            } => self.word_steps([dst_lo, dst_hi], [src1, src2], mode == 1),
            K::V6Mpy {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                src2_lo,
                src2_hi,
                horizontal,
                phase: phase @ 0..=3,
                acc,
            } => {
                let terms = crate::ir::ops::v6mpy_terms(horizontal, phase);
                let data = [src_lo, src_hi, src2_lo, src2_hi];
                self.matrix_blocks([dst_lo, dst_hi], data, terms, acc)
            }
            K::VReduceMul { .. } => self.reduce(op),
            K::VSlideReduceMul { .. } => self.slide(op),
            K::VRotReduceMulPair { .. } => self.rotated(op),
            _ => self.reduce_pairs(op),
        }
    }
}
