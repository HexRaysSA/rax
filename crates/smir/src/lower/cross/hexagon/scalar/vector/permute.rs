//! Fixed HVX permutations and scalar lane crossings (V69 HVX chapter 6).
use super::*;
use Value::ChunkIndex;
use predicates::blend;

fn element_bits(elem: VecElementType) -> Option<u32> {
    match elem {
        VecElementType::I8 => Some(8),
        VecElementType::I16 => Some(16),
        _ => None,
    }
}

// Select the first or second lane of every double-width group, placing
// Vv in the low lane and Vu in the high lane of the result.
fn interleave(e: &Expr, u: Value, v: Value, bits: u32, odd: bool) -> Value {
    let pick = match bits {
        8 => 0x00ff_00ff_00ff_00ff,
        _ => 0x0000_ffff_0000_ffff,
    };
    let shift = u64::from(bits);
    if odd {
        blend(e, Value::Constant(pick), e.bin(Shr, v, shift), u)
    } else {
        blend(e, Value::Constant(pick), v, e.bin(Shl, u, shift))
    }
}

// Deal separates even and odd elements. Each output cell consumes
// two consecutive input cells. Shuffle performs the inverse transpose.
fn transpose(e: &Expr, src: Span, bits: u32, deal: bool) -> Option<Value> {
    if deal {
        let start = e.bin(Shl, ChunkIndex, 1);
        let parity = e.select(e.bit(ChunkIndex, 3), u64::from(bits), 0);
        let a = e.bin(Shr, e.indexed(src, start), parity);
        let b = e.bin(Shr, e.indexed(src, e.bin(Add, start, 1)), parity);
        pack(e, bits, |offset| {
            let input = if offset < 32 { a } else { b };
            Some(lane(e, input, (offset % 32) * 2, bits, false))
        })
    } else {
        let index = e.bin(Shr, ChunkIndex, 1);
        let shift = e.bin(Shl, e.bit(ChunkIndex, 0), 5);
        let a = e.bin(Shr, e.indexed(src, index), shift);
        let b = e.bin(Shr, e.indexed(src, e.bin(Add, index, 8)), shift);
        pack(e, bits, |offset| {
            let input = if offset & bits == 0 { a } else { b };
            Some(lane(e, input, offset / (2 * bits) * bits, bits, false))
        })
    }
}

// Four 32-byte quarters, Vv then Vu. Take bytes 0 and 2 of each word
// in separate quarters. The four cell reads each supply two output bytes.
fn deal_even(e: &Expr, u: Span, v: Span) -> Option<Value> {
    let second = e.bit(ChunkIndex, 3);
    let shift = e.bin(Shl, e.bit(ChunkIndex, 2), 4);
    let start = e.bin(Shl, ChunkIndex, 2);
    let cells: [_; 4] = std::array::from_fn(|i| {
        let index = e.bin(Add, start, i as u64);
        let cell = e.select(second, e.indexed(u, index), e.indexed(v, index));
        e.bin(Shr, cell, shift)
    });
    pack(e, 8, |offset| {
        let cell = cells[(offset / 16) as usize];
        Some(lane(e, cell, (offset & 8) * 4, 8, false))
    })
}

// A window can cross the Vv/Vu seam or end exactly at byte 256.
// The input index is masked inside each span. Avoid shifting by 64.
fn align(e: &Expr, u: Span, v: Span, amount: &SrcOperand, left: bool) -> Option<Value> {
    let offset = shifts::scalar_count(e, amount, 128)?;
    let start = if left {
        e.bin(Sub, 128, offset)
    } else {
        offset
    };
    let index = e.bin(Add, ChunkIndex, e.bin(Shr, start, 3));
    let read = |i| e.select(e.bit(i, 4), e.indexed(u, i), e.indexed(v, i));
    let shift = e.bin(Shl, e.bin(And, start, 7), 3);
    let a = e.bin(Shr, read(index), shift);
    let b = e.bin(Shl, read(e.bin(Add, index, 1)), e.negate(shift));
    Some(e.bin(Or, a, e.select(shift, b, 0)))
}

impl<H: Host> Compiler<'_, H> {
    pub(super) fn vector_permutation(&mut self, op: &OpKind) -> Option<()> {
        let e = Expr::default();
        let (dst, result) = match *op {
            K::VExtractWord { dst, src, sel } => {
                let input = self.vectors.read(src, Vector)?;
                let cell = e.indexed(input, e.bin(Shr, sel, 3));
                let shift = e.bin(Shl, e.bit(sel.into(), 2), 5);
                let value = e.bin(And, e.bin(Shr, cell, shift), 0xffff_ffff);
                return e.emit(self, &[(dst, value)], 0.into());
            }
            K::VInsertWordR { dst, scalar } => {
                let old = Chunk(self.vectors.read(dst, Vector)?);
                let first = blend(&e, 0xffff_ffff.into(), scalar.into(), old);
                (dst, e.select(ChunkIndex, old, first))
            }
            K::VRotr { dst, src, amount } => {
                let [data, counts] = self.vector_pair([src, amount])?;
                let value = pack(&e, 32, |offset| {
                    let word = lane(&e, data, offset, 32, false);
                    let count = lane(&e, counts, offset, 5, false);
                    Some(e.bin(Shr, e.bin(Mul, word, 0x0000_0001_0000_0001), count))
                })?;
                (dst, value)
            }
            K::VAlign {
                dst,
                src1,
                src2,
                ref amount,
                left,
            } => {
                let u = self.vectors.read(src1, Vector)?;
                let v = self.vectors.read(src2, Vector)?;
                (dst, align(&e, u, v, amount, left)?)
            }
            K::VDealB4W { dst, src1, src2 } => {
                let u = self.vectors.read(src1, Vector)?;
                let v = self.vectors.read(src2, Vector)?;
                (dst, deal_even(&e, u, v)?)
            }
            K::VShuffle2 {
                dst,
                src,
                elem,
                deal,
            } => {
                let input = self.vectors.read(src, Vector)?;
                (dst, transpose(&e, input, element_bits(elem)?, deal)?)
            }
            K::VShuffleEO {
                dst,
                src1,
                src2,
                elem,
                odd,
            } => {
                let [u, v] = self.vector_pair([src1, src2])?;
                (dst, interleave(&e, u, v, element_bits(elem)?, odd))
            }
            K::VShuffleEOPair {
                dst_lo,
                dst_hi,
                src1,
                src2,
                elem,
            } => {
                let [u, v] = self.vector_pair([src1, src2])?;
                let bits = element_bits(elem)?;
                let results = [false, true].map(|odd| interleave(&e, u, v, bits, odd));
                return self.result_pair([dst_lo, dst_hi], e, results);
            }
            K::VSwap {
                dst_lo,
                dst_hi,
                mask_q,
                src1,
                src2,
            } => {
                let [u, v] = self.vector_pair([src1, src2])?;
                let mask = Chunk(self.vectors.read(mask_q, Predicate)?);
                let results = [blend(&e, mask, u, v), blend(&e, mask, v, u)];
                return self.result_pair([dst_lo, dst_hi], e, results);
            }
            _ => return None,
        };
        self.result_vector(dst, Vector, e, result)
    }
}
