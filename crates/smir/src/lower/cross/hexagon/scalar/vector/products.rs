//! Word × halfword integer and fractional products. All arithmetic
//! through rounding fits in a signed 64-bit temporary.
use super::*;
use VecElementType::{I16, I32};

impl<H: Host> Compiler<'_, H> {
    pub(super) fn word_product(&mut self, op: &OpKind) -> Option<()> {
        let e = Expr::default();
        let (dst, result) = match *op {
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
                let x = Chunk(self.vectors.read(src1, Vector)?);
                let y = Chunk(self.vectors.read(src2, Vector)?);
                let old = self.vector_accumulator(dst, acc)?;
                let result = pack(&e, 32, |offset| {
                    let a = lane(&e, x, offset, 32, true);
                    let b = lane(&e, y, offset + 16 * u32::from(odd), 16, signed2);
                    let p = e.bin(Mul, a, b);
                    Some(e.bin(Add, p, lane(&e, old, offset, 32, false)))
                })?;
                (dst, result)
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
                let x = Chunk(self.vectors.read(src1, Vector)?);
                let y = Chunk(self.vectors.read(src2, Vector)?);
                let result = pack(&e, 32, |offset| {
                    let a = lane(&e, x, offset, 16, true);
                    let b = lane(&e, y, offset + 16, 16, true);
                    Some(e.bin(Shl, e.bin(Mul, a, b), 16))
                })?;
                (dst, result)
            }
            K::VMulSubLaneFrac {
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
            } => {
                match (odd, signed2, shift, sat, acc, rnd2) {
                    (false, false, 16, false, false, false) | (true, true, 15, true, _, _) => {}
                    _ => return None,
                }
                let x = Chunk(self.vectors.read(src1, Vector)?);
                let y = Chunk(self.vectors.read(src2, Vector)?);
                let old = self.vector_accumulator(dst, acc)?;
                let result = pack(&e, 32, |offset| {
                    let a = lane(&e, x, offset, 32, true);
                    let b = lane(&e, y, offset + 16 * u32::from(odd), 16, signed2);
                    let product = e.bin(Mul, a, b);
                    let sum = e.bin(Add, product, lane(&e, old, offset, 32, true));
                    // Rounding is ((sum >> 14) + 1) >> 1. The bias
                    // precedes the final arithmetic shift even for ties
                    // below zero. The accumulator is part of the sum.
                    let scaled = if rnd2 {
                        e.bin(Sar, e.bin(Add, e.bin(Sar, sum, 14), 1), 1)
                    } else {
                        e.bin(Sar, sum, u64::from(shift))
                    };
                    Some(if sat {
                        lanes::clamp(&e, scaled, 32, true)
                    } else {
                        scaled
                    })
                })?;
                (dst, result)
            }
            K::VMulWord64Pair {
                dst_lo,
                dst_hi,
                src1,
                src2,
                mode: mode @ 0..=1,
            } => return self.word_pair([dst_lo, dst_hi], src1, src2, mode == 1),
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
                let x = Chunk(self.vectors.read(dst, Vector)?);
                let u = Chunk(self.vectors.read(src, Vector)?);
                let result = pack(&e, 16, |offset| {
                    let a = lane(&e, x, offset, 16, true);
                    let b = lane(&e, u, offset, 16, signed_u);
                    // The high two bits of Vu select one halfword
                    // within the packet-entry scalar register pair.
                    let index = lane(&e, u, offset + 14, 2, false);
                    let entry = e.bin(Shr, table, e.bin(Shl, index, 4));
                    let bias = e.bin(Shl, lane(&e, entry, 0, 16, signed_t), 15);
                    let p = e.bin(Shl, e.bin(Mul, a, b), u64::from(shl));
                    let full = e.bin(if sub { Sub } else { Add }, p, bias);
                    Some(lanes::clamp(&e, e.bin(Sar, full, 16), 16, true))
                })?;
                (dst, result)
            }
            _ => return None,
        };
        self.result_vector(dst, Vector, e, result)
    }

    fn word_pair(&mut self, dst: [VReg; 2], src1: VReg, src2: VReg, odd: bool) -> Option<()> {
        let e = Expr::default();
        let x = Chunk(self.vectors.read(src1, Vector)?);
        let y = Chunk(self.vectors.read(src2, Vector)?);
        let old_lo = self.vector_accumulator(dst[0], odd)?;
        let old_hi = self.vector_accumulator(dst[1], odd)?;
        let mut high = 0.into();
        let low = pack(&e, 32, |offset| {
            let a = lane(&e, x, offset, 32, true);
            let b = lane(&e, y, offset + 16 * u32::from(odd), 16, odd);
            let product = e.bin(Mul, a, b);
            let full = e.bin(Add, product, lane(&e, old_hi, offset, 32, true));
            let upper = lane(&e, full, 16, 32, false);
            high = e.bin(Or, high, e.bin(Shl, upper, u64::from(offset)));
            // The second step retains the upper half of the previous
            // low word in bits 15:0. The first step fills them with zero.
            let keep = lane(&e, old_lo, offset + 16, 16, false);
            Some(e.bin(Or, e.bin(Shl, full, 16), keep))
        })?;
        self.result_pair(dst, e, [low, high])
    }
}
