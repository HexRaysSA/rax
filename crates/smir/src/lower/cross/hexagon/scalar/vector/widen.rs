//! V69 HVX chapter 6. Widening arithmetic splits even and odd lanes.
//! Unpack instead fills the first vector before continuing in the second.
use super::*;

fn narrow_bits(elem: VecElementType) -> Option<u32> {
    match elem {
        VecElementType::I8 => Some(8),
        VecElementType::I16 => Some(16),
        _ => None,
    }
}

impl<H: Host> Compiler<'_, H> {
    fn widen_binary(
        &mut self,
        dst: [VReg; 2],
        src: [VReg; 2],
        elem: VecElementType,
        signed: [bool; 2],
        operation: Binary,
        acc: bool,
    ) -> Option<()> {
        let bits = narrow_bits(elem)?;
        let a = Chunk(self.vectors.read(src[0], Vector)?);
        let b = Chunk(self.vectors.read(src[1], Vector)?);
        let e = Expr::default();
        let mut half = |which: usize| {
            let old = if acc {
                Some(Chunk(self.vectors.read(dst[which], Vector)?))
            } else {
                None
            };
            pack(&e, 2 * bits, |offset| {
                let pos = offset + bits * which as u32;
                let x = lane(&e, a, pos, bits, signed[0]);
                let y = lane(&e, b, pos, bits, signed[1]);
                let value = e.bin(operation, x, y);
                Some(if let Some(prev) = old {
                    e.bin(Add, value, lane(&e, prev, offset, 2 * bits, false))
                } else {
                    value
                })
            })
        };
        let values = [half(0)?, half(1)?];
        self.result_pair(dst, e, values)
    }

    fn extend_pair(
        &mut self,
        dst: [VReg; 2],
        src: VReg,
        elem: VecElementType,
        signed: bool,
        interleave: bool,
        insert: bool,
    ) -> Option<()> {
        let bits = narrow_bits(elem)?;
        let a = self.vectors.read(src, Vector)?;
        let e = Expr::default();
        let mut half = |which: usize| {
            // In linear order each half consumes eight source cells.
            // Two consecutive output iterations use the low then high
            // 32 bits of the same input cell (V69 HVX pp.225-226).
            let input = if interleave {
                Chunk(a)
            } else {
                let index = e.bin(Add, e.bin(Shr, Value::ChunkIndex, 1), 8 * which as u64);
                let shift = e.bin(Shl, e.bit(Value::ChunkIndex, 0), 5);
                e.bin(Shr, e.indexed(a, index), shift)
            };
            let extended = pack(&e, bits * 2, |offset| {
                let pos = if interleave {
                    offset + which as u32 * bits
                } else {
                    offset / 2
                };
                let x = lane(&e, input, pos, bits, signed);
                Some(if insert {
                    e.bin(Shl, x, u64::from(bits))
                } else {
                    x
                })
            })?;
            Some(if insert {
                let old = Chunk(self.vectors.read(dst[which], Vector)?);
                e.bin(Or, old, extended)
            } else {
                extended
            })
        };
        let values = [half(0)?, half(1)?];
        self.result_pair(dst, e, values)
    }

    fn saturated_product_pair(&mut self, dst: [VReg; 2], src: VReg, scalar: VReg) -> Option<()> {
        let e = Expr::default();
        let input = Chunk(self.vectors.read(src, Vector)?);
        let mut half = |which: usize| {
            let old = Chunk(self.vectors.read(dst[which], Vector)?);
            let shift = which as u32 * 16;
            let coefficient = lane(&e, scalar.into(), shift, 16, true);
            pack(&e, 32, |offset| {
                let x = lane(&e, input, offset + shift, 16, true);
                let prev = lane(&e, old, offset, 32, true);
                let full = e.bin(Add, prev, e.bin(Mul, x, coefficient));
                Some(lanes::clamp(&e, full, 32, true))
            })
        };
        let values = [half(0)?, half(1)?];
        self.result_pair(dst, e, values)
    }

    pub(super) fn widen_operation(&mut self, op: &OpKind) -> Option<()> {
        let e = Expr::default();
        let (dst, value) = match *op {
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
            } => {
                return self.widen_binary(
                    [dst_lo, dst_hi],
                    [src1, src2],
                    src_elem,
                    [signed1, signed2],
                    if sub { Sub } else { Add },
                    acc,
                );
            }
            K::VWidenMul {
                dst_lo,
                dst_hi,
                src1,
                src2,
                src_elem,
                signed1,
                signed2,
                acc,
            } => {
                return self.widen_binary(
                    [dst_lo, dst_hi],
                    [src1, src2],
                    src_elem,
                    [signed1, signed2],
                    Mul,
                    acc,
                );
            }
            K::VWidenExt {
                dst_lo,
                dst_hi,
                src,
                src_elem,
                signed,
                interleave,
            } => {
                return self.extend_pair(
                    [dst_lo, dst_hi],
                    src,
                    src_elem,
                    signed,
                    interleave,
                    false,
                );
            }
            K::VUnpackOAcc {
                dst_lo,
                dst_hi,
                src,
                src_elem,
            } => return self.extend_pair([dst_lo, dst_hi], src, src_elem, false, false, true),
            K::VMpyHsatAcc {
                dst_lo,
                dst_hi,
                src,
                scalar,
            } => return self.saturated_product_pair([dst_lo, dst_hi], src, scalar),
            K::VMulEvenWiden {
                dst,
                src1,
                src2,
                src_elem: VecElementType::I16,
                signed1: false,
                signed2: false,
                acc,
            } => {
                let a = Chunk(self.vectors.read(src1, Vector)?);
                let b = Chunk(self.vectors.read(src2, Vector)?);
                let old = if acc {
                    Some(Chunk(self.vectors.read(dst, Vector)?))
                } else {
                    None
                };
                let value = pack(&e, 32, |offset| {
                    let x = lane(&e, a, offset, 16, false);
                    let y = lane(&e, b, offset, 16, false);
                    let product = e.bin(Mul, x, y);
                    Some(if let Some(old) = old {
                        e.bin(Add, product, lane(&e, old, offset, 32, false))
                    } else {
                        product
                    })
                })?;
                (dst, value)
            }
            K::VMulShiftSat {
                dst,
                src1,
                src2,
                src_elem: VecElementType::I16,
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
                let a = Chunk(self.vectors.read(src1, Vector)?);
                let b = Chunk(self.vectors.read(src2, Vector)?);
                let value = pack(&e, 16, |offset| {
                    let x = lane(&e, a, offset, 16, signed1);
                    let y = lane(&e, b, offset, 16, signed2);
                    let mut full = e.bin(Mul, x, y);
                    if signed1 {
                        // The doubled product of two -32768 inputs
                        // needs 33 signed bits before saturation.
                        full = e.bin(Shl, full, 1);
                        if round {
                            full = e.bin(Add, full, 0x8000);
                        }
                        full = lanes::clamp(&e, full, 32, true);
                    }
                    Some(e.bin(Shr, full, 16))
                })?;
                (dst, value)
            }
            K::VAddSubMixedSat {
                dst,
                src1,
                src2,
                sub,
            } => {
                let a = Chunk(self.vectors.read(src1, Vector)?);
                let b = Chunk(self.vectors.read(src2, Vector)?);
                let value = pack(&e, 8, |offset| {
                    let x = lane(&e, a, offset, 8, false);
                    let y = lane(&e, b, offset, 8, true);
                    let full = e.bin(if sub { Sub } else { Add }, x, y);
                    Some(lanes::clamp(&e, full, 8, false))
                })?;
                (dst, value)
            }
            _ => return None,
        };
        self.result_vector(dst, Vector, e, value)
    }
}
