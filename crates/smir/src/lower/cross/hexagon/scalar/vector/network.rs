//! V69 HVX pp.193–201. Every stage sees a complete, immutable input
//! vector or pair. A stride below eight bytes swaps groups in one cell.
//! Higher strides flip one bit of the private cell index.
use super::*;
use Value::ChunkIndex;
use predicates::blend;

fn stages(ascending: bool) -> impl Iterator<Item = u32> {
    (0..7).map(move |bit| if ascending { bit } else { 6 - bit })
}

// For 1-, 2- and 4-byte distances select the low half of each
// 2-, 4- and 8-byte group respectively.
fn low_groups(bit: u32) -> Option<u64> {
    [
        0x00ff_00ff_00ff_00ff,
        0x0000_ffff_0000_ffff,
        0x0000_0000_ffff_ffff,
    ]
    .get(bit as usize)
    .copied()
}

fn neighbor(e: &Expr, input: Span, bit: u32) -> Value {
    if let Some(low) = low_groups(bit) {
        let shift = 8u64 << bit;
        let down = e.bin(Shr, Chunk(input), shift);
        let up = e.bin(Shl, Chunk(input), shift);
        blend(e, low.into(), down, up)
    } else {
        e.indexed(input, e.bin(Xor, ChunkIndex, 1u64 << (bit - 3)))
    }
}

impl<H: Host> Compiler<'_, H> {
    fn delta(&mut self, dst: VReg, src: VReg, control: VReg, ascending: bool) -> Option<()> {
        let mut input = self.vectors.read(src, Vector)?;
        let ctrl = Chunk(self.vectors.read(control, Vector)?);
        for bit in stages(ascending) {
            let e = Expr::default();
            // Isolate one control bit in every byte, then expand it
            // independently to 0xff. The high (eighth) bit is ignored.
            let bits = e.bin(And, e.bin(Shr, ctrl, u64::from(bit)), 0x0101_0101_0101_0101);
            let mask = e.bin(Mul, bits, 255);
            let result = blend(&e, mask, neighbor(&e, input, bit), Chunk(input));
            let out = self.vectors.allocate(Vector)?;
            e.emit_chunks(self, &[(out, result)])?;
            input = out;
        }
        self.bind_vector(dst, input)
    }

    pub(super) fn vector_network(&mut self, op: &OpKind) -> Option<()> {
        let (dst, src, amount, deal) = match *op {
            K::VDelta {
                dst,
                src,
                control,
                ascending,
            } => return self.delta(dst, src, control, ascending),
            K::VShuffleDeal {
                dst_y,
                dst_x,
                ref amount,
                deal,
            } => ([dst_x, dst_y], [dst_x, dst_y], amount, deal),
            K::VShuffVdd {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                ref amount,
            }
            | K::VDealVdd {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                ref amount,
            } => (
                [dst_lo, dst_hi],
                [src_lo, src_hi],
                amount,
                matches!(op, K::VDealVdd { .. }),
            ),
            _ => return None,
        };
        if dst[0] == dst[1] {
            return None;
        }
        let mut lo = self.vectors.read(src[0], Vector)?;
        let mut hi = self.vectors.read(src[1], Vector)?;
        for bit in stages(!deal) {
            let e = Expr::default();
            let count = shifts::scalar_count(&e, amount, 128)?;
            let enabled = e.bit(count, bit);
            // Exchange hi[k] with lo[k + stride] only where the stride
            // bit of k is clear. The other half stays in its own vector.
            let (low, high) = if let Some(mask) = low_groups(bit) {
                let shift = 8u64 << bit;
                let down = e.bin(Shr, Chunk(lo), shift);
                let up = e.bin(Shl, Chunk(hi), shift);
                (
                    blend(&e, mask.into(), Chunk(lo), up),
                    blend(&e, mask.into(), down, Chunk(hi)),
                )
            } else {
                let upper = e.bit(ChunkIndex, bit - 3);
                let index = e.bin(Xor, ChunkIndex, 1u64 << (bit - 3));
                (
                    e.select(upper, e.indexed(hi, index), Chunk(lo)),
                    e.select(upper, Chunk(hi), e.indexed(lo, index)),
                )
            };
            let new_lo = e.select(enabled, low, Chunk(lo));
            let new_hi = e.select(enabled, high, Chunk(hi));
            lo = self.vectors.allocate(Vector)?;
            hi = self.vectors.allocate(Vector)?;
            e.emit_chunks(self, &[(lo, new_lo), (hi, new_hi)])?;
        }
        self.bind_vector(dst[0], lo)?;
        self.bind_vector(dst[1], hi)
    }
}
