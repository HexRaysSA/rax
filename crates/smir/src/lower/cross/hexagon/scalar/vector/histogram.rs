//! V69 HVX §6.1. A histogram updates the entire V file. Keep the
//! original inputs immutable even when the input vector is also a bin.
use super::*;
use Value::ChunkIndex;

fn vector(index: u8) -> VReg {
    VReg::Arch(ArchReg::Hexagon(HexagonReg::V(index)))
}

#[derive(Clone, Copy)]
enum Family {
    Count,
    Word(Option<u8>),
    Half { saturate: bool },
}

impl Family {
    fn decode(kind: u8, imm_match: Option<u8>, sat: bool) -> Option<Self> {
        match (kind, imm_match, sat) {
            (0, None, false) => Some(Self::Count),
            (1, None | Some(0..=1), false) => Some(Self::Word(imm_match)),
            (2, None, _) => Some(Self::Half { saturate: sat }),
            _ => None,
        }
    }

    fn contribution(
        self,
        e: &Expr,
        input: Value,
        predicate: Option<Value>,
        offset: u32,
    ) -> (Value, Value) {
        let bucket = lane(e, input, offset, 8, false);
        let mut weight = match self {
            Self::Count => Value::Constant(1),
            _ => lane(e, input, offset + 8, 8, false),
        };
        if let Self::Word(Some(bit)) = self {
            let enabled = e.cmp(Condition::Eq, e.bit(bucket, 0), u64::from(bit));
            weight = e.select(enabled, weight, 0);
        }
        if let Some(q) = predicate {
            // Weighted variants use the Q bit of the bucket byte only.
            weight = e.select(e.bit(q, offset), weight, 0);
        }
        (bucket, weight)
    }

    fn update(
        self,
        c: &mut Compiler<'_, impl Host>,
        bins: Bins,
        input: Value,
        predicate: Option<Value>,
        offset: u32,
    ) -> Option<()> {
        let e = Expr::default();
        let (bucket, weight) = self.contribution(&e, input, predicate, offset);
        // Every 16-byte input lane addresses two consecutive 64-bit
        // cells in the selected register. Bucket bit 2 picks the cell.
        let register = e.bin(Shl, e.bin(Shr, bucket, 3), 4);
        let lane_base = e.bin(And, ChunkIndex, 14);
        let index = e.bin(Or, register, e.bin(Or, lane_base, e.bit(bucket, 2)));
        let old = e.bin_cell(bins, index);
        let (bits, shift) = if matches!(self, Self::Word(_)) {
            (32, e.bin(Shl, e.bit(bucket, 1), 5))
        } else {
            (16, e.bin(Shl, e.bin(And, bucket, 3), 4))
        };
        let prior = e.bin(And, e.bin(Shr, old, shift), mask(bits));
        let sum = e.bin(Add, prior, weight);
        let next = if matches!(self, Self::Half { saturate: true }) {
            e.select(e.cmp(Condition::Ugt, sum, 0xffff), 0xffff, sum)
        } else {
            e.bin(And, sum, mask(bits))
        };
        let delta = e.bin(Shl, e.bin(Xor, prior, next), shift);
        let result = e.bin(Xor, old, delta);
        e.emit_bin(c, bins, index, result)
    }
}

impl<H: Host> Compiler<'_, H> {
    pub(super) fn vector_histogram(&mut self, op: &OpKind) -> Option<()> {
        let K::VHistReg {
            input,
            mask_q,
            imm_match,
            sat,
            kind,
        } = *op
        else {
            return None;
        };
        let family = Family::decode(kind, imm_match, sat)?;
        let data = Chunk(self.vectors.read(input, Vector)?);
        let predicate = match mask_q {
            Some(q) => Some(Chunk(self.vectors.read(q, Predicate)?)),
            None => None,
        };
        let bins = self.vectors.allocate_bins()?;
        let mut copies = Vec::with_capacity(32);
        for r in 0..32 {
            let old = self.vectors.read(vector(r), Vector)?;
            copies.push((bins.register(r)?, Chunk(old)));
        }
        Expr::default().emit_chunks(self, &copies)?;

        // One loop handles the sixteen input cells. In each iteration
        // publish each addition before reading the next bin, since even
        // consecutive bytes may select exactly the same counter.
        let start = self.host.begin_chunks();
        let step = if matches!(family, Family::Count) {
            8
        } else {
            16
        };
        for offset in (0..64).step_by(step) {
            family.update(self, bins, data, predicate, offset)?;
        }
        self.host.end_chunks(start, bins.register(0)?.cells())?;
        for r in 0..32 {
            self.bind_vector(vector(r), bins.register(r)?)?;
        }
        Some(())
    }
}
