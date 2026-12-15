//! V69 HVX chapter 6, VLUT4, VLUT16 and VLUT32. The selector picks
//! the table bank as well as the high index bits used for a match.
use super::*;

struct Table {
    span: Span,
    selector: Value,
    halfword: bool,
    nomatch: bool,
}

impl Table {
    fn lookup(&self, e: &Expr, index: Value) -> Value {
        // The 128-byte table holds four interleaved banks. Bit 0
        // selects the half, bit 1 selects the even/odd entry.
        let (low_bits, entry_shift) = if self.halfword { (4u64, 1u64) } else { (5, 0) };
        let row = e.bin(And, index, (1 << low_bits) - 1);
        let half = e.bin(Shl, e.bit(self.selector, 0), low_bits);
        let entry = e.bin(
            Or,
            e.bin(Shl, e.bin(Or, row, half), 1),
            e.bit(self.selector, 1),
        );
        let byte = e.bin(Shl, entry, entry_shift);
        let cell = e.indexed(self.span, e.bin(Shr, byte, 3));
        let intra = e.bin(Shl, e.bin(And, byte, 7), 3);
        let value = e.bin(Shr, cell, intra);
        if self.nomatch {
            value
        } else {
            let selected = e.cmp(Condition::Eq, e.bin(Shr, index, low_bits), self.selector);
            e.select(selected, value, 0)
        }
    }
}

impl<H: Host> Compiler<'_, H> {
    pub(super) fn vector_lookup(&mut self, op: &OpKind) -> Option<()> {
        let e = Expr::default();
        let (dst, second, src_idx, table, selector, nomatch, oracc) = match *op {
            K::VLut4 { dst, src, table } => {
                let input = Chunk(self.vectors.read(src, Vector)?);
                let out = pack(&e, 16, |offset| {
                    let index = lane(&e, input, offset + 14, 2, false);
                    Some(e.bin(Shr, table, e.bin(Shl, index, 4)))
                })?;
                return self.result_vector(dst, Vector, e, out);
            }
            K::VLut {
                dst,
                src_idx,
                table,
                ref sel,
                nomatch,
                oracc,
            } => (dst, None, src_idx, table, sel, nomatch, oracc),
            K::VLut16 {
                dst_lo,
                dst_hi,
                src_idx,
                table,
                ref sel,
                nomatch,
                oracc,
            } => (dst_lo, Some(dst_hi), src_idx, table, sel, nomatch, oracc),
            _ => return None,
        };
        let halfword = second.is_some();
        let table = Table {
            span: self.vectors.read(table, Vector)?,
            selector: shifts::scalar_count(&e, selector, if halfword { 16 } else { 8 })?,
            halfword,
            nomatch,
        };
        let indices = Chunk(self.vectors.read(src_idx, Vector)?);
        // VLUT16 takes alternating index bytes for its two outputs.
        // Capture both old accumulators before publishing either half.
        let mut half = |reg, parity| {
            let bits = if halfword { 16 } else { 8 };
            let result = pack(&e, bits, |offset| {
                let index = lane(&e, indices, offset + parity, 8, false);
                Some(table.lookup(&e, index))
            })?;
            let old = self.vector_accumulator(reg, oracc)?;
            Some(e.bin(Or, old, result))
        };
        let lo = half(dst, 0)?;
        if let Some(hi) = second {
            let high = half(hi, 8)?;
            self.result_pair([dst, hi], e, [lo, high])
        } else {
            self.result_vector(dst, Vector, e, lo)
        }
    }
}
