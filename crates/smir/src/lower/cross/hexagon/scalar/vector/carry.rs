//! Word carry operations (V69 HVX p.65). Each 32-bit lane uses the
//! first Q bit of its nibble. A carry result replaces all four bits.
use super::*;

impl<H: Host> Compiler<'_, H> {
    pub(super) fn vector_carry(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        q: VReg,
        sub: bool,
        has_cin: bool,
        cin0: bool,
        has_cout: bool,
        sat: bool,
    ) -> Option<()> {
        // Only vadd(...,Qs):carry:sat suppresses the Q result. Only
        // subtraction without a carry input uses an implicit one.
        if has_cout == sat || (sat && (sub || !has_cin)) || cin0 != (sub && !has_cin) {
            return None;
        }
        let e = Expr::default();
        let a = Chunk(self.vectors.read(src1, Vector)?);
        let b = Chunk(self.vectors.read(src2, Vector)?);
        let input = if has_cin {
            Some(Chunk(self.vectors.read(q, Predicate)?))
        } else {
            None
        };
        let mut carries = 0.into();
        let value = pack(&e, 32, |offset| {
            let x = lane(&e, a, offset, 32, sat);
            let mut y = lane(&e, b, offset, 32, sat);
            if sub {
                y = e.bin(Xor, y, u64::from(u32::MAX));
            }
            let bit = input.map_or(u64::from(cin0).into(), |mask| e.bit(mask, offset));
            let full = e.bin(Add, e.bin(Add, x, y), bit);
            if sat {
                return Some(lanes::clamp(&e, full, 32, true));
            }
            // The unsigned sum occupies 33 bits. Negating the carry
            // produces four all-ones bytes for that Q nibble.
            let replicated = e.bin(And, e.negate(e.bit(full, 32)), u64::from(u32::MAX));
            carries = e.bin(Or, carries, e.bin(Shl, replicated, u64::from(offset)));
            Some(full)
        })?;
        let out = self.vectors.allocate(Vector)?;
        if has_cout {
            let qout = self.vectors.allocate(Predicate)?;
            e.emit_chunks(self, &[(out, value), (qout, carries)])?;
            self.bind_vector(q, qout)?;
        } else {
            e.emit_chunks(self, &[(out, value)])?;
        }
        self.bind_vector(dst, out)
    }
}
