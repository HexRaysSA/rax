//! V69 HVX §§3.3 and 4.3. Compute each element address and each byte
//! enable in the native loop. The memory service only sees the resulting
//! addresses, data and mask. An invalid region fails even for an empty Q.
use super::*;
use crate::smir::ir::ops::{HvxIndexedAccess, HvxIndexedOp, HvxOffsets};
use memory::IndexDirection;

impl<H: Host> Compiler<'_, H> {
    pub(super) fn indexed_memory(&mut self, op: HvxIndexedOp) -> Option<()> {
        if !matches!(
            op.base,
            VReg::Arch(ArchReg::Hexagon(HexagonReg::R(0..=31))) | VReg::Virtual(_) | VReg::Imm(_)
        ) || !matches!(
            op.modifier,
            VReg::Arch(ArchReg::Hexagon(HexagonReg::M(0..=1))) | VReg::Virtual(_) | VReg::Imm(_)
        ) {
            return None;
        }
        let (size, offsets, wide) = match op.offsets {
            HvxOffsets::Words(v) => (4u32, v, None),
            HvxOffsets::Halfwords(v) => (2, v, None),
            HvxOffsets::WideHalfwords { even, odd } if even != odd => (2, even, Some(odd)),
            _ => return None,
        };
        let direction = match op.access {
            HvxIndexedAccess::Gather {
                dst: VReg::Virtual(dst),
                valid: VReg::Virtual(valid),
            } if dst != valid => {
                // Allocate before all address outputs so the reply can be
                // borrowed independently of the immutable request.
                IndexDirection::Gather(self.vectors.allocate(Vector)?)
            }
            HvxIndexedAccess::Scatter { data, accumulate } if !accumulate || op.mask.is_none() => {
                IndexDirection::Scatter {
                    source: self.vectors.read(data, Vector)?,
                    add: accumulate,
                }
            }
            _ => return None,
        };
        let left = Chunk(self.vectors.read(offsets, Vector)?);
        let right = if let Some(other) = wide {
            Some(Chunk(self.vectors.read(other, Vector)?))
        } else {
            None
        };
        let q = if let Some(reg) = op.mask {
            Chunk(self.vectors.read(reg, Predicate)?)
        } else {
            u64::MAX.into()
        };

        // One 64-bit data chunk contains either two words or four
        // halfwords. Two 32-bit addresses fit in each output chunk.
        let e = Expr::default();
        let align = u64::from(!(size - 1));
        let base = e.bin(And, op.base, align);
        let max_start = e.bin(And, op.modifier, align);
        let mut addresses = [Value::Constant(0); 2];
        let mut valid = Value::Constant(0);
        for n in 0..8 / size {
            let raw = match right {
                Some(odd) => lane(
                    &e,
                    if n & 1 == 0 { left } else { odd },
                    (n / 2) * 32,
                    32,
                    false,
                ),
                None => lane(&e, left, n * size * 8, size * 8, false),
            };
            let offset = if matches!(direction, IndexDirection::Scatter { add: true, .. }) {
                e.bin(And, raw, align)
            } else {
                raw
            };
            // limit = M | (size - 1). The largest legal start is
            // limit - (size - 1) = M & ~(size - 1). Compare before
            // adding the base, so an out-of-range offset cannot wrap.
            let inside = e.cmp(Condition::Ule, offset, max_start);
            let enabled = e.bin(And, e.negate(inside), mask(size * 8) << (n * size * 8));
            valid = e.bin(Or, valid, enabled);
            let address = e.bin(And, e.bin(Add, base, offset), 0xffff_ffff);
            let pair = &mut addresses[n as usize / 2];
            *pair = if n & 1 == 0 {
                address
            } else {
                e.bin(Or, *pair, e.bin(Shl, address, 32))
            };
        }
        let first = self.vectors.allocate(Vector)?;
        let enables = self.vectors.allocate(Predicate)?;
        let mut outputs = vec![(first, addresses[0]), (enables, e.bin(And, valid, q))];
        let second = if size == 2 {
            let other = self.vectors.allocate(Vector)?;
            outputs.push((other, addresses[1]));
            Some(other)
        } else {
            None
        };
        e.emit_chunks(self, &outputs)?;

        self.read(A, op.base)?;
        self.constant(And, align);
        self.host.store(memory::ADDRESS, A);
        self.read(A, op.modifier)?;
        self.host.copy(A, A, W32);
        self.constant(Or, u64::from(size - 1));
        self.host.store(memory::VALUE, A);
        self.host.load(B, memory::ADDRESS);
        self.host.binary(Add, W64);
        self.constant(Shr, 32);
        self.host.store(memory::ENABLED, A); // carry out of base + limit
        self.host.load(A, memory::VALUE);
        self.constant(Shr, 31); // negative length minus one
        self.host.load(B, memory::ENABLED);
        self.host.binary(Or, W64);
        self.constant(Xor, 1);
        self.host.store(memory::ENABLED, A);

        if let (HvxIndexedAccess::Gather { dst, valid }, IndexDirection::Gather(reply)) =
            (op.access, direction)
        {
            self.bind_vector(dst, reply)?;
            self.bind_vector(valid, enables)?;
        }
        let plan = memory::Indexed {
            first,
            second,
            mask: enables,
            direction,
        };
        self.transfers
            .vector(TransferKind::Indexed(plan), self.host.finish())
    }
}
