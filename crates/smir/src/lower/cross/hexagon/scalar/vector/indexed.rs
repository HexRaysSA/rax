//! V69 HVX §§3.3 and 4.3. Compute each element address and each byte
//! enable in the native loop. The memory service only sees the resulting
//! addresses, data and mask. An invalid region fails even for an empty Q.
use super::*;
use crate::ir::ops::{HvxIndexedAccess, HvxIndexedOp, HvxOffsets};
use memory::IndexDirection;

/// Operands that select the elements of a gather or a scatter.
pub(super) struct Elements {
    pub(super) base: VReg,
    pub(super) modifier: VReg,
    /// Bytes of an element.
    pub(super) size: u32,
    pub(super) offsets: Span,
    /// Word offsets of the odd halfwords. `offsets` has those of the others.
    pub(super) odd_offsets: Option<Span>,
    pub(super) mask: Option<Span>,
    /// Clear the low bits of the offsets.
    pub(super) align: bool,
}

/// Addresses and byte enables of the elements. An address line has two
/// addresses for each 64-bit chunk of the data.
pub(super) struct ElementLines {
    pub(super) first: Span,
    pub(super) second: Option<Span>,
    pub(super) enables: Span,
}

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
        let elements = Elements {
            base: op.base,
            modifier: op.modifier,
            size,
            offsets: self.vectors.read(offsets, Vector)?,
            odd_offsets: match wide {
                Some(reg) => Some(self.vectors.read(reg, Vector)?),
                None => None,
            },
            mask: match op.mask {
                Some(reg) => Some(self.vectors.read(reg, Predicate)?),
                None => None,
            },
            align: matches!(direction, IndexDirection::Scatter { add: true, .. }),
        };
        let ElementLines {
            first,
            second,
            enables,
        } = match self.element_blocks(&elements) {
            Some(lines) => lines,
            None => self.element_loop(&elements)?,
        };

        let align = u64::from(!(size - 1));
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
        let kind = TransferKind::Indexed(plan);
        let resume = self.host.boundary(kind);
        self.transfers.vector(kind, resume)
    }

    /// Compute the elements of one 64-bit chunk after another, either two
    /// words or four halfwords.
    fn element_loop(&mut self, elements: &Elements) -> Option<ElementLines> {
        let size = elements.size;
        let left = Chunk(elements.offsets);
        let right = elements.odd_offsets.map(Chunk);
        let q = elements.mask.map_or(u64::MAX.into(), Chunk);
        let e = Expr::default();
        let align = u64::from(!(size - 1));
        let base = e.bin(And, elements.base, align);
        let max_start = e.bin(And, elements.modifier, align);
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
            let offset = if elements.align {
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
        Some(ElementLines {
            first,
            second,
            enables,
        })
    }
}
