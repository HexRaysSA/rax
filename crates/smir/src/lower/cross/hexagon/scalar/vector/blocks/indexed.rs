//! Addresses and enables of the elements of a gather or a scatter.
use super::super::indexed::{ElementLines, Elements};
use super::*;

impl<H: Host> Compiler<'_, H> {
    /// None if the host has no SIMD registers for it. No name changes.
    pub(in super::super) fn element_blocks(&mut self, elements: &Elements) -> Option<ElementLines> {
        let machine = self.host.vector_machine()?;
        let halves = elements.size == 2;
        let align = u64::from(!(elements.size - 1));
        let e = Expr::default();
        let base = e.bin(And, elements.base, align);
        let greatest = e.bin(And, elements.modifier, align);
        let [base, greatest] = self.scalars(e, [base, greatest])?;

        let offsets = cell(elements.offsets)?;
        let odd_offsets = match elements.odd_offsets {
            Some(span) => Some(cell(span)?),
            None => None,
        };
        let mask = match elements.mask {
            Some(span) => Some(cell(span)?),
            None => None,
        };
        let lines = ElementLines {
            first: self.vectors.allocate(Vector)?,
            second: if halves {
                Some(self.vectors.allocate(Vector)?)
            } else {
                None
            },
            enables: self.vectors.allocate(Predicate)?,
        };

        let mut kernel = Kernel::new(machine, true);
        let k = &mut kernel;
        for block in 0..k.blocks() {
            // An offset behind the last element is not in the range, so the
            // sum of a used offset and the base has no carry.
            let locate = |k: &mut Kernel, offset: V| {
                let offset = if elements.align {
                    let align = k.fill(32, align);
                    k.and(offset, align)
                } else {
                    offset
                };
                let greatest = k.splat(32, greatest);
                let outside = k.greater(32, false, offset, greatest);
                let base = k.splat(32, base);
                (k.add(32, base, offset), k.not(outside))
            };
            let line = k.load(offsets, block);
            let enables = if halves {
                // Two sets of word offsets, for the even and odd elements.
                let [even, odd] = match odd_offsets {
                    Some(other) => [line, k.load(other, block)],
                    None => [k.even(16, false, line), k.odd(16, false, line)],
                };
                let (even, even_enables) = locate(k, even);
                let (odd, odd_enables) = locate(k, odd);
                let first = k.merge(32, even, odd);
                let second = k.merge_high(32, even, odd);
                k.store(cell(lines.first)?, block, first);
                k.store(cell(lines.second?)?, block, second);
                k.merge(16, even_enables, odd_enables)
            } else {
                let (addresses, enables) = locate(k, line);
                k.store(cell(lines.first)?, block, addresses);
                enables
            };
            let enables = match mask {
                Some(mask) => {
                    let mask = k.load(mask, block);
                    k.and(enables, mask)
                }
                None => enables,
            };
            k.store(cell(lines.enables)?, block, enables);
        }
        self.host.vectors(kernel).then_some(lines)
    }
}
