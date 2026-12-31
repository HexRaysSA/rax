//! Several kernels as one. A later kernel takes the results of an earlier one
//! from registers, so lines that only connect the two are not stored at all.
use super::{Kernel, NONE, Node, Op, V};
use std::ops::Range;

fn overlap(a: &Range<usize>, b: &Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}

impl Kernel {
    /// Value that the code stores last in some of these cells, if its block
    /// starts with the first one.
    fn stored(&self, cells: Range<usize>) -> Option<V> {
        let last = self.nodes.iter().rev().find_map(|node| match node.op {
            Op::Store(cell) if overlap(&(cell..cell + self.cells()), &cells) => {
                Some((cell, node.from[0]))
            }
            _ => None,
        });
        last.filter(|&(cell, _)| cell == cells.start)
            .map(|(_, value)| value)
    }

    /// Value of a leaf from the registers of the code before it.
    fn forwarded(&mut self, op: Op) -> Option<V> {
        let cells = self.loaded(op)?;
        match op {
            Op::Load(_) => self.stored(cells),
            Op::Repeat { bits, byte, .. } => {
                let value = self.stored(cells)?;
                match self.nodes[value as usize].op {
                    // Lanes of a scalar repeat themselves in wider lanes.
                    Op::Splat(narrow, _) if narrow <= bits => Some(value),
                    Op::Splat(wide, scalar) if byte.is_multiple_of(wide / 8) => {
                        Some(self.push(Op::Splat(bits, scalar), &[]))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The code of this kernel and of one that runs behind it. None if their
    /// blocks have different sizes or if the registers are not enough.
    pub(in super::super) fn join(&self, later: &Self) -> Option<Self> {
        if self.size != later.size {
            // Copies of lines can have any size of blocks.
            return match later.resized(self.size) {
                Some(later) => self.join(&later),
                None => self.resized(later.size)?.join(later),
            };
        }
        let mut joined = self.clone();
        let mut names: Vec<V> = Vec::with_capacity(later.nodes.len());
        for &Node { op, from } in &later.nodes {
            let from = from.map(|id| match id {
                NONE => NONE,
                id => names[id as usize],
            });
            if let Some(value) = joined.forwarded(op) {
                names.push(value);
                continue;
            }
            if joined
                .loaded(op)
                .is_some_and(|cells| joined.replaces(&cells))
            {
                // The same leaf of the code before has the old contents.
                joined.known.remove(&Node { op, from });
            }
            let operands = from.iter().position(|&id| id == NONE).unwrap_or(3);
            names.push(joined.push(op, &from[..operands]));
        }
        joined.fits().then_some(joined)
    }

    /// Whether the code stores to some of the cells.
    fn replaces(&self, cells: &Range<usize>) -> bool {
        self.writes().any(|written| overlap(&written, cells))
    }

    /// Drop the stores that change nothing and those to blocks that nothing
    /// reads.
    pub(in super::super) fn drop_stores(&mut self, unread: impl Fn(Range<usize>) -> bool) {
        for at in 0..self.nodes.len() {
            let Node {
                op: Op::Store(cell),
                from,
            } = self.nodes[at]
            else {
                continue;
            };
            let stores = |node: &&Node| node.op == Op::Store(cell);
            let same = self.nodes[from[0] as usize].op == Op::Load(cell)
                && self.nodes.iter().filter(stores).count() == 1;
            if same || unread(cell..cell + self.cells()) {
                // A leaf without a use needs no code.
                self.nodes[at] = Node {
                    op: Op::Fill(8, 0),
                    from: [NONE; 3],
                };
            }
        }
    }
}
