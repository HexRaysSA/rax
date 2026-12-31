//! Lines of guest memory in kernels. An operation takes a block that a load
//! of its packet reads from a register, and so does a store the block that an
//! operation computes. The frame is not on the way.
use super::{Guest, Kernel, LINE, Machine, NONE, Op};

impl Kernel {
    /// Read a line of guest memory into the one at `to`.
    pub(in super::super) fn fetch_line(machine: Machine, host: u32, to: usize) -> Self {
        let mut kernel = Self::new(machine, true);
        for cell in (0..LINE).step_by(kernel.cells()) {
            let guest = Guest {
                host,
                cell: cell as u8,
            };
            let value = kernel.push(Op::Fetch(guest), &[]);
            kernel.push(Op::Store(to + cell), &[value]);
        }
        kernel
    }

    /// Replace a line of guest memory by the one at `from`.
    pub(in super::super) fn write_line(machine: Machine, host: u32, from: usize) -> Self {
        let mut kernel = Self::new(machine, true);
        for cell in (0..LINE).step_by(kernel.cells()) {
            let guest = Guest {
                host,
                cell: cell as u8,
            };
            let value = kernel.push(Op::Load(from + cell), &[]);
            kernel.push(Op::Write(guest), &[value]);
        }
        kernel
    }

    /// The host addresses that the code uses.
    pub(in super::super) fn hosts(&self) -> impl Iterator<Item = u32> + '_ {
        self.nodes.iter().filter_map(|node| match node.op {
            Op::Fetch(guest) | Op::Write(guest) => Some(guest.host),
            _ => None,
        })
    }

    pub(in super::super) fn reads_guest(&self) -> bool {
        self.nodes
            .iter()
            .any(|node| matches!(node.op, Op::Fetch(_)))
    }

    pub(in super::super) fn writes_guest(&self) -> bool {
        self.nodes
            .iter()
            .any(|node| matches!(node.op, Op::Write(_)))
    }

    /// The same copies of whole lines in blocks of another size. None for
    /// code with other operations.
    pub(super) fn resized(&self, new: usize) -> Option<Self> {
        let mut other = Self::sized(self.machine, new);
        let old = self.size;
        let at = |op: Op, distance: usize| match op {
            Op::Load(cell) => Some((Op::Load(cell + distance), cell % LINE)),
            Op::Store(cell) => Some((Op::Store(cell + distance), cell % LINE)),
            Op::Fetch(Guest { host, cell }) => {
                let guest = Guest {
                    host,
                    cell: cell + distance as u8,
                };
                Some((Op::Fetch(guest), cell.into()))
            }
            Op::Write(Guest { host, cell }) => {
                let guest = Guest {
                    host,
                    cell: cell + distance as u8,
                };
                Some((Op::Write(guest), cell.into()))
            }
            _ => None,
        };
        for node in &self.nodes {
            if node.from[0] == NONE {
                at(node.op, 0)?;
                continue;
            }
            let source = self.nodes[node.from[0] as usize].op;
            for distance in (0..old).step_by(new) {
                let ((from, place), (to, other_place)) =
                    (at(source, distance)?, at(node.op, distance)?);
                if place != other_place {
                    return None;
                }
                // A greater block starts with one of the smaller ones.
                if place % new == 0 || new < old {
                    let value = other.push(from, &[]);
                    other.push(to, &[value]);
                }
            }
        }
        Some(other)
    }
}
