//! Allocate immutable V/Q values from the top of the private frame.
//! The low end holds scalar temporaries and expression scratch. Check
//! for overlap once the entire packet has been lowered, before mapping.
use super::*;
use crate::abi::hexagon::vectors::{
    VECTOR_CELLS, load_predicate, load_vector, publish_predicate, publish_vector,
};
use crate::ir::types::{ArchReg, HexagonReg};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Shape {
    Vector,
    Predicate,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Span {
    base: usize,
    shape: Shape,
}

impl Span {
    pub(super) fn cells(self) -> usize {
        VECTOR_CELLS
    }

    /// All iterations of the emitted loop must be within this span.
    pub(super) fn base(self, count: usize) -> Option<usize> {
        (count != 0 && self.cells() == count).then_some(self.base)
    }
}

/// An exclusive, contiguous copy of 32 original vectors. Each indexed
/// host access masks the dynamic offset to exactly nine bits.
#[derive(Clone, Copy, Debug)]
pub(super) struct Bins {
    base: usize,
}

// Both host emitters use a nine-bit cell index.
const _: () = assert!(Bins::CELLS == 1 << 9);

impl Bins {
    const CELLS: usize = 32 * VECTOR_CELLS;

    pub(super) fn base(self) -> usize {
        self.base
    }

    pub(super) fn register(self, index: u8) -> Option<Span> {
        (index < 32).then_some(Span {
            base: self.base + usize::from(index) * VECTOR_CELLS,
            shape: Shape::Vector,
        })
    }
}

#[derive(Clone, Copy)]
enum Bank {
    Vector(usize),
    Predicate(usize),
}

impl Bank {
    fn check(reg: VReg, shape: Shape) -> Option<Self> {
        match (reg, shape) {
            (VReg::Arch(ArchReg::Hexagon(HexagonReg::V(i @ 0..=31))), Shape::Vector) => {
                Some(Self::Vector(i.into()))
            }
            (VReg::Arch(ArchReg::Hexagon(HexagonReg::Q(i @ 0..=3))), Shape::Predicate) => {
                Some(Self::Predicate(i.into()))
            }
            _ => None,
        }
    }
}

#[derive(Default)]
pub(super) struct Plan {
    inputs: Vec<(Bank, Span)>,
    outputs: Vec<(Bank, Span)>,
}

impl Plan {
    pub(super) fn load(&self, regs: &HexagonRegisters, frame: &mut [u64]) {
        for &(bank, span) in &self.inputs {
            let cells = &mut frame[span.base..span.base + VECTOR_CELLS];
            match bank {
                Bank::Vector(r) => load_vector(&regs.v[r], cells),
                Bank::Predicate(r) => load_predicate(&regs.q[r], cells),
            }
        }
    }

    pub(super) fn publish(&self, regs: &mut HexagonRegisters, frame: &[u64]) {
        for &(bank, span) in &self.outputs {
            let cells = &frame[span.base..span.base + VECTOR_CELLS];
            match bank {
                Bank::Vector(r) => publish_vector(cells, &mut regs.v[r]),
                Bank::Predicate(r) => publish_predicate(cells, &mut regs.q[r]),
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Allocator {
    used: usize,
    // At most a few names per issued instruction. Rebinding a name never
    // invalidates an earlier span, even across reversed pair writes.
    bindings: Vec<(VReg, Span, bool)>,
    inputs: Vec<(Bank, Span)>,
    /// First cell of the register lines, which end the allocated cells.
    lines: Option<usize>,
    /// First cells of vectors that have the same value in every word.
    uniform: Vec<usize>,
}

impl Bank {
    /// Cell of a register whose line follows those of lower numbers.
    fn line(self, first: usize) -> usize {
        let index = match self {
            Bank::Vector(index) => index,
            Bank::Predicate(index) => 32 + index,
        };
        first + index * VECTOR_CELLS
    }
}

impl Plan {
    /// Lines of the changed registers and the cells with their new values.
    pub(super) fn results(&self, lines: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.outputs
            .iter()
            .map(move |&(bank, span)| (bank.line(lines), span.base))
    }
}

impl Allocator {
    pub(super) fn new(lines: Option<usize>) -> Self {
        Self {
            lines,
            ..Self::default()
        }
    }

    fn end(&self) -> usize {
        self.lines.unwrap_or(MAX_CELLS)
    }

    pub(super) fn contains(&self, reg: VReg) -> bool {
        self.bindings.iter().any(|&(r, _, _)| r == reg)
    }

    pub(super) fn allocate(&mut self, shape: Shape) -> Option<Span> {
        self.used += VECTOR_CELLS;
        Some(Span {
            base: self.end().checked_sub(self.used)?,
            shape,
        })
    }

    pub(super) fn mark_uniform(&mut self, cell: usize) {
        self.uniform.push(cell);
    }

    pub(super) fn is_uniform(&self, cell: usize) -> bool {
        self.uniform.contains(&cell)
    }

    pub(super) fn allocate_bins(&mut self) -> Option<Bins> {
        let used = self.used.checked_add(Bins::CELLS)?;
        let base = self.end().checked_sub(used)?;
        self.used = used;
        Some(Bins { base })
    }

    pub(super) fn read(&mut self, reg: VReg, shape: Shape) -> Option<Span> {
        if let Some(&(_, span, _)) = self.bindings.iter().find(|&&(r, _, _)| r == reg) {
            return (span.shape == shape).then_some(span);
        }
        // An undefined virtual cannot acquire an architectural input.
        let bank = Bank::check(reg, shape)?;
        let span = if let Some(first) = self.lines {
            // The register line keeps its entry value during the packet.
            Span {
                base: bank.line(first),
                shape,
            }
        } else {
            let span = self.allocate(shape)?;
            self.inputs.push((bank, span));
            span
        };
        self.bindings.push((reg, span, false));
        Some(span)
    }

    pub(super) fn bind(&mut self, reg: VReg, span: Span) -> Option<()> {
        if !matches!(reg, VReg::Virtual(_)) {
            Bank::check(reg, span.shape)?;
        }
        if let Some(entry) = self.bindings.iter_mut().find(|entry| entry.0 == reg) {
            if entry.1.shape != span.shape {
                return None;
            }
            *entry = (reg, span, true);
        } else {
            self.bindings.push((reg, span, true));
        }
        Some(())
    }

    pub(super) fn finish(self, scalar_end: usize) -> Option<(usize, Plan)> {
        if scalar_end > self.end() - self.used {
            return None;
        }
        let mut plan = Plan {
            inputs: self.inputs,
            outputs: Vec::new(),
        };
        for (reg, span, written) in self.bindings {
            if written && !matches!(reg, VReg::Virtual(_)) {
                plan.outputs.push((Bank::check(reg, span.shape)?, span));
            }
        }
        Some((
            if self.used == 0 {
                scalar_end
            } else {
                MAX_CELLS
            },
            plan,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicate_frame_expands_and_packs_every_byte_in_guest_order() {
        let q = |i| VReg::Arch(ArchReg::Hexagon(HexagonReg::Q(i)));
        let mut allocator = Allocator::default();
        let mask = allocator.read(q(3), Shape::Predicate).unwrap();
        allocator.bind(q(0), mask).unwrap();
        let (size, plan) = allocator.finish(FIRST_TEMP).unwrap();
        let mut frame = vec![0x5555_5555_5555_5555; size];
        let mut regs = HexagonRegisters::default();
        for start in (0u16..=255).step_by(16) {
            regs.q[3] = std::array::from_fn(|i| {
                u32::from_le_bytes(std::array::from_fn(|j| start as u8 + (4 * i + j) as u8))
            });
            plan.load(&regs, &mut frame);
            for offset in 0..16 {
                let byte = start as u8 + offset as u8;
                let expanded = frame[mask.base + offset].to_le_bytes();
                for (i, &lane) in expanded.iter().enumerate() {
                    assert_eq!(lane, if byte & (1 << i) == 0 { 0 } else { 0xff });
                }
            }
            plan.publish(&mut regs, &frame);
            assert_eq!(regs.q[0], regs.q[3]);
            assert_eq!(regs.q[1], [0; 4]);
            assert_eq!(regs.q[2], [0; 4]);
            assert_eq!(frame[mask.base - 1], 0x5555_5555_5555_5555);
        }
    }
}
