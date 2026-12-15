//! Allocate immutable V/Q values from the top of the private frame.
//! The low end holds scalar temporaries and expression scratch. Check
//! for overlap once the entire packet has been lowered, before mapping.
use super::*;
use crate::smir::ir::types::{ArchReg, HexagonReg};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Shape {
    Vector,
    Predicate,
}

impl Shape {
    pub(super) fn cells(self) -> usize {
        match self {
            Self::Vector => 16,
            Self::Predicate => 2,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Span {
    base: usize,
    shape: Shape,
}

impl Span {
    pub(super) fn cells(self) -> usize {
        self.shape.cells()
    }

    /// All iterations of the emitted loop must be within this span.
    pub(super) fn base(self, count: usize) -> Option<usize> {
        (count != 0 && self.cells() == count).then_some(self.base)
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

    fn input(self, regs: &HexagonRegisters) -> &[u32] {
        match self {
            Self::Vector(i) => &regs.v[i],
            Self::Predicate(i) => &regs.q[i],
        }
    }

    fn output(self, regs: &mut HexagonRegisters) -> &mut [u32] {
        match self {
            Self::Vector(i) => &mut regs.v[i],
            Self::Predicate(i) => &mut regs.q[i],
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
            for (i, pair) in bank.input(regs).chunks_exact(2).enumerate() {
                frame[span.base + i] = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
            }
        }
    }

    pub(super) fn publish(&self, regs: &mut HexagonRegisters, frame: &[u64]) {
        for &(bank, span) in &self.outputs {
            for (i, pair) in bank.output(regs).chunks_exact_mut(2).enumerate() {
                let value = frame[span.base + i];
                pair[0] = value as u32;
                pair[1] = (value >> 32) as u32;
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
}

impl Allocator {
    pub(super) fn contains(&self, reg: VReg) -> bool {
        self.bindings.iter().any(|&(r, _, _)| r == reg)
    }

    pub(super) fn allocate(&mut self, shape: Shape) -> Option<Span> {
        self.used += shape.cells();
        Some(Span {
            base: MAX_CELLS.checked_sub(self.used)?,
            shape,
        })
    }

    pub(super) fn read(&mut self, reg: VReg, shape: Shape) -> Option<Span> {
        if let Some(&(_, span, _)) = self.bindings.iter().find(|&&(r, _, _)| r == reg) {
            return (span.shape == shape).then_some(span);
        }
        // An undefined virtual cannot acquire an architectural input.
        let bank = Bank::check(reg, shape)?;
        let span = self.allocate(shape)?;
        self.inputs.push((bank, span));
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
        if scalar_end > MAX_CELLS - self.used {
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
